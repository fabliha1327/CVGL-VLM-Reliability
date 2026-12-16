import json
from pathlib import Path

import pandas as pd

ROOT = Path("/gscratch/fsarwar/CVGL/results/vlm")

OUTPUT = ROOT / "analysis" / "common_failures"
OUTPUT.mkdir(parents=True, exist_ok=True)

SPLITS = [
    "sydney_test",
    "singapore_test",
    "captown_test"
]

CONFIGS = {
    "qwen_pt": ("baselines", "qwen"),
    "qwen_ft": ("finetuned", "qwen"),
    "gemma_pt": ("baselines", "gemma"),
    "gemma_ft": ("finetuned", "gemma")
}

all_examples = []
summaries = []


def load_predictions(split, stage, model):

    path = (
        ROOT / stage / model
        / f"{split}_predictions.jsonl"
    )

    with open(path) as f:
        rows = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    indexed = {
        row["example_id"]: row
        for row in rows
    }

    assert len(indexed) == len(rows), (
        f"Duplicate example IDs in {path}"
    )

    return indexed


for split in SPLITS:

    predictions = {
        name: load_predictions(split, stage, model)
        for name, (stage, model) in CONFIGS.items()
    }

    reference = predictions["qwen_ft"]

    for name, rows in predictions.items():
        assert set(rows) == set(reference), (
            f"Example ID mismatch: {name}, {split}"
        )

    split_rows = []

    for example_id, ref in reference.items():

        row = {
            "example_id": example_id,
            "split": split,
            "city": ref["city"],
            "query_id": ref["query_id"],
            "negative_id": ref["negative_id"],
            "ground": ref["ground"],
            "candidate_a": ref["candidate_a"],
            "candidate_b": ref["candidate_b"],
            "label": ref["label"],
            "negative_type": ref["negative_type"],
            "negative_distance_m": ref["negative_distance_m"]
        }

        for name, indexed in predictions.items():

            pred = indexed[example_id]

            for field in [
                "label",
                "ground",
                "candidate_a",
                "candidate_b",
                "query_id",
                "negative_id"
            ]:

                assert pred[field] == ref[field], (
                    f"Mismatch: {example_id}, {name}, {field}"
                )

            value = pred["correct"]

            assert type(value) in (bool, int) and value in (0, 1), (
                f"Unexpected correctness value: {value!r}, "
                f"type={type(value).__name__}"
            )

            row[f"{name}_correct"] = bool(value)

            # Preserve the recorded prediction field.
            prediction = pred.get(
                "prediction",
                pred.get("predicted_label", pred.get("predicted"))
            )

            if prediction is None:
                # In this binary task, correctness and
                # ground truth uniquely determine the prediction.
                prediction = (
                    ref["label"]
                    if pred["correct"]
                    else (
                        "B" if ref["label"] == "A" else "A"
                    )
                )

            row[f"{name}_prediction"] = prediction

            for field in [
                "p_A",
                "p_B",
                "confidence",
                "entropy",
                "answer_token_mass",
                "latency_seconds"
            ]:

                row[f"{name}_{field}"] = pred.get(field)

        row["both_ft_wrong"] = (
            not row["qwen_ft_correct"]
            and not row["gemma_ft_correct"]
        )

        row["both_pt_wrong"] = (
            not row["qwen_pt_correct"]
            and not row["gemma_pt_correct"]
        )

        row["all_four_wrong"] = (
            row["both_ft_wrong"]
            and row["both_pt_wrong"]
        )

        row["recoverable_by_pretrained"] = (
            row["both_ft_wrong"]
            and not row["both_pt_wrong"]
        )

        row["four_checkpoint_oracle_correct"] = (
            not row["all_four_wrong"]
        )

        if row["both_ft_wrong"]:

            q = row["qwen_pt_correct"]
            g = row["gemma_pt_correct"]

            if q and g:
                category = "both_pretrained_correct"
            elif q:
                category = "only_pretrained_qwen_correct"
            elif g:
                category = "only_pretrained_gemma_correct"
            else:
                category = "all_four_wrong"

            row["common_failure_category"] = category

        else:
            row["common_failure_category"] = None

        split_rows.append(row)

    frame = pd.DataFrame(split_rows)

    common = frame[frame["both_ft_wrong"]].copy()

    summaries.append({
        "split": split,
        "examples": len(frame),
        "both_finetuned_wrong": len(common),
        "both_pretrained_wrong": int(
            frame["both_pt_wrong"].sum()
        ),
        "recoverable_by_pretrained": int(
            frame["recoverable_by_pretrained"].sum()
        ),
        "all_four_wrong": int(
            frame["all_four_wrong"].sum()
        ),
        "four_checkpoint_oracle_pct": (
            100 * frame[
                "four_checkpoint_oracle_correct"
            ].mean()
        )
    })

    common.to_csv(
        OUTPUT / f"{split}_common_failures.csv",
        index=False
    )

    all_examples.extend(split_rows)


all_frame = pd.DataFrame(all_examples)

common = all_frame[
    all_frame["both_ft_wrong"]
].copy()

all_four_wrong = all_frame[
    all_frame["all_four_wrong"]
].copy()

recoverable = all_frame[
    all_frame["recoverable_by_pretrained"]
].copy()

# Verify previously reported experimental counts.

assert len(all_frame) == 1457
assert len(common) == 28

expected = {
    "sydney_test": 4,
    "singapore_test": 17,
    "captown_test": 7
}

assert (
    common.groupby("split").size().to_dict()
    == expected
)

all_frame.to_csv(
    OUTPUT / "all_four_checkpoint_predictions.csv",
    index=False
)

common.to_csv(
    OUTPUT / "all_common_finetuned_failures.csv",
    index=False
)

common.to_json(
    OUTPUT / "all_common_finetuned_failures.jsonl",
    orient="records",
    lines=True
)

all_four_wrong.to_csv(
    OUTPUT / "persistent_all_four_failures.csv",
    index=False
)

recoverable.to_csv(
    OUTPUT / "common_failures_recoverable_by_pretrained.csv",
    index=False
)

summary = pd.DataFrame(summaries)

summary.to_csv(
    OUTPUT / "four_checkpoint_summary.csv",
    index=False
)

print("\n=== COMMON FAILURE SUMMARY ===")

print(summary.round(4).to_string(index=False))

print("\n=== COMMON FAILURE CATEGORIES ===")

print(
    common["common_failure_category"]
    .value_counts()
    .to_string()
)

print("\n=== COMMON FAILURE EXAMPLE DETAILS ===")

print(
    common[[
        "example_id",
        "city",
        "negative_type",
        "negative_distance_m",
        "label",
        "qwen_pt_prediction",
        "qwen_ft_prediction",
        "gemma_pt_prediction",
        "gemma_ft_prediction",
        "qwen_ft_confidence",
        "gemma_ft_confidence",
        "common_failure_category"
    ]].round(4).to_string(index=False)
)

print("\n=== OVERALL FOUR-CHECKPOINT ORACLE ===")

print("Total test examples:", len(all_frame))
print("Both fine-tuned wrong:", len(common))
print("All four checkpoints wrong:", len(all_four_wrong))
print("Recoverable using pretrained:", len(recoverable))

print(
    "Four-checkpoint oracle accuracy:",
    round(
        100 * all_frame[
            "four_checkpoint_oracle_correct"
        ].mean(),
        4
    )
)

print("\n[OK] Results saved to:", OUTPUT)

