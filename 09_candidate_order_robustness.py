import argparse
import gc
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from peft import PeftModel
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from vlm_common import load_model, predict


ROOT = Path(
    os.environ.get(
        "CVGL_ROOT",
        "/gscratch/fsarwar/CVGL"
    )
)

RESULTS = ROOT / "results/vlm"
MANIFESTS = RESULTS / "manifests"
CHECKPOINTS = ROOT / "checkpoints/vlm"

ANSWER_IDS = {
    "qwen": {"A": 32, "B": 33},
    "gemma": {"A": 236776, "B": 236799}
}

parser = argparse.ArgumentParser()

parser.add_argument(
    "--scope",
    choices=["validation", "common_failures", "all_test"],
    default="validation"
)

args = parser.parse_args()

OUTPUT = (
    RESULTS / "analysis/order_robustness"
    / args.scope
)

OUTPUT.mkdir(parents=True, exist_ok=True)


def read_jsonl(path):

    with open(path) as f:

        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def save_json(path, data):

    with open(path, "w") as f:

        json.dump(data, f, indent=2)


def save_jsonl(path, rows):

    with open(path, "w") as f:

        for row in rows:

            f.write(json.dumps(row) + "\n")


def load_examples():

    if args.scope == "validation":

        rows = read_jsonl(
            MANIFESTS / "validation.jsonl"
        )

        assert len(rows) == 208

        return rows

    if args.scope == "all_test":

        rows = []

        for split in [
            "sydney_test",
            "singapore_test",
            "captown_test"
        ]:

            rows.extend(
                read_jsonl(
                    MANIFESTS / f"{split}.jsonl"
                )
            )

        assert len(rows) == 1457

        assert len({
            row["example_id"] for row in rows
        }) == 1457

        return rows

    common = read_jsonl(
        RESULTS
        / "analysis/common_failures"
        / "all_common_finetuned_failures.jsonl"
    )

    selected = {
        row["example_id"]
        for row in common
    }

    rows = []

    for split in [
        "sydney_test",
        "singapore_test",
        "captown_test"
    ]:

        rows.extend(
            row for row in read_jsonl(
                MANIFESTS / f"{split}.jsonl"
            )
            if row["example_id"] in selected
        )

    assert len(rows) == 28

    return rows


def opposite(label):

    assert label in ("A", "B")

    return "B" if label == "A" else "A"


def swap_candidates(row):

    swapped = dict(row)

    swapped["candidate_a"] = row["candidate_b"]
    swapped["candidate_b"] = row["candidate_a"]

    swapped["label"] = opposite(row["label"])

    return swapped


def binary_entropy(p):

    p = np.clip(p, 1e-12, 1 - 1e-12)

    return float(
        -p * np.log(p)
        - (1 - p) * np.log(1 - p)
    )


def safe_error_metrics(errors, scores):

    errors = np.asarray(errors, dtype=int)
    scores = np.asarray(scores, dtype=float)

    if len(np.unique(errors)) < 2:

        return {
            "auroc": None,
            "auprc": None
        }

    return {
        "auroc": float(
            roc_auc_score(errors, scores)
        ),
        "auprc": float(
            average_precision_score(errors, scores)
        )
    }


def probability_metrics(labels, probabilities):

    labels = np.asarray(labels)

    p = np.asarray(
        probabilities,
        dtype=float
    )

    target = (labels == "A").astype(float)

    predictions = np.where(
        p >= 0.5, "A", "B"
    )

    correct = predictions == labels

    confidence = np.maximum(p, 1 - p)

    true_probability = np.where(
        target == 1, p, 1 - p
    )

    ece = 0.0

    bins = np.minimum(
        (confidence * 10).astype(int),
        9
    )

    for b in range(10):

        mask = bins == b

        if mask.any():

            ece += (
                mask.mean()
                * abs(
                    correct[mask].mean()
                    - confidence[mask].mean()
                )
            )

    return {
        "correct": int(correct.sum()),
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "macro_f1": float(
            f1_score(
                labels,
                predictions,
                labels=["A", "B"],
                average="macro",
                zero_division=0
            )
        ),
        "ece": float(ece),
        "brier": float(
            np.mean((p - target) ** 2)
        ),
        "nll": float(
            -np.log(
                np.clip(
                    true_probability,
                    1e-12,
                    1.0
                )
            ).mean()
        ),
        "mean_confidence": float(
            confidence.mean()
        )
    }


@torch.inference_mode()
def evaluate_example(
    model,
    processor,
    row,
    answer_ids
):

    swapped_row = swap_candidates(row)

    original = predict(
        model,
        processor,
        row,
        answer_ids
    )

    swapped = predict(
        model,
        processor,
        swapped_row,
        answer_ids
    )

    # Map swapped probabilities back to the
    # original physical candidate identities.

    p_original = float(original["p_A"])
    p_swapped = float(swapped["p_B"])

    mapped_prediction = opposite(
        swapped["prediction"]
    )

    order_instability = abs(
        p_original - p_swapped
    )

    p_symmetric = (
        p_original + p_swapped
    ) / 2

    symmetric_prediction = (
        "A" if p_symmetric >= 0.5 else "B"
    )

    original_correct = bool(
        original["correct"]
    )

    swapped_correct = bool(
        swapped["correct"]
    )

    symmetric_correct = (
        symmetric_prediction == row["label"]
    )

    assert swapped_correct == (
        mapped_prediction == row["label"]
    )

    consistent = (
        original["prediction"]
        == mapped_prediction
    )

    if original_correct and swapped_correct:

        category = "both_orders_correct"

    elif original_correct:

        category = "original_only_correct"

    elif swapped_correct:

        category = "swapped_only_correct"

    else:

        category = "both_orders_wrong"

    return {
        **row,

        "original_prediction":
            original["prediction"],

        "swapped_prediction":
            swapped["prediction"],

        "swapped_mapped_prediction":
            mapped_prediction,

        "original_correct":
            int(original_correct),

        "swapped_correct":
            int(swapped_correct),

        "symmetric_prediction":
            symmetric_prediction,

        "symmetric_correct":
            int(symmetric_correct),

        "original_p_A":
            p_original,

        "original_p_B":
            float(original["p_B"]),

        "swapped_p_A":
            float(swapped["p_A"]),

        "swapped_p_B":
            float(swapped["p_B"]),

        "swapped_mapped_p_A":
            p_swapped,

        "symmetric_p_A":
            p_symmetric,

        "symmetric_p_B":
            1 - p_symmetric,

        "original_confidence":
            float(original["confidence"]),

        "swapped_confidence":
            float(swapped["confidence"]),

        "symmetric_confidence":
            max(p_symmetric, 1 - p_symmetric),

        "original_entropy":
            binary_entropy(p_original),

        "symmetric_entropy":
            binary_entropy(p_symmetric),

        "order_instability":
            order_instability,

        "physically_consistent":
            int(consistent),

        "symmetric_exact_tie":
            int(p_symmetric == 0.5),

        "order_category":
            category,

        "original_latency_seconds":
            float(original["latency_seconds"]),

        "swapped_latency_seconds":
            float(swapped["latency_seconds"]),

        "two_pass_latency_seconds":
            float(
                original["latency_seconds"]
                + swapped["latency_seconds"]
            ),

        "original_answer_mass":
            float(original["answer_token_mass"]),

        "swapped_answer_mass":
            float(swapped["answer_token_mass"])
    }


def summarize(frame):

    labels = frame["label"].to_numpy()

    original = probability_metrics(
        labels,
        frame["original_p_A"]
    )

    symmetric = probability_metrics(
        labels,
        frame["symmetric_p_A"]
    )

    old = frame["original_correct"].astype(bool)
    new = frame["symmetric_correct"].astype(bool)

    corrected = int((~old & new).sum())
    introduced = int((old & ~new).sum())

    discordant = corrected + introduced

    errors = (~old).astype(int)

    confidence_metrics = safe_error_metrics(
        errors,
        1 - frame["original_confidence"]
    )

    instability_metrics = safe_error_metrics(
        errors,
        frame["order_instability"]
    )

    symmetric_errors = (~new).astype(int)

    symmetric_uncertainty = safe_error_metrics(
        symmetric_errors,
        1 - frame["symmetric_confidence"]
    )

    # Empirical A-position preference across both
    # presentations of the same physical examples.

    a_rate = (
        (frame["original_prediction"] == "A").sum()
        + (frame["swapped_prediction"] == "A").sum()
    ) / (2 * len(frame))

    return {
        "examples": len(frame),

        "original_accuracy_pct":
            100 * original["accuracy"],

        "swapped_accuracy_pct":
            100 * frame["swapped_correct"].mean(),

        "symmetric_accuracy_pct":
            100 * symmetric["accuracy"],

        "symmetric_gain_pp":
            100 * (
                symmetric["accuracy"]
                - original["accuracy"]
            ),

        "physical_consistency_pct":
            100 * frame[
                "physically_consistent"
            ].mean(),

        "physical_flip_rate_pct":
            100 * (
                1 - frame[
                    "physically_consistent"
                ].mean()
            ),

        "mean_order_instability":
            float(frame["order_instability"].mean()),

        "mean_instability_correct":
            float(
                frame.loc[
                    old,
                    "order_instability"
                ].mean()
            ) if old.any() else None,

        "mean_instability_wrong":
            float(
                frame.loc[
                    ~old,
                    "order_instability"
                ].mean()
            ) if (~old).any() else None,

        "both_orders_correct":
            int(
                (frame["order_category"]
                 == "both_orders_correct").sum()
            ),

        "original_only_correct":
            int(
                (frame["order_category"]
                 == "original_only_correct").sum()
            ),

        "swapped_only_correct":
            int(
                (frame["order_category"]
                 == "swapped_only_correct").sum()
            ),

        "both_orders_wrong":
            int(
                (frame["order_category"]
                 == "both_orders_wrong").sum()
            ),

        "both_orders_predict_A":
            int(
                (
                    (frame["original_prediction"] == "A")
                    &
                    (frame["swapped_prediction"] == "A")
                ).sum()
            ),

        "both_orders_predict_B":
            int(
                (
                    (frame["original_prediction"] == "B")
                    &
                    (frame["swapped_prediction"] == "B")
                ).sum()
            ),

        "overall_A_position_rate_pct":
            float(100 * a_rate),

        "symmetric_corrected":
            corrected,

        "symmetric_introduced":
            introduced,

        "symmetric_exact_ties":
            int(frame["symmetric_exact_tie"].sum()),

        "mcnemar_p":
            float(
                binomtest(
                    corrected,
                    discordant,
                    p=0.5
                ).pvalue
            ) if discordant else 1.0,

        "original_f1":
            original["macro_f1"],

        "symmetric_f1":
            symmetric["macro_f1"],

        "original_ece":
            original["ece"],

        "symmetric_ece":
            symmetric["ece"],

        "original_brier":
            original["brier"],

        "symmetric_brier":
            symmetric["brier"],

        "original_nll":
            original["nll"],

        "symmetric_nll":
            symmetric["nll"],

        "confidence_error_auroc":
            confidence_metrics["auroc"],

        "confidence_error_auprc":
            confidence_metrics["auprc"],

        "instability_error_auroc":
            instability_metrics["auroc"],

        "instability_error_auprc":
            instability_metrics["auprc"],

        "symmetric_error_auroc":
            symmetric_uncertainty["auroc"],

        "symmetric_error_auprc":
            symmetric_uncertainty["auprc"],

        "original_mean_latency_ms":
            float(
                1000 * frame[
                    "original_latency_seconds"
                ].mean()
            ),

        "two_pass_mean_latency_ms":
            float(
                1000 * frame[
                    "two_pass_latency_seconds"
                ].mean()
            ),

        "two_pass_p95_latency_ms":
            float(
                1000 * frame[
                    "two_pass_latency_seconds"
                ].quantile(0.95)
            )
    }


rows = load_examples()

print("Evaluation scope:", args.scope)
print("Unique examples:", len(rows))
print("Measured predictions:", len(rows) * 8)

summaries = []

for model_key in ["qwen", "gemma"]:

    for stage in ["pretrained", "finetuned"]:

        print("\n" + "=" * 65)
        print("MODEL:", model_key)
        print("STAGE:", stage)
        print("=" * 65)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        model, processor = load_model(model_key)

        if stage == "finetuned":

            adapter = (
                CHECKPOINTS / "adapters"
                / model_key / "full/best"
            )

            print("Loading adapter:", adapter)

            model = PeftModel.from_pretrained(
                model,
                str(adapter),
                is_trainable=False
            )

        model.eval()

        answer_ids = ANSWER_IDS[model_key]

        # Check the previously verified answer IDs.

        for label, token_id in answer_ids.items():

            decoded = processor.tokenizer.decode(
                [token_id]
            ).strip()

            assert decoded == label, (
                f"Answer token mismatch: {decoded!r}"
            )

        print("Answer IDs:", answer_ids)

        print("Warm-up...")

        # One unmeasured original/swapped pair.

        evaluate_example(
            model,
            processor,
            rows[0],
            answer_ids
        )

        predictions = []

        for index, row in enumerate(rows, 1):

            result = evaluate_example(
                model,
                processor,
                row,
                answer_ids
            )

            predictions.append(result)

            if index % 25 == 0 or index == len(rows):

                print(
                    f"{model_key} | {stage} | "
                    f"{index}/{len(rows)}"
                )

        frame = pd.DataFrame(predictions)

        summary = {
            "model": model_key,
            "stage": stage,
            "scope": args.scope,
            **summarize(frame),
            "peak_gpu_memory_gib": float(
                torch.cuda.max_memory_allocated()
                / 1024**3
            )
        }

        prefix = f"{model_key}_{stage}"

        save_jsonl(
            OUTPUT / f"{prefix}_predictions.jsonl",
            predictions
        )

        frame.to_csv(
            OUTPUT / f"{prefix}_predictions.csv",
            index=False
        )

        save_json(
            OUTPUT / f"{prefix}_metrics.json",
            summary
        )

        summaries.append(summary)

        print(json.dumps(summary, indent=2))

        del model
        del processor

        gc.collect()
        torch.cuda.empty_cache()


summary_frame = pd.DataFrame(summaries)

summary_frame.to_csv(
    OUTPUT / "order_robustness_summary.csv",
    index=False
)

print("\n=== ORDER ROBUSTNESS AND ACCURACY ===")

print(
    summary_frame[[
        "model",
        "stage",
        "original_accuracy_pct",
        "swapped_accuracy_pct",
        "symmetric_accuracy_pct",
        "symmetric_gain_pp",
        "physical_consistency_pct",
        "mean_order_instability"
    ]].round(4).to_string(index=False)
)

print("\n=== ORDER-INDUCED FAILURE TRANSITIONS ===")

print(
    summary_frame[[
        "model",
        "stage",
        "both_orders_correct",
        "original_only_correct",
        "swapped_only_correct",
        "both_orders_wrong",
        "both_orders_predict_A",
        "both_orders_predict_B",
        "overall_A_position_rate_pct",
        "symmetric_corrected",
        "symmetric_introduced"
    ]].round(4).to_string(index=False)
)

print("\n=== UNCERTAINTY AND RELIABILITY ===")

print(
    summary_frame[[
        "model",
        "stage",
        "mean_instability_correct",
        "mean_instability_wrong",
        "confidence_error_auroc",
        "instability_error_auroc",
        "confidence_error_auprc",
        "instability_error_auprc",
        "original_ece",
        "symmetric_ece",
        "original_brier",
        "symmetric_brier",
        "original_nll",
        "symmetric_nll"
    ]].round(4).to_string(index=False)
)

print("\n=== COMPUTATIONAL COST ===")

print(
    summary_frame[[
        "model",
        "stage",
        "original_mean_latency_ms",
        "two_pass_mean_latency_ms",
        "two_pass_p95_latency_ms",
        "peak_gpu_memory_gib"
    ]].round(4).to_string(index=False)
)

print("\n[OK] Results saved to:", OUTPUT)

