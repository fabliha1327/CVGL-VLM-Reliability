import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from vlm_common import calculate_metrics

ROOT = Path("/gscratch/fsarwar/CVGL/results/vlm")
OUTPUT = ROOT / "analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

MODELS = ["qwen", "gemma"]

SPLITS = [
    "sydney_test",
    "singapore_test",
    "captown_test"
]

performance = []
transitions = []
architecture_overlap = []

predictions = {}


def read_json(path):

    with open(path) as f:
        return json.load(f)


def read_predictions(path):

    return pd.read_json(path, lines=True)


def pair_predictions(before, after):

    paired = before.merge(
        after,
        on="example_id",
        suffixes=("_before", "_after"),
        validate="one_to_one"
    )

    assert len(paired) == len(before) == len(after)

    for field in [
        "label",
        "ground",
        "candidate_a",
        "candidate_b",
        "query_id",
        "negative_id"
    ]:

        assert (
            paired[f"{field}_before"]
            == paired[f"{field}_after"]
        ).all(), f"Mismatch in {field}"

    return paired


def analyze_transitions(before, after):

    paired = pair_predictions(before, after)

    old = paired["correct_before"].astype(bool)
    new = paired["correct_after"].astype(bool)

    preserved = int((old & new).sum())
    corrected = int((~old & new).sum())
    introduced = int((old & ~new).sum())
    persistent = int((~old & ~new).sum())

    discordant = corrected + introduced

    p_value = (
        binomtest(
            corrected,
            discordant,
            p=0.5
        ).pvalue
        if discordant else 1.0
    )

    paired["transition"] = np.select(
        [
            old & new,
            ~old & new,
            old & ~new
        ],
        [
            "preserved_success",
            "corrected_failure",
            "introduced_failure"
        ],
        default="persistent_failure"
    )

    result = {
        "examples": len(paired),
        "preserved_success": preserved,
        "corrected_failure": corrected,
        "introduced_failure": introduced,
        "persistent_failure": persistent,
        "net_corrected": corrected - introduced,
        "correction_rate": (
            corrected / (corrected + persistent)
            if corrected + persistent else None
        ),
        "damage_rate": (
            introduced / (introduced + preserved)
            if introduced + preserved else None
        ),
        "mcnemar_exact_p": p_value
    }

    return result, paired


for model in MODELS:

    pooled_before = []
    pooled_after = []

    base_root = ROOT / "baselines" / model
    tuned_root = ROOT / "finetuned" / model

    for split in SPLITS:

        before_metrics = read_json(
            base_root / f"{split}_metrics.json"
        )

        after_metrics = read_json(
            tuned_root / f"{split}_metrics.json"
        )

        assert (
            before_metrics["manifest_sha256"]
            == after_metrics["manifest_sha256"]
        ), "Manifest mismatch"

        before = read_predictions(
            base_root / f"{split}_predictions.jsonl"
        )

        after = read_predictions(
            tuned_root / f"{split}_predictions.jsonl"
        )

        assert len(before) == before_metrics["examples"]
        assert len(after) == after_metrics["examples"]

        predictions[(model, "pretrained", split)] = before
        predictions[(model, "finetuned", split)] = after

        pooled_before.append(before)
        pooled_after.append(after)

        for stage, metrics, frame in [
            ("pretrained", before_metrics, before),
            ("finetuned", after_metrics, after)
        ]:

            performance.append({
                "model": model,
                "stage": stage,
                "split": split,
                "examples": metrics["examples"],
                "correct": metrics["correct"],
                "accuracy_pct": 100 * metrics["accuracy"],
                "macro_precision": metrics["macro_precision"],
                "macro_recall": metrics["macro_recall"],
                "macro_f1": metrics["macro_f1"],
                "ece": metrics["ece_10_bins"],
                "brier": metrics["brier_score"],
                "nll": metrics["binary_nll"],
                "mean_confidence": metrics["mean_confidence"],
                "error_auroc": metrics["error_detection_auroc"],
                "error_auprc": metrics["error_detection_auprc"],
                "answer_mass": metrics["mean_answer_token_mass"],
                "mean_latency_ms": (
                    1000 * metrics["mean_latency_seconds"]
                ),
                "median_latency_ms": (
                    1000 * metrics["median_latency_seconds"]
                ),
                "p95_latency_ms": (
                    1000 * frame["latency_seconds"].quantile(0.95)
                ),
                "p99_latency_ms": (
                    1000 * frame["latency_seconds"].quantile(0.99)
                ),
                "total_seconds": metrics["total_seconds"],
                "throughput_examples_sec": (
                    metrics["examples"] / metrics["total_seconds"]
                ),
                "peak_gpu_memory_gib": (
                    metrics["peak_gpu_memory_gib"]
                ),
                "nearby_accuracy": (
                    metrics["accuracy_by_negative_type"]
                    ["nearby"]["accuracy"]
                ),
                "distant_accuracy": (
                    metrics["accuracy_by_negative_type"]
                    ["distant"]["accuracy"]
                )
            })

        result, paired = analyze_transitions(
            before, after
        )

        transitions.append({
            "model": model,
            "split": split,
            **result
        })

        paired.to_csv(
            OUTPUT / f"{model}_{split}_paired.csv",
            index=False
        )

    # Pool the three held-out domains.

    before_all = pd.concat(
        pooled_before,
        ignore_index=True
    )

    after_all = pd.concat(
        pooled_after,
        ignore_index=True
    )

    result, paired = analyze_transitions(
        before_all,
        after_all
    )

    transitions.append({
        "model": model,
        "split": "all_test",
        **result
    })

    paired.to_csv(
        OUTPUT / f"{model}_all_test_paired.csv",
        index=False
    )

    # Recompute pooled reliability metrics from
    # individual predictions, rather than averaging
    # the per-city ECE or AUROC values.

    for stage, frame in [
        ("pretrained", before_all),
        ("finetuned", after_all)
    ]:

        metrics = calculate_metrics(
            frame.to_dict("records")
        )

        with open(
            OUTPUT / f"{model}_{stage}_pooled_metrics.json",
            "w"
        ) as f:

            json.dump(metrics, f, indent=2)


# Compare the two architectures on identical examples.

for stage in ["pretrained", "finetuned"]:

    for split in SPLITS:

        qwen = predictions[
            ("qwen", stage, split)
        ]

        gemma = predictions[
            ("gemma", stage, split)
        ]

        paired = pair_predictions(qwen, gemma)

        q = paired["correct_before"].astype(bool)
        g = paired["correct_after"].astype(bool)

        both_correct = int((q & g).sum())
        qwen_only = int((q & ~g).sum())
        gemma_only = int((~q & g).sum())
        both_wrong = int((~q & ~g).sum())

        architecture_overlap.append({
            "stage": stage,
            "split": split,
            "examples": len(paired),
            "both_correct": both_correct,
            "qwen_only_correct": qwen_only,
            "gemma_only_correct": gemma_only,
            "both_wrong": both_wrong,
            "oracle_accuracy_pct": (
                100 * (1 - both_wrong / len(paired))
            )
        })


performance = pd.DataFrame(performance)
transitions = pd.DataFrame(transitions)
architecture_overlap = pd.DataFrame(
    architecture_overlap
)

# Holm correction for the six per-city
# pretrained-versus-finetuned comparisons.

mask = transitions["split"] != "all_test"

p = transitions.loc[
    mask,
    "mcnemar_exact_p"
].to_numpy()

order = np.argsort(p)
m = len(p)

adjusted = np.maximum.accumulate(
    (m - np.arange(m)) * p[order]
)

holm = np.empty(m)
holm[order] = np.minimum(adjusted, 1.0)

transitions.loc[
    mask,
    "mcnemar_holm_p"
] = holm

performance.to_csv(
    OUTPUT / "performance_comparison.csv",
    index=False
)

transitions.to_csv(
    OUTPUT / "failure_transitions.csv",
    index=False
)

architecture_overlap.to_csv(
    OUTPUT / "architecture_overlap.csv",
    index=False
)

print("\n=== ACCURACY AND RELIABILITY ===")

print(
    performance[[
        "model",
        "stage",
        "split",
        "correct",
        "accuracy_pct",
        "macro_f1",
        "ece",
        "brier",
        "nll",
        "error_auroc",
        "error_auprc"
    ]].round(4).to_string(index=False)
)

print("\n=== COMPUTATIONAL PERFORMANCE ===")

print(
    performance[[
        "model",
        "stage",
        "split",
        "mean_latency_ms",
        "median_latency_ms",
        "p95_latency_ms",
        "p99_latency_ms",
        "throughput_examples_sec",
        "peak_gpu_memory_gib"
    ]].round(4).to_string(index=False)
)

print("\n=== ADAPTATION FAILURE TRANSITIONS ===")

print(
    transitions.round(6).to_string(index=False)
)

print("\n=== ARCHITECTURE FAILURE OVERLAP ===")

print(
    architecture_overlap.round(4).to_string(index=False)
)

print("\n[OK] Results saved to:", OUTPUT)

