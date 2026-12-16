import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import binomtest
from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    average_precision_score
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--scope",
    choices=["validation", "all_test"],
    default="validation"
)

args = parser.parse_args()

ROOT = Path(os.environ["CVGL_ROOT"])

SOURCE = (
    ROOT / "results/vlm/analysis"
    / "order_robustness" / args.scope
)

OUTPUT = (
    ROOT / "results/vlm/analysis"
    / "selective_inference" / args.scope
)

OUTPUT.mkdir(parents=True, exist_ok=True)

CONFIGS = [
    "qwen_pretrained",
    "qwen_finetuned",
    "gemma_pretrained",
    "gemma_finetuned"
]

frames = {}

for name in CONFIGS:

    frame = pd.read_csv(
        SOURCE / f"{name}_predictions.csv"
    )

    assert frame["example_id"].is_unique

    frames[name] = frame.set_index("example_id")

reference = frames["qwen_finetuned"]
ids = reference.index

assert len(ids) == (
    208 if args.scope == "validation" else 1457
)

for name in CONFIGS:

    frame = frames[name]

    assert set(frame.index) == set(ids)

    frame = frame.reindex(ids)

    for col in [
        "label",
        "ground",
        "candidate_a",
        "candidate_b"
    ]:
        assert frame[col].equals(reference[col])

    frames[name] = frame


labels = reference["label"].to_numpy()

target = (labels == "A").astype(int)

original = {
    name: frame["original_p_A"].to_numpy()
    for name, frame in frames.items()
}

symmetric = {
    name: frame["symmetric_p_A"].to_numpy()
    for name, frame in frames.items()
}

cost_original = {
    name: frame["original_latency_seconds"].to_numpy()
    for name, frame in frames.items()
}

cost_symmetric = {
    name: frame["two_pass_latency_seconds"].to_numpy()
    for name, frame in frames.items()
}

primary = original["qwen_finetuned"]

primary_confidence = np.maximum(
    primary, 1 - primary
)

primary_correct = (
    (primary >= 0.5).astype(int) == target
)

assert primary_correct.sum() == (
    204 if args.scope == "validation" else 1394
)

adapted = [
    "qwen_finetuned",
    "gemma_finetuned"
]

results = []

per_example = pd.DataFrame({
    "example_id": ids,
    "label": labels,
    "city": reference["city"].to_numpy()
})


def fuse(probabilities, names):

    return np.mean(
        [probabilities[n] for n in names],
        axis=0
    )


def total_cost(costs, names):

    return np.sum(
        [costs[n] for n in names],
        axis=0
    )


def evaluate(name, p, latency, passes):

    p = np.asarray(p, dtype=float)

    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    predicted = (p >= 0.5).astype(int)

    correct = predicted == target

    confidence = np.maximum(p, 1 - p)

    errors = (~correct).astype(int)

    corrected = int(
        (~primary_correct & correct).sum()
    )

    introduced = int(
        (primary_correct & ~correct).sum()
    )

    true_p = np.where(target == 1, p, 1-p)

    ece = 0.0

    bins = np.minimum(
        (confidence * 10).astype(int), 9
    )

    for b in range(10):

        mask = bins == b

        if mask.any():

            ece += mask.mean() * abs(
                correct[mask].mean()
                - confidence[mask].mean()
            )

    both_classes = len(np.unique(errors)) == 2

    result = {
        "method": name,
        "correct": int(correct.sum()),
        "accuracy_pct": 100 * correct.mean(),
        "gain_pp": 100 * (
            correct.mean()
            - primary_correct.mean()
        ),
        "macro_f1": f1_score(
            target,
            predicted,
            average="macro",
            zero_division=0
        ),
        "ece": ece,
        "brier": np.mean((p-target)**2),
        "nll": -np.log(
            np.clip(true_p, 1e-12, 1)
        ).mean(),
        "error_auroc": roc_auc_score(
            errors, 1-confidence
        ) if both_classes else np.nan,
        "error_auprc": average_precision_score(
            errors, 1-confidence
        ) if both_classes else np.nan,
        "corrected": corrected,
        "introduced": introduced,
        "mcnemar_p": binomtest(
            corrected,
            corrected + introduced,
            p=0.5
        ).pvalue if corrected + introduced else 1.0,
        "mean_passes": np.mean(passes),
        "mean_latency_ms": 1000*np.mean(latency),
        "p95_latency_ms": 1000*np.quantile(
            latency, 0.95
        ),
        "exact_ties": int((p == 0.5).sum())
    }

    results.append(result)

    per_example[f"{name}_latency_ms"] = (
        1000 * np.broadcast_to(latency, p.shape)
    )

    per_example[f"{name}_passes"] = (
        np.broadcast_to(passes, p.shape)
    )

    per_example[f"{name}_p_A"] = p
    per_example[f"{name}_correct"] = correct.astype(int)


# Individual model baselines.

for name in CONFIGS:

    evaluate(
        name + "_original",
        original[name],
        cost_original[name],
        1
    )

    evaluate(
        name + "_symmetric",
        symmetric[name],
        cost_symmetric[name],
        2
    )


# Unconditional fusion baselines.

adapted_original = fuse(original, adapted)
adapted_symmetric = fuse(symmetric, adapted)

all_original = fuse(original, CONFIGS)
all_symmetric = fuse(symmetric, CONFIGS)

evaluate(
    "adapted_original_fusion",
    adapted_original,
    total_cost(cost_original, adapted),
    2
)

evaluate(
    "adapted_symmetric_fusion",
    adapted_symmetric,
    total_cost(cost_symmetric, adapted),
    4
)

evaluate(
    "all_checkpoint_original_fusion",
    all_original,
    total_cost(cost_original, CONFIGS),
    4
)

evaluate(
    "all_checkpoint_symmetric_fusion",
    all_symmetric,
    total_cost(cost_symmetric, CONFIGS),
    8
)


# Confidence-gated selective policies.
# Decisions use confidence, not ground truth.

gate_results = []

alternatives = {
    "qwen_symmetric": (
        symmetric["qwen_finetuned"],
        cost_symmetric["qwen_finetuned"],
        2
    ),
    "adapted_symmetric_fusion": (
        adapted_symmetric,
        total_cost(cost_symmetric, adapted),
        4
    ),
    "all_checkpoint_symmetric_fusion": (
        all_symmetric,
        total_cost(cost_symmetric, CONFIGS),
        8
    )
}

for threshold in [0.90, 0.95, 0.99]:

    flagged = primary_confidence < threshold

    gate_results.append({
        "threshold": threshold,
        "flagged_examples": int(flagged.sum()),
        "flagged_pct": 100*flagged.mean(),
        "original_errors_flagged": int(
            (flagged & ~primary_correct).sum()
        ),
        "original_errors_missed": int(
            (~flagged & ~primary_correct).sum()
        )
    })

    for name, (p, cost, passes) in alternatives.items():

        selected_p = np.where(
            flagged, p, primary
        )

        selected_cost = np.where(
            flagged,
            cost,
            cost_original["qwen_finetuned"]
        )

        selected_passes = np.where(
            flagged, passes, 1
        )

        evaluate(
            f"gate_{threshold}_{name}",
            selected_p,
            selected_cost,
            selected_passes
        )


summary = pd.DataFrame(results)

gates = pd.DataFrame(gate_results)

summary.to_csv(
    OUTPUT / "policy_comparison.csv",
    index=False
)

gates.to_csv(
    OUTPUT / "gate_diagnostics.csv",
    index=False
)

per_example.to_csv(
    OUTPUT / "policy_predictions.csv",
    index=False
)

print("\n=== PRACTICAL INFERENCE POLICIES ===")

print(
    summary[[
        "method",
        "correct",
        "accuracy_pct",
        "gain_pp",
        "corrected",
        "introduced",
        "ece",
        "brier",
        "nll",
        "mean_passes",
        "mean_latency_ms"
    ]].round(4).to_string(index=False)
)

print("\n=== CONFIDENCE GATE DIAGNOSTICS ===")

print(
    gates.round(4).to_string(index=False)
)

print("\n[OK] Results saved to:", OUTPUT)

