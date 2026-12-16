import os
import json
import importlib
from pathlib import Path

import numpy as np
import pandas as pd


# Reuse the exact risk-coverage implementation
# from Experiment 11, including tie handling.

analysis = importlib.import_module(
    "11_risk_coverage_calibration"
)

ROOT = Path(os.environ["CVGL_ROOT"])
BASE = ROOT / "results/vlm/analysis"

ORDER = BASE / "order_robustness"
BOOTSTRAP = BASE / "bootstrap/all_test"
OUTPUT = BASE / "combined_uncertainty"

OUTPUT.mkdir(parents=True, exist_ok=True)

CONFIGS = [
    "qwen_pretrained",
    "qwen_finetuned",
    "gemma_pretrained",
    "gemma_finetuned"
]

SIGNALS = [
    "confidence",
    "order",
    "combined"
]

SEED = 42
REPLICATES = 5000
ALPHA = 0.05

# Four checkpoints, two paired comparisons each.
N_COMPARISONS = 8

rng = np.random.default_rng(SEED)


def load_scope(scope):

    frames = {}

    for config in CONFIGS:

        frame = pd.read_csv(
            ORDER / scope
            / f"{config}_predictions.csv"
        )

        assert frame["example_id"].is_unique

        frames[config] = frame.set_index(
            "example_id"
        )

    reference = frames["qwen_finetuned"]

    ids = reference.index

    expected = (
        208 if scope == "validation"
        else 1457
    )

    assert len(ids) == expected

    result = pd.DataFrame({
        "example_id": ids,
        "city": reference["city"].to_numpy(),
        "label": reference["label"].to_numpy()
    })

    target = (
        result["label"] == "A"
    ).astype(int).to_numpy()

    for config, frame in frames.items():

        assert set(frame.index) == set(ids)

        frame = frame.reindex(ids)

        for column in [
            "label",
            "city",
            "ground",
            "candidate_a",
            "candidate_b"
        ]:

            assert frame[column].equals(
                reference[column]
            )

        p = frame["original_p_A"].to_numpy(
            dtype=float
        )

        errors = (
            (p >= 0.5).astype(int) != target
        ).astype(int)

        confidence = np.maximum(p, 1-p)

        u_conf = 1-confidence

        u_order = frame[
            "order_instability"
        ].to_numpy(dtype=float)

        u_combined = (
            2*u_conf + u_order
        ) / 2

        for score in [
            u_conf, u_order, u_combined
        ]:

            assert np.isfinite(score).all()

            assert (
                (score >= 0)
                & (score <= 1)
            ).all()

        result[f"{config}_error"] = errors

        result[f"{config}_confidence"] = u_conf

        result[f"{config}_order"] = u_order

        result[f"{config}_combined"] = u_combined

    return result


def calculate_aurc(errors, uncertainty):

    _, risk = analysis.risk_curve(
        errors, uncertainty
    )

    return float(risk.mean())


def evaluate_group(frame, domain, scope):

    records = []

    for config in CONFIGS:

        errors = frame[
            f"{config}_error"
        ].to_numpy()

        values = {}

        for signal in SIGNALS:

            uncertainty = frame[
                f"{config}_{signal}"
            ].to_numpy()

            values[signal] = calculate_aurc(
                errors, uncertainty
            )

        best_individual = min(
            values["confidence"],
            values["order"]
        )

        records.append({
            "scope": scope,
            "domain": domain,
            "config": config,
            "examples": len(frame),
            "errors": int(errors.sum()),

            "confidence_aurc":
                values["confidence"],

            "order_aurc":
                values["order"],

            "combined_aurc":
                values["combined"],

            "delta_combined_vs_confidence":
                values["combined"]
                - values["confidence"],

            "delta_combined_vs_order":
                values["combined"]
                - values["order"],

            "relative_reduction_vs_confidence_pct":
                100 * (
                    values["confidence"]
                    - values["combined"]
                ) / values["confidence"]
                if values["confidence"] > 0
                else np.nan,

            "relative_reduction_vs_best_pct":
                100 * (
                    best_individual
                    - values["combined"]
                ) / best_individual
                if best_individual > 0
                else np.nan,

            "combined_best":
                values["combined"]
                < best_individual
        })

    return records


# -------------------------------------------------
# PART 1: Validation and geographic comparison
# -------------------------------------------------

test = load_scope("all_test")
validation = load_scope("validation")

assert test[
    "qwen_finetuned_error"
].sum() == 63

assert validation[
    "qwen_finetuned_error"
].sum() == 4

records = []

records.extend(
    evaluate_group(
        validation,
        "sydney_validation",
        "validation"
    )
)

records.extend(
    evaluate_group(
        test,
        "pooled",
        "all_test"
    )
)

for city, frame in test.groupby("city"):

    records.extend(
        evaluate_group(
            frame,
            city,
            "all_test"
        )
    )

summary = pd.DataFrame(records)

summary.to_csv(
    OUTPUT / "combined_uncertainty_comparison.csv",
    index=False
)

columns = [
    "domain",
    "config",
    "examples",
    "errors",
    "confidence_aurc",
    "order_aurc",
    "combined_aurc",
    "relative_reduction_vs_confidence_pct",
    "combined_best"
]

print("\n=== VALIDATION-SET REPLICATION ===")

print(
    summary[
        summary["scope"] == "validation"
    ][columns].round(6).to_string(index=False)
)

print("\n=== POOLED TEST COMPARISON ===")

print(
    summary[
        summary["domain"] == "pooled"
    ][columns].round(6).to_string(index=False)
)

print("\n=== CITY-WISE COMPARISON ===")

print(
    summary[
        (summary["scope"] == "all_test")
        & (summary["domain"] != "pooled")
    ][columns].round(6).to_string(index=False)
)


# -------------------------------------------------
# PART 2: Reuse the E14 spatial bootstrap design
# -------------------------------------------------

with open(
    BOOTSTRAP / "spatial_config.json"
) as f:

    spatial_config = json.load(f)

assert spatial_config["resampling"] == "spatial"
assert spatial_config["block_meters"] == 1000

assignments = pd.read_csv(
    BOOTSTRAP / "spatial_block_assignments.csv"
)

assert assignments["example_id"].is_unique

assert set(assignments["example_id"]) == set(
    test["example_id"]
)

test = test.merge(
    assignments,
    on=["example_id", "city"],
    validate="one_to_one"
)

assert len(test) == 1457
assert test["block_id"].notna().all()

test = test.reset_index(drop=True)

block_summary = test.groupby("city").agg(
    examples=("example_id", "size"),
    blocks=("block_id", "nunique")
).reset_index()

assert block_summary["blocks"].sum() == 246

print("\n=== SPATIAL BOOTSTRAP DESIGN ===")
print("Replicates:", REPLICATES)
print("Seed:", SEED)
print("Block size: 1000 meters")
print(block_summary.to_string(index=False))

city_blocks = {}

for city, group in test.groupby("city"):

    city_blocks[city] = [
        block.index.to_numpy()
        for _, block in group.groupby(
            "block_id"
        )
    ]


# Store arrays once for efficient resampling.

errors = {
    config: test[
        f"{config}_error"
    ].to_numpy()
    for config in CONFIGS
}

scores = {
    config: {
        signal: test[
            f"{config}_{signal}"
        ].to_numpy()
        for signal in SIGNALS
    }
    for config in CONFIGS
}


def paired_differences(indices):

    result = {}

    for config in CONFIGS:

        e = errors[config][indices]

        values = {
            signal: calculate_aurc(
                e,
                scores[config][signal][indices]
            )
            for signal in SIGNALS
        }

        result[
            f"{config}|combined_vs_confidence"
        ] = (
            values["combined"]
            - values["confidence"]
        )

        result[
            f"{config}|combined_vs_order"
        ] = (
            values["combined"]
            - values["order"]
        )

    return result


point_estimates = paired_differences(
    np.arange(len(test))
)

samples = {
    key: np.empty(REPLICATES)
    for key in point_estimates
}


# Identical sampled blocks for all checkpoints
# and all uncertainty signals.

for replicate in range(REPLICATES):

    sampled = []

    for city, blocks in city_blocks.items():

        selected = rng.integers(
            0,
            len(blocks),
            size=len(blocks)
        )

        sampled.extend(
            blocks[i] for i in selected
        )

    indices = np.concatenate(sampled)

    differences = paired_differences(
        indices
    )

    for key, value in differences.items():

        samples[key][replicate] = value

    if (
        (replicate+1) % 500 == 0
        or replicate+1 == REPLICATES
    ):

        print(
            f"Bootstrap: {replicate+1}"
            f"/{REPLICATES}"
        )


# -------------------------------------------------
# PART 3: Confidence intervals and multiplicity
# -------------------------------------------------

results = []

# Bonferroni-adjusted percentile intervals:
# 1 - 0.05/8 = 99.375% per comparison.

adjusted_alpha = ALPHA / N_COMPARISONS

for key, estimate in point_estimates.items():

    values = samples[key]

    assert np.isfinite(values).all()

    lower, upper = np.quantile(
        values,
        [ALPHA/2, 1-ALPHA/2]
    )

    adjusted_lower, adjusted_upper = np.quantile(
        values,
        [
            adjusted_alpha/2,
            1-adjusted_alpha/2
        ]
    )

    config, comparison = key.split("|")

    if adjusted_upper < 0:

        interpretation = "improvement_supported"

    elif adjusted_lower > 0:

        interpretation = "degradation_supported"

    else:

        interpretation = "inconclusive"

    results.append({
        "config": config,
        "comparison": comparison,
        "estimate": estimate,
        "ci95_lower": lower,
        "ci95_upper": upper,

        "bonferroni_lower": adjusted_lower,
        "bonferroni_upper": adjusted_upper,

        "unadjusted_improvement_supported":
            upper < 0,

        "adjusted_improvement_supported":
            adjusted_upper < 0,

        "interpretation": interpretation,

        "replicates": REPLICATES
    })

results = pd.DataFrame(results)

results.to_csv(
    OUTPUT / "paired_aurc_confidence_intervals.csv",
    index=False
)

pd.DataFrame(samples).to_csv(
    OUTPUT / "paired_aurc_bootstrap_samples.csv",
    index=False
)

configuration = {
    "seed": SEED,
    "replicates": REPLICATES,
    "resampling": "paired_city_stratified_spatial",
    "block_meters": 1000,
    "blocks": 246,
    "nominal_confidence_level": 0.95,
    "multiple_comparisons": N_COMPARISONS,
    "adjustment": "bonferroni",
    "adjusted_per_comparison_confidence_level":
        1-adjusted_alpha,
    "combined_score":
        "(2 * confidence_uncertainty + order_instability) / 2",
    "weights_optimized": False,
    "independent_confirmation": False,
    "tie_handling":
        "expected risk within tied uncertainty groups"
}

with open(
    OUTPUT / "experiment_config.json", "w"
) as f:

    json.dump(configuration, f, indent=2)

print("\n=== PAIRED AURC CONFIDENCE INTERVALS ===")

print(
    results[[
        "config",
        "comparison",
        "estimate",
        "ci95_lower",
        "ci95_upper",
        "bonferroni_lower",
        "bonferroni_upper",
        "interpretation"
    ]].round(7).to_string(index=False)
)

print("\n=== SUMMARY ===")

for scope, group in summary.groupby("domain"):

    print(
        scope,
        "| Combined best:",
        int(group["combined_best"].sum()),
        "/", len(group)
    )

print(
    "Unadjusted supported improvements:",
    int(
        results[
            "unadjusted_improvement_supported"
        ].sum()
    ),
    "/", N_COMPARISONS
)

print(
    "Bonferroni-supported improvements:",
    int(
        results[
            "adjusted_improvement_supported"
        ].sum()
    ),
    "/", N_COMPARISONS
)

print("\n[OK] Results saved to:", OUTPUT)

