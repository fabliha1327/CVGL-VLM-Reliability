import argparse
import importlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

analysis = importlib.import_module(
    "11_risk_coverage_calibration"
)

ROOT = Path(os.environ["CVGL_ROOT"])
BASE = ROOT / "results/vlm/analysis"

SOURCE = (
    BASE / "risk_coverage/all_test"
    / "analysis_input.csv"
)

OUTPUT = BASE / "bootstrap/all_test"

OUTPUT.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--replicates", type=int, default=1000
)

parser.add_argument(
    "--block-meters", type=float, default=1000
)

parser.add_argument(
    "--resampling",
    choices=["spatial", "iid"],
    default="spatial"
)

args = parser.parse_args()

assert args.replicates > 0
assert args.block_meters > 0

SEED = 42

CONFIGS = analysis.CONFIGS

PRIMARY = analysis.PRIMARY
SELECTED = analysis.SELECTED
EXPLORATORY = analysis.EXPLORATORY

METHODS = [
    config + "_" + stage
    for config in CONFIGS
    for stage in ["original", "symmetric"]
] + [
    "adapted_original_fusion",
    "adapted_symmetric_fusion",
    SELECTED,
    EXPLORATORY
]

frame = pd.read_csv(SOURCE)

assert len(frame) == 1457
assert frame["example_id"].is_unique

rng = np.random.default_rng(SEED)


def assign_spatial_blocks(frame):

    result = frame.copy()

    result["longitude"] = np.nan
    result["latitude"] = np.nan
    result["block_id"] = ""

    for city, group in result.groupby("city"):

        metadata = (
            ROOT / "datasets/CVCities"
            / city / city / "img_info.csv"
        )

        if not metadata.is_file():

            raise FileNotFoundError(
                f"City metadata not found: {metadata}"
            )

        meta = pd.read_csv(
            metadata,
            header=None,
            dtype=str
        )

        assert meta.shape[1] == 6, (
            f"Unexpected metadata format: {metadata}"
        )

        meta.columns = [
            "id",
            "longitude",
            "latitude",
            "city",
            "satellite",
            "panorama"
        ]

        meta["ground_name"] = meta[
            "panorama"
        ].map(lambda x: Path(x).name)

        meta["longitude"] = pd.to_numeric(
            meta["longitude"], errors="raise"
        )

        meta["latitude"] = pd.to_numeric(
            meta["latitude"], errors="raise"
        )

        coordinates = meta[[
            "ground_name",
            "longitude",
            "latitude"
        ]].drop_duplicates()

        assert coordinates[
            "ground_name"
        ].is_unique, (
            f"Ambiguous panorama filenames: {city}"
        )

        lookup = coordinates.set_index(
            "ground_name"
        )

        names = group["ground"].map(
            lambda x: Path(x).name
        )

        matched = lookup.reindex(
            names.to_numpy()
        )

        if matched.isna().any().any():

            missing = names[
                ~names.isin(lookup.index)
            ]

            raise RuntimeError(
                f"Unmatched coordinates in {city}: "
                f"{missing.head().tolist()}"
            )

        lon = matched[
            "longitude"
        ].to_numpy()

        lat = matched[
            "latitude"
        ].to_numpy()

        assert np.all(np.abs(lon) <= 180)
        assert np.all(np.abs(lat) <= 90)

        earth_radius = 6371000.0

        lon0 = np.deg2rad(lon.mean())
        lat0 = np.deg2rad(lat.mean())

        x = earth_radius * (
            np.deg2rad(lon)-lon0
        ) * np.cos(lat0)

        y = earth_radius * (
            np.deg2rad(lat)-lat0
        )

        block_x = np.floor(
            x / args.block_meters
        ).astype(int)

        block_y = np.floor(
            y / args.block_meters
        ).astype(int)

        block_ids = [
            f"{city}_{bx}_{by}"
            for bx, by in zip(block_x, block_y)
        ]

        result.loc[
            group.index, "longitude"
        ] = lon

        result.loc[
            group.index, "latitude"
        ] = lat

        result.loc[
            group.index, "block_id"
        ] = block_ids

    assert result["block_id"].ne("").all()

    return result


if args.resampling == "spatial":

    frame = assign_spatial_blocks(frame)

else:

    # Explicit IID fallback, never silently selected.
    # One example per resampling block.

    frame["block_id"] = frame["example_id"]


block_summary = frame.groupby("city").agg(
    examples=("example_id", "size"),
    blocks=("block_id", "nunique")
).reset_index()

block_summary.to_csv(
    OUTPUT / f"{args.resampling}_block_summary.csv",
    index=False
)

frame[[
    "example_id", "city", "block_id"
]].to_csv(
    OUTPUT / f"{args.resampling}_block_assignments.csv",
    index=False
)

print("\n=== BOOTSTRAP DESIGN ===")
print("Resampling:", args.resampling)
print("Replicates:", args.replicates)
print("Seed:", SEED)
print(block_summary.to_string(index=False))

if args.resampling == "spatial":

    if (block_summary["blocks"] < 10).any():

        print(
            "[WARNING] At least one city has fewer "
            "than 10 spatial blocks. Its intervals "
            "may be unstable."
        )


target = (
    frame["label"] == "A"
).astype(int).to_numpy()

probabilities = {
    method: frame[
        method + "_p_A"
    ].to_numpy(dtype=float)
    for method in METHODS
}

correctness = {
    method: (
        (p >= 0.5).astype(int) == target
    ).astype(float)
    for method, p in probabilities.items()
}

consistency = {
    config: frame[
        config + "_consistency"
    ].to_numpy(dtype=float)
    for config in CONFIGS
}

instability = {
    config: frame[
        config + "_instability"
    ].to_numpy(dtype=float)
    for config in CONFIGS
}

city_indices = {
    city: group.index.to_numpy()
    for city, group in frame.groupby("city")
}

city_blocks = {}

for city, group in frame.groupby("city"):

    city_blocks[city] = [
        block.index.to_numpy()
        for _, block in group.groupby("block_id")
    ]


def evaluate(indices, full=False):

    metrics = {}

    y = target[indices]

    for method in METHODS:

        p = probabilities[method][indices]

        metrics[
            f"{method}|accuracy"
        ] = correctness[
            method
        ][indices].mean()

        if full:

            values = analysis.basic_metrics(p, y)

            for metric in [
                "ece", "brier", "nll", "aurc",
                "error_auroc", "error_auprc"
            ]:

                metrics[
                    f"{method}|{metric}"
                ] = values[metric]

    for config in CONFIGS:

        metrics[
            f"{config}|physical_consistency"
        ] = consistency[config][indices].mean()

        metrics[
            f"{config}|mean_order_instability"
        ] = instability[config][indices].mean()

        if full:

            original = config + "_original"

            errors = 1-correctness[
                original
            ][indices]

            scores = instability[
                config
            ][indices]

            if len(np.unique(errors)) == 2:

                order_auc = roc_auc_score(
                    errors, scores
                )

                order_ap = average_precision_score(
                    errors, scores
                )

            else:

                order_auc = np.nan
                order_ap = np.nan

            metrics[
                f"{config}|order_auroc"
            ] = order_auc

            metrics[
                f"{config}|order_auprc"
            ] = order_ap

            metrics[
                f"{config}|delta_order_vs_conf_auroc"
            ] = order_auc - metrics[
                f"{original}|error_auroc"
            ]

            metrics[
                f"{config}|delta_order_vs_conf_auprc"
            ] = order_ap - metrics[
                f"{original}|error_auprc"
            ]

    for model in ["qwen", "gemma"]:

        pt = model + "_pretrained"
        ft = model + "_finetuned"

        metrics[
            f"{model}|delta_adaptation_accuracy"
        ] = (
            metrics[f"{ft}_original|accuracy"]
            - metrics[f"{pt}_original|accuracy"]
        )

        for metric in [
            "physical_consistency",
            "mean_order_instability"
        ]:

            metrics[
                f"{model}|delta_adaptation_{metric}"
            ] = (
                metrics[f"{ft}|{metric}"]
                - metrics[f"{pt}|{metric}"]
            )

    for method in [
        SELECTED,
        EXPLORATORY,
        "adapted_original_fusion",
        "adapted_symmetric_fusion",
        "qwen_finetuned_symmetric"
    ]:

        metrics[
            f"{method}|delta_accuracy_vs_primary"
        ] = (
            metrics[f"{method}|accuracy"]
            - metrics[f"{PRIMARY}|accuracy"]
        )

        if full:

            for metric in ["ece", "brier", "nll"]:

                metrics[
                    f"{method}|delta_{metric}_vs_primary"
                ] = (
                    metrics[f"{method}|{metric}"]
                    - metrics[f"{PRIMARY}|{metric}"]
                )

    return metrics


groups = {
    "pooled": np.arange(len(frame)),
    **city_indices
}

estimates = {
    group: evaluate(
        indices, full=(group == "pooled")
    )
    for group, indices in groups.items()
}

samples = {
    group: {
        metric: []
        for metric in values
    }
    for group, values in estimates.items()
}


for replicate in range(args.replicates):

    sampled = {}

    for city, blocks in city_blocks.items():

        chosen = rng.integers(
            0,
            len(blocks),
            size=len(blocks)
        )

        sampled[city] = np.concatenate([
            blocks[i] for i in chosen
        ])

    sampled["pooled"] = np.concatenate(
        list(sampled.values())
    )

    for group, indices in sampled.items():

        values = evaluate(
            indices,
            full=(group == "pooled")
        )

        for metric, value in values.items():

            samples[group][metric].append(
                float(value)
            )

    if (
        (replicate+1) % 100 == 0
        or replicate+1 == args.replicates
    ):

        print(
            f"Bootstrap: {replicate+1}/"
            f"{args.replicates}"
        )


records = []

for group, metrics in estimates.items():

    for key, estimate in metrics.items():

        values = np.asarray(
            samples[group][key], dtype=float
        )

        valid = values[np.isfinite(values)]

        if len(valid):

            lower, upper = np.quantile(
                valid, [0.025, 0.975]
            )

        else:

            lower, upper = np.nan, np.nan

        name, metric = key.split("|", 1)

        records.append({
            "domain": group,
            "method": name,
            "metric": metric,
            "estimate": estimate,
            "ci_lower": lower,
            "ci_upper": upper,
            "valid_replicates": len(valid),
            "total_replicates": args.replicates,
            "resampling": args.resampling
        })


results = pd.DataFrame(records)

destination = (
    OUTPUT
    / f"{args.resampling}_confidence_intervals.csv"
)

results.to_csv(
    destination,
    index=False
)

configuration = {
    "seed": SEED,
    "replicates": args.replicates,
    "resampling": args.resampling,
    "block_meters": (
        args.block_meters
        if args.resampling == "spatial"
        else None
    ),
    "confidence_level": 0.95,
    "interval_method": "percentile",
    "paired": True,
    "stratified_by_city": True
}

with open(
    OUTPUT / f"{args.resampling}_config.json",
    "w"
) as f:

    json.dump(
        configuration,
        f,
        indent=2
    )

print("\n=== POOLED ACCURACY INTERVALS ===")

print(
    results[
        (results["domain"] == "pooled")
        &
        (results["metric"] == "accuracy")
    ][[
        "method",
        "estimate",
        "ci_lower",
        "ci_upper"
    ]].round(5).to_string(index=False)
)

print("\n=== PAIRED ADAPTATION AND POLICY DIFFERENCES ===")

print(
    results[
        (results["domain"] == "pooled")
        &
        results["metric"].str.startswith("delta")
    ][[
        "method",
        "metric",
        "estimate",
        "ci_lower",
        "ci_upper",
        "valid_replicates"
    ]].round(5).to_string(index=False)
)

print("\n[OK] Bootstrap results saved:", destination)

