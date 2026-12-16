import os
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

ROOT = Path(os.environ["CVGL_ROOT"])
BASE = ROOT / "results/vlm/analysis"

ORDER = BASE / "order_robustness/all_test"
POLICY = BASE / "selective_inference/all_test"
OUTPUT = BASE / "risk_coverage/all_test"

OUTPUT.mkdir(parents=True, exist_ok=True)

CONFIGS = [
    "qwen_pretrained",
    "qwen_finetuned",
    "gemma_pretrained",
    "gemma_finetuned"
]

PRIMARY = "qwen_finetuned_original"

SELECTED = "gate_0.99_adapted_symmetric_fusion"
EXPLORATORY = "gate_0.99_all_checkpoint_symmetric_fusion"

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300
})


def calibration(p, target):

    confidence = np.maximum(p, 1-p)

    correct = (
        (p >= 0.5).astype(int) == target
    )

    bins = np.minimum(
        (confidence * 10).astype(int), 9
    )

    records = []

    for b in range(10):

        mask = bins == b

        if mask.any():

            records.append({
                "bin": b,
                "count": int(mask.sum()),
                "confidence": confidence[mask].mean(),
                "accuracy": correct[mask].mean()
            })

    ece = sum(
        r["count"] / len(p)
        * abs(r["accuracy"] - r["confidence"])
        for r in records
    )

    return ece, records


def risk_curve(errors, uncertainty):

    errors = np.asarray(errors, dtype=float)
    uncertainty = np.asarray(uncertainty, dtype=float)

    order = np.argsort(
        uncertainty, kind="stable"
    )

    scores = uncertainty[order]
    ranked_errors = errors[order]

    # Average within tied uncertainty groups.
    # This avoids arbitrary example-ID tie breaking.

    _, starts, counts = np.unique(
        scores,
        return_index=True,
        return_counts=True
    )

    group_errors = np.add.reduceat(
        ranked_errors, starts
    ) / counts

    expected_errors = np.repeat(
        group_errors, counts
    )

    accepted = np.arange(1, len(errors)+1)

    coverage = accepted / len(errors)

    risk = np.cumsum(
        expected_errors
    ) / accepted

    return coverage, risk


def basic_metrics(p, target):

    p = np.asarray(p, dtype=float)

    correct = (
        (p >= 0.5).astype(int) == target
    )

    confidence = np.maximum(p, 1-p)

    errors = (~correct).astype(int)

    ece, bins = calibration(p, target)

    _, risk = risk_curve(
        errors, 1-confidence
    )

    true_p = np.where(
        target == 1, p, 1-p
    )

    both_classes = len(np.unique(errors)) == 2

    return {
        "correct": int(correct.sum()),
        "accuracy": correct.mean(),
        "ece": ece,
        "brier": np.mean((p-target)**2),
        "nll": -np.log(
            np.clip(true_p, 1e-12, 1)
        ).mean(),
        "aurc": risk.mean(),
        "error_auroc": roc_auc_score(
            errors, 1-confidence
        ) if both_classes else np.nan,
        "error_auprc": average_precision_score(
            errors, 1-confidence
        ) if both_classes else np.nan
    }


def save_figure(fig, name):

    for extension in ["png", "svg"]:

        fig.savefig(
            OUTPUT / f"{name}.{extension}",
            bbox_inches="tight",
            facecolor="white"
        )

    plt.close(fig)

    print("[OK] Figure:", name)


def main():

    frames = {}

    for config in CONFIGS:

        frame = pd.read_csv(
            ORDER / f"{config}_predictions.csv"
        )

        assert frame["example_id"].is_unique

        frames[config] = frame.set_index(
            "example_id"
        )

    reference = frames["qwen_finetuned"]

    ids = reference.index

    assert len(ids) == 1457

    data = {
        "example_id": ids,
        "city": reference["city"].to_numpy(),
        "label": reference["label"].to_numpy(),
        "ground": reference["ground"].to_numpy()
    }

    for config, frame in frames.items():

        assert set(frame.index) == set(ids)

        frame = frame.reindex(ids)

        for column in [
            "label", "ground", "city",
            "candidate_a", "candidate_b"
        ]:

            assert frame[column].equals(
                reference[column]
            )

        data[f"{config}_instability"] = (
            frame["order_instability"].to_numpy()
        )

        data[f"{config}_consistency"] = (
            frame["physically_consistent"].to_numpy()
        )

        data[f"{config}_swapped_correct"] = (
            frame["swapped_correct"].to_numpy()
        )

    policies = pd.read_csv(
        POLICY / "policy_predictions.csv"
    ).set_index("example_id")

    assert policies.index.is_unique
    assert set(policies.index) == set(ids)

    policies = policies.reindex(ids)

    assert policies["label"].equals(
        reference["label"]
    )

    methods = [
        col[:-4]
        for col in policies.columns
        if col.endswith("_p_A")
    ]

    for method in methods:

        for suffix in [
            "_p_A", "_latency_ms", "_passes"
        ]:

            column = method + suffix

            assert column in policies.columns, column

            data[column] = policies[column].to_numpy()

    combined = pd.DataFrame(data)

    target = (
        combined["label"] == "A"
    ).astype(int).to_numpy()

    primary_p = combined[
        PRIMARY + "_p_A"
    ].to_numpy()

    assert (
        (primary_p >= 0.5).astype(int)
        == target
    ).sum() == 1394

    combined.to_csv(
        OUTPUT / "analysis_input.csv",
        index=False
    )

    groups = [("pooled", combined)]

    groups.extend(
        list(combined.groupby("city"))
    )

    summary = []
    order_summary = []
    risk_records = []
    calibration_records = []

    for group, frame in groups:

        y = (
            frame["label"] == "A"
        ).astype(int).to_numpy()

        for method in methods:

            p = frame[
                method + "_p_A"
            ].to_numpy()

            metrics = basic_metrics(p, y)

            summary.append({
                "domain": group,
                "examples": len(frame),
                "method": method,
                **metrics,
                "mean_latency_ms": frame[
                    method + "_latency_ms"
                ].mean(),
                "mean_passes": frame[
                    method + "_passes"
                ].mean()
            })

            _, bins = calibration(p, y)

            for record in bins:

                calibration_records.append({
                    "domain": group,
                    "method": method,
                    **record
                })

        for config in CONFIGS:

            p = frame[
                config + "_original_p_A"
            ].to_numpy()

            p_sym = frame[
                config + "_symmetric_p_A"
            ].to_numpy()

            errors = (
                (p >= 0.5).astype(int) != y
            ).astype(int)

            instability = frame[
                config + "_instability"
            ].to_numpy()

            consistency = frame[
                config + "_consistency"
            ].to_numpy()

            confidence = np.maximum(p, 1-p)

            order_summary.append({
                "domain": group,
                "config": config,
                "examples": len(frame),
                "original_accuracy": 1-errors.mean(),
                "swapped_accuracy": frame[
                    config + "_swapped_correct"
                ].mean(),
                "symmetric_accuracy": np.mean(
                    (p_sym >= 0.5).astype(int) == y
                ),
                "physical_consistency": consistency.mean(),
                "physical_flips": int(
                    len(frame)-consistency.sum()
                ),
                "mean_instability": instability.mean(),
                "confidence_auroc": roc_auc_score(
                    errors, 1-confidence
                ),
                "order_auroc": roc_auc_score(
                    errors, instability
                ),
                "confidence_auprc": average_precision_score(
                    errors, 1-confidence
                ),
                "order_auprc": average_precision_score(
                    errors, instability
                )
            })

            signals = {
                "confidence": 1-confidence,
                "order": instability
            }

            # Both scores are on [0,1].
            # Fixed equal-weight exploratory combination.
            signals["combined"] = (
                2*(1-confidence) + instability
            ) / 2

            for signal, score in signals.items():

                coverage, risk = risk_curve(
                    errors, score
                )

                record = {
                    "domain": group,
                    "config": config,
                    "signal": signal,
                    "aurc": risk.mean()
                }

                for fraction in [
                    0.50, 0.80, 0.90, 0.95, 1.0
                ]:

                    k = int(
                        np.ceil(
                            fraction*len(frame)
                        )
                    ) - 1

                    record[
                        f"risk_at_{int(100*fraction)}pct"
                    ] = risk[k]

                risk_records.append(record)

    summary = pd.DataFrame(summary)
    order_summary = pd.DataFrame(order_summary)
    risk_records = pd.DataFrame(risk_records)
    calibration_records = pd.DataFrame(
        calibration_records
    )

    summary.to_csv(
        OUTPUT / "domain_policy_metrics.csv",
        index=False
    )

    order_summary.to_csv(
        OUTPUT / "domain_order_robustness.csv",
        index=False
    )

    risk_records.to_csv(
        OUTPUT / "risk_coverage_metrics.csv",
        index=False
    )

    calibration_records.to_csv(
        OUTPUT / "calibration_bins.csv",
        index=False
    )

    # Figure 1: Risk-coverage curves for all models.

    fig, axes = plt.subplots(
        2, 2, figsize=(11, 8)
    )

    for ax, config in zip(
        axes.flat, CONFIGS
    ):

        p = combined[
            config + "_original_p_A"
        ].to_numpy()

        errors = (
            (p >= 0.5).astype(int) != target
        ).astype(int)

        uncertainty = 1-np.maximum(p, 1-p)

        instability = combined[
            config + "_instability"
        ].to_numpy()

        signals = {
            "Confidence": uncertainty,
            "Order instability": instability,
            "Combined": (
                2*uncertainty + instability
            ) / 2
        }

        for name, signal in signals.items():

            c, r = risk_curve(errors, signal)

            ax.plot(
                100*c, 100*r,
                label=name, linewidth=1.8
            )

        ax.axhline(
            100*errors.mean(),
            color="gray",
            linestyle=":",
            label="Random ranking (expected)"
        )

        ax.set_title(
            config.replace("_", " ").title()
        )

        ax.set_xlabel("Coverage (%)")
        ax.set_ylabel("Risk (%)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

    fig.tight_layout()

    save_figure(
        fig, "01_risk_coverage_all_models"
    )

    # Figure 2: Reliability diagrams.

    fig, axes = plt.subplots(
        2, 2, figsize=(10, 9)
    )

    for ax, config in zip(
        axes.flat, CONFIGS
    ):

        ax.plot(
            [0.5, 1], [0.5, 1],
            linestyle="--",
            color="gray",
            label="Perfect calibration"
        )

        for stage in [
            "original", "symmetric"
        ]:

            method = f"{config}_{stage}"

            p = combined[
                method + "_p_A"
            ].to_numpy()

            ece, records = calibration(
                p, target
            )

            ax.plot(
                [r["confidence"] for r in records],
                [r["accuracy"] for r in records],
                marker="o",
                label=f"{stage}, ECE={ece:.3f}"
            )

        ax.set_xlim(0.48, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Mean confidence")
        ax.set_ylabel("Empirical accuracy")

        ax.set_title(
            config.replace("_", " ").title()
        )

        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

    fig.tight_layout()

    save_figure(
        fig, "02_reliability_diagrams"
    )

    # Figure 3: Geographic robustness.

    table = order_summary.pivot(
        index="domain",
        columns="config",
        values="physical_consistency"
    ).reindex(columns=CONFIGS)

    ax = (100*table).plot(
        kind="bar",
        figsize=(11, 5),
        rot=0
    )

    ax.set_ylabel("Physical consistency (%)")
    ax.set_xlabel("Geographic domain")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8)

    save_figure(
        ax.figure, "03_domain_order_robustness"
    )

    # Figure 4: Accuracy-compute trade-off.

    pooled = summary[
        summary["domain"] == "pooled"
    ]

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.scatter(
        pooled["mean_latency_ms"],
        100*pooled["accuracy"],
        alpha=0.7
    )

    selected_names = {
        PRIMARY: "Qwen FT",
        SELECTED: "Selected adaptive fusion",
        EXPLORATORY: "Exploratory all-checkpoint gate",
        "adapted_original_fusion": "Two-pass FT fusion",
        "adapted_symmetric_fusion": "Four-pass FT fusion",
        "all_checkpoint_symmetric_fusion": "Eight-pass fusion"
    }

    for _, row in pooled.iterrows():

        if row["method"] in selected_names:

            ax.annotate(
                selected_names[row["method"]],
                (
                    row["mean_latency_ms"],
                    100*row["accuracy"]
                ),
                xytext=(5, 7),
                textcoords="offset points",
                fontsize=8
            )

    ax.set_xlabel(
        "Estimated inference-pass latency (ms)"
    )

    ax.set_ylabel("Accuracy (%)")
    ax.grid(alpha=0.2)

    save_figure(
        fig, "04_accuracy_cost_tradeoff"
    )

    # Figure 5: Confidence and instability distributions.

    fig, axes = plt.subplots(
        2, 2, figsize=(11, 8)
    )

    for ax, config in zip(
        axes.flat, CONFIGS
    ):

        p = combined[
            config + "_original_p_A"
        ].to_numpy()

        correct = (
            (p >= 0.5).astype(int) == target
        )

        instability = combined[
            config + "_instability"
        ].to_numpy()

        ax.hist(
            instability[correct],
            bins=np.linspace(0, 1, 21),
            density=True,
            alpha=0.6,
            label="Correct"
        )

        ax.hist(
            instability[~correct],
            bins=np.linspace(0, 1, 21),
            density=True,
            alpha=0.6,
            label="Incorrect"
        )

        ax.set_title(
            config.replace("_", " ").title()
        )

        ax.set_xlabel("Order instability")
        ax.set_ylabel("Density")
        ax.legend()

    fig.tight_layout()

    save_figure(
        fig, "05_instability_distributions"
    )

    print("\n=== POOLED RISK-COVERAGE ===")

    print(
        risk_records[
            risk_records["domain"] == "pooled"
        ].round(5).to_string(index=False)
    )

    print("\n=== GEOGRAPHIC ORDER ROBUSTNESS ===")

    print(
        order_summary.round(4).to_string(
            index=False
        )
    )

    print("\n=== SELECTED POLICIES BY CITY ===")

    print(
        summary[
            summary["method"].isin(
                [PRIMARY, SELECTED, EXPLORATORY]
            )
        ].round(4).to_string(index=False)
    )

    print("\n[OK] Results saved to:", OUTPUT)


if __name__ == "__main__":
    main()

