import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(
    os.environ.get(
        "CVGL_ROOT",
        "/gscratch/fsarwar/CVGL"
    )
)

SOURCE = (
    ROOT / "results/vlm/analysis/common_failures"
)

OUTPUT = SOURCE / "visual_audit"
OUTPUT.mkdir(parents=True, exist_ok=True)

common = pd.read_csv(
    SOURCE / "all_common_finetuned_failures.csv"
)

persistent = pd.read_csv(
    SOURCE / "persistent_all_four_failures.csv"
)

recoverable = pd.read_csv(
    SOURCE /
    "common_failures_recoverable_by_pretrained.csv"
)

assert len(common) == 28
assert len(persistent) == 12
assert len(recoverable) == 16


def show_image(ax, path, title, color="black"):

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    with Image.open(path) as image:

        image = ImageOps.exif_transpose(
            image
        ).convert("RGB")

        ax.imshow(image)

    ax.set_title(
        title,
        fontsize=10,
        color=color,
        fontweight="bold"
    )

    ax.axis("off")


def prediction_text(row, name):

    prediction = row[f"{name}_prediction"]
    confidence = row[f"{name}_confidence"]

    return (
        f"{prediction} "
        f"({100 * confidence:.1f}%)"
    )


def draw_example(axes, row):

    label = row["label"]

    a_correct = label == "A"
    b_correct = label == "B"

    show_image(
        axes[0],
        row["ground"],
        (
            f'{row["example_id"]}\n'
            f'Ground panorama | '
            f'{row["negative_type"]} negative\n'
            f'{row["negative_distance_m"]:.1f} m'
        )
    )

    show_image(
        axes[1],
        row["candidate_a"],
        (
            "Candidate A - "
            + ("CORRECT" if a_correct else "INCORRECT")
        ),
        "green" if a_correct else "firebrick"
    )

    show_image(
        axes[2],
        row["candidate_b"],
        (
            "Candidate B - "
            + ("CORRECT" if b_correct else "INCORRECT")
        ),
        "green" if b_correct else "firebrick"
    )

    details = (
        f'Ground truth: {label} | '
        f'Qwen PT: {prediction_text(row, "qwen_pt")} | '
        f'Qwen FT: {prediction_text(row, "qwen_ft")}\n'
        f'Gemma PT: {prediction_text(row, "gemma_pt")} | '
        f'Gemma FT: {prediction_text(row, "gemma_ft")}\n'
        f'Category: {row["common_failure_category"]}'
    )

    axes[0].text(
        0.0,
        -0.10,
        details,
        transform=axes[0].transAxes,
        fontsize=9,
        verticalalignment="top",
        clip_on=False
    )


def create_contact_sheets(frame, name, per_page=3):

    folder = OUTPUT / name
    folder.mkdir(exist_ok=True)

    for start in range(0, len(frame), per_page):

        batch = frame.iloc[start:start + per_page]

        fig, axes = plt.subplots(
            len(batch),
            3,
            figsize=(16, 5.5 * len(batch)),
            squeeze=False,
            gridspec_kw={
                "width_ratios": [1.6, 1, 1]
            }
        )

        for index, (_, row) in enumerate(
            batch.iterrows()
        ):

            draw_example(axes[index], row)

        page = start // per_page + 1

        fig.suptitle(
            f"{name.replace('_', ' ').title()} "
            f"- Page {page}",
            fontsize=16,
            fontweight="bold"
        )

        fig.subplots_adjust(
            top=0.91,
            bottom=0.10,
            hspace=0.85,
            wspace=0.12
        )

        destination = (
            folder / f"page_{page:02d}.png"
        )

        fig.savefig(
            destination,
            dpi=160,
            bbox_inches="tight",
            facecolor="white"
        )

        plt.close(fig)

        print("[OK]", destination)


# Generate all common failure visualizations.

create_contact_sheets(
    common,
    "all_28_common_failures"
)

# Generate the 12 most challenging examples separately.

create_contact_sheets(
    persistent,
    "all_12_persistent_failures"
)

# Generate examples recoverable using pretrained models.

create_contact_sheets(
    recoverable,
    "all_16_recoverable_failures"
)


# Create a manual qualitative audit template.

audit = common[[
    "example_id",
    "city",
    "label",
    "negative_type",
    "negative_distance_m",
    "common_failure_category",
    "qwen_ft_confidence",
    "gemma_ft_confidence"
]].copy()

for column in [
    "ground_image_quality",
    "aerial_image_quality",
    "road_geometry",
    "intersection_structure",
    "building_similarity",
    "vegetation_similarity",
    "occlusion",
    "viewpoint_ambiguity",
    "suspected_label_issue",
    "primary_failure_hypothesis",
    "secondary_failure_hypothesis",
    "reviewer_notes"
]:

    audit[column] = ""

audit_path = OUTPUT / "manual_failure_audit.csv"

# Do not overwrite an existing manual annotation file.

if not audit_path.exists():

    audit.to_csv(
        audit_path,
        index=False
    )

    print("[OK] Audit template:", audit_path)


print("\n=== VISUALIZATION SUMMARY ===")

print("Common fine-tuned failures:", len(common))
print("All-four failures:", len(persistent))
print("Recoverable failures:", len(recoverable))

print("\n=== ALL-FOUR FAILURE LABEL DISTRIBUTION ===")

print(
    persistent["label"]
    .value_counts()
    .to_string()
)

print("\n=== ALL-FOUR FAILURE NEGATIVE TYPES ===")

print(
    persistent["negative_type"]
    .value_counts()
    .to_string()
)

print("\n=== HIGH-CONFIDENCE SHARED FAILURES ===")

high_confidence = (
    (common["qwen_ft_confidence"] >= 0.90)
    &
    (common["gemma_ft_confidence"] >= 0.90)
)

print(
    "Both models confidence >= 90%:",
    int(high_confidence.sum()),
    "/",
    len(common)
)

print("\n[OK] Visual audit saved to:", OUTPUT)

