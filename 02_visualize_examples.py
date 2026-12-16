import json
from pathlib import Path

from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/gscratch/fsarwar/CVGL")
MANIFESTS = ROOT / "results/vlm/manifests"
OUTPUT = ROOT / "results/vlm/dataset_examples"

OUTPUT.mkdir(parents=True, exist_ok=True)

for split in [
    "train",
    "validation",
    "sydney_test",
    "singapore_test",
    "captown_test"
]:

    with open(MANIFESTS / f"{split}.jsonl") as f:

        rows = [
            json.loads(line)
            for line in f
        ]

    # Show both negative categories if available.

    nearby = [
        r for r in rows
        if r["negative_type"] == "nearby"
    ]

    distant = [
        r for r in rows
        if r["negative_type"] == "distant"
    ]

    examples = nearby[:3] + distant[:3]

    fig, axes = plt.subplots(
        len(examples), 3,
        figsize=(12, 3.2 * len(examples)),
        squeeze=False
    )

    for i, row in enumerate(examples):

        paths = [
            row["ground"],
            row["candidate_a"],
            row["candidate_b"]
        ]

        titles = [
            (
                f"Ground query\n"
                f"{row['negative_type']} negative, "
                f"{row['negative_distance_m']:.0f} m"
            ),
            (
                "Candidate A"
                + (" - Correct" if row["label"] == "A" else "")
            ),
            (
                "Candidate B"
                + (" - Correct" if row["label"] == "B" else "")
            )
        ]

        for j, path in enumerate(paths):

            with Image.open(path) as img:
                axes[i, j].imshow(img.convert("RGB"))

            axes[i, j].set_title(titles[j])
            axes[i, j].axis("off")

    fig.suptitle(
        f"CV-Cities: {split}",
        fontsize=16
    )

    fig.tight_layout()

    destination = OUTPUT / f"{split}_examples.png"

    fig.savefig(
        destination,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("[OK]", destination)

