from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "paper_figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "savefig.dpi": 300
})

PT = "#8BA3BC"
FT = "#176B87"
GREEN = "#287D63"
RED = "#C65D50"


def save(fig, name):
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(
            OUT / f"{name}.{ext}",
            bbox_inches="tight",
            facecolor="white"
        )
    plt.close(fig)
    print(f"[OK] {name}")


# ==================================================
# FIGURE: EFFECTS OF SUPERVISED ADAPTATION
# Values from the held-out evaluation and order audit
# ==================================================

labels = [
    "Qwen\nSYD", "Qwen\nSGP", "Qwen\nCPT",
    "Gemma\nSYD", "Gemma\nSGP", "Gemma\nCPT"
]

accuracy_pt = [92.56, 88.80, 90.40, 83.81, 75.60, 78.00]
accuracy_ft = [98.03, 94.00, 95.20, 96.72, 92.00, 94.20]

consistency_pt = [91.68, 86.20, 86.60, 75.05, 58.00, 60.40]
consistency_ft = [99.12, 97.20, 97.00, 96.28, 93.00, 94.80]

fig, axes = plt.subplots(
    1, 3, figsize=(13.5, 4),
    gridspec_kw={"width_ratios": [1.4, 1.4, 0.8]}
)

x = np.arange(len(labels))
w = 0.36

for ax, pt, ft, title in [
    (axes[0], accuracy_pt, accuracy_ft,
     "(a) Geographic verification accuracy"),
    (axes[1], consistency_pt, consistency_ft,
     "(b) Candidate-order consistency")
]:
    ax.bar(x - w/2, pt, w, color=PT, label="Pretrained")
    ax.bar(x + w/2, ft, w, color=FT, label="Fine-tuned")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage (%)")
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.axvline(2.5, color="gray", linestyle=":", alpha=0.5)

    for i, v in enumerate(ft):
        ax.text(i+w/2, v+1, f"{v:.1f}",
                ha="center", fontsize=7)

axes[0].legend(frameon=False, loc="lower left")

# Errors remaining after fine-tuning
persistent = np.array([32, 42])
introduced = np.array([31, 42])

axes[2].bar(
    ["Qwen", "Gemma"], persistent,
    color="#ABB5C1", label="Persistent"
)
axes[2].bar(
    ["Qwen", "Gemma"], introduced,
    bottom=persistent, color=RED,
    label="Newly introduced"
)

for i in range(2):
    axes[2].text(i, persistent[i]/2,
                 str(persistent[i]), ha="center")
    axes[2].text(i, persistent[i]+introduced[i]/2,
                 str(introduced[i]),
                 ha="center", color="white")

axes[2].set_ylim(0, 110)
axes[2].set_ylabel("Number of errors")
axes[2].set_title("(c) Residual errors", fontsize=11)
axes[2].legend(frameon=False, fontsize=8)
axes[2].grid(axis="y", alpha=0.2)
axes[2].set_axisbelow(True)

fig.text(
    0.5, 0.01,
    "SYD: Sydney | SGP: Singapore | CPT: Cape Town",
    ha="center", fontsize=9
)

fig.tight_layout(rect=[0, 0.05, 1, 1])
save(fig, "adaptation_effects")


# ==================================================
# FIGURE: CONFIDENCE-GUIDED SELECTIVE VERIFICATION
# Actual evaluated policy, not the future framework
# ==================================================

fig, ax = plt.subplots(figsize=(12, 6))
ax.set_xlim(0, 12)
ax.set_ylim(0, 6)
ax.axis("off")


def box(x, y, w, h, text, color="#EAF1F7",
        edge="#35556E", fontsize=10):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04",
        facecolor=color,
        edgecolor=edge,
        linewidth=1.4
    )
    ax.add_patch(patch)

    ax.text(
        x+w/2, y+h/2, text,
        ha="center", va="center",
        fontsize=fontsize
    )


def arrow(x1, y1, x2, y2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="->",
            color="#334155", lw=1.5
        )
    )


box(0.3, 4.5, 2.1, 0.9,
    "Ground panorama\n+ candidates A and B")

box(3.0, 4.5, 2.3, 0.9,
    "Primary inference\nQwen FT (original)")

box(6.0, 4.5, 2.5, 0.9,
    "Confidence gate\nC = max(pA, pB)")

box(9.4, 4.5, 2.2, 0.9,
    "Retain original answer\n1 inference pass",
    "#E6F3EB", GREEN)

arrow(2.4, 4.95, 3.0, 4.95)
arrow(5.3, 4.95, 6.0, 4.95)
arrow(8.5, 4.95, 9.4, 4.95)

ax.text(8.95, 5.19, "C >= 0.99",
        ha="center", fontsize=9)

ax.text(10.5, 4.12, "1,324 examples (90.87%)",
        ha="center", fontsize=9, color=GREEN)

arrow(7.25, 4.5, 7.25, 3.6)

ax.text(7.5, 4.0, "C < 0.99",
        fontsize=9, ha="left")

box(4.0, 2.15, 6.5, 1.4,
    "Three additional inference passes\n"
    "Qwen FT (swapped) | Gemma FT (original) | "
    "Gemma FT (swapped)",
    "#FFF2DF", "#B18437")

ax.text(7.25, 1.92, "133 flagged examples (9.13%)",
        ha="center", fontsize=9)

box(4.5, 0.55, 3.6, 0.95,
    "Remap and average all four\n"
    "physical-candidate probabilities",
    "#EAF1F7")

box(9.0, 0.55, 2.6, 0.95,
    "Verified prediction\n4 inference passes",
    "#E6F3EB", GREEN)

arrow(7.25, 2.15, 6.3, 1.5)
arrow(8.1, 1.025, 9.0, 1.025)

ax.text(
    0.35, 2.7,
    "Held-out results\n\n"
    "Accuracy: 95.68% -> 96.36%\n"
    "18 errors corrected\n"
    "8 new errors introduced\n"
    "Mean passes: 1.274",
    ha="left", va="center", fontsize=10,
    bbox=dict(facecolor="#F8FAFC",
              edgecolor="#CBD5E1", pad=10)
)

ax.set_title(
    "Compute-Aware Selective Verification",
    fontsize=14, fontweight="bold", pad=12
)

save(fig, "selective_verification")

print("Manuscript figures saved in:", OUT)
