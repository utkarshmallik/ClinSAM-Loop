"""Figures for the online stream: running Dice, alpha over time, example images."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SAM_COLOUR = "#7a7a7a"
SAMBOX_COLOUR = "#e08a1e"
OURS_COLOUR = "#1f6fb4"


def running_mean(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.cumsum(x) / np.arange(1, len(x) + 1)


def plot_running_dice(per_seed_rows: dict, out: Path, title: str) -> Path:
    """Running mean Dice vs image index: SAM, SAM cut to its boxes, ours. Mean over seeds, band = min-max."""
    fig, ax = plt.subplots(figsize=(7, 4))
    n = min(len(r) for r in per_seed_rows.values())
    for key, colour, label in (("sam_dice", SAM_COLOUR, "SAM alone (whole mask, as AuxOL)"),
                               ("sambox_dice", SAMBOX_COLOUR, "SAM alone, cut to boxes (= ours at alpha 1)"),
                               ("ours_dice", OURS_COLOUR, "ClinSAM-Loop")):
        if key not in next(iter(per_seed_rows.values()))[0]:
            continue
        curves = np.array([running_mean([r[key] for r in rows])[:n] for rows in per_seed_rows.values()])
        x = np.arange(1, n + 1)
        ax.plot(x, curves.mean(0), color=colour, label=label, lw=2)
        if len(curves) > 1:
            ax.fill_between(x, curves.min(0), curves.max(0), color=colour, alpha=0.2, lw=0)
    ax.set_xlabel("Image index in the stream")
    ax.set_ylabel("Running mean Dice")
    k = len(per_seed_rows)
    ax.set_title(f"{title}\n(line = mean of {k} stream order{'s' if k > 1 else ''}"
                 f"{', band = min-max' if k > 1 else ''})", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", title="Legend", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_alpha(rows: list[dict], out: Path, title: str) -> Path:
    """Alpha used for each image (1 = SAM only, 0 = U-Net only)."""
    fig, ax = plt.subplots(figsize=(7, 3))
    a = [r["alpha"] for r in rows]
    ax.plot(np.arange(1, len(a) + 1), a, color=OURS_COLOUR, lw=1, label="alpha used (mean over the image's boxes)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Image index in the stream")
    ax.set_ylabel("alpha")
    ax.set_title(f"{title}: alpha = 1 means SAM only, 0 means U-Net only", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", title="Legend", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_examples(examples: list[dict], out: Path, title: str) -> Path:
    """Rows of (image, ground truth, SAM, SAM cut to boxes, ours), with each Dice in the titles."""
    n = len(examples)
    fig, axes = plt.subplots(n, 5, figsize=(15, 3 * n), squeeze=False)
    colours = {1: "#ffd400", 2: "#ff4d4d", 3: "#ff9d2e", 4: "#33dd66"}
    for r, ex in enumerate(examples):
        panels = [(ex["image"], "Image"), (ex["gt"], "Ground truth"),
                  (ex["sam"], f"SAM alone (Dice {ex['sam_dice']:.3f})"),
                  (ex["sambox"], f"SAM cut to boxes (Dice {ex['sambox_dice']:.3f})"),
                  (ex["ours"], f"ClinSAM-Loop (Dice {ex['ours_dice']:.3f})")]
        for c, (img, name) in enumerate(panels):
            ax = axes[r, c]
            if img.ndim == 2:
                ax.imshow(ex["image"])
                if img.any():
                    ax.contour(img, levels=[0.5], colors=[colours[c]], linewidths=2.2)
            else:
                ax.imshow(img)
            ax.set_title(f"{name}\n{ex['name']}" if c == 0 else name, fontsize=8)
            ax.axis("off")
    fig.suptitle(f"{title}\nLegend: yellow = ground truth, red = SAM alone, orange = SAM cut to boxes, "
                 "green = ClinSAM-Loop", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out
