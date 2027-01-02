"""Per-image analysis of the Sprint 1 streams, for the result analysis document (deliverable 8).

    python scripts/analyse_results.py [--results results]

Reads the per-image CSVs that run_stream.py wrote and saves results/analysis/summary.json and one
figure (results/analysis/gain_by_difficulty.png). Nothing here re-runs a model: it only summarises
files that already exist, so every number in the documents can be traced to results/.

What it computes, per stream:
- how many images ClinSAM-Loop improved, left unchanged (|gain| < 0.001) or made worse, vs SAM cut
  to its boxes (the fair baseline: our output at alpha = 1);
- the mean gain in three phases of the stream (first 100 images, 100-499, 500 onwards);
- the mean gain by difficulty: images where SAM is already good (Dice >= 0.95), fair (0.90-0.95)
  and poor (< 0.90);
- single-box vs multi-box images;
- a paired Wilcoxon signed-rank test (ours vs SAM in boxes, per image) and a bootstrap 95%
  confidence interval of the mean gain (10,000 resamples, fixed seed).

With several stream orders, the headline statistics ("mean_over_orders") use ONE value per image:
the image's gain averaged over the orders. Pooling the orders would count each image once per order
and overstate the evidence. Per-order statistics are kept as a secondary check.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

TIE = 1e-3          # |gain| below this counts as "unchanged"
BANDS = [("good (SAM >= 0.95)", 0.95, 1.01), ("fair (0.90-0.95)", 0.90, 0.95), ("poor (< 0.90)", -1, 0.90)]
PHASES = [("images 1-100", 0, 100), ("images 101-500", 100, 500), ("images 501+", 500, 10**9)]


def bootstrap_ci(x: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def analyse(df: pd.DataFrame) -> dict:
    gain = (df["ours_dice"] - df["sambox_dice"]).to_numpy()
    out = {
        "n_images": int(len(df)),
        "mean_sambox_dice": float(df["sambox_dice"].mean()),
        "mean_ours_dice": float(df["ours_dice"].mean()),
        "mean_gain": float(gain.mean()),
        "median_gain": float(np.median(gain)),
        "gain_ci95": bootstrap_ci(gain),
        "improved": int((gain > TIE).sum()),
        "unchanged": int((np.abs(gain) <= TIE).sum()),
        "worse": int((gain < -TIE).sum()),
        "largest_gain": float(gain.max()),
        "largest_loss": float(gain.min()),
        "images_losing_over_0.05": int((gain < -0.05).sum()),
    }
    nz = gain[np.abs(gain) > 0]
    out["wilcoxon_p"] = float(wilcoxon(nz).pvalue) if len(nz) >= 10 else None
    if "t" in df:
        t = df["t"].to_numpy()
        out["by_phase"] = {name: {"n": int(((t >= a) & (t < b)).sum()),
                                  "mean_gain": float(gain[(t >= a) & (t < b)].mean())}
                           for name, a, b in PHASES if ((t >= a) & (t < b)).any()}
    sb = df["sambox_dice"].to_numpy()
    out["by_difficulty"] = {name: {"n": int(((sb >= lo) & (sb < hi)).sum()),
                                   "mean_sambox": float(sb[(sb >= lo) & (sb < hi)].mean()),
                                   "mean_gain": float(gain[(sb >= lo) & (sb < hi)].mean())}
                            for name, lo, hi in BANDS if ((sb >= lo) & (sb < hi)).any()}
    nb = df["n_boxes"].to_numpy()
    out["by_boxes"] = {name: {"n": int(m.sum()), "mean_gain": float(gain[m].mean())}
                       for name, m in (("one box", nb == 1), ("two or more boxes", nb >= 2)) if m.any()}
    return out


def mean_over_orders(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """One row per image: metrics averaged over stream orders (the same images in each order)."""
    key = ["dataset", "name"] if "dataset" in frames[0] else ["name"]
    cols = ["sambox_dice", "ours_dice", "n_boxes"]
    stacked = pd.concat([f[key + cols] for f in frames])
    out = stacked.groupby(key, as_index=False)[cols].mean()
    assert len(out) == len(frames[0]), "stream orders do not contain the same images"
    return out


def seeds_of(folder: Path) -> list[Path]:
    return sorted(folder.glob("seed*_per_image.csv"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results", type=Path)
    args = ap.parse_args()
    res = args.results
    summary: dict = {"tie_threshold": TIE, "streams": {}, "external": {}}

    for folder in sorted(p for p in (res / "stream").glob("*/*") if p.is_dir()):
        key = f"{folder.parent.name}/{folder.name}"
        files = seeds_of(folder)
        per_seed = {p.name.split("_")[0]: analyse(pd.read_csv(p)) for p in files}
        summary["streams"][key] = per_seed
        if len(files) > 1:
            summary.setdefault("mean_over_orders", {})[key] = analyse(mean_over_orders([pd.read_csv(p) for p in files]))
        ext_files: dict = {}
        for p in sorted(folder.glob("seed*_external_*.csv")):
            seed, ext = p.stem.split("_external_")
            summary["external"].setdefault(f"{key} -> {ext}", {})[seed] = analyse(pd.read_csv(p))
            ext_files.setdefault(f"{key} -> {ext}", []).append(p)
        for k, ps in ext_files.items():
            if len(ps) > 1:
                summary.setdefault("external_mean_over_orders", {})[k] = analyse(
                    mean_over_orders([pd.read_csv(p) for p in ps]))

    out_dir = res / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_difficulty(summary, out_dir / "gain_by_difficulty.png")
    for key, seeds in summary["streams"].items():
        s0 = next(iter(seeds.values()))
        print(f"{key}: {len(seeds)} seed(s); seed {next(iter(seeds))}: improved {s0['improved']}, "
              f"unchanged {s0['unchanged']}, worse {s0['worse']} of {s0['n_images']}; "
              f"gain {s0['mean_gain']:+.4f} (95% CI {s0['gain_ci95'][0]:+.4f} to {s0['gain_ci95'][1]:+.4f}), "
              f"Wilcoxon p = {s0['wilcoxon_p']:.2g}")
    for key, v in {**summary.get("mean_over_orders", {}), **summary.get("external_mean_over_orders", {})}.items():
        print(f"{key}, gain averaged over orders (one value per image, n = {v['n_images']}): "
              f"{v['mean_gain']:+.4f} (95% CI {v['gain_ci95'][0]:+.4f} to {v['gain_ci95'][1]:+.4f}), "
              f"improved {v['improved']}, worse {v['worse']}, Wilcoxon p = {v['wilcoxon_p']:.2g}")
    print("wrote", out_dir / "summary.json")


def plot_difficulty(summary: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    key = "clinsam_sam2/kvasir"
    if key not in summary["streams"]:
        return
    seeds = summary["streams"][key]
    names = [b[0] for b in BANDS]
    means = np.array([[s["by_difficulty"].get(n, {}).get("mean_gain", np.nan) for n in names] for s in seeds.values()])
    counts = [next(iter(seeds.values()))["by_difficulty"].get(n, {}).get("n", 0) for n in names]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(names))
    ax.bar(x, np.nanmean(means, axis=0), yerr=np.nanstd(means, axis=0), capsize=4, color="#1f77b4",
           label="mean gain over 3 stream orders (error bar = std)")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(x, [f"{n}\nn = {c}" for n, c in zip(names, counts)])
    ax.set_ylabel("Dice gain vs SAM 2 in boxes")
    ax.set_xlabel("How good SAM 2 cut to its boxes already is on the image")
    ax.set_title("Kvasir-SEG stream: where ClinSAM-Loop helps")
    ax.legend(title="Legend", loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
