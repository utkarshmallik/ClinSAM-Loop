"""The online stream and its evaluation (prequential protocol).

Images arrive one at a time. Each image is scored **before** the learner sees its correction,
then the learner learns from it. We record, per image, Dice, IoU, HD and HD95 of:

* ``sam``: SAM's whole-image mask, as AuxOL reports it (for the Table I comparison);
* ``sambox``: SAM cut to its boxes. Our output equals this at alpha = 1, so **gains are measured
  against it** (``gain_dice`` = ours - sambox). Otherwise part of a "gain" would only be the crop;
* ``ours``: the fused ClinSAM-Loop output; plus the U-Net-alone Dice. After the stream, the U-Net is frozen
and scored on an external dataset it has never seen. No updates happen there, and alpha stays
fixed at its final value.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .auxol import OnlineLearner
from .cache import box_mask, cache_path, load_entry
from .data import SegDataset, stream_order
from .metrics import all_metrics, dice, summarise

METRICS = ("dice", "iou", "hd", "hd95")
WHO = ("sam", "sambox", "ours")


@dataclass
class Source:
    ref: str            # dataset folder name under the data root, e.g. "kvasir" or "pranet_test/Kvasir"
    ds: SegDataset
    cache_dir: Path


def check_cache(src: Source, indices=None) -> None:
    """Every image that will be used (all, or only ``indices``) must have a SAM cache file."""
    samples = src.ds.samples if indices is None else [src.ds.samples[i] for i in indices]
    missing = [s.name for s in samples if not cache_path(src.cache_dir, s.name).exists()]
    if missing:
        raise FileNotFoundError(f"{src.ref}: {len(missing)} images have no SAM cache in {src.cache_dir} "
                                f"(e.g. {missing[:3]}); run scripts/cache_sam.py first")


def build_order(sources: list[Source], mode: str, seed: int | None, limit: int | None = None) -> list[tuple[int, int]]:
    """List of (source index, image index).

    ``sorted``: each source in sorted file order, sources one after another (official AuxOL code).
    ``shuffle``: one random permutation over all images, fixed by ``seed``.
    """
    pairs = [(si, i) for si, s in enumerate(sources) for i in range(len(s.ds))]
    if mode == "shuffle":
        pairs = [pairs[j] for j in stream_order(len(pairs), seed)]
    elif mode != "sorted":
        raise ValueError("order must be 'sorted' or 'shuffle'")
    return pairs[:limit] if limit else pairs


def _score(prefix: str, pred: np.ndarray, gt: np.ndarray) -> dict:
    return {f"{prefix}_{k}": v for k, v in all_metrics(pred, gt).items()}


def _score_all(row: dict, entry: dict, out: dict, gt: np.ndarray) -> None:
    row.update(_score("sam", entry["sam_mask"], gt))
    row.update(_score("sambox", box_mask(entry), gt))
    row.update(_score("ours", out["fused"], gt))
    row["unet_dice"] = dice(out["unet"], gt)
    row["gain_dice"] = row["ours_dice"] - row["sambox_dice"]


def run_stream(learner: OnlineLearner, sources: list[Source], order: list[tuple[int, int]],
               keep_masks: bool = True, log_every: int = 100):
    """Run the prequential stream. Returns (rows, masks); masks[name] = (fused, unet) packed bits."""
    rows, masks = [], {}
    t0 = time.time()
    for t, (si, i) in enumerate(order):
        src = sources[si]
        s = src.ds.load(i)
        e = load_entry(src.cache_dir, s["name"])
        out = learner.process(s["image"], e, s["mask"], learn=True)     # predicts first, then learns
        row = {"t": t, "dataset": src.ref, "name": s["name"], "n_boxes": len(e["boxes"]),
               "alpha": float(np.mean(out["alphas_used"])) if out["alphas_used"] else float("nan"),
               "loss": out["loss"]}
        _score_all(row, e, out, s["mask"])
        rows.append(row)
        if keep_masks:
            masks[(src.ref, s["name"])] = (np.packbits(out["fused"]), s["mask"].shape)
        if log_every and (t + 1) % log_every == 0:
            run_box = np.mean([r["sambox_dice"] for r in rows])
            run_ours = np.mean([r["ours_dice"] for r in rows])
            print(f"  {t + 1}/{len(order)}  running Dice SAM-in-boxes {run_box:.4f}  ours {run_ours:.4f}  "
                  f"alpha {learner.current_alpha():.2f}  ({time.time() - t0:.0f} s)")
    return rows, masks


def evaluate_frozen(learner: OnlineLearner, src: Source, limit: int | None = None) -> list[dict]:
    """External test: no learning, alpha fixed. The ground truth is used only for scoring."""
    rows = []
    alpha = learner.current_alpha()
    n = len(src.ds) if limit is None else min(limit, len(src.ds))
    for i in range(n):
        s = src.ds.load(i)
        e = load_entry(src.cache_dir, s["name"])
        out = learner.process(s["image"], e, learn=False)
        row = {"dataset": src.ref, "name": s["name"], "n_boxes": len(e["boxes"]), "alpha": alpha}
        _score_all(row, e, out, s["mask"])
        rows.append(row)
    return rows


def summarise_run(rows: list[dict]) -> dict:
    """Mean ± std over images for each prediction and the gain over SAM-in-boxes, overall and per dataset."""
    def block(rs):
        out = {}
        for who in WHO:
            s = summarise(rs, keys=[f"{who}_{k}" for k in METRICS])
            out[who] = {k: s[f"{who}_{k}"] for k in METRICS}
        out["unet"] = {"dice": summarise(rs, keys=["unet_dice"])["unet_dice"]}
        out["gain_vs_sambox"] = {"dice": summarise(rs, keys=["gain_dice"])["gain_dice"]}
        out["n_images"] = len(rs)
        return out
    res = {"all": block(rows)}
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    if len(datasets) > 1:
        res["per_dataset"] = {d: block([r for r in rows if r["dataset"] == d]) for d in datasets}
    return res


def across_seeds(per_seed: dict, path: tuple[str, ...]) -> dict:
    """Mean ± std (over seeds) of a per-seed mean, e.g. path = ("stream", "all", "ours", "dice")."""
    vals = []
    for s in per_seed.values():
        node = s
        for p in path:
            node = node[p]
        vals.append(node["mean"])
    v = np.array(vals, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n_seeds": len(v),
            "per_seed": [float(x) for x in v]}
