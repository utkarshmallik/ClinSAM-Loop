"""SAM-alone baseline: score the cached SAM masks against the ground truth.

Two versions of "SAM alone" are scored for every image:

* ``dice``, ``iou``, ``hd``, ``hd95``: SAM's whole-image mask, as AuxOL reports it (Table I).
* ``box_dice``, ...: SAM's mask cut to its boxes (``cache.box_mask``), which is what our fused
  output equals at alpha = 1. Online-learning gains are measured against this one.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .cache import box_mask, cache_path, load_entry
from .data import SegDataset, read_mask
from .metrics import all_metrics, summarise

METRICS = ("dice", "iou", "hd", "hd95")
BOX_METRICS = tuple(f"box_{k}" for k in METRICS)
FIELDS = ["name", "n_boxes", *METRICS, *BOX_METRICS]


def evaluate_cached(ds: SegDataset, cache_dir: str | Path) -> list[dict]:
    """Per-image Dice, IoU, HD and HD95 of SAM's merged mask. Images not yet cached are an error."""
    missing = [s.name for s in ds.samples if not cache_path(cache_dir, s.name).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images have no cache in {cache_dir}, e.g. {missing[:3]}; "
                                "run scripts/cache_sam.py first")
    rows = []
    for s in ds.samples:
        e = load_entry(cache_dir, s.name)
        gt = read_mask(s.mask_path)
        if gt.shape != e["hw"]:
            raise ValueError(f"{s.name}: mask {gt.shape} vs cache {e['hw']}")
        m = all_metrics(e["sam_mask"], gt)
        mb = {f"box_{k}": v for k, v in all_metrics(box_mask(e), gt).items()}
        rows.append({"name": s.name, "n_boxes": len(e["boxes"]), **m, **mb})
    return rows


def write_results(rows: list[dict], out_dir: str | Path, tag: str, extra: dict | None = None) -> dict:
    """Write ``<tag>_per_image.csv`` and ``<tag>_summary.json``; return the summary."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{tag}_per_image.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (round(r[k], 6) if isinstance(r[k], float) else r[k]) for k in FIELDS})
    summary = {"tag": tag, "n_images": len(rows), "metrics": summarise(rows),
               "metrics_cropped_to_boxes": {k[4:]: v for k, v in summarise(rows, BOX_METRICS).items()},
               "units": {"dice": "fraction 0-1", "iou": "fraction 0-1", "hd": "pixels", "hd95": "pixels"},
               **(extra or {})}
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
