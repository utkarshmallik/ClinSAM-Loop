"""Run frozen SAM once per image and keep its outputs on disk.

SAM is frozen, so its output for an image never changes. Running it once and caching the result
makes every online-learning run fast and exactly repeatable, and it lets the CPU tests and the
demo work without a GPU.

One ``<name>.npz`` per image holds:

* ``boxes``    (n, 4) int32: the box prompts, ``(x1, y1, x2, y2)`` with exclusive ends
* ``hw``       (2,) image height and width
* ``scores``   (n,) SAM's predicted IoU per box
* ``logit_<i>`` float16 crop of box i's logits inside the box (what fusion and the U-Net use)
* ``merged``   packed bits of SAM's whole-image mask (sum of per-box probabilities > 0.5, as AuxOL)

``box_mask(entry)`` rebuilds "SAM cropped to its boxes" from the logit crops.

``meta.json`` in the cache folder records the backbone, the box rule, timing and versions.
"""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .data import SegDataset, boxes_from_mask, crop
from .sam2_wrapper import SamBoxSegmenter, merged_mask


def cache_path(cache_dir: str | Path, name: str) -> Path:
    return Path(cache_dir) / f"{name}.npz"


def cache_dataset(seg: SamBoxSegmenter, ds: SegDataset, cache_dir: str | Path, min_box_size: int = 16,
                  limit: int | None = None, overwrite: bool = False, log_every: int = 50) -> dict:
    """Cache SAM outputs for every image of ``ds``. Images already cached are skipped (resume)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    n = len(ds) if limit is None else min(limit, len(ds))
    done = skipped = no_box = dropped_small = 0
    t0 = time.time()
    for i in range(n):
        name = ds.samples[i].name
        out = cache_path(cache_dir, name)
        if out.exists() and not overwrite:
            skipped += 1
            continue
        s = ds.load(i)
        all_boxes = boxes_from_mask(s["mask"])
        boxes = boxes_from_mask(s["mask"], min_size=min_box_size)
        dropped_small += len(all_boxes) - len(boxes)
        if not boxes:
            no_box += 1
        preds = seg.predict_boxes(s["image"], boxes)
        save_entry(out, s["mask"].shape, preds)
        done += 1
        if log_every and done % log_every == 0:
            print(f"  cached {done + skipped}/{n} ({time.time() - t0:.0f} s)")
    meta = {
        "backbone": seg.name,
        "dataset_root": str(ds.root),
        "n_images": n,
        "newly_cached": done,
        "already_cached": skipped,
        "images_without_box": no_box,
        "components_dropped_below_min_size": dropped_small,
        "min_box_size": min_box_size,
        "seconds": round(time.time() - t0, 1),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "versions": _versions(),
    }
    (cache_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def save_entry(path: Path, hw: tuple[int, int], preds) -> None:
    arrays = {
        "boxes": np.array([p.box for p in preds], dtype=np.int32).reshape(-1, 4),
        "hw": np.array(hw, dtype=np.int32),
        "scores": np.array([p.score for p in preds], dtype=np.float32),
        "merged": np.packbits(merged_mask(preds, hw).reshape(-1)),
    }
    for i, p in enumerate(preds):
        arrays[f"logit_{i}"] = crop(p.logits, p.box).astype(np.float16)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)  # atomic: a Colab disconnect never leaves a half-written file


def load_entry(cache_dir: str | Path, name: str) -> dict:
    """Read one cached image. ``logits`` is a list of float32 crops, one per box."""
    with np.load(cache_path(cache_dir, name)) as z:
        hw = tuple(int(v) for v in z["hw"])
        boxes = [tuple(int(v) for v in b) for b in z["boxes"]]
        merged = np.unpackbits(z["merged"])[: hw[0] * hw[1]].reshape(hw)
        return {
            "name": name,
            "hw": hw,
            "boxes": boxes,
            "scores": z["scores"].astype(np.float32),
            "logits": [z[f"logit_{i}"].astype(np.float32) for i in range(len(boxes))],
            "sam_mask": merged.astype(np.uint8),
        }


def box_mask(entry: dict) -> np.ndarray:
    """SAM's prediction cut to its boxes: each box's mask (prob > 0.5) inside that box only.

    This is what the fused output becomes at alpha = 1, because fusion works on box crops and
    pastes them back. ``sam_mask`` (AuxOL's "raw" SAM) can also spill outside the boxes. So gains
    of the online learner are measured against this mask; ``sam_mask`` is kept for Table I.
    """
    out = np.zeros(entry["hw"], dtype=np.uint8)
    for (x1, y1, x2, y2), lg in zip(entry["boxes"], entry["logits"]):
        out[y1:y2, x1:x2] |= (lg > 0).astype(np.uint8)
    return out


def _versions() -> dict:
    out = {}
    for mod in ("numpy", "torch", "sam2", "segment_anything"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "installed")
        except ImportError:
            pass
    return out
