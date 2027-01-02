"""Segmentation metrics: Dice, IoU, Hausdorff distance (HD) and HD95.

All functions take binary masks (any dtype; non-zero = foreground) of the same shape (H, W).

Definitions follow the official AuxOL code so our numbers are comparable with its Table I:

* Dice = (2|P∩G| + s) / (|P| + |G| + s) with smoothing s = 1 (AuxOL ``calc_dice``).
* IoU  = (|P∩G| + s) / (|P∪G| + s), same smoothing.
* HD follows MONAI ``compute_hausdorff_distance``, which AuxOL calls with no percentile. MONAI
  takes the boundary pixels of each mask (mask XOR its binary erosion) and measures Euclidean
  distances between the two boundaries. HD is the larger of the two directed maxima. AuxOL then
  clips it to the image diagonal, so an empty prediction counts as the diagonal, not infinity.
* HD95 is the same but uses the 95th percentile of each directed distance set (MONAI
  ``percentile=95``), then takes the larger. Also clipped to the diagonal.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

SMOOTH = 1.0


def _bin(x: np.ndarray) -> np.ndarray:
    return np.asarray(x) > 0


def dice(pred: np.ndarray, gt: np.ndarray, smooth: float = SMOOTH) -> float:
    p, g = _bin(pred), _bin(gt)
    inter = np.logical_and(p, g).sum()
    return float((2.0 * inter + smooth) / (p.sum() + g.sum() + smooth))


def iou(pred: np.ndarray, gt: np.ndarray, smooth: float = SMOOTH) -> float:
    p, g = _bin(pred), _bin(gt)
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    return float((inter + smooth) / (union + smooth))


def _edges(m: np.ndarray) -> np.ndarray:
    """Boundary pixels: the mask minus its erosion (MONAI ``get_mask_edges``)."""
    return m ^ ndimage.binary_erosion(m)


def _directed_pair(p: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distances from each boundary pixel of P to the nearest boundary pixel of G, and back.

    Same numbers as a Euclidean distance transform of the whole image, but much faster on large
    images (ISIC is up to ~6,700 x 4,500): only the bounding box of both masks is eroded (padded by
    one background pixel, which is what the erosion assumes outside the image anyway), and the
    nearest boundary pixel is found with a k-d tree over boundary points instead of a full-image EDT.
    """
    from scipy.spatial import cKDTree
    ys, xs = np.nonzero(p | g)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pc = np.pad(p[y0:y1, x0:x1], 1)
    gc = np.pad(g[y0:y1, x0:x1], 1)
    pe, ge = np.argwhere(_edges(pc)), np.argwhere(_edges(gc))
    d_pg = cKDTree(ge).query(pe, k=1)[0]
    d_gp = cKDTree(pe).query(ge, k=1)[0]
    return d_pg, d_gp


def _hd_pair(pred: np.ndarray, gt: np.ndarray, clip_to_diagonal: bool = True) -> tuple[float, float]:
    """(HD, HD95) in one pass; both masks empty -> 0, exactly one empty -> diagonal (or inf)."""
    p, g = _bin(pred), _bin(gt)
    h, w = p.shape
    diag = float(np.hypot(h, w))
    if not p.any() and not g.any():
        return 0.0, 0.0
    if not p.any() or not g.any():
        v = diag if clip_to_diagonal else float("inf")
        return v, v
    d_pg, d_gp = _directed_pair(p, g)
    full = float(max(d_pg.max(), d_gp.max()))
    p95 = float(max(np.percentile(d_pg, 95), np.percentile(d_gp, 95)))
    if clip_to_diagonal:
        full, p95 = min(full, diag), min(p95, diag)
    return full, p95


def hausdorff(pred: np.ndarray, gt: np.ndarray, percentile: float | None = None,
              clip_to_diagonal: bool = True) -> float:
    """Symmetric Hausdorff distance in pixels; ``percentile=95`` gives HD95.

    Both masks empty -> 0. Exactly one empty -> infinite, so the image diagonal when clipped.
    """
    p, g = _bin(pred), _bin(gt)
    h, w = p.shape
    diag = float(np.hypot(h, w))
    if not p.any() and not g.any():
        return 0.0
    if not p.any() or not g.any():
        return diag if clip_to_diagonal else float("inf")
    d_pg, d_gp = _directed_pair(p, g)
    if percentile is None:
        hd = max(d_pg.max(), d_gp.max())
    else:
        hd = max(np.percentile(d_pg, percentile), np.percentile(d_gp, percentile))
    hd = float(hd)
    return min(hd, diag) if clip_to_diagonal else hd


def hd(pred: np.ndarray, gt: np.ndarray) -> float:
    return hausdorff(pred, gt, None)


def hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    return hausdorff(pred, gt, 95)


def all_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Dice and IoU as fractions (0-1), HD and HD95 in pixels (computed together, one pass)."""
    h, h95 = _hd_pair(pred, gt)
    return {"dice": dice(pred, gt), "iou": iou(pred, gt), "hd": h, "hd95": h95}


def summarise(rows: list[dict], keys=("dice", "iou", "hd", "hd95")) -> dict[str, dict[str, float]]:
    """Mean and sample standard deviation (ddof=1) of each metric over images."""
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows], dtype=float)
        out[k] = {"mean": float(v.mean()) if len(v) else float("nan"),
                  "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                  "n": int(len(v))}
    return out
