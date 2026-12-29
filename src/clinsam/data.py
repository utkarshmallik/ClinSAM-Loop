"""Dataset loading, mask binarising, box prompts and crops.

Conventions used everywhere in this project:

* Images are RGB ``uint8`` arrays of shape ``(H, W, 3)``.
* Masks are ``uint8`` arrays of shape ``(H, W)`` with values 0 (background) and 1 (lesion).
* A box is ``(x1, y1, x2, y2)`` in pixels with **exclusive** ends, so the crop is
  ``image[y1:y2, x1:x2]``. This matches the official AuxOL code, which builds boxes as
  ``(x, y, x + w, y + h)`` from OpenCV connected-component stats and passes them to SAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import cv2
import numpy as np

Box = tuple[int, int, int, int]

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
MASK_THRESHOLD = 128  # Kvasir masks are JPEG-compressed, so edges hold grey values.


# --------------------------------------------------------------------------- reading


def read_image(path: str | Path) -> np.ndarray:
    """Read an image file as RGB uint8 (H, W, 3). Grey or RGBA inputs are converted."""
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    if arr.dtype != np.uint8:  # e.g. 16-bit TIFF
        arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
    else:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return arr


def binarize_mask(mask: np.ndarray, threshold: int = MASK_THRESHOLD) -> np.ndarray:
    """Turn a grey/colour/0-1/0-255 mask into uint8 0/1.

    A mask that is already 0/1 is kept as is. Otherwise pixels ``>= threshold`` become 1.
    Colour masks are reduced to their maximum channel first.
    """
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m.max(axis=2)
    if m.dtype == bool:
        return m.astype(np.uint8)
    if m.max() <= 1:
        return (m > 0).astype(np.uint8)
    if m.dtype != np.uint8 and m.max() > 255:  # 16-bit masks
        m = (m.astype(np.float64) / m.max() * 255.0)
    return (m >= threshold).astype(np.uint8)


def read_mask(path: str | Path, threshold: int = MASK_THRESHOLD) -> np.ndarray:
    """Read a mask file and binarise it to uint8 0/1 (H, W)."""
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise FileNotFoundError(f"cannot read mask: {path}")
    return binarize_mask(arr, threshold)


# --------------------------------------------------------------------------- boxes


def boxes_from_mask(mask: np.ndarray, min_size: int = 0) -> list[Box]:
    """Tight box around each connected component (8-connectivity) of a 0/1 mask.

    ``min_size`` drops components whose box is narrower or shorter than that many pixels.
    The official AuxOL code uses ``min_size=16``. Boxes are sorted top-to-bottom, left-to-right
    so the order is deterministic.
    """
    m = (np.asarray(mask) > 0).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    boxes: list[Box] = []
    for i in range(1, n):  # label 0 is the background
        x, y, w, h = (int(v) for v in stats[i, :4])
        if w >= min_size and h >= min_size:
            boxes.append((x, y, x + w, y + h))
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


def jitter_box(box: Box, frac: float, image_hw: tuple[int, int], rng: np.random.Generator) -> Box:
    """Shift a box to simulate an imprecise prompt (AuxOL Sec. IV-F).

    The box moves left or right (50/50) by ``frac`` of its width, and up or down (50/50) by
    ``frac`` of its height. Its size is kept and it is clamped inside the image.
    """
    if frac <= 0:
        return box
    h_img, w_img = image_hw
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    dx = int(round(frac * bw)) * (1 if rng.random() >= 0.5 else -1)
    dy = int(round(frac * bh)) * (1 if rng.random() >= 0.5 else -1)
    nx1 = min(max(0, x1 + dx), max(0, w_img - bw))
    ny1 = min(max(0, y1 + dy), max(0, h_img - bh))
    return (nx1, ny1, nx1 + bw, ny1 + bh)


def crop(arr: np.ndarray, box: Box) -> np.ndarray:
    """Cut the box region out of an image or mask."""
    x1, y1, x2, y2 = box
    return arr[y1:y2, x1:x2]


def resize_crop(arr: np.ndarray, size: int, is_mask: bool = False) -> np.ndarray:
    """Resize a crop to ``size x size``. Masks use nearest neighbour so they stay 0/1."""
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    return cv2.resize(arr, (size, size), interpolation=interp)


def paste_crop(full_hw: tuple[int, int], crop_arr: np.ndarray, box: Box) -> np.ndarray:
    """Put a crop-sized map back into a zero canvas of the full image size."""
    x1, y1, x2, y2 = box
    out = np.zeros(full_hw + crop_arr.shape[2:], dtype=crop_arr.dtype)
    out[y1:y2, x1:x2] = crop_arr
    return out


# --------------------------------------------------------------------------- datasets


@dataclass(frozen=True)
class Sample:
    name: str          # file stem, unique inside a dataset
    image_path: Path
    mask_path: Path


class SegDataset:
    """A prepared dataset folder: ``root/images/*`` and ``root/masks/*.png`` matched by stem."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        img_dir, mask_dir = self.root / "images", self.root / "masks"
        if not img_dir.is_dir() or not mask_dir.is_dir():
            raise FileNotFoundError(f"{self.root} must contain images/ and masks/")
        masks = {p.stem: p for p in mask_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
        samples = []
        missing = []
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            if p.stem in masks:
                samples.append(Sample(p.stem, p, masks[p.stem]))
            else:
                missing.append(p.name)
        if missing:
            raise ValueError(f"{len(missing)} images in {img_dir} have no mask, e.g. {missing[:3]}")
        self.samples: list[Sample] = samples

    def __len__(self) -> int:
        return len(self.samples)

    def names(self) -> list[str]:
        return [s.name for s in self.samples]

    def load(self, i: int) -> dict:
        s = self.samples[i]
        return {"name": s.name, "image": read_image(s.image_path), "mask": read_mask(s.mask_path)}

    def __iter__(self) -> Iterator[dict]:
        for i in range(len(self)):
            yield self.load(i)


def stream_order(n: int, seed: int | None) -> list[int]:
    """Order in which images arrive in the online stream.

    ``seed=None`` keeps the sorted file order (what the official AuxOL code does).
    An integer seed gives a reproducible random permutation.
    """
    if seed is None:
        return list(range(n))
    return [int(i) for i in np.random.default_rng(seed).permutation(n)]


def subset_by_names(ds: SegDataset, names: Sequence[str]) -> list[int]:
    """Indices of ``names`` in ``ds`` (raises if any is missing)."""
    pos = {s.name: i for i, s in enumerate(ds.samples)}
    missing = [n for n in names if n not in pos]
    if missing:
        raise KeyError(f"{len(missing)} names not in {ds.root}, e.g. {missing[:3]}")
    return [pos[n] for n in names]
