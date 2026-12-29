"""Convert raw dataset downloads into one common layout.

Our layout (``fmt="clinsam"``)::

    <out>/images/<name>.<jpg|png>     original image file (copied; BMP/TIFF converted to PNG)
    <out>/masks/<name>.png            uint8 mask, values 0/1
    <out>/manifest.csv                one row per sample: size, number of boxes, lesion fraction
    <out>/summary.json                counts and warnings

Official-AuxOL layout (``fmt="auxol"``), what ``qianxihaoyue/AuxOL/main.py`` expects::

    <out>/images/<name>.png           image re-saved as lossless PNG
    <out>/masks/<name>.png            mask, values 0/255, SAME file name as the image

The raw folder layouts differ per dataset, so each dataset kind has a list of glob "specs".
The first spec that finds image/mask pairs wins.
"""

from __future__ import annotations

import csv
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .data import IMAGE_EXTS, boxes_from_mask, read_image, read_mask


@dataclass(frozen=True)
class Spec:
    image_glob: str
    mask_glob: str
    mask_suffix: str = ""  # removed from the mask stem to get the image stem


SPECS: dict[str, list[Spec]] = {
    "kvasir": [Spec("**/images/*", "**/masks/*")],
    "cvc_clinicdb": [Spec("**/Original/*", "**/Ground Truth/*"), Spec("**/images/*", "**/masks/*")],
    "isic2018_train": [Spec("**/ISIC2018_Task1-2_Training_Input/*",
                            "**/ISIC2018_Task1_Training_GroundTruth/*", "_segmentation")],
    "isic2018_val": [Spec("**/ISIC2018_Task1-2_Validation_Input/*",
                          "**/ISIC2018_Task1_Validation_GroundTruth/*", "_segmentation")],
    "isic2018_test": [Spec("**/ISIC2018_Task1-2_Test_Input/*",
                           "**/ISIC2018_Task1_Test_GroundTruth/*", "_segmentation")],
    "ph2": [Spec("**/*_Dermoscopic_Image/*", "**/*_lesion/*", "_lesion")],
    # Kaggle mirror (spacesurfer/ph2-dataset): layout not confirmed yet, so try the official
    # nested layout first, then flat images/ + masks/ folders with or without a "_lesion" suffix.
    "ph2_kaggle": [Spec("**/*_Dermoscopic_Image/*", "**/*_lesion/*", "_lesion"),
                   Spec("**/images/*", "**/masks/*", "_lesion"),
                   Spec("**/images/*", "**/masks/*")],
    "generic": [Spec("**/images/*", "**/masks/*")],
}

# Kinds that combine several splits into one prepared folder.
UNIONS: dict[str, list[str]] = {
    "isic2018_valtest": ["isic2018_val", "isic2018_test"],   # Sprint 1 ISIC stream (100 + 1,000)
}

PRANET_PARTS = ["CVC-ClinicDB", "CVC-ColonDB", "ETIS-LaribPolypDB", "Kvasir", "CVC-300"]


def _files(src: Path, pattern: str) -> list[Path]:
    return sorted(p for p in src.glob(pattern) if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def find_pairs(src: str | Path, specs: list[Spec]) -> list[tuple[str, Path, Path]]:
    """Return ``(name, image_path, mask_path)`` triples sorted by name."""
    src = Path(src)
    if not src.is_dir():
        raise FileNotFoundError(f"source folder not found: {src}")
    for spec in specs:
        images = _files(src, spec.image_glob)
        masks = _files(src, spec.mask_glob)
        if not images or not masks:
            continue
        img_by = _unique_by_stem(images, "")
        mask_by = _unique_by_stem(masks, spec.mask_suffix)
        names = sorted(set(img_by) & set(mask_by))
        if names:
            return [(n, img_by[n], mask_by[n]) for n in names]
    tried = ", ".join(f"{s.image_glob} + {s.mask_glob}" for s in specs)
    raise FileNotFoundError(f"no image/mask pairs found under {src} (tried: {tried})")


def _unique_by_stem(paths: list[Path], suffix: str) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in paths:
        stem = p.stem
        if suffix and stem.endswith(suffix):
            stem = stem[: -len(suffix)]
        if stem in out:
            raise ValueError(f"two files share the name '{stem}': {out[stem]} and {p}")
        out[stem] = p
    return out


def _prepare_out(out: Path, overwrite: bool) -> None:
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out} is not empty; pass overwrite=True (--overwrite) to replace it")
        for sub in ("images", "masks"):
            shutil.rmtree(out / sub, ignore_errors=True)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)


def prepare(src: str | Path, out: str | Path, kind: str, fmt: str = "clinsam",
            expected_count: int | None = None, overwrite: bool = False,
            dataset_name: str | None = None, expected_hw: tuple[int, int] | None = None) -> dict:
    """Convert one dataset. Returns the summary dict (also written to ``out/summary.json``).

    ``expected_hw`` = (height, width) every image should have; mismatches are counted as warnings.
    """
    if kind not in SPECS and kind not in UNIONS:
        raise ValueError(f"unknown dataset kind '{kind}', choose from {sorted(SPECS) + sorted(UNIONS)}")
    if fmt not in ("clinsam", "auxol"):
        raise ValueError("fmt must be 'clinsam' or 'auxol'")
    out = Path(out)
    if kind in UNIONS:
        pairs = []
        for sub in UNIONS[kind]:
            pairs += find_pairs(src, SPECS[sub])
        names = [n for n, _, _ in pairs]
        if len(names) != len(set(names)):
            raise ValueError(f"{kind}: the same file name appears in more than one split")
        pairs.sort(key=lambda x: x[0])
    else:
        pairs = find_pairs(src, SPECS[kind])
    _prepare_out(out, overwrite)

    warnings: list[str] = []
    rows = []
    for name, img_p, mask_p in pairs:
        image = read_image(img_p)
        mask = read_mask(mask_p)
        if image.shape[:2] != mask.shape:
            warnings.append(f"{name}: image {image.shape[:2]} and mask {mask.shape} differ in size; skipped")
            continue
        if mask.sum() == 0:
            warnings.append(f"{name}: empty mask (no lesion)")

        if fmt == "clinsam":
            ext = img_p.suffix.lower()
            if ext in (".jpg", ".jpeg", ".png"):
                img_out = out / "images" / f"{name}{'.jpg' if ext == '.jpeg' else ext}"
                shutil.copy2(img_p, img_out)
            else:
                img_out = out / "images" / f"{name}.png"
                cv2.imwrite(str(img_out), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(out / "masks" / f"{name}.png"), mask)
        else:  # auxol: identical PNG file names, mask 0/255
            cv2.imwrite(str(out / "images" / f"{name}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(out / "masks" / f"{name}.png"), mask * 255)

        h, w = mask.shape
        rows.append({
            "name": name, "height": h, "width": w,
            "n_boxes": len(boxes_from_mask(mask)),
            "n_boxes_min16": len(boxes_from_mask(mask, min_size=16)),
            "lesion_fraction": round(float(mask.mean()), 6),
        })

    if expected_count is not None and len(rows) != expected_count:
        warnings.append(f"expected {expected_count} samples, prepared {len(rows)}")
    off_size = [r["name"] for r in rows if expected_hw and (r["height"], r["width"]) != tuple(expected_hw)]
    if off_size:
        warnings.append(f"{len(off_size)} images are not {expected_hw[1]}x{expected_hw[0]} (W x H), "
                        f"e.g. {off_size[:3]}")
    empty = sum(r["lesion_fraction"] == 0 for r in rows)

    with open(out / "manifest.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["name", "height", "width", "n_boxes", "n_boxes_min16",
                                           "lesion_fraction"])
        wr.writeheader()
        wr.writerows(rows)

    summary = {
        "dataset": dataset_name or kind,
        "kind": kind,
        "format": fmt,
        "count": len(rows),
        "expected_count": expected_count,
        "multi_object_images": sum(r["n_boxes"] > 1 for r in rows),
        "empty_masks": empty,
        "expected_hw": list(expected_hw) if expected_hw else None,
        "images_off_expected_size": len(off_size),
        "sizes": _size_summary(rows),
        "warnings": warnings,
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def prepare_pranet(src: str | Path, out: str | Path, fmt: str = "auxol", parts: list[str] | None = None,
                   expected: dict[str, int] | None = None, overwrite: bool = False) -> dict:
    """Prepare the PraNet ``TestDataset`` folder part by part into ``out/<part>/``."""
    src = Path(src)
    parts = parts or PRANET_PARTS
    result = {}
    for part in parts:
        hits = [p for p in src.glob(f"**/{part}") if p.is_dir() and (p / "images").is_dir()]
        if not hits:
            raise FileNotFoundError(f"PraNet part '{part}' (with an images/ folder) not found under {src}")
        result[part] = prepare(hits[0], Path(out) / part, kind="generic", fmt=fmt,
                               expected_count=(expected or {}).get(part), overwrite=overwrite,
                               dataset_name=f"pranet/{part}")
    return result


def _size_summary(rows: list[dict]) -> dict:
    if not rows:
        return {}
    hs = np.array([r["height"] for r in rows])
    ws = np.array([r["width"] for r in rows])
    return {"min_hw": [int(hs.min()), int(ws.min())], "max_hw": [int(hs.max()), int(ws.max())],
            "n_distinct": len({(r["height"], r["width"]) for r in rows})}
