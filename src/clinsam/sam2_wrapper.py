"""Frozen SAM backbones with box prompts that return logits.

Two backbones share one interface:

* **SAM 2.1** (our main backbone): ``sam2.sam2_image_predictor.SAM2ImagePredictor`` from
  https://github.com/facebookresearch/sam2, loaded with ``from_pretrained("facebook/sam2.1-hiera-small")``.
* **SAM-H** (for the AuxOL reproduction only): ``segment_anything.SamPredictor`` with the
  ``vit_h`` checkpoint ``sam_vit_h_4b8939.pth``, exactly as the official AuxOL code loads it.

Both predictors expose ``set_image(rgb_uint8)`` and
``predict(box=..., multimask_output=False, return_logits=True)``. That call returns
``(masks, scores, low_res_logits)``, where ``masks`` has shape (1, H, W) and, with
``return_logits=True``, holds full-resolution **logits** (before the sigmoid). This is the call
the AuxOL code makes. We keep the logits because the fusion step works on logits.

The models are frozen: we only run inference, under ``torch.inference_mode()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np
from scipy.special import expit

from .data import Box


class BoxPredictor(Protocol):
    def set_image(self, image: np.ndarray) -> None: ...
    def predict(self, *, box: np.ndarray, multimask_output: bool, return_logits: bool): ...


@dataclass
class BoxPrediction:
    box: Box
    logits: np.ndarray   # float32 (H, W), full image, before sigmoid
    score: float         # SAM's own predicted IoU for this mask


class SamBoxSegmenter:
    """Runs a frozen SAM-style predictor once per box and returns full-resolution logits."""

    def __init__(self, predictor: BoxPredictor, name: str):
        self.predictor = predictor
        self.name = name

    # ------------------------------------------------------------------ loaders (GPU, Colab)

    @classmethod
    def from_sam2(cls, model_id: str = "facebook/sam2.1-hiera-small", device: str | None = None):
        try:
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as e:  # pragma: no cover - only on machines without sam2
            raise ImportError("SAM 2 is not installed. On Colab run: "
                              "pip install 'git+https://github.com/facebookresearch/sam2.git'") from e
        import torch
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        predictor = SAM2ImagePredictor.from_pretrained(model_id, device=device)
        return cls(predictor, name=model_id.split("/")[-1])

    @classmethod
    def from_sam1(cls, checkpoint: str, model_type: str = "vit_h", device: str | None = None):
        try:
            from segment_anything import SamPredictor, sam_model_registry
        except ImportError as e:  # pragma: no cover
            raise ImportError("segment-anything is not installed. On Colab run: "
                              "pip install 'git+https://github.com/facebookresearch/segment-anything.git'") from e
        import torch
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        sam = sam_model_registry[model_type](checkpoint=checkpoint).to(device).eval()
        return cls(SamPredictor(sam), name=f"sam-{model_type}")

    @classmethod
    def from_config(cls, backbone: dict, weights_dir: str | None = None, device: str | None = None):
        """Build from the ``backbone:`` block of an experiment YAML."""
        fam = backbone["family"]
        if fam == "sam2":
            return cls.from_sam2(backbone["model_id"], device)
        if fam == "sam1":
            from pathlib import Path
            ckpt = Path(weights_dir or ".") / backbone["checkpoint"]
            if not ckpt.exists():
                raise FileNotFoundError(f"SAM checkpoint not found: {ckpt} (download {backbone.get('url', '')})")
            return cls.from_sam1(str(ckpt), backbone["model_type"], device)
        raise ValueError(f"unknown backbone family '{fam}'")

    # ------------------------------------------------------------------ inference

    def predict_boxes(self, image: np.ndarray, boxes: Sequence[Box]) -> list[BoxPrediction]:
        """One forward pass per box, like AuxOL. ``image`` is RGB uint8 (H, W, 3)."""
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image must be RGB uint8 (H, W, 3)")
        if not boxes:
            return []
        with _no_grad():
            self.predictor.set_image(image)
            out = []
            for b in boxes:
                masks, scores, _ = self.predictor.predict(box=np.array([b], dtype=np.float32),
                                                          multimask_output=False, return_logits=True)
                logits = np.asarray(masks, dtype=np.float32)
                logits = logits.reshape(logits.shape[-2:])
                if logits.shape != image.shape[:2]:
                    raise ValueError(f"predictor returned {logits.shape}, expected {image.shape[:2]}")
                out.append(BoxPrediction(tuple(int(v) for v in b), logits,
                                         float(np.asarray(scores).reshape(-1)[0])))
        return out


def backbone_name(backbone: dict) -> str:
    """Folder name for a backbone's cache (same as ``SamBoxSegmenter.name``), without loading it."""
    if backbone["family"] == "sam2":
        return backbone["model_id"].split("/")[-1]
    return f"sam-{backbone['model_type']}"


def merged_mask(preds: Sequence[BoxPrediction], hw: tuple[int, int]) -> np.ndarray:
    """SAM-alone prediction for the whole image, as AuxOL computes its "raw" Dice.

    AuxOL sums the per-box probability maps over the full image and thresholds the sum at 0.5.
    """
    acc = np.zeros(hw, dtype=np.float32)
    for p in preds:
        acc += expit(p.logits)
    return (acc > 0.5).astype(np.uint8)


class _no_grad:
    """``torch.inference_mode()`` when torch is available, otherwise a no-op (CPU tests)."""

    def __enter__(self):
        try:
            import torch
            self._ctx = torch.inference_mode()
            self._ctx.__enter__()
        except ImportError:  # pragma: no cover
            self._ctx = None
        return self

    def __exit__(self, *exc):
        if self._ctx is not None:
            self._ctx.__exit__(*exc)
        return False
