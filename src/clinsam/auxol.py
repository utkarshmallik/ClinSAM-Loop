"""Auxiliary online learning (AuxOL) with a frozen SAM: fusion, adaptive alpha, online batch.

For every new image, and every box in it:

1. **Predict first.** Cut the box out of the image. Add SAM's mask as a 4th channel, resize, and run
   the U-Net. Fuse with SAM on logits: ``y = sigmoid(a * s + (1 - a) * u)``. Here ``a`` is the mean
   of the best alphas found for the previous K boxes (SAM alone for the first K). This prediction
   is what we score, so every image is scored before the model learns from it (prequential).
2. **Then learn from the correction** (the ground truth plays the clinician). The crop and its
   corrected mask join the online batch of size k. When the batch is full, one sample leaves:
   the oldest (``fifo``, official code) or the lowest-loss one (``lowest_loss``, paper text).
   One AdamW step on the whole batch.
3. **Update alpha.** Grid-search ``a`` in [0, 1] (step 0.05) for the best Dice against the
   correction, and remember it for the next K boxes.

``PRESETS["auxol_code"]`` copies the official AuxOL code (qianxihaoyue/AuxOL ``main.py``), our
default. ``PRESETS["auxol_paper"]`` is the paper-text variant, for an ablation. The differences
are listed in docs/reproduction_plan.md. Two code details reproduced on purpose:

* ``structure_loss`` in the code calls ``binary_cross_entropy_with_logits(..., reduce='none')``.
  ``reduce`` is a legacy flag: the string 'none' is truthy, so PyTorch returns ONE plain mean BCE
  over the whole batch. The "weighted" BCE is therefore unweighted. ``loss="structure_code"``
  reproduces this; ``loss="structure"`` is the intended per-pixel weighted version.
* The code resizes the 4-channel crop with PIL as an RGBA image. PIL premultiplies colour by
  alpha (here SAM's 0/255 mask) when it resizes, so RGB outside SAM's mask becomes black: the
  U-Net only sees the image inside SAM's mask. If SAM misses the lesion completely, the U-Net
  input is all black and it cannot learn that case. ``crop_resize="pil"`` reproduces this;
  ``crop_resize="cv2"`` resizes each channel independently.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.special import expit
from torch.nn import functional as F

from .data import crop, paste_crop
from .unet import build_unet


# ----------------------------------------------------------------------------- settings


@dataclass(frozen=True)
class LearnerConfig:
    unet: str = "unet"                 # "unet" (AuxOL, 17.3M) or "resnet34_unet"
    unet_base: int = 64                # U-Net width; 64 = AuxOL. Tests use 8 for speed.
    bilinear: bool = True
    pretrained: bool = False           # ImageNet encoder (resnet34_unet only)
    fourth_channel: str = "binary"     # "binary" (SAM prob > 0.5, as 0/255), "prob", or "none"
    crop_size: int = 128
    crop_resize: str = "pil"           # "pil" (code: RGBA resize, see module docstring) or "cv2"
    loss: str = "structure_code"       # "structure_code", "structure" or "dice_bce"
    replacement: str = "fifo"          # "fifo" or "lowest_loss"
    batch_size: int = 32
    lr: float = 5e-4
    weight_decay: float = 5e-4
    steps_per_box: int = 1
    alpha_step: float = 0.05
    alpha_k: int = 5
    alpha_init: float = 1.0
    frozen_bn: str = "eval"            # BatchNorm mode when the U-Net is frozen for the external test

    @property
    def in_channels(self) -> int:
        return 3 if self.fourth_channel == "none" else 4


PRESETS: dict[str, LearnerConfig] = {
    "auxol_code": LearnerConfig(),
    "auxol_paper": LearnerConfig(fourth_channel="prob", crop_size=256, crop_resize="cv2",
                                 loss="dice_bce", replacement="lowest_loss"),
}


def resolve_learner(spec: dict | str | None) -> LearnerConfig:
    """``{"preset": "auxol_code", "crop_size": 256, ...}`` -> LearnerConfig (overrides on top)."""
    if spec is None:
        return PRESETS["auxol_code"]
    if isinstance(spec, str):
        return PRESETS[spec]
    spec = dict(spec)
    base = PRESETS[spec.pop("preset", "auxol_code")]
    unknown = set(spec) - set(asdict(base))
    if unknown:
        raise KeyError(f"unknown learner settings: {sorted(unknown)}")
    return replace(base, **spec)


# ----------------------------------------------------------------------------- losses (per sample)


def _weight(mask: torch.Tensor) -> torch.Tensor:
    return 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)


def _wiou(logits, mask, weit):
    p = torch.sigmoid(logits)
    inter = ((p * mask) * weit).sum(dim=(2, 3))
    union = ((p + mask) * weit).sum(dim=(2, 3))
    return (1 - (inter + 1) / (union - inter + 1)).view(-1)


def structure_loss_code(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Exactly what the official code computes: batch-mean plain BCE + per-sample weighted IoU."""
    weit = _weight(mask)
    bce = F.binary_cross_entropy_with_logits(logits, mask)  # scalar, see module docstring
    return bce + _wiou(logits, mask, weit)


def structure_loss(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """PraNet's intended structure loss: per-pixel weighted BCE + weighted IoU, per sample."""
    weit = _weight(mask)
    bce = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
    wbce = ((weit * bce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))).view(-1)
    return wbce + _wiou(logits, mask, weit)


def dice_bce_loss(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """BCE + (1 - soft Dice), per sample."""
    bce = F.binary_cross_entropy_with_logits(logits, mask, reduction="none").mean(dim=(1, 2, 3))
    p = torch.sigmoid(logits)
    inter = (p * mask).sum(dim=(1, 2, 3))
    d = (2 * inter + 1) / (p.sum(dim=(1, 2, 3)) + mask.sum(dim=(1, 2, 3)) + 1)
    return bce + (1 - d)


LOSSES = {"structure_code": structure_loss_code, "structure": structure_loss, "dice_bce": dice_bce_loss}


def soft_dice(prob: np.ndarray, gt: np.ndarray, smooth: float = 1.0) -> float:
    """AuxOL's ``calc_dice`` on a probability map (used to pick the best alpha)."""
    return float((2.0 * (prob * gt).sum() + smooth) / (prob.sum() + gt.sum() + smooth))


# ----------------------------------------------------------------------------- learner


class OnlineLearner:
    def __init__(self, cfg: LearnerConfig, device: str | None = None, seed: int = 0):
        self.cfg = cfg
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(seed)
        self.net = build_unet(cfg.unet, cfg.in_channels, cfg.unet_base, cfg.bilinear, cfg.pretrained).to(self.device)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.loss_fn = LOSSES[cfg.loss]
        self.batch_x: list[torch.Tensor] = []
        self.batch_y: list[torch.Tensor] = []
        self.batch_loss: list[float] = []      # loss of each member at its last update (lowest_loss rule)
        self.best_alphas: list[float] = []
        self.n_updates = 0

    # ---------------------------------------------------------------- inputs

    def make_input(self, image: np.ndarray, box, sam_logit_crop: np.ndarray) -> torch.Tensor:
        """(1, C, s, s) float tensor in [0, 1] for one box."""
        c = self.cfg
        rgb = crop(image, box)
        if c.fourth_channel == "binary":
            arr = np.dstack([rgb, ((expit(sam_logit_crop) > 0.5) * 255).astype(np.uint8)])
        elif c.fourth_channel == "prob":
            arr = np.dstack([rgb, np.round(expit(sam_logit_crop) * 255).astype(np.uint8)])
        else:
            arr = np.ascontiguousarray(rgb)
        s = c.crop_size
        if c.crop_resize == "pil":
            out = np.array(Image.fromarray(arr).resize((s, s), Image.BILINEAR))
        else:
            out = cv2.resize(arr, (s, s), interpolation=cv2.INTER_LINEAR)
        t = torch.from_numpy(np.ascontiguousarray(out)).float().div_(255.0).permute(2, 0, 1)
        return t.unsqueeze(0).to(self.device)

    def make_target(self, gt_crop: np.ndarray) -> torch.Tensor:
        s = self.cfg.crop_size
        m = cv2.resize(gt_crop.astype(np.uint8), (s, s))           # bilinear on 0/1, as AuxOL
        m = (m >= 0.5).astype(np.float32)
        return torch.from_numpy(m)[None, None].to(self.device)

    # ---------------------------------------------------------------- online batch

    def _learn(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Add (x, y), take the optimiser step(s). Returns the current crop's logits from BEFORE the
        step (the prediction we score) and the batch loss."""
        c = self.cfg
        self.net.train()
        if c.replacement == "fifo":
            xs = self.batch_x[-(c.batch_size - 1):] + [x] if c.batch_size > 1 else [x]
            ys = self.batch_y[-(c.batch_size - 1):] + [y] if c.batch_size > 1 else [y]
            out = self.net(torch.cat(xs))
            per = self.loss_fn(out, torch.cat(ys))
            loss = per.mean()
            self.batch_x, self.batch_y = xs, ys
            self.batch_loss = [float(v) for v in per.detach()]
        elif c.replacement == "lowest_loss":
            xs, ys = self.batch_x + [x], self.batch_y + [y]
            out = self.net(torch.cat(xs))
            per = self.loss_fn(out, torch.cat(ys))
            n_old = len(self.batch_x)
            keep = list(range(n_old + 1))
            if n_old >= c.batch_size:
                i_min = int(np.argmin(self.batch_loss))
                if float(per[-1].detach()) > self.batch_loss[i_min]:
                    keep.remove(i_min)        # current sample replaces the lowest-loss one
                else:
                    keep.remove(n_old)        # batch unchanged; current sample is not stored
            loss = per[keep].mean()
            self.batch_x = [xs[i] for i in keep]
            self.batch_y = [ys[i] for i in keep]
            self.batch_loss = [float(per[i].detach()) for i in keep]
        else:
            raise ValueError(f"unknown replacement '{c.replacement}'")
        cur = out[-1:].detach()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        for _ in range(c.steps_per_box - 1):
            out2 = self.net(torch.cat(self.batch_x))
            l2 = self.loss_fn(out2, torch.cat(self.batch_y)).mean()
            self.opt.zero_grad()
            l2.backward()
            self.opt.step()
        self.n_updates += 1
        return cur, float(loss.detach())

    def _predict_frozen(self, x: torch.Tensor) -> torch.Tensor:
        self.net.train(self.cfg.frozen_bn == "train")
        with torch.no_grad():
            return self.net(x)

    # ---------------------------------------------------------------- alpha

    def current_alpha(self) -> float:
        k = self.cfg.alpha_k
        if len(self.best_alphas) < k:
            return self.cfg.alpha_init
        return float(np.mean(self.best_alphas[-k:]))

    def _best_alpha(self, s: np.ndarray, u: np.ndarray, gt: np.ndarray) -> float:
        best_a, best_d = self.cfg.alpha_init, 0.0
        for a in np.round(np.arange(0, 1 + 1e-9, self.cfg.alpha_step), 2):
            d = soft_dice(expit(a * s + (1 - a) * u), gt)
            if d > best_d:                    # strict: the smallest alpha wins a tie, as in the code
                best_a, best_d = float(a), d
        return best_a

    # ---------------------------------------------------------------- one image

    def process(self, image: np.ndarray, entry: dict, gt_mask: np.ndarray | None = None,
                learn: bool = True) -> dict:
        """Predict the image, then (if ``learn``) learn from ``gt_mask``.

        ``entry`` is a cache entry (``clinsam.cache.load_entry``): boxes, SAM logit crops, SAM mask.
        Returns full-size 0/1 masks ``fused`` and ``unet``, the alphas used and the batch loss.
        """
        if learn and gt_mask is None:
            raise ValueError("learning needs the correction (gt_mask)")
        hw = image.shape[:2]
        fused_acc = np.zeros(hw, np.float32)
        unet_acc = np.zeros(hw, np.float32)
        alphas_used, losses = [], []
        for box, s_logit in zip(entry["boxes"], entry["logits"]):
            h, w = s_logit.shape
            x = self.make_input(image, box, s_logit)
            if learn:
                gt_c = crop(gt_mask, box)
                out, loss = self._learn(x, self.make_target(gt_c))
                losses.append(loss)
            else:
                out = self._predict_frozen(x)
            u = F.interpolate(out, size=(h, w), mode="bilinear").squeeze().cpu().numpy().astype(np.float32)
            u = u.reshape(h, w)
            if learn:
                self.best_alphas.append(self._best_alpha(s_logit, u, gt_c))
                n = len(self.best_alphas)
                k = self.cfg.alpha_k
                a = self.cfg.alpha_init if n <= k else float(np.mean(self.best_alphas[-1 - k:-1]))
            else:
                a = self.current_alpha()
            alphas_used.append(a)
            fused = (expit(a * s_logit + (1 - a) * u) > 0.5).astype(np.float32)
            fused_acc += paste_crop(hw, fused, box)
            unet_acc += paste_crop(hw, (u > 0).astype(np.float32), box)
        return {
            "fused": (fused_acc > 0.5).astype(np.uint8),
            "unet": (unet_acc > 0.5).astype(np.uint8),
            "alphas_used": alphas_used,
            "loss": float(np.mean(losses)) if losses else float("nan"),
        }

    # ---------------------------------------------------------------- saving

    def state(self) -> dict:
        return {"config": asdict(self.cfg), "net": self.net.state_dict(), "best_alphas": self.best_alphas,
                "n_updates": self.n_updates}

    def load_state(self, state: dict) -> None:
        self.net.load_state_dict(state["net"])
        self.best_alphas = list(state["best_alphas"])
        self.n_updates = state.get("n_updates", 0)
