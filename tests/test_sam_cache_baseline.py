"""CPU tests for the SAM wrapper, the logits cache and the baseline, with a mocked SAM.

The fake predictor behaves like SAM's ``predict(box=..., multimask_output=False, return_logits=True)``:
it returns full-image logits that are positive inside the ellipse inscribed in the box.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from clinsam.baseline import evaluate_cached, write_results
from clinsam.cache import cache_dataset, cache_path, load_entry
from clinsam.data import SegDataset, boxes_from_mask
from clinsam.sam2_wrapper import BoxPrediction, SamBoxSegmenter, merged_mask

ROOT = Path(__file__).resolve().parents[1]


def ellipse_in_box(hw, box):
    m = np.zeros(hw, np.uint8)
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2 - 1) / 2, (y1 + y2 - 1) / 2
    cv2.ellipse(m, (int(round(cx)), int(round(cy))), (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2)),
                0, 0, 360, 1, -1)
    return m


class FakeSAM:
    """Mimics SAM/SAM 2 image predictors closely enough for the wrapper."""

    def __init__(self):
        self.calls = 0
        self.images = 0

    def set_image(self, image):
        self.hw = image.shape[:2]
        self.images += 1

    def predict(self, *, box, multimask_output, return_logits):
        assert box.shape == (1, 4) and multimask_output is False and return_logits is True
        self.calls += 1
        x1, y1, x2, y2 = (int(v) for v in box[0])
        m = ellipse_in_box(self.hw, (x1, y1, x2, y2))
        logits = np.where(m > 0, 6.0, -6.0).astype(np.float32)[None]
        return logits, np.array([0.9], np.float32), np.zeros((1, 256, 256), np.float32)


def make_dataset(root: Path, n=4, seed=0):
    """Images with 1-2 rectangular lesions; one also has a tiny 5x5 speck (dropped by the 16 px rule)."""
    rng = np.random.default_rng(seed)
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir(parents=True)
    for i in range(n):
        img = rng.integers(0, 256, (80, 96, 3), dtype=np.uint8)
        m = np.zeros((80, 96), np.uint8)
        m[10:40, 10:46] = 1
        if i % 2:
            m[50:75, 55:90] = 1
        if i == 0:
            m[70:75, 2:7] = 1
        cv2.imwrite(str(root / "images" / f"img{i}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(root / "masks" / f"img{i}.png"), m)
    return SegDataset(root)


# ----------------------------------------------------------------------------- wrapper

def test_predict_boxes_returns_full_res_logits():
    seg = SamBoxSegmenter(FakeSAM(), "fake")
    img = np.zeros((80, 96, 3), np.uint8)
    preds = seg.predict_boxes(img, [(10, 10, 46, 40), (55, 50, 90, 75)])
    assert len(preds) == 2 and seg.predictor.calls == 2 and seg.predictor.images == 1
    assert preds[0].logits.shape == (80, 96) and preds[0].logits.dtype == np.float32
    assert preds[0].box == (10, 10, 46, 40) and preds[0].score == pytest.approx(0.9)


def test_predict_boxes_no_box_skips_sam_and_validates_input():
    seg = SamBoxSegmenter(FakeSAM(), "fake")
    assert seg.predict_boxes(np.zeros((8, 8, 3), np.uint8), []) == []
    assert seg.predictor.images == 0
    with pytest.raises(ValueError):
        seg.predict_boxes(np.zeros((8, 8), np.uint8), [(0, 0, 4, 4)])


def test_merged_mask_sums_probabilities_like_auxol():
    hw = (10, 10)
    a = np.full(hw, -10.0, np.float32)
    a[2:5, 2:5] = 10.0
    weak = np.full(hw, np.log(0.3 / 0.7), np.float32)   # p = 0.3 everywhere
    m = merged_mask([BoxPrediction((0, 0, 10, 10), a, 1.0)], hw)
    assert m.sum() == 9
    # two weak maps of 0.3 each sum to 0.6 > 0.5, so AuxOL's rule marks them as lesion
    m2 = merged_mask([BoxPrediction((0, 0, 10, 10), weak, 1.0)] * 2, hw)
    assert m2.all()


def test_from_config_rejects_unknown_family_and_missing_checkpoint(tmp_path):
    with pytest.raises(ValueError):
        SamBoxSegmenter.from_config({"family": "nope"})
    with pytest.raises(FileNotFoundError):
        SamBoxSegmenter.from_config({"family": "sam1", "model_type": "vit_h",
                                     "checkpoint": "sam_vit_h_4b8939.pth"}, weights_dir=str(tmp_path))


# ----------------------------------------------------------------------------- cache

def test_cache_roundtrip(tmp_path):
    ds = make_dataset(tmp_path / "data")
    meta = cache_dataset(SamBoxSegmenter(FakeSAM(), "fake"), ds, tmp_path / "cache", min_box_size=16)
    assert meta["newly_cached"] == 4 and meta["components_dropped_below_min_size"] == 1
    e = load_entry(tmp_path / "cache", "img1")
    assert e["hw"] == (80, 96)
    assert e["boxes"] == boxes_from_mask(ds.load(1)["mask"], min_size=16) and len(e["boxes"]) == 2
    for box, lg in zip(e["boxes"], e["logits"]):
        assert lg.shape == (box[3] - box[1], box[2] - box[0]) and lg.dtype == np.float32
    expected = np.zeros((80, 96), np.uint8)
    for b in e["boxes"]:
        expected |= ellipse_in_box((80, 96), b)
    assert np.array_equal(e["sam_mask"], expected)
    assert json.loads((tmp_path / "cache" / "meta.json").read_text())["min_box_size"] == 16


def test_cache_resumes_without_recomputing(tmp_path):
    ds = make_dataset(tmp_path / "data")
    fake = FakeSAM()
    seg = SamBoxSegmenter(fake, "fake")
    cache_dataset(seg, ds, tmp_path / "cache", limit=2)
    first = fake.images
    meta = cache_dataset(seg, ds, tmp_path / "cache")
    assert meta["already_cached"] == 2 and meta["newly_cached"] == 2
    assert fake.images == first + 2
    assert not list((tmp_path / "cache").glob("*.tmp.npz"))


def test_cache_image_without_box(tmp_path):
    root = tmp_path / "data"
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir(parents=True)
    cv2.imwrite(str(root / "images" / "a.png"), np.zeros((30, 30, 3), np.uint8))
    m = np.zeros((30, 30), np.uint8)
    m[1:6, 1:6] = 1                                     # only a tiny lesion -> no box at 16 px
    cv2.imwrite(str(root / "masks" / "a.png"), m)
    meta = cache_dataset(SamBoxSegmenter(FakeSAM(), "fake"), SegDataset(root), tmp_path / "c")
    assert meta["images_without_box"] == 1
    e = load_entry(tmp_path / "c", "a")
    assert e["boxes"] == [] and e["sam_mask"].sum() == 0


# ----------------------------------------------------------------------------- baseline

def test_baseline_scores_and_files(tmp_path):
    ds = make_dataset(tmp_path / "data")
    cache_dataset(SamBoxSegmenter(FakeSAM(), "fake"), ds, tmp_path / "cache")
    rows = evaluate_cached(ds, tmp_path / "cache")
    assert [r["name"] for r in rows] == ds.names()
    for r in rows:
        assert 0.7 < r["dice"] < 1.0           # ellipse inside a rectangle: good, not perfect
        assert r["iou"] < r["dice"]
        assert r["hd95"] <= r["hd"]
    s = write_results(rows, tmp_path / "res", "fake_toy")
    assert s["n_images"] == 4
    assert s["metrics"]["dice"]["mean"] == pytest.approx(np.mean([r["dice"] for r in rows]))
    assert s["metrics_cropped_to_boxes"]["dice"]["mean"] == pytest.approx(np.mean([r["box_dice"] for r in rows]))
    with open(tmp_path / "res" / "fake_toy_per_image.csv") as f:
        assert len(list(csv.DictReader(f))) == 4


def test_baseline_refuses_missing_cache(tmp_path):
    ds = make_dataset(tmp_path / "data")
    cache_dataset(SamBoxSegmenter(FakeSAM(), "fake"), ds, tmp_path / "cache", limit=1)
    with pytest.raises(FileNotFoundError, match="cache_sam.py"):
        evaluate_cached(ds, tmp_path / "cache")


def test_run_baseline_script_end_to_end(tmp_path):
    """The script reads the experiment YAML, finds the cache by backbone name and writes the table."""
    ds = make_dataset(tmp_path / "data" / "toy")
    exp = {"name": "toy_exp", "backbone": {"family": "sam2", "model_id": "facebook/sam2.1-hiera-small"},
           "boxes": {"min_size": 16}, "datasets": ["toy"]}
    (tmp_path / "exp.yaml").write_text(yaml.safe_dump(exp))
    cache_dataset(SamBoxSegmenter(FakeSAM(), "sam2.1-hiera-small"), ds,
                  tmp_path / "cache" / "sam2.1-hiera-small" / "toy")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_baseline.py"),
                        "--experiment", str(tmp_path / "exp.yaml"), "--data-root", str(tmp_path / "data"),
                        "--cache-root", str(tmp_path / "cache"), "--out", str(tmp_path / "res")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "toy: n=4" in r.stdout
    with open(tmp_path / "res" / "toy_exp_table.csv") as f:
        row = next(csv.DictReader(f))
    assert row["dataset"] == "toy" and float(row["dice_mean"]) > 0.7 and "hd95_mean" in row


def test_experiment_configs_are_consistent():
    base = yaml.safe_load((ROOT / "configs" / "experiments" / "sam2_baseline.yaml").read_text())
    assert base["backbone"]["family"] == "sam2" and base["boxes"]["min_size"] == 16
    assert "pranet_test/CVC-ClinicDB" in base["datasets"] and "isic2018_valtest" in base["datasets"]
    rep = yaml.safe_load((ROOT / "configs" / "experiments" / "auxol_repro_samh.yaml").read_text())
    assert rep["backbone"]["family"] == "sam1"
    assert [d.split("/")[1] for d in rep["datasets"]] == rep["data"]["parts"]
