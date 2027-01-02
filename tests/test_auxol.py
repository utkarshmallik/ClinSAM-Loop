"""CPU tests for the U-Net, the AuxOL online learner, the stream runner and the carbon wrapper.

Learners in these tests use a narrow U-Net (base 8) and small crops so they run in seconds.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import types
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch.nn import functional as F

from clinsam.auxol import (LearnerConfig, OnlineLearner, PRESETS, dice_bce_loss, resolve_learner,
                           structure_loss, structure_loss_code)
from clinsam.cache import box_mask, cache_dataset, load_entry
from clinsam.carbon import track
from clinsam.sam2_wrapper import SamBoxSegmenter
from clinsam.stream import Source, build_order, evaluate_frozen, run_stream, summarise_run
from clinsam.unet import UNet, build_unet, count_params

from test_sam_cache_baseline import FakeSAM, make_dataset

ROOT = Path(__file__).resolve().parents[1]
TINY = replace(PRESETS["auxol_code"], unet_base=8, crop_size=32, batch_size=4)


def toy_entry(hw=(40, 48), box=(8, 6, 40, 34), sam_good=True):
    gt = np.zeros(hw, np.uint8)
    gt[10:30, 12:36] = 1
    x1, y1, x2, y2 = box
    s = np.where(gt > 0, 5.0, -5.0) if sam_good else np.full(hw, -5.0)
    entry = {"boxes": [box], "logits": [s[y1:y2, x1:x2].astype(np.float32)], "sam_mask": (s > 0).astype(np.uint8)}
    img = np.random.default_rng(0).integers(0, 256, hw + (3,), dtype=np.uint8)
    return img, gt, entry


# ----------------------------------------------------------------------------- U-Net

def test_unet_matches_auxol_size_and_shapes():
    assert 17.2e6 < count_params(UNet(4, bilinear=True, base=64)) < 17.35e6      # paper: 17.3M
    net = build_unet("unet", in_channels=4, base=8)
    assert net(torch.zeros(2, 4, 32, 32)).shape == (2, 1, 32, 32)
    assert net(torch.zeros(1, 4, 37, 45)).shape == (1, 1, 37, 45)                 # odd sizes are padded


def test_resnet_unet_option():
    pytest.importorskip("torchvision")
    net = build_unet("resnet34_unet", in_channels=4, pretrained=False)
    assert net(torch.zeros(2, 4, 64, 64)).shape == (2, 1, 64, 64)


# ----------------------------------------------------------------------------- settings

def test_presets_and_overrides():
    code = resolve_learner({"preset": "auxol_code"})
    assert (code.replacement, code.loss, code.crop_size, code.fourth_channel, code.crop_resize) == \
        ("fifo", "structure_code", 128, "binary", "pil")
    assert (code.batch_size, code.lr, code.weight_decay, code.alpha_k, code.alpha_step) == (32, 5e-4, 5e-4, 5, 0.05)
    paper = resolve_learner("auxol_paper")
    assert (paper.replacement, paper.loss, paper.crop_size, paper.fourth_channel) == \
        ("lowest_loss", "dice_bce", 256, "prob")
    assert resolve_learner({"preset": "auxol_code", "crop_size": 64}).crop_size == 64
    assert resolve_learner(None) == code
    with pytest.raises(KeyError):
        resolve_learner({"crop_sz": 1})


def test_experiment_configs_resolve():
    for name in ("clinsam_stream", "clinsam_stream_paper", "auxol_repro_samh"):
        cfg = yaml.safe_load((ROOT / "configs" / "experiments" / f"{name}.yaml").read_text())
        resolve_learner(cfg["learner"])
        for s in cfg["streams"]:
            assert s["order"] in ("sorted", "shuffle") and s["seeds"]
    rep = yaml.safe_load((ROOT / "configs" / "experiments" / "auxol_repro_samh.yaml").read_text())
    assert rep["streams"][0]["datasets"][3] == "pranet_test/Kvasir" and rep["streams"][0]["order"] == "sorted"


# ----------------------------------------------------------------------------- losses

def auxol_reference_structure_loss(pred, mask):
    """Copied from the official AuxOL code (qianxihaoyue/AuxOL, tool.py, MIT licence) for comparison."""
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))
    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()


def test_structure_code_reproduces_official_loss_exactly():
    torch.manual_seed(0)
    pred = torch.randn(5, 1, 40, 40)
    mask = (torch.rand(5, 1, 40, 40) > 0.6).float()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = auxol_reference_structure_loss(pred, mask)
    assert torch.allclose(structure_loss_code(pred, mask).mean(), ref, atol=1e-6)
    # ...and the official "weighted" BCE really is unweighted (legacy reduce flag), unlike PraNet's intent
    assert not torch.allclose(structure_loss(pred, mask).mean(), ref, atol=1e-4)


def test_losses_are_per_sample_and_low_when_right():
    mask = torch.zeros(2, 1, 32, 32)
    mask[:, :, 8:24, 8:24] = 1
    good, bad = (mask * 2 - 1) * 10, -(mask * 2 - 1) * 10
    for fn in (structure_loss_code, structure_loss, dice_bce_loss):
        assert fn(good, mask).shape == (2,)
        assert fn(good, mask).mean() < fn(bad, mask).mean()


# ----------------------------------------------------------------------------- inputs

def test_pil_resize_blanks_rgb_outside_sam_mask_like_official_code():
    img, _, entry = toy_entry(sam_good=True)
    box = entry["boxes"][0]
    pil = OnlineLearner(TINY, device="cpu").make_input(img, box, entry["logits"][0])
    cv = OnlineLearner(replace(TINY, crop_resize="cv2"), device="cpu").make_input(img, box, entry["logits"][0])
    assert pil.shape == cv.shape == (1, 4, 32, 32)
    outside = pil[0, 3] == 0
    assert outside.any() and pil[0, :3][:, outside].abs().max() == 0       # RGB zeroed where SAM says background
    assert cv[0, :3][:, cv[0, 3] == 0].abs().max() > 0                    # cv2 keeps the colours
    t = OnlineLearner(TINY, device="cpu").make_target(np.ones((10, 14), np.uint8))
    assert t.shape == (1, 1, 32, 32) and set(t.unique().tolist()) == {1.0}


# ----------------------------------------------------------------------------- online batch

def test_fifo_batch_keeps_newest_k():
    img, gt, entry = toy_entry()
    lr = OnlineLearner(TINY, device="cpu")
    for _ in range(7):
        lr.process(img, entry, gt)
    assert len(lr.batch_x) == 4 and lr.n_updates == 7


def test_lowest_loss_replacement_rule():
    cfg = replace(TINY, replacement="lowest_loss")
    img, gt, entry = toy_entry()
    lr = OnlineLearner(cfg, device="cpu")
    for _ in range(4):
        lr.process(img, entry, gt)
    assert len(lr.batch_x) == 4
    # make one stored sample look "already learned": a new, harder sample must replace exactly it
    lr.batch_loss = [5.0, -1.0, 5.0, 5.0]
    marker = lr.batch_x[1]
    lr.process(img, entry, gt)
    assert len(lr.batch_x) == 4 and all(x is not marker for x in lr.batch_x)
    # if every stored loss is higher than the new one, the batch is kept and the new sample dropped
    lr.batch_loss = [1e9] * 4
    before = list(lr.batch_x)
    lr.process(img, entry, gt)
    assert all(a is b for a, b in zip(before, lr.batch_x))


def test_learning_lowers_the_loss():
    """SAM misses the lesion; the U-Net (seeing the full crop, cv2 resize) learns it from corrections."""
    img, gt, entry = toy_entry(sam_good=False)
    lr = OnlineLearner(replace(TINY, lr=3e-3, crop_resize="cv2"), device="cpu", seed=0)
    losses = [lr.process(img, entry, gt)["loss"] for _ in range(40)]
    assert np.mean(losses[-5:]) < 0.6 * np.mean(losses[:5])


def test_official_resize_gives_black_input_when_sam_misses():
    """Documented quirk of the official code: no SAM mask -> RGB blanked -> all-zero U-Net input."""
    img, gt, entry = toy_entry(sam_good=False)
    x = OnlineLearner(TINY, device="cpu").make_input(img, entry["boxes"][0], entry["logits"][0])
    assert x.abs().max() == 0


# ----------------------------------------------------------------------------- prequential + alpha

def test_prediction_never_sees_the_current_correction():
    """Same history, same image, different corrections -> identical prediction for that image."""
    img, gt, entry = toy_entry()
    other = np.zeros_like(gt)
    other[0:5, 0:5] = 1
    a, b = OnlineLearner(TINY, device="cpu", seed=3), OnlineLearner(TINY, device="cpu", seed=3)
    for _ in range(6):                       # identical history
        a.process(img, entry, gt)
        b.process(img, entry, gt)
    pa = a.process(img, entry, gt)
    pb = b.process(img, entry, other)        # a "wrong" correction for the scored image
    assert np.array_equal(pa["fused"], pb["fused"]) and pa["alphas_used"] == pb["alphas_used"]


def test_alpha_schedule_sam_first_then_mean_of_previous_k():
    img, gt, entry = toy_entry()
    lr = OnlineLearner(TINY, device="cpu")
    used = [lr.process(img, entry, gt)["alphas_used"][0] for _ in range(8)]
    assert used[:5] == [1.0] * 5                                   # first K = 5 boxes: SAM alone
    assert used[5] == pytest.approx(np.mean(lr.best_alphas[0:5]))  # then mean of the previous 5 best
    assert used[7] == pytest.approx(np.mean(lr.best_alphas[2:7]))


def test_best_alpha_picks_the_better_model():
    lr = OnlineLearner(TINY, device="cpu")
    gt = np.zeros((20, 20), np.float32)
    gt[5:15, 5:15] = 1
    right, wrong = (gt * 2 - 1) * 8, -(gt * 2 - 1) * 8
    assert lr._best_alpha(right, wrong, gt) == 1.0           # SAM right, U-Net wrong
    assert lr._best_alpha(wrong, right, gt) == 0.0           # U-Net right


def test_frozen_evaluation_changes_nothing(tmp_path):
    img, gt, entry = toy_entry()
    lr = OnlineLearner(TINY, device="cpu")
    for _ in range(6):
        lr.process(img, entry, gt)
    w = [p.clone() for p in lr.net.parameters()]
    n_alpha, n_upd = len(lr.best_alphas), lr.n_updates
    out = lr.process(img, entry, learn=False)
    assert out["alphas_used"] == [pytest.approx(lr.current_alpha())]
    assert all(torch.equal(a, b) for a, b in zip(w, lr.net.parameters()))
    assert len(lr.best_alphas) == n_alpha and lr.n_updates == n_upd
    with pytest.raises(ValueError):
        lr.process(img, entry)                                # learning without a correction


def test_image_without_box_predicts_empty():
    img, gt, _ = toy_entry()
    out = OnlineLearner(TINY, device="cpu").process(img, {"boxes": [], "logits": [], "sam_mask": gt * 0}, gt)
    assert out["fused"].sum() == 0 and out["alphas_used"] == []


# ----------------------------------------------------------------------------- stream

def make_cached_source(tmp_path, ref, n=6, seed=0):
    ds = make_dataset(tmp_path / "data" / ref, n=n, seed=seed)
    cdir = tmp_path / "cache" / "sam2.1-hiera-small" / ref
    cache_dataset(SamBoxSegmenter(FakeSAM(), "sam2.1-hiera-small"), ds, cdir)
    return Source(ref, ds, cdir)


def test_build_order():
    class D:
        def __init__(self, n):
            self.n = n

        def __len__(self):
            return self.n
    srcs = [Source("a", D(2), Path(".")), Source("b", D(3), Path("."))]
    assert build_order(srcs, "sorted", None) == [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)]
    sh = build_order(srcs, "shuffle", 0)
    assert sorted(sh) == build_order(srcs, "sorted", None) and sh == build_order(srcs, "shuffle", 0)
    assert len(build_order(srcs, "sorted", None, limit=2)) == 2


def test_run_stream_and_external(tmp_path):
    src = make_cached_source(tmp_path, "toy")
    ext = make_cached_source(tmp_path, "ext", n=3, seed=1)
    lr = OnlineLearner(TINY, device="cpu")
    rows, masks = run_stream(lr, [src], build_order([src], "shuffle", 0), log_every=0)
    assert len(rows) == 6 and len(masks) == 6
    assert {"sam_dice", "sambox_dice", "ours_dice", "ours_hd95", "unet_dice", "gain_dice", "alpha", "loss"} <= set(rows[0])
    # alpha = 1 on the first image, so ours must equal SAM cut to its boxes exactly: zero gain
    assert rows[0]["ours_dice"] == rows[0]["sambox_dice"] and rows[0]["gain_dice"] == 0
    e0 = load_entry(src.cache_dir, rows[0]["name"])
    assert rows[0]["alpha"] == 1.0 and rows[0]["n_boxes"] == len(e0["boxes"])
    s = summarise_run(rows)
    assert s["all"]["n_images"] == 6 and "per_dataset" not in s
    erows = evaluate_frozen(lr, ext)
    assert len(erows) == 3 and all(r["alpha"] == pytest.approx(lr.current_alpha()) for r in erows)


def test_run_stream_script_end_to_end(tmp_path):
    for ref, n, seed in (("toyA", 6, 0), ("toyB", 4, 1), ("ext", 3, 2)):
        make_cached_source(tmp_path, ref, n=n, seed=seed)
    exp = {
        "name": "toy_exp", "backbone": {"family": "sam2", "model_id": "facebook/sam2.1-hiera-small"},
        "learner": {"preset": "auxol_code"}, "carbon": {"enabled": False},
        "streams": [{"name": "s1", "datasets": ["toyA"], "order": "shuffle", "seeds": [0, 1],
                     "external": ["ext"], "external_optional": ["missing_ds"]},
                    {"name": "rep", "datasets": ["toyA", "toyB"], "order": "sorted", "seeds": [7], "external": []}],
        "compare_with": {"toyA": {"sam_dsc": 90.0, "sam_hd": 10.0, "auxol_dsc": 93.0, "auxol_hd": 9.0}},
    }
    (tmp_path / "exp.yaml").write_text(yaml.safe_dump(exp))
    cmd = [sys.executable, str(ROOT / "scripts" / "run_stream.py"), "--experiment", str(tmp_path / "exp.yaml"),
           "--data-root", str(tmp_path / "data"), "--cache-root", str(tmp_path / "cache"),
           "--results", str(tmp_path / "res"), "--ckpt-dir", str(tmp_path / "ck"), "--device", "cpu",
           "--learner-override", json.dumps({"unet_base": 8, "crop_size": 32, "batch_size": 4}),
           "--log-every", "0"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    out = tmp_path / "res" / "stream" / "toy_exp" / "s1"
    for f in ("seed0_per_image.csv", "seed1_per_image.csv", "seed0_external_ext.csv", "summary.json",
              "running_dice.png", "alpha.png", "examples.png"):
        assert (out / f).exists(), f
    summ = json.loads((out / "summary.json").read_text())
    assert summ["across_seeds"]["ours_dice"]["n_seeds"] == 2
    assert set(summ["external_across_seeds"]["ext"]) == {"sam_dice", "sambox_dice", "ours_dice"}
    assert "gain_vs_sambox_dice" in summ["across_seeds"] and "sambox_hd95" in summ["across_seeds"]
    assert summ["learner"]["unet_base"] == 8 and summ["learner"]["replacement"] == "fifo"
    assert "[skip] optional external test missing_ds" in r.stdout
    rep = tmp_path / "res" / "stream" / "toy_exp" / "rep"
    with open(rep / "vs_table1.csv") as f:
        row = next(csv.DictReader(f))
    assert row["part"] == "toyA" and float(row["auxol_dice_table1"]) == 93.0
    assert json.loads((rep / "summary.json").read_text())["per_seed"]["7"]["stream"]["per_dataset"]
    assert (tmp_path / "ck" / "toy_exp" / "s1" / "seed1.pt").exists()
    # only the example images' masks are kept (at most 3 best + 1 worst), not one per image
    with np.load(out / "seed0_masks.npz") as z:
        assert 1 <= len(json.loads(str(z["meta"]))) <= 4
    # resume: a second run reuses the finished seeds and gives the same summary
    before = json.loads((out / "summary.json").read_text())
    r2 = subprocess.run(cmd, capture_output=True, text=True)
    assert r2.returncode == 0, r2.stderr[-3000:]
    assert r2.stdout.count("[resume]") == 3
    after = json.loads((out / "summary.json").read_text())
    assert after["across_seeds"] == before["across_seeds"] and (out / "examples.png").exists()


def test_run_stream_script_limit_only_needs_those_images_cached(tmp_path):
    """Smoke-test mode: cache_sam.py --limit 5 then run_stream.py --limit 5 (sorted order) must work."""
    ds = make_dataset(tmp_path / "data" / "part", n=6)
    cache_dataset(SamBoxSegmenter(FakeSAM(), "sam2.1-hiera-small"), ds,
                  tmp_path / "cache" / "sam2.1-hiera-small" / "part", limit=3)
    exp = {"name": "smoke", "backbone": {"family": "sam2", "model_id": "facebook/sam2.1-hiera-small"},
           "learner": {"preset": "auxol_code"},
           "streams": [{"name": "s", "datasets": ["part"], "order": "sorted", "seeds": [0], "external": ["part"]}]}
    (tmp_path / "e.yaml").write_text(yaml.safe_dump(exp))
    base = [sys.executable, str(ROOT / "scripts" / "run_stream.py"), "--experiment", str(tmp_path / "e.yaml"),
            "--data-root", str(tmp_path / "data"), "--cache-root", str(tmp_path / "cache"),
            "--results", str(tmp_path / "res"), "--device", "cpu", "--log-every", "0",
            "--learner-override", json.dumps({"unet_base": 8, "crop_size": 32, "batch_size": 4})]
    r = subprocess.run(base + ["--limit", "3"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    r = subprocess.run(base + ["--limit", "4"], capture_output=True, text=True)
    assert r.returncode != 0 and "cache_sam.py first" in r.stderr


def test_run_stream_script_needs_the_cache(tmp_path):
    make_dataset(tmp_path / "data" / "nocache", n=2)
    exp = {"name": "x", "backbone": {"family": "sam2", "model_id": "facebook/sam2.1-hiera-small"},
           "learner": {"preset": "auxol_code"},
           "streams": [{"name": "s", "datasets": ["nocache"], "order": "sorted", "seeds": [0]}]}
    (tmp_path / "e.yaml").write_text(yaml.safe_dump(exp))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_stream.py"), "--experiment", str(tmp_path / "e.yaml"),
                        "--data-root", str(tmp_path / "data"), "--cache-root", str(tmp_path / "cache"),
                        "--results", str(tmp_path / "res")], capture_output=True, text=True)
    assert r.returncode != 0 and "run scripts/cache_sam.py first" in r.stderr


# ----------------------------------------------------------------------------- carbon

def test_carbon_without_codecarbon_warns_and_runs(monkeypatch):
    monkeypatch.setitem(sys.modules, "codecarbon", None)        # import fails
    with pytest.warns(UserWarning, match="NOT logged"):
        with track("x", output_dir="unused") as t:
            assert t is None


def test_carbon_with_codecarbon(monkeypatch, tmp_path):
    calls = {}

    class FakeTracker:
        def __init__(self, **kw):
            calls["kw"] = kw

        def start(self):
            calls["started"] = True

        def stop(self):
            (Path(calls["kw"]["output_dir"]) / calls["kw"]["output_file"]).write_text("run,emissions\nx,0.001\n")
            return 0.001

    fake = types.SimpleNamespace(EmissionsTracker=FakeTracker, OfflineEmissionsTracker=FakeTracker)
    monkeypatch.setitem(sys.modules, "codecarbon", fake)
    with track("proj", output_dir=tmp_path):
        pass
    assert calls["started"] and calls["kw"]["project_name"] == "proj" and "save_to_file" not in calls["kw"]
    assert (tmp_path / "emissions.csv").exists()
    with track("proj2", output_dir=tmp_path, country_iso_code="IND"):
        pass
    assert calls["kw"]["country_iso_code"] == "IND"


def test_box_mask_drops_sam_spill_outside_boxes():
    hw = (30, 30)
    logits = np.full(hw, -5.0, np.float32)
    logits[5:25, 5:25] = 5.0                       # SAM's mask spills outside the box below
    box = (10, 10, 20, 20)
    entry = {"hw": hw, "boxes": [box], "logits": [logits[10:20, 10:20]], "sam_mask": (logits > 0).astype(np.uint8)}
    m = box_mask(entry)
    assert m.sum() == 100 and entry["sam_mask"].sum() == 400
    img = np.zeros(hw + (3,), np.uint8)
    out = OnlineLearner(TINY, device="cpu").process(img, entry, learn=False)   # alpha 1 = SAM only
    assert np.array_equal(out["fused"], m)
