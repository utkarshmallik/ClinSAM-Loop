"""CPU tests for app/demo.py (mocked SAM, tiny U-Net). The Gradio UI itself is built only if gradio is installed."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from clinsam.auxol import PRESETS, OnlineLearner
from clinsam.sam2_wrapper import SamBoxSegmenter

from test_sam_cache_baseline import FakeSAM, make_dataset
from test_auxol import make_cached_source

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("demo", ROOT / "app" / "demo.py")
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)

TINY = replace(PRESETS["auxol_code"], unet_base=8, crop_size=32, batch_size=4)


def test_parse_box():
    assert demo.parse_box("10, 20, 30, 40") == (10, 20, 30, 40)
    for bad in ("1,2,3", "30,20,10,40", "a,b,c,d"):
        with pytest.raises(ValueError):
            demo.parse_box(bad)


def test_segment_and_report_with_saved_learner(tmp_path):
    ds = make_dataset(tmp_path / "d", n=3)
    lr = OnlineLearner(TINY, device="cpu")
    seg = SamBoxSegmenter(FakeSAM(), "fake")
    for i in range(3):                                    # a few updates, then save like run_stream.py
        s = ds.load(i)
        res = demo.segment(seg, None, s["image"], demo.boxes_from_mask(s["mask"], 16))
        entry = {"hw": s["image"].shape[:2], "boxes": res["boxes"],
                 "logits": [demo.crop(p.logits, p.box) for p in seg.predict_boxes(s["image"], res["boxes"])],
                 "sam_mask": res["sam"]}
        lr.process(s["image"], entry, s["mask"])
    torch.save(lr.state(), tmp_path / "seed0.pt")
    loaded = demo.load_learner(tmp_path / "seed0.pt", device="cpu")
    assert loaded.current_alpha() == lr.current_alpha()

    s = ds.load(1)
    res = demo.segment(seg, loaded, s["image"], demo.boxes_from_mask(s["mask"], 16))
    assert res["ours"].shape == s["mask"].shape and res["alpha"] == pytest.approx(lr.current_alpha())
    txt = demo.report(res, s["mask"])
    assert "Dice vs ground truth" in txt and "ClinSAM-Loop" in txt
    assert "Agreement" in demo.report(res, None)
    assert "No U-Net checkpoint" in demo.report(demo.segment(seg, None, s["image"], [(0, 0, 40, 40)]), None)
    img = demo.overlay(s["image"], [(s["mask"], demo.GT_COLOUR), (res["ours"], demo.OURS_COLOUR)], res["boxes"])
    assert img.shape == s["image"].shape and not np.array_equal(img, s["image"])


def test_replay_from_stream_results(tmp_path):
    make_cached_source(tmp_path, "toy", n=5)
    exp = {"name": "e", "backbone": {"family": "sam2", "model_id": "facebook/sam2.1-hiera-small"},
           "learner": {"preset": "auxol_code"},
           "streams": [{"name": "s", "datasets": ["toy"], "order": "shuffle", "seeds": [2, 10], "external": []}]}
    (tmp_path / "e.yaml").write_text(yaml.safe_dump(exp))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_stream.py"), "--experiment", str(tmp_path / "e.yaml"),
                        "--data-root", str(tmp_path / "data"), "--cache-root", str(tmp_path / "cache"),
                        "--results", str(tmp_path / "res"), "--device", "cpu", "--log-every", "0", "--no-carbon",
                        "--learner-override", json.dumps({"unet_base": 8, "crop_size": 32, "batch_size": 4})],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    res = tmp_path / "res"
    assert demo.list_streams(res) == ["e/s"]
    rows = demo.load_stream_rows(res, "e/s")
    with open(res / "stream" / "e" / "s" / "seed2_per_image.csv") as f:
        assert len(rows) == 5 and rows[0]["name"] == f.readlines()[1].split(",")[2]   # seed 2 before seed 10
    fig = demo.replay_figure(rows, 3)
    assert len(fig.axes) == 2 and len(fig.axes[0].lines) == 3
    assert "ClinSAM-Loop: Dice" in demo.stream_note(res, "e/s")
    assert demo.list_streams(tmp_path / "nothing") == []


def test_build_ui_if_gradio_installed(tmp_path):
    pytest.importorskip("gradio")
    ds = make_dataset(tmp_path / "d", n=2)
    ui = demo.build_ui(SamBoxSegmenter(FakeSAM(), "fake"), None, ds, tmp_path)
    assert ui is not None
