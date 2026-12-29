"""CPU tests for src/clinsam/data.py and src/clinsam/prepare.py using tiny synthetic images."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from clinsam.data import (SegDataset, binarize_mask, boxes_from_mask, crop, jitter_box, paste_crop,
                          read_image, read_mask, resize_crop, stream_order, subset_by_names)
from clinsam.prepare import find_pairs, prepare, prepare_pranet, SPECS, UNIONS

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- helpers

def two_blob_mask(h=64, w=80) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    m[5:20, 10:30] = 1      # box (10, 5, 30, 20)
    m[40:60, 50:70] = 1     # box (50, 40, 70, 60)
    return m


def write_rgb(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def write_gray(path: Path, arr: np.ndarray, jpeg_quality: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if jpeg_quality else []
    assert cv2.imwrite(str(path), arr, params)


def rand_img(rng, h=64, w=80) -> np.ndarray:
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


# ----------------------------------------------------------------------------- masks

def test_binarize_0_255_threshold_128():
    m = np.array([[0, 127, 128, 255]], np.uint8)
    assert binarize_mask(m).tolist() == [[0, 0, 1, 1]]


def test_binarize_keeps_0_1_and_bool():
    assert binarize_mask(np.array([[0, 1]], np.uint8)).tolist() == [[0, 1]]
    assert binarize_mask(np.array([[False, True]])).tolist() == [[0, 1]]


def test_binarize_colour_mask_uses_max_channel():
    m = np.zeros((1, 2, 3), np.uint8)
    m[0, 1, 2] = 255
    assert binarize_mask(m).tolist() == [[0, 1]]


def test_jpeg_mask_is_cleaned(tmp_path):
    """JPEG compression leaves grey edge pixels; thresholding at 128 must recover the shape."""
    mask = two_blob_mask() * 255
    write_gray(tmp_path / "m.jpg", mask, jpeg_quality=60)
    raw = cv2.imread(str(tmp_path / "m.jpg"), 0)
    assert len(np.unique(raw)) > 2                    # really is noisy
    m = read_mask(tmp_path / "m.jpg")
    assert set(np.unique(m)) <= {0, 1}
    dice = 2 * (m & two_blob_mask()).sum() / (m.sum() + two_blob_mask().sum())
    assert dice > 0.97


def test_read_image_grey_and_rgba_become_rgb(tmp_path):
    write_gray(tmp_path / "g.png", np.full((4, 5), 100, np.uint8))
    rgba = np.zeros((4, 5, 4), np.uint8)
    rgba[..., 2] = 200  # red in BGRA order
    cv2.imwrite(str(tmp_path / "a.png"), rgba)
    assert read_image(tmp_path / "g.png").shape == (4, 5, 3)
    a = read_image(tmp_path / "a.png")
    assert a.shape == (4, 5, 3) and a[0, 0, 0] == 200  # red is channel 0 in RGB


# ----------------------------------------------------------------------------- boxes

def test_one_box_per_component_exclusive_ends():
    boxes = boxes_from_mask(two_blob_mask())
    assert boxes == [(10, 5, 30, 20), (50, 40, 70, 60)]
    m = two_blob_mask()
    for b in boxes:
        assert crop(m, b).all()  # tight box around a rectangle is fully foreground


def test_box_min_size_filter_like_auxol():
    m = two_blob_mask()
    m[0:3, 0:3] = 1          # tiny 3x3 speck
    assert len(boxes_from_mask(m)) == 3
    assert len(boxes_from_mask(m, min_size=16)) == 1   # 20x15 blob is dropped too (height 15)


def test_empty_mask_gives_no_boxes():
    assert boxes_from_mask(np.zeros((10, 10), np.uint8)) == []


def test_diagonal_touching_pixels_are_one_object():
    m = np.zeros((6, 6), np.uint8)
    m[1, 1] = m[2, 2] = 1      # 8-connectivity joins them
    assert boxes_from_mask(m) == [(1, 1, 3, 3)]


def test_jitter_keeps_size_stays_inside_and_is_reproducible():
    box = (10, 10, 50, 40)
    for seed in range(20):
        b = jitter_box(box, 0.05, (60, 60), np.random.default_rng(seed))
        assert (b[2] - b[0], b[3] - b[1]) == (40, 30)
        assert b[0] >= 0 and b[1] >= 0 and b[2] <= 60 and b[3] <= 60
        assert abs(b[0] - 10) == 2 and abs(b[1] - 10) == 2   # 5% of 40 and of 30, rounded
    a = jitter_box(box, 0.05, (60, 60), np.random.default_rng(1))
    assert a == jitter_box(box, 0.05, (60, 60), np.random.default_rng(1))
    assert jitter_box(box, 0.0, (60, 60), np.random.default_rng(0)) == box


def test_jitter_clamps_at_image_edge():
    b = jitter_box((0, 0, 20, 20), 0.5, (20, 20), np.random.default_rng(0))
    assert b == (0, 0, 20, 20)


def test_crop_resize_paste_roundtrip():
    m = two_blob_mask()
    b = (50, 40, 70, 60)
    r = resize_crop(crop(m, b), 256, is_mask=True)
    assert r.shape == (256, 256) and set(np.unique(r)) == {1}
    back = paste_crop(m.shape, crop(m, b), b)
    assert back.shape == m.shape and back.sum() == crop(m, b).sum()
    img = np.zeros((64, 80, 3), np.uint8)
    assert resize_crop(crop(img, b), 128).shape == (128, 128, 3)


# ----------------------------------------------------------------------------- dataset

def make_prepared(root: Path, n=5, seed=0):
    rng = np.random.default_rng(seed)
    for i in range(n):
        write_rgb(root / "images" / f"s{i}.jpg", rand_img(rng))
        write_gray(root / "masks" / f"s{i}.png", two_blob_mask())


def test_segdataset_loads_sorted_pairs(tmp_path):
    make_prepared(tmp_path, n=3)
    ds = SegDataset(tmp_path)
    assert ds.names() == ["s0", "s1", "s2"]
    s = ds.load(1)
    assert s["image"].shape == (64, 80, 3) and s["mask"].shape == (64, 80)
    assert set(np.unique(s["mask"])) <= {0, 1}
    assert subset_by_names(ds, ["s2", "s0"]) == [2, 0]
    with pytest.raises(KeyError):
        subset_by_names(ds, ["nope"])


def test_segdataset_rejects_image_without_mask(tmp_path):
    make_prepared(tmp_path, n=2)
    write_rgb(tmp_path / "images" / "orphan.png", np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(ValueError):
        SegDataset(tmp_path)


def test_stream_order():
    assert stream_order(5, None) == [0, 1, 2, 3, 4]
    a, b = stream_order(50, 0), stream_order(50, 1)
    assert sorted(a) == list(range(50)) and a != b
    assert a == stream_order(50, 0)


# ----------------------------------------------------------------------------- prepare: per-dataset layouts

def fake_kvasir(root: Path, n=4):
    rng = np.random.default_rng(1)
    for i in range(n):
        write_rgb(root / "Kvasir-SEG" / "images" / f"cju{i}.jpg", rand_img(rng))
        write_gray(root / "Kvasir-SEG" / "masks" / f"cju{i}.jpg", two_blob_mask() * 255, jpeg_quality=70)


def test_prepare_kvasir(tmp_path):
    fake_kvasir(tmp_path / "raw")
    s = prepare(tmp_path / "raw", tmp_path / "out", kind="kvasir", expected_count=4)
    assert s["count"] == 4 and s["warnings"] == [] and s["multi_object_images"] == 4
    ds = SegDataset(tmp_path / "out")
    assert len(ds) == 4
    assert all(p.image_path.suffix == ".jpg" and p.mask_path.suffix == ".png" for p in ds.samples)
    m = cv2.imread(str(ds.samples[0].mask_path), 0)
    assert set(np.unique(m)) <= {0, 1}
    assert (tmp_path / "out" / "manifest.csv").exists()
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["count"] == 4


def test_prepare_warns_on_count_mismatch_and_refuses_overwrite(tmp_path):
    fake_kvasir(tmp_path / "raw", n=2)
    s = prepare(tmp_path / "raw", tmp_path / "out", kind="kvasir", expected_count=1000)
    assert any("expected 1000" in w for w in s["warnings"])
    with pytest.raises(FileExistsError):
        prepare(tmp_path / "raw", tmp_path / "out", kind="kvasir")
    assert prepare(tmp_path / "raw", tmp_path / "out", kind="kvasir", overwrite=True)["count"] == 2


def test_prepare_cvc_tiff_layout(tmp_path):
    rng = np.random.default_rng(2)
    for i in (1, 2, 10):
        write_rgb(tmp_path / "raw" / "CVC-ClinicDB" / "Original" / f"{i}.tif", rand_img(rng))
        write_gray(tmp_path / "raw" / "CVC-ClinicDB" / "Ground Truth" / f"{i}.tif", two_blob_mask() * 255)
    s = prepare(tmp_path / "raw", tmp_path / "out", kind="cvc_clinicdb")
    assert s["count"] == 3
    assert sorted(p.name for p in (tmp_path / "out" / "images").iterdir()) == ["1.png", "10.png", "2.png"]


def test_prepare_isic_strips_segmentation_suffix(tmp_path):
    rng = np.random.default_rng(3)
    raw = tmp_path / "raw"
    for i in range(3):
        write_rgb(raw / "ISIC2018_Task1-2_Training_Input" / f"ISIC_000000{i}.jpg", rand_img(rng))
        write_gray(raw / "ISIC2018_Task1_Training_GroundTruth" / f"ISIC_000000{i}_segmentation.png",
                   two_blob_mask() * 255)
    (raw / "ISIC2018_Task1-2_Training_Input" / "LICENSE.txt").write_text("x")   # must be ignored
    # a test split in the same raw folder must not be picked up by the train spec
    write_rgb(raw / "ISIC2018_Task1-2_Test_Input" / "ISIC_0099999.jpg", rand_img(rng))
    write_gray(raw / "ISIC2018_Task1_Test_GroundTruth" / "ISIC_0099999_segmentation.png", two_blob_mask() * 255)
    s = prepare(raw, tmp_path / "out", kind="isic2018_train")
    assert s["count"] == 3
    assert SegDataset(tmp_path / "out").names() == [f"ISIC_000000{i}" for i in range(3)]
    assert prepare(raw, tmp_path / "out_test", kind="isic2018_test")["count"] == 1


def test_prepare_isic_valtest_union(tmp_path):
    """Sprint 1 ISIC stream = validation + test split in one folder; train is ignored."""
    rng = np.random.default_rng(7)
    raw = tmp_path / "raw"
    for split, ids in (("Validation", (1, 2)), ("Test", (5, 6, 7)), ("Training", (9,))):
        inp = "ISIC2018_Task1-2_%s_Input" % split
        gt = "ISIC2018_Task1_%s_GroundTruth" % split
        for i in ids:
            write_rgb(raw / inp / f"ISIC_{i:07d}.jpg", rand_img(rng))
            write_gray(raw / gt / f"ISIC_{i:07d}_segmentation.png", two_blob_mask() * 255)
    s = prepare(raw, tmp_path / "out", kind="isic2018_valtest", expected_count=5)
    assert s["count"] == 5 and s["warnings"] == []
    assert SegDataset(tmp_path / "out").names() == [f"ISIC_{i:07d}" for i in (1, 2, 5, 6, 7)]


def test_prepare_ph2_nested_bmp(tmp_path):
    rng = np.random.default_rng(4)
    for name in ("IMD002", "IMD003"):
        base = tmp_path / "raw" / "PH2 Dataset images" / name
        write_rgb(base / f"{name}_Dermoscopic_Image" / f"{name}.bmp", rand_img(rng))
        write_gray(base / f"{name}_lesion" / f"{name}_lesion.bmp", two_blob_mask() * 255)
        write_gray(base / f"{name}_roi" / f"{name}_R1.bmp", two_blob_mask() * 255)  # ignored
    s = prepare(tmp_path / "raw", tmp_path / "out", kind="ph2")
    assert s["count"] == 2
    assert SegDataset(tmp_path / "out").names() == ["IMD002", "IMD003"]


def test_prepare_ph2_kaggle_layouts_and_size_check(tmp_path):
    """The Kaggle mirror's layout isn't confirmed, so both the nested and a flat layout must work,
    and images that are not 768x560 must be reported."""
    rng = np.random.default_rng(8)
    nested = tmp_path / "nested" / "PH2Dataset" / "PH2 Dataset images" / "IMD010"
    write_rgb(nested / "IMD010_Dermoscopic_Image" / "IMD010.bmp", rand_img(rng, 560, 768))
    m = np.zeros((560, 768), np.uint8)
    m[100:300, 200:500] = 255
    write_gray(nested / "IMD010_lesion" / "IMD010_lesion.bmp", m)
    s = prepare(tmp_path / "nested", tmp_path / "o1", kind="ph2_kaggle", expected_count=1, expected_hw=(560, 768))
    assert s["count"] == 1 and s["warnings"] == [] and s["images_off_expected_size"] == 0
    flat = tmp_path / "flat"
    write_rgb(flat / "images" / "IMD011.bmp", rand_img(rng, 560, 768))
    write_gray(flat / "masks" / "IMD011_lesion.bmp", m)
    write_rgb(flat / "images" / "IMD012.bmp", rand_img(rng, 576, 767))
    write_gray(flat / "masks" / "IMD012_lesion.bmp", np.zeros((576, 767), np.uint8))
    s = prepare(flat, tmp_path / "o2", kind="ph2_kaggle", expected_count=200, expected_hw=(560, 768))
    assert s["count"] == 2 and s["images_off_expected_size"] == 1 and s["empty_masks"] == 1
    assert any("not 768x560" in w for w in s["warnings"]) and any("expected 200" in w for w in s["warnings"])


def test_prepare_skips_size_mismatch(tmp_path):
    rng = np.random.default_rng(5)
    write_rgb(tmp_path / "raw" / "images" / "a.png", rand_img(rng))
    write_gray(tmp_path / "raw" / "masks" / "a.png", np.zeros((10, 10), np.uint8))
    write_rgb(tmp_path / "raw" / "images" / "b.png", rand_img(rng))
    write_gray(tmp_path / "raw" / "masks" / "b.png", two_blob_mask() * 255)
    s = prepare(tmp_path / "raw", tmp_path / "out", kind="generic")
    assert s["count"] == 1 and any("differ in size" in w for w in s["warnings"])


def test_find_pairs_reports_what_it_tried(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="tried"):
        find_pairs(tmp_path / "empty", SPECS["kvasir"])


# ----------------------------------------------------------------------------- prepare: AuxOL layout

def fake_pranet(root: Path):
    rng = np.random.default_rng(6)
    for part, n in (("CVC-ClinicDB", 2), ("Kvasir", 3)):
        for i in range(n):
            write_rgb(root / "TestDataset" / part / "images" / f"{i}.png", rand_img(rng))
            write_gray(root / "TestDataset" / part / "masks" / f"{i}.png", two_blob_mask() * 255)


def test_prepare_pranet_auxol_format_matches_official_loader(tmp_path):
    fake_pranet(tmp_path / "raw")
    res = prepare_pranet(tmp_path / "raw", tmp_path / "TestDatasets" / "Polyp", fmt="auxol",
                         parts=["CVC-ClinicDB", "Kvasir"], expected={"Kvasir": 3})
    assert res["Kvasir"]["count"] == 3 and res["Kvasir"]["warnings"] == []
    kv = tmp_path / "TestDatasets" / "Polyp" / "Kvasir"
    imgs = sorted(p.name for p in (kv / "images").iterdir())
    masks = sorted(p.name for p in (kv / "masks").iterdir())
    assert imgs == masks                                  # official code opens masks by image file name
    m = cv2.imread(str(kv / "masks" / imgs[0]), 0)
    assert set(np.unique(m)) == {0, 255}                  # it thresholds at 127
    # the official loader's box rule (cv2 stats, >=16 px) sees the big blob only
    assert len(boxes_from_mask(m > 127, min_size=16)) == 1


def test_prepare_pranet_missing_part(tmp_path):
    fake_pranet(tmp_path / "raw")
    with pytest.raises(FileNotFoundError, match="ETIS"):
        prepare_pranet(tmp_path / "raw", tmp_path / "out", parts=["ETIS-LaribPolypDB"])


# ----------------------------------------------------------------------------- configs + script

def test_all_dataset_configs_are_valid():
    cfgs = sorted((ROOT / "configs" / "datasets").glob("*.yaml"))
    assert len(cfgs) == 6
    kinds = set(SPECS) | set(UNIONS) | {"pranet"}
    for c in cfgs:
        cfg = yaml.safe_load(c.read_text())
        assert {"name", "kind", "raw_subdir", "outputs", "expected_count", "source"} <= set(cfg), c.name
        assert cfg["kind"] in kinds, c.name
        assert set(cfg["outputs"]) <= {"clinsam", "auxol"}, c.name
    enabled = {yaml.safe_load(c.read_text())["name"] for c in cfgs
               if yaml.safe_load(c.read_text()).get("enabled", True)}
    assert enabled == {"kvasir", "pranet_test", "isic2018_valtest"}   # Sprint 1 data
    ph2 = yaml.safe_load((ROOT / "configs" / "datasets" / "ph2.yaml").read_text())
    assert ph2["kind"] == "ph2_kaggle" and ph2["expected_hw"] == [560, 768] and ph2["enabled"] is False
    pr = yaml.safe_load((ROOT / "configs" / "datasets" / "pranet_test.yaml").read_text())
    assert pr["expected_count"]["Kvasir"] == 100
    assert pr["parts"] == ["CVC-ClinicDB", "CVC-ColonDB", "ETIS-LaribPolypDB", "Kvasir", "CVC-300"]


def test_repro_config_matches_table_i():
    cfg = yaml.safe_load((ROOT / "configs" / "experiments" / "auxol_repro_samh.yaml").read_text())
    assert cfg["compare_with"]["Kvasir"] == {"sam_dsc": 90.34, "sam_hd": 39.79,
                                             "auxol_dsc": 93.00, "auxol_hd": 59.64}
    from clinsam.auxol import resolve_learner
    lc = resolve_learner(cfg["learner"])
    assert lc.batch_size == 32 and lc.lr == 0.0005 and lc.alpha_k == 5 and lc.replacement == "fifo"
    assert cfg["backbone"]["model_type"] == "vit_h"


def test_prepare_script_with_config(tmp_path):
    import subprocess
    import sys
    fake_kvasir(tmp_path / "raw" / "kvasir-seg", n=3)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_data.py"),
                        "--config", str(ROOT / "configs" / "datasets" / "kvasir.yaml"),
                        "--raw-root", str(tmp_path / "raw"), "--data-root", str(tmp_path / "data"),
                        "--summary-dir", str(tmp_path / "results")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "expected 1000 samples, prepared 3" in r.stdout
    assert json.loads((tmp_path / "results" / "kvasir_clinsam.json").read_text())["count"] == 3
    assert len(SegDataset(tmp_path / "data" / "kvasir")) == 3


def test_prepare_script_all_skips_disabled_and_missing(tmp_path):
    import subprocess
    import sys
    fake_kvasir(tmp_path / "raw" / "kvasir-seg", n=2)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_data.py"), "--all",
                        "--raw-root", str(tmp_path / "raw"), "--data-root", str(tmp_path / "data")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "[skip] ph2: disabled" in r.stdout and "[skip] isic2018_train: disabled" in r.stdout
    assert "[skip] pranet_test: raw folder not found" in r.stdout
    assert len(SegDataset(tmp_path / "data" / "kvasir")) == 2
