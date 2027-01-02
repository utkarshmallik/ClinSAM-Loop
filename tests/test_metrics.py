"""CPU tests for Dice, IoU, HD and HD95."""

from __future__ import annotations

import numpy as np
import pytest

from clinsam.metrics import all_metrics, dice, hausdorff, hd, hd95, iou, summarise


def square(h=50, w=60, y=10, x=10, s=20):
    m = np.zeros((h, w), np.uint8)
    m[y:y + s, x:x + s] = 1
    return m


def test_dice_iou_identical_and_disjoint():
    a = square()
    assert dice(a, a) == pytest.approx(1.0)
    assert iou(a, a) == pytest.approx(1.0)
    b = square(x=35)
    # disjoint: only the smoothing term is left
    assert dice(a, b) == pytest.approx(1 / (400 + 400 + 1))
    assert iou(a, b) == pytest.approx(1 / (800 + 1))


def test_dice_matches_auxol_formula():
    a, b = square(), square(x=15)            # overlap 20 x 15 = 300
    assert dice(a, b) == pytest.approx((2 * 300 + 1) / (400 + 400 + 1))
    assert iou(a, b) == pytest.approx((300 + 1) / (500 + 1))
    assert dice(a, b, smooth=0) == pytest.approx(600 / 800)


def test_both_empty_is_perfect():
    z = np.zeros((10, 10), np.uint8)
    assert dice(z, z) == 1.0 and iou(z, z) == 1.0 and hd(z, z) == 0.0


def test_hd_of_shifted_square_is_the_shift():
    a, b = square(), square(x=15)
    assert hd(a, b) == pytest.approx(5.0)
    assert hd95(a, b) == pytest.approx(5.0)


def test_hd95_ignores_a_far_outlier_but_hd_does_not():
    a = square(h=100, w=100, y=20, x=20, s=40)
    b = a.copy()
    b[95, 95] = 1                             # one stray pixel far away
    assert hd(a, b) > 40
    assert hd95(a, b) < 2


def test_empty_prediction_is_clipped_to_diagonal():
    gt = square()
    empty = np.zeros_like(gt)
    diag = np.hypot(*gt.shape)
    assert hd(empty, gt) == pytest.approx(diag)
    assert hd95(empty, gt) == pytest.approx(diag)
    assert hausdorff(empty, gt, clip_to_diagonal=False) == float("inf")


def test_hd_is_symmetric():
    a, b = square(), square(y=12, x=18, s=10)
    assert hd(a, b) == pytest.approx(hd(b, a))


def test_all_metrics_and_summary():
    a, b = square(), square(x=15)
    m = all_metrics(a, b)
    assert set(m) == {"dice", "iou", "hd", "hd95"}
    s = summarise([m, all_metrics(a, a)])
    assert s["dice"]["n"] == 2
    assert s["dice"]["mean"] == pytest.approx((m["dice"] + 1.0) / 2)
    assert s["dice"]["std"] == pytest.approx(np.std([m["dice"], 1.0], ddof=1))


def test_hd_matches_monai_when_available():
    """Cross-check against MONAI, which the official AuxOL code uses for HD."""
    torch = pytest.importorskip("torch")
    monai_metrics = pytest.importorskip("monai.metrics")
    rng = np.random.default_rng(0)
    for _ in range(5):
        a = np.zeros((64, 64), np.uint8)
        b = np.zeros((64, 64), np.uint8)
        y, x = rng.integers(5, 30, 2)
        a[y:y + 20, x:x + 25] = 1
        y2, x2 = rng.integers(5, 30, 2)
        b[y2:y2 + 18, x2:x2 + 22] = 1
        b[rng.integers(0, 64), rng.integers(0, 64)] = 1
        A = torch.from_numpy(a)[None, None]
        B = torch.from_numpy(b)[None, None]
        ref = float(monai_metrics.compute_hausdorff_distance(A, B))
        ref95 = float(monai_metrics.compute_hausdorff_distance(A, B, percentile=95))
        assert hd(a, b) == pytest.approx(ref, abs=1e-4)
        assert hd95(a, b) == pytest.approx(ref95, abs=1e-4)


def test_hd_matches_full_image_distance_transform():
    """The fast HD (bounding-box crop + k-d tree) equals a plain whole-image EDT, incl. masks on the border."""
    from scipy import ndimage

    def edt_hd(a, b, pc):
        a, b = a > 0, b > 0
        ea, eb = a ^ ndimage.binary_erosion(a), b ^ ndimage.binary_erosion(b)
        d1 = ndimage.distance_transform_edt(~eb)[ea]
        d2 = ndimage.distance_transform_edt(~ea)[eb]
        return max(d1.max(), d2.max()) if pc is None else max(np.percentile(d1, pc), np.percentile(d2, pc))

    rng = np.random.default_rng(0)
    for _ in range(40):
        h, w = rng.integers(10, 120, 2)
        a = rng.random((h, w)) < rng.uniform(0.05, 0.6)
        b = ndimage.binary_dilation(rng.random((h, w)) < 0.05, iterations=int(rng.integers(1, 4)))
        a[0, :] = True                                       # touches the image border
        if not b.any():
            b[h // 2, w // 2] = True
        for pc in (None, 95):
            assert hausdorff(a, b, pc, clip_to_diagonal=False) == pytest.approx(edt_hd(a, b, pc), abs=1e-9)
        m = all_metrics(a, b)
        assert m["hd"] == pytest.approx(min(edt_hd(a, b, None), np.hypot(h, w)))
        assert m["hd95"] == pytest.approx(min(edt_hd(a, b, 95), np.hypot(h, w)))
