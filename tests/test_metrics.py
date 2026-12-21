"""Metric tests: perfect / inverted / random predictions and a hand-computed AU-PRO."""

import numpy as np
import pytest

from lumiguard.eval.metrics import au_pro, compute_all, f1_max, image_auroc, pixel_auroc, pixel_metrics, pro_curve, seg_f1


def _toy(n: int = 6, size: int = 16) -> tuple[np.ndarray, np.ndarray]:
    masks = np.zeros((n, size, size), np.uint8)
    for i in range(0, n, 2):
        masks[i, 3:8, 4:9] = 1
        masks[i, 10:13, 10:14] = 1
    return masks, masks.astype(np.float32)


def test_perfect_and_inverted() -> None:
    masks, maps = _toy()
    labels = (masks.reshape(len(masks), -1).max(1) > 0).astype(int)
    scores = labels.astype(float)
    assert image_auroc(labels, scores) == 1.0
    assert image_auroc(labels, -scores) == 0.0
    assert pixel_auroc(masks, maps) == 1.0
    assert pixel_auroc(masks, -maps) == 0.0
    assert au_pro(masks, maps, 0.3) == pytest.approx(1.0)
    assert au_pro(masks, maps, 0.05) == pytest.approx(1.0)
    assert au_pro(masks, -maps, 0.3) == pytest.approx(0.0)
    assert f1_max(labels, scores) == 1.0
    assert seg_f1(masks, maps, 0.5) == 1.0


def test_random_is_half() -> None:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 20000)
    assert abs(image_auroc(labels, rng.random(20000)) - 0.5) < 0.02
    masks = (rng.random((10, 32, 32)) < 0.1).astype(np.uint8)
    assert abs(pixel_auroc(masks, rng.random((10, 32, 32))) - 0.5) < 0.03


def test_au_pro_hand_computed() -> None:
    # one image, one region of 2 pixels. Scores: normal 0.5, 0.2; region 0.9, 0.4.
    # thresholds: 0.9 -> (fpr 0, pro .5); 0.5 -> (.5, .5); 0.4 -> (.5, 1); 0.2 -> (1, 1)
    masks = np.array([[[0, 0, 1, 1]]], np.uint8)
    maps = np.array([[[0.5, 0.2, 0.9, 0.4]]])
    fpr, pro = pro_curve(masks, maps)
    assert np.allclose(fpr, [0, 0, 0.5, 0.5, 1.0])
    assert np.allclose(pro, [0, 0.5, 0.5, 1.0, 1.0])
    assert au_pro(masks, maps, 1.0) == pytest.approx(0.75)
    assert au_pro(masks, maps, 0.3) == pytest.approx(0.5)


def test_pro_averages_regions_not_pixels() -> None:
    # big region fully detected, small region missed: PRO = 0.5 (pixel recall would be ~0.9)
    masks = np.zeros((1, 10, 10), np.uint8)
    masks[0, 0:3, 0:3] = 1
    masks[0, 8, 8] = 1
    maps = np.zeros((1, 10, 10))
    maps[0, 0:3, 0:3] = 1.0
    fpr, pro = pro_curve(masks, maps)
    assert pro[1] == pytest.approx(0.5) and fpr[1] == 0.0


def test_compute_all_and_anomalib_match() -> None:
    rng = np.random.default_rng(1)
    masks, _ = _toy()
    maps = masks + 0.8 * rng.random(masks.shape)
    labels = (masks.reshape(len(masks), -1).max(1) > 0).astype(int)
    scores = maps.reshape(len(maps), -1).max(1)
    m = compute_all(labels, scores, masks, maps)
    assert set(m) >= {"image_auroc", "pixel_auroc", "au_pro_005", "au_pro_03", "f1_max"}
    assert 0.5 < m["pixel_auroc"] <= 1.0
    try:
        import torch
        from anomalib.metrics import AUROC  # type: ignore
    except Exception:
        pytest.skip("anomalib not installed: AUROC cross-check skipped")
    ref = AUROC(fields=["pred_score", "gt_label"])
    ref.update(torch.tensor(scores), torch.tensor(labels))
    assert float(ref.compute()) == pytest.approx(m["image_auroc"], abs=1e-6)


@pytest.mark.parametrize("dtype,ties", [(np.float64, False), (np.float32, False), (np.float32, True)])
def test_pixel_metrics_match_separate_functions(dtype, ties) -> None:
    rng = np.random.default_rng(3)
    masks = np.zeros((6, 40, 50), np.uint8)
    masks[0, 5:12, 5:15] = 1
    masks[2, 20:30, 30:45] = 1
    masks[2, 1:3, 1:3] = 1
    masks[4, 30:38, 2:9] = 1
    maps = (0.6 * masks + rng.random(masks.shape)).astype(dtype)
    if ties:
        maps = (np.round(maps * 8) / 8).astype(dtype)  # many equal scores
    fast = pixel_metrics(masks, maps)
    assert fast["pixel_auroc"] == pytest.approx(pixel_auroc(masks, maps), abs=1e-9)
    assert fast["au_pro_005"] == pytest.approx(au_pro(masks, maps, 0.05), abs=1e-9)
    assert fast["au_pro_03"] == pytest.approx(au_pro(masks, maps, 0.3), abs=1e-9)
    assert fast["pixel_f1_max"] == pytest.approx(f1_max(masks, maps), abs=1e-9)
