"""Post-processing and measurement tests."""

from pathlib import Path

import cv2
import numpy as np

from lumiguard.postprocess.maps import anomaly_map, binarize, morphology, threshold_from_normals, upsample
from lumiguard.postprocess.measure import decide, draw_overlay, find_defects


def test_two_blobs_two_defects_with_areas() -> None:
    m = np.zeros((100, 100), np.float32)
    m[10:30, 10:30] = 1.0  # 400 px
    m[60:70, 50:90] = 1.0  # 400 px
    binary = morphology(binarize(m, 0.5), 5)
    defects = find_defects(binary, m, mm_per_px=0.1)
    assert len(defects) == 2
    # the elliptical opening rounds the rectangle corners: allow 3 % area loss
    assert all(388 <= d["area_px"] <= 400 for d in defects)
    assert abs(defects[0]["area_mm2"] - defects[0]["area_px"] * 0.01) < 1e-6
    assert defects[0]["max_score"] == 1.0 and len(defects[0]["bbox"]) == 4


def test_small_specks_removed() -> None:
    b = np.zeros((60, 60), np.uint8)
    b[5, 5] = 1
    b[20:22, 30:32] = 1  # 2x2 speck, smaller than the 5x5 kernel
    b[40:55, 40:55] = 1
    out = morphology(b, 5)
    defects = find_defects(out, out.astype(np.float32))
    assert len(defects) == 1 and defects[0]["area_px"] > 150


def test_maps_thresholds_and_overlay(tmp_path: Path) -> None:
    grid = np.zeros((8, 8), np.float32)
    grid[3, 4] = 5
    full = anomaly_map(grid, (64, 64), sigma=4)
    assert full.shape == (64, 64) and np.unravel_index(full.argmax(), full.shape)[0] in range(20, 36)
    assert upsample(grid, (16, 32)).shape == (16, 32)
    normals = [np.random.default_rng(i).random((10, 10)) for i in range(3)]
    thr = threshold_from_normals(normals, 99)
    assert 0.9 < thr <= 1.0
    for method in ["otsu", "adaptive"]:
        b = binarize(full, 0.5, method)
        assert b.dtype == np.uint8 and b.sum() > 0 and b[0, 0] == 0
    assert decide(2.0, 1.0) == "FAIL" and decide(0.5, 1.0) == "PASS"
    img = np.full((64, 64, 3), 0.5, np.float32)
    defects = find_defects(binarize(full, full.max() * 0.5), full)
    over = draw_overlay(img, full, defects)
    assert over.shape == (64, 64, 3) and over.dtype == np.uint8
    p = tmp_path / "overlay.png"
    cv2.imwrite(str(p), over[..., ::-1])
    assert p.exists()
