"""Tiling of non-square images and the keep-aspect loader."""

from pathlib import Path

import cv2
import numpy as np

from lumiguard.data.base import Record, load_item, resize_shape
from lumiguard.tiling import TiledMethod, split_tiles, stitch, tile_starts


def test_tile_starts_cover_and_spacing() -> None:
    assert tile_starts(448, 448) == [0]
    assert tile_starts(1792, 448) == [0, 448, 896, 1344]
    s = tile_starts(535, 448)  # walnuts-like: 2 overlapping tiles
    assert s == [0, 87] and s[-1] + 448 == 535


def test_split_stitch_roundtrip() -> None:
    img = np.random.default_rng(0).random((100, 370)).astype(np.float32)
    tiles, boxes = split_tiles(img)
    assert len(tiles) == 4 and all(t.shape == (100, 100) for t in tiles)
    assert np.allclose(stitch(tiles, boxes, img.shape), img)  # overlaps average identical values
    grids = [np.full((4, 4), i, np.float32) for i in range(len(tiles))]
    full = stitch(grids, boxes, img.shape)
    assert full.shape == (100, 370) and full[0, 0] == 0 and full[0, -1] == 3


def test_keep_aspect_loader(tmp_path: Path) -> None:
    assert resize_shape(1056, 4224, 448, True) == (448, 1792)
    assert resize_shape(1056, 4224, 448, False) == (448, 448)
    p, m = tmp_path / "a.png", tmp_path / "a_mask.png"
    cv2.imwrite(str(p), np.full((100, 400, 3), 128, np.uint8))
    mask = np.zeros((100, 400), np.uint8)
    mask[10:20, 300:320] = 255
    cv2.imwrite(str(m), mask)
    it = load_item(Record(str(p), 1, "c", "test", None, str(m)), 50, keep_aspect=True)
    assert it["image"].shape == (50, 200, 3) and it["mask"].shape == (50, 200)
    assert it["mask"][:, 150:160].sum() > 0  # defect stays where it was


class Recorder:
    """Fake method: map = mean colour distance, remembers what fit received."""

    def __init__(self) -> None:
        self.cfg = {"postprocess": {"threshold_method": "percentile", "morph_kernel": 1, "min_area_px": 1}}
        self.pixel_threshold, self.image_threshold = 0.3, 0.3

    def fit(self, train, val=None, groups=None):
        self.n_train, self.groups, self.n_val = len(train), groups, len(val or [])
        self.mean = np.mean([t.mean((0, 1)) for t in train], 0)
        return self

    def predict(self, img, postprocess=True):
        m = np.abs(img - self.mean).mean(-1).astype(np.float32)
        return {"anomaly_map": m, "image_score": float(m.max())}


def test_tiled_method_fit_and_predict() -> None:
    rng = np.random.default_rng(0)
    wide = [np.full((64, 256, 3), 0.5, np.float32) + 0.01 * rng.random((64, 256, 3), dtype=np.float32) for _ in range(3)]
    tm = TiledMethod(Recorder()).fit(wide, wide[:1])
    assert tm.inner.n_train == 12 and tm.inner.groups == [0] * 4 + [1] * 4 + [2] * 4 and tm.inner.n_val == 4
    test = wide[0].copy()
    test[20:30, 200:210] = 1.0  # defect in the last tile
    p = tm.predict(test)
    assert p["anomaly_map"].shape == (64, 256)
    assert np.unravel_index(p["anomaly_map"].argmax(), (64, 256))[1] >= 200
    assert p["decision"] == "FAIL" and len(p["defects"]) == 1
    assert tm.pixel_threshold == 0.3  # attributes of the wrapped method are visible
    square = TiledMethod(Recorder()).fit([np.zeros((32, 32, 3), np.float32)])
    assert square.inner.groups == [0] and square.predict(np.zeros((32, 32, 3), np.float32))["anomaly_map"].shape == (32, 32)
