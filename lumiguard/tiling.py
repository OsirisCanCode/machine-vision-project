"""Tiling for non-square images (e.g. MVTec AD 2 sheet_metal, 4224 x 1056).

The loader keeps the aspect ratio (short side = ``image_size``). ``TiledMethod`` splits such an image into
the fewest square tiles of side = short side that cover it (evenly spaced, overlapping when the long side is
not a multiple), runs the wrapped method on every tile, and stitches the per-tile maps back into one full map
by averaging where tiles overlap. A square image is a single tile, so nothing changes for it.

Normal images are tiled the same way for fitting; every tile remembers its source image (``groups``) so
leave-one-image-out scoring excludes all tiles of the same image.
"""

from __future__ import annotations

import inspect
from typing import Any

import cv2
import numpy as np

from lumiguard.postprocess.maps import binarize, morphology
from lumiguard.postprocess.measure import decide, find_defects


def tile_starts(length: int, tile: int) -> list[int]:
    """Start offsets of the fewest windows of size ``tile`` covering ``[0, length)``, evenly spaced."""
    if length <= tile:
        return [0]
    n = int(np.ceil(length / tile))
    return [int(round(i * (length - tile) / (n - 1))) for i in range(n)]


def split_tiles(img: np.ndarray, tile: int | None = None) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    """Square tiles of ``img`` (H, W, ...) with side ``tile`` (default: the short side).

    Returns ``(tiles, boxes)`` where ``boxes[i] = (y0, x0)`` is the top-left corner of tile i.
    """
    h, w = img.shape[:2]
    t = tile or min(h, w)
    boxes = [(y, x) for y in tile_starts(h, t) for x in tile_starts(w, t)]
    return [img[y:y + t, x:x + t] for y, x in boxes], boxes


def stitch(maps: list[np.ndarray], boxes: list[tuple[int, int]], shape: tuple[int, int]) -> np.ndarray:
    """Average per-tile maps (each (t, t), or smaller grids that are resized to (t, t)) into one (H, W) map."""
    H, W = shape
    t = min(H, W)
    acc = np.zeros((H, W), np.float64)
    cnt = np.zeros((H, W), np.float64)
    for m, (y, x) in zip(maps, boxes):
        m = np.asarray(m, np.float32)
        if m.shape != (t, t):
            m = cv2.resize(m, (t, t), interpolation=cv2.INTER_LINEAR)
        acc[y:y + t, x:x + t] += m
        cnt[y:y + t, x:x + t] += 1
    return (acc / np.maximum(cnt, 1)).astype(np.float32)


class TiledMethod:
    """Wrap any method with ``fit(train, val)`` / ``predict(img)`` (LumiGuard, PatchCore) so that
    non-square images are processed as square tiles (see module docstring)."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.cfg = getattr(inner, "cfg", {})

    def __getattr__(self, name: str) -> Any:  # thresholds, dino, grid, gate_info ... of the wrapped method
        return getattr(self.__dict__["inner"], name)

    def fit(self, train: list[np.ndarray], val: list[np.ndarray] | None = None, **kwargs: Any) -> "TiledMethod":
        """Fit the wrapped method on the tiles of the normal images (tiles carry their source-image id)."""
        tiles, groups = [], []
        for i, img in enumerate(train):
            ts, _ = split_tiles(img)
            tiles += ts
            groups += [i] * len(ts)
        val_tiles = [t for img in (val or []) for t in split_tiles(img)[0]] or None
        if "groups" in inspect.signature(self.inner.fit).parameters:
            kwargs["groups"] = groups
        self.inner.fit(tiles, val_tiles, **kwargs)
        return self

    def predict(self, image: np.ndarray, postprocess: bool = True) -> dict[str, Any]:
        """Predict every tile and stitch: ``anomaly_map`` (H, W), ``image_score`` = its max; per-tile maps
        (L, R, zA, zB, gate_map) are stitched at full resolution; post-processing uses the wrapped
        method's thresholds."""
        tiles, boxes = split_tiles(image)
        if len(tiles) == 1:
            if "postprocess" in inspect.signature(self.inner.predict).parameters:
                return self.inner.predict(image, postprocess=postprocess)
            return self.inner.predict(image)
        kw = {"postprocess": False} if "postprocess" in inspect.signature(self.inner.predict).parameters else {}
        preds = [self.inner.predict(t, **kw) for t in tiles]
        shape = image.shape[:2]
        out: dict[str, Any] = {"anomaly_map": stitch([p["anomaly_map"] for p in preds], boxes, shape)}
        out["image_score"] = float(out["anomaly_map"].max())
        for key in ("L", "R", "zA", "zB", "gate_map"):
            if key in preds[0]:
                out[key] = stitch([p[key] for p in preds], boxes, shape)
        if "timings_ms" in preds[0]:
            out["timings_ms"] = {k: float(sum(p["timings_ms"][k] for p in preds)) for k in preds[0]["timings_ms"]}
        if postprocess and hasattr(self.inner, "pixel_threshold"):
            pp = self.inner.cfg["postprocess"]
            amap = out["anomaly_map"]
            binary = morphology(binarize(amap, self.inner.pixel_threshold, pp["threshold_method"]), pp["morph_kernel"])
            out["binary"] = binary
            out["defects"] = find_defects(binary, amap, pp.get("mm_per_px"), pp.get("min_area_px", 1))
            out["decision"] = decide(out["image_score"], self.inner.image_threshold)
        return out

    def memory_mb(self) -> float:
        """Memory-bank size of the wrapped method in MB."""
        return float(self.inner.memory_mb()) if hasattr(self.inner, "memory_mb") else float("nan")
