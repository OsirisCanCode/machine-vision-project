"""Score-map post-processing: upsampling, smoothing, thresholding and morphology.

Patch score grids are (h, w) float32; full-size maps are (H, W) float32; binary masks uint8 {0,1}.
"""

from __future__ import annotations

import cv2
import numpy as np


def upsample(grid: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Bilinear upsampling of a (h, w) patch-score grid to (H, W) float32."""
    H, W = shape
    return cv2.resize(grid.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)


def smooth(m: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    """Gaussian smoothing with standard deviation ``sigma`` pixels (no-op if sigma <= 0)."""
    if sigma <= 0:
        return m.astype(np.float32)
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)


def anomaly_map(grid: np.ndarray, shape: tuple[int, int], sigma: float = 4.0) -> np.ndarray:
    """Patch grid (h, w) -> smoothed full-size anomaly map (H, W) float32."""
    return smooth(upsample(grid, shape), sigma)


def threshold_from_normals(normal_maps: list[np.ndarray] | np.ndarray, percentile: float = 99.0) -> float:
    """Pixel threshold = ``percentile`` of all pixel scores of normal *validation* maps."""
    vals = np.concatenate([np.asarray(m, dtype=np.float32).ravel() for m in normal_maps])
    return float(np.percentile(vals, percentile))


def binarize(m: np.ndarray, threshold: float, method: str = "percentile", block: int = 51) -> np.ndarray:
    """Binary defect mask uint8 {0,1} (H, W).

    * ``percentile``: ``m >= threshold`` (threshold from normal validation maps).
    * ``otsu``: Otsu threshold of the map itself, but only pixels also above ``threshold`` (so a
      normal image does not always produce defects).
    * ``adaptive``: local mean threshold (block size ``block``), again intersected with ``m >= threshold``.
    """
    above = m >= threshold
    if method == "percentile":
        return above.astype(np.uint8)
    lo, hi = float(m.min()), float(m.max())
    u8 = np.clip((m - lo) / max(hi - lo, 1e-8) * 255, 0, 255).astype(np.uint8)
    if method == "otsu":
        _, b = cv2.threshold(u8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "adaptive":
        b = cv2.adaptiveThreshold(u8, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block | 1, -5)
    else:
        raise ValueError(method)
    return (b.astype(bool) & above).astype(np.uint8)


def morphology(binary: np.ndarray, kernel: int = 5) -> np.ndarray:
    """Opening then closing with an elliptical kernel of size ``kernel`` -> uint8 {0,1}."""
    if kernel <= 1:
        return binary.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    out = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, k)
