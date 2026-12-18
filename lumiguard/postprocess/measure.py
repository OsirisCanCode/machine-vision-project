"""Defect measurement (connected components), PASS/FAIL decision and overlay drawing."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def find_defects(binary: np.ndarray, score_map: np.ndarray, mm_per_px: float | None = None,
                 min_area: int = 1) -> list[dict[str, Any]]:
    """Connected components of a binary mask as a list of defects.

    Args:
        binary: uint8 {0,1} (H, W). score_map: float32 (H, W) smoothed anomaly map.
        mm_per_px: pixel size in mm (``area_mm2`` is None if not given).
        min_area: components smaller than this (pixels) are dropped.
    Returns:
        list of ``{id, area_px, area_mm2, bbox (x, y, w, h), centroid (x, y), max_score}``, largest first.
    """
    n, labels, stats, cents = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    defects = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y, w, h = (int(v) for v in stats[i, :4])
        defects.append({
            "area_px": area,
            "area_mm2": None if mm_per_px is None else area * mm_per_px**2,
            "bbox": (x, y, w, h),
            "centroid": (float(cents[i, 0]), float(cents[i, 1])),
            "max_score": float(score_map[labels == i].max()),
        })
    defects.sort(key=lambda d: -d["area_px"])
    for i, d in enumerate(defects):
        d["id"] = i + 1
    return defects


def decide(image_score: float, threshold: float) -> str:
    """``FAIL`` if the image score is above the threshold (chosen on normal validation images), else ``PASS``."""
    return "FAIL" if image_score > threshold else "PASS"


def draw_overlay(img: np.ndarray, score_map: np.ndarray, defects: list[dict[str, Any]],
                 vmin: float | None = None, vmax: float | None = None, alpha: float = 0.45) -> np.ndarray:
    """Heatmap + defect contours/labels over the image.

    Args:
        img: float32 RGB (H, W, 3) in [0, 1]. score_map: (H, W). defects: from ``find_defects``.
        vmin, vmax: colour range of the heatmap (default: map min/max).
    Returns:
        uint8 RGB (H, W, 3).
    """
    lo = float(score_map.min()) if vmin is None else vmin
    hi = float(score_map.max()) if vmax is None else vmax
    norm = np.clip((score_map - lo) / max(hi - lo, 1e-8), 0, 1)
    heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    base = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    out = cv2.addWeighted(base, 1 - alpha, heat, alpha, 0)
    for d in defects:
        x, y, w, h = d["bbox"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 255, 255), 1)
        label = f"#{d['id']} {d['area_px']}px" if d.get("area_mm2") is None else f"#{d['id']} {d['area_mm2']:.1f}mm2"
        cv2.putText(out, label, (x, max(10, y - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    return out
