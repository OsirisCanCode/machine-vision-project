"""Stage 1 (optional): rectification of a test image onto a reference image.

ORB keypoints + descriptors, brute-force Hamming matching with Lowe's ratio test, RANSAC
homography, bilinear warp. Falls back to the identity when there are too few inliers.
Images: float32 RGB (H, W, 3) in [0, 1].
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _to_u8_gray(img: np.ndarray) -> np.ndarray:
    g = img if img.ndim == 2 else cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
    return np.clip(g * 255, 0, 255).astype(np.uint8)


def register(img: np.ndarray, ref: np.ndarray, cfg: dict[str, Any] | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """Warp ``img`` onto ``ref``.

    Args:
        img, ref: float32 (H, W, 3) in [0, 1] (``ref`` defines the output size).
        cfg: full config (uses ``preprocess.register_min_inliers``, ``register_ratio``,
            ``register_ransac_thresh``); defaults 15 / 0.75 / 3.0.
    Returns:
        ``(warped, H, n_inliers)``: warped float32 image like ``ref``; 3x3 float64 homography mapping
        img -> ref (identity on fallback); number of RANSAC inliers (0 when matching failed).
    """
    p = (cfg or {}).get("preprocess", {})
    min_inliers = p.get("register_min_inliers", 15)
    ratio = p.get("register_ratio", 0.75)
    thresh = p.get("register_ransac_thresh", 3.0)
    h, w = ref.shape[:2]
    identity = np.eye(3)

    def fallback(n: int) -> tuple[np.ndarray, np.ndarray, int]:
        out = img if img.shape[:2] == (h, w) else cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        return out.astype(np.float32), identity, n

    orb = cv2.ORB_create(nfeatures=2000)
    k1, d1 = orb.detectAndCompute(_to_u8_gray(img), None)
    k2, d2 = orb.detectAndCompute(_to_u8_gray(ref), None)
    if d1 is None or d2 is None or len(k1) < 4 or len(k2) < 4:
        return fallback(0)
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [m[0] for m in matches if len(m) == 2 and m[0].distance < ratio * m[1].distance]
    if len(good) < 4:
        return fallback(0)
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, thresh)
    n_inliers = int(inl.sum()) if inl is not None else 0
    if H is None or n_inliers < min_inliers:
        return fallback(n_inliers)
    warped = cv2.warpPerspective(img.astype(np.float32), H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return warped, H, n_inliers


def orient(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Rotate a rectangular part so its main edges are axis-aligned (``cv2.minAreaRect`` of the foreground).

    Foreground = Otsu threshold of the grey image (the larger class is taken as background).
    Returns ``(rotated image float32 (H, W, 3), angle in degrees)``; angle 0 if no foreground is found.
    """
    g = _to_u8_gray(img)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if bw.mean() > 127:
        bw = 255 - bw
    pts = cv2.findNonZero(bw)
    if pts is None or len(pts) < 10:
        return img.astype(np.float32), 0.0
    (cx, cy), _, angle = cv2.minAreaRect(pts)
    if angle > 45:
        angle -= 90
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    out = cv2.warpAffine(img.astype(np.float32), M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT)
    return out, float(angle)
