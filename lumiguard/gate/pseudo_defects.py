"""Synthetic pseudo-defects for training the gate (no real defect labels are ever used).

Types: CutPaste (patch copied elsewhere, optionally rotated), Perlin-noise blob blended with a texture
from another image (DRAEM-style), thin scratches, small dark/bright spots.

Every function takes a float32 RGB image (H, W, 3) in [0, 1] and a numpy Generator and returns
``(image, mask)`` with mask uint8 {0,1} (H, W). Pixels outside the mask are never changed.

The plan applies defects to the reflectance before relighting. Because relighting multiplies the
image by a smooth factor (``I' = I * F``), painting the defect on the image and then relighting is the
same as painting it on R: the defect is lit by whatever illumination is applied afterwards.
"""

from __future__ import annotations

import cv2
import numpy as np

TYPES = ("cutpaste", "perlin", "scratch", "spot")


def perlin_noise(shape: tuple[int, int], res: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """2D Perlin gradient noise, float32 (H, W), roughly in [-1, 1]. ``res`` = number of grid cells (y, x)."""
    H, W = shape
    ry, rx = res
    cy, cx = int(np.ceil(H / ry)), int(np.ceil(W / rx))
    h, w = cy * ry, cx * rx
    angles = 2 * np.pi * rng.random((ry + 1, rx + 1))
    grads = np.stack([np.cos(angles), np.sin(angles)], -1)
    yy, xx = np.mgrid[0:h, 0:w]
    gy, gx = yy / cy, xx / cx
    iy, ix = gy.astype(int), gx.astype(int)
    fy, fx = gy - iy, gx - ix

    def dot(oy: int, ox: int) -> np.ndarray:
        g = grads[iy + oy, ix + ox]
        return g[..., 0] * (fy - oy) + g[..., 1] * (fx - ox)

    def fade(t: np.ndarray) -> np.ndarray:
        return 6 * t**5 - 15 * t**4 + 10 * t**3

    uy, ux = fade(fy), fade(fx)
    n0 = dot(0, 0) * (1 - ux) + dot(0, 1) * ux
    n1 = dot(1, 0) * (1 - ux) + dot(1, 1) * ux
    return (np.sqrt(2) * (n0 * (1 - uy) + n1 * uy))[:H, :W].astype(np.float32)


def cutpaste(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Copy a random rectangle (5-15 % of the side) to another place, rotated by a multiple of 90°."""
    H, W = img.shape[:2]
    ph = int(rng.integers(max(2, H // 20), max(3, H // 7)))
    pw = int(rng.integers(max(2, W // 20), max(3, W // 7)))
    y0, x0 = int(rng.integers(0, H - ph)), int(rng.integers(0, W - pw))
    patch = img[y0:y0 + ph, x0:x0 + pw].copy()
    patch = np.rot90(patch, int(rng.integers(0, 4))).copy()
    ph, pw = patch.shape[:2]
    y1, x1 = int(rng.integers(0, H - ph)), int(rng.integers(0, W - pw))
    out = img.copy()
    out[y1:y1 + ph, x1:x1 + pw] = patch
    mask = np.zeros((H, W), np.uint8)
    mask[y1:y1 + ph, x1:x1 + pw] = 1
    # a pasted patch can look identical to what was there; brighten/darken it slightly so it differs
    if np.abs(out - img).max() < 1e-3:
        out[mask > 0] = np.clip(out[mask > 0] * 0.7, 0, 1)
    return out.astype(np.float32), mask


def perlin_blob(img: np.ndarray, rng: np.random.Generator, source: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """DRAEM-style: threshold Perlin noise into blobs and blend in a texture from ``source``.

    ``source`` is another image (H, W, 3); if None a random colour noise texture is used.
    """
    H, W = img.shape[:2]
    for _ in range(10):
        r = int(2 ** rng.integers(1, 4))
        noise = perlin_noise((H, W), (r, r), rng)
        mask = (noise > 0.5).astype(np.uint8)
        if mask.sum() > 0.002 * H * W and mask.mean() < 0.3:
            break
    else:  # fall back to one disc
        mask = np.zeros((H, W), np.uint8)
        cv2.circle(mask, (W // 2, H // 2), max(2, W // 10), 1, -1)
    if source is None:
        tex = cv2.GaussianBlur(rng.random((H, W, 3)).astype(np.float32), (0, 0), 2)
    else:
        tex = cv2.resize(source, (W, H)).astype(np.float32)
        tex = np.rot90(tex, int(rng.integers(0, 4))).copy() if H == W else tex
    beta = rng.uniform(0.3, 0.8)  # weight of the original image
    out = img.copy()
    m = mask > 0
    out[m] = beta * img[m] + (1 - beta) * tex[m]
    return out.astype(np.float32), mask


def scratch(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A thin random polyline, darker or brighter than the surface."""
    H, W = img.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    n = int(rng.integers(2, 5))
    pts = np.stack([rng.integers(0, W, n), rng.integers(0, H, n)], 1).astype(np.int32)
    pts[1:] = np.clip(pts[0] + (pts[1:] - pts[0]) // 2, 0, [W - 1, H - 1])  # keep it compact
    cv2.polylines(mask, [pts.reshape(-1, 1, 2)], False, 1, thickness=int(rng.integers(1, max(2, W // 100) + 1)))
    out = img.copy()
    m = mask > 0
    out[m] = 0.1 * img[m] if rng.random() < 0.5 else np.clip(img[m] * 0.3 + 0.7, 0, 1)
    return out.astype(np.float32), mask


def spot(img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """1-3 small dark or bright elliptical spots."""
    H, W = img.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    for _ in range(int(rng.integers(1, 4))):
        c = (int(rng.integers(0, W)), int(rng.integers(0, H)))
        ax = (int(rng.integers(max(1, W // 60), max(2, W // 25))), int(rng.integers(max(1, H // 60), max(2, H // 25))))
        cv2.ellipse(mask, c, ax, float(rng.uniform(0, 180)), 0, 360, 1, -1)
    out = img.copy()
    m = mask > 0
    out[m] = img[m] * rng.uniform(0.05, 0.4) if rng.random() < 0.5 else np.clip(img[m] + rng.uniform(0.3, 0.6), 0, 1)
    return out.astype(np.float32), mask


def apply_random(img: np.ndarray, rng: np.random.Generator, types: tuple[str, ...] | list[str] = TYPES,
                 source: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, str]:
    """Apply one randomly chosen defect type. Returns ``(image, mask, type)``."""
    kind = str(rng.choice(list(types)))
    if kind == "cutpaste":
        out, mask = cutpaste(img, rng)
    elif kind == "perlin":
        out, mask = perlin_blob(img, rng, source)
    elif kind == "scratch":
        out, mask = scratch(img, rng)
    elif kind == "spot":
        out, mask = spot(img, rng)
    else:
        raise ValueError(kind)
    return out, mask, kind
