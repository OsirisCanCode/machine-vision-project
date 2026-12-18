"""Branch B: illumination-invariant texture features on the grey reflectance ``R``.

Computed on the same (h, w) patch grid as Branch A. Pixel (y, x) belongs to patch
``(y * h // H, x * w // W)``, so any image size works.

Per patch (all groups on):
  * LBP uniform (P=8, R=1) histogram, 10 bins + (P=16, R=2) histogram, 18 bins
  * GLCM (16 grey levels, distances 1 and 2, 4 angles, symmetric, normalised): contrast,
    homogeneity, energy, correlation averaged over angles, per distance -> 8 values
  * Haar wavelet (2 levels): mean energy of the horizontal, vertical and diagonal detail bands
    at levels 1 and 2 -> 6 values
Total 42 dims. Output float32 (h, w, C).
"""

from __future__ import annotations

import hashlib
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pywt
from skimage.feature import local_binary_pattern
from sklearn.decomposition import PCA

from lumiguard.preprocess.illumination import block_mean

GLCM_OFFSETS = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]  # angles 0, pi/4, pi/2, 3pi/4 as (dy, dx) per unit distance


def patch_index(shape: tuple[int, int], grid: tuple[int, int]) -> np.ndarray:
    """Patch id of each pixel, int64 (H, W) with values in [0, h*w)."""
    H, W = shape
    h, w = grid
    rows = (np.arange(H) * h // H)[:, None]
    cols = (np.arange(W) * w // W)[None, :]
    return (rows * w + cols).astype(np.int64)


def lbp_histograms(gray: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """LBP uniform histograms per patch: (P=8,R=1) 10 bins + (P=16,R=2) 18 bins -> float32 (h, w, 28)."""
    pid = patch_index(gray.shape, grid)
    n = grid[0] * grid[1]
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # skimage warns about float input; comparisons are what matter
        for P, R in ((8, 1), (16, 2)):
            codes = local_binary_pattern(gray.astype(np.float64), P, R, method="uniform").astype(np.int64)
            bins = P + 2
            hist = np.bincount((pid * bins + codes).ravel(), minlength=n * bins).reshape(n, bins).astype(np.float32)
            out.append(hist / np.maximum(hist.sum(1, keepdims=True), 1))
    return np.concatenate(out, 1).reshape(grid[0], grid[1], -1)


def glcm_features(gray: np.ndarray, grid: tuple[int, int], levels: int = 16, distances: tuple[int, ...] = (1, 2)) -> np.ndarray:
    """GLCM contrast, homogeneity, energy, correlation per patch, averaged over 4 angles.

    Vectorised: every pixel pair (p, p + offset) is counted (both orders, i.e. symmetric) in the
    GLCM of the patch that contains p. Returns float32 (h, w, 4 * len(distances)).
    """
    q = np.clip((gray * levels).astype(np.int64), 0, levels - 1)
    H, W = q.shape
    pid = patch_index(q.shape, grid)
    n = grid[0] * grid[1]
    ii, jj = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
    feats = []
    for d in distances:
        props = np.zeros((n, 4), np.float64)
        for dy, dx in GLCM_OFFSETS:
            dy, dx = dy * d, dx * d
            y0, y1 = max(0, -dy), H - max(0, dy)
            x0, x1 = max(0, -dx), W - max(0, dx)
            a = q[y0:y1, x0:x1]
            b = q[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            p = pid[y0:y1, x0:x1]
            idx1 = (p * levels + a) * levels + b
            idx2 = (p * levels + b) * levels + a
            glcm = np.bincount(np.concatenate([idx1.ravel(), idx2.ravel()]), minlength=n * levels * levels)
            glcm = glcm.reshape(n, levels, levels).astype(np.float64)
            glcm /= np.maximum(glcm.sum((1, 2), keepdims=True), 1)
            contrast = (glcm * (ii - jj) ** 2).sum((1, 2))
            homog = (glcm / (1.0 + (ii - jj) ** 2)).sum((1, 2))
            energy = np.sqrt((glcm**2).sum((1, 2)))
            mu = (glcm * ii).sum((1, 2))
            var = (glcm * (ii - mu[:, None, None]) ** 2).sum((1, 2))
            cov = (glcm * (ii - mu[:, None, None]) * (jj - mu[:, None, None])).sum((1, 2))
            corr = np.where(var > 1e-12, cov / np.maximum(var, 1e-12), 1.0)  # skimage convention: 1 if flat
            props += np.stack([contrast, homog, energy, corr], 1)
        feats.append(props / len(GLCM_OFFSETS))
    return np.concatenate(feats, 1).astype(np.float32).reshape(grid[0], grid[1], -1)


def wavelet_energy(gray: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Mean energy of Haar detail bands (H, V, D) at levels 1 and 2 per patch -> float32 (h, w, 6).

    Each sub-band (H/2^l, W/2^l) is mapped onto the patch grid by area averaging of its squared
    coefficients. Order: H1, V1, D1, H2, V2, D2 (pywt naming: H = horizontal detail).
    """
    coeffs = pywt.wavedec2(gray.astype(np.float32), "haar", level=2)
    level2, level1 = coeffs[1], coeffs[2]
    bands = [c**2 for c in level1] + [c**2 for c in level2]
    return np.stack([block_mean(b, grid) for b in bands], -1).astype(np.float32)


class TextureExtractor:
    """Computes the enabled texture groups for one grey reflectance image.

    Args:
        lbp, glcm, wavelet: switch each group on/off.
        glcm_levels, glcm_distances: GLCM settings.
        cache_dir: if set, features are cached as ``.npy`` keyed by a hash of the input and settings.
    """

    def __init__(self, lbp: bool = True, glcm: bool = True, wavelet: bool = True, glcm_levels: int = 16,
                 glcm_distances: tuple[int, ...] = (1, 2), cache_dir: str | Path | None = None) -> None:
        self.lbp, self.glcm, self.wavelet = lbp, glcm, wavelet
        self.glcm_levels = glcm_levels
        self.glcm_distances = tuple(glcm_distances)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if not (lbp or glcm or wavelet):
            raise ValueError("at least one texture group must be enabled")

    @classmethod
    def from_config(cls, cfg: dict[str, Any], cache_dir: str | Path | None = None) -> "TextureExtractor":
        """Build from ``cfg['features']['texture']``."""
        t = cfg["features"]["texture"]
        return cls(t["lbp"], t["glcm"], t["wavelet"], t["glcm_levels"], tuple(t["glcm_distances"]), cache_dir)

    @property
    def dim(self) -> int:
        """Feature dimension C."""
        return 28 * self.lbp + 4 * len(self.glcm_distances) * self.glcm + 6 * self.wavelet

    def _key(self, gray: np.ndarray, grid: tuple[int, int]) -> str:
        h = hashlib.sha1(np.ascontiguousarray(gray, dtype=np.float32).tobytes())
        h.update(repr((grid, self.lbp, self.glcm, self.wavelet, self.glcm_levels, self.glcm_distances)).encode())
        return h.hexdigest()[:20]

    def extract(self, gray: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
        """Texture features of grey reflectance ``gray`` float32 (H, W) in [0, 1] -> float32 (h, w, C)."""
        path = None
        if self.cache_dir is not None:
            path = self.cache_dir / f"tex_{self._key(gray, grid)}.npy"
            if path.exists():
                return np.load(path)
        parts = []
        if self.lbp:
            parts.append(lbp_histograms(gray, grid))
        if self.glcm:
            parts.append(glcm_features(gray, grid, self.glcm_levels, self.glcm_distances))
        if self.wavelet:
            parts.append(wavelet_energy(gray, grid))
        out = np.concatenate(parts, -1).astype(np.float32)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, out)
        return out


class TextureStandardiser:
    """Per-dimension standardisation (and optional PCA) fitted on normal patches only.

    Args:
        pca_dims: number of PCA components (None = no PCA). Capped by the number of samples/dims.
    """

    def __init__(self, pca_dims: int | None = 32, seed: int = 0) -> None:
        self.pca_dims = pca_dims
        self.seed = seed
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.pca: PCA | None = None

    def fit(self, feats: np.ndarray) -> "TextureStandardiser":
        """Fit on normal patch features (N, C). Returns self."""
        x = np.asarray(feats, dtype=np.float64)
        self.mean = x.mean(0)
        self.std = np.maximum(x.std(0), 1e-6)
        z = (x - self.mean) / self.std
        if self.pca_dims and self.pca_dims < x.shape[1]:
            n = int(min(self.pca_dims, x.shape[0], x.shape[1]))
            self.pca = PCA(n_components=n, random_state=self.seed).fit(z)
        return self

    def __call__(self, feats: np.ndarray) -> np.ndarray:
        """Transform (..., C) -> (..., C') float32."""
        shape = feats.shape
        z = (feats.reshape(-1, shape[-1]).astype(np.float64) - self.mean) / self.std
        if self.pca is not None:
            z = self.pca.transform(z)
        return z.astype(np.float32).reshape(*shape[:-1], -1)
