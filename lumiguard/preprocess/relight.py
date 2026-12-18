"""Stage 5: synthetic relighting of normal images.

The image is split as ``I = L * R`` (homomorphic filtering). The reflectance is kept and the
illumination is replaced by ``L' = L * F`` where ``F`` is a random product of: gamma on L, global
gain, a degree-2 polynomial field in the log domain, a linear ramp (side light), a Gaussian bright
blob, a colour-temperature shift (per-channel scale) and 0-3 soft specular spots.
Because ``I = L * R``, the recombined image is simply ``I' = I * F`` (per channel for the colour shift).

Images: float32 RGB (H, W, 3) in [0, 1].
"""

from __future__ import annotations

from typing import Any

import numpy as np

from lumiguard.preprocess.illumination import split_from_config

DEFAULT_RELIGHT: dict[str, Any] = {
    "gamma": [0.5, 2.0], "gain": [0.4, 2.5], "poly_amplitude": 0.5, "ramp_strength": [0.0, 1.0],
    "blob_prob": 0.5, "blob_gain": [0.2, 1.0], "blob_sigma_frac": [0.1, 0.4], "color_scale": [0.85, 1.15],
    "n_specular": [0, 3], "specular_gain": [0.3, 1.0], "specular_sigma_frac": [0.01, 0.04],
}
DEFAULT_ILLUM = {"illumination": {"method": "gaussian", "sigma_frac": 0.0625, "eps": 1e-4, "fft": None}}


def _log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def light_factor(L: np.ndarray, rng: np.random.Generator, p: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Random illumination factor.

    Args:
        L: float32 (H, W) illumination of the original image.
        rng: numpy Generator (all randomness comes from it).
        p: relight ranges (see ``configs/base.yaml`` -> ``relight``).
    Returns:
        ``(F, colour)``: F float32 (H, W) > 0 and per-channel colour scale float32 (3,).
    """
    h, w = L.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy, xx = yy / h - 0.5, xx / w - 0.5
    log_f = np.zeros((h, w), np.float32)
    # gamma on the illumination: L' = L^g  ->  factor L^(g - 1)
    g = _log_uniform(rng, *p["gamma"])
    log_f += (g - 1.0) * np.log(np.maximum(L, 1e-4))
    # global gain
    log_f += np.log(_log_uniform(rng, *p["gain"]))
    # degree-2 polynomial field in log domain
    a = rng.uniform(-p["poly_amplitude"], p["poly_amplitude"], 5)
    log_f += a[0] * xx + a[1] * yy + a[2] * xx**2 + a[3] * yy**2 + a[4] * xx * yy
    # linear ramp from a random side
    theta = rng.uniform(0, 2 * np.pi)
    log_f += rng.uniform(*p["ramp_strength"]) * (np.cos(theta) * xx + np.sin(theta) * yy) * 2
    f = np.exp(log_f)
    # Gaussian bright blob
    if rng.random() < p["blob_prob"]:
        cx, cy = rng.uniform(-0.4, 0.4, 2)
        s = rng.uniform(*p["blob_sigma_frac"])
        f *= 1 + rng.uniform(*p["blob_gain"]) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s**2))
    # soft specular spots
    for _ in range(int(rng.integers(p["n_specular"][0], p["n_specular"][1] + 1))):
        cx, cy = rng.uniform(-0.45, 0.45, 2)
        s = rng.uniform(*p["specular_sigma_frac"])
        f *= 1 + rng.uniform(*p["specular_gain"]) * 3 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s**2))
    colour = np.array([rng.uniform(*p["color_scale"]), 1.0, rng.uniform(*p["color_scale"])], np.float32)
    return f.astype(np.float32), colour


def relight(img: np.ndarray, rng: np.random.Generator, cfg: dict[str, Any] | None = None) -> np.ndarray:
    """One random relighting of ``img`` float32 (H, W, 3) in [0, 1] -> same shape/dtype, clipped to [0, 1].

    ``cfg`` is the full config (``relight`` ranges and ``preprocess.illumination``); defaults if None.
    """
    cfg = cfg or {}
    p = {**DEFAULT_RELIGHT, **cfg.get("relight", {})}
    L, _ = split_from_config(img, {"preprocess": cfg.get("preprocess", DEFAULT_ILLUM)})
    f, colour = light_factor(L, rng, p)
    out = img * f[..., None] * colour[None, None, :]
    return np.clip(out, 0, 1).astype(np.float32)


def make_relit_set(images: list[np.ndarray] | np.ndarray, n_copies: int = 8, seed: int = 0,
                   cfg: dict[str, Any] | None = None) -> list[np.ndarray]:
    """``n_copies`` relit versions of every image (seeded). Returns a list of N * n_copies images,
    grouped by source image: [img0_copy0, ..., img0_copyK, img1_copy0, ...]."""
    rng = np.random.default_rng(seed)
    return [relight(im, rng, cfg) for im in images for _ in range(n_copies)]
