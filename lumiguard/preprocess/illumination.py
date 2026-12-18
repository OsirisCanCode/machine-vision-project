"""Stage 2: illumination estimation with homomorphic filtering.

Model ``I = L * R``  ->  ``log I = log L + log R``. ``L`` (illumination) is the low-frequency part of
``log I``, ``R`` (reflectance) the rest.

All images: float32 RGB (H, W, 3) in [0, 1]. ``L``, ``R``: float32 (H, W).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

SAT_LEVEL = 250 / 255
CRUSH_LEVEL = 5 / 255


def intensity(img: np.ndarray, channel: str = "lab") -> np.ndarray:
    """Intensity image (H, W) float32 in [0, 1]: Lab lightness / 100 (``lab``) or grey (``gray``)."""
    if img.ndim == 2:
        return img.astype(np.float32)
    img = np.clip(img, 0, 1).astype(np.float32)
    if channel == "gray":
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_RGB2Lab)[..., 0] / 100.0


def robust_normalise(x: np.ndarray, lo: float = 1.0, hi: float = 99.0,
                     value_range: tuple[float, float] | None = None) -> np.ndarray:
    """Map the [lo, hi] percentile range of ``x`` to [0, 1] and clip. Same shape, float32.

    If ``value_range = (a, b)`` is given, that fixed range is used instead of the image's own percentiles
    (the pipeline fits it once on the normal training images, so a defect cannot change the stretch).
    """
    a, b = value_range if value_range is not None else np.percentile(x, [lo, hi])
    return np.clip((x - a) / max(b - a, 1e-6), 0, 1).astype(np.float32)


def _fft_filters(shape: tuple[int, int], c: float, d0: float) -> np.ndarray:
    """Gaussian low-pass ``exp(-c * D^2 / D0^2)`` on the FFT grid (unshifted), shape (H, W)."""
    h, w = shape
    u = np.fft.fftfreq(h)[:, None] * h
    v = np.fft.fftfreq(w)[None, :] * w
    d2 = u**2 + v**2
    return np.exp(-c * d2 / max(d0, 1e-6) ** 2)


def homomorphic_split(img: np.ndarray, sigma_frac: float = 1 / 16, method: str = "gaussian", eps: float = 1e-4,
                      fft: dict[str, float] | None = None, channel: str = "lab", return_rgb: bool = False,
                      r_range: tuple[float, float] | None = None, rgb_range: tuple[float, float] | None = None,
                      return_raw: bool = False) -> tuple[np.ndarray, ...]:
    """Split an image into illumination ``L`` and reflectance ``R``.

    Args:
        img: float32 RGB (H, W, 3) in [0, 1] (or grey (H, W)).
        sigma_frac: Gaussian sigma as a fraction of the image width (``gaussian`` method).
        method: ``gaussian`` (blur of log I) or ``fft`` (frequency-domain high-emphasis filter
            ``H = (gH - gL)(1 - exp(-c D^2/D0^2)) + gL``; log L = low-pass part, log R = gH * high-pass part).
        eps: added before the log.
        fft: dict with ``gH, gL, c, D0_frac`` (D0 = D0_frac * width) for the ``fft`` method.
        channel: ``lab`` (Lab lightness) or ``gray``.
        return_rgb: also return colour reflectance ``R_rgb = img / L`` (robust-normalised).
        r_range, rgb_range: fixed normalisation ranges for R and R_rgb (default: the image's own
            1st-99th percentiles).
        return_raw: return the un-normalised ``(L, exp(log R), img / L)`` instead (used to fit the ranges).
    Returns:
        ``(L, R)`` float32 (H, W) — L > 0 in intensity units, R in [0, 1] — or ``(L, R, R_rgb)`` with
        ``R_rgb`` float32 (H, W, 3) in [0, 1] when ``return_rgb``.
    """
    I = intensity(img, channel)
    log_i = np.log(I + eps).astype(np.float32)
    h, w = log_i.shape
    if method == "gaussian":
        sigma = max(sigma_frac * w, 0.5)
        log_l = cv2.GaussianBlur(log_i, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
        log_r = log_i - log_l
    elif method == "fft":
        p = {"gH": 1.5, "gL": 0.5, "c": 1.0, "D0_frac": 0.05, **(fft or {})}
        # mirror-pad so the FFT sees a periodic image (no wrap-around edges), then crop back
        ph, pw = h // 2, w // 2
        padded = np.pad(log_i, ((ph, ph), (pw, pw)), mode="symmetric")
        lp = _fft_filters(padded.shape, p["c"], p["D0_frac"] * padded.shape[1])
        log_l = np.real(np.fft.ifft2(np.fft.fft2(padded) * lp))[ph:ph + h, pw:pw + w].astype(np.float32)
        # high-emphasis output = gL * low + gH * high; reflectance keeps the gH * high part
        log_r = (p["gH"] * (log_i - log_l)).astype(np.float32)
    else:
        raise ValueError(f"unknown method {method}")
    L = np.exp(log_l).astype(np.float32)
    rgb = img if img.ndim == 3 else np.repeat(img[..., None], 3, -1)
    if return_raw:
        return L, np.exp(log_r).astype(np.float32), (rgb / np.maximum(L[..., None], eps)).astype(np.float32)
    R = robust_normalise(np.exp(log_r), value_range=r_range)
    if not return_rgb:
        return L, R
    r_rgb = robust_normalise(rgb / np.maximum(L[..., None], eps), value_range=rgb_range)
    return L, R, r_rgb


def split_from_config(img: np.ndarray, cfg: dict[str, Any], return_rgb: bool = False,
                      ranges: dict[str, tuple[float, float]] | None = None, return_raw: bool = False
                      ) -> tuple[np.ndarray, ...]:
    """``homomorphic_split`` with parameters from ``cfg['preprocess']['illumination']``.

    ``ranges`` = ``{"R": (a, b), "R_rgb": (a, b)}`` fixed normalisation ranges (see ``fit_r_ranges``).
    """
    c = cfg["preprocess"]["illumination"]
    ranges = ranges or {}
    return homomorphic_split(img, c["sigma_frac"], c["method"], c["eps"], c.get("fft"), c.get("channel", "lab"),
                             return_rgb, ranges.get("R"), ranges.get("R_rgb"), return_raw)


def fit_r_ranges(images: list[np.ndarray], cfg: dict[str, Any], lo: float = 1.0, hi: float = 99.0
                 ) -> dict[str, tuple[float, float]]:
    """1st-99th percentile of raw R and R_rgb over all normal images -> fixed ranges for ``split_from_config``."""
    raws = [split_from_config(im, cfg, return_raw=True) for im in images]
    r = np.concatenate([x[1].ravel() for x in raws])
    rgb = np.concatenate([x[2].ravel() for x in raws])
    return {"R": tuple(float(v) for v in np.percentile(r, [lo, hi])),
            "R_rgb": tuple(float(v) for v in np.percentile(rgb, [lo, hi]))}


def block_mean(x: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Average ``x`` (H, W) or (H, W, C) over a (h, w) grid of blocks -> (h, w) or (h, w, C) float32."""
    h, w = grid
    return cv2.resize(x.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)


def _sobel(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = cv2.Sobel(x.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT)
    gy = cv2.Sobel(x.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT)
    return gx, gy


def _unit(gx: np.ndarray, gy: np.ndarray, tiny: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    mag = np.sqrt(gx**2 + gy**2)
    ok = mag > tiny
    return np.where(ok, gx / np.maximum(mag, tiny), 0.0), np.where(ok, gy / np.maximum(mag, tiny), 0.0)


DESCRIPTOR_NAMES = (["logL_mean", "logL_std"] + [f"grid_{i}{j}" for i in range(4) for j in range(4)]
                    + ["grad_cos", "grad_sin", "sat_frac", "crush_frac"])


def illumination_descriptor(L: np.ndarray, I: np.ndarray | None = None) -> np.ndarray:
    """Global illumination descriptor, float32 (22,).

    Entries (see ``DESCRIPTOR_NAMES``): mean and std of log L; 4x4 grid of block means of log L (16);
    dominant gradient direction of L as (cos, sin) from the mean Sobel gradient; fraction of
    saturated (I > 250/255) and crushed (I < 5/255) pixels of the image intensity ``I`` (H, W) or
    RGB (H, W, 3) (zeros if ``I`` is None).
    """
    log_l = np.log(np.maximum(L, 1e-6)).astype(np.float32)
    grid = block_mean(log_l, (4, 4)).ravel()
    gx, gy = _sobel(L)
    c, s = _unit(np.array(gx.mean()), np.array(gy.mean()))
    if I is None:
        sat = crush = 0.0
    else:
        g = intensity(I, "gray") if I.ndim == 3 else I
        sat, crush = float((g > SAT_LEVEL).mean()), float((g < CRUSH_LEVEL).mean())
    return np.concatenate([[log_l.mean(), log_l.std()], grid, [float(c), float(s), sat, crush]]).astype(np.float32)


def patch_illumination(L: np.ndarray, I: np.ndarray, grid: tuple[int, int], with_sin: bool = True) -> np.ndarray:
    """Per-patch illumination features on a (h, w) grid.

    Features (in order): local mean of log L, local std of log L, saturated fraction, crushed
    fraction, gradient magnitude of L, gradient direction cos (and sin if ``with_sin``).
    Default (``with_sin=True``, config ``cos_sin``) gives 7 features; ``cos`` alone gives 6.

    Args:
        L: float32 (H, W) illumination. I: image intensity (H, W) or RGB (H, W, 3) in [0, 1].
    Returns:
        float32 (h, w, 7) or (h, w, 6).
    """
    log_l = np.log(np.maximum(L, 1e-6)).astype(np.float32)
    m = block_mean(log_l, grid)
    sd = np.sqrt(np.maximum(block_mean(log_l**2, grid) - m**2, 0))
    g = intensity(I, "gray") if I.ndim == 3 else I
    sat = block_mean((g > SAT_LEVEL).astype(np.float32), grid)
    crush = block_mean((g < CRUSH_LEVEL).astype(np.float32), grid)
    gx, gy = _sobel(log_l)
    mgx, mgy = block_mean(gx, grid), block_mean(gy, grid)
    mag = np.sqrt(mgx**2 + mgy**2)
    c, s = _unit(mgx, mgy)
    feats = [m, sd, sat, crush, mag, c] + ([s] if with_sin else [])
    return np.stack(feats, -1).astype(np.float32)


def fit_reference(descs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std (each (D,)) of descriptors (N, D) of the normal training images."""
    descs = np.asarray(descs, dtype=np.float32)
    return descs.mean(0), descs.std(0)


def illumination_shift(desc: np.ndarray, ref_mean: np.ndarray, ref_std: np.ndarray, min_std: float = 0.05) -> np.ndarray:
    """z-scores of a descriptor (..., D) against the normal reference. ``min_std`` avoids division by ~0."""
    return ((desc - ref_mean) / np.maximum(ref_std, min_std)).astype(np.float32)
