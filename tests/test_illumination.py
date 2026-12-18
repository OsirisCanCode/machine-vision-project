"""Homomorphic split and illumination descriptor tests."""

import numpy as np
import pytest

from lumiguard.data.synthetic import make_texture
from lumiguard.preprocess.illumination import (
    block_mean, fit_reference, homomorphic_split, illumination_descriptor, illumination_shift, patch_illumination,
)


def _texture(seed: int = 0, size: int = 128) -> np.ndarray:
    return make_texture(np.random.default_rng(seed), size, kind=1)


def _gradient(size: int = 128) -> np.ndarray:
    xx = np.mgrid[0:size, 0:size][1].astype(np.float32) / size
    return 0.4 + 1.2 * xx  # smooth left-to-right ramp, no clipping below


@pytest.mark.parametrize("method,channel", [("gaussian", "lab"), ("gaussian", "gray"), ("fft", "gray")])
def test_split_recovers_texture_and_gradient(method: str, channel: str) -> None:
    tex = _texture()
    field = _gradient()
    img = np.clip(tex * field[..., None] * 0.9, 0, 1)
    L, R = homomorphic_split(img, method=method, channel=channel)
    assert L.shape == R.shape == img.shape[:2] and L.dtype == np.float32 and R.dtype == np.float32
    assert 0 <= R.min() and R.max() <= 1
    _, R_ref = homomorphic_split(tex, method=method, channel=channel)
    assert np.corrcoef(R.ravel(), R_ref.ravel())[0, 1] > 0.9
    # L follows the gradient: column means of L increase left to right
    cols = L.mean(0)
    assert np.corrcoef(cols, field[0])[0, 1] > 0.95


def test_return_rgb_shape() -> None:
    L, R, R_rgb = homomorphic_split(_texture(), return_rgb=True)
    assert R_rgb.shape == (128, 128, 3) and R_rgb.min() >= 0 and R_rgb.max() <= 1


def test_brighter_image_shift() -> None:
    normals = [np.clip(_texture(s) * 0.6, 0, 1) for s in range(6)]
    descs = []
    for im in normals:
        L, _ = homomorphic_split(im, channel="gray")
        descs.append(illumination_descriptor(L, im))
    mean, std = fit_reference(np.stack(descs))
    bright = normals[0] * 1.5  # no clipping (max 0.6 * 1.5 < 1)
    Lb, _ = homomorphic_split(bright, channel="gray")
    z = illumination_shift(illumination_descriptor(Lb, bright), mean, std)
    assert abs(z[0]) > 3  # large mean shift of log L
    pattern0 = descs[0][2:18] - descs[0][2:18].mean()
    d_b = illumination_descriptor(Lb, bright)
    pattern_b = d_b[2:18] - d_b[2:18].mean()
    assert np.abs(pattern_b - pattern0).max() < 0.05  # grid pattern hardly changes


def test_shapes() -> None:
    img = _texture()
    L, _ = homomorphic_split(img)
    d = illumination_descriptor(L, img)
    assert d.shape == (22,) and d.dtype == np.float32
    p = patch_illumination(L, img, (16, 16))
    assert p.shape == (16, 16, 7)
    assert patch_illumination(L, img, (8, 8), with_sin=False).shape == (8, 8, 6)
    assert block_mean(np.ones((30, 30)), (4, 4)).shape == (4, 4)
