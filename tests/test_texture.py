"""Texture branch tests."""

from pathlib import Path

import numpy as np

from lumiguard.data.synthetic import make_texture
from lumiguard.features.texture import (
    TextureExtractor, TextureStandardiser, glcm_features, lbp_histograms, patch_index, wavelet_energy,
)


def _gray(size: int = 128, seed: int = 0) -> np.ndarray:
    return make_texture(np.random.default_rng(seed), size, 1).mean(-1) * 0.6


def test_grid_shape_and_dim() -> None:
    ex = TextureExtractor()
    f = ex.extract(_gray(130), (16, 16))  # non-divisible size works
    assert f.shape == (16, 16, ex.dim) and ex.dim == 42 and f.dtype == np.float32
    assert TextureExtractor(glcm=False).extract(_gray(), (8, 8)).shape == (8, 8, 34)
    assert patch_index((10, 10), (2, 5)).max() == 9


def test_lbp_invariant_to_gain() -> None:
    g = _gray()
    a = lbp_histograms(g, (8, 8))
    b = lbp_histograms(g * 1.5, (8, 8))  # max 0.6 * 1.5 < 1: no clipping
    assert np.abs(a - b).max() < 0.02
    assert np.allclose(a[..., :10].sum(-1), 1.0)


def test_wavelet_band_matches_stripes() -> None:
    size = 64
    horiz = np.zeros((size, size), np.float32)
    horiz[::2, :] = 1.0  # alternating rows -> horizontal stripes
    vert = horiz.T.copy()
    eh = wavelet_energy(horiz, (4, 4)).mean((0, 1))
    ev = wavelet_energy(vert, (4, 4)).mean((0, 1))
    # level-1 horizontal band (index 0) vs vertical band (index 1)
    assert eh[0] > 10 * eh[1]
    assert ev[1] > 10 * ev[0]


def test_glcm_values() -> None:
    flat = np.full((32, 32), 0.5, np.float32)
    f = glcm_features(flat, (2, 2))
    assert np.allclose(f[..., 0], 0)  # contrast 0
    assert np.allclose(f[..., 1], 1)  # homogeneity 1
    assert np.allclose(f[..., 2], 1)  # energy 1
    noisy = np.random.default_rng(0).random((32, 32)).astype(np.float32)
    assert glcm_features(noisy, (2, 2))[..., 0].mean() > 10


def test_cache_and_standardiser(tmp_path: Path) -> None:
    ex = TextureExtractor(cache_dir=tmp_path)
    g = _gray(64)
    a = ex.extract(g, (8, 8))
    assert len(list(tmp_path.glob("*.npy"))) == 1
    assert np.array_equal(a, ex.extract(g, (8, 8)))
    st = TextureStandardiser(pca_dims=16).fit(a.reshape(-1, a.shape[-1]))
    z = st(a)
    assert z.shape == (8, 8, 16)
    st2 = TextureStandardiser(pca_dims=None).fit(a.reshape(-1, a.shape[-1]))
    z2 = st2(a).reshape(-1, a.shape[-1])
    assert np.allclose(z2.mean(0), 0, atol=1e-4)
