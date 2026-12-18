"""Synthetic relighting tests."""

import numpy as np

from lumiguard.data.synthetic import make_texture
from lumiguard.preprocess.illumination import homomorphic_split, illumination_descriptor
from lumiguard.preprocess.relight import make_relit_set, relight


def _imgs(n: int = 4, size: int = 96) -> list[np.ndarray]:
    return [make_texture(np.random.default_rng(i), size, 1) * 0.8 for i in range(n)]


def test_range_shape_dtype() -> None:
    img = _imgs(1)[0]
    out = relight(img, np.random.default_rng(0))
    assert out.shape == img.shape and out.dtype == np.float32
    assert out.min() >= 0 and out.max() <= 1
    assert not np.allclose(out, img)


def test_deterministic() -> None:
    imgs = _imgs(2)
    a = make_relit_set(imgs, 3, seed=5)
    b = make_relit_set(imgs, 3, seed=5)
    c = make_relit_set(imgs, 3, seed=6)
    assert len(a) == 6
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[0], c[0])


def test_relit_descriptors_spread_wider() -> None:
    imgs = _imgs(4)

    def descs(images: list[np.ndarray]) -> np.ndarray:
        out = []
        for im in images:
            L, _ = homomorphic_split(im)
            out.append(illumination_descriptor(L, im))
        return np.stack(out)

    d0 = descs(imgs)
    d1 = descs(make_relit_set(imgs, 6, seed=0))
    # spread of mean log L and of the 4x4 grid pattern
    assert d1[:, 0].std() > 2 * d0[:, 0].std()
    assert d1[:, 2:18].std(0).mean() > d0[:, 2:18].std(0).mean()
