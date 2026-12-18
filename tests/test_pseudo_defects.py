"""Pseudo-defect tests: every type changes pixels only inside a non-empty mask; seeded = deterministic."""

import numpy as np
import pytest

from lumiguard.data.synthetic import make_texture
from lumiguard.gate.pseudo_defects import TYPES, apply_random, cutpaste, perlin_blob, perlin_noise, scratch, spot


def _img(seed: int = 0) -> np.ndarray:
    return make_texture(np.random.default_rng(seed), 96, 0)


@pytest.mark.parametrize("fn", [cutpaste, perlin_blob, scratch, spot])
def test_each_type(fn) -> None:
    img = _img()
    for s in range(5):
        out, mask = fn(img, np.random.default_rng(s))
        assert out.shape == img.shape and out.dtype == np.float32 and mask.dtype == np.uint8
        assert mask.sum() > 0
        changed = np.abs(out - img).max(-1) > 1e-6
        assert changed.any()
        assert not (changed & (mask == 0)).any(), "pixels changed outside the mask"
        assert 0 <= out.min() and out.max() <= 1


def test_deterministic_and_random_type() -> None:
    img = _img()
    a = apply_random(img, np.random.default_rng(3), TYPES, _img(1))
    b = apply_random(img, np.random.default_rng(3), TYPES, _img(1))
    assert a[2] == b[2] and np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    kinds = {apply_random(img, np.random.default_rng(s))[2] for s in range(40)}
    assert kinds == set(TYPES)


def test_perlin_noise_range() -> None:
    n = perlin_noise((50, 70), (4, 4), np.random.default_rng(0))
    assert n.shape == (50, 70) and np.abs(n).max() <= 1.5
