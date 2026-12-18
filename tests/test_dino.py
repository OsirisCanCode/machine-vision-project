"""DINO extractor test with ``facebook/dinov2-small`` (skipped if the model cannot be downloaded)."""

import numpy as np
import pytest


@pytest.fixture(scope="module")
def extractor():
    from lumiguard.features.dino import DinoExtractor

    try:
        return DinoExtractor("facebook/dinov2-small", layers=[8, 11], input_size=224, device="cpu", batch_size=2)
    except Exception as err:  # no network / no cache
        pytest.skip(f"facebook/dinov2-small could not be loaded ({type(err).__name__}): DINO test skipped")


def test_dino_shapes_and_norms(extractor) -> None:
    rng = np.random.default_rng(0)
    img = rng.random((224, 224, 3), dtype=np.float32)
    f = extractor.extract(img[None])
    assert f.shape[:3] == (1, 16, 16)
    assert f.dtype == np.float32
    assert np.allclose(np.linalg.norm(f, axis=-1), 1.0, atol=1e-4)


def test_dino_batching_consistent(extractor) -> None:
    rng = np.random.default_rng(1)
    imgs = rng.random((3, 100, 120, 3), dtype=np.float32)
    all_at_once = extractor.extract(imgs)
    one = extractor.extract(imgs[2])
    assert all_at_once.shape == (3, 16, 16, all_at_once.shape[-1])
    assert np.allclose(all_at_once[2], one[0], atol=1e-4)
