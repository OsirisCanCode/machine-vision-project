"""Memory bank tests."""

from pathlib import Path

import numpy as np

from lumiguard.memory import bank as bank_mod
from lumiguard.memory.bank import MemoryBank, ScoreNormaliser, greedy_coreset


def _feats(n: int = 500, c: int = 64, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, c)).astype(np.float32)


def test_identical_query_zero_distance() -> None:
    f = _feats()
    mb = MemoryBank(coreset_ratio=1.0).fit(f)
    assert np.allclose(mb.score(f[:10]), 0.0, atol=1e-2)  # cdist matmul path: ~1e-3 error


def test_coreset_fraction() -> None:
    f = _feats(400)
    mb = MemoryBank(coreset_ratio=0.1, projection_dim=16).fit(f)
    assert len(mb.bank) == 40
    idx = greedy_coreset(f, 25, 16, seed=3)
    assert len(set(idx.tolist())) == 25


def test_outlier_scores_higher() -> None:
    f = _feats()
    mb = MemoryBank(coreset_ratio=0.2, projection_dim=16, k=3).fit(f)
    inliers = _feats(50, seed=1)
    outlier = np.full((1, 64), 6.0, np.float32)
    assert mb.score(outlier)[0] > mb.score(inliers).max()


def test_torch_fallback_matches_faiss(monkeypatch) -> None:
    f = _feats(200)
    q = _feats(30, seed=5)
    a = MemoryBank(coreset_ratio=1.0, k=2).fit(f).score(q)
    monkeypatch.setattr(bank_mod, "HAVE_FAISS", False)
    b = MemoryBank(coreset_ratio=1.0, k=2).fit(f).score(q, chunk=7)
    assert np.allclose(a, b, atol=1e-3)


def test_save_load_roundtrip(tmp_path: Path) -> None:
    f = _feats(300)
    mb = MemoryBank(coreset_ratio=0.5, projection_dim=16, k=2).fit(f)
    mb.save(tmp_path / "b.pt")
    mb2 = MemoryBank.load(tmp_path / "b.pt")
    q = _feats(20, seed=9)
    assert np.allclose(mb.score(q), mb2.score(q))
    assert mb2.k == 2


def test_score_normaliser() -> None:
    s = np.random.default_rng(0).normal(5, 2, 10000)
    z = ScoreNormaliser().fit(s)(s)
    assert abs(z.mean()) < 1e-3 and abs(z.std() - 1) < 1e-3


def test_exclude_source_leave_one_out() -> None:
    f = _feats(100)
    src = np.repeat(np.arange(4), 25)
    mb = MemoryBank(coreset_ratio=1.0).fit(f, src)
    q = f[:5]  # rows of source 0
    assert np.allclose(mb.score(q), 0, atol=1e-2)
    assert (mb.score(q, exclude_source=0) > 1.0).all()  # own patches ignored
    one = MemoryBank(coreset_ratio=1.0).fit(f[:10], np.zeros(10))
    assert np.allclose(one.score(f[:3], exclude_source=0), 0, atol=1e-2)  # nothing left -> no exclusion
