"""Memory bank of normal patch features with greedy k-center coreset and kNN scoring (PatchCore-style).

Shapes: features (N, C) float32; queries (M, C) float32; scores (M,) float32.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

import os
import sys

# faiss is optional; torch.cdist is the fallback. On macOS faiss and torch ship two OpenMP runtimes
# that crash together, so faiss is only used there if LUMIGUARD_FAISS=1.
HAVE_FAISS = False
if sys.platform != "darwin" or os.environ.get("LUMIGUARD_FAISS") == "1":
    try:
        import faiss  # type: ignore

        HAVE_FAISS = True
    except Exception:  # pragma: no cover
        HAVE_FAISS = False


def greedy_coreset(features: np.ndarray, n_select: int, projection_dim: int = 128, seed: int = 0,
                   device: str = "cpu") -> np.ndarray:
    """Greedy k-center coreset indices.

    Features are randomly projected to ``projection_dim`` dims (as in PatchCore) for the selection;
    then points are added one at a time, always the one farthest from the current selection.

    Args:
        features: float32 (N, C).
        n_select: number of points to keep (1..N).
    Returns:
        int64 (n_select,) indices into ``features``.
    """
    n, c = features.shape
    n_select = int(min(max(n_select, 1), n))
    if n_select == n:
        return np.arange(n)
    gen = torch.Generator().manual_seed(seed)
    x = torch.from_numpy(features).float()
    if projection_dim and c > projection_dim:
        proj = torch.randn(c, projection_dim, generator=gen) / np.sqrt(projection_dim)
        x = x @ proj
    x = x.to(device)
    start = int(torch.randint(n, (1,), generator=gen))
    selected = [start]
    min_d = torch.cdist(x, x[start:start + 1]).squeeze(1)
    for _ in range(n_select - 1):
        idx = int(torch.argmax(min_d))
        selected.append(idx)
        min_d = torch.minimum(min_d, torch.cdist(x, x[idx:idx + 1]).squeeze(1))
    return np.asarray(selected, dtype=np.int64)


class MemoryBank:
    """kNN memory bank.

    Args:
        coreset_ratio: fraction of patches kept (1.0 = all).
        projection_dim: random projection size used for the coreset selection only.
        k: number of nearest neighbours averaged in ``score``.
        max_input: random subsample to this many patches before the coreset (memory/time guard).
        device: torch device for the coreset and the cdist fallback.
        seed: seed for subsampling and the coreset start point.
    """

    def __init__(self, coreset_ratio: float = 0.1, projection_dim: int = 128, k: int = 1,
                 max_input: int | None = 200000, device: str = "cpu", seed: int = 0) -> None:
        self.coreset_ratio = coreset_ratio
        self.projection_dim = projection_dim
        self.k = k
        self.max_input = max_input
        self.device = device
        self.seed = seed
        self.bank: np.ndarray | None = None
        self.sources: np.ndarray | None = None  # source-image id of each bank row
        self._index = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any], device: str) -> "MemoryBank":
        """Build from ``cfg['memory']``."""
        m = cfg["memory"]
        return cls(m["coreset_ratio"], m["projection_dim"], m["k"], m.get("max_coreset_input"), device, cfg.get("seed", 0))

    def fit(self, features: np.ndarray, sources: np.ndarray | None = None) -> "MemoryBank":
        """Store a coreset of ``features`` (N, C) float32. Returns self.

        ``sources`` (N,) int optionally gives the source-image id of every row, so that
        ``score(..., exclude_source=i)`` can ignore the patches of image ``i`` (leave-one-image-out).
        """
        feats = np.ascontiguousarray(features, dtype=np.float32)
        src = np.zeros(len(feats), np.int64) if sources is None else np.asarray(sources, np.int64)
        rng = np.random.default_rng(self.seed)
        if self.max_input and len(feats) > self.max_input:
            keep = rng.choice(len(feats), self.max_input, replace=False)
            feats, src = feats[keep], src[keep]
        if self.coreset_ratio < 1.0:
            n_select = max(1, int(round(len(feats) * self.coreset_ratio)))
            keep = greedy_coreset(feats, n_select, self.projection_dim, self.seed, self.device)
            feats, src = feats[keep], src[keep]
        self.bank = np.ascontiguousarray(feats)
        self.sources = src
        self._build_index()
        return self

    def _build_index(self) -> None:
        self._index = None
        if HAVE_FAISS and self.bank is not None:
            self._index = faiss.IndexFlatL2(self.bank.shape[1])
            self._index.add(self.bank)

    def score(self, query: np.ndarray, k: int | None = None, chunk: int = 4096,
              exclude_source: int | None = None) -> np.ndarray:
        """Mean Euclidean distance of each query row to its ``k`` nearest bank entries.

        Args:
            query: float32 (M, C).
            k: neighbours (default ``self.k``).
            exclude_source: ignore bank rows from this source image (leave-one-image-out). Ignored
                if that would leave no rows.
        Returns:
            float32 (M,).
        """
        assert self.bank is not None, "call fit() first"
        bank_np = self.bank
        if exclude_source is not None and self.sources is not None:
            keep = self.sources != exclude_source
            if keep.any():
                bank_np = self.bank[keep]
            exclude_source = None if keep.all() else exclude_source
        k = int(min(k or self.k, len(bank_np)))
        q = np.ascontiguousarray(query, dtype=np.float32)
        if self._index is not None and exclude_source is None:
            d2, _ = self._index.search(q, k)
            return np.sqrt(np.maximum(d2, 0)).mean(1).astype(np.float32)
        bank = torch.from_numpy(np.ascontiguousarray(bank_np)).to(self.device)
        out = []
        for s in range(0, len(q), chunk):
            d = torch.cdist(torch.from_numpy(q[s:s + chunk]).to(self.device), bank)
            out.append(d.topk(k, largest=False).values.mean(1).cpu())
        return torch.cat(out).numpy().astype(np.float32)

    @property
    def size_mb(self) -> float:
        """Memory used by the stored features in MB."""
        return 0.0 if self.bank is None else self.bank.nbytes / 2**20

    def save(self, path: str | Path) -> None:
        """Save the bank and settings to a ``.pt`` file."""
        torch.save({"bank": torch.from_numpy(self.bank), "sources": torch.from_numpy(self.sources), "k": self.k, "coreset_ratio": self.coreset_ratio,
                    "projection_dim": self.projection_dim, "seed": self.seed}, str(path))

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "MemoryBank":
        """Load a bank written by ``save``."""
        d = torch.load(str(path), map_location="cpu", weights_only=False)
        mb = cls(d["coreset_ratio"], d["projection_dim"], d["k"], None, device, d["seed"])
        mb.bank = d["bank"].numpy()
        mb.sources = d["sources"].numpy() if "sources" in d else np.zeros(len(mb.bank), np.int64)
        mb._build_index()
        return mb


class ScoreNormaliser:
    """z-score normalisation fitted on scores of held-out normal patches."""

    def __init__(self) -> None:
        self.mean = 0.0
        self.std = 1.0

    def fit(self, scores: np.ndarray) -> "ScoreNormaliser":
        """Fit mean/std on held-out normal scores (any shape). Returns self."""
        s = np.asarray(scores, dtype=np.float64).ravel()
        self.mean = float(s.mean())
        self.std = float(max(s.std(), 1e-8))
        return self

    def __call__(self, scores: np.ndarray) -> np.ndarray:
        """z-scores, same shape as ``scores``, float32."""
        return ((np.asarray(scores, dtype=np.float64) - self.mean) / self.std).astype(np.float32)

    def state(self) -> dict[str, float]:
        return {"mean": self.mean, "std": self.std}
