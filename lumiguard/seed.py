"""Seeding of every random number generator used in the project."""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int) -> np.random.Generator:
    """Seed ``random``, ``numpy`` and ``torch`` (if installed) and return a numpy Generator.

    Args:
        seed: integer seed (normally ``cfg["seed"]``).
    Returns:
        ``np.random.Generator`` seeded with ``seed``; pass it on instead of using global state.
    """
    random.seed(seed)
    np.random.seed(seed % (2**32))
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover - torch is a hard dependency, but keep seeding usable
        pass
    return np.random.default_rng(seed)
