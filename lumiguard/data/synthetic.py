"""Synthetic dataset for tests and ``--dev`` smoke runs without any real data.

Each category is a procedural texture (seeded). Test images are half ``regular`` and half
``changed`` lighting (a smooth multiplicative light field + gain), and half of them carry a
synthetic defect (a dark or bright blob / scratch) with its mask. Nothing is read from disk: the
record path ``synthetic://<category>/<split>/<index>`` encodes everything needed to regenerate it.
"""

from __future__ import annotations

import zlib
from typing import Any

import cv2
import numpy as np

from lumiguard.data.base import AnomalyDataset, Record


def make_texture(rng: np.random.Generator, size: int, kind: int) -> np.ndarray:
    """Procedural colour texture, float32 (size, size, 3) in [0,1]. ``kind`` selects the texture family."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    noise = cv2.GaussianBlur(rng.standard_normal((size, size)).astype(np.float32), (0, 0), 1.5)
    noise /= noise.std() + 1e-6
    if kind % 2 == 0:  # stripes + noise (fabric-like)
        freq = 12.0
        base = 0.5 + 0.2 * np.sin(2 * np.pi * freq * (xx + 0.3 * yy)) + 0.05 * noise
    else:  # grainy blobs (metal/food-like)
        coarse = cv2.GaussianBlur(rng.standard_normal((size, size)).astype(np.float32), (0, 0), 4.0)
        coarse /= coarse.std() + 1e-6
        base = 0.5 + 0.12 * coarse + 0.06 * noise
    tint = np.array([1.0, 0.9, 0.8] if kind % 2 == 0 else [0.85, 0.9, 1.0], np.float32)
    img = np.clip(base[..., None] * tint, 0, 1)
    return img.astype(np.float32)


def light_field(rng: np.random.Generator, size: int) -> np.ndarray:
    """Smooth multiplicative illumination field (size, size) float32: gain x linear ramp x blob."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    theta = rng.uniform(0, 2 * np.pi)
    ramp = np.exp(rng.uniform(0.5, 1.0) * ((xx - 0.5) * np.cos(theta) + (yy - 0.5) * np.sin(theta)) * 2)
    cx, cy = rng.uniform(0.2, 0.8, 2)
    blob = 1 + rng.uniform(0.3, 0.8) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 0.2**2))
    gain = rng.choice([rng.uniform(0.45, 0.7), rng.uniform(1.3, 1.8)])
    return (gain * ramp * blob).astype(np.float32)


def add_defect(rng: np.random.Generator, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Paint a dark/bright blob or scratch. Returns (image float32 (H,W,3), mask uint8 (H,W))."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    if rng.random() < 0.5:
        c = (int(rng.integers(w // 5, 4 * w // 5)), int(rng.integers(h // 5, 4 * h // 5)))
        axes = (int(rng.integers(w // 20, w // 8)), int(rng.integers(h // 20, h // 8)))
        cv2.ellipse(mask, c, axes, float(rng.uniform(0, 180)), 0, 360, 1, -1)
    else:
        p1 = (int(rng.integers(0, w // 2)), int(rng.integers(0, h)))
        p2 = (int(rng.integers(w // 2, w)), int(rng.integers(0, h)))
        cv2.line(mask, p1, p2, 1, max(2, w // 40))
    out = img.copy()
    value = 0.05 if rng.random() < 0.5 else 0.95
    out[mask > 0] = value
    return out.astype(np.float32), mask


class SyntheticDataset(AnomalyDataset):
    """In-memory synthetic dataset (see module docstring)."""

    name = "synthetic"

    def __init__(self, root: str = "synthetic", image_size: int | None = 128, categories: list[str] | None = None,
                 n_train: int = 8, n_val: int = 4, n_test: int = 16, seed: int = 0) -> None:
        super().__init__(root, image_size or 128)
        self._cats = categories or ["synthetic_a", "synthetic_b"]
        self.counts = {"train": n_train, "validation": n_val, "test": n_test}
        self.seed = seed

    def categories(self) -> list[str]:
        return list(self._cats)

    def records(self, category: str, split: str) -> list[Record]:
        if split.startswith("test"):
            split = "test"
        n = self.counts.get(split, 0)
        recs = []
        for i in range(n):
            label = int(split == "test" and i % 2 == 1)
            lighting = ("regular" if (i // 2) % 2 == 0 else "changed") if split == "test" else "regular"
            recs.append(Record(f"synthetic://{category}/{split}/{i}", label, category, split, lighting,
                               "synthetic-mask" if label else None))
        return recs

    def load(self, rec: Record) -> dict[str, Any]:
        _, rest = rec.path.split("://", 1)
        category, split, idx = rest.split("/")
        cat_idx = self._cats.index(category) if category in self._cats else 0
        key = zlib.crc32(rec.path.encode()) + self.seed
        rng = np.random.default_rng(key)
        tex_rng = np.random.default_rng(1000 * cat_idx + int(idx) + 7919 * self.seed + zlib.crc32(split.encode()) % 97)
        size = int(self.image_size)
        img = make_texture(tex_rng, size, cat_idx)
        mask = np.zeros((size, size), np.uint8)
        if rec.label == 1:
            img, mask = add_defect(rng, img)
        if rec.lighting == "changed":
            img = np.clip(img * light_field(rng, size)[..., None], 0, 1).astype(np.float32)
        return {"image": img, "mask": mask, "label": rec.label, "category": category, "split": split,
                "lighting": rec.lighting, "path": rec.path}
