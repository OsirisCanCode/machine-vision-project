"""Common dataset machinery shared by every loader.

A dataset is a list of light-weight ``Record`` objects (paths + labels). Pixels are only read in
``load_item``, which returns the common item dict::

    {"image": float32 (H, W, 3) in [0,1], "mask": uint8 (H, W) in {0,1}, "label": int (0 good, 1 bad),
     "category": str, "split": str, "lighting": str | None, "path": str}
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class Record:
    """One image on disk. ``mask_path`` is None for good images or when no mask exists."""

    path: str
    label: int
    category: str
    split: str
    lighting: str | None = None
    mask_path: str | None = None


def list_images(folder: str | Path) -> list[Path]:
    """Sorted image files (by extension) directly inside ``folder``; empty list if it does not exist."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("."))


def resize_shape(h: int, w: int, size: int, keep_aspect: bool) -> tuple[int, int]:
    """Target (height, width): (size, size), or with ``keep_aspect`` the short side = ``size``."""
    if not keep_aspect:
        return size, size
    scale = size / min(h, w)
    return max(size, int(round(h * scale))), max(size, int(round(w * scale)))


def load_image(path: str | Path, size: int | None, keep_aspect: bool = False) -> np.ndarray:
    """Read an image as float32 RGB in [0,1].

    Shape (size, size, 3); with ``keep_aspect`` the short side becomes ``size`` and the aspect ratio is kept
    (e.g. 4224x1056 -> 1792x448 for size 448); original size if ``size`` is None.
    """
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if size is not None:
        th, tw = resize_shape(img.shape[0], img.shape[1], size, keep_aspect)
        img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


def load_mask(path: str | Path | None, shape: tuple[int, int]) -> np.ndarray:
    """Read a mask as uint8 {0,1} resized (nearest) to ``shape`` = (H, W). Zeros of ``shape`` if ``path`` is None."""
    if path is None:
        return np.zeros(shape, np.uint8)
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    if m.shape != tuple(shape):
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (m > 127).astype(np.uint8)


def load_item(rec: Record, size: int | None, keep_aspect: bool = False) -> dict[str, Any]:
    """Load the pixels of ``rec`` into the common item dict (see module docstring). The mask always has
    the image's (H, W)."""
    image = load_image(rec.path, size, keep_aspect)
    mask = load_mask(rec.mask_path, image.shape[:2])
    return {
        "image": image,
        "mask": mask,
        "label": int(rec.label),
        "category": rec.category,
        "split": rec.split,
        "lighting": rec.lighting,
        "path": rec.path,
    }


def few_shot(records: list[Record], k: int, seed: int) -> list[Record]:
    """Pick ``k`` records at random (without replacement, seeded). Returns all if ``k >= len``.

    The chosen records are returned in their original order so results do not depend on sampling order.
    """
    if k >= len(records):
        return list(records)
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(len(records), size=k, replace=False).tolist())
    return [records[i] for i in idx]


def find_mask(gt_dir: Path, stem: str) -> str | None:
    """Find the mask for image ``stem`` in ``gt_dir`` (``<stem>_mask.*`` or ``<stem>.*``)."""
    if not gt_dir.is_dir():
        return None
    for p in list_images(gt_dir):
        if p.stem in (f"{stem}_mask", stem):
            return str(p)
    return None


class AnomalyDataset:
    """Base class. Subclasses implement ``categories()`` and ``records(category, split)``.

    Splits used by the pipeline:
      * ``train``  — normal images (few-shot pool),
      * ``validation`` — normal images for thresholds / normalisers (never test images),
      * a test split name (``test``, ``test_public`` ...) with good + bad images.
    """

    name = "base"

    def __init__(self, root: str | Path, image_size: int | None = 448, keep_aspect: bool = False) -> None:
        self.root = Path(root)
        self.image_size = image_size
        self.keep_aspect = keep_aspect

    def categories(self) -> list[str]:
        """Category folder names present on disk (sorted)."""
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and not p.name.startswith((".", "_")) and p.name != "tools")

    def records(self, category: str, split: str) -> list[Record]:  # pragma: no cover - abstract
        raise NotImplementedError

    def load(self, rec: Record) -> dict[str, Any]:
        """Pixels of one record as the common item dict."""
        return load_item(rec, self.image_size, self.keep_aspect)

    def train_val(self, category: str, k: int, n_val: int, seed: int) -> tuple[list[Record], list[Record]]:
        """Few-shot training normals and validation normals (disjoint).

        Uses the dataset's own ``validation`` split when it has one; otherwise holds out ``n_val``
        normals from ``train`` that are not among the ``k`` training images.
        """
        train = self.records(category, "train")
        val = self.records(category, "validation")
        chosen = few_shot(train, k, seed)
        if not val:
            chosen_paths = {r.path for r in chosen}
            rest = [r for r in train if r.path not in chosen_paths]
            val = rest
        val = few_shot(val, n_val, seed + 1)
        return chosen, val

    def summary(self) -> dict[str, dict[str, dict[str, int]]]:
        """Counts per category -> split -> lighting (``None`` shown as ``"-"``)."""
        out: dict[str, dict[str, dict[str, int]]] = {}
        for cat in self.categories():
            out[cat] = {}
            for split in self.splits():
                counts: dict[str, int] = {}
                for r in self.records(cat, split):
                    status = {0: "good", 1: "bad"}.get(r.label, "unlabelled")  # -1 = ground truth only on the server
                    key = f"{r.lighting or '-'}|{status}"
                    counts[key] = counts.get(key, 0) + 1
                if counts:
                    out[cat][split] = counts
        return out

    def splits(self) -> list[str]:
        """Split names this dataset knows."""
        return ["train", "validation", "test"]


def lighting_group(lighting: str | None) -> str:
    """Map a lighting tag to ``regular`` / ``changed`` / ``unknown`` for the regular-vs-changed tables."""
    if lighting is None:
        return "unknown"
    return "regular" if lighting.lower() in ("regular", "normal", "default") else "changed"
