"""VisA loader.

Raw VisA layout (as distributed)::

    <root>/<category>/Data/Images/Normal/*.JPG
    <root>/<category>/Data/Images/Anomaly/*.JPG
    <root>/<category>/Data/Masks/Anomaly/<stem>.png
    <root>/split_csv/1cls.csv     (columns: object, split, label, image, mask; paths relative to root)

If ``split_csv/1cls.csv`` exists it defines train/test. Otherwise a seeded 80/20 split of the
normal images is used for train/test and every anomaly image goes to test. Lighting is ``None``.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from lumiguard.data.base import AnomalyDataset, Record, find_mask, list_images


class VisA(AnomalyDataset):
    """VisA dataset."""

    name = "visa"

    def categories(self) -> list[str]:
        return [c for c in super().categories() if c != "split_csv"]

    def _from_csv(self, category: str, split: str, csv_path: Path) -> list[Record]:
        recs: list[Record] = []
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                if row["object"] != category or row["split"] != split:
                    continue
                label = 0 if row["label"] == "normal" else 1
                mask = str(self.root / row["mask"]) if label and row.get("mask") else None
                recs.append(Record(str(self.root / row["image"]), label, category, split, None, mask))
        return recs

    def records(self, category: str, split: str) -> list[Record]:
        csv_path = self.root / "split_csv" / "1cls.csv"
        if csv_path.exists():
            return self._from_csv(category, split, csv_path)
        base = self.root / category / "Data"
        normals = list_images(base / "Images" / "Normal")
        rng = np.random.default_rng(0)
        order = rng.permutation(len(normals))
        n_train = int(0.8 * len(normals))
        train_idx = set(order[:n_train].tolist())
        if split == "train":
            return [Record(str(p), 0, category, "train") for i, p in enumerate(normals) if i in train_idx]
        if split == "test":
            recs = [Record(str(p), 0, category, "test") for i, p in enumerate(normals) if i not in train_idx]
            for p in list_images(base / "Images" / "Anomaly"):
                recs.append(Record(str(p), 1, category, "test", None, find_mask(base / "Masks" / "Anomaly", p.stem)))
            return recs
        return []
