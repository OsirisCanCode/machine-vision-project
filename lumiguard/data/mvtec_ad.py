"""MVTec AD (original) loader.

Layout::

    <root>/<category>/train/good/*.png
    <root>/<category>/test/<defect_type or good>/*.png
    <root>/<category>/ground_truth/<defect_type>/<stem>_mask.png

There is no validation split: ``train_val`` holds out normals from ``train``. Lighting is ``None``.
"""

from __future__ import annotations

from lumiguard.data.base import AnomalyDataset, Record, find_mask, list_images


class MVTecAD(AnomalyDataset):
    """Original MVTec AD."""

    name = "mvtec_ad"

    def records(self, category: str, split: str) -> list[Record]:
        base = self.root / category
        recs: list[Record] = []
        if split == "train":
            recs = [Record(str(p), 0, category, "train") for p in list_images(base / "train" / "good")]
        elif split == "test":
            test_dir = base / "test"
            if test_dir.is_dir():
                for d in sorted(x for x in test_dir.iterdir() if x.is_dir()):
                    for p in list_images(d):
                        if d.name == "good":
                            recs.append(Record(str(p), 0, category, "test"))
                        else:
                            m = find_mask(base / "ground_truth" / d.name, p.stem)
                            recs.append(Record(str(p), 1, category, "test", None, m))
        return recs
