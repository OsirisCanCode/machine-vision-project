"""Generic folder loader, used for the team's own phone dataset.

Layout::

    <root>/<product>/good/*.jpg            (or good/<lighting>/*.jpg)
    <root>/<product>/defect/*.jpg          (or defect/<lighting>/*.jpg)
    <root>/<product>/masks/<stem>.png      (optional, same stem as the defect image, ``_mask`` suffix allowed)

Lighting: name of the sub-folder if images sit in ``good/<lighting>/``; otherwise ``None``.
Split: a seeded half of the good images is ``train``, a quarter ``validation`` and the rest go to
``test`` together with every defect image.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lumiguard.data.base import AnomalyDataset, Record, find_mask, list_images


def _images_with_lighting(folder: Path) -> list[tuple[Path, str | None]]:
    out = [(p, None) for p in list_images(folder)]
    if folder.is_dir():
        for sub in sorted(x for x in folder.iterdir() if x.is_dir()):
            out += [(p, sub.name) for p in list_images(sub)]
    return out


class FolderDataset(AnomalyDataset):
    """Own dataset in ``good/defect/masks`` folders."""

    name = "folder"

    def records(self, category: str, split: str) -> list[Record]:
        base = self.root / category
        goods = _images_with_lighting(base / "good")
        rng = np.random.default_rng(0)
        order = rng.permutation(len(goods))
        n_train, n_val = len(goods) // 2, len(goods) // 4
        part = {int(i): ("train" if r < n_train else "validation" if r < n_train + n_val else "test") for r, i in enumerate(order)}
        recs = [Record(str(p), 0, category, split, light) for i, (p, light) in enumerate(goods) if part[i] == split]
        if split == "test":
            for p, light in _images_with_lighting(base / "defect"):
                recs.append(Record(str(p), 1, category, "test", light, find_mask(base / "masks", p.stem)))
        return recs
