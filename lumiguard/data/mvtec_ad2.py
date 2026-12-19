"""MVTec AD 2 loader.

Documented layout (per category)::

    <root>/<category>/train/good/*.png
    <root>/<category>/validation/good/*.png
    <root>/<category>/test_public/good/*.png
    <root>/<category>/test_public/bad/*.png
    <root>/<category>/test_public/ground_truth/bad/<stem>_mask.png
    <root>/<category>/test_private/*.png           (regular lighting, no masks)
    <root>/<category>/test_private_mixed/*.png     (changed lighting, no masks)

Lighting tag: parsed from the file stem as everything after the first ``_`` (e.g.
``000_regular`` -> ``regular``, ``012_overexposed`` -> ``overexposed``). If the stem has no ``_``
the tag is ``None``. ``test_private`` is tagged ``regular`` and ``test_private_mixed`` ``mixed``.
**Check this against the real files with ``python -m lumiguard.data.mvtec_ad2 --list``.**
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from lumiguard.data.base import AnomalyDataset, Record, find_mask, list_images


def parse_lighting(stem: str) -> str | None:
    """Lighting tag from a file stem: text after the first underscore, ``None`` if there is none."""
    stem = stem.removesuffix("_mask")
    if "_" not in stem:
        return None
    return stem.split("_", 1)[1] or None


class MVTecAD2(AnomalyDataset):
    """MVTec AD 2 dataset (see module docstring for the expected layout)."""

    name = "mvtec_ad2"

    def splits(self) -> list[str]:
        return ["train", "validation", "test_public", "test_private", "test_private_mixed"]

    def records(self, category: str, split: str) -> list[Record]:
        """Records of one category and split. ``test`` is an alias for ``test_public``."""
        base = self.root / category
        if split == "test":
            split = "test_public"
        recs: list[Record] = []
        if split in ("train", "validation"):
            for p in list_images(base / split / "good"):
                recs.append(Record(str(p), 0, category, split, parse_lighting(p.stem)))
        elif split == "test_public":
            for p in list_images(base / split / "good"):
                recs.append(Record(str(p), 0, category, split, parse_lighting(p.stem)))
            gt = base / split / "ground_truth" / "bad"
            for p in list_images(base / split / "bad"):
                recs.append(Record(str(p), 1, category, split, parse_lighting(p.stem), find_mask(gt, p.stem)))
        elif split in ("test_private", "test_private_mixed"):
            tag = "regular" if split == "test_private" else "mixed"
            # label -1: unknown (ground truth only on the evaluation server)
            for p in list_images(base / split):
                recs.append(Record(str(p), -1, category, split, tag))
        return recs


def main() -> None:
    """CLI: ``python -m lumiguard.data.mvtec_ad2 --list [--root data/mvtec_ad2]``."""
    default_root = os.environ.get("LUMIGUARD_MVTEC_AD2_ROOT")
    if not default_root and os.environ.get("LUMIGUARD_DATA_ROOT"):
        default_root = str(Path(os.environ["LUMIGUARD_DATA_ROOT"]) / "mvtec_ad2")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=default_root or "data/mvtec_ad2")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    ds = MVTecAD2(args.root, image_size=None)
    if not ds.categories():
        print(f"No categories found under {Path(args.root).resolve()} (see BLOCKED.md).")
        return
    for cat, splits in ds.summary().items():
        print(cat)
        for split, counts in splits.items():
            print(f"  {split:20s} " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
