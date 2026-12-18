"""M2AD loader (Invariant protocol) — written against an ASSUMED layout.

The official M2AD protocol files were not available when this was written (see ``BLOCKED.md``).
Assumed layout, to be checked against the real download::

    <root>/<category>/train/good/*.png
    <root>/<category>/test/good/*.png
    <root>/<category>/test/<defect>/*.png
    <root>/<category>/ground_truth/<defect>/<stem>_mask.png

with file stems containing ``v<view>`` and ``i<illumination>`` tokens, e.g. ``0001_v03_i07.png``.
``lighting`` is the illumination token (``i07``) or ``None``. ``view`` is not used yet.
"""

from __future__ import annotations

import re

from lumiguard.data.base import AnomalyDataset, Record, find_mask, list_images

_ILLUM = re.compile(r"(?:^|_)(i\d+)(?:_|$)", re.IGNORECASE)


def parse_illumination(stem: str) -> str | None:
    """Illumination token such as ``i07`` from a file stem, or ``None``."""
    m = _ILLUM.search(stem)
    return m.group(1).lower() if m else None


class M2AD(AnomalyDataset):
    """M2AD (assumed layout, see module docstring)."""

    name = "m2ad"

    def records(self, category: str, split: str) -> list[Record]:
        base = self.root / category
        recs: list[Record] = []
        if split == "train":
            recs = [Record(str(p), 0, category, "train", parse_illumination(p.stem)) for p in list_images(base / "train" / "good")]
        elif split == "test":
            test_dir = base / "test"
            if test_dir.is_dir():
                for d in sorted(x for x in test_dir.iterdir() if x.is_dir()):
                    for p in list_images(d):
                        light = parse_illumination(p.stem)
                        if d.name == "good":
                            recs.append(Record(str(p), 0, category, "test", light))
                        else:
                            recs.append(Record(str(p), 1, category, "test", light, find_mask(base / "ground_truth" / d.name, p.stem)))
        return recs
