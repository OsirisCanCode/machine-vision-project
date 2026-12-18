"""Dataset loaders. ``build_dataset(cfg)`` returns the loader named in ``cfg['data']['dataset']``."""

from __future__ import annotations

from typing import Any

from lumiguard.data.base import AnomalyDataset, Record, few_shot, lighting_group, load_item


def build_dataset(cfg: dict[str, Any]) -> AnomalyDataset:
    """Create the dataset object from the config (``data.dataset``, ``data.root``, ``data.image_size``)."""
    from lumiguard.data.folder import FolderDataset
    from lumiguard.data.m2ad import M2AD
    from lumiguard.data.mvtec_ad import MVTecAD
    from lumiguard.data.mvtec_ad2 import MVTecAD2
    from lumiguard.data.synthetic import SyntheticDataset
    from lumiguard.data.visa import VisA

    d = cfg["data"]
    name = d["dataset"]
    if name == "synthetic":
        return SyntheticDataset(image_size=d["image_size"], categories=d.get("categories"), seed=cfg.get("seed", 0))
    classes = {"mvtec_ad2": MVTecAD2, "mvtec_ad": MVTecAD, "visa": VisA, "m2ad": M2AD, "folder": FolderDataset}
    return classes[name](d["root"], image_size=d["image_size"], keep_aspect=bool(d.get("keep_aspect", False)))


__all__ = ["AnomalyDataset", "Record", "build_dataset", "few_shot", "lighting_group", "load_item"]
