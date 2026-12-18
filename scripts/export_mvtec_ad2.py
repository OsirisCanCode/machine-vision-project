"""Export LumiGuard predictions on MVTec AD 2 ``test_private`` and ``test_private_mixed`` for the
official evaluation server.

    python scripts/export_mvtec_ad2.py --data-config configs/mvtec_ad2.yaml --config configs/ablation/07_full.yaml

STATUS: SKELETON. The exact submission format must be taken from the official MVTec AD 2 instructions /
code utilities, which were not available when this was written (see BLOCKED.md). Until they are checked,
``save_prediction`` writes, per test image,

    <out>/<category>/<split>/<stem>.npy      float16 anomaly map at the evaluated resolution
    <out>/<category>/<split>/<stem>_bin.png  uint8 binary defect mask (0/255) at the pipeline threshold

and ``manifest.csv`` (category, split, file, image_score, threshold). Adapt ``save_prediction`` (and only it)
to the official format once ``data/mvtec_ad2/tools/`` is present; ``FORMAT_VERIFIED`` must then be set to True.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lumiguard.config import REPO_ROOT, add_config_args, config_from_args, resolve_device
from lumiguard.data import build_dataset

FORMAT_VERIFIED = False
SPLITS = ("test_private", "test_private_mixed")


def save_prediction(out_dir: Path, category: str, split: str, stem: str, anomaly_map: np.ndarray,
                    binary: np.ndarray) -> list[Path]:
    """Write one prediction (see module docstring). Returns the written paths."""
    d = out_dir / category / split
    d.mkdir(parents=True, exist_ok=True)
    p_map = d / f"{stem}.npy"
    p_bin = d / f"{stem}_bin.png"
    np.save(p_map, anomaly_map.astype(np.float16))
    cv2.imwrite(str(p_bin), (binary > 0).astype(np.uint8) * 255)
    return [p_map, p_bin]


def export(predictions: list[dict[str, Any]], out_dir: Path) -> Path:
    """Write every prediction dict (``category, split, stem, anomaly_map, binary, image_score, threshold``)
    and a ``manifest.csv``. Returns the manifest path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.csv"
    with open(manifest, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "split", "file", "image_score", "threshold"])
        for p in predictions:
            paths = save_prediction(out_dir, p["category"], p["split"], p["stem"], p["anomaly_map"], p["binary"])
            w.writerow([p["category"], p["split"], paths[0].relative_to(out_dir), f"{p['image_score']:.6f}",
                        f"{p['threshold']:.6f}"])
    return manifest


def main() -> None:
    """CLI entry point: fit per category and export both private test splits."""
    from lumiguard.runtime import require_colab

    require_colab("export_mvtec_ad2")
    ap = add_config_args(argparse.ArgumentParser(description="MVTec AD 2 server export (skeleton)"))
    ap.add_argument("--out", default="results/export/mvtec_ad2")
    args = ap.parse_args()
    cfg = config_from_args(args)
    tools = REPO_ROOT / cfg["data"]["root"] / "tools"
    if not FORMAT_VERIFIED:
        print("[export] WARNING: submission format not verified against the official MVTec AD 2 tools "
              f"({'found at ' + str(tools) + ' — adapt save_prediction()' if tools.exists() else 'not found, see BLOCKED.md'}).")
    ds = build_dataset(cfg)
    cats = [c for c in cfg["data"]["categories"] if c in ds.categories()]
    if not cats:
        print(f"[export] no MVTec AD 2 categories under {cfg['data']['root']} — see BLOCKED.md")
        return
    from lumiguard.pipeline import LumiGuard
    from lumiguard.tiling import TiledMethod

    preds = []
    for cat in cats:
        train, val = ds.train_val(cat, cfg["data"]["k_shot"], cfg["data"]["n_val_normals"], cfg["seed"])
        model = TiledMethod(LumiGuard(cfg, resolve_device(cfg))).fit([ds.load(r)["image"] for r in train],
                                                        [ds.load(r)["image"] for r in val])
        for split in SPLITS:
            for rec in ds.records(cat, split):
                p = model.predict(ds.load(rec)["image"])
                preds.append({"category": cat, "split": split, "stem": Path(rec.path).stem, "anomaly_map": p["anomaly_map"],
                              "binary": p["binary"], "image_score": p["image_score"], "threshold": model.pixel_threshold})
    manifest = export(preds, REPO_ROOT / args.out)
    print(f"[export] wrote {len(preds)} predictions, manifest {manifest}")


if __name__ == "__main__":
    main()
