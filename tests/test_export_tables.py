"""MVTec AD 2 exporter on fake predictions and the result merge / LaTeX tables."""

import csv
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_export_fake_predictions(tmp_path: Path) -> None:
    ex = _module("export_mvtec_ad2")
    preds = []
    for split in ex.SPLITS:
        for i in range(2):
            m = np.random.default_rng(i).random((20, 30)).astype(np.float32)
            preds.append({"category": "walnuts", "split": split, "stem": f"{i:03d}", "anomaly_map": m,
                          "binary": (m > 0.9).astype(np.uint8), "image_score": float(m.max()), "threshold": 0.9})
    manifest = ex.export(preds, tmp_path)
    rows = list(csv.DictReader(open(manifest)))
    assert len(rows) == 4 and rows[0]["category"] == "walnuts"
    m0 = np.load(tmp_path / "walnuts" / "test_private" / "000.npy")
    assert m0.shape == (20, 30) and m0.dtype == np.float16
    b = cv2.imread(str(tmp_path / "walnuts" / "test_private_mixed" / "001_bin.png"), cv2.IMREAD_GRAYSCALE)
    assert b.shape == (20, 30) and set(np.unique(b)) <= {0, 255}


def test_merge_and_latex(tmp_path: Path) -> None:
    tb = _module("make_tables")
    assert tb.merge_results(tmp_path) is None  # nothing there yet
    row = {"method": "dino_only", "dataset": "mvtec_ad2", "category": "walnuts", "lighting": "regular", "k_shot": 4,
           "seed": 0, "image_auroc": 0.9, "pixel_auroc": 0.95, "au_pro_005": 0.5, "au_pro_03": 0.8, "f1_max": 0.7}
    pd.DataFrame([row, {**row, "lighting": "changed", "au_pro_03": 0.6}]).to_csv(tmp_path / "baselines.csv", index=False)
    (tmp_path / "runs").mkdir()
    pd.DataFrame([{**row, "method": "lumiguard_full"}]).to_csv(tmp_path / "runs" / "x.csv", index=False)
    merged = tb.merge_results(tmp_path)
    assert len(merged) == 3 and set(merged["method"]) == {"dino_only", "lumiguard_full"}
    tex = tb.main_table_tex(merged)
    assert r"\toprule" in tex and "dino\\_only" in tex and "AU-PRO@0.3" in tex
    summary = pd.DataFrame([{"method": "m", "k_shot": 4, "lighting": light, "au_pro_03_mean": v, "au_pro_03_std": 0.01}
                            for light, v in [("regular", 0.8), ("changed", 0.6)]])
    abl = tb.ablation_tex(summary)
    assert "+0.200" in abl and r"\pm" in abl
