"""Ablation summary and markdown table structure (from a fake runs table)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _runs() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for m in ["dino_only", "lumiguard_full"]:
        for k in [1, 4]:
            for seed in [0, 1]:
                for cat in ["a", "b"]:
                    for light in ["all", "regular", "changed"]:
                        rows.append({"method": m, "dataset": "synthetic", "category": cat, "lighting": light, "k_shot": k,
                                     "seed": seed, **{c: rng.random() for c in ["image_auroc", "pixel_auroc", "au_pro_005",
                                                                              "au_pro_03", "f1_max", "pixel_f1_max"]},
                                     "ms_per_image": 10.0, "memory_mb": 1.0, "fit_s": 1.0, "t_dino_ms": 5.0})
    return pd.DataFrame(rows)


def test_summary_and_markdown(tmp_path: Path) -> None:
    ab = _module("run_ablation")
    runs = _runs()
    s = ab.summarise(runs)
    assert len(s) == 2 * 2 * 3 and {"au_pro_03_mean", "au_pro_03_std", "n_seeds"} <= set(s.columns)
    assert (s["n_seeds"] == 2).all()
    md = ab.markdown_table(s)
    assert "## k = 1" in md and "## k = 4" in md and "| Method | Regular | Changed | Drop |" in md
    assert "(1) DINO-only" in md and "(7) LumiGuard (learned gate)" in md
    ab.write_outputs(runs, tmp_path)
    assert (tmp_path / "ablation.csv").exists() and (tmp_path / "tables" / "ablation.md").exists()
    t = ab.timing_table(runs)
    assert set(t["method"]) == {"dino_only", "lumiguard_full"} and "t_dino_ms" in t.columns
