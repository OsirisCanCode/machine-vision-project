"""CSV-based figures: skipped with a message when CSVs are missing, written when they exist."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def _figs():
    spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts" / "make_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_csv_figures_skip_then_write(tmp_path: Path, capsys) -> None:
    mf = _figs()
    cfg = {"paths": {"results": str(tmp_path)}, "dev_mode": False}
    assert mf.fig_bars(cfg, tmp_path / "figures") is None
    assert mf.fig_kshot(cfg, tmp_path / "figures") is None
    assert "missing" in capsys.readouterr().out
    rows = [{"method": m, "lighting": light, "k_shot": k, "seed": s, "au_pro_03": 0.5 + 0.1 * s}
            for m in ["dino_only", "lumiguard_full"] for light in ["regular", "changed"] for k in [1, 4] for s in [0, 1]]
    pd.DataFrame(rows).to_csv(tmp_path / "ablation_runs.csv", index=False)
    assert mf.fig_bars(cfg, tmp_path / "figures").exists()
    assert mf.fig_kshot(cfg, tmp_path / "figures").exists()
