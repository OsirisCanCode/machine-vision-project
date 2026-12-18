"""Ablation runner: every ``configs/ablation/*.yaml`` x k-shot x seed through ``run_eval.evaluate``.

    python scripts/run_ablation.py --data-config configs/mvtec_ad2.yaml               # k = 1 4 16, seeds 0 1 2
    python scripts/run_ablation.py --data-config configs/dev.yaml --dev                # quick structure check
    python scripts/run_ablation.py --data-config configs/mvtec_ad2.yaml --timing      # results/timing.csv only
    python scripts/run_ablation.py --summarise-only                                   # rebuild tables from CSV

Outputs (``results/dev/...`` with ``--dev``):
  * ``results/ablation_runs.csv``  every row of every run (method, category, lighting, k_shot, seed, metrics)
  * ``results/ablation.csv``       mean ± std over seeds (categories averaged first) per method, k, lighting
  * ``results/tables/ablation.md`` regular vs changed lighting AU-PRO per method and k, and the regular→changed drop
  * ``results/timing.csv``         (``--timing``) ms per image per stage and memory-bank size per method
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from lumiguard.config import REPO_ROOT, add_config_args, load_config, resolve_device, results_dir
from lumiguard.eval.run_eval import METRIC_COLS, evaluate, lumiguard_factory

ABLATION_DIR = REPO_ROOT / "configs" / "ablation"
LABELS = {
    "dino_only": "(1) DINO-only", "dino_on_R": "(2) DINO on R", "texture_only": "(3) Texture-only",
    "fixed_fusion": "(4) DINO + texture, w = 0.5", "fixed_relit": "(5) + relit memory bank", "rule_gate": "(6) + rule gate",
    "lumiguard_full": "(7) LumiGuard (learned gate)", "full_no_glcm": "(8) full − GLCM", "full_no_wavelet": "(9) full − wavelets",
    "patchcore": "PatchCore",
}


def ablation_configs(only: list[str] | None = None) -> list[Path]:
    """Sorted ablation YAMLs, optionally filtered by file-name substrings."""
    paths = sorted(ABLATION_DIR.glob("*.yaml"))
    return [p for p in paths if not only or any(o in p.stem for o in only)]


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean ± std over seeds of the per-seed category averages, per (method, k_shot, lighting)."""
    per_seed = runs.groupby(["method", "k_shot", "lighting", "seed"])[METRIC_COLS].mean().reset_index()
    agg = per_seed.groupby(["method", "k_shot", "lighting"])[METRIC_COLS].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = per_seed.groupby(["method", "k_shot", "lighting"])["seed"].nunique()
    return agg.reset_index()


def _fmt(mean: float, std: float) -> str:
    if mean != mean:
        return "–"
    return f"{mean:.3f} ± {std:.3f}" if std == std else f"{mean:.3f}"


def markdown_table(summary: pd.DataFrame, metric: str = "au_pro_03") -> str:
    """Markdown: per k, rows = methods, columns = regular, changed, drop (regular − changed) of ``metric``."""
    lines = [f"# Ablation — {metric} (mean ± std over seeds)", "",
             "Regular = regular lighting test images, changed = all other lighting conditions. "
             "Drop = regular − changed (smaller is more robust).", ""]
    order = list(LABELS)
    for k in sorted(summary["k_shot"].unique()):
        sub = summary[summary["k_shot"] == k]
        lines += [f"## k = {k}", "", "| Method | Regular | Changed | Drop |", "| --- | --- | --- | --- |"]
        methods = sorted(sub["method"].unique(), key=lambda m: order.index(m) if m in order else len(order))
        for m in methods:
            row = {r["lighting"]: r for _, r in sub[sub["method"] == m].iterrows()}
            reg, chg = row.get("regular"), row.get("changed")
            r_txt = _fmt(reg[f"{metric}_mean"], reg[f"{metric}_std"]) if reg is not None else "–"
            c_txt = _fmt(chg[f"{metric}_mean"], chg[f"{metric}_std"]) if chg is not None else "–"
            drop = (reg[f"{metric}_mean"] - chg[f"{metric}_mean"]) if reg is not None and chg is not None else float("nan")
            lines.append(f"| {LABELS.get(m, m)} | {r_txt} | {c_txt} | {'–' if drop != drop else f'{drop:+.3f}'} |")
        lines.append("")
    return "\n".join(lines)


def write_outputs(runs: pd.DataFrame, out_root: Path) -> None:
    """Write ablation_runs.csv, ablation.csv and tables/ablation.md under ``out_root``."""
    out_root.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out_root / "ablation_runs.csv", index=False)
    summary = summarise(runs)
    summary.to_csv(out_root / "ablation.csv", index=False)
    (out_root / "tables").mkdir(exist_ok=True)
    (out_root / "tables" / "ablation.md").write_text(markdown_table(summary) + "\n\n" + markdown_table(summary, "au_pro_005"))
    print(f"[ablation] wrote {out_root / 'ablation_runs.csv'}, ablation.csv, tables/ablation.md ({len(runs)} rows)")


def timing_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean ms per image (total and per stage) and memory-bank MB per method."""
    stage_cols = [c for c in runs.columns if c.startswith("t_")]
    df = runs[runs["lighting"] == "all"].groupby("method")[["ms_per_image", "memory_mb", "fit_s", *stage_cols]].mean()
    return df.reset_index()


def main() -> None:
    """CLI entry point (see module docstring)."""
    from lumiguard.runtime import require_colab

    require_colab("run_ablation")
    ap = add_config_args(argparse.ArgumentParser(description="ablation runner"))
    ap.add_argument("--k", type=int, nargs="+", default=None, help="k-shot values (default 1 4 16; dev: 1 4)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="seeds (default 0 1 2; dev: 0 1)")
    ap.add_argument("--only", nargs="+", default=None, help="run only configs whose name contains one of these")
    ap.add_argument("--timing", action="store_true", help="one run per method (default k, seed 0) -> timing.csv")
    ap.add_argument("--summarise-only", action="store_true", help="rebuild tables from ablation_runs.csv")
    args = ap.parse_args()
    dummy = load_config(None, dev=args.dev, data_path=args.data_config)
    out_root = results_dir(dummy)
    if args.summarise_only:
        write_outputs(pd.read_csv(out_root / "ablation_runs.csv"), out_root)
        return
    ks = args.k or ([1, 4] if args.dev else [1, 4, 16])
    seeds = args.seeds if args.seeds is not None else ([0, 1] if args.dev else [0, 1, 2])
    if args.timing:
        ks, seeds = [dummy["data"]["k_shot"]], [0]
    frames: list[pd.DataFrame] = []
    for path in ablation_configs(args.only):
        for k in ks:
            for seed in seeds:
                cfg = load_config(path, dev=args.dev, data_path=args.data_config,
                                  overrides={"data": {"k_shot": k}, "seed": seed})
                df = evaluate(cfg, lumiguard_factory, cfg["name"])
                if len(df):
                    frames.append(df)
    if args.timing:
        import importlib.util

        spec = importlib.util.spec_from_file_location("run_baselines", REPO_ROOT / "scripts/run_baselines.py")
        rb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rb)
        cfg = load_config(None, dev=args.dev, data_path=args.data_config)
        from lumiguard.tiling import TiledMethod

        frames.append(evaluate(cfg, lambda c: TiledMethod(rb.PatchCore(c, resolve_device(c))), "patchcore"))
    frames = [f for f in frames if len(f)]
    if not frames:
        print("[ablation] no results (no data?)")
        return
    runs = pd.concat(frames, ignore_index=True)
    if args.timing:
        t = timing_table(runs)
        t.to_csv(out_root / "timing.csv", index=False)
        print(f"[ablation] wrote {out_root / 'timing.csv'}\n{t.to_string(index=False)}")
        return
    write_outputs(runs, out_root)


if __name__ == "__main__":
    main()
