"""Tables from ``results/*.csv`` only (never typed-in numbers).

    python scripts/make_tables.py            # main_table.csv (merge) + LaTeX tables for whatever CSVs exist
    python scripts/make_tables.py --dev      # same, from results/dev/

* ``results/main_table.csv``: merge of ``baselines*.csv``, ``ablation_runs.csv`` and ``runs/*.csv``
  (one row per method, dataset, category, lighting, k_shot, seed; duplicates keep the newest file).
* ``results/tables/main.tex``: AU-PRO / image AUROC per method and lighting (mean over categories and seeds).
* ``results/tables/ablation.tex``: regular vs changed AU-PRO@0.3 and the drop, from ``ablation.csv``.
* ``results/tables/server.tex``: ``server_scores.csv`` (scores returned by the MVTec AD 2 server), if present.

LaTeX uses ``booktabs`` (IEEE style). Missing CSVs are skipped with a message.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from lumiguard.config import add_config_args, load_config, results_dir

KEYS = ["method", "dataset", "category", "lighting", "k_shot", "seed"]


def merge_results(root: Path) -> pd.DataFrame | None:
    """Merge every result CSV under ``root`` into one table (see module docstring). None if there is none."""
    files = [*sorted(root.glob("baselines*.csv")), root / "ablation_runs.csv", *sorted((root / "runs").glob("*.csv"))]
    if not (root / "baselines.csv").exists():
        print(f"[tables] {root / 'baselines.csv'} missing: skipped")
    frames = []
    for f in files:
        if not f.exists():
            print(f"[tables] {f} missing: skipped")
            continue
        df = pd.read_csv(f)
        if df.empty:
            continue
        df["source"] = f.name
        df["mtime"] = f.stat().st_mtime
        frames.append(df)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    for k in KEYS:
        if k not in df.columns:
            df[k] = "unknown" if k == "dataset" else 0
    df = df.sort_values("mtime").drop_duplicates(KEYS, keep="last").drop(columns="mtime")
    return df.sort_values(KEYS).reset_index(drop=True)


def _latex(df: pd.DataFrame, caption: str, label: str, col_fmt: str | None = None) -> str:
    cols = list(df.columns)
    col_fmt = col_fmt or "l" + "c" * (len(cols) - 1)
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{col_fmt}}}", r"\toprule", " & ".join(_esc(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(_cell(v) for v in r.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def _esc(s: object) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def _cell(v: object) -> str:
    if isinstance(v, float):
        return "--" if v != v else f"{v:.3f}"
    return _esc(v)


def main_table_tex(df: pd.DataFrame) -> str:
    """Mean over categories and seeds per (dataset, method, lighting) at the most common k."""
    sub = df[df["lighting"].isin(["all", "regular", "changed"])]
    k = int(sub["k_shot"].mode().iloc[0])
    sub = sub[sub["k_shot"] == k]
    t = sub.groupby(["dataset", "method", "lighting"])[["image_auroc", "pixel_auroc", "au_pro_005", "au_pro_03"]].mean()
    t = t.reset_index().rename(columns={"au_pro_005": "AU-PRO@0.05", "au_pro_03": "AU-PRO@0.3",
                                        "image_auroc": "I-AUROC", "pixel_auroc": "P-AUROC"})
    return _latex(t, f"Results per method and lighting ($k={k}$, mean over categories and seeds).", "tab:main")


def ablation_tex(summary: pd.DataFrame) -> str:
    """Regular vs changed AU-PRO@0.3 (mean ± std) and drop per method and k."""
    rows = []
    for (m, k), g in summary.groupby(["method", "k_shot"]):
        r = g.set_index("lighting")
        if "regular" not in r.index or "changed" not in r.index:
            continue
        reg, chg = r.loc["regular"], r.loc["changed"]
        rows.append({"method": m, "k": k, "regular": f"{reg['au_pro_03_mean']:.3f} $\\pm$ {reg['au_pro_03_std']:.3f}",
                     "changed": f"{chg['au_pro_03_mean']:.3f} $\\pm$ {chg['au_pro_03_std']:.3f}",
                     "drop": f"{reg['au_pro_03_mean'] - chg['au_pro_03_mean']:+.3f}"})
    t = pd.DataFrame(rows)
    body = _latex(t, "Ablation: AU-PRO@0.3 on regular vs changed lighting (mean $\\pm$ std over seeds).", "tab:ablation")
    return body.replace(r"$\textbackslash{}pm$", r"$\pm$")


def main() -> None:
    """CLI entry point: merge CSVs and write LaTeX tables."""
    ap = add_config_args(argparse.ArgumentParser(description="tables from result CSVs"))
    args = ap.parse_args()
    root = results_dir(load_config(None, dev=args.dev))
    tables = root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    merged = merge_results(root)
    if merged is None:
        print("[tables] no result CSVs found — nothing to merge")
    else:
        merged.to_csv(root / "main_table.csv", index=False)
        print(f"[tables] wrote {root / 'main_table.csv'} ({len(merged)} rows)")
        (tables / "main.tex").write_text(main_table_tex(merged))
        print(f"[tables] wrote {tables / 'main.tex'}")
    abl = root / "ablation.csv"
    if abl.exists():
        (tables / "ablation.tex").write_text(ablation_tex(pd.read_csv(abl)))
        print(f"[tables] wrote {tables / 'ablation.tex'}")
    else:
        print(f"[tables] {abl} missing: ablation table skipped")
    srv = root / "server_scores.csv"
    if srv.exists():
        (tables / "server.tex").write_text(_latex(pd.read_csv(srv), "MVTec AD 2 evaluation-server scores.", "tab:server"))
        print(f"[tables] wrote {tables / 'server.tex'}")
    else:
        print(f"[tables] {srv} missing: server table skipped")


if __name__ == "__main__":
    main()
