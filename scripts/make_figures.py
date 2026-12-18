"""Figures for the report. Each figure is a flag; ``--all`` makes every figure whose inputs exist.

    python scripts/make_figures.py --illum      # I / L / R for one normal image per lighting condition
    python scripts/make_figures.py --relight    # 1 original + 12 relit copies
    python scripts/make_figures.py --gate       # gate heatmaps from full LumiGuard's gate training
    python scripts/make_figures.py --overlay    # defect overlay with measurements and PASS/FAIL
    python scripts/make_figures.py --pipeline   # (1) intermediates I, L, R, zA, zB, gate, final map
    python scripts/make_figures.py --qualitative  # (2) rows = lighting, cols = input, PatchCore, DINO-only, LumiGuard, GT
    python scripts/make_figures.py --bars       # (3) AU-PRO regular vs changed per method (from CSVs)
    python scripts/make_figures.py --kshot      # (4) AU-PRO vs k-shot (from results/ablation.csv)

Image figures use the dataset of ``--data-config`` (default MVTec AD 2) and fall back to the synthetic
dataset with a message when it is not on disk. CSV figures are skipped with a message when the CSV is
missing. Output: ``results/figures/*.png`` (``results/dev/figures`` with ``--dev``).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lumiguard.config import REPO_ROOT, add_config_args, config_from_args, deep_merge, load_config, results_dir  # noqa: E402
from lumiguard.data import build_dataset, lighting_group  # noqa: E402
from lumiguard.preprocess.illumination import split_from_config  # noqa: E402
from lumiguard.preprocess.relight import make_relit_set  # noqa: E402
from lumiguard.tiling import TiledMethod  # noqa: E402


def dataset_or_synthetic(cfg: dict[str, Any]) -> tuple[Any, dict[str, Any], str]:
    """The configured dataset with its first category, or the synthetic dataset if nothing is on disk."""
    ds = build_dataset(cfg)
    cats = ds.categories()
    wanted = [c for c in (cfg["data"].get("categories") or cats) if c in cats]
    if wanted:
        return ds, cfg, wanted[0]
    print(f"[figures] {cfg['data']['dataset']} not found under {cfg['data'].get('root')}: using the synthetic dataset")
    syn = load_config(data_path=REPO_ROOT / "configs/dev.yaml", dev=cfg.get("dev_mode", False))
    ds = build_dataset(syn)
    return ds, syn, ds.categories()[0]


def _save(fig: plt.Figure, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / name
    fig.savefig(p, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"[figures] wrote {p}")
    return p


def fig_illum(cfg: dict[str, Any], out_dir: Path) -> Path:
    """I / L / R for one normal image under each available lighting condition."""
    ds, cfg, cat = dataset_or_synthetic(cfg)
    split = cfg["data"]["test_split"]
    per_light: dict[str, Any] = {}
    for r in ds.records(cat, "train")[:1] + ds.records(cat, split):
        if r.label == 0 and (r.lighting or "-") not in per_light:
            per_light[r.lighting or "-"] = r
    rows = list(per_light.items())
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.5, 2.5 * len(rows)), squeeze=False)
    for i, (light, rec) in enumerate(rows):
        img = ds.load(rec)["image"]
        L, R = split_from_config(img, cfg)
        for j, (im, title) in enumerate([(img, "I"), (L, "L (illumination)"), (R, "R (reflectance)")]):
            axes[i, j].imshow(im, cmap=None if im.ndim == 3 else "gray")
            axes[i, j].set_title(f"{title} — {light}" if j == 0 else title, fontsize=8)
            axes[i, j].axis("off")
    fig.suptitle(f"Homomorphic split ({cat})", fontsize=10)
    return _save(fig, out_dir, "illum_split.png")


def fig_relight(cfg: dict[str, Any], out_dir: Path) -> Path:
    """1 original normal image + 12 relit copies."""
    ds, cfg, cat = dataset_or_synthetic(cfg)
    img = ds.load(ds.records(cat, "train")[0])["image"]
    relit = make_relit_set([img], 12, seed=cfg["seed"], cfg=cfg)
    fig, axes = plt.subplots(2, 7, figsize=(14, 4.4))
    for ax, im, t in zip(axes.ravel(), [img] + relit, ["original"] + [f"relit {i + 1}" for i in range(12)]):
        ax.imshow(im)
        ax.set_title(t, fontsize=8)
        ax.axis("off")
    axes.ravel()[-1].axis("off")
    return _save(fig, out_dir, "relight_grid.png")


def _fit_method(cfg: dict[str, Any], ds: Any, cat: str) -> Any:
    """Fit LumiGuard with ``cfg`` on the few-shot training and validation normals of ``cat``."""
    from lumiguard.pipeline import LumiGuard

    train, val = ds.train_val(cat, cfg["data"]["k_shot"], cfg["data"]["n_val_normals"], cfg["seed"])
    return TiledMethod(LumiGuard(cfg)).fit([ds.load(r)["image"] for r in train], [ds.load(r)["image"] for r in val])


def _method_keys(path: str) -> dict[str, Any]:
    """Keys of an ablation YAML (method settings only)."""
    import yaml

    with open(REPO_ROOT / path) as f:
        return yaml.safe_load(f)


def _test_examples(ds: Any, cfg: dict[str, Any], cat: str) -> list[tuple[str, dict[str, Any]]]:
    """One defect image per lighting tag (regular first)."""
    seen: dict[str, Any] = {}
    for r in ds.records(cat, cfg["data"]["test_split"]):
        if r.label == 1 and (r.lighting or "-") not in seen:
            seen[r.lighting or "-"] = r
    keys = sorted(seen, key=lambda k: (lighting_group(k if k != "-" else None) != "regular", k))
    return [(k, ds.load(seen[k])) for k in keys]


def fig_gate(cfg: dict[str, Any], out_dir: Path) -> None:
    """Gate heatmaps (``gate_*.png``) for relit normals and pseudo-defects from full LumiGuard's gate training."""
    from lumiguard.pipeline import LumiGuard

    ds, cfg, cat = dataset_or_synthetic(cfg)
    cfg = deep_merge(cfg, _method_keys("configs/ablation/07_full.yaml"))
    train, val = ds.train_val(cat, cfg["data"]["k_shot"], cfg["data"]["n_val_normals"], cfg["seed"])
    m = TiledMethod(LumiGuard(cfg)).fit([ds.load(r)["image"] for r in train], [ds.load(r)["image"] for r in val],
                                        figure_dir=out_dir)
    print(f"[figures] wrote {out_dir}/gate_*.png (gate val BCE {m.gate_info['val_bce']:.4f} vs fixed "
          f"{m.gate_info['val_bce_fixed']:.4f})")


def fig_overlay(cfg: dict[str, Any], out_dir: Path) -> Path:
    """Defect overlay (heatmap, contours, labels, PASS/FAIL) for one defect image, full LumiGuard."""
    from lumiguard.postprocess.measure import draw_overlay

    ds, cfg, cat = dataset_or_synthetic(cfg)
    cfg = deep_merge(cfg, _method_keys("configs/ablation/07_full.yaml"))
    model = _fit_method(cfg, ds, cat)
    light, item = _test_examples(ds, cfg, cat)[0]
    p = model.predict(item["image"])
    over = draw_overlay(item["image"], p["anomaly_map"], p["defects"], vmin=model.pixel_threshold * 0.5)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(over)
    ax.set_title(f"{p['decision']} — {len(p['defects'])} defect(s) — {cat}/{light}", fontsize=8)
    ax.axis("off")
    return _save(fig, out_dir, "overlay_example.png")


def fig_pipeline(cfg: dict[str, Any], out_dir: Path) -> Path:
    """(1) Pipeline intermediates for one defect example: I, L, R, zA, zB, gate, final map."""
    ds, cfg, cat = dataset_or_synthetic(cfg)
    cfg = deep_merge(cfg, _method_keys("configs/ablation/07_full.yaml"))
    model = _fit_method(cfg, ds, cat)
    light, item = _test_examples(ds, cfg, cat)[-1]
    p = model.predict(item["image"])
    panels = [(item["image"], "I", None), (p["L"], "L", "gray"), (p["R"], "R", "gray"), (p["zA"], "zA (DINO)", "jet"),
              (p["zB"], "zB (texture)", "jet"), (p["gate_map"], "gate w", "viridis"), (p["anomaly_map"], "final map", "jet"),
              (item["mask"], "ground truth", "gray")]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.2 * len(panels), 2.6))
    for ax, (im, t, cm) in zip(axes, panels):
        ax.imshow(im, cmap=cm, vmin=0 if t == "gate w" else None, vmax=1 if t == "gate w" else None)
        ax.set_title(t, fontsize=8)
        ax.axis("off")
    fig.suptitle(f"LumiGuard intermediates ({cat}, lighting: {light})", fontsize=9)
    return _save(fig, out_dir, "fig1_pipeline.png")


def fig_qualitative(cfg: dict[str, Any], out_dir: Path) -> Path:
    """(2) Rows = lighting conditions; cols = input, PatchCore, DINO-only, LumiGuard, ground truth."""
    import importlib.util

    ds, cfg, cat = dataset_or_synthetic(cfg)
    spec = importlib.util.spec_from_file_location("run_baselines", REPO_ROOT / "scripts/run_baselines.py")
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    train, val = ds.train_val(cat, cfg["data"]["k_shot"], cfg["data"]["n_val_normals"], cfg["seed"])
    tr = [ds.load(r)["image"] for r in train]
    va = [ds.load(r)["image"] for r in val]
    from lumiguard.pipeline import LumiGuard

    device = "cpu" if cfg.get("dev_mode") else rb.resolve_device(cfg)
    methods = {"PatchCore": TiledMethod(rb.PatchCore(cfg, device)).fit(tr, va),
               "DINO-only": TiledMethod(LumiGuard(deep_merge(cfg, _method_keys("configs/ablation/01_dino_only.yaml")))).fit(tr, va),
               "LumiGuard": TiledMethod(LumiGuard(deep_merge(cfg, _method_keys("configs/ablation/07_full.yaml")))).fit(tr, va)}
    examples = _test_examples(ds, cfg, cat)
    fig, axes = plt.subplots(len(examples), 5, figsize=(11, 2.3 * len(examples)), squeeze=False)
    for i, (light, item) in enumerate(examples):
        cols = [(item["image"], "input", None)]
        for name, m in methods.items():
            cols.append((m.predict(item["image"])["anomaly_map"], name, "jet"))
        cols.append((item["mask"], "ground truth", "gray"))
        for j, (im, t, cm) in enumerate(cols):
            axes[i, j].imshow(im, cmap=cm)
            axes[i, j].set_title(t if i == 0 else "", fontsize=8)
            axes[i, j].axis("off")
        axes[i, 0].text(-5, im.shape[0] / 2, light, rotation=90, va="center", ha="right", fontsize=8)
    return _save(fig, out_dir, "fig2_qualitative.png")


def _load_csvs(res: Path) -> pd.DataFrame | None:
    frames = []
    for name in ["baselines.csv", "ablation_runs.csv"]:
        p = res / name
        if p.exists():
            frames.append(pd.read_csv(p))
        else:
            print(f"[figures] {p} missing: skipped in bar chart")
    return pd.concat(frames, ignore_index=True) if frames else None


def fig_bars(cfg: dict[str, Any], out_dir: Path) -> Path | None:
    """(3) AU-PRO@0.3 on regular vs changed lighting per method (mean over categories/seeds)."""
    df = _load_csvs(results_dir(cfg))
    if df is None:
        print("[figures] no CSVs for the bar chart — skipped")
        return None
    sub = df[df["lighting"].isin(["regular", "changed"])]
    if sub.empty:
        print("[figures] no regular/changed rows — skipped")
        return None
    k = int(sub["k_shot"].mode().iloc[0])
    piv = sub[sub["k_shot"] == k].groupby(["method", "lighting"])["au_pro_03"].mean().unstack()
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * len(piv), 3.2))
    x = np.arange(len(piv))
    for i, light in enumerate(["regular", "changed"]):
        if light in piv:
            ax.bar(x + (i - 0.5) * 0.38, piv[light].values, 0.38, label=light, color=["#4C78A8", "#E45756"][i])
    ax.set_xticks(x, piv.index, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("AU-PRO (FPR ≤ 0.3)")
    ax.set_ylim(0, 1)
    ax.set_title(f"Regular vs changed lighting (k = {k})", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out_dir, "fig3_regular_vs_changed.png")


def fig_kshot(cfg: dict[str, Any], out_dir: Path) -> Path | None:
    """(4) AU-PRO@0.3 (changed lighting) vs number of normal images k, per method."""
    p = results_dir(cfg) / "ablation_runs.csv"
    if not p.exists():
        print(f"[figures] {p} missing: k-shot plot skipped")
        return None
    df = pd.read_csv(p)
    df = df[df["lighting"] == "changed"] if (df["lighting"] == "changed").any() else df[df["lighting"] == "all"]
    piv = df.groupby(["method", "k_shot"])["au_pro_03"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for m, g in piv.groupby("method"):
        ax.errorbar(g["k_shot"], g["mean"], yerr=g["std"].fillna(0), marker="o", ms=3, capsize=2, label=m, lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("k normal images")
    ax.set_ylabel("AU-PRO (FPR ≤ 0.3)")
    ax.legend(fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out_dir, "fig4_kshot.png")


def main() -> None:
    """CLI entry point: make the figures named by the flags."""
    from lumiguard.runtime import require_colab

    require_colab("make_figures")
    ap = add_config_args(argparse.ArgumentParser(description="report figures"))
    for flag in ["illum", "relight", "gate", "overlay", "pipeline", "qualitative", "bars", "kshot", "all"]:
        ap.add_argument(f"--{flag}", action="store_true")
    args = ap.parse_args()
    cfg = config_from_args(args)
    out_dir = results_dir(cfg) / "figures"
    jobs = {"illum": fig_illum, "relight": fig_relight, "gate": fig_gate, "overlay": fig_overlay, "pipeline": fig_pipeline, "qualitative": fig_qualitative,
            "bars": fig_bars, "kshot": fig_kshot}
    chosen = [k for k in jobs if getattr(args, k) or args.all]
    if not chosen:
        ap.print_help()
        return
    for k in chosen:
        try:
            jobs[k](cfg, out_dir)
        except Exception as err:  # keep making the other figures
            print(f"[figures] {k} failed: {type(err).__name__}: {err}")


if __name__ == "__main__":
    main()
