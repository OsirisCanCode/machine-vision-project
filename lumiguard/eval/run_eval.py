"""Generic evaluation runner: method + dataset split -> score maps, metrics per category and lighting.

Usage::

    python -m lumiguard.eval.run_eval --data-config configs/mvtec_ad2.yaml --config configs/ablation/07_full.yaml [--dev] [--k 4] [--seed 0]

For every category: pick k normal training images and the validation normals (``train_val``), fit the
method, score the test split, then compute metrics for ``all`` test images and for every lighting group
(``regular`` / ``changed``) and raw lighting tag. Writes

* ``results/raw/<run>/<category>/<image>.npy`` score maps (if ``eval.save_maps``)
* ``results/runs/<run>.csv`` one row per (category, lighting) (``results/dev/runs`` with ``--dev``)
* one line per row to ``results/LOG.md``

Test images never enter fitting: only ``train`` and ``validation`` normals are passed to ``fit``.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from lumiguard.config import REPO_ROOT, add_config_args, config_from_args, resolve_device, results_dir
from lumiguard.data import build_dataset, few_shot, lighting_group
from lumiguard.eval.metrics import compute_all
from lumiguard.report import append_log
from lumiguard.seed import seed_everything

METRIC_COLS = ["image_auroc", "pixel_auroc", "au_pro_005", "au_pro_03", "f1_max", "pixel_f1_max"]


def categories_for(cfg: dict[str, Any], ds: Any) -> list[str]:
    """Configured categories that exist on disk (all on-disk ones if ``data.categories`` is empty),
    truncated to ``data.categories_limit`` in dev mode."""
    available = ds.categories()
    wanted = cfg["data"].get("categories") or available
    cats = [c for c in wanted if c in available]
    limit = cfg["data"].get("categories_limit")
    return cats[:limit] if limit else cats


def config_label(cfg: dict[str, Any], method_name: str) -> str:
    """Short config description for ``results/LOG.md``: data YAML + method YAML + dev flag + method."""
    parts = [Path(p).name for p in (cfg.get("data_config_path"), cfg.get("config_path")) if p]
    return "+".join(parts) + (" --dev" if cfg.get("dev_mode") else "") + f" [{method_name}] k={cfg['data']['k_shot']} seed={cfg['seed']}"


def metrics_by_lighting(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Metrics for ``all`` items, each lighting group and each raw lighting tag.

    ``items``: dicts with ``label`` int, ``score`` float, ``mask`` (H, W), ``map`` (H, W), ``lighting``.
    A subset is evaluated only if it contains at least one defect image.
    """
    groups: dict[str, list[dict[str, Any]]] = {"all": items}
    for it in items:
        groups.setdefault(lighting_group(it["lighting"]), []).append(it)
        if it["lighting"] and lighting_group(it["lighting"]) == "changed" and it["lighting"] != "changed":
            groups.setdefault(f"tag:{it['lighting']}", []).append(it)
    rows = []
    for name, sub in groups.items():
        if name == "unknown" and len(sub) == len(items):
            continue  # identical to "all"
        labels = np.array([it["label"] for it in sub])
        if labels.sum() == 0:
            continue
        # metrics of a lighting subset use that subset's defect images plus ALL good images of the
        # same subset; if a subset has no good images, the good images of the whole split are added
        if (labels == 0).sum() == 0:
            sub = sub + [it for it in items if it["label"] == 0]
            labels = np.array([it["label"] for it in sub])
        m = compute_all(labels, np.array([it["score"] for it in sub]), np.stack([it["mask"] for it in sub]),
                        np.stack([it["map"] for it in sub]))
        rows.append({"lighting": name, "n_images": len(sub), "n_bad": int(labels.sum()), **m})
    return rows


def evaluate(cfg: dict[str, Any], make_method: Callable[[dict[str, Any]], Any], method_name: str,
             run_name: str | None = None, log: bool = True) -> pd.DataFrame:
    """Run ``make_method(cfg)`` (an object with ``fit(train, val)`` and ``predict(img)``) on every category.

    Returns a DataFrame with columns ``method, category, lighting, k_shot, seed, n_images, n_bad,
    <metrics>, ms_per_image, memory_mb``. Also writes the CSV, score maps and LOG.md lines.
    With the environment variable ``LUMIGUARD_RESUME=1`` (set by the Colab notebook) a run whose
    ``results/runs/<run_name>.csv`` already exists is not repeated: that CSV is read and returned.
    """
    seed = int(cfg["seed"])
    d = cfg["data"]
    run_name = run_name or f"{method_name}_k{d['k_shot']}_s{seed}{'_dev' if cfg.get('dev_mode') else ''}"
    done = results_dir(cfg) / "runs" / f"{run_name}.csv"
    if os.environ.get("LUMIGUARD_RESUME") == "1" and done.exists():
        print(f"[run_eval] {run_name}: already done ({done}), skipped")
        return pd.read_csv(done)
    seed_everything(seed)
    ds = build_dataset(cfg)
    cats = categories_for(cfg, ds)
    if not cats:
        print(f"[run_eval] no categories of {d['dataset']} found under {d.get('root')} — see BLOCKED.md")
        return pd.DataFrame()
    rows = []
    for cat in cats:
        train_recs, val_recs = ds.train_val(cat, d["k_shot"], d["n_val_normals"], seed)
        train = [ds.load(r)["image"] for r in train_recs]
        val = [ds.load(r)["image"] for r in val_recs]
        test_recs = [r for r in ds.records(cat, d["test_split"]) if r.label in (0, 1)]
        if d.get("max_test_images"):
            test_recs = few_shot(test_recs, d["max_test_images"], seed)
        method = make_method(cfg)
        t0 = time.perf_counter()
        method.fit(train, val)
        fit_s = time.perf_counter() - t0
        items, times, stage_times = [], [], []
        raw_dir = REPO_ROOT / cfg["paths"]["raw"] / run_name / cat  # git-ignored
        # progress lines (plain prints stay visible in a Colab "!python" cell; a tqdm bar does not)
        n_test, t_start = len(test_recs), time.perf_counter()
        print(f"[run_eval] {run_name} {cat}: fitted in {fit_s:.1f}s, scoring {n_test} test images", flush=True)
        for i_rec, rec in enumerate(test_recs, 1):
            if i_rec % 25 == 0 or i_rec == n_test:
                print(f"[run_eval] {run_name} {cat}: {i_rec}/{n_test} images "
                      f"({time.perf_counter() - t_start:.0f}s)", flush=True)
            it = ds.load(rec)
            t0 = time.perf_counter()
            pred = method.predict(it["image"])
            times.append(1000 * (time.perf_counter() - t0))
            stage_times.append(pred.get("timings_ms", {}))
            items.append({"label": it["label"], "score": pred["image_score"], "mask": it["mask"],
                          "map": pred["anomaly_map"].astype(np.float32), "lighting": it["lighting"]})
            if cfg["eval"].get("save_maps"):
                raw_dir.mkdir(parents=True, exist_ok=True)
                # good/ and bad/ folders can share file names: prefix the label
                name = f"{'bad' if it['label'] else 'good'}_{Path(rec.path).stem or 'img'}"
                np.save(raw_dir / name, pred["anomaly_map"].astype(np.float16))
        ms = float(np.mean(times)) if times else float("nan")
        stages = {f"t_{k}": float(np.mean([st.get(k, 0.0) for st in stage_times]))
                  for k in sorted({k for st in stage_times for k in st})}
        mem = float(method.memory_mb()) if hasattr(method, "memory_mb") else float("nan")
        for r in metrics_by_lighting(items):
            row = {"method": method_name, "dataset": d["dataset"], "category": cat, "k_shot": d["k_shot"], "seed": seed, **r,
                   "ms_per_image": ms, "memory_mb": mem, "fit_s": fit_s, **stages}
            rows.append(row)
            if log:
                append_log(config_label(cfg, method_name),
                           cat, r["lighting"], r, ms)
        print(f"[run_eval] {method_name} {cat}: " + ", ".join(
            f"{r['lighting']} AU-PRO@0.3={r['au_pro_03']:.3f} imgAUROC={r['image_auroc']:.3f}" for r in rows if r["category"] == cat))
    df = pd.DataFrame(rows)
    out = results_dir(cfg) / "runs" / f"{run_name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[run_eval] wrote {out}")
    return df


def lumiguard_factory(cfg: dict[str, Any]) -> Any:
    """Method factory for the LumiGuard pipeline (all ablation configs go through this), tiled for
    non-square images."""
    from lumiguard.pipeline import LumiGuard
    from lumiguard.tiling import TiledMethod

    return TiledMethod(LumiGuard(cfg, resolve_device(cfg)))


def main() -> None:
    """CLI entry point (see module docstring)."""
    from lumiguard.runtime import require_colab

    require_colab("run_eval")
    ap = add_config_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    ap.add_argument("--k", type=int, default=None, help="override data.k_shot")
    ap.add_argument("--seed", type=int, default=None, help="override seed")
    ap.add_argument("--name", type=str, default=None, help="method name in the CSV (default: config name)")
    args = ap.parse_args()
    over: dict[str, Any] = {}
    if args.k is not None:
        over.setdefault("data", {})["k_shot"] = args.k
    if args.seed is not None:
        over["seed"] = args.seed
    cfg = config_from_args(args, over)
    evaluate(cfg, lumiguard_factory, args.name or cfg.get("name", "lumiguard"))


if __name__ == "__main__":
    main()
