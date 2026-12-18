# Progress
Last updated: 2026-12-18 — Current milestone: M2

## Milestones
- [x] M0.T1 Repo skeleton and CLAUDE.md — commit (see git log `M0.T1`)
- [x] M0.T2 Config and seeding — commit `M0.T2`
- [x] M0.T3 Colab runner — commit `M0.T3`
- [x] M0.T4 Dataset loaders — commit `M0.T4`
- [x] M1.T1 Metrics — commit `M1.T1`
- [x] M1.T2 DINO feature extractor — commit `M1.T2`
- [x] M1.T3 Memory bank — commit `M1.T3`
- [ ] M1.T4 Baselines and evaluation runner
- [ ] M2.T1 Homomorphic split and illumination descriptors
- [ ] M2.T2 Texture branch
- [ ] M2.T3 Registration (optional stage)
- [ ] M2.T4 Single-branch runs
- [ ] M3.T1 Synthetic relighting
- [ ] M3.T2 Pseudo-defects
- [ ] M3.T3 Gate model and training
- [ ] M3.T4 Full pipeline
- [ ] M4.T1 Post-processing and measurement
- [ ] M4.T2 Ablation runner
- [ ] M4.T3 Benchmark export and extra datasets
- [ ] M4.T4 Timing and memory
- [ ] M5.T1 Gradio demo
- [ ] M5.T2 Figures and tables
- [ ] M5.T3 Final review and README
- [ ] M6.T1 Video tracking (extension)

## Results so far
(none yet — no real dataset is available locally; see BLOCKED.md)

## Decisions
- **Repository root = `lumiguard/` of the plan layout.** The git repo `machine-vision-project` already existed,
  so the project files live at its root and the Python package is `lumiguard/` inside it.
- **Environment:** Python 3.11 venv created with `uv` in `.venv/` (the system Python is 3.13).
  Versions in `requirements.txt` are the ones tested locally; install verified in a fresh venv.
- **faiss on macOS:** `faiss-cpu` and `torch` ship two OpenMP runtimes that segfault together on macOS.
  `memory/bank.py` therefore uses faiss only on Linux (Colab) or when `LUMIGUARD_FAISS=1`; otherwise it uses
  the chunked `torch.cdist` fallback from the plan. The cdist matmul path has ~1e-3 absolute error near 0.
- **Extra modules not in the layout:** `lumiguard/report.py` (writes `results/LOG.md` and `BLOCKED.md`) and
  `lumiguard/data/synthetic.py` (procedural dataset with defects and lighting changes, used by tests and by
  `configs/dev.yaml` so `--dev` runs work without any downloaded data).
- **Lighting tag (MVTec AD 2):** parsed from the file stem as the text after the first `_`
  (`000_overexposed` → `overexposed`). No real files were available to confirm the naming;
  `python -m lumiguard.data.mvtec_ad2 --list` must be checked once data is present. `regular` → regular
  lighting, every other tag → changed lighting (`lighting_group`). `test_private_mixed` is tagged `mixed`.
- **Validation normals:** datasets without a validation split (MVTec AD, VisA, M2AD) hold out normals from
  `train` that are disjoint from the k few-shot images.
- **M2AD layout is assumed** (official protocol files not available locally); see `lumiguard/data/m2ad.py`.
- **`homomorphic_split`** returns `(L, R)` and, with `return_rgb=True`, `(L, R, R_rgb)`. Channel `lab`
  (default, as in the plan) or `gray`. The FFT variant mirror-pads the log image before filtering (no
  wrap-around), uses the low-pass part as log L and `gH × high-pass` as log R.
- **Illumination descriptor** has 22 entries (2 + 16 + 2 + 2). **Patch illumination** uses `cos_sin`
  (7 features: mean/std log L, saturated, crushed, gradient magnitude, cos, sin).
- **AU-PRO** is computed exactly by sorting all pixel scores once (each region pixel contributes
  1/(|region|·n_regions) to PRO, each normal pixel 1/n_normal to FPR), interpolated at the FPR limit and
  divided by it.

## Issues
- `anomalib` is not installed locally, so the anomalib AUROC cross-check in `tests/test_metrics.py` is skipped.
