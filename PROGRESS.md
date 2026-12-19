# Progress
Last updated: 2026-12-19 — Current state: code done; first GPU session done (k=4, seed 0); full GPU runs next. **Start at HANDOVER.md.**

## Summary
**Done.** Every task M0.T1–M6.T1 is implemented, tested (`pytest`: 69 passed, 1 skipped — the anomalib
cross-check) and committed. Every script runs end to end in `--dev` mode on the synthetic dataset on a laptop
CPU: baselines (PatchCore, DINO-only), single-branch runs, full LumiGuard, the 9-config ablation, timing, server
export (skeleton), tables, figures, demo self-test and video tracking.

**Not done — needs a human (details in `BLOCKED.md`).** No dataset is on this machine and there is no GPU, so
**there are no real results yet**: `results/baselines.csv`, `results/ablation.csv` and `results/main_table.csv`
do not exist, and the project's claim (higher AU-PRO under changed lighting than PatchCore / DINO-only without a
loss under regular lighting) is **untested**. Everything in `results/dev/` and every `--dev` line in
`results/LOG.md` is a synthetic smoke test. The figures in `results/figures/` were made from synthetic images
and must be regenerated once MVTec AD 2 is available. The MVTec AD 2 export format is unverified.

**Next command for a human** (after putting MVTec AD 2 in `data/mvtec_ad2/` or Drive):

    python -m lumiguard.data.mvtec_ad2 --list

then, in Colab (`notebooks/colab_runner.ipynb`, GPU):

    python scripts/run_baselines.py --data-config configs/mvtec_ad2.yaml --k 1 4 16 --seeds 0 1 2
    python scripts/run_ablation.py --data-config configs/mvtec_ad2.yaml
    python scripts/make_tables.py && python scripts/make_figures.py --all

## Milestones
- [x] M0.T1 Repo skeleton and CLAUDE.md — commit f544bc0, ebc3c8b
- [x] M0.T2 Config and seeding — commit 2799656
- [x] M0.T3 Colab runner — commit a6d96a7
- [x] M0.T4 Dataset loaders — commit c3d04f6
- [x] M1.T1 Metrics — commit 96535fe
- [x] M1.T2 DINO feature extractor — commit 63b09d3
- [x] M1.T3 Memory bank — commit 1c62322
- [x] M1.T4 Baselines and evaluation runner — commit f1d28e2 (dev run on synthetic data OK; full GPU run in BLOCKED.md)
- [x] M2.T1 Homomorphic split and illumination descriptors — commit cd61e68 (figure `results/figures/illum_split.png`, synthetic data until MVTec AD 2 is available)
- [x] M2.T2 Texture branch — commit 43e350b. Time per 1024×1024 image, 32×32 grid, Apple M4 CPU: LBP 84 ms, GLCM 55 ms (vectorised), wavelets 9 ms, total ≈ 144 ms (median of 3)
- [x] M2.T3 Registration (optional stage) — commit af1a2b9
- [x] M2.T4 Single-branch runs — commit 7f741ac (`--dev` runs on synthetic data done; GPU runs in BLOCKED.md)
- [x] M3.T1 Synthetic relighting — commit 16628cb (`results/figures/relight_grid.png`, synthetic image until real data exists)
- [x] M3.T2 Pseudo-defects — commit 18d6159
- [x] M3.T3 Gate model and training — commit 47b3556 (tiny-task test: loss decreases, learned beats fixed; heatmaps `results/figures/gate_*.png`)
- [x] M3.T4 Full pipeline — commit cdf9850 (end-to-end test image AUROC > 0.8 on 4+4 synthetic images; `--dev` run of `07_full` done)
- [x] M4.T1 Post-processing and measurement — commit 6306a6a (`results/figures/overlay_example.png`)
- [x] M4.T2 Ablation runner — commit 197791b (`--dev` produces `results/dev/ablation.csv` and `results/dev/tables/ablation.md`; full runs in BLOCKED.md)
- [x] M4.T3 Benchmark export and extra datasets — commit e6aca10, b6eae76 (exporter SKELETON: official format not available, see BLOCKED.md; merge script `scripts/make_tables.py` works on existing CSVs; dataset configs in `configs/datasets/`)
- [x] M4.T4 Timing and memory — commit f7e9a3b (`results/dev/timing.csv`, CPU/synthetic; GPU timing in BLOCKED.md)
- [x] M5.T1 Gradio demo — commit 05cce1e (`python demo/app.py --selftest` OK; LumiGuard ≈ 124 ms per 448 px image on Apple M4 CPU with dinov2-small, synthetic images)
- [x] M5.T2 Figures and tables — commit 5131041 (image figures from synthetic data until MVTec AD 2 exists; CSV figures/tables skip missing CSVs with a message; dev versions in `results/dev/`)
- [x] M5.T3 Final review and README — commit c2e8738 (review findings below; README commands verified in `--dev` mode)
- [x] M6.T1 Video tracking (extension) — commit bf65dc4 (Farneback flow + constant-velocity Kalman, confirmed after ≥ 3 frames; synthetic moving-defect test)

## Results so far
- **First GPU session (2026-12-18, Colab T4, MVTec AD 2 test_public, k=4, seed 0, DINOv2-base, 448 px).**
  The Colab runtime disconnected before `results/` was copied to Drive, so this session's CSVs and `LOG.md`
  lines are lost; the numbers were copied by hand from the cell output into `HANDOVER.md` §3. AU-PRO@0.3
  changed lighting: sheet_metal PatchCore 0.523, DINO-only 0.695, LumiGuard 0.693; walnuts PatchCore 0.585,
  DINO-only 0.617, LumiGuard 0.693. Regular lighting: sheet_metal 0.529 / 0.709 / 0.709; walnuts 0.628 / 0.673 /
  0.737. One seed only — not yet evidence; rerun with 3 seeds and k∈{1,4,16} (HANDOVER.md step A).
- `results/LOG.md` otherwise holds `--dev` smoke-test lines (synthetic) and the CPU sheet_metal check (see Issues).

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
- **Lighting tag (MVTec AD 2) — verified on real `sheet_metal` files (2026-12-18):** the tag is the text after
  the first `_` of the stem. `test_public` has `regular`, `overexposed`, `underexposed`, `shift_1`, `shift_2`,
  `shift_3` (sheet_metal: 15 bad + 4 good each); train/validation are `regular`; `test_private` is `regular`,
  `test_private_mixed` is `mixed`. Masks are `test_public/ground_truth/bad/<stem>_mask.png` (90/90 present).
  `regular` → regular lighting, every other tag → changed lighting.
- **Image aspect ratio → keep aspect + tiling (2026-12-18).** MVTec AD 2 images are not square (sheet_metal
  4224 × 1056, walnuts 2448 × 2048). The loader now keeps the aspect ratio with the short side = `image_size`
  (`data.keep_aspect: true`), and `lumiguard/tiling.py::TiledMethod` splits each image into the fewest square
  tiles (side = short side, evenly spaced, overlapping if needed), runs the method per tile and averages the
  per-tile maps back into one full-resolution map. Every method (LumiGuard, DINO-only, PatchCore) goes through
  it, so comparisons stay fair. Training tiles keep their source-image id (`LumiGuard.fit(groups=...)`) so
  leave-one-image-out excludes all tiles of an image. Square images are one tile: behaviour unchanged. The demo
  still resizes uploads to a square.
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

- **Pipeline built early (M1.T4).** `run_eval.py` needs a method to evaluate, and the DINO-only baseline is
  exactly the LumiGuard pipeline with `fusion.mode: A_only` and relighting off. `pipeline.py` and the stage
  modules it imports (illumination, texture, register, relight, gate, post-processing) were therefore first
  committed with M1.T4; each later task commit adds that stage's tests, figures and acceptance checks.
- **Ablation configs are dataset-agnostic.** `configs/ablation/*.yaml` hold only method keys; the dataset comes
  from `--data-config` (e.g. `configs/mvtec_ad2.yaml`, `configs/datasets/visa.yaml`, `configs/dev.yaml`).
- **`--dev` outputs go to `results/dev/`** (CSV files); real runs write to `results/`. Dev lines in
  `results/LOG.md` are marked `--dev`.
- **PatchCore** is a minimal re-implementation in `scripts/run_baselines.py` (wide_resnet50_2 layers 2+3,
  3×3 avg-pool, layer-3 upsampled to layer-2 size, 1536-dim, coreset 0.1, 1-NN, Gaussian σ=4), since anomalib
  is optional and not installed. EfficientAD is skipped without anomalib.
- **Leave-one-image-out scoring.** Memory-bank rows remember their source image; gate-training patches (and
  normaliser patches when no validation images exist) are scored without their own source image's patches.
- **Metrics per lighting:** rows `all`, `regular`, `changed` and `tag:<raw tag>`; a subset with no good images
  borrows the good images of the whole split for image-level metrics.

- **GLCM is vectorised** with `np.bincount` over (patch, level_i, level_j) for all pixel pairs whose first
  pixel lies in the patch (symmetric: both orders counted), instead of calling `graycomatrix` per patch.
  Contrast/homogeneity/energy/correlation follow `skimage.feature.graycoprops` definitions; tests check them.

- **Relighting recombination:** since `I = L·R` and `L' = L·F`, the relit image is `I·F` (plus the per-channel
  colour scale); gamma on L enters as the factor `L^(γ−1)`. Pseudo-defects are painted on the image and then
  relit, which is equivalent to painting them on R (relighting multiplies by a smooth field).

- **Gate input** = 7 patch-illumination features + local shift of mean log L (z vs. the same patch position in
  the normal images) + 22 global illumination-shift z-scores = 30 dims. The `rule` fusion uses the local shift.
  The gate standardises its inputs with stats of its training data (stored as buffers).
- **BCE class balance:** `pos_weight = n_neg / n_pos` of the training split; train/val split of gate data is by
  synthetic image, not by patch.

- **Fixed R normalisation range (found in M4.T1):** per-image 1–99 % stretching of R let a dark/bright defect
  change the stretch of the whole image, so every texture feature shifted. `LumiGuard.fit` now computes the
  1–99 % range of raw R (and R_rgb) once over the normal training images and uses it for every image
  (`preprocess.illumination.fixed_r_range: true`; `false` restores per-image stretching).
- **Thresholds on validation normals + their relit copies (found in M4.T1):** with thresholds from
  regular-light validation images only, normal images under changed lighting were flagged almost everywhere
  (99.8 % of pixels). Pixel and image thresholds now use the same held-out set as the score normalisers:
  validation normals plus their synthetic relit copies (still no test data). On the synthetic dev set this gave
  8/8 correct PASS/FAIL decisions.
- **Defect areas** are measured after opening+closing with an elliptical kernel, so sharp corners lose a few pixels.

- **Demo validation split:** with ≥ 4 uploaded normals a quarter is held out for thresholds; with 2–3 images
  thresholds come from leave-one-image-out scores. The threshold slider multiplies the fitted thresholds.

## Review (M5.T3, strict examiner) — found and fixed
1. **Bug — score-map file names collided:** MVTec AD 2 has `good/000_regular.png` and `bad/000_regular.png`;
   `run_eval` saved both maps as `000_regular.npy`. Now prefixed `good_` / `bad_`. *(fixed, pytest green)*
2. **Bug — defects detected over the whole image (found in M4.T1):** per-image R stretching and
   regular-light-only thresholds; see Decisions. *(fixed)*
3. **Dead code:** unused `inherit:` support in `load_config`; `PYTHONHASHSEED` set at run time (no effect on the
   running process); a pointless config copy in `_fit_gate`. *(removed)*
4. **Misleading timing:** `texture_ms` included the illumination features; now `split_ms`, `illum_ms`,
   `texture_ms`, `dino_ms`, `knn_gate_ms`, `post_ms` separately. *(fixed)*
5. **Missing tests:** `report.py` (LOG/BLOCKED writers), `results_dir`, demo helpers, CSV figures. *(added)*
6. **Docstrings:** every public function has type hints and a docstring (checked with an AST scan; only nested
   helpers and `main()` entry points lacked them → added for the entry points).
7. **Leakage check (no issue found):** test images are only passed to `predict`; memory banks, texture
   standardiser/PCA, illumination references and R ranges are fitted on the k training normals; normalisers and
   thresholds on validation normals (+ relit copies); the gate on relit training normals + pseudo-defects; the
   `max_test_images` subsample is seeded and only selects which test images are scored.
8. **Randomness check (no issue found):** all randomness flows from `cfg["seed"]` (`seed_everything`, numpy
   Generators passed down, `torch.manual_seed` in gate training, seeded coreset/subsampling/relighting). The
   VisA/folder train/test splits use a fixed seed 0 on purpose, so the test set does not change with the
   experiment seed.
9. **Known limitations (not fixed, documented):** EfficientAD not integrated (needs anomalib); MVTec AD 2 export
   format unverified; M2AD layout assumed; z-score scale imbalance between branches (Issues).

- **Colab only (user decision, 2026-12-18).** All experiments run only in Google Colab: run_eval, baselines,
  ablation, export, figures and the demo call `lumiguard.runtime.require_colab()` and exit elsewhere
  (`LUMIGUARD_ALLOW_LOCAL=1` overrides, for debugging). This replaces the plan's "demo runs on a laptop CPU": the
  demo runs in Colab with `--share`. `pytest`, the dataset `--list` and `make_tables.py` still run anywhere.
- **Self-contained Colab notebook + Google Drive dataset address (2026-12-19).** `notebooks/colab_runner.ipynb`
  (generated by `scripts/build_colab_notebook.py`) embeds every project file (`configs/`, `lumiguard/`, `scripts/`,
  `demo/`, `tests/`, `pyproject.toml`, `requirements.txt`) directly inside Colab cells so Colab runs completely
  without cloning or importing from GitHub. Datasets are saved in Google Drive (`DRIVE_DATASET_ROOT` /
  `DRIVE_MVTEC_AD2_DIR`), Cell 6 rewrites Colab workspace configs to point directly to those Google Drive paths,
  and `lumiguard/config.py` / `lumiguard/data/mvtec_ad2.py` also respect `LUMIGUARD_DATA_ROOT` and
  `LUMIGUARD_MVTEC_AD2_ROOT`. `tests/test_notebook.py` verifies exact byte-for-byte parity between the repo and
  the notebook.

## Issues
- **Colab disconnect lost results (2026-12-18).** Not fixed in code yet: run notebook cell 9 after every job (see HANDOVER.md §5).
- **Image-score issue from the CPU check did not reproduce on GPU:** at full settings LumiGuard's image AUROC was
  0.918 (sheet_metal) / 0.823 (walnuts) vs DINO-only 0.908 / 0.768 (k=4, seed 0). No change made; recheck with 3 seeds.
- **First real-data check (2026-12-18, sheet_metal, CPU, dev settings: dinov2-small, short side 256, k = 4,
  all 114 test_public images; CSVs in `results/dev/runs/*_sheet_metal_real_dev.csv`). Not final results.**
  AU-PRO@0.3 all / changed: DINO-only 0.441 / 0.438, full LumiGuard 0.468 / 0.467, texture-only 0.299 / 0.286.
  Image AUROC: DINO-only 0.765, LumiGuard 0.508, texture-only 0.465. zA and zB are on similar scales (median
  max|zB|/max|zA| = 1.8), so `fusion.compress: log` is not needed. But the texture branch's maximum is as high on
  good images (≈ 4.0–5.7) as on defective ones (≈ 3.9–6.2): with image score = max of the fused map, texture noise
  sets the image score and image-level detection drops to chance. The learned gate stays near w ≈ 0.56 (val BCE
  1.76 vs fixed 1.84). **To decide before the full GPU ablation:** how to compute the image score (e.g. from zA,
  or a top-k mean instead of the max), or whether the texture branch needs a larger patch / higher resolution on
  sheet_metal. The GPU baselines and the quick ablation (`--only 01 07`) do not depend on this decision.
- **Large dark defects leak into L.** The Gaussian low-pass (σ = W/16) cannot tell a defect larger than its scale
  from a shadow, so part of such a defect goes into L and R shows a halo (see `results/figures/fig1_pipeline.png`).
  Branch A still sees it on the raw image; smaller `sigma_frac` trades this against lighting removal.
- **z-score scale imbalance (synthetic dev data):** texture z-scores on the synthetic defects reach ~10³ while DINO
  z-scores stay < 10, so the fused score follows zB whatever w is (full LumiGuard ≈ texture-only on
  `synthetic_a`). The plan's plain z-score fusion stays the default; `fusion.compress: log` (sign·log1p|z|, rank
  preserving within each branch) was added as an option. Check the zA/zB ranges on MVTec AD 2 first; if one branch
  swamps the other there too, run the ablation with `fusion.compress: log` and record the decision here.
- **Gate on synthetic dev data (observation, not a result):** on `configs/dev.yaml` the learned gate stays near
  w ≈ 0.5 (val BCE 0.371 vs fixed 0.367), because both branches already separate the easy synthetic defects. The
  gate can learn a lighting-dependent weighting (see `tests/test_gate.py`); whether it helps must be measured on
  MVTec AD 2. If it does not, the plan's fallback applies (rule fusion as default, learned gate still reported).
- `anomalib` is not installed locally, so the anomalib AUROC cross-check in `tests/test_metrics.py` is skipped.
