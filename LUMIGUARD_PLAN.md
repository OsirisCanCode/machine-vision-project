# LUMIGUARD_PLAN.md — Build plan for Claude Code

> **For Claude Code.** This file is the complete specification and work plan for the LumiGuard project.
> Work through it milestone by milestone, on your own, following **Section 1: How to work**.
> Keep `PROGRESS.md` up to date so the team can see where you are at any time.

---

## 0. Project in one paragraph

**LumiGuard** is a few-shot industrial defect (anomaly) detector that keeps working when the lighting changes.
It stores patch features of a few *normal* images in a memory bank and flags test patches that are far from all of them.
Each image is split by **homomorphic filtering** into illumination **L** and reflectance **R**.
Two feature branches score every patch: **Branch A** = frozen DINOv2/DINOv3 patch features; **Branch B** = illumination-invariant texture features (LBP, GLCM, Haar wavelet energy) computed on R.
A small **illumination-aware gate** (MLP) looks at how much the lighting of each patch differs from the normal set and outputs a weight `w`; the fused score is `s = w·zA + (1 − w)·zB`.
The memory bank is enriched with **synthetic relighting** of the normal images, and the gate is trained only on relit normals and synthetic pseudo-defects (no real defect labels).
Classical post-processing (thresholding, morphology, connected components) turns the score map into defect counts, sizes and PASS/FAIL.

Course: BCSE417L Machine Vision, VIT Vellore. Team: Ronit Mexson (24BAI0036), Mit Kumar Raju Panchal (24BAI0279).

**The one claim the project must test:** LumiGuard raises pixel AU-PRO on *changed-lighting* test images (MVTec AD 2 `test_private_mixed` / lighting-shift images in `test_public`) compared with PatchCore and a DINO-only baseline, **without** lowering it on regular lighting.

---

## 1. How to work (read first, follow always)

1. **Work in milestone order** (Section 6). Inside a milestone, do tasks in order. Before each task, write a short plan in your head, then implement, then test.
2. **Every task ends with:** code written → `pytest` passing → acceptance criteria checked → `PROGRESS.md` updated → `git commit` with a clear message (e.g. `M2.T1: homomorphic split + tests`). Push if a remote is configured.
3. **Tests use synthetic data** (small numpy images generated in the test), run on CPU, and finish in under 10 s each. Never require the real datasets or a GPU for `pytest`.
4. **Dev mode:** every script accepts `--dev`, which uses 2 categories, 4 normal images, 256 px images, `facebook/dinov2-small`, and CPU. Use it to smoke-test real-data scripts if data exists locally.
5. **Never invent or estimate results.** Numbers only come from scripts, written to `results/`. If a result needs a GPU run you cannot do, prepare the script and notebook, mark the step blocked, and continue.
6. **Human-only steps** (dataset downloads, licence acceptance, GPU runs in Colab, server submissions, taking photos, patent work): do **not** stop the whole plan. Append the item to `BLOCKED.md` with exact instructions for the human (what to do, where, which command to run afterwards), then move on to the next task that is not blocked.
7. **No data leakage, ever:** test images never go into a memory bank, gate training, normalisation statistics or threshold selection. Thresholds come from normal *validation* images only.
8. **When something fails 3 times**, write what you tried in `PROGRESS.md` under "Issues", choose the simplest working fallback from Section 9, and continue.
9. **Do not change this plan file.** Record deviations and decisions in `PROGRESS.md` under "Decisions".
10. Keep code simple and readable: the students must explain every function at their review.

### PROGRESS.md format

```markdown
# Progress
Last updated: <date> — Current milestone: M<k>

## Milestones
- [x] M0.T1 Repo skeleton and CLAUDE.md — commit abc123
- [ ] M0.T2 ...

## Results so far
(one line per run, copied from results/LOG.md)

## Decisions
## Issues
```

---

## 2. Rules to copy into CLAUDE.md (task M0.T1)

- Python 3.11. Libraries: `torch`, `torchvision`, `transformers>=4.56`, `opencv-python`, `scikit-image`, `PyWavelets`, `numpy`, `scipy`, `scikit-learn`, `faiss-cpu`, `pyyaml`, `tqdm`, `matplotlib`, `pandas`, `pytest`, `gradio`. `anomalib` is used **only** in `scripts/run_baselines.py` (optional import).
- Follow the folder layout in Section 4 exactly.
- Every public function has type hints and a docstring stating input/output shapes and dtypes.
- Images inside the pipeline: `float32` RGB in `[0,1]`, shape `(H, W, 3)`. Masks: `uint8` `{0,1}`, shape `(H, W)`. Patch grids: `(h, w, C)`.
- All randomness seeded from the config (`numpy`, `torch`, `random`).
- Every module gets `pytest` tests on synthetic images (CPU, < 10 s).
- Never put test images in a memory bank; never tune on test data.
- Never invent results. After every evaluation run, append one line to `results/LOG.md`: `date | config | git commit | category | lighting | image_auroc | pixel_auroc | au_pro_005 | au_pro_03 | f1_max | ms_per_image`.
- Commit after every task.

---

## 3. Technical specification

### 3.1 Stage 1 — Acquisition and rectification (`preprocess/register.py`)
- `register(img, ref, cfg) -> (warped, H, n_inliers)`: ORB keypoints (or Harris corners + ORB descriptors), BFMatcher + Lowe ratio test 0.75, `cv2.findHomography(..., cv2.RANSAC, 3.0)`, `cv2.warpPerspective(..., flags=cv2.INTER_LINEAR)` (bilinear).
- Fallback to identity if fewer than 15 inliers.
- `orient(img)`: optional orientation fix with Hough lines or `cv2.minAreaRect` for rectangular parts.
- Controlled by `preprocess.register: false` by default (MVTec AD 2 is roughly aligned; bulk categories cannot be registered).

### 3.2 Stage 2 — Illumination estimation (`preprocess/illumination.py`)
Model: `I = L · R` → `log I = log L + log R`.
- `homomorphic_split(img, sigma_frac=1/16, method="gaussian"|"fft", eps=1e-4) -> (L, R)`: work on Lab L channel scaled to `[0,1]` (or grayscale); `logI = log(I + eps)`; Gaussian: `logL = GaussianBlur(logI, sigma = sigma_frac * width)`; FFT: high-emphasis filter `H(u,v) = (gH − gL)(1 − exp(−c·D²/D0²)) + gL` applied to `logI`, with `gH, gL, c, D0` from config. `L = exp(logL)`, `R = exp(logI − logL)`, then normalise R to `[0,1]` robustly (1st–99th percentile). Also return a colour reflectance `R_rgb = img / L[...,None]` clipped and normalised, for Branch A ablation.
- `illumination_descriptor(L) -> np.ndarray (≈24,)`: mean and std of `log L`; 4×4 grid of block means of `log L` (16); dominant gradient direction of L as `(cos θ, sin θ)` from mean Sobel gradients; fraction of saturated pixels (`I > 250/255`) and crushed pixels (`I < 5/255`).
- `patch_illumination(L, I, grid=(h,w)) -> (h,w,6)`: per patch local mean of log L, local std of log L, local saturation fraction, local crushed fraction, local gradient magnitude and direction of L (use cos only, or cos+sin → 7 features; document the choice).
- `illumination_shift(desc, ref_mean, ref_std) -> z-scores`.

### 3.3 Stage 3 — Branch A, foundation-model features (`features/dino.py`)
- Hugging Face `AutoModel` / `AutoImageProcessor`. Default `facebook/dinov2-base` (patch 14, input 448 → 32×32 grid). Optional `facebook/dinov3-vits16-pretrain-lvd1689m` or ViT-B/16 (patch 16, input 512 → 32×32). DINOv3 weights are gated on Hugging Face: if loading fails with an auth error, fall back to DINOv2 and add a `BLOCKED.md` entry ("accept DINOv3 licence and run `huggingface-cli login`").
- `extract(images, layers=[8, 11]) -> (N, h, w, C)`: use `output_hidden_states=True`, drop CLS and any register tokens (read `config.num_register_tokens` if present), reshape to the patch grid, average or concatenate the chosen layers (config), L2-normalise per patch. fp16 on GPU, fp32 on CPU. Batch size from config.
- Option `input: raw | reflectance` (ablation).

### 3.4 Stage 4 — Branch B, texture features (`features/texture.py`)
Computed on grayscale R, on the **same** `(h, w)` patch grid as Branch A (patch = image size / grid).
- LBP: `skimage.feature.local_binary_pattern(method="uniform")` at `(P=8,R=1)` → 10-bin histogram and `(P=16,R=2)` → 18-bin histogram per patch (normalised).
- GLCM: R quantised to 16 levels; `graycomatrix(distances=[1,2], angles=[0, π/4, π/2, 3π/4], symmetric=True, normed=True)`; `graycoprops` contrast, homogeneity, energy, correlation, averaged over angles → 8 values. Slowest step: vectorise or use `joblib`; cache per image to `.npy`.
- Haar wavelet: `pywt.wavedec2(R, "haar", level=2)`; per patch, mean energy of LH, HL, HH at levels 1 and 2 → 6 values (map sub-band coordinates to the patch grid).
- Each group can be switched off in config. `TextureStandardiser`: fit mean/std on normal patches; optional PCA to 32 dims fitted on normal patches.

### 3.5 Stage 5 — Synthetic relighting (`preprocess/relight.py`)
- `relight(img, rng, cfg) -> img'`: split with `homomorphic_split`, keep R (colour), build `L' = L · F`, recombine, clip to `[0,1]`.
- `F` is a random product of: gamma `[0.5, 2.0]`, gain `[0.4, 2.5]`, low-order 2D polynomial field in log domain (degree 2, amplitude from config), linear ramp in a random direction (side light), Gaussian bright blob, colour-temperature shift (per-channel scale, e.g. R×[0.85,1.15], B×[0.85,1.15]), 0–3 soft specular spots. All ranges in config.
- `make_relit_set(images, n_copies=8..16, seed)`.

### 3.6 Stage 6 — Memory bank and scoring (`memory/bank.py`)
- `MemoryBank.fit(features (N,C))` with greedy k-center coreset (ratio from config, default 0.1; random projection to 128 dims for the selection, as in PatchCore).
- `score(query (M,C), k=1..3) -> (M,)` mean distance to the k nearest neighbours. Use `faiss.IndexFlatL2` if available, else `torch.cdist` in chunks (keep GPU memory < 8 GB).
- `save/load` to `.pt`.
- `ScoreNormaliser`: mean/std of scores on held-out normal patches (leave-one-image-out or a held-out split of the normal images); returns z-scores.
- Two banks: A (DINO) and B (texture), each fitted on original + relit normal images.

### 3.7 Stage 7 — Illumination-aware gate (`gate/`)
- `pseudo_defects.py`: CutPaste (random patch copied elsewhere, optional rotation), Perlin-noise blob blended with a texture from another image (DRAEM-style), thin random scratches, small dark/bright spots. Applied to R **before** relighting, so pseudo-defects appear under any lighting. Returns `(image, mask)`.
- `model.py`: `Gate(in_dim≈16..30, hidden=32)`: Linear → ReLU → Linear → sigmoid → `w ∈ [0,1]` per patch. Input = `patch_illumination` features concatenated with the global `illumination_shift` broadcast to every patch.
- Fused score: `s = w·zA + (1−w)·zB`.
- `train.py`: data from the k normal training images only. Label 0 = patches of relit normal images; label 1 = patches whose pseudo-defect mask overlap > 50%. Loss: BCE on `sigmoid(a·s + b)` with learnable scalars `a, b`. Adam lr 1e-3, ≤ 20 epochs, early stopping on a held-out set of relit normals + pseudo-defects. DINO and memory banks stay frozen.
- Baseline fusions for ablation: `fixed` (w = 0.5) and `rule` (`w = sigmoid(−α·|shift|)`, α from config).
- Save gate heatmaps for a few images to `results/figures/gate_*.png`.

### 3.8 Stage 8 — Post-processing and measurement (`postprocess/`)
- `maps.py`: bilinear upsample score map to image size; Gaussian smoothing σ = 4; threshold = 99th percentile of normal-validation pixel scores (also `otsu` and `adaptive` options); `cv2.morphologyEx` opening then closing with an elliptical kernel (size from config).
- `measure.py`: `cv2.connectedComponentsWithStats` → list of defects `{id, area_px, area_mm2 (if mm_per_px set), bbox, centroid, max_score}`; image score = max of smoothed map; PASS/FAIL vs a threshold chosen on normal validation images.
- `draw_overlay(img, score_map, defects)` → heatmap, contours and labels.

### 3.9 Stage 9 (extension, only if time remains) — video tracking (`video/track.py`)
Farneback optical flow (`cv2.calcOpticalFlowFarneback`), constant-velocity `cv2.KalmanFilter` per defect, confirm a defect only if it persists ≥ 3 frames.

---

## 4. Repository layout

```text
lumiguard/
  CLAUDE.md
  LUMIGUARD_PLAN.md        # this file (do not edit)
  PROGRESS.md
  BLOCKED.md
  README.md
  requirements.txt
  .gitignore               # data/, results/raw/, *.pt, *.npy caches, .venv/
  configs/
    base.yaml
    mvtec_ad2.yaml
    dev.yaml
    ablation/*.yaml
  docs/
    proposal.md            # optional: the original proposal
  lumiguard/
    __init__.py
    config.py
    seed.py
    data/        mvtec_ad2.py  m2ad.py  mvtec_ad.py  visa.py  folder.py  base.py
    preprocess/  register.py  illumination.py  relight.py
    features/    dino.py  texture.py
    memory/      bank.py
    gate/        model.py  pseudo_defects.py  train.py
    postprocess/ maps.py  measure.py
    eval/        metrics.py  run_eval.py
    video/       track.py        # extension only
    pipeline.py
  scripts/
    run_baselines.py
    run_ablation.py
    export_mvtec_ad2.py
    make_figures.py
    make_tables.py
  notebooks/
    colab_runner.ipynb
  demo/
    app.py
  tests/
  results/
    LOG.md
    figures/
    tables/
```

---

## 5. Datasets

| Dataset | Use | Where it should live | Notes |
| --- | --- | --- | --- |
| MVTec AD 2 | Main benchmark | `data/mvtec_ad2/<category>/` | Per category: `train/` (good), `validation/` (good), `test_public/` (good + bad, masks, all lighting conditions), `test_private/` (regular lighting, no masks), `test_private_mixed/` (changed lighting, no masks). Private ground truth only via the official evaluation server. **List the real folders on disk and adapt the loader; do not guess.** |
| M2AD (Invariant protocol) | Illumination + view robustness | `data/m2ad/` | 10 categories, 12 views × 10 illumination settings. Follow the official protocol files/code. |
| MVTec AD, VisA | No loss under normal lighting | `data/mvtec_ad/`, `data/visa/` | Standard splits. |
| Own phone dataset | Demo + real-world check | `data/own/<product>/{good,defect,masks}/` | Taken by the team under 4–5 lamps. |

If a dataset folder is missing: write the loader against the documented structure plus a fake-tree test, add a `BLOCKED.md` entry telling the human where to download it and where to put it, and continue.

---

## 6. Milestones and tasks

Each task lists **Build** and **Done when** (acceptance criteria). Tick it in `PROGRESS.md` only when every criterion holds.

### M0 — Foundation

**M0.T1 Repo skeleton and rules**
- Build: folder layout (Section 4) with `__init__.py` files; `CLAUDE.md` from Section 2; `requirements.txt` with pinned versions; `.gitignore`; empty `PROGRESS.md`, `BLOCKED.md`, `results/LOG.md`; `README.md` stub. `git init` if needed.
- Done when: `pip install -r requirements.txt` works in a fresh venv; `pytest` runs (an import smoke test passes).

**M0.T2 Config and seeding**
- Build: `configs/base.yaml` holding every hyperparameter (image size, backbone, layers, k, coreset ratio, relight copies and ranges, texture groups, gate settings, fusion mode, threshold method, seed, paths, `dev` overrides). `lumiguard/config.py` loads base + override YAML (deep merge) into a dataclass/dict, CLI `--config` and `--dev`. `lumiguard/seed.py`.
- Done when: test that an override changes only the given keys; same seed → same random numbers.

**M0.T3 Colab runner**
- Build: `notebooks/colab_runner.ipynb`: print GPU info; mount Google Drive; clone the repo (URL as a variable at the top); `pip install -r requirements.txt`; symlink `/content/drive/MyDrive/datasets` → `data/`; cells to run any script with a chosen config; copy `results/` back to Drive.
- Done when: the notebook is valid JSON and every cell has a markdown explanation. Add a `BLOCKED.md` entry: "push the repo to GitHub and set the repo URL in the notebook".

**M0.T4 Dataset loaders**
- Build: `data/base.py` (common item dict: `image, mask, label, category, split, lighting, path`), `mvtec_ad2.py`, `m2ad.py`, `mvtec_ad.py`, `visa.py`, `folder.py`. `few_shot(k, seed)` sampler for training images. Parse the lighting condition from file names/folders where available (MVTec AD 2 `test_public`), else `None`. Images resized per config, returned as float32 `[0,1]`.
- Done when: tests build fake directory trees in `tmp_path` and check counts, shapes, labels and the few-shot sampler. If real data exists, `python -m lumiguard.data.mvtec_ad2 --list` prints counts per split and lighting condition.

### M1 — Metrics and baselines

**M1.T1 Metrics**
- Build: `eval/metrics.py`: image AUROC, pixel AUROC, AU-PRO integrated up to FPR 0.05 and 0.3 (normalised to `[0,1]`; per-region overlap over connected components of the ground truth, averaged over regions, integrated against FPR on normal pixels), F1-max (image and pixel), SegF1 at a given threshold.
- Done when: tests — perfect prediction = 1.0; inverted = 0.0; random ≈ 0.5 AUROC; AU-PRO matches a small hand-computed example. If `anomalib` is installed, AUROC matches it on the same arrays.

**M1.T2 DINO feature extractor**
- Build: `features/dino.py` per Section 3.3.
- Done when: test with `facebook/dinov2-small` on a random 224 px image returns `(1, 16, 16, C)`, L2 norms ≈ 1. (Skip the test with a clear message if the model cannot be downloaded.)

**M1.T3 Memory bank**
- Build: `memory/bank.py` per Section 3.6.
- Done when: tests — identical query → distance 0; coreset keeps the requested fraction; an outlier scores higher than inliers; save/load round-trip.

**M1.T4 Baselines and evaluation runner**
- Build: `eval/run_eval.py` (generic: method + dataset split → score maps `.npy`, metrics per category and lighting, CSV, `results/LOG.md` line). DINO-only baseline = Branch A + memory bank, no relighting, no gate. `scripts/run_baselines.py`: PatchCore (wide_resnet50, layers 2+3, coreset 0.1) and EfficientAD via anomalib if installed, scored with **our** metrics; plus DINO-only. Output `results/baselines.csv` with columns `method, category, lighting, k_shot, image_auroc, pixel_auroc, au_pro_005, au_pro_03, f1_max, ms_per_image`.
- Done when: `--dev` run on synthetic or local data completes on CPU. Full GPU run → `BLOCKED.md` entry with the exact Colab command.

### M2 — Classical side

**M2.T1 Homomorphic split and illumination descriptors**
- Build: `preprocess/illumination.py` per Section 3.2.
- Done when: tests — multiply a texture image by a smooth gradient field → correlation(R, original texture) > 0.9 and L follows the gradient; a uniformly brighter image → large mean-shift z-score and small grid-pattern change; output shapes correct. `scripts/make_figures.py --illum` saves an I / L / R figure for one normal image under each available lighting condition.

**M2.T2 Texture branch**
- Build: `features/texture.py` per Section 3.4.
- Done when: tests — output grid shape matches; LBP histograms unchanged (within tolerance) when the image is multiplied by 1.5 without clipping; a striped patch has higher energy in the matching wavelet sub-band. Print time per 1024×1024 image in `PROGRESS.md`.

**M2.T3 Registration (optional stage)**
- Build: `preprocess/register.py` per Section 3.1.
- Done when: a synthetic image rotated 10° and shifted is re-aligned with mean pixel error < 2 px; fewer than 15 inliers → identity.

**M2.T4 Single-branch runs**
- Build: config options for `texture_only` and `dino_on_R`; run them through `run_eval.py`.
- Done when: `--dev` runs complete; GPU runs listed in `BLOCKED.md`.

### M3 — The new contribution

**M3.T1 Synthetic relighting**
- Build: `preprocess/relight.py` per Section 3.5.
- Done when: tests — output in range, same shape, deterministic with a seed; the spread of `illumination_descriptor` over relit copies is wider than over originals. Save `results/figures/relight_grid.png` (1 original + 12 relit).

**M3.T2 Pseudo-defects**
- Build: `gate/pseudo_defects.py` per Section 3.7.
- Done when: tests — mask non-empty and covers the changed pixels; deterministic with a seed; each defect type works.

**M3.T3 Gate model and training**
- Build: `gate/model.py`, `gate/train.py` per Section 3.7, including `fixed` and `rule` fusions.
- Done when: on a tiny synthetic task the training loss decreases and validation BCE beats `fixed` fusion; gate heatmaps saved.

**M3.T4 Full pipeline**
- Build: `pipeline.py` with `LumiGuard.fit(normal_images)` (optional registration → homomorphic split → relighting → both branches → two memory banks with coreset → score normalisers on held-out normals → gate training) and `LumiGuard.predict(image) -> {anomaly_map (H,W), image_score, gate_map (h,w), defects, timings_ms}`. Every stage switchable from config. Wire it into `run_eval.py`.
- Done when: end-to-end test on 4 synthetic normal + 4 synthetic defect images runs on CPU and scores the defects higher (image AUROC > 0.8 on that toy set). `--dev` run on real data if present.

### M4 — Post-processing, experiments, results

**M4.T1 Post-processing and measurement**
- Build: `postprocess/maps.py`, `postprocess/measure.py` per Section 3.8.
- Done when: tests — two separate blobs → two defects with correct areas; specks smaller than the kernel removed; overlay image saved.

**M4.T2 Ablation runner**
- Build: `scripts/run_ablation.py` + `configs/ablation/*.yaml` for: (1) DINO-only; (2) DINO on R; (3) texture-only; (4) DINO + texture, fixed w = 0.5; (5) + relit memory bank; (6) + rule gate; (7) full LumiGuard (learned gate); (8) full − GLCM; (9) full − wavelets. Each for k = 1, 4, 16 normal images and seeds 0, 1, 2. Output `results/ablation.csv` (mean ± std) and `results/tables/ablation.md` split into **regular** vs **changed** lighting, plus the regular→changed drop per method.
- Done when: `--dev` run produces the CSV and markdown table structure. Full runs → `BLOCKED.md`.

**M4.T3 Benchmark export and extra datasets**
- Build: `scripts/export_mvtec_ad2.py` writing predictions for `test_private` and `test_private_mixed` in the exact format the MVTec AD 2 evaluation server expects. **Read the official instructions / code utilities shipped with the dataset first; do not guess the format.** If they are not available locally, write the exporter skeleton and a `BLOCKED.md` entry asking the human to put the official utilities in `data/mvtec_ad2/tools/`. Also run M2AD-Invariant, MVTec AD, VisA and the own dataset through `run_eval.py` and merge into `results/main_table.csv`.
- Done when: exporter has a unit test on fake predictions; merge script works on the CSVs that exist.

**M4.T4 Timing and memory**
- Build: report ms per image per stage and memory-bank size in MB for each method.
- Done when: `results/timing.csv` produced in `--dev` mode.

### M5 — Demo, figures, paper support

**M5.T1 Gradio demo**
- Build: `demo/app.py`. Tab "Teach": upload 1–16 normal images → `fit()`, cache model to disk. Tab "Inspect": webcam snapshot or upload → show original, L, R, anomaly heatmap, gate map, detected defects with area, PASS/FAIL. Threshold slider; toggle to compare DINO-only vs LumiGuard. Must run on a laptop CPU with `dinov2-small` (or DINOv3 ViT-S) in under ~2 s per image at 448 px.
- Done when: `python demo/app.py --selftest` runs fit + predict on synthetic images without a browser.

**M5.T2 Figures and tables**
- Build: `scripts/make_figures.py` → (1) pipeline intermediates for one example (I, L, R, zA map, zB map, gate map, final map); (2) qualitative grid: rows = lighting conditions, columns = input, PatchCore, DINO-only, LumiGuard, ground truth; (3) bar chart AU-PRO regular vs changed per method; (4) AU-PRO vs k-shot. `scripts/make_tables.py` → LaTeX tables (booktabs, IEEE style) from `results/*.csv` only.
- Done when: both scripts run on whatever CSVs exist and skip missing ones with a message.

**M5.T3 Final review and README**
- Build: act as a strict examiner: look for bugs, data leakage, unseeded randomness, dead code, missing tests; list them in `PROGRESS.md`, fix one by one with `pytest` after each. Write `README.md`: setup, dataset placement, how to reproduce every table and figure (exact commands), expected run times, project structure, team.
- Done when: `pytest` green; README commands verified in `--dev` mode.

### M6 — Extension (only after M0–M5 are done)

**M6.T1 Video tracking** per Section 3.9 with a synthetic moving-defect test.

---

## 7. Human checkpoints (what to put in BLOCKED.md)

Write each as: **What** · **Why** · **Exact steps** · **Command to run afterwards**.

- Push the repo to GitHub; set the URL in `notebooks/colab_runner.ipynb`.
- Download MVTec AD 2 (start with 2 categories, e.g. `sheet_metal`, `walnuts`) into Google Drive `datasets/mvtec_ad2/`; later M2AD, MVTec AD, VisA.
- Accept the DINOv3 licence on Hugging Face and log in (`huggingface-cli login`) if DINOv3 is wanted.
- Run GPU jobs in Colab: baselines (M1.T4), single-branch runs (M2.T4), full pipeline (M3.T4), ablation (M4.T2), extra datasets (M4.T3). Copy `results/` back to the repo.
- Submit `test_private` / `test_private_mixed` predictions to the MVTec AD 2 evaluation server and paste the returned scores into `results/server_scores.csv`.
- Take the own phone dataset: 1–3 products × 4–5 lighting setups, ~20–30 good images each plus defect images; optional masks.
- Patent prior-art search (Google Patents, Indian Patent Office) and invention disclosure to VIT's IPR cell (not a coding task).

---

## 8. Definition of done (whole project)

- [ ] `pytest` green; every module has tests.
- [ ] `results/baselines.csv`, `results/ablation.csv`, `results/main_table.csv` exist from real runs (no invented numbers).
- [ ] Ablation table shows regular vs changed lighting for every configuration.
- [ ] Figures 1–4 and LaTeX tables generated by scripts.
- [ ] Demo runs on a laptop CPU.
- [ ] README reproduces everything; `PROGRESS.md` complete; `BLOCKED.md` lists only items done by humans.

---

## 9. Fallbacks (use when something does not work)

| Problem | Fallback |
| --- | --- |
| DINOv3 gated / not loadable | DINOv2-base (GPU) or DINOv2-small (CPU) |
| GLCM too slow | 8 grey levels, one distance; or disable GLCM (keep LBP + wavelets) |
| Out of GPU memory | Smaller image size (448 → 336), coreset 0.05, chunked `cdist`, fp16 |
| Gate gives no gain over fixed fusion | Keep `rule` fusion as default, still report learned gate in ablation |
| Relighting unrealistic | Fit relight ranges to illumination descriptors of **normal validation** images only |
| anomalib install fails | Implement a minimal PatchCore (wide_resnet50 layers 2+3, avg-pool 3×3, coreset, kNN) in `scripts/run_baselines.py` |
| MVTec AD 2 lighting labels not in file names | Use `test_public` overall plus `test_private` vs `test_private_mixed` from the server for the regular vs changed comparison |

---

## 10. Start command

When starting, do this:

1. Read this whole file.
2. If `PROGRESS.md` exists, continue from the first unticked task; otherwise start at M0.T1.
3. Work task by task following Section 1 until every milestone is done or only human-blocked tasks remain.
4. Finish with a summary in `PROGRESS.md`: what is done, what is blocked (pointing to `BLOCKED.md`), and the next command a human should run.
