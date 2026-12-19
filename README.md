# LumiGuard

> **Taking over the project? Start with [HANDOVER.md](HANDOVER.md)** — status, first GPU results and the exact next steps.

Few-shot industrial defect detection that keeps working when the lighting changes.

LumiGuard stores patch features of a few *normal* images in a memory bank and flags test patches that are far
from all of them. Each image is split by **homomorphic filtering** into illumination **L** and reflectance **R**.
Two branches score every patch: **Branch A** = frozen DINOv2/DINOv3 features, **Branch B** = illumination-invariant
texture features (LBP, GLCM, Haar wavelet energy) on R. A small **illumination-aware gate** looks at how much each
patch's lighting differs from the normal set and fuses the two normalised scores, `s = w·zA + (1 − w)·zB`. The
memory bank is enriched with **synthetic relighting**; the gate is trained only on relit normals and synthetic
pseudo-defects. Thresholding, morphology and connected components turn the map into defect counts, sizes and
PASS/FAIL.

BCSE417L Machine Vision, VIT Vellore.
Team: Ronit Mexson (24BAI0036), Mit Kumar Raju Panchal (24BAI0279).

> **Status.** All code, tests and dev-mode runs are done. **No real-data results exist yet**: the datasets and
> GPU runs are human steps listed in [`BLOCKED.md`](BLOCKED.md). Every number under `results/dev/` comes from the
> synthetic smoke-test dataset and says nothing about the project's claim. See [`PROGRESS.md`](PROGRESS.md).

## Where it runs: Google Colab only

All experiments (evaluation, baselines, ablation, export, figures, demo) run **only in Google Colab** on a GPU,
through [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb). Outside Colab those scripts stop with a
message (`lumiguard/runtime.py`). Only `pytest`, `python -m lumiguard.data.mvtec_ad2 --list` and
`scripts/make_tables.py` run anywhere. `LUMIGUARD_ALLOW_LOCAL=1` overrides the check for debugging the code itself.

In Colab: upload [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) directly to Google Colab (or
open it from Google Drive — **no GitHub import/clone is needed**), set `DRIVE_DATASET_ROOT` / `DRIVE_MVTEC_AD2_DIR`
in Cell 1, select Runtime → GPU, and run the cells top to bottom (cell 3b saves MVTec AD 2 into your Google Drive,
Section 4 writes the full codebase inside Colab, and cell 6 points all configs directly to your Drive dataset path).

## Setup (local, for development and tests only)

Python 3.11.

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt      # or: pip install -r requirements.txt (installs the package with -e .)
pytest -q                               # ~10 s on a laptop CPU; downloads facebook/dinov2-small once
```

On macOS, `faiss` and `torch` clash (two OpenMP runtimes), so the memory bank uses `torch.cdist` there
(`LUMIGUARD_FAISS=1` forces faiss). On Linux/Colab faiss is used.

GPU runs are done in Colab with the self-contained [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb):
it mounts Drive, writes the full codebase directly inside `/content/lumiguard` without cloning from GitHub,
installs requirements, points all dataset paths directly to your Google Drive folder (`MyDrive/datasets`), runs a
chosen script, and copies `results/` back to Drive. Rebuild the notebook after any local code edits with
`python scripts/build_colab_notebook.py`.

## Datasets

| Dataset | Folder | Notes |
| --- | --- | --- |
| MVTec AD 2 | `data/mvtec_ad2/<category>/{train,validation,test_public,test_private,test_private_mixed}` | main benchmark; put the official tools in `data/mvtec_ad2/tools/` |
| M2AD | `data/m2ad/<category>/...` | loader uses an **assumed** layout, check `lumiguard/data/m2ad.py` |
| MVTec AD | `data/mvtec_ad/<category>/{train,test,ground_truth}` | |
| VisA | `data/visa/<category>/Data/...`, `data/visa/split_csv/1cls.csv` | |
| Own photos | `data/own/<product>/{good,defect}/<lighting>/*.jpg`, `masks/<stem>.png` | |

Check what the loader sees (counts per split, lighting tag and good/bad):

```bash
python -m lumiguard.data.mvtec_ad2 --list
```

## Reproducing every table and figure

Configs: `configs/base.yaml` holds every hyperparameter. A dataset YAML is passed with `--data-config`
(`configs/mvtec_ad2.yaml`, `configs/datasets/*.yaml`, or `configs/dev.yaml` = synthetic data) and a method YAML
with `--config` (`configs/ablation/01_dino_only.yaml` … `09_full_no_wavelet.yaml`; `07_full.yaml` is full
LumiGuard). `--dev` = 2 categories, few images, 256 px, `dinov2-small`, CPU; its outputs go to `results/dev/`.

| Output | Command (real data, GPU) |
| --- | --- |
| `results/baselines.csv` (PatchCore, DINO-only) | `python scripts/run_baselines.py --data-config configs/mvtec_ad2.yaml --k 1 4 16 --seeds 0 1 2` |
| one method, all categories → `results/runs/*.csv` | `python -m lumiguard.eval.run_eval --data-config configs/mvtec_ad2.yaml --config configs/ablation/07_full.yaml` |
| `results/ablation.csv`, `results/tables/ablation.md` | `python scripts/run_ablation.py --data-config configs/mvtec_ad2.yaml` |
| `results/timing.csv` | `python scripts/run_ablation.py --data-config configs/mvtec_ad2.yaml --timing` |
| server export (`test_private`, `test_private_mixed`) | `python scripts/export_mvtec_ad2.py --data-config configs/mvtec_ad2.yaml --config configs/ablation/07_full.yaml` |
| `results/main_table.csv`, `results/tables/*.tex` | `python scripts/make_tables.py` |
| figures 1–4 and extras → `results/figures/` | `python scripts/make_figures.py --all` |
| other datasets | same commands with `--data-config configs/datasets/{mvtec_ad,visa,m2ad,own}.yaml` |

Every evaluation appends one line per (category, lighting) to [`results/LOG.md`](results/LOG.md). Metrics:
image AUROC, pixel AUROC, AU-PRO up to FPR 0.05 and 0.3, F1-max, for `all`, `regular` and `changed` lighting
(and each raw lighting tag). The server export is a **skeleton** until the official format is checked (see
`BLOCKED.md`).

### Dev-mode check (no data, CPU) — verified commands and measured times (Apple M4 CPU)

In Colab these run as they are. On a laptop they need `LUMIGUARD_ALLOW_LOCAL=1` in front (debugging only).

```bash
python scripts/run_baselines.py --data-config configs/dev.yaml --dev                                   # ~13 s
python -m lumiguard.eval.run_eval --data-config configs/dev.yaml --config configs/ablation/07_full.yaml --dev   # ~11 s
python scripts/run_ablation.py --data-config configs/dev.yaml --dev                                    # ~2 min
python scripts/run_ablation.py --data-config configs/dev.yaml --dev --timing
python scripts/make_tables.py --dev                                                                    # ~1 s
python scripts/make_figures.py --dev --bars --kshot                                                    # ~1 s
python scripts/make_figures.py --illum --relight --gate --overlay --pipeline --qualitative             # synthetic fallback
```

The first run downloads `facebook/dinov2-small` (~90 MB) and the PatchCore backbone `wide_resnet50_2` (~130 MB).
GPU run times for the full MVTec AD 2 runs have not been measured yet (`--timing` on Colab produces them).

## Demo

In Colab (cell 8c):

```bash
python demo/app.py --selftest   # fit + predict on synthetic images, no browser (~15 s)
python demo/app.py --share      # web UI; open the public link Colab prints
```

Tab **Teach**: upload 2–16 normal images. Tab **Inspect**: webcam or upload → original, L, R, anomaly heatmap
with measured defects, gate map, PASS/FAIL; threshold slider; LumiGuard vs DINO-only toggle. CPU, `dinov2-small`,
448 px: ≈ 0.12 s per image on an Apple M4 (self-test, synthetic images).

## Project structure

```text
configs/            base.yaml (all hyperparameters), mvtec_ad2.yaml, dev.yaml, datasets/, ablation/01..09
lumiguard/
  config.py seed.py report.py      config loading (+ --dev), seeding, LOG.md / BLOCKED.md writers
  data/             loaders: mvtec_ad2, mvtec_ad, visa, m2ad, folder (own photos), synthetic; few-shot sampler
  preprocess/       register.py (ORB + RANSAC), illumination.py (homomorphic split, descriptors), relight.py
  features/         dino.py (Branch A), texture.py (Branch B: LBP, GLCM, Haar)
  memory/bank.py    greedy k-center coreset, kNN scoring, leave-one-image-out, z-score normaliser
  gate/             model.py (gate MLP, fusions), pseudo_defects.py, train.py
  postprocess/      maps.py (upsample, smooth, thresholds, morphology), measure.py (components, overlay)
  eval/             metrics.py (AUROC, AU-PRO, F1), run_eval.py (generic runner)
  video/track.py    extension: optical flow + Kalman tracking
  pipeline.py       LumiGuard.fit / predict / save / load
scripts/            run_baselines.py (incl. minimal PatchCore), run_ablation.py, export_mvtec_ad2.py,
                    make_figures.py, make_tables.py, build_colab_notebook.py
notebooks/          colab_runner.ipynb
demo/app.py         Gradio demo
tests/              pytest, synthetic data only, CPU, < 10 s each
results/            LOG.md, figures/, tables/, dev/ (synthetic smoke-test outputs)
```

Rules for contributors (and Claude Code) are in [`CLAUDE.md`](CLAUDE.md); the full specification is
[`LUMIGUARD_PLAN.md`](LUMIGUARD_PLAN.md).
