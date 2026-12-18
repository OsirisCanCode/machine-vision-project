# Blocked — steps only a human can do

Each item: **What** · **Why** · **Exact steps** · **Command to run afterwards**.

## Push the repo to GitHub and set the URL in the Colab notebook
**Why:** Colab clones the code from GitHub; the notebook needs the repository URL.

**Exact steps:**
1. Make sure https://github.com/OsirisCanCode/machine-vision-project is the repo you want Colab to use (it is the configured `origin`) and that it is accessible from your Google account (public, or use a token in the URL).
2. If you use another repo: `git remote set-url origin <url> && git push -u origin main`.
3. Open `notebooks/colab_runner.ipynb` and set `REPO_URL` in the first code cell.

**Command to run afterwards:** In Colab: Runtime → Run all (cells 1–7) to check the setup.

## Download MVTec AD 2 (start with sheet_metal and walnuts)
**Why:** Main benchmark. No dataset is present locally, so every real-data run is blocked.

**Exact steps:**
1. Register and download MVTec AD 2 from https://www.mvtec.com/company/research/datasets/mvtec-ad-2 (licence: CC BY-NC-SA 4.0).
2. Unpack so that the folders are `datasets/mvtec_ad2/<category>/{train,validation,test_public,test_private,test_private_mixed}` in Google Drive (`MyDrive/datasets/mvtec_ad2/`) and, for local runs, in `data/mvtec_ad2/`.
3. Also copy any evaluation utilities shipped with the dataset into `data/mvtec_ad2/tools/`.
4. Run `python -m lumiguard.data.mvtec_ad2 --list` and check that the lighting tags per split look right (see PROGRESS.md → Decisions, 'Lighting tag'). If the file names do not contain the lighting condition, tell Claude Code so the loader can be adapted.

**Command to run afterwards:** `python -m lumiguard.data.mvtec_ad2 --list` then `python -m lumiguard.eval.run_eval --config configs/mvtec_ad2.yaml --dev`

## Download M2AD, MVTec AD and VisA
**Why:** Needed for the illumination/view robustness check (M2AD Invariant) and the 'no loss under normal lighting' check (MVTec AD, VisA).

**Exact steps:**
1. M2AD: download from the authors' page and place under `data/m2ad/` (and `MyDrive/datasets/m2ad/`). Put the official protocol files / code in `data/m2ad/protocol/`. The loader `lumiguard/data/m2ad.py` uses an ASSUMED layout — check it against the real files.
2. MVTec AD: https://www.mvtec.com/company/research/datasets/mvtec-ad → `data/mvtec_ad/<category>/{train,test,ground_truth}`.
3. VisA: https://github.com/amazon-science/spot-diff → `data/visa/<category>/Data/...` and `data/visa/split_csv/1cls.csv`.

**Command to run afterwards:** `python -m lumiguard.eval.run_eval --config configs/datasets/mvtec_ad.yaml --dev` (and visa / m2ad)

## GPU run: baselines (M1.T4)
**Why:** PatchCore and DINO-only on the full MVTec AD 2 data need a GPU (DINOv2-base at 448 px, wide_resnet50 at 448 px).

**Exact steps:**
1. Finish the two items above (repo on GitHub, MVTec AD 2 in Drive).
2. Open `notebooks/colab_runner.ipynb` in Colab with a GPU runtime, run cells 1–7.
3. Run: `!python scripts/run_baselines.py --data-config configs/mvtec_ad2.yaml --k 1 4 16 --seeds 0 1 2`
4. Optional EfficientAD: `!pip install anomalib` first; EfficientAD integration is not implemented yet (anomalib was not available to test against) — PatchCore + DINO-only are complete.
5. Run the last notebook cell to copy `results/` to Drive, then copy `results/baselines.csv`, `results/runs/` and the new lines of `results/LOG.md` into the repo and commit.

**Command to run afterwards:** `python scripts/make_tables.py` (after M5.T2) to turn the CSV into tables.

## GPU run: single-branch runs (M2.T4)
**Why:** Texture-only and DINO-on-R runs on real MVTec AD 2 data (DINO needs a GPU at 448 px).

**Exact steps:**
1. In Colab (cells 1–7 done):
2. `!python -m lumiguard.eval.run_eval --data-config configs/mvtec_ad2.yaml --config configs/ablation/03_texture_only.yaml`
3. `!python -m lumiguard.eval.run_eval --data-config configs/mvtec_ad2.yaml --config configs/ablation/02_dino_on_R.yaml`
4. Copy `results/runs/*.csv` and the new `results/LOG.md` lines back into the repo and commit.

**Command to run afterwards:** `python scripts/make_tables.py`

## GPU run: full pipeline and ablation (M3.T4, M4.T2)
**Why:** The claim (higher AU-PRO on changed lighting without loss on regular lighting) can only be tested on MVTec AD 2 with DINOv2-base on a GPU.

**Exact steps:**
1. In Colab (cells 1–7 done), first check the branch scales: `!python -m lumiguard.eval.run_eval --data-config configs/mvtec_ad2.yaml --config configs/ablation/07_full.yaml --k 4` (look at the AU-PRO lines it prints).
2. Full ablation (9 configs × k 1/4/16 × seeds 0/1/2): `!python scripts/run_ablation.py --data-config configs/mvtec_ad2.yaml`. Expect several GPU-hours for 8 categories; start with `--only 01 07` and 2 categories to get a first comparison.
3. Copy `results/ablation_runs.csv`, `results/ablation.csv`, `results/tables/ablation.md` and the new `results/LOG.md` lines back into the repo and commit.
4. If one branch's z-scores dwarf the other's (see PROGRESS.md → Issues), repeat with `fusion: {compress: log}` added to a copy of the ablation configs and record which variant is used.

**Command to run afterwards:** `python scripts/make_tables.py && python scripts/make_figures.py --bars --kshot`

## MVTec AD 2 server submission (M4.T3)
**Why:** Private test ground truth (`test_private`, `test_private_mixed`) is only available through the official evaluation server.

**Exact steps:**
1. Copy the official MVTec AD 2 evaluation utilities / submission instructions into `data/mvtec_ad2/tools/`.
2. Ask Claude Code to adapt `save_prediction()` in `scripts/export_mvtec_ad2.py` to that format and set `FORMAT_VERIFIED = True` (the current output format is a placeholder).
3. In Colab: `!python scripts/export_mvtec_ad2.py --data-config configs/mvtec_ad2.yaml --config configs/ablation/07_full.yaml` (repeat with `01_dino_only.yaml` and PatchCore for the comparison).
4. Upload the export to the MVTec AD 2 evaluation server and paste the returned scores into `results/server_scores.csv` (columns: method, category, split, metric, value).

**Command to run afterwards:** `python scripts/make_tables.py` (writes `results/tables/server.tex`).

## GPU run: extra datasets (M4.T3)
**Why:** M2AD-Invariant, MVTec AD, VisA and the own dataset show robustness and 'no loss under normal lighting'.

**Exact steps:**
1. After downloading the datasets (item above), in Colab for each of `configs/datasets/{m2ad,mvtec_ad,visa,own}.yaml`:
2. `!python -m lumiguard.eval.run_eval --data-config configs/datasets/visa.yaml --config configs/ablation/07_full.yaml` and the same with `01_dino_only.yaml`; `!python scripts/run_baselines.py --data-config configs/datasets/visa.yaml --methods patchcore`.
3. Copy `results/runs/*.csv` and `results/baselines.csv` back and commit (note: `run_baselines.py` overwrites `baselines.csv`; rename it per dataset first, e.g. `baselines_visa.csv` is NOT merged — keep one combined file or re-run all datasets in one call).

**Command to run afterwards:** `python scripts/make_tables.py` → `results/main_table.csv`

## GPU run: timing and memory (M4.T4)
**Why:** Timing in `results/dev/timing.csv` is from a CPU dev run on 128 px synthetic images; the report needs GPU numbers at 448 px.

**Exact steps:**
1. In Colab: `!python scripts/run_ablation.py --data-config configs/mvtec_ad2.yaml --timing`
2. Copy `results/timing.csv` back and commit.

**Command to run afterwards:** —

## Take the own phone dataset
**Why:** Real-world check and demo material.

**Exact steps:**
1. 1–3 products × 4–5 lighting setups (desk lamp left/right, ceiling light, window light, phone torch), ~20–30 good images each plus defect images.
2. Store as `data/own/<product>/good/<lighting>/*.jpg`, `data/own/<product>/defect/<lighting>/*.jpg`, optional masks `data/own/<product>/masks/<stem>.png` (white = defect).
3. Keep the camera position fixed per product (or enable `preprocess.register: true`).

**Command to run afterwards:** `python -m lumiguard.eval.run_eval --data-config configs/datasets/own.yaml --config configs/ablation/07_full.yaml --dev`

## Patent prior-art search and IPR disclosure
**Why:** Not a coding task (plan Section 7).

**Exact steps:**
1. Prior-art search on Google Patents and the Indian Patent Office (keywords: illumination-invariant anomaly detection, homomorphic filtering, gated fusion, memory bank, few-shot inspection).
2. Prepare the invention disclosure for VIT's IPR cell.

**Command to run afterwards:** —
