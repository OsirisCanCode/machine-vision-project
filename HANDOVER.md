# HANDOVER — start here

For whoever takes LumiGuard over next (Mit, or any AI coding agent: Claude Code, Antigravity, …).
Read this file first, then follow **"Where to start"** below. Last updated: 2026-12-19.

---

## 1. What the project is (30 seconds)

LumiGuard finds defects in factory photos (scratches, dents, cracks) after seeing only a few *good* photos,
and is meant to stay accurate when the **lighting changes**. It splits each photo into lighting and surface
(homomorphic filter), scores every patch with two branches — DINOv2 features and classic texture features
(LBP/GLCM/wavelets) on the lighting-free image — compares them with memory banks of normal patches, and a small
**illumination-aware gate** decides per patch which branch to trust. Output: heatmap, defect boxes, PASS/FAIL.

**The one claim to prove:** on MVTec AD 2, LumiGuard gets higher **AU-PRO** (defect localisation) under
*changed* lighting than PatchCore and DINO-only, without getting worse under *regular* lighting.

Spec: `LUMIGUARD_PLAN.md` (never edit). Rules: `CLAUDE.md`. Decisions and issues: `PROGRESS.md`.
Human-only steps: `BLOCKED.md`. Setup and commands: `README.md`.

## 2. Status

| Part | Status |
| --- | --- |
| Code, milestones M0–M6 (pipeline, baselines, eval, ablation, tables, figures, demo, video) | **done**, 75 tests, on `main` |
| Aspect-ratio fix (non-square MVTec AD 2 images are tiled, not squashed) | **done** (`lumiguard/tiling.py`) |
| Colab-only guard (experiments refuse to run on a laptop) | **done** (`lumiguard/runtime.py`) |
| Self-contained Colab notebook (all code embedded in Colab, no GitHub import, uses Google Drive dataset address) | **done** (`notebooks/colab_runner.ipynb`, `scripts/build_colab_notebook.py`) |
| MVTec AD 2 `sheet_metal` + `walnuts` in Ronit's Google Drive (`MyDrive/datasets/mvtec_ad2/`) | **done** |
| First GPU session (T4): baselines, single-branch, full LumiGuard at k=4 seed 0, start of ablation | **done, but its CSV files were lost** (see 3) |
| Save results to Drive after every job cell | **done** (each job cell ends with an `rsync` to `DRIVE_RESULTS_DIR`, score maps excluded) |
| GPU check: T4 → full runs; no GPU → automatic CPU `--dev` fallback (`CPU_FALLBACK` in cell 1) | **done** |
| Resume after a disconnect | **done** (each run's CSV is written straight into Drive `lumiguard_results/runs/`; `LUMIGUARD_RESUME=1` skips runs already there; rerun the notebook to continue) |
| Faster pixel metrics (one sort for pixel AUROC, AU-PRO@0.05/0.3, pixel F1) + "N/M images" progress lines | **done** (same numbers, ~4x faster; metrics were ~2/3 of each run's time on Colab) |
| Notebook kept in sync with the code | after any code change run `python scripts/build_colab_notebook.py`; `tests/test_notebook.py` fails if you forget |
| Full GPU runs: baselines k∈{1,4,16} × seeds {0,1,2}, 9-config ablation, timing | **TODO** — step A |
| Real tables/figures, honest answer to the claim | **TODO** — step B |
| MVTec AD 2 server submission (needs the official "code utils") | **TODO** — step C |
| Report material | **TODO** — step D |
| Own phone photos, EfficientAD, more datasets, patent search | optional |

## 3. First real GPU results (2026-12-18, Tesla T4)

Copied by hand from the Colab cell output (the session disconnected before `results/` was copied to Drive, so
the CSVs and `LOG.md` lines from this session no longer exist; rerunning step A regenerates them).
`test_public`, **k = 4, seed 0 only**, full settings (DINOv2-base, 448 px). AU-PRO@0.3:

| Method | sheet_metal regular | sheet_metal changed | walnuts regular | walnuts changed |
| --- | --- | --- | --- | --- |
| PatchCore | 0.529 | 0.523 | 0.628 | 0.585 |
| DINO-only | 0.709 | 0.695 | 0.673 | 0.617 |
| DINO on R | 0.697 | 0.668 | 0.615 | 0.573 |
| Texture-only | 0.460 | 0.380 | 0.558 | 0.495 |
| **LumiGuard (full)** | **0.709** | 0.693 | **0.737** | **0.693** |

Image AUROC (all lighting): PatchCore 0.785 / 0.773, DINO-only 0.908 / 0.768, LumiGuard 0.918 / 0.823
(sheet_metal / walnuts).

Reading: on **walnuts** LumiGuard beats DINO-only by +0.076 AU-PRO under changed lighting and +0.064 under regular
lighting; on **sheet_metal** it ties DINO-only. Both beat PatchCore clearly. DINO-only's spread over seeds 0–2 at
k=4 on sheet_metal was 0.665–0.696, so **one seed is not enough to claim anything** — step A gives 3 seeds and
3 k values. The image-score problem seen in the small CPU check (LumiGuard image AUROC 0.51) did **not** appear
at full settings.

## 4. Where to start

### Step 0 — set up (once)

- **Local machine:** only for editing code and running `pytest`:
  ```bash
  git clone https://github.com/OsirisCanCode/machine-vision-project.git && cd machine-vision-project
  uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
  source .venv/bin/activate && pytest -q
  ```
  Never download datasets locally and never run experiments locally (scripts exit on purpose).
- **Google Colab + Drive:** all experiments. Either Ronit shares the Drive folder `MyDrive/datasets/mvtec_ad2/`
  with you (add a shortcut to it in *your* MyDrive under `datasets/`), or you run notebook cell 3b in your own
  Colab to download sheet_metal + walnuts into your Drive (≈ 8 GB of Drive space).

### Step A — [HUMAN] run the GPU jobs in Colab

1. Upload `notebooks/colab_runner.ipynb` directly to Google Colab (or open it from Google Drive — no GitHub clone needed) → Runtime → Change runtime type → **T4 GPU**.
2. Set `DRIVE_DATASET_ROOT` / `DRIVE_MVTEC_AD2_DIR` in cell 1 if your Drive folder differs, then run cells 1 → 7 in order (3: allow Drive access; 3b: skipped if MVTec AD 2 is already in Drive; 4.x: builds the codebase inside Colab; 5: installs deps; 6: points configs & `data/` to your Google Drive dataset address; 7: tests must pass).
3. Run, in order: **Baselines**, **Single-branch**, **Full LumiGuard**, **Ablation** (first `--only 01 07`, then
   uncomment the full line), **Timing**. Then **8b** (tables and figures).
4. Each job cell saves `results/` to Drive when it finishes. Colab disconnects (free sessions last a few hours):
   a cell cut off mid-way loses its own unfinished runs, so after a reconnect rerun cells 1–7 and that job cell.
5. When done, download `MyDrive/lumiguard_results/` and copy it over the repo's `results/` (or give it to your
   agent), then do step B.

### Step B — [AGENT] check the results and answer the claim

Paste this to your agent once `results/` holds the Colab output:

```
You are taking over the LumiGuard project. First read HANDOVER.md, CLAUDE.md, PROGRESS.md, BLOCKED.md and
README.md fully, and follow CLAUDE.md's rules (never invent numbers, no test-data leakage, pytest green,
commit after every task, experiments only in Colab).

results/ now holds the real MVTec AD 2 GPU output copied from Google Drive.
1. Check results/baselines.csv, results/ablation_runs.csv, results/ablation.csv, results/tables/,
   results/timing.csv, results/runs/*.csv and results/LOG.md: report anything missing, empty, NaN-heavy or
   inconsistent (missing categories, k values or seeds).
2. Compare with HANDOVER.md section 3 (k=4 seed 0 numbers from the first session): they should match.
3. Update PROGRESS.md: "Results so far" with numbers copied from the CSVs, and an honest paragraph on the claim
   (LumiGuard vs PatchCore and DINO-only, AU-PRO@0.3, regular vs changed lighting, mean ± std over seeds, per
   category and k). If the answer is no or mixed, say so and apply the plan's Section 9 fallback as a recorded
   decision. Remove finished GPU items from BLOCKED.md and update HANDOVER.md section 2.
4. Commit. Do not push unless asked.
```

### Step C — server submission

[HUMAN] On https://www.mvtec.com/company/research/datasets/mvtec-ad-2 click "Download code utils" and unzip it
into `data/mvtec_ad2/tools/` (small, fine on a laptop). Then tell your agent:

```
The official MVTec AD 2 code utils are in data/mvtec_ad2/tools/. Read them fully. scripts/export_mvtec_ad2.py
is a skeleton (FORMAT_VERIFIED = False). Make save_prediction()/export() write exactly the official format,
prove it with the official checker on a tiny export, set FORMAT_VERIFIED = True, update
tests/test_export_tables.py and the BLOCKED.md entry with the exact Colab command and upload steps. Also compare
lumiguard/data/mvtec_ad2.py with their dataset class. Commit and tell me the Colab command.
```

[HUMAN] Run the export in Colab, upload to the MVTec evaluation server, put the returned scores in
`results/server_scores.csv` (columns: method, category, split, metric, value).

### Step D — report material

```
Using only numbers from results/*.csv and results/LOG.md, write docs/results_summary.md (setup, main table,
ablation findings per component under changed lighting, timing/memory, limitations from PROGRESS.md -> Issues,
figure list with captions), check results/tables/*.tex, and re-verify the README commands (pytest locally,
--dev commands in Colab). Commit.
```

### Optional

- Own phone photos under 4–5 lamps → `data/own/<product>/{good,defect}/<lamp>/`, config `configs/datasets/own.yaml`.
- More MVTec AD 2 categories: add names to `CATEGORIES` in notebook cell 3b (fabric alone is ~10 GB of Drive).
- EfficientAD via anomalib (`efficientad_factory` in `scripts/run_baselines.py`).
- Patent prior-art search and VIT IPR disclosure (see `BLOCKED.md`).

## 5. Things that will trip you up

- **Colab disconnects lose the job that was running.** Finished job cells are already in Drive. A worthwhile
  code fix: let `evaluate()` skip runs whose CSV already exists, so long jobs resume instead of restarting.
- **The notebook embeds a copy of the code.** Edit the real files, then `python scripts/build_colab_notebook.py`.
- **Colab-only guard:** scripts print a message and exit on a laptop. `LUMIGUARD_ALLOW_LOCAL=1` is for debugging
  a crash only, never for results.
- `--dev` output goes to `results/dev/` and is a synthetic smoke test, never a result.
- Harmless Colab warnings: pandas/huggingface-hub version conflicts after `pip install`, "unauthenticated
  requests to the HF Hub", bottleneck version. EfficientAD is skipped (anomalib not installed) by design.
- MVTec AD 2 images are not square (sheet_metal 4224×1056); keep `data.keep_aspect: true`.
- `test_private` / `test_private_mixed` have no labels; only the MVTec server scores them.
