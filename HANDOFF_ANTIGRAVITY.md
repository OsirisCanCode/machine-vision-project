# Handoff prompts for Antigravity

Paste these into Antigravity **one at a time, in order**. Wait for each to finish and check its report before
sending the next. Prompts marked **[YOU]** need you to do something (Colab, uploads) between prompts.

State at handoff (2026-12-18): all milestones M0–M6 are implemented, tested (69 passed) and pushed to
`origin/main`. No real results exist yet. `sheet_metal` was being downloaded into `data/mvtec_ad2/` (may be
incomplete — prompt 1 checks). `notebooks/colab_runner.ipynb` has an uncommitted new cell (3b) that downloads
MVTec AD 2 straight into Google Drive.

---

## Prompt 1 — orient and finish the pending bits

```
You are taking over the LumiGuard project in this repository (a few-shot, illumination-robust anomaly detector
for a VIT machine-vision course). Before doing anything, read these files fully: LUMIGUARD_PLAN.md (the spec —
never edit it), CLAUDE.md (coding rules you must follow), PROGRESS.md (status, decisions, known issues),
BLOCKED.md (human-only steps) and README.md.

Rules that always apply:
- Use the Python 3.11 venv in .venv (source .venv/bin/activate). Run `pytest -q` after every change; it must stay green.
- Never invent or estimate results. Numbers only come from scripts and go to results/ and results/LOG.md.
- Never put test images into memory banks, normalisers, gate training or threshold selection.
- --dev outputs go to results/dev/ and are synthetic smoke tests, not results.
- Record every deviation from the plan in PROGRESS.md under "Decisions"; commit after each task with a clear
  message; do not push unless I ask.
- Experiments run ONLY in Google Colab (notebooks/colab_runner.ipynb); scripts exit locally by design
  (lumiguard/runtime.py). Locally you may edit code, run pytest and light helpers. Use LUMIGUARD_ALLOW_LOCAL=1
  only to debug a crash, never to produce results.
- The Mac has very little free disk. Never download datasets locally.

Tasks:
1. Check data/mvtec_ad2/sheet_metal. A streamed download (curl | tar) may have been interrupted. It is
   complete if it has train/, validation/, test_public/ (with ground_truth/), test_private/ and
   test_private_mixed/ and is about 1.6 GB. If it is incomplete, delete only data/mvtec_ad2/sheet_metal and
   re-download with:
   cd data/mvtec_ad2 && curl -sL https://mvtec-datasets.com/datasets/mvtec_ad2/sheet_metal.tar.gz | tar -xzf -
2. Commit the pending change to notebooks/colab_runner.ipynb (new cell 3b that downloads MVTec AD 2 into Drive).
3. Report what you found. Do not start anything else.
```

## Prompt 2 — verify the dataset loader against the real files

```
Run `python -m lumiguard.data.mvtec_ad2 --list` and look at real file names in
data/mvtec_ad2/sheet_metal/test_public/{good,bad} and ground_truth/.

The loader (lumiguard/data/mvtec_ad2.py) ASSUMES the lighting condition is the text after the first "_" in the
file stem (e.g. 000_overexposed.png -> "overexposed"), that "regular" means regular lighting, and that masks are
test_public/ground_truth/bad/<stem>_mask.png. Check every assumption against the real files and the README /
docs inside the dataset. If anything differs, fix the loader, update tests/test_data.py so its fake tree
matches the real layout, and record the change under "Decisions" in PROGRESS.md (replace the old
"Lighting tag" decision). If the file names contain no lighting information, use the plan's Section 9 fallback
(test_public overall + test_private vs test_private_mixed via the server) and document it.

IMPORTANT, already observed: sheet_metal images are 4224 x 1056 (aspect 4:1), but lumiguard/data/base.py
resizes every image to a square (image_size x image_size), which squashes them 4x horizontally. Design and
implement an aspect-preserving option (e.g. resize the short side to image_size and tile / crop into square
windows that are scored separately and stitched back into one full map, or a non-square patch grid), make sure
masks and score maps stay aligned with the original image, add tests, and record the decision in PROGRESS.md.

Then report: counts per split and lighting tag, image sizes per category, whether every bad image has a mask,
and what you changed.
```

## Prompt 3 — first real check (DONE 2026-12-18, see PROGRESS.md → Issues; next step is the image-score decision)

```
Run the full LumiGuard and the DINO-only baseline on the real sheet_metal data in dev mode (CPU, small images):

python -m lumiguard.eval.run_eval --data-config configs/mvtec_ad2.yaml --config configs/ablation/01_dino_only.yaml --dev
python -m lumiguard.eval.run_eval --data-config configs/mvtec_ad2.yaml --config configs/ablation/07_full.yaml --dev

Then investigate the known issue in PROGRESS.md -> Issues ("z-score scale imbalance"): fit
lumiguard.pipeline.LumiGuard with the 07_full config on sheet_metal (dev settings) and print, for a few
test_public images per lighting tag, the max and median of predict()["zA"] and ["zB"] and the mean gate map.
If one branch's z-scores are more than ~10x the other's on real data, rerun 07_full with the override
fusion: {compress: log} (pass it via a small extra YAML or the overrides argument) and compare.

Write a short findings note in PROGRESS.md -> Issues (clearly marked as --dev, sheet_metal only, CPU) and
recommend whether the GPU ablation should use compress: none or log. Do not change the defaults without
telling me. Commit.
```

## Prompt 4 — [YOU] run on GPU in Colab, then bring results back

Do this yourself first:
1. Make sure the GitHub repo is public (or Colab can't clone it).
2. Open `notebooks/colab_runner.ipynb` in Colab (File → Open notebook → GitHub), Runtime → GPU.
3. Run cells 1 → 3b (downloads sheet_metal + walnuts into Drive) → 4–7.
4. Run the job cells in this order: baselines, `run_ablation.py --only 01 07`, the full ablation, `--timing`.
   If prompt 3 recommended `compress: log`, ask Antigravity to add that to the ablation configs *before* this.
5. Run the last cell, download `MyDrive/lumiguard_results/` and copy its contents into the repo's `results/`.

Then send:

```
I copied the GPU results from Colab into results/ (real MVTec AD 2 runs: baselines, ablation, timing).
1. Check the files: results/baselines.csv, results/ablation_runs.csv, results/ablation.csv,
   results/tables/ablation.md, results/timing.csv, results/runs/*.csv and the new lines in results/LOG.md.
   Report anything missing, empty, NaN-heavy or inconsistent (e.g. categories or seeds missing).
2. Run `python scripts/make_tables.py` and `python scripts/make_figures.py --all` (non-dev) and look at every
   figure in results/figures/ — the old ones were made from synthetic data and must now come from MVTec AD 2.
3. Update PROGRESS.md: "Results so far" (one line per run, copied from results/LOG.md, no rounding beyond what
   the log has), tick off the GPU items in BLOCKED.md that are now done (remove them), and write an honest
   paragraph answering the project's one claim: does LumiGuard raise AU-PRO on changed lighting vs PatchCore and
   DINO-only without lowering it on regular lighting? Quote the numbers from the CSVs; if the answer is no or
   mixed, say so plainly and apply the plan's Section 9 fallback (e.g. rule gate as default) as a recorded
   decision. Commit.
```

## Prompt 5 — MVTec AD 2 server export

Do this yourself first: on the MVTec AD 2 page, click "Download code utils" and unzip it into
`data/mvtec_ad2/tools/`.

```
The official MVTec AD 2 code utils are now in data/mvtec_ad2/tools/. Read their README and scripts fully.
scripts/export_mvtec_ad2.py is a skeleton whose output format was a placeholder (FORMAT_VERIFIED = False).
Adapt save_prediction() (and export() if needed) to exactly the format the official tools expect, use the
official checker/compression script on a tiny export to prove it is valid, set FORMAT_VERIFIED = True, update
tests/test_export_tables.py and the BLOCKED.md entry "MVTec AD 2 server submission" with the exact Colab
command and upload steps. Also check lumiguard/data/mvtec_ad2.py against their PyTorch dataset class and fix any
difference. Commit and report the command I must run in Colab.
```

After it: run the export in Colab, upload to the evaluation server, and put the returned scores in
`results/server_scores.csv` (columns: method, category, split, metric, value), then ask Antigravity to run
`python scripts/make_tables.py` and update PROGRESS.md.

## Prompt 6 — report material (after the real results exist)

```
Using only numbers from results/*.csv and results/LOG.md (never typed in by hand), prepare report material:
1. Check results/tables/*.tex compile-ready (booktabs) and that results/tables/ablation.md shows regular vs
   changed lighting and the drop for every configuration and k.
2. Write docs/results_summary.md: setup (datasets, k, seeds, backbone, GPU), the main table, the ablation
   findings (which component helps under changed lighting, which does not), timing/memory, limitations
   (from PROGRESS.md -> Issues), and the figure list with one-line captions.
3. Re-verify every README command in --dev mode and fix any that drifted. pytest must be green. Commit.
```

## Later / optional prompts

- **Own phone dataset** (after you take the photos into `data/own/<product>/{good,defect}/<lamp>/`):
  ```
  My own photos are in data/own/. Run `python -m lumiguard.eval.run_eval --data-config configs/datasets/own.yaml --config configs/ablation/07_full.yaml`
  and the same with 01_dino_only.yaml on CPU with --dev settings if needed, check the loader handles my folder
  names, then add the results to PROGRESS.md and make one qualitative figure. Commit.
  ```
- **Demo check:** `Run python demo/app.py --selftest, then fit the demo on 4 sheet_metal train images and
  inspect 4 test_public images (2 lighting conditions); report decisions and timing per image.`
- **EfficientAD** (only if wanted): `Install anomalib in a separate venv, implement efficientad_factory in
  scripts/run_baselines.py so EfficientAD is trained via anomalib on the few-shot normals but scored with OUR
  metrics (lumiguard/eval/metrics.py); add a test that skips without anomalib. Commit.`

Not coding tasks: patent prior-art search and the VIT IPR disclosure (see BLOCKED.md).
