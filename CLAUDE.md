# CLAUDE.md — rules for working on LumiGuard

**Start every new session by reading `HANDOVER.md`** (status and next steps). The full specification is in `LUMIGUARD_PLAN.md` (do not edit it). Progress lives in `PROGRESS.md`,
human-only steps in `BLOCKED.md`.

## Rules

- Python 3.11. Libraries: `torch`, `torchvision`, `transformers>=4.56`, `opencv-python`, `scikit-image`,
  `PyWavelets`, `numpy`, `scipy`, `scikit-learn`, `faiss-cpu`, `pyyaml`, `tqdm`, `matplotlib`, `pandas`,
  `pytest`, `gradio`. `anomalib` is used **only** in `scripts/run_baselines.py` (optional import).
- Follow the folder layout in Section 4 of the plan exactly (the repository root plays the role of `lumiguard/`).
- Every public function has type hints and a docstring stating input/output shapes and dtypes.
- Images inside the pipeline: `float32` RGB in `[0,1]`, shape `(H, W, 3)`. Masks: `uint8` `{0,1}`,
  shape `(H, W)`. Patch grids: `(h, w, C)`.
- All randomness seeded from the config (`numpy`, `torch`, `random`).
- Every module gets `pytest` tests on synthetic images (CPU, < 10 s).
- Never put test images in a memory bank; never tune on test data. Thresholds come from normal
  *validation* images only.
- Never invent results. After every evaluation run, append one line to `results/LOG.md`:
  `date | config | git commit | category | lighting | image_auroc | pixel_auroc | au_pro_005 | au_pro_03 | f1_max | ms_per_image`.
- Commit after every task.
- Experiments run **only in Google Colab** (`notebooks/colab_runner.ipynb`); entry points call
  `lumiguard.runtime.require_colab()`. Locally only `pytest` and light helpers run (`LUMIGUARD_ALLOW_LOCAL=1` to debug).

## Quick commands

```bash
source .venv/bin/activate
pytest -q
LUMIGUARD_ALLOW_LOCAL=1 python -m lumiguard.eval.run_eval --data-config configs/dev.yaml --dev   # debugging only
```
