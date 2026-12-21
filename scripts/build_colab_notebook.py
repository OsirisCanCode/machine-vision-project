"""Build the self-contained Google Colab runner ``notebooks/colab_runner.ipynb``.

Embeds every file of the LumiGuard codebase (configs, package modules, scripts, demo, tests) directly
inside Colab cells so nothing is cloned or imported from GitHub, and configures Google Drive paths for
datasets and saved results.

    python scripts/build_colab_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_NB = REPO_ROOT / "notebooks" / "colab_runner.ipynb"

GROUPS: list[tuple[str, str, list[str]]] = [
    (
        "### 4.1 Configuration files (`configs/`)",
        "Writes `configs/base.yaml`, `configs/mvtec_ad2.yaml`, `configs/dev.yaml`, `configs/datasets/*.yaml`, "
        "and all 9 ablation configs in `configs/ablation/*.yaml`.",
        ["configs/**/*.yaml", "configs/*.yaml"],
    ),
    (
        "### 4.2 Core utilities, tiling, and pipeline (`lumiguard/`)",
        "Writes package init, config loader, seeding, Colab runtime guard, LOG/BLOCKED reporting, "
        "non-square tiling (`TiledMethod`), and the end-to-end `LumiGuard` pipeline.",
        [
            "lumiguard/__init__.py",
            "lumiguard/config.py",
            "lumiguard/seed.py",
            "lumiguard/runtime.py",
            "lumiguard/report.py",
            "lumiguard/tiling.py",
            "lumiguard/pipeline.py",
        ],
    ),
    (
        "### 4.3 Dataset loaders (`lumiguard/data/`)",
        "Writes common dataset abstractions, few-shot sampling, MVTec AD 2, MVTec AD, VisA, M2AD, "
        "own-folder, and synthetic dataset loaders.",
        ["lumiguard/data/*.py"],
    ),
    (
        "### 4.4 Preprocessing & illumination (`lumiguard/preprocess/`)",
        "Writes homomorphic L/R splitting, illumination descriptors, ORB+RANSAC registration, and synthetic relighting.",
        ["lumiguard/preprocess/*.py"],
    ),
    (
        "### 4.5 Feature extractors (`lumiguard/features/`)",
        "Writes Branch A (frozen DINOv2/DINOv3) and Branch B (LBP, GLCM, Haar wavelets on R).",
        ["lumiguard/features/*.py"],
    ),
    (
        "### 4.6 Memory bank & illumination-aware gate (`lumiguard/memory/`, `lumiguard/gate/`)",
        "Writes greedy k-center coreset memory bank, score normaliser, synthetic pseudo-defects, gate MLP, and trainer.",
        ["lumiguard/memory/*.py", "lumiguard/gate/*.py"],
    ),
    (
        "### 4.7 Post-processing, evaluation, and video tracking",
        "Writes score-map smoothing/binarisation/morphology, defect measurement, AUROC/AU-PRO/F1 metrics, "
        "`run_eval`, and optical-flow + Kalman video tracking.",
        ["lumiguard/postprocess/*.py", "lumiguard/eval/*.py", "lumiguard/video/*.py"],
    ),
    (
        "### 4.8 Experiment scripts and Gradio demo (`scripts/`, `demo/`)",
        "Writes baseline, ablation, MVTec AD 2 export, figure/table generation scripts, notebook builder, and Gradio demo.",
        ["scripts/*.py", "demo/app.py"],
    ),
    (
        "### 4.9 Unit tests (`tests/`)",
        "Writes the full `pytest` suite so all modules can be verified directly inside Colab.",
        ["tests/*.py"],
    ),
]


def _md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source}


def _code(source: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": source}


def _hidden_code(title: str, source: str) -> dict:
    """Code cell with a one-line title comment (the full source stays visible in the notebook)."""
    return _code(f"# {title}\n" + source)


def _string_literal(text: str) -> str:
    """Return a Python string literal that evaluates to ``text`` (after stripping one leading newline if raw)."""
    if text == "":
        return '""'
    sq3 = "'" * 3
    dq3 = '"' * 3
    if sq3 not in text and not text.endswith("\\"):
        return f"r{sq3}\n{text}{sq3}"
    if dq3 not in text and not text.endswith("\\"):
        return f"r{dq3}\n{text}{dq3}"
    return repr(text)


def _expand_patterns(patterns: list[str]) -> list[Path]:
    seen: set[Path] = set()
    files: list[Path] = []
    for pat in patterns:
        for p in sorted(REPO_ROOT.glob(pat)):
            if p.is_file() and "__pycache__" not in p.parts and p not in seen:
                seen.add(p)
                files.append(p)
    return files


def _write_calls(files: list[Path]) -> str:
    blocks = []
    for p in files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        lit = _string_literal(p.read_text(encoding="utf-8"))
        blocks.append(f'write_file("{rel}", {lit})')
    return "\n\n".join(blocks)


SHOW = "\nshow_results()"
# results/runs is a link into Drive (set up in section 6), so it is excluded here
SAVE = '\n!mkdir -p "$DRIVE_RESULTS_DIR" && rsync -a --exclude raw --exclude runs results/ "$DRIVE_RESULTS_DIR/" && echo "saved results to $DRIVE_RESULTS_DIR"'


def build_notebook() -> dict:
    """Construct the complete self-contained ``colab_runner.ipynb`` dict."""
    cells: list[dict] = [
        _md(
            "# LumiGuard — Self-Contained Colab Runner\n"
            "Runs the entire LumiGuard codebase and GPU experiments directly inside Google Colab, with **no GitHub "
            "clone or import**. All source files live in Section 4 below, and datasets + outputs use your Google Drive.\n\n"
            "**How to use:** Runtime → Change runtime type → T4 GPU, then run sections 1 → 7 in order (set the Drive "
            "folders in section 1 first), then the job cells in section 8. Each job saves its results to Drive."
        ),
        _md(
            "## 1. Settings\n"
            "Set your Google Drive folder addresses (where datasets are saved and where results are backed up), "
            "the dataset config, and whether to run a tiny `--dev` smoke test."
        ),
        _code(
            "# Google Drive addresses (edit these to match your Drive folders)\n"
            'DRIVE_DATASET_ROOT = "/content/drive/MyDrive/datasets"\n'
            'DRIVE_MVTEC_AD2_DIR = f"{DRIVE_DATASET_ROOT}/mvtec_ad2"\n'
            'DRIVE_RESULTS_DIR = "/content/drive/MyDrive/lumiguard_results"\n\n'
            "# Experiment settings\n"
            'CONFIG = "configs/mvtec_ad2.yaml"\n'
            "DEV = False  # True = small, CPU-friendly run (dinov2-small, 256 px, 8 test images per category)\n"
            "CPU_FALLBACK = True  # no GPU available -> switch to DEV automatically instead of running for days\n"
            'dev = "--dev" if DEV else ""'
        ),
        _md("## 2. GPU check\nUses the T4 GPU when Colab gives one (Runtime → Change runtime type → T4 GPU). With no GPU "
            "(e.g. the free daily GPU allowance ran out) and `CPU_FALLBACK = True`, it switches to the small `--dev` mode "
            "so every cell still runs on CPU; those outputs go to `results/dev/` and are checks, not final results."),
        _code(
            "import torch\n"
            "GPU = torch.cuda.is_available()\n"
            "if GPU:\n"
            "    print('GPU:', torch.cuda.get_device_name(0), '-> full experiments')\n"
            "elif CPU_FALLBACK:\n"
            "    DEV = True\n"
            "    dev = '--dev'\n"
            "    print('No GPU -> CPU fallback: running in --dev mode (small settings, results/dev/).')\n"
            "    print('For the full runs: Runtime -> Change runtime type -> T4 GPU, then rerun from here.')\n"
            "else:\n"
            "    raise SystemExit('No GPU. Choose Runtime -> Change runtime type -> T4 GPU, or set CPU_FALLBACK = True.')"
        ),
        _md(
            "## 3. Mount Google Drive\n"
            "Mounts your Google Drive at `/content/drive` so datasets live in Drive and results are copied back to Drive."
        ),
        _code("from google.colab import drive\ndrive.mount('/content/drive')"),
        _md(
            "## 3b. Save MVTec AD 2 into Google Drive (run once)\n"
            "Streams each category from the official MVTec mirror straight into `DRIVE_MVTEC_AD2_DIR` in your Google Drive "
            "and unpacks it (no archive is kept). Skips categories already saved in Drive. `sheet_metal` ≈ 1.65 GB, "
            "`walnuts` ≈ 6.3 GB. By downloading you accept the CC BY-NC-SA 4.0 licence (non-commercial use)."
        ),
        _code(
            "import os\n"
            'CATEGORIES = ["sheet_metal", "walnuts"]  # add more later: can, fabric, fruit_jelly, rice, vial, wallplugs\n'
            "DEST = DRIVE_MVTEC_AD2_DIR\n"
            "os.makedirs(DEST, exist_ok=True)\n"
            "for cat in CATEGORIES:\n"
            '    if os.path.isdir(f"{DEST}/{cat}/train"):\n'
            '        print(cat, "already in Drive, skipped")\n'
            "        continue\n"
            '    print("downloading", cat, "...")\n'
            '    !curl -sL https://mvtec-datasets.com/datasets/mvtec_ad2/{cat}.tar.gz | tar -xzf - -C "{DEST}"\n'
            '    print(cat, "done:", os.listdir(f"{DEST}/{cat}"))\n'
            'print("MVTec AD 2 saved in Google Drive at:", DEST)'
        ),
        _md(
            "## 4. Build the LumiGuard codebase in Colab (no GitHub required)\n"
            "Creates `/content/lumiguard` and writes every project file from the code cells below (all the source code is "
            "right here in the notebook). Run them in order."
        ),
        _md(
            "### 4.0 Workspace setup, package metadata, and requirements\n"
            "Creates `/content/lumiguard`, sets up `write_file`, and writes `pyproject.toml` and `requirements.txt`."
        ),
        _hidden_code(
            "Workspace setup — creates /content/lumiguard and write_file()",
            "import os\n"
            "import sys\n"
            "from pathlib import Path\n\n"
            'WORKSPACE = Path("/content/lumiguard")\n'
            "WORKSPACE.mkdir(parents=True, exist_ok=True)\n"
            "os.chdir(WORKSPACE)\n"
            'os.environ["PWD"] = str(WORKSPACE)\n'
            "if str(WORKSPACE) not in sys.path:\n"
            "    sys.path.insert(0, str(WORKSPACE))\n\n"
            "def write_file(rel_path: str, content: str) -> None:\n"
            "    p = WORKSPACE / rel_path\n"
            "    p.parent.mkdir(parents=True, exist_ok=True)\n"
            '    if content.startswith("\\n"):\n'
            "        content = content[1:]\n"
            '    p.write_text(content, encoding="utf-8")\n\n'
            + _write_calls([REPO_ROOT / "pyproject.toml", REPO_ROOT / "requirements.txt"])
            + '\n\nprint("Workspace ready at", WORKSPACE)'
        ),
    ]

    for heading, desc, patterns in GROUPS:
        files = _expand_patterns(patterns)
        cells.append(_md(f"{heading}\n{desc}"))
        title = heading.lstrip("# ").split("(")[0].strip()
        cells.append(_hidden_code(f"{title} — writes {len(files)} files ",
                                  _write_calls(files) + f'\nprint("wrote {len(files)} files")'))

    cells += [
        _md("## 5. Install requirements\nTorch is pre-installed on Colab; pip keeps the matching CUDA build and installs `lumiguard`."),
        _code("!pip install -q -r requirements.txt"),
        _md(
            "## 6. Configure Google Drive dataset address\n"
            "Points `LUMIGUARD_DATA_ROOT`, `LUMIGUARD_MVTEC_AD2_ROOT`, the Colab workspace YAML configs, and `data/` "
            "directly to your Google Drive dataset address, then lists the available MVTec AD 2 categories."
        ),
        _code(
            "import json\n"
            "import os\n"
            "import re\n"
            "from pathlib import Path\n\n"
            "os.makedirs(DRIVE_DATASET_ROOT, exist_ok=True)\n"
            'os.environ["LUMIGUARD_DATA_ROOT"] = DRIVE_DATASET_ROOT\n'
            'os.environ["LUMIGUARD_MVTEC_AD2_ROOT"] = DRIVE_MVTEC_AD2_DIR\n\n'
            "targets = {\n"
            '    "configs/base.yaml": DRIVE_MVTEC_AD2_DIR,\n'
            '    "configs/mvtec_ad2.yaml": DRIVE_MVTEC_AD2_DIR,\n'
            '    "configs/datasets/mvtec_ad.yaml": f"{DRIVE_DATASET_ROOT}/mvtec_ad",\n'
            '    "configs/datasets/visa.yaml": f"{DRIVE_DATASET_ROOT}/visa",\n'
            '    "configs/datasets/m2ad.yaml": f"{DRIVE_DATASET_ROOT}/m2ad",\n'
            '    "configs/datasets/own.yaml": f"{DRIVE_DATASET_ROOT}/own",\n'
            "}\n"
            "for rel, target in targets.items():\n"
            '    p = Path("/content/lumiguard") / rel\n'
            '    txt = p.read_text(encoding="utf-8")\n'
            '    txt = re.sub(r"^(\\s*data_root:\\s*).*$", lambda m: f"{m.group(1)}{json.dumps(DRIVE_DATASET_ROOT)}", txt, flags=re.MULTILINE)\n'
            '    txt = re.sub(r"^(\\s*root:\\s*).*$", lambda m, t=target: f"{m.group(1)}{json.dumps(t)}", txt, flags=re.MULTILINE)\n'
            '    p.write_text(txt, encoding="utf-8")\n\n'
            '!rm -f data && rm -rf data && ln -s "$DRIVE_DATASET_ROOT" data\n'
            'print("Google Drive dataset root:", DRIVE_DATASET_ROOT)\n'
            'print("MVTec AD 2 Drive address: ", DRIVE_MVTEC_AD2_DIR)\n'
            '!python -m lumiguard.data.mvtec_ad2 --list --root "$DRIVE_MVTEC_AD2_DIR"'
        ),
        _md("### Results go straight to Google Drive (resume after a disconnect)\n"
            "`results/runs/` (one CSV per finished run) is a link into `DRIVE_RESULTS_DIR/runs`, so every run is in Drive "
            "the moment it finishes. With `LUMIGUARD_RESUME=1` a run whose CSV is already there is skipped: after a "
            "disconnect just run the notebook again and it continues where it stopped. To redo a run, delete its CSV in Drive."),
        _code(
            'os.environ["LUMIGUARD_RESUME"] = "1"\n'
            '!mkdir -p "$DRIVE_RESULTS_DIR/runs" "$DRIVE_RESULTS_DIR/dev/runs" results/dev\n'
            "# bring back LOG.md, tables, etc. from earlier sessions, then link the run folders into Drive\n"
            '!rsync -a --exclude raw --exclude runs "$DRIVE_RESULTS_DIR/" results/\n'
            "# runs finished earlier in this Colab session (before this cell existed) are copied into Drive first\n"
            '!for d in runs dev/runs; do if [ -d "results/$d" ] && [ ! -L "results/$d" ]; then cp -n results/$d/*.csv "$DRIVE_RESULTS_DIR/$d/" 2>/dev/null; fi; done; true\n'
            '!rm -rf results/runs results/dev/runs && ln -s "$DRIVE_RESULTS_DIR/runs" results/runs && ln -s "$DRIVE_RESULTS_DIR/dev/runs" results/dev/runs\n'
            '!echo "finished runs already in Drive:" $(ls "$DRIVE_RESULTS_DIR/runs" | wc -l) "(full)," $(ls "$DRIVE_RESULTS_DIR/dev/runs" | wc -l) "(dev)"'
        ),
        _md("### Show results in this notebook\nDefines `show_results()`: after every job cell it prints the AU-PRO@0.3 and "
            "image AUROC of every finished run as a table (rows = method, k, seed; columns = category x lighting)."),
        _code(
            "import glob\n"
            "import pandas as pd\n"
            "from IPython.display import display, Markdown\n\n"
            "def show_results(metric_list=(\"au_pro_03\", \"image_auroc\")):\n"
            "    root = \"results/dev\" if DEV else \"results\"\n"
            "    files = sorted(glob.glob(f\"{root}/runs/*.csv\"))\n"
            "    if not files:\n"
            "        print(\"no finished runs yet in\", root)\n"
            "        return\n"
            "    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)\n"
            "    df = df[df[\"lighting\"].isin([\"regular\", \"changed\", \"all\"])]\n"
            "    for m in metric_list:\n"
            "        t = df.pivot_table(index=[\"method\", \"k_shot\", \"seed\"], columns=[\"category\", \"lighting\"], values=m)\n"
            "        display(Markdown(f\"**{m}** ({len(files)} runs, {root}/runs)\"))\n"
            "        display(t.round(3))\n\n"
            "show_results()"
        ),
        _md("## 7. Run the tests\nQuick sanity check (CPU, synthetic data)."),
        _code("!python -m pytest -q"),
        _md("## 8. Run the experiments\nEach cell below is one job. Every finished run is saved to Drive at once and skipped if the notebook is run again, so after a disconnect simply rerun. A progress bar shows the images being scored; the results table appears under each cell when it finishes.\n\nRough T4 times: one run ≈ 5–10 min (both categories). Baselines = 18 runs, single-branch = 2, full = 1, ablation `01 07` = 18 (the DINO-only ones and k=4 seed 0 are reused), timing = 10 (several reused)."),
        _code(
            'dev = "--dev" if DEV else ""\n'
            "# Baselines (M1.T4)\n"
            '!python scripts/run_baselines.py --data-config "$CONFIG" --k 1 4 16 --seeds 0 1 2 $dev'
            + SAVE + SHOW
        ),
        _md("### Single-branch runs (M2.T4)\nRun this cell for texture-only and DINO-on-R baselines."),
        _code(
            "# Single-branch runs (M2.T4)\n"
            '!python -m lumiguard.eval.run_eval --data-config "$CONFIG" --config configs/ablation/03_texture_only.yaml $dev\n'
            '!python -m lumiguard.eval.run_eval --data-config "$CONFIG" --config configs/ablation/02_dino_on_R.yaml $dev'
            + SAVE + SHOW
        ),
        _md("### Full LumiGuard (M3.T4)\nRun this cell for full LumiGuard evaluation."),
        _code(
            "# Full LumiGuard (M3.T4)\n"
            '!python -m lumiguard.eval.run_eval --data-config "$CONFIG" --config configs/ablation/07_full.yaml $dev'
            + SAVE + SHOW
        ),
        _md("### Ablation (M4.T2)\nRun quick comparison first (`01` vs `07`), or uncomment the full 9-config sweep."),
        _code(
            "# Ablation (M4.T2): DINO-only vs full LumiGuard for k 1/4/16 x seeds 0/1/2 (finished runs are reused)\n"
            '!python scripts/run_ablation.py --data-config "$CONFIG" --only 01 07 $dev\n'
            '# !python scripts/run_ablation.py --data-config "$CONFIG" $dev   # full: 9 configs x k 1/4/16 x seeds 0/1/2'
            + SAVE + SHOW
        ),
        _md("### Timing (M4.T4) and MVTec AD 2 export (M4.T3)\nMeasure per-stage runtime/memory and export private split predictions."),
        _code(
            "# Timing (M4.T4) and MVTec AD 2 export (M4.T3)\n"
            '!python scripts/run_ablation.py --data-config "$CONFIG" --timing $dev\n'
            '!python scripts/export_mvtec_ad2.py --data-config "$CONFIG" --config configs/ablation/07_full.yaml $dev'
            + SAVE
        ),
        _md("## 8b. Tables and figures\nBuilds `results/main_table.csv`, the LaTeX tables, and every figure from the CSVs written above, and shows them all right here."),
        _code(
            "!python scripts/make_tables.py $dev\n"
            '!python scripts/make_figures.py --data-config "$CONFIG" --all $dev\n'
            'out_res = "results/dev" if DEV else "results"\n'
            "!ls -la $out_res/figures $out_res/tables\n"
            "from IPython.display import Image\n"
            "for md in sorted(glob.glob(f\"{out_res}/tables/*.md\")):\n"
            "    display(Markdown(open(md).read()))\n"
            "for png in sorted(glob.glob(f\"{out_res}/figures/*.png\")):\n"
            "    print(png)\n"
            "    display(Image(png, width=900))"
            + SAVE
        ),
        _md("## 8c. Demo (optional)\nSelf-test of the Gradio demo; for the web UI run `!python demo/app.py --share` and open the printed public link."),
        _code("!python demo/app.py --selftest"),
        _md("## 9. Copy results back to Google Drive\nEvery job cell above already saves `results/` to `DRIVE_RESULTS_DIR` when it finishes (score maps in `results/raw/` stay on the Colab disk). Run this to save again and list what is in Drive."),
        _code(
            '!mkdir -p "$DRIVE_RESULTS_DIR"\n'
            '!rsync -a --exclude raw results/ "$DRIVE_RESULTS_DIR/"\n'
            '!ls -la "$DRIVE_RESULTS_DIR"'
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    """Write ``notebooks/colab_runner.ipynb`` with all repo files embedded and Drive paths configured."""
    nb = build_notebook()
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_NB} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
