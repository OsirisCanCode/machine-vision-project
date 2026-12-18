"""Where the code is allowed to run.

Experiments (evaluation, baselines, ablation, export, figures, demo) run **only in Google Colab**. Every such
script calls ``require_colab()`` at the start of ``main()``; outside Colab it prints how to run it in Colab and
exits. The unit tests (``pytest``) and light helpers (``python -m lumiguard.data.mvtec_ad2 --list``,
``scripts/make_tables.py``) are not guarded.

Override (only for debugging the code itself): set the environment variable ``LUMIGUARD_ALLOW_LOCAL=1``.
"""

from __future__ import annotations

import os
import sys

NOTEBOOK = "notebooks/colab_runner.ipynb"


def in_colab() -> bool:
    """True when running inside a Google Colab runtime."""
    if "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") is not None:
        return True
    try:
        import google.colab  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return False


def require_colab(script: str) -> None:
    """Exit with a message unless running in Colab (or ``LUMIGUARD_ALLOW_LOCAL=1`` is set)."""
    if in_colab() or os.environ.get("LUMIGUARD_ALLOW_LOCAL") == "1":
        return
    print(f"[{script}] This project's experiments run only in Google Colab (GPU).\n"
          f"Open {NOTEBOOK} in Colab (File -> Open notebook -> GitHub -> OsirisCanCode/machine-vision-project),\n"
          f"choose a GPU runtime and run the cells there. To debug locally anyway: LUMIGUARD_ALLOW_LOCAL=1.",
          file=sys.stderr)
    sys.exit(2)
