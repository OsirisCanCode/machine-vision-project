"""Demo helpers (the full self-test, ``python demo/app.py --selftest``, takes ~15 s and is run separately)."""

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _app():
    spec = importlib.util.spec_from_file_location("demo_app", ROOT / "demo" / "app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_demo_config_and_image_conversion() -> None:
    app = _app()
    cfg = app.demo_config()
    assert cfg["features"]["dino"]["backbone"] == "facebook/dinov2-small" and cfg["fusion"]["mode"] == "learned"
    rgba = np.full((30, 40, 4), 255, np.uint8)
    out = app.to_float_rgb(rgba, 64)
    assert out.shape == (64, 64, 3) and out.dtype == np.float32 and np.isclose(out.max(), 1.0)
    assert app.to_float_rgb(np.zeros((10, 10), np.uint8), 16).shape == (16, 16, 3)


def test_demo_ui_builds() -> None:
    app = _app()
    state = app.DemoState()
    ui = app.build_ui(state)
    assert ui is not None
    assert "at least 2" in state.teach([np.zeros((8, 8, 3), np.uint8)])  # one image is refused
