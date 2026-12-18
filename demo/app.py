"""LumiGuard Gradio demo.

    python demo/app.py                 # opens the web UI (http://127.0.0.1:7860)
    python demo/app.py --selftest      # fit + predict on synthetic images, no browser

Tab "Teach": upload 2–16 normal images -> fit LumiGuard (and a DINO-only model for comparison); the fitted
model is cached in ``demo/model_cache/``. Tab "Inspect": webcam snapshot or upload -> original, L, R, anomaly
heatmap with defects, gate map, defect table (area), PASS/FAIL. Threshold slider scales the thresholds that
were chosen on the normal images; a toggle switches between LumiGuard and DINO-only.

Runs on a laptop CPU with ``facebook/dinov2-small`` at 448 px.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lumiguard.config import deep_merge, load_config  # noqa: E402
from lumiguard.pipeline import LumiGuard  # noqa: E402
from lumiguard.postprocess.maps import binarize, morphology  # noqa: E402
from lumiguard.postprocess.measure import decide, draw_overlay, find_defects  # noqa: E402

CACHE = ROOT / "demo" / "model_cache"
DEMO_OVERRIDES = {
    "device": "cpu",
    "data": {"image_size": 448},
    "features": {"dino": {"backbone": "facebook/dinov2-small", "input_size": 448, "batch_size": 4}},
    "relight": {"n_copies": 4},
    "gate": {"epochs": 10, "n_pseudo_per_image": 2},
}


def demo_config() -> dict[str, Any]:
    """Full LumiGuard config for the demo (CPU, dinov2-small, 448 px)."""
    return load_config(ROOT / "configs/ablation/07_full.yaml", overrides=DEMO_OVERRIDES)


def to_float_rgb(img: np.ndarray, size: int) -> np.ndarray:
    """uint8/float image (H, W, 3 or 4) -> float32 RGB (size, size, 3) in [0, 1]."""
    img = np.asarray(img)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, -1)
    img = img[..., :3]
    if img.dtype != np.float32 or img.max() > 1.0:
        img = img.astype(np.float32) / 255.0
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)


class DemoState:
    """Holds the fitted LumiGuard and DINO-only models (they share one DINO extractor)."""

    def __init__(self) -> None:
        self.cfg = demo_config()
        self.models: dict[str, LumiGuard] = {}

    def teach(self, images: list[np.ndarray]) -> str:
        """Fit both models on normal images (float32 (H, W, 3)). Returns a status message."""
        if len(images) < 2:
            return "Please upload at least 2 normal images (up to 16)."
        images = images[:16]
        size = self.cfg["data"]["image_size"]
        imgs = [to_float_rgb(im, size) for im in images]
        # >= 4 images: hold out a quarter as validation normals; otherwise leave-one-image-out
        n_val = len(imgs) // 4 if len(imgs) >= 4 else 0
        train, val = imgs[: len(imgs) - n_val], (imgs[len(imgs) - n_val:] or None)
        t0 = time.perf_counter()
        full = LumiGuard(self.cfg, "cpu").fit(train, val)
        dino_cfg = deep_merge(self.cfg, {"fusion": {"mode": "A_only"}, "relight": {"enabled": False}})
        dino_only = LumiGuard(dino_cfg, "cpu", dino=full.dino).fit(train, val)
        self.models = {"LumiGuard": full, "DINO-only": dino_only}
        CACHE.mkdir(parents=True, exist_ok=True)
        full.save(CACHE / "lumiguard.pt")
        dino_only.save(CACHE / "dino_only.pt")
        return (f"Fitted on {len(train)} normal images ({len(val or [])} held out for thresholds) in "
                f"{time.perf_counter() - t0:.1f} s. Model cached in {CACHE.relative_to(ROOT)}/.")

    def load_cached(self) -> bool:
        """Load models cached by a previous ``teach``. Returns True if both were found."""
        if (CACHE / "lumiguard.pt").exists() and (CACHE / "dino_only.pt").exists():
            full = LumiGuard.load(CACHE / "lumiguard.pt", "cpu")
            dino_only = LumiGuard.load(CACHE / "dino_only.pt", "cpu")
            self.models = {"LumiGuard": full, "DINO-only": dino_only}
            return True
        return False

    def inspect(self, image: np.ndarray, threshold_scale: float = 1.0, method: str = "LumiGuard") -> dict[str, Any]:
        """Run one model on one image; thresholds = fitted thresholds x ``threshold_scale``."""
        if method not in self.models:
            raise RuntimeError("Teach the model first (tab 'Teach').")
        m = self.models[method]
        img = to_float_rgb(image, self.cfg["data"]["image_size"])
        p = m.predict(img, postprocess=False)
        pp = m.cfg["postprocess"]
        pix_thr = m.pixel_threshold * threshold_scale if m.pixel_threshold > 0 else m.pixel_threshold / threshold_scale
        img_thr = m.image_threshold * threshold_scale if m.image_threshold > 0 else m.image_threshold / threshold_scale
        binary = morphology(binarize(p["anomaly_map"], pix_thr, pp["threshold_method"]), pp["morph_kernel"])
        defects = find_defects(binary, p["anomaly_map"], pp.get("mm_per_px"), pp.get("min_area_px", 1))
        p.update({"img": img, "binary": binary, "defects": defects, "decision": decide(p["image_score"], img_thr),
                  "overlay": draw_overlay(img, p["anomaly_map"], defects, vmin=pix_thr * 0.5 if pix_thr > 0 else None)})
        return p


def _gray_u8(x: np.ndarray) -> np.ndarray:
    x = (x - x.min()) / max(float(x.max() - x.min()), 1e-8)
    return (x * 255).astype(np.uint8)


def _gate_u8(w: np.ndarray, size: int) -> np.ndarray:
    w = cv2.resize(np.clip(w, 0, 1).astype(np.float32), (size, size), interpolation=cv2.INTER_NEAREST)
    return cv2.applyColorMap((w * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[..., ::-1]


def build_ui(state: DemoState):  # pragma: no cover - UI wiring
    """Gradio Blocks UI."""
    import gradio as gr

    def teach(files):
        if not files:
            return "Please upload normal images."
        imgs = [cv2.cvtColor(cv2.imread(f if isinstance(f, str) else f.name), cv2.COLOR_BGR2RGB) for f in files]
        return state.teach(imgs)

    def inspect(image, scale, method):
        if image is None:
            return [None] * 5 + [[], "Upload or capture an image."]
        p = state.inspect(image, scale, method)
        rows = [[d["id"], d["area_px"], d["area_mm2"], round(d["max_score"], 3), str(d["bbox"])] for d in p["defects"]]
        verdict = f"{p['decision']}  (image score {p['image_score']:.2f}, {p['timings_ms']['total_ms']:.0f} ms)"
        return ((p["img"] * 255).astype(np.uint8), _gray_u8(np.log(p["L"])), _gray_u8(p["R"]), p["overlay"],
                _gate_u8(p["gate_map"], p["img"].shape[0]), rows, verdict)

    with gr.Blocks(title="LumiGuard") as ui:
        gr.Markdown("# LumiGuard — few-shot defect detection that survives lighting changes")
        with gr.Tab("Teach"):
            files = gr.File(file_count="multiple", file_types=["image"], label="2–16 normal (defect-free) images")
            btn = gr.Button("Fit")
            status = gr.Textbox(label="Status", value="Cached model loaded." if state.models else "Not fitted yet.")
            btn.click(teach, files, status)
        with gr.Tab("Inspect"):
            with gr.Row():
                inp = gr.Image(sources=["upload", "webcam"], type="numpy", label="Image to inspect")
                with gr.Column():
                    scale = gr.Slider(0.5, 3.0, value=1.0, step=0.05, label="Threshold scale (× fitted threshold)")
                    method = gr.Radio(["LumiGuard", "DINO-only"], value="LumiGuard", label="Method")
                    go = gr.Button("Inspect")
                    verdict = gr.Textbox(label="Decision")
            with gr.Row():
                o_img, o_L, o_R = gr.Image(label="Original"), gr.Image(label="Illumination L (log)"), gr.Image(label="Reflectance R")
            with gr.Row():
                o_heat, o_gate = gr.Image(label="Anomaly heatmap + defects"), gr.Image(label="Gate w (yellow = DINO, purple = texture)")
            table = gr.Dataframe(headers=["id", "area_px", "area_mm2", "max_score", "bbox (x, y, w, h)"], label="Defects")
            go.click(inspect, [inp, scale, method], [o_img, o_L, o_R, o_heat, o_gate, table, verdict])
    return ui


def selftest() -> int:
    """Fit + predict on synthetic images without a browser. Returns a process exit code."""
    from lumiguard.data.synthetic import SyntheticDataset

    ds = SyntheticDataset(image_size=448)
    normals = [ds.load(r)["image"] for r in ds.records("synthetic_a", "train")[:4]]
    tests = [ds.load(r) for r in ds.records("synthetic_a", "test")[:4]]
    state = DemoState()
    print("[selftest]", state.teach([(im * 255).astype(np.uint8) for im in normals]))
    times, ok = [], True
    for it in tests:
        for method in ("LumiGuard", "DINO-only"):
            t0 = time.perf_counter()
            p = state.inspect((it["image"] * 255).astype(np.uint8), 1.0, method)
            dt = time.perf_counter() - t0
            if method == "LumiGuard":
                times.append(dt)
            print(f"[selftest] {method:9s} label={it['label']} lighting={it['lighting']:8s} -> {p['decision']} "
                  f"score={p['image_score']:.2f} defects={len(p['defects'])} time={dt * 1000:.0f} ms")
            ok &= p["overlay"].shape == (448, 448, 3) and p["gate_map"].ndim == 2
    print(f"[selftest] LumiGuard mean time per 448 px image (CPU): {np.mean(times) * 1000:.0f} ms")
    reloaded = DemoState()
    ok &= reloaded.load_cached()
    print("[selftest] OK" if ok else "[selftest] FAILED")
    return 0 if ok else 1


def main() -> None:
    """CLI entry point: self-test or launch the web UI."""
    from lumiguard.runtime import require_colab

    require_colab("demo")
    ap = argparse.ArgumentParser(description="LumiGuard demo")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--share", action="store_true", help="create a public Gradio link")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    state = DemoState()
    state.load_cached()
    build_ui(state).launch(share=args.share)


if __name__ == "__main__":
    main()
