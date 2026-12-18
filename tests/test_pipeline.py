"""End-to-end pipeline tests on synthetic images (CPU)."""

from pathlib import Path

import numpy as np
import pytest

from lumiguard.config import load_config
from lumiguard.data.synthetic import SyntheticDataset
from lumiguard.eval.metrics import image_auroc
from lumiguard.pipeline import LumiGuard

FAST = {"data": {"image_size": 96}, "relight": {"n_copies": 1}, "gate": {"epochs": 3, "n_pseudo_per_image": 1},
        "memory": {"coreset_ratio": 0.5}, "features": {"dino": {"batch_size": 8}}}


def _data():
    ds = SyntheticDataset(image_size=96)
    train = [ds.load(r)["image"] for r in ds.records("synthetic_a", "train")[:4]]
    val = [ds.load(r)["image"] for r in ds.records("synthetic_a", "validation")[:2]]
    test = [ds.load(r) for r in ds.records("synthetic_a", "test")[:8]]  # 4 good + 4 defect
    return train, val, test


def _dino():
    from lumiguard.features.dino import DinoExtractor

    try:
        return DinoExtractor("facebook/dinov2-small", [8, 11], input_size=224, device="cpu", batch_size=8)
    except Exception as err:
        pytest.skip(f"dinov2-small not available ({type(err).__name__})")


def test_full_pipeline_end_to_end(tmp_path: Path) -> None:
    cfg = load_config(data_path="configs/dev.yaml", overrides={**FAST, "fusion": {"mode": "learned"}})
    train, val, test = _data()
    model = LumiGuard(cfg, "cpu", dino=_dino()).fit(train, val, figure_dir=tmp_path)
    assert list(tmp_path.glob("gate_*.png"))
    preds = [model.predict(it["image"]) for it in test]
    labels = [it["label"] for it in test]
    assert sum(labels) == 4
    assert image_auroc(labels, [p["image_score"] for p in preds]) > 0.8
    p = preds[1]
    assert p["anomaly_map"].shape == (96, 96) and p["gate_map"].shape == model.grid
    assert p["decision"] in ("PASS", "FAIL") and isinstance(p["defects"], list)
    assert {"dino_ms", "texture_ms", "knn_gate_ms", "total_ms"} <= set(p["timings_ms"])
    # save / load round trip gives the same map (DINO weights re-loaded)
    model.save(tmp_path / "m.pt")
    again = LumiGuard.load(tmp_path / "m.pt", "cpu")
    assert np.allclose(again.predict(test[1]["image"])["anomaly_map"], p["anomaly_map"], atol=1e-4)


def test_texture_only_no_dino_and_no_val() -> None:
    cfg = load_config(data_path="configs/dev.yaml", overrides={**FAST, "fusion": {"mode": "B_only"},
                                                                "relight": {"enabled": False}})
    train, _, test = _data()
    model = LumiGuard(cfg, "cpu").fit(train)  # leave-one-image-out normalisation and thresholds
    assert model.dino is None and model.grid == (16, 16)
    scores = [model.predict(it["image"])["image_score"] for it in test]
    assert image_auroc([it["label"] for it in test], scores) > 0.8
    assert np.isfinite(model.pixel_threshold) and model.memory_mb() > 0
