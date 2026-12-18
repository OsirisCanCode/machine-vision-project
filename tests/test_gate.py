"""Gate tests on a tiny synthetic task where the reliable branch depends on the lighting shift."""

from pathlib import Path

import numpy as np
import torch

from lumiguard.config import load_config
from lumiguard.gate.model import Gate, fuse, gate_weight, rule_weight
from lumiguard.gate.train import patch_labels, save_gate_heatmaps, train_gate


def _task(n: int = 6000, seed: int = 0):
    """Low shift: DINO (zA) separates classes well, texture (zB) is noisy.
    High shift: zA gives false alarms on normals, zB is reliable. The gate input is the shift."""
    rng = np.random.default_rng(seed)
    shift = rng.random(n) < 0.5
    y = (rng.random(n) < 0.3).astype(np.float32)
    zA = np.where(shift, rng.normal(3, 1, n) + 1.5 * y, rng.normal(0, 1, n) + 4 * y)
    zB = np.where(shift, rng.normal(0, 1, n) + 4 * y, rng.normal(0, 2.0, n) + 1 * y)
    X = np.stack([shift + 0.1 * rng.standard_normal(n), rng.standard_normal(n)], 1).astype(np.float32)
    groups = np.arange(n) // 50
    return X, zA.astype(np.float32), zB.astype(np.float32), y, groups


def test_gate_learns_and_beats_fixed() -> None:
    X, zA, zB, y, g = _task()
    cfg = {"gate": {"hidden": 16, "lr": 1e-2, "epochs": 20, "patience": 5, "batch_size": 512}}
    res = train_gate(X, zA, zB, y, g, cfg, seed=0)
    hist = res["history"]
    assert hist[-1]["train_bce"] < hist[0]["train_bce"]  # loss decreases
    assert res["val_bce"] < res["val_bce_fixed"]  # learned gate beats fixed w = 0.5
    w_low = gate_weight(res["gate"], np.array([[0.0, 0.0]], np.float32))[0]
    w_high = gate_weight(res["gate"], np.array([[1.0, 0.0]], np.float32))[0]
    assert w_low > w_high  # trusts DINO under regular lighting, texture under changed lighting


def test_model_shapes_and_fusions(tmp_path: Path) -> None:
    gate = Gate(30, 32)
    with torch.no_grad():
        w = gate(torch.randn(4, 5, 30))
    assert w.shape == (4, 5) and float(w.min()) >= 0 and float(w.max()) <= 1
    zA, zB = np.ones((2, 2), np.float32), np.zeros((2, 2), np.float32)
    assert np.allclose(fuse(zA, zB, 0.5), 0.5)
    assert np.isclose(rule_weight(np.array(0.0)), 0.5) and rule_weight(np.array(5.0)) < 0.01
    mask = np.zeros((32, 32), np.uint8)
    mask[:16, :16] = 1
    mask[16:20, 16:32] = 1
    lab = patch_labels(mask, (2, 2))
    assert lab[0, 0] == 1 and lab[0, 1] == 0 and lab[1, 1] == -1
    paths = save_gate_heatmaps([np.zeros((16, 16, 3))], [np.full((4, 4), 0.3)], tmp_path)
    assert paths[0].exists()
