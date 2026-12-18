"""Tests for config loading and seeding."""

from pathlib import Path

import numpy as np
import torch
import yaml

from lumiguard.config import deep_merge, load_config
from lumiguard.seed import seed_everything


def test_deep_merge_changes_only_given_keys() -> None:
    base = {"a": 1, "b": {"c": 2, "d": 3}, "e": [1, 2]}
    out = deep_merge(base, {"b": {"c": 20}})
    assert out == {"a": 1, "b": {"c": 20, "d": 3}, "e": [1, 2]}
    assert base["b"]["c"] == 2  # input untouched


def test_override_file_changes_only_given_keys(tmp_path: Path) -> None:
    base = load_config()
    over = tmp_path / "o.yaml"
    over.write_text(yaml.safe_dump({"memory": {"k": 3}}))
    cfg = load_config(over)
    assert cfg["memory"]["k"] == 3
    assert cfg["memory"]["coreset_ratio"] == base["memory"]["coreset_ratio"]
    for key in base:
        if key not in ("memory", "config_path"):
            assert cfg[key] == base[key]


def test_dev_mode_applies_dev_block() -> None:
    cfg = load_config(dev=True)
    assert cfg["features"]["dino"]["backbone"] == "facebook/dinov2-small"
    assert cfg["data"]["image_size"] == 256
    assert cfg["device"] == "cpu"
    assert cfg["dev_mode"] is True


def test_same_seed_same_numbers() -> None:
    g1 = seed_everything(7)
    a = (g1.random(5), np.random.rand(3), torch.rand(3))
    g2 = seed_everything(7)
    b = (g2.random(5), np.random.rand(3), torch.rand(3))
    assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1]) and torch.allclose(a[2], b[2])
