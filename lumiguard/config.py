"""Configuration loading: base YAML + override YAML (deep merge) + optional dev overrides.

Configs are plain nested dicts. Use ``load_config`` from scripts and ``add_config_args`` to add the
standard ``--config`` / ``--dev`` CLI flags.
"""

from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_CONFIG = REPO_ROOT / "configs" / "base.yaml"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict: ``base`` with ``override`` merged in recursively.

    Nested dicts are merged key by key; any other value in ``override`` replaces the base value.
    Neither input is modified.
    """
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _apply_drive_roots(cfg: dict[str, Any]) -> dict[str, Any]:
    """Resolve relative ``data/...`` roots from ``LUMIGUARD_DATA_ROOT`` / ``LUMIGUARD_MVTEC_AD2_ROOT`` when set."""
    data_root = os.environ.get("LUMIGUARD_DATA_ROOT")
    mvtec2_root = os.environ.get("LUMIGUARD_MVTEC_AD2_ROOT")
    data_cfg = cfg.get("data", {})
    dataset = data_cfg.get("dataset")
    if data_root:
        if cfg.get("paths", {}).get("data_root") == "data":
            cfg["paths"]["data_root"] = data_root
        raw_root = data_cfg.get("root")
        if dataset != "synthetic" and isinstance(raw_root, str):
            if raw_root == "data":
                data_cfg["root"] = data_root
            elif raw_root.startswith("data/"):
                data_cfg["root"] = str(Path(data_root) / raw_root[len("data/"):])
    if mvtec2_root and dataset == "mvtec_ad2":
        data_cfg["root"] = mvtec2_root
    return cfg


def load_config(
    path: str | Path | None = None,
    dev: bool = False,
    overrides: dict[str, Any] | None = None,
    base_path: str | Path = BASE_CONFIG,
    data_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load ``base.yaml``, merge ``data_path`` (dataset YAML, optional), the YAML at ``path`` (if any),
    then the ``dev`` block, then ``overrides``.

    Args:
        path: optional override YAML (e.g. an ablation config).
        dev: if True, the ``dev:`` block of the merged config is applied on top.
        overrides: optional dict merged last (used by tests and scripts).
        base_path: the base config file.
        data_path: optional dataset YAML (e.g. ``configs/mvtec_ad2.yaml``) merged before ``path``.
    Returns:
        The merged config dict. ``cfg["dev_mode"]`` records whether dev mode was applied and
        ``cfg["config_path"]`` the override path.
    """
    cfg = _read_yaml(base_path)
    if data_path is not None:
        cfg = deep_merge(cfg, _read_yaml(data_path))
    if path is not None:
        cfg = deep_merge(cfg, _read_yaml(path))
    if dev:
        cfg = deep_merge(cfg, cfg.get("dev", {}))
    _apply_drive_roots(cfg)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    cfg["dev_mode"] = bool(dev)
    cfg["config_path"] = str(path) if path is not None else str(base_path)
    cfg["data_config_path"] = str(data_path) if data_path is not None else None
    return cfg


def add_config_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add ``--config`` and ``--dev`` flags to an argparse parser and return it."""
    parser.add_argument("--config", type=str, default=None, help="override YAML on top of base.yaml")
    parser.add_argument("--data-config", type=str, default=None,
                        help="dataset YAML merged before --config (e.g. configs/mvtec_ad2.yaml or configs/dev.yaml)")
    parser.add_argument("--dev", action="store_true", help="small, CPU-only dev mode")
    return parser


def config_from_args(args: argparse.Namespace, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build the config from parsed ``--config`` / ``--data-config`` / ``--dev`` arguments."""
    return load_config(args.config, dev=args.dev, overrides=overrides, data_path=getattr(args, "data_config", None))


def results_dir(cfg: dict[str, Any]) -> Path:
    """Directory for result files: ``paths.results`` or, in ``--dev`` mode, ``paths.results/dev``
    (so smoke-test numbers never mix with real results)."""
    root = REPO_ROOT / cfg["paths"]["results"]
    return root / "dev" if cfg.get("dev_mode") else root


def resolve_device(cfg: dict[str, Any]) -> str:
    """Return the torch device string for ``cfg['device']`` (``auto`` picks cuda > cpu)."""
    dev = cfg.get("device", "auto")
    if dev != "auto":
        return dev
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
