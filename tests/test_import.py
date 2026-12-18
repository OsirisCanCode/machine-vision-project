"""Smoke test: the package and its sub-packages import."""

import importlib


def test_import_package() -> None:
    for name in [
        "lumiguard",
        "lumiguard.data",
        "lumiguard.preprocess",
        "lumiguard.features",
        "lumiguard.memory",
        "lumiguard.gate",
        "lumiguard.postprocess",
        "lumiguard.eval",
        "lumiguard.video",
    ]:
        assert importlib.import_module(name) is not None
