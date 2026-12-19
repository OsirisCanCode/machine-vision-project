"""The Colab runner is self-contained (no GitHub imports), uses Google Drive paths, and matches the repo."""

import ast
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "notebooks" / "colab_runner.ipynb"


def _expected_files() -> dict[str, str]:
    files: dict[str, str] = {}
    for fixed in ("pyproject.toml", "requirements.txt", "demo/app.py"):
        p = ROOT / fixed
        files[fixed] = p.read_text(encoding="utf-8")
    for folder, pat in (("configs", "*.yaml"), ("lumiguard", "*.py"), ("scripts", "*.py"), ("tests", "*.py")):
        for p in sorted((ROOT / folder).rglob(pat)):
            if p.is_file() and "__pycache__" not in p.parts:
                files[p.relative_to(ROOT).as_posix()] = p.read_text(encoding="utf-8")
    return files


def _cell_text(cell: dict) -> str:
    src = cell["source"]
    return "".join(src) if isinstance(src, list) else src


def _extract_embedded_files(cells: list[dict]) -> dict[str, str]:
    embedded: dict[str, str] = {}
    for c in cells:
        if c["cell_type"] != "code":
            continue
        src = _cell_text(c)
        if "write_file(" not in src:
            continue
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "write_file"
                and len(node.args) == 2
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[1], ast.Constant)
            ):
                rel = str(node.args[0].value)
                content = str(node.args[1].value)
                if content.startswith("\n"):
                    content = content[1:]
                embedded[rel] = content
    return embedded


def test_notebook_valid_self_contained_and_explained() -> None:
    if not NB.exists():
        pytest.skip("colab_runner.ipynb not present in runtime workspace")
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert cells and cells[0]["cell_type"] == "markdown"
    for prev, c in zip(cells, cells[1:]):
        if c["cell_type"] == "code":
            assert prev["cell_type"] == "markdown", "code cell without an explanation directly above it"

    non_test_cells = [
        c for prev, c in zip([None] + cells, cells)
        if not (c["cell_type"] == "code" and prev is not None and "4.9 Unit tests" in _cell_text(prev))
    ]
    non_test_text = "\n".join(_cell_text(c) for c in non_test_cells)
    for forbidden in ("REPO_URL", "github.com", "git clone"):
        assert forbidden not in non_test_text.lower() if forbidden.islower() else forbidden not in non_test_text
    assert "DRIVE_DATASET_ROOT" in non_test_text
    assert "DRIVE_MVTEC_AD2_DIR" in non_test_text
    assert "/content/drive/MyDrive" in non_test_text

    expected = _expected_files()
    embedded = _extract_embedded_files(cells)
    assert set(embedded) == set(expected)
    for rel, text in expected.items():
        assert embedded[rel] == text, f"notebook copy of {rel} differs from workspace"
        if not rel.startswith("tests/"):
            assert "github.com" not in text.lower() and "git clone" not in text.lower()


def test_notebook_materializes_and_configures_drive(tmp_path: Path, monkeypatch) -> None:
    if not NB.exists():
        pytest.skip("colab_runner.ipynb not present in runtime workspace")
    nb = json.loads(NB.read_text(encoding="utf-8"))
    embedded = _extract_embedded_files(nb["cells"])
    for rel, content in embedded.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    # Verify Cell 6 Drive-path rewrite logic on the materialised configs
    drive_root = "/content/drive/MyDrive/my_datasets"
    mvtec2_dir = f"{drive_root}/mvtec_ad2"
    monkeypatch.delenv("LUMIGUARD_DATA_ROOT", raising=False)
    monkeypatch.delenv("LUMIGUARD_MVTEC_AD2_ROOT", raising=False)
    cfg_cell = next(
        _cell_text(c)
        for prev, c in zip(nb["cells"], nb["cells"][1:])
        if prev["cell_type"] == "markdown"
        and c["cell_type"] == "code"
        and "Configure Google Drive dataset address" in _cell_text(prev)
    )
    python_lines = [ln for ln in cfg_cell.splitlines() if not ln.lstrip().startswith("!")]
    ns = {"DRIVE_DATASET_ROOT": drive_root, "DRIVE_MVTEC_AD2_DIR": mvtec2_dir}
    code = "\n".join(python_lines).replace('Path("/content/lumiguard")', "tmp_path")
    ns["tmp_path"] = tmp_path
    ns_code = code.replace("os.makedirs(DRIVE_DATASET_ROOT, exist_ok=True)", "")
    exec(ns_code, ns)  # noqa: S102
    assert mvtec2_dir in (tmp_path / "configs" / "mvtec_ad2.yaml").read_text(encoding="utf-8")
    assert mvtec2_dir in (tmp_path / "configs" / "base.yaml").read_text(encoding="utf-8")
    assert f"{drive_root}/visa" in (tmp_path / "configs" / "datasets" / "visa.yaml").read_text(encoding="utf-8")
    import os

    assert os.environ.get("LUMIGUARD_DATA_ROOT") == drive_root
    monkeypatch.setenv("LUMIGUARD_DATA_ROOT", drive_root)
    monkeypatch.setenv("LUMIGUARD_MVTEC_AD2_ROOT", mvtec2_dir)
