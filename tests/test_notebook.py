"""The Colab runner is valid JSON and every code cell is directly preceded by a markdown explanation."""

import json
from pathlib import Path

NB = Path(__file__).resolve().parent.parent / "notebooks" / "colab_runner.ipynb"


def test_notebook_valid_and_explained() -> None:
    nb = json.loads(NB.read_text())
    cells = nb["cells"]
    assert cells and cells[0]["cell_type"] == "markdown"
    for prev, c in zip(cells, cells[1:]):
        if c["cell_type"] == "code":
            assert prev["cell_type"] == "markdown", "code cell without an explanation directly above it"
    assert any("REPO_URL" in "".join(c["source"]) for c in cells)
