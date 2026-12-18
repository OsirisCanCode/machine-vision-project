"""Small helpers that write to the project's bookkeeping files (``BLOCKED.md``, ``results/LOG.md``)."""

from __future__ import annotations

import datetime as _dt
import subprocess
from pathlib import Path

from lumiguard.config import REPO_ROOT

LOG_COLUMNS = ["date", "config", "git commit", "category", "lighting", "image_auroc", "pixel_auroc",
               "au_pro_005", "au_pro_03", "f1_max", "ms_per_image"]


def git_commit() -> str:
    """Short hash of HEAD, or ``nogit``."""
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "nogit"


def append_log(config: str, category: str, lighting: str, metrics: dict[str, float], ms_per_image: float,
               log_path: str | Path | None = None) -> str:
    """Append one line to ``results/LOG.md`` and return it. Numbers are formatted with 4 decimals."""
    def fmt(v: float) -> str:
        return "nan" if v is None or v != v else f"{v:.4f}"

    line = " | ".join([
        _dt.datetime.now().strftime("%Y-%m-%d %H:%M"), config, git_commit(), category, lighting,
        fmt(metrics.get("image_auroc")), fmt(metrics.get("pixel_auroc")), fmt(metrics.get("au_pro_005")),
        fmt(metrics.get("au_pro_03")), fmt(metrics.get("f1_max")), f"{ms_per_image:.1f}",
    ])
    path = Path(log_path) if log_path else REPO_ROOT / "results" / "LOG.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    return line


def append_blocked(what: str, why: str, steps: list[str], after: str, path: str | Path | None = None) -> None:
    """Append a human-only item to ``BLOCKED.md`` unless an item with the same title exists."""
    path = Path(path) if path else REPO_ROOT / "BLOCKED.md"
    text = path.read_text(encoding="utf-8") if path.exists() else "# Blocked\n"
    if f"## {what}" in text:
        return
    body = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(steps))
    text += f"\n## {what}\n**Why:** {why}\n\n**Exact steps:**\n{body}\n\n**Command to run afterwards:** {after}\n"
    path.write_text(text, encoding="utf-8")
