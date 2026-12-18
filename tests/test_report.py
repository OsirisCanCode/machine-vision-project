"""Bookkeeping helpers: LOG.md lines, BLOCKED.md items, results directory."""

from pathlib import Path

from lumiguard.config import load_config, results_dir
from lumiguard.report import LOG_COLUMNS, append_blocked, append_log


def test_append_log_line(tmp_path: Path) -> None:
    log = tmp_path / "LOG.md"
    line = append_log("cfg.yaml", "walnuts", "changed", {"image_auroc": 0.91234, "pixel_auroc": float("nan")}, 12.34, log)
    parts = [p.strip() for p in line.split("|")]
    assert len(parts) == len(LOG_COLUMNS)
    assert parts[3:5] == ["walnuts", "changed"] and parts[5] == "0.9123" and parts[6] == "nan" and parts[-1] == "12.3"
    assert log.read_text().strip() == line


def test_append_blocked_once(tmp_path: Path) -> None:
    p = tmp_path / "BLOCKED.md"
    for _ in range(2):
        append_blocked("Do X", "because", ["step one", "step two"], "`run me`", p)
    text = p.read_text()
    assert text.count("## Do X") == 1 and "1. step one" in text and "`run me`" in text


def test_results_dir_dev_split() -> None:
    assert results_dir(load_config()).name == "results"
    assert results_dir(load_config(dev=True)).parts[-2:] == ("results", "dev")
