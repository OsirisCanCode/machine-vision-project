"""Evaluation runner test with a tiny fake method on the synthetic dataset (no DINO, fast)."""

from pathlib import Path

import numpy as np

from lumiguard.config import load_config
from lumiguard.eval.run_eval import evaluate, metrics_by_lighting


class DarknessMethod:
    """Scores pixels by distance from the mean colour of the normal images (enough for synthetic defects)."""

    def fit(self, train, val=None):
        self.mean = np.mean([im.mean((0, 1)) for im in train], 0)
        return self

    def predict(self, img):
        m = np.abs(img - self.mean).mean(-1)
        return {"anomaly_map": m.astype(np.float32), "image_score": float(m.max())}


def test_evaluate_writes_rows(tmp_path: Path) -> None:
    cfg = load_config(data_path="configs/dev.yaml", overrides={
        "paths": {"results": str(tmp_path), "raw": str(tmp_path / "raw")}, "data": {"image_size": 48}})
    df = evaluate(cfg, lambda c: DarknessMethod(), "darkness", log=False)
    assert set(df["category"]) == {"synthetic_a", "synthetic_b"}
    assert {"all", "regular", "changed"} <= set(df["lighting"])
    for col in ["image_auroc", "pixel_auroc", "au_pro_005", "au_pro_03", "f1_max", "ms_per_image"]:
        assert col in df.columns
    assert (tmp_path / "runs").exists() and len(list((tmp_path / "raw").rglob("*.npy"))) > 0


def test_metrics_by_lighting_groups() -> None:
    def item(label, light):
        mask = np.zeros((8, 8), np.uint8)
        if label:
            mask[2:4, 2:4] = 1
        return {"label": label, "score": float(label), "mask": mask, "map": mask.astype(float), "lighting": light}

    rows = metrics_by_lighting([item(0, "regular"), item(1, "regular"), item(0, "overexposed"), item(1, "overexposed")])
    names = {r["lighting"] for r in rows}
    assert names == {"all", "regular", "changed", "tag:overexposed"}
    assert all(r["image_auroc"] == 1.0 for r in rows)


def test_evaluate_resume_skips_finished_run(tmp_path: Path, monkeypatch) -> None:
    cfg = load_config(data_path="configs/dev.yaml", overrides={
        "paths": {"results": str(tmp_path), "raw": str(tmp_path / "raw")}, "data": {"image_size": 48}})
    first = evaluate(cfg, lambda c: DarknessMethod(), "darkness", log=False)

    def must_not_run(c):
        raise AssertionError("finished run was repeated")

    monkeypatch.setenv("LUMIGUARD_RESUME", "1")
    again = evaluate(cfg, must_not_run, "darkness", log=False)
    assert len(again) == len(first) and list(again["lighting"]) == list(first["lighting"])
    monkeypatch.delenv("LUMIGUARD_RESUME")
    try:
        evaluate(cfg, must_not_run, "darkness", log=False)
        raise RuntimeError("without LUMIGUARD_RESUME the run must be repeated")
    except AssertionError:
        pass
