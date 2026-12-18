"""Video tracking on a synthetic moving defect over a moving textured background."""

import cv2
import numpy as np
import pytest

from lumiguard.video.track import DefectTracker


def _frames(n: int = 8, v: tuple[int, int] = (4, 2), size: int = 128):
    """Texture and a dark blob both move by ``v`` px per frame (like parts on a conveyor)."""
    rng = np.random.default_rng(0)
    big = cv2.GaussianBlur(rng.random((size * 2, size * 2)).astype(np.float32), (0, 0), 2)
    big = (big - big.min()) / (big.max() - big.min()) * 0.6 + 0.2
    frames, centers = [], []
    for i in range(n):
        x0, y0 = 60 - v[0] * i, 60 - v[1] * i  # crop window moves the other way -> content moves by +v
        f = big[y0:y0 + size, x0:x0 + size].copy()
        c = (30 + v[0] * i, 40 + v[1] * i)
        cv2.circle(f, c, 6, 0.0, -1)
        frames.append(f)
        centers.append(c)
    return frames, centers


@pytest.mark.parametrize("use_flow", [True, False])
def test_moving_defect_confirmed_after_3_frames(use_flow: bool) -> None:
    frames, centers = _frames()
    tr = DefectTracker(min_frames=3, max_dist=12, use_flow=use_flow)
    ids = []
    for i, (f, c) in enumerate(zip(frames, centers)):
        dets = [tuple(float(v) for v in c)]
        if i == 2:
            dets.append((100.0, 100.0))  # one-frame false alarm
        out = tr.update(f, dets)
        real = min(out, key=lambda t: np.hypot(t["position"][0] - c[0], t["position"][1] - c[1]))
        ids.append(real["id"])
        assert real["confirmed"] == (i >= 2)
    assert len(set(ids)) == 1  # the same id throughout
    conf = tr.confirmed()
    assert len(conf) == 1 and conf[0].hits == len(frames)  # the one-frame false alarm is never confirmed


def test_lost_track_is_dropped() -> None:
    frames, centers = _frames(4)
    tr = DefectTracker(max_missed=1)
    tr.update(frames[0], [centers[0]])
    tr.update(frames[1], [])
    tr.update(frames[2], [])
    assert tr.tracks == []
