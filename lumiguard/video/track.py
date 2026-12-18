"""Extension: tracking defects over video frames.

Per frame the detector gives defect centroids (e.g. from ``postprocess.measure.find_defects``). Each track
has a constant-velocity ``cv2.KalmanFilter`` (state x, y, vx, vy; measurement x, y). The predicted position of a
track is the Farneback optical flow (``cv2.calcOpticalFlowFarneback``) of its last position when a previous
frame is available, otherwise the Kalman prediction. Detections are matched greedily to the nearest predicted
track within ``max_dist`` pixels. A defect is **confirmed** only once it has been seen in at least
``min_frames`` frames; a track is dropped after ``max_missed`` frames without a match.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


def make_kalman(x: float, y: float, dt: float = 1.0) -> cv2.KalmanFilter:
    """Constant-velocity Kalman filter started at (x, y) with zero velocity."""
    kf = cv2.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.0
    kf.errorCovPost = np.eye(4, dtype=np.float32) * 10.0
    kf.statePost = np.array([[x], [y], [0], [0]], np.float32)
    return kf


@dataclass
class Track:
    """One tracked defect."""

    id: int
    kf: cv2.KalmanFilter
    hits: int = 1
    missed: int = 0
    history: list[tuple[float, float]] = field(default_factory=list)

    @property
    def position(self) -> tuple[float, float]:
        """Current filtered position (x, y)."""
        s = self.kf.statePost
        return float(s[0, 0]), float(s[1, 0])


def _gray_u8(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame.astype(np.float32), cv2.COLOR_RGB2GRAY)
    if frame.dtype != np.uint8:
        frame = np.clip(frame * 255, 0, 255).astype(np.uint8)
    return frame


class DefectTracker:
    """Multi-defect tracker (see module docstring).

    Args:
        min_frames: frames a defect must be seen in before it is confirmed (default 3).
        max_dist: largest distance (px) between a prediction and a detection to match them.
        max_missed: frames without a match before a track is removed.
        use_flow: predict with optical flow when the previous frame is known.
    """

    def __init__(self, min_frames: int = 3, max_dist: float = 25.0, max_missed: int = 2, use_flow: bool = True) -> None:
        self.min_frames = min_frames
        self.max_dist = max_dist
        self.max_missed = max_missed
        self.use_flow = use_flow
        self.tracks: list[Track] = []
        self.prev: np.ndarray | None = None
        self._next_id = 1

    def _predict(self, frame: np.ndarray) -> list[tuple[float, float]]:
        flow = None
        if self.use_flow and self.prev is not None and self.prev.shape == frame.shape:
            flow = cv2.calcOpticalFlowFarneback(self.prev, frame, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        preds = []
        for t in self.tracks:
            kp = t.kf.predict()
            if flow is not None:
                x, y = t.position
                h, w = frame.shape
                xi, yi = int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1))
                dx, dy = flow[yi, xi]
                preds.append((x + float(dx), y + float(dy)))
            else:
                preds.append((float(kp[0, 0]), float(kp[1, 0])))
        return preds

    def update(self, frame: np.ndarray, detections: list[tuple[float, float]]) -> list[dict]:
        """Process one frame.

        Args:
            frame: (H, W) or (H, W, 3) image (uint8 or float in [0, 1]).
            detections: defect centroids (x, y) found in this frame.
        Returns:
            list of ``{id, position (x, y), hits, confirmed}`` for every live track.
        """
        gray = _gray_u8(frame)
        preds = self._predict(gray)
        unmatched = set(range(len(detections)))
        pairs = sorted(
            ((np.hypot(px - dx, py - dy), ti, di) for ti, (px, py) in enumerate(preds)
             for di, (dx, dy) in enumerate(detections)), key=lambda p: p[0])
        used_t: set[int] = set()
        for d, ti, di in pairs:
            if d > self.max_dist or ti in used_t or di not in unmatched:
                continue
            t = self.tracks[ti]
            t.kf.correct(np.array([[detections[di][0]], [detections[di][1]]], np.float32))
            t.hits += 1
            t.missed = 0
            used_t.add(ti)
            unmatched.discard(di)
        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        for di in sorted(unmatched):
            x, y = detections[di]
            self.tracks.append(Track(self._next_id, make_kalman(x, y)))
            self._next_id += 1
        for t in self.tracks:
            t.history.append(t.position)
        self.prev = gray
        return [{"id": t.id, "position": t.position, "hits": t.hits, "confirmed": t.hits >= self.min_frames}
                for t in self.tracks]

    def confirmed(self) -> list[Track]:
        """Tracks seen in at least ``min_frames`` frames."""
        return [t for t in self.tracks if t.hits >= self.min_frames]
