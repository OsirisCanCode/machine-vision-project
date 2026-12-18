"""Registration tests: re-align a rotated + shifted image; identity fallback."""

import cv2
import numpy as np

from lumiguard.preprocess.register import orient, register


def _scene(size: int = 256) -> np.ndarray:
    rng = np.random.default_rng(0)
    img = np.full((size, size, 3), 0.2, np.float32)
    for _ in range(40):  # random rectangles and circles = many corners
        x, y = rng.integers(10, size - 40, 2)
        c = tuple(float(v) for v in rng.random(3))
        if rng.random() < 0.5:
            cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(8, 30)), int(y + rng.integers(8, 30))), c, -1)
        else:
            cv2.circle(img, (int(x), int(y)), int(rng.integers(4, 14)), c, -1)
    return img


def test_register_rotated_shifted() -> None:
    ref = _scene()
    h, w = ref.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 10, 1.0)
    M[:, 2] += (8, -5)
    moved = cv2.warpAffine(ref, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    warped, H, n = register(moved, ref)
    assert n >= 15
    # mean pixel error of the estimated mapping on a grid of points in the central region
    ys, xs = np.mgrid[40:216:16, 40:216:16]
    pts = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float64)
    moved_pts = (M @ np.c_[pts, np.ones(len(pts))].T).T  # where ref points went in the moved image
    back = cv2.perspectiveTransform(moved_pts.reshape(-1, 1, 2), H).reshape(-1, 2)
    assert np.linalg.norm(back - pts, axis=1).mean() < 2.0


def test_register_identity_fallback() -> None:
    ref = np.full((64, 64, 3), 0.5, np.float32)  # no features at all
    img = np.random.default_rng(0).random((64, 64, 3)).astype(np.float32) * 0.01 + 0.5
    warped, H, n = register(img, ref)
    assert np.allclose(H, np.eye(3)) and n < 15
    assert warped.shape == ref.shape


def test_orient_rectangle() -> None:
    img = np.zeros((200, 200, 3), np.float32)
    box = cv2.boxPoints(((100, 100), (120, 60), 20)).astype(np.int32)
    cv2.fillPoly(img, [box], (1, 1, 1))
    out, angle = orient(img)
    assert abs(abs(angle) - 20) < 2 or abs(abs(angle) - 70) < 2
    assert out.shape == img.shape
