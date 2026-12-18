"""Evaluation metrics: image/pixel AUROC, AU-PRO, F1-max, SegF1.

Shapes: ``labels`` (N,) int {0,1}; ``scores`` (N,) float; ``masks`` (N, H, W) uint8 {0,1};
``maps`` (N, H, W) float (higher = more anomalous).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.metrics import precision_recall_curve, roc_auc_score


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Image-level AUROC. Returns NaN if only one class is present."""
    labels = np.asarray(labels).ravel()
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, np.asarray(scores).ravel()))


def pixel_auroc(masks: np.ndarray, maps: np.ndarray) -> float:
    """Pixel-level AUROC over all pixels of all images. NaN if no (or only) defect pixels."""
    return image_auroc(np.asarray(masks).ravel(), np.asarray(maps).ravel())


def f1_max(labels: np.ndarray, scores: np.ndarray) -> float:
    """Best F1 over all thresholds (works for images or flattened pixels). NaN if no positives."""
    labels = np.asarray(labels).ravel()
    if labels.sum() == 0:
        return float("nan")
    p, r, _ = precision_recall_curve(labels, np.asarray(scores).ravel())
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(f1.max())


def seg_f1(masks: np.ndarray, maps: np.ndarray, threshold: float) -> float:
    """Pixel F1 of ``maps >= threshold`` against ``masks`` (SegF1 at a fixed threshold)."""
    pred = np.asarray(maps) >= threshold
    gt = np.asarray(masks).astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    if tp + fp + fn == 0:
        return 1.0
    return float(2 * tp / (2 * tp + fp + fn))


def pro_curve(masks: np.ndarray, maps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-region-overlap curve: (fpr, pro) at every distinct score threshold, starting at (0, 0).

    PRO(t) = mean over all ground-truth connected components of the fraction of the component with
    score >= t. FPR(t) = fraction of normal pixels (mask == 0, all images) with score >= t.
    Computed exactly by sorting: each region pixel adds 1/(|region| * n_regions) to PRO, each normal
    pixel adds 1/n_normal to FPR.
    """
    masks = np.asarray(masks).astype(bool)
    maps = np.asarray(maps, dtype=np.float64)
    if masks.ndim == 2:
        masks, maps = masks[None], maps[None]
    pro_weight = np.zeros(masks.shape, np.float64)
    n_regions = 0
    regions = []
    for i, m in enumerate(masks):
        lab, n = ndimage.label(m, structure=np.ones((3, 3)))
        regions.append((i, lab, n))
        n_regions += n
    if n_regions == 0:
        raise ValueError("AU-PRO needs at least one defect region")
    for i, lab, n in regions:
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel())
        w = np.zeros_like(sizes, dtype=np.float64)
        w[1:] = 1.0 / (sizes[1:] * n_regions)
        pro_weight[i] = w[lab]
    normal = ~masks
    n_normal = normal.sum()
    fpr_weight = normal.astype(np.float64) / max(n_normal, 1)

    s = maps.ravel()
    order = np.argsort(-s, kind="stable")
    s_sorted = s[order]
    fpr = np.cumsum(fpr_weight.ravel()[order])
    pro = np.cumsum(pro_weight.ravel()[order])
    # keep the last index of each group of equal scores (threshold = that score)
    keep = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    fpr = np.r_[0.0, fpr[keep]]
    pro = np.r_[0.0, pro[keep]]
    return np.clip(fpr, 0, 1), np.clip(pro, 0, 1)


def au_pro(masks: np.ndarray, maps: np.ndarray, max_fpr: float = 0.3) -> float:
    """Area under the PRO curve up to ``max_fpr``, divided by ``max_fpr`` (so in [0, 1]).

    Returns NaN if there is no defect region.
    """
    if np.asarray(masks).sum() == 0:
        return float("nan")
    fpr, pro = pro_curve(masks, maps)
    # interpolate the curve at max_fpr and cut it there
    idx = np.searchsorted(fpr, max_fpr, side="right")
    x = fpr[:idx]
    y = pro[:idx]
    if idx < len(fpr) and (len(x) == 0 or x[-1] < max_fpr):
        x0, x1, y0, y1 = fpr[idx - 1], fpr[idx], pro[idx - 1], pro[idx]
        # at a vertical jump (x1 == x0) take the upper value
        y_cut = y1 if x1 == x0 else y0 + (y1 - y0) * (max_fpr - x0) / (x1 - x0)
        x = np.r_[x, max_fpr]
        y = np.r_[y, y_cut]
    return float(np.trapezoid(y, x) / max_fpr)


def compute_all(labels: np.ndarray, scores: np.ndarray, masks: np.ndarray | None, maps: np.ndarray | None) -> dict[str, float]:
    """All metrics as a dict (pixel metrics NaN if ``masks``/``maps`` are None or have no defects).

    Keys: image_auroc, pixel_auroc, au_pro_005, au_pro_03, f1_max (image level), pixel_f1_max.
    """
    out = {"image_auroc": image_auroc(labels, scores), "f1_max": f1_max(labels, scores),
           "pixel_auroc": float("nan"), "au_pro_005": float("nan"), "au_pro_03": float("nan"),
           "pixel_f1_max": float("nan")}
    if masks is not None and maps is not None and np.asarray(masks).sum() > 0:
        out["pixel_auroc"] = pixel_auroc(masks, maps)
        out["au_pro_005"] = au_pro(masks, maps, 0.05)
        out["au_pro_03"] = au_pro(masks, maps, 0.3)
        out["pixel_f1_max"] = f1_max(masks, maps)
    return out
