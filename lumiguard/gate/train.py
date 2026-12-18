"""Training of the illumination-aware gate.

Training samples are patches of *relit normal* images (label 0) and of *pseudo-defect* images
(label 1 if the pseudo-defect covers more than 50 % of the patch; patches with 0 < overlap <= 50 % are
ignored). All of them come from the k normal training images only. DINO and both memory banks stay
frozen: only the gate (and the two scalars ``a, b`` of the BCE head) are learned.

Loss: BCE with logits ``a * s + b`` where ``s = w * zA + (1 - w) * zB`` and ``w = gate(x)``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from lumiguard.gate.model import Gate, ScoreHead


def patch_labels(mask: np.ndarray, grid: tuple[int, int], overlap: float = 0.5) -> np.ndarray:
    """Patch labels from a pixel mask (H, W): 1 if defect fraction > overlap, 0 if no defect pixel, -1 otherwise.

    Returns int64 (h, w).
    """
    from lumiguard.preprocess.illumination import block_mean

    frac = block_mean(mask.astype(np.float32), grid)
    lab = np.full(grid, -1, np.int64)
    lab[frac > overlap] = 1
    lab[frac <= 1e-6] = 0
    return lab


def _split(groups: np.ndarray, val_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Train/val boolean masks splitting by group id (a whole synthetic image goes to one side)."""
    ids = np.unique(groups)
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(len(ids) * val_frac))) if len(ids) > 1 else 0
    val_ids = set(rng.choice(ids, n_val, replace=False).tolist()) if n_val else set()
    val = np.isin(groups, list(val_ids))
    return ~val, val


def _bce(logits: torch.Tensor, y: torch.Tensor, pos_weight: float) -> torch.Tensor:
    return nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor(pos_weight))


def train_gate(X: np.ndarray, zA: np.ndarray, zB: np.ndarray, y: np.ndarray, groups: np.ndarray,
               cfg: dict[str, Any], seed: int = 0, val_frac: float = 0.2) -> dict[str, Any]:
    """Train the gate.

    Args:
        X: float32 (P, D) gate input per patch. zA, zB: float32 (P,) normalised branch scores.
        y: (P,) labels in {0, 1} (ignored patches already removed). groups: (P,) synthetic-image id.
        cfg: full config (``gate`` section: hidden, lr, epochs, patience, batch_size).
    Returns:
        dict with ``gate`` (Gate), ``head`` (ScoreHead), ``history`` (list of dicts per epoch),
        ``val_bce`` (learned gate, best epoch) and ``val_bce_fixed`` (w = 0.5 with its own a, b).
    """
    g = cfg["gate"]
    torch.manual_seed(seed)
    tr, va = _split(groups, val_frac, seed)
    if not va.any():
        va = tr
    T = {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for k, v in
         {"X": X, "zA": zA, "zB": zB, "y": y}.items()}
    n_pos = float(y[tr].sum())
    pos_weight = float((len(y[tr]) - n_pos) / max(n_pos, 1.0))

    gate = Gate(X.shape[1], g["hidden"])
    gate.mu.copy_(T["X"][tr].mean(0))
    gate.sd.copy_(T["X"][tr].std(0).clamp_min(1e-3))
    head = ScoreHead()

    def run(model_w: Any, params: list[torch.nn.Parameter], head: ScoreHead) -> tuple[list[dict[str, float]], float, dict]:
        """Adam on ``params`` with early stopping on val BCE; ``model_w`` maps X -> w. Returns history, best BCE, best state."""
        opt = torch.optim.Adam(params, lr=g["lr"])
        tr_idx = np.flatnonzero(tr)
        rng = np.random.default_rng(seed)
        history, best, best_state, bad = [], float("inf"), None, 0
        for epoch in range(g["epochs"]):
            rng.shuffle(tr_idx)
            losses = []
            for s in range(0, len(tr_idx), g["batch_size"]):
                b = torch.from_numpy(tr_idx[s:s + g["batch_size"]])
                w = model_w(T["X"][b])
                logits = head(w * T["zA"][b] + (1 - w) * T["zB"][b])
                loss = _bce(logits, T["y"][b], pos_weight)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            with torch.no_grad():
                vb = torch.from_numpy(np.flatnonzero(va))
                w = model_w(T["X"][vb])
                val = float(_bce(head(w * T["zA"][vb] + (1 - w) * T["zB"][vb]), T["y"][vb], pos_weight))
            history.append({"epoch": epoch, "train_bce": float(np.mean(losses)), "val_bce": val})
            if val < best - 1e-5:
                best, bad = val, 0
                best_state = {"head": {k: v.clone() for k, v in head.state_dict().items()},
                              "gate": {k: v.clone() for k, v in gate.state_dict().items()}}
            else:
                bad += 1
                if bad >= g["patience"]:
                    break
        return history, best, best_state

    history, best, state = run(gate, list(gate.parameters()) + list(head.parameters()), head)
    gate.load_state_dict(state["gate"])
    head.load_state_dict(state["head"])
    gate.eval()

    fixed_head = ScoreHead()
    _, best_fixed, _ = run(lambda x: torch.full((x.shape[0],), 0.5), list(fixed_head.parameters()), fixed_head)
    return {"gate": gate, "head": head, "history": history, "val_bce": best, "val_bce_fixed": best_fixed,
            "n_train": int(tr.sum()), "n_val": int(va.sum()), "pos_weight": pos_weight}


def save_gate_heatmaps(images: list[np.ndarray], gate_maps: list[np.ndarray], out_dir: str | Path,
                       prefix: str = "gate", titles: list[str] | None = None) -> list[Path]:
    """Save image | gate-map figures to ``out_dir/<prefix>_<i>.png``. Returns the written paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, (img, w) in enumerate(zip(images, gate_maps)):
        fig, ax = plt.subplots(1, 2, figsize=(6, 3))
        ax[0].imshow(np.clip(img, 0, 1))
        ax[0].set_title(titles[i] if titles else "input", fontsize=8)
        im = ax[1].imshow(w, vmin=0, vmax=1, cmap="viridis")
        ax[1].set_title("gate w (1 = DINO, 0 = texture)", fontsize=8)
        for a in ax:
            a.axis("off")
        fig.colorbar(im, ax=ax[1], fraction=0.046)
        fig.tight_layout()
        p = out_dir / f"{prefix}_{i}.png"
        fig.savefig(p, dpi=100)
        plt.close(fig)
        paths.append(p)
    return paths
