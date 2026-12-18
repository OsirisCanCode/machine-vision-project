"""Illumination-aware gate and score fusion.

Fused patch score: ``s = w * zA + (1 - w) * zB`` with ``w`` in [0, 1] per patch.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class Gate(nn.Module):
    """Small MLP: Linear -> ReLU -> Linear -> sigmoid. Input (..., in_dim) float32, output w (...) in [0, 1]."""

    def __init__(self, in_dim: int, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        # input standardisation, set from the training data (kept in the state dict)
        self.register_buffer("mu", torch.zeros(in_dim))
        self.register_buffer("sd", torch.ones(in_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net((x - self.mu) / self.sd)).squeeze(-1)


class ScoreHead(nn.Module):
    """Learnable calibration ``logit = a * s + b`` used only for the BCE training loss."""

    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Parameter(torch.tensor(1.0))
        self.b = nn.Parameter(torch.tensor(-2.0))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.a * s + self.b


def fuse(zA: np.ndarray, zB: np.ndarray, w: np.ndarray | float) -> np.ndarray:
    """``w * zA + (1 - w) * zB`` (all (h, w) float32 or broadcastable)."""
    return (w * zA + (1 - w) * zB).astype(np.float32)


def rule_weight(shift: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Rule-based gate ``w = sigmoid(-alpha * |shift|)``: 0.5 with no lighting change, -> 0 (texture) for big changes."""
    return (1.0 / (1.0 + np.exp(alpha * np.abs(shift)))).astype(np.float32)


@torch.no_grad()
def gate_weight(gate: Gate, x: np.ndarray) -> np.ndarray:
    """Run the gate on features (..., D) float32 -> w (...) float32."""
    return gate(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))).numpy().astype(np.float32)
