"""Branch A: frozen DINOv2 / DINOv3 patch features from Hugging Face ``transformers``.

``DinoExtractor.extract(images)`` takes float32 RGB images (N, H, W, 3) in [0, 1] and returns
L2-normalised patch features (N, h, w, C) as float32 numpy, where (h, w) = input_size / patch_size.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FALLBACK_GPU = "facebook/dinov2-base"
FALLBACK_CPU = "facebook/dinov2-small"


def _is_auth_error(err: Exception) -> bool:
    text = f"{type(err).__name__} {err}".lower()
    return any(s in text for s in ("gated", "401", "403", "unauthorized", "authentication", "access to model", "restricted"))


class DinoExtractor:
    """Frozen ViT feature extractor.

    Args:
        backbone: Hugging Face model id (e.g. ``facebook/dinov2-base``).
        layers: hidden-state indices to use (1 = output of the first block).
        layer_merge: ``mean`` or ``concat`` of the chosen layers.
        input_size: square model input size in pixels (multiple of the patch size).
        device: torch device string.
        batch_size: images per forward pass.
    """

    def __init__(self, backbone: str = "facebook/dinov2-base", layers: list[int] | None = None,
                 layer_merge: str = "mean", input_size: int = 448, device: str = "cpu", batch_size: int = 8) -> None:
        from transformers import AutoModel

        self.requested_backbone = backbone
        self.fallback_used = False
        try:
            model = AutoModel.from_pretrained(backbone)
        except Exception as err:  # gated DINOv3 or no access -> DINOv2
            if "dinov3" not in backbone.lower() or not _is_auth_error(err):
                raise
            backbone = FALLBACK_GPU if device.startswith("cuda") else FALLBACK_CPU
            self.fallback_used = True
            from lumiguard.report import append_blocked

            append_blocked(
                "Accept the DINOv3 licence on Hugging Face",
                f"Loading `{self.requested_backbone}` failed with an authorisation error; fell back to `{backbone}`.",
                [f"Open https://huggingface.co/{self.requested_backbone} and accept the licence.",
                 "Run `huggingface-cli login` with a read token (locally and in Colab)."],
                "Re-run the job that used the DINOv3 config.",
            )
            model = AutoModel.from_pretrained(backbone)
        self.backbone = backbone
        self.device = device
        self.model = model.to(device).eval()
        self.half = device.startswith("cuda")
        if self.half:
            self.model = self.model.half()
        cfg = self.model.config
        self.patch_size = int(getattr(cfg, "patch_size", 14))
        self.n_register = int(getattr(cfg, "num_register_tokens", 0) or 0)
        n_layers = int(getattr(cfg, "num_hidden_layers", 12))
        self.layers = [min(layer, n_layers) for layer in (layers or [n_layers])]
        self.layer_merge = layer_merge
        self.input_size = int(input_size) // self.patch_size * self.patch_size
        self.batch_size = int(batch_size)

    @classmethod
    def from_config(cls, cfg: dict[str, Any], device: str) -> "DinoExtractor":
        """Build from ``cfg['features']['dino']``."""
        d = cfg["features"]["dino"]
        return cls(d["backbone"], d["layers"], d.get("layer_merge", "mean"), d["input_size"], device, d["batch_size"])

    @property
    def grid(self) -> tuple[int, int]:
        """Patch grid (h, w) of the output."""
        n = self.input_size // self.patch_size
        return n, n

    def _prepare(self, images: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(images, dtype=np.float32)).permute(0, 3, 1, 2)
        x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False, antialias=True)
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        return (x - mean) / std

    @torch.no_grad()
    def extract(self, images: np.ndarray) -> np.ndarray:
        """Patch features of ``images``.

        Args:
            images: float32 (N, H, W, 3) RGB in [0, 1] (a single (H, W, 3) image is accepted too).
        Returns:
            float32 (N, h, w, C), each patch vector L2-normalised. C = hidden size (``mean``) or
            hidden size x len(layers) (``concat``).
        """
        if images.ndim == 3:
            images = images[None]
        h, w = self.grid
        outs = []
        for start in range(0, len(images), self.batch_size):
            x = self._prepare(images[start:start + self.batch_size]).to(self.device)
            if self.half:
                x = x.half()
            hs = self.model(pixel_values=x, output_hidden_states=True).hidden_states
            feats = []
            for layer in self.layers:
                tokens = hs[layer][:, 1 + self.n_register:, :]  # drop CLS + register tokens
                tokens = tokens[:, : h * w, :]
                feats.append(tokens.float())
            f = torch.stack(feats).mean(0) if self.layer_merge == "mean" else torch.cat(feats, dim=-1)
            f = F.normalize(f, dim=-1)
            outs.append(f.reshape(f.shape[0], h, w, -1).cpu().numpy())
        return np.concatenate(outs).astype(np.float32)
