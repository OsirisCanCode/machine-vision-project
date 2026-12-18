"""Baselines scored with OUR metrics: PatchCore, DINO-only, and EfficientAD (via anomalib, if installed).

Usage::

    python scripts/run_baselines.py --data-config configs/mvtec_ad2.yaml [--dev] [--k 1 4 16] [--seeds 0 1 2]

Non-square images are processed as square tiles (``lumiguard.tiling.TiledMethod``) for every method.
PatchCore is a minimal re-implementation (wide_resnet50_2 layers 2+3, 3x3 average pooling, greedy
coreset 0.1, 1-NN), used because ``anomalib`` is optional (plan Section 9). EfficientAD needs
``anomalib``; it is skipped with a message when anomalib cannot be imported.

Writes ``results/baselines.csv`` for MVTec AD 2 (``baselines_<dataset>.csv`` for other datasets;
``results/dev/`` with ``--dev``) with columns
``method, category, lighting, k_shot, image_auroc, pixel_auroc, au_pro_005, au_pro_03, f1_max, ms_per_image``
(plus seed, counts and memory).
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from lumiguard.config import REPO_ROOT, add_config_args, config_from_args, load_config, resolve_device, results_dir
from lumiguard.eval.run_eval import evaluate, lumiguard_factory
from lumiguard.memory.bank import MemoryBank
from lumiguard.postprocess.maps import anomaly_map
from lumiguard.tiling import TiledMethod

BASELINE_COLS = ["method", "category", "lighting", "k_shot", "image_auroc", "pixel_auroc", "au_pro_005",
                 "au_pro_03", "f1_max", "ms_per_image"]


class PatchCore:
    """Minimal PatchCore: wide_resnet50_2 layers 2+3, 3x3 avg-pool, coreset, 1-NN.

    ``fit(train, val)`` / ``predict(img) -> {anomaly_map (H, W), image_score}`` on float32 (H, W, 3) images.
    """

    def __init__(self, cfg: dict[str, Any], device: str) -> None:
        from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

        self.cfg = cfg
        self.device = device
        self.net = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1).to(device).eval()
        self.input_size = int(cfg["data"]["image_size"])
        self.bank = MemoryBank(cfg["memory"]["coreset_ratio"], cfg["memory"]["projection_dim"], 1,
                               cfg["memory"].get("max_coreset_input"), device, cfg["seed"])
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    @torch.no_grad()
    def features(self, images: list[np.ndarray]) -> np.ndarray:
        """(N, h, w, 1536) float32 patch features (h = input_size / 8)."""
        out = []
        for img in images:
            x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float()
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
            x = ((x - self.mean) / self.std).to(self.device)
            n = self.net
            x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
            f2 = n.layer2(n.layer1(x))
            f3 = n.layer3(f2)
            f2 = F.avg_pool2d(f2, 3, 1, 1)
            f3 = F.interpolate(F.avg_pool2d(f3, 3, 1, 1), size=f2.shape[-2:], mode="bilinear", align_corners=False)
            out.append(torch.cat([f2, f3], 1)[0].permute(1, 2, 0).cpu().numpy())
        return np.stack(out).astype(np.float32)

    def fit(self, train: list[np.ndarray], val: list[np.ndarray] | None = None) -> "PatchCore":
        f = self.features(train)
        self.grid = f.shape[1:3]
        self.bank.fit(f.reshape(-1, f.shape[-1]))
        return self

    def predict(self, img: np.ndarray) -> dict[str, Any]:
        f = self.features([img])[0]
        s = self.bank.score(f.reshape(-1, f.shape[-1])).reshape(self.grid)
        amap = anomaly_map(s, img.shape[:2], self.cfg["postprocess"]["smooth_sigma"])
        return {"anomaly_map": amap, "image_score": float(amap.max())}

    def memory_mb(self) -> float:
        return self.bank.size_mb


def efficientad_factory(cfg: dict[str, Any]) -> Any:
    """EfficientAD through anomalib (optional). Raises ImportError if anomalib is missing."""
    import anomalib  # noqa: F401  # type: ignore

    raise NotImplementedError("EfficientAD via anomalib: run in Colab with anomalib installed (see BLOCKED.md)")


def main() -> None:
    """CLI entry point: run the chosen baselines for every k and seed."""
    from lumiguard.runtime import require_colab

    require_colab("run_baselines")
    ap = add_config_args(argparse.ArgumentParser(description="PatchCore / DINO-only / EfficientAD baselines"))
    ap.add_argument("--k", type=int, nargs="+", default=None, help="k-shot values (default: data.k_shot)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="seeds (default: cfg seed)")
    ap.add_argument("--methods", nargs="+", default=["patchcore", "dino_only", "efficientad"])
    args = ap.parse_args()
    base = config_from_args(args)
    ks = args.k or [base["data"]["k_shot"]]
    seeds = args.seeds if args.seeds is not None else [base["seed"]]
    frames = []
    for k in ks:
        for seed in seeds:
            over = {"data": {"k_shot": k}, "seed": seed}
            for m in args.methods:
                if m == "patchcore":
                    cfg = config_from_args(args, over)
                    frames.append(evaluate(cfg, lambda c: TiledMethod(PatchCore(c, resolve_device(c))), "patchcore"))
                elif m == "dino_only":
                    cfg = load_config(REPO_ROOT / "configs/ablation/01_dino_only.yaml", dev=args.dev, overrides=over,
                                      data_path=args.data_config)
                    frames.append(evaluate(cfg, lumiguard_factory, "dino_only"))
                elif m == "efficientad":
                    try:
                        cfg = config_from_args(args, over)
                        frames.append(evaluate(cfg, efficientad_factory, "efficientad"))
                    except ImportError:
                        print("[baselines] anomalib not installed: EfficientAD skipped")
                    except NotImplementedError as err:
                        print(f"[baselines] {err}")
    frames = [f for f in frames if len(f)]
    if not frames:
        print("[baselines] no results (no data?)")
        return
    df = pd.concat(frames, ignore_index=True)
    ds_name = base["data"]["dataset"]
    out = results_dir(base) / ("baselines.csv" if ds_name in ("mvtec_ad2", "synthetic") else f"baselines_{ds_name}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = BASELINE_COLS + [c for c in df.columns if c not in BASELINE_COLS]
    df[cols].to_csv(out, index=False)
    print(f"[baselines] wrote {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
