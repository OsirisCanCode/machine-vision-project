"""LumiGuard end-to-end pipeline.

``LumiGuard(cfg).fit(normal_images, val_images)`` then ``predict(image)``.

fit: (optional registration) -> homomorphic split -> synthetic relighting -> Branch A (DINO) and
Branch B (texture on R) features -> two memory banks with coreset -> score normalisers on held-out
normal images -> gate training on relit normals + pseudo-defects -> thresholds on validation normals.

Every stage is switched from the config:
  * ``fusion.mode``: ``A_only`` (DINO-only baseline), ``B_only`` (texture-only), ``fixed``, ``rule``, ``learned``
  * ``relight.enabled``, ``features.dino.input`` (``raw`` | ``reflectance``), ``features.texture.{lbp,glcm,wavelet}``
  * ``preprocess.register``

Images are float32 RGB (H, W, 3) in [0, 1]; all normal images must have the same size.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lumiguard.config import resolve_device
from lumiguard.features.texture import TextureExtractor, TextureStandardiser
from lumiguard.gate.model import Gate, fuse, gate_weight, rule_weight
from lumiguard.memory.bank import MemoryBank, ScoreNormaliser
from lumiguard.postprocess.maps import anomaly_map, binarize, morphology, threshold_from_normals
from lumiguard.postprocess.measure import decide, find_defects
from lumiguard.preprocess.illumination import (
    fit_r_ranges, fit_reference, illumination_descriptor, illumination_shift, patch_illumination, split_from_config,
)
from lumiguard.preprocess.register import register
from lumiguard.preprocess.relight import make_relit_set
from lumiguard.seed import seed_everything

MIN_SHIFT_STD = 0.05


class LumiGuard:
    """Few-shot, illumination-aware anomaly detector (see module docstring)."""

    def __init__(self, cfg: dict[str, Any], device: str | None = None, dino: Any = None) -> None:
        self.cfg = cfg
        self.device = device or resolve_device(cfg)
        self.seed = int(cfg.get("seed", 0))
        self.mode = cfg["fusion"]["mode"]
        f = cfg["features"]
        self.use_A = bool(f["dino"]["enabled"]) and self.mode != "B_only"
        self.use_B = bool(f["texture"]["enabled"]) and self.mode != "A_only"
        if not (self.use_A or self.use_B):
            raise ValueError("both branches are disabled")
        self.dino = None
        if self.use_A:
            from lumiguard.features.dino import DinoExtractor

            self.dino = dino or DinoExtractor.from_config(cfg, self.device)
            self.grid = self.dino.grid
        else:
            n = int(f["dino"]["input_size"]) // 14
            self.grid = (n, n)
        self.texture = TextureExtractor.from_config(cfg) if self.use_B else None
        self.tex_std: TextureStandardiser | None = None
        self.bank_A: MemoryBank | None = None
        self.bank_B: MemoryBank | None = None
        self.norm_A = ScoreNormaliser()
        self.norm_B = ScoreNormaliser()
        self.gate: Gate | None = None
        self.gate_info: dict[str, Any] = {}
        self.ref_img: np.ndarray | None = None
        self.r_ranges: dict[str, tuple[float, float]] | None = None  # fixed R normalisation (fit on normals)
        self.ref_desc: tuple[np.ndarray, np.ndarray] | None = None
        self.ref_patch: tuple[np.ndarray, np.ndarray] | None = None
        self.pixel_threshold = float("inf")
        self.image_threshold = float("inf")
        self._groups: list[int] = []

    # ------------------------------------------------------------------ features
    def _prepare(self, img: np.ndarray) -> np.ndarray:
        if self.cfg["preprocess"].get("register") and self.ref_img is not None:
            img, _, _ = register(img, self.ref_img, self.cfg)
        return img.astype(np.float32)

    def _extract(self, images: list[np.ndarray], timings: dict[str, float] | None = None) -> list[dict[str, Any]]:
        """Per-image features: L, R, featA (h,w,C), featB (h,w,C'), patch illumination, descriptor."""
        t = timings if timings is not None else {}
        out = []
        for img in images:
            t0 = time.perf_counter()
            L, R, R_rgb = split_from_config(img, self.cfg, return_rgb=True, ranges=self.r_ranges)
            t1 = time.perf_counter()
            e = {"img": img, "L": L, "R": R, "R_rgb": R_rgb,
                 "pillum": patch_illumination(L, img, self.grid,
                                              self.cfg["preprocess"]["illumination"].get("patch_features", "cos_sin") == "cos_sin"),
                 "desc": illumination_descriptor(L, img)}
            t2 = time.perf_counter()
            if self.use_B:
                e["featB"] = self.texture.extract(R, self.grid)
            t3 = time.perf_counter()
            t["split_ms"] = t.get("split_ms", 0) + 1000 * (t1 - t0)
            t["illum_ms"] = t.get("illum_ms", 0) + 1000 * (t2 - t1)
            t["texture_ms"] = t.get("texture_ms", 0) + 1000 * (t3 - t2)
            out.append(e)
        if self.use_A:
            t0 = time.perf_counter()
            key = "R_rgb" if self.cfg["features"]["dino"].get("input", "raw") == "reflectance" else "img"
            feats = self.dino.extract(np.stack([e[key] for e in out]))
            for e, fa in zip(out, feats):
                e["featA"] = fa
            t["dino_ms"] = t.get("dino_ms", 0) + 1000 * (time.perf_counter() - t0)
        return out

    def _raw_scores(self, e: dict[str, Any], exclude: int | None = None) -> tuple[np.ndarray | None, np.ndarray | None]:
        h, w = self.grid
        sA = sB = None
        if self.use_A:
            sA = self.bank_A.score(e["featA"].reshape(h * w, -1), exclude_source=exclude).reshape(h, w)
        if self.use_B:
            fb = self.tex_std(e["featB"]).reshape(h * w, -1)
            sB = self.bank_B.score(fb, exclude_source=exclude).reshape(h, w)
        return sA, sB

    def gate_inputs(self, e: dict[str, Any]) -> np.ndarray:
        """Gate input per patch, float32 (h, w, D): patch illumination (7), local shift of mean log L (1),
        global illumination-shift z-scores (22) broadcast to every patch -> D = 30."""
        local = (e["pillum"][..., 0] - self.ref_patch[0]) / np.maximum(self.ref_patch[1], MIN_SHIFT_STD)
        glob = illumination_shift(e["desc"], *self.ref_desc, MIN_SHIFT_STD)
        h, w = self.grid
        return np.concatenate([e["pillum"], local[..., None], np.broadcast_to(glob, (h, w, glob.size))], -1).astype(np.float32)

    def _weight(self, e: dict[str, Any]) -> np.ndarray:
        h, w = self.grid
        if self.mode == "A_only":
            return np.ones((h, w), np.float32)
        if self.mode == "B_only":
            return np.zeros((h, w), np.float32)
        if self.mode == "fixed":
            return np.full((h, w), self.cfg["fusion"]["fixed_w"], np.float32)
        x = self.gate_inputs(e)
        if self.mode == "rule":
            return rule_weight(x[..., 7], self.cfg["fusion"]["rule_alpha"])  # local shift of mean log L
        if self.mode == "learned":
            return gate_weight(self.gate, x)
        raise ValueError(self.mode)

    def _z_scores(self, e: dict[str, Any], exclude: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Normalised branch scores zA, zB (h, w) (zeros for a disabled branch)."""
        sA, sB = self._raw_scores(e, exclude)
        h, w = self.grid
        zA = self.norm_A(sA) if sA is not None else np.zeros((h, w), np.float32)
        zB = self.norm_B(sB) if sB is not None else np.zeros((h, w), np.float32)
        if self.cfg["fusion"].get("compress", "none") == "log":  # keep one branch from swamping the other
            zA, zB = (np.sign(z) * np.log1p(np.abs(z)) for z in (zA, zB))
        return zA.astype(np.float32), zB.astype(np.float32)

    def _patch_scores(self, e: dict[str, Any], exclude: int | None = None) -> dict[str, np.ndarray]:
        zA, zB = self._z_scores(e, exclude)
        wmap = self._weight(e)
        return {"zA": zA, "zB": zB, "w": wmap, "s": fuse(zA, zB, wmap)}

    # ------------------------------------------------------------------ fit
    def fit(self, normal_images: list[np.ndarray], val_images: list[np.ndarray] | None = None,
            figure_dir: str | Path | None = None, groups: list[int] | None = None) -> "LumiGuard":
        """Fit on the k normal training images (and optional normal validation images).

        Args:
            normal_images: list of k float32 (H, W, 3) normal training images.
            val_images: normal validation images (never test images) for score normalisers and
                thresholds; with relighting on, their relit copies are used too, so the thresholds also
                hold under changed lighting. If None, leave-one-image-out scores of the training images are used.
            figure_dir: if set, gate heatmaps of a few training samples are saved there.
            groups: source-image id of every normal image (default: each image its own). Tiles of one
                image share an id so leave-one-image-out scoring excludes all of them.
        """
        cfg = self.cfg
        rng = seed_everything(self.seed)
        if cfg["preprocess"].get("register"):
            self.ref_img = normal_images[0]
        originals = [self._prepare(im) for im in normal_images]
        k = len(originals)
        self._groups = list(groups) if groups is not None else list(range(k))
        if cfg["preprocess"]["illumination"].get("fixed_r_range", True):
            self.r_ranges = fit_r_ranges(originals, cfg)
        rel = cfg["relight"]
        fit_imgs = list(originals)
        sources = list(self._groups)
        if rel["enabled"]:
            fit_imgs += make_relit_set(originals, rel["n_copies"], seed=self.seed, cfg=cfg)
            sources += [self._groups[i] for i in range(k) for _ in range(rel["n_copies"])]
        E = self._extract(fit_imgs)
        h, w = self.grid
        patch_src = np.repeat(np.asarray(sources), h * w)

        # illumination reference from the original normal images only
        self.ref_desc = fit_reference(np.stack([e["desc"] for e in E[:k]]))
        pm = np.stack([e["pillum"][..., 0] for e in E[:k]])
        self.ref_patch = (pm.mean(0), pm.std(0))

        if self.use_A:
            fa = np.concatenate([e["featA"].reshape(h * w, -1) for e in E])
            self.bank_A = MemoryBank.from_config(cfg, self.device).fit(fa, patch_src)
        if self.use_B:
            fb = np.concatenate([e["featB"].reshape(h * w, -1) for e in E])
            self.tex_std = TextureStandardiser(cfg["features"]["texture"].get("pca_dims"), self.seed).fit(fb)
            self.bank_B = MemoryBank.from_config(cfg, self.device).fit(self.tex_std(fb), patch_src)

        # score normalisers on held-out normal patches
        if val_images:
            val = [self._prepare(im) for im in val_images]
            norm_imgs = list(val)
            if rel["enabled"]:
                norm_imgs += make_relit_set(val, max(1, rel["n_copies"] // 2), seed=self.seed + 1, cfg=cfg)
            pairs = [(e, None) for e in self._extract(norm_imgs)]
        else:
            val = None
            pairs = [(e, src) for e, src in zip(E, sources)]
        raw = [self._raw_scores(e, ex) for e, ex in pairs]
        if self.use_A:
            self.norm_A.fit(np.concatenate([r[0].ravel() for r in raw]))
        if self.use_B:
            self.norm_B.fit(np.concatenate([r[1].ravel() for r in raw]))

        if self.mode == "learned":
            self._fit_gate(originals, rng, figure_dir)

        # thresholds from normal validation images and their relit copies (or leave-one-out training images)
        if val is not None:
            maps = [self.predict(im, postprocess=False)["anomaly_map"] for im in norm_imgs]
        else:
            maps = [self._map(self._patch_scores(e, exclude=self._groups[i])["s"], e["img"].shape[:2])
                    for i, e in enumerate(E[:k])]
        pp = cfg["postprocess"]
        self.pixel_threshold = threshold_from_normals(maps, pp["threshold_percentile"])
        self.image_threshold = float(max(m.max() for m in maps))
        return self

    def _fit_gate(self, originals: list[np.ndarray], rng: np.random.Generator, figure_dir: str | Path | None) -> None:
        """Build relit-normal + pseudo-defect patches from the training images and train the gate."""
        from lumiguard.gate.pseudo_defects import apply_random
        from lumiguard.gate.train import patch_labels, save_gate_heatmaps, train_gate

        cfg = self.cfg
        g = cfg["gate"]
        k = len(originals)
        multi = len(set(self._groups)) > 1  # leave-one-image-out possible
        imgs, masks, src = [], [], []
        for i, img in enumerate(originals):
            for j in range(g["n_pseudo_per_image"]):
                normal = make_relit_set([img], 1, seed=int(rng.integers(1 << 30)), cfg=cfg)[0]
                other = originals[(i + 1) % k] if k > 1 else None
                defect, mask, _ = apply_random(img, rng, g["pseudo_types"], other)
                defect = make_relit_set([defect], 1, seed=int(rng.integers(1 << 30)), cfg=cfg)[0]
                imgs += [normal, defect]
                masks += [np.zeros(img.shape[:2], np.uint8), mask]
                src += [self._groups[i], self._groups[i]]
        E = self._extract(imgs)
        X, ZA, ZB, Y, G = [], [], [], [], []
        for n, (e, m, s) in enumerate(zip(E, masks, src)):
            zA, zB = self._z_scores(e, exclude=s if multi else None)
            lab = patch_labels(m, self.grid, g["defect_overlap"]).ravel()
            keep = lab >= 0
            x = self.gate_inputs(e)
            X.append(x.reshape(-1, x.shape[-1])[keep])
            ZA.append(zA.ravel()[keep])
            ZB.append(zB.ravel()[keep])
            Y.append(lab[keep])
            G.append(np.full(keep.sum(), n))
        res = train_gate(np.concatenate(X), np.concatenate(ZA), np.concatenate(ZB), np.concatenate(Y),
                         np.concatenate(G), cfg, self.seed)
        self.gate = res.pop("gate")
        res.pop("head")
        self.gate_info = res
        if figure_dir is not None:
            show = list(range(0, min(len(E), 6)))
            save_gate_heatmaps([E[i]["img"] for i in show], [gate_weight(self.gate, self.gate_inputs(E[i])) for i in show],
                               figure_dir, prefix="gate", titles=["relit normal" if i % 2 == 0 else "pseudo-defect" for i in show])

    def _map(self, grid_scores: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        return anomaly_map(grid_scores, shape, self.cfg["postprocess"]["smooth_sigma"])

    # ------------------------------------------------------------------ predict
    def predict(self, image: np.ndarray, postprocess: bool = True) -> dict[str, Any]:
        """Score one image.

        Args:
            image: float32 (H, W, 3) in [0, 1].
        Returns:
            dict with ``anomaly_map`` float32 (H, W), ``image_score`` float, ``gate_map`` (h, w),
            ``zA``/``zB`` (h, w), ``L``/``R`` (H, W), and if ``postprocess``: ``binary`` uint8 (H, W),
            ``defects`` (list of dicts), ``decision`` (PASS/FAIL); ``timings_ms`` per stage.
        """
        t: dict[str, float] = {}
        t0 = time.perf_counter()
        img = self._prepare(image)
        t["register_ms"] = 1000 * (time.perf_counter() - t0)
        e = self._extract([img], t)[0]
        t0 = time.perf_counter()
        ps = self._patch_scores(e)
        t["knn_gate_ms"] = 1000 * (time.perf_counter() - t0)
        t0 = time.perf_counter()
        amap = self._map(ps["s"], img.shape[:2])
        out = {"anomaly_map": amap, "image_score": float(amap.max()), "gate_map": ps["w"], "zA": ps["zA"],
               "zB": ps["zB"], "L": e["L"], "R": e["R"]}
        if postprocess:
            pp = self.cfg["postprocess"]
            binary = morphology(binarize(amap, self.pixel_threshold, pp["threshold_method"]), pp["morph_kernel"])
            out["binary"] = binary
            out["defects"] = find_defects(binary, amap, pp.get("mm_per_px"), pp.get("min_area_px", 1))
            out["decision"] = decide(out["image_score"], self.image_threshold)
        t["post_ms"] = 1000 * (time.perf_counter() - t0)
        t["total_ms"] = sum(t.values())
        out["timings_ms"] = t
        return out

    # ------------------------------------------------------------------ persistence / info
    def memory_mb(self) -> float:
        """Size of both memory banks in MB."""
        return sum(b.size_mb for b in (self.bank_A, self.bank_B) if b is not None)

    def save(self, path: str | Path) -> None:
        """Save everything except the (frozen, re-downloadable) DINO weights."""
        state = {k: v for k, v in self.__dict__.items() if k not in ("dino", "gate")}
        state["gate_state"] = self.gate.state_dict() if self.gate is not None else None
        state["gate_dim"] = self.gate.net[0].in_features if self.gate is not None else None
        torch.save(state, str(path))

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "LumiGuard":
        """Load a model written by ``save`` (DINO is re-created from the stored config)."""
        state = torch.load(str(path), map_location="cpu", weights_only=False)
        obj = cls(state["cfg"], device or state["device"])
        gate_state, gate_dim = state.pop("gate_state"), state.pop("gate_dim")
        state.pop("device", None)
        obj.__dict__.update(state)
        if gate_state is not None:
            obj.gate = Gate(gate_dim, obj.cfg["gate"]["hidden"])
            obj.gate.load_state_dict(gate_state)
            obj.gate.eval()
        return obj
