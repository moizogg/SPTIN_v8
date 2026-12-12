"""Conditional Gate-8 SPT_GridNet-HD_baseline adapter (RGB + HSV + geometry; no intensity)."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
import time
from typing import Any
from urllib.request import urlopen

import numpy as np

from sptinvisualizer.config.schema import TilingConfig
from sptinvisualizer.core.cache import StageCache
from sptinvisualizer.io.inspector import LasAuditReport
from sptinvisualizer.models.dales_spt import _spt_repo_context
from sptinvisualizer.models.manifest import (
    ManifestVerificationError,
    ModelSpec,
    validate_modality_compatibility,
    verify_checkpoint_file,
)
from sptinvisualizer.models.restoration import FullResRestorer, restore_from_spt_indices
from sptinvisualizer.models.tiling import plan_halo_tiles

GRIDNET_CLASS_NAMES: tuple[str, ...] = (
    "Pylone",
    "Conductor cable",
    "Structural cable",
    "Insulator",
    "High vegetation",
    "Low vegetation",
    "Herbaceous vegetation",
    "Rock, gravel, soil",
    "Impervious soil (Road)",
    "Water",
    "Building",
)


@dataclass
class Gate8FeasibilityReport:
    """Gate-8A single-tile NVIDIA T4 memory/time feasibility report."""

    tile_size_m: float
    point_count: int
    peak_vram_mb: float
    elapsed_sec: float
    fits_t4_16gb: bool
    passed: bool
    notes: str


@dataclass
class GridNetInferenceResult:
    """Full-resolution GridNet-HD specialist probabilities and Gate-8 diagnostics."""

    probs: np.ndarray
    pred: np.ndarray
    tile_count: int
    peak_vram_mb: float | None
    elapsed_sec: float


def normalize_gridnet_rgb_and_hsv(rgb_uint16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw uint16 [N, 3] RGB to float32 [0, 1] RGB and derived HSV without mutating input."""
    rgb_raw = np.asarray(rgb_uint16)
    if rgb_raw.ndim != 2 or rgb_raw.shape[1] != 3:
        raise ValueError(f"Expected rgb shape (N, 3), got {rgb_raw.shape}")

    rgb = np.clip(rgb_raw.astype(np.float32) / 65535.0, 0.0, 1.0)
    rgb = np.ascontiguousarray(rgb, dtype=np.float32)

    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    c_max = np.maximum(np.maximum(r, g), b)
    c_min = np.minimum(np.minimum(r, g), b)
    delta = c_max - c_min

    h = np.zeros_like(c_max)
    nz = delta > 1e-7
    mask_r = nz & (c_max == r)
    mask_g = nz & (c_max == g)
    mask_b = nz & (c_max == b)

    h[mask_r] = ((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0
    h[mask_g] = ((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0
    h[mask_b] = ((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0
    h = np.clip(h / 6.0, 0.0, 1.0)

    s = np.where(c_max > 1e-7, delta / np.maximum(c_max, 1e-7), 0.0)
    v = c_max
    hsv = np.ascontiguousarray(np.column_stack([h, s, v]), dtype=np.float32)
    return rgb, hsv


class GridNetSptAdapter:
    """Adapter executing isolated Gate-8 SPT_GridNet-HD_baseline inference."""

    def __init__(
        self,
        spec: ModelSpec,
        gridnet_repo_dir: str | Path,
        ckpt_path: str | Path,
        tiling_cfg: TilingConfig | None = None,
    ) -> None:
        self.spec = spec
        self.gridnet_repo_dir = Path(gridnet_repo_dir)
        self.ckpt_path = Path(ckpt_path)
        self.tiling_cfg = tiling_cfg or TilingConfig(tile_size_m=50.0, halo_m=15.0)
        self._runtime_bundle: dict[str, Any] | None = None

    def verify_runtime_contracts(
        self,
        *,
        audit: LasAuditReport | None = None,
        has_rgb: bool = True,
        has_intensity: bool = True,
        has_nir: bool = False,
    ) -> dict[str, Any]:
        """Validate RGB+XYZ modality requirement and checkpoint SHA-256."""
        if audit is not None:
            has_rgb = audit.has_rgb
            has_intensity = audit.has_intensity
            has_nir = audit.has_nir

        validate_modality_compatibility(
            self.spec,
            has_rgb=has_rgb,
            has_intensity=has_intensity,
            has_nir=has_nir,
        )
        ckpt_meta = verify_checkpoint_file(self.ckpt_path, self.spec)
        return {"checkpoint": ckpt_meta}

    def download_checkpoint(self, dest_path: str | Path | None = None) -> Path:
        """Download GridNet-HD epoch_249.ckpt atomically and verify SHA-256."""
        target = Path(dest_path) if dest_path is not None else self.ckpt_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            verify_checkpoint_file(target, self.spec)
            return target

        fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".tmp_gridnet_", suffix=".ckpt")
        os.close(fd)
        try:
            with urlopen(self.spec.checkpoint_url, timeout=180) as resp, open(tmp_name, "wb") as out_f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out_f.write(chunk)
            os.replace(tmp_name, target)
            verify_checkpoint_file(target, self.spec)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            if target.exists():
                try:
                    verify_checkpoint_file(target, self.spec)
                except ManifestVerificationError:
                    target.unlink(missing_ok=True)
            raise
        return target

    def _load_runtime_bundle(self, device: str) -> dict[str, Any]:
        if self._runtime_bundle is not None:
            return self._runtime_bundle

        import hydra
        import torch

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for GridNetSptAdapter, but CUDA is unavailable.")

        with _spt_repo_context(self.gridnet_repo_dir):
            from src.data import Data
            from src.transforms import instantiate_transforms
            from src.utils import init_config

            cfg = init_config(
                overrides=[
                    "datamodule=semantic/gridnet",
                    f"ckpt_path={self.ckpt_path.resolve()}",
                    "datamodule.load_full_res_idx=True",
                ]
            )
            pre_transform = instantiate_transforms(cfg.datamodule.pre_transform)
            on_device_test_transform = instantiate_transforms(
                cfg.datamodule.on_device_test_transform
            )
            model = hydra.utils.instantiate(cfg.model)
            model = model._load_from_checkpoint(str(self.ckpt_path.resolve()))
            model = model.eval().to(device)

        self._runtime_bundle = {
            "cfg": cfg,
            "Data": Data,
            "pre_transform": pre_transform,
            "on_device_test_transform": on_device_test_transform,
            "model": model,
        }
        return self._runtime_bundle

    def infer_tile_gpu(
        self,
        tile_xyz: np.ndarray,
        tile_rgb_uint16: np.ndarray,
        *,
        device: str = "cuda",
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Run GridNet-HD SPT pre_transform (RGB+HSV+geom, no intensity) and restore full res."""
        import torch

        if len(tile_xyz) == 0:
            raise ValueError("Cannot run GridNet-HD inference on an empty tile")

        bundle = self._load_runtime_bundle(device)
        Data = bundle["Data"]
        pre_transform = bundle["pre_transform"]
        on_device_test_transform = bundle["on_device_test_transform"]
        model = bundle["model"]

        rgb_f32, hsv_f32 = normalize_gridnet_rgb_and_hsv(tile_rgb_uint16)
        pos_offset = np.min(tile_xyz.astype(np.float64), axis=0)
        local_xyz = (tile_xyz.astype(np.float64) - pos_offset).astype(np.float32)

        data = Data(
            pos=torch.from_numpy(local_xyz),
            pos_offset=torch.from_numpy(pos_offset.astype(np.float64)),
            rgb=torch.from_numpy(rgb_f32),
            hsv=torch.from_numpy(hsv_f32),
        )

        with _spt_repo_context(self.gridnet_repo_dir):
            nag = pre_transform(data)
            if getattr(nag, "num_levels", 0) < 2 or getattr(nag[0], "sub", None) is None:
                raise RuntimeError("GridNet pre_transform failed hierarchy or sub index check")
            if getattr(nag[1], "edge_index", None) is None or nag[1].edge_index.numel() == 0:
                raise RuntimeError("GridNet pre_transform produced empty horizontal graph edges")

            nag_gpu = on_device_test_transform(nag.to(device))
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(device)

            with torch.no_grad():
                output = model(nag_gpu)
                raw_pred = output.full_res_semantic_pred(
                    super_index_level0_to_level1=nag_gpu[0].super_index,
                    sub_level0_to_raw=nag_gpu[0].sub,
                )
                logits_l1 = output.logits[0] if output.multi_stage else output.logits
                probs_l1 = torch.softmax(logits_l1.float(), dim=1)
                s01 = nag_gpu[0].super_index.cpu().numpy()
                s_raw0 = nag_gpu[0].sub.to_super_index().cpu().numpy()

            peak_mb = (
                float(torch.cuda.max_memory_allocated(device) / (1024**2))
                if device.startswith("cuda")
                else 0.0
            )

        full_probs, full_pred = restore_from_spt_indices(
            probs_l1.cpu().numpy(),
            s01,
            s_raw0,
            official_full_res_pred=raw_pred.cpu().numpy(),
        )
        return full_probs, full_pred, peak_mb

    def run_gate8a_single_tile_test(
        self,
        tile_xyz: np.ndarray,
        tile_rgb_uint16: np.ndarray,
        *,
        tile_size_m: float = 50.0,
        device: str = "cuda",
        vram_budget_mb: float = 14000.0,
    ) -> Gate8FeasibilityReport:
        """Gate 8A: Measure single-tile T4 peak VRAM and execution time before full-cloud use."""
        self.verify_runtime_contracts(has_rgb=True, has_intensity=False, has_nir=False)
        t0 = time.perf_counter()
        probs, _, peak_mb = self.infer_tile_gpu(tile_xyz, tile_rgb_uint16, device=device)
        elapsed = time.perf_counter() - t0
        fits = bool(peak_mb <= vram_budget_mb and probs.shape == (len(tile_xyz), self.spec.num_classes))
        return Gate8FeasibilityReport(
            tile_size_m=float(tile_size_m),
            point_count=int(len(tile_xyz)),
            peak_vram_mb=float(peak_mb),
            elapsed_sec=float(elapsed),
            fits_t4_16gb=fits,
            passed=fits,
            notes="Gate 8A single-tile T4 test passed" if fits else "Exceeded T4 VRAM budget",
        )

    def infer_cloud_tiled(
        self,
        xyz: np.ndarray,
        rgb_uint16: np.ndarray,
        *,
        device: str = "cuda",
        cache: StageCache | None = None,
        cache_key: str | None = None,
        audit: LasAuditReport | None = None,
    ) -> GridNetInferenceResult:
        """Run halo-tiled GridNet-HD inference and scatter 1-to-1 to original indices."""
        t0 = time.perf_counter()
        if cache is not None and cache_key is not None and cache.exists("gridnet_spt", cache_key):
            arrays, meta = cache.load_arrays("gridnet_spt", cache_key)
            probs = arrays["probs"].astype(np.float16)
            return GridNetInferenceResult(
                probs=probs,
                pred=np.argmax(probs, axis=1).astype(np.uint8),
                tile_count=int(meta.get("tile_count", 0)),
                peak_vram_mb=meta.get("peak_vram_mb"),
                elapsed_sec=time.perf_counter() - t0,
            )

        self.verify_runtime_contracts(audit=audit)
        tiles = plan_halo_tiles(
            xyz[:, :2],
            tile_size_m=float(self.tiling_cfg.tile_size_m),
            halo_m=float(self.tiling_cfg.halo_m),
        )
        restorer = FullResRestorer(n_points=len(xyz), num_classes=self.spec.num_classes)
        peak_vram_mb = 0.0
        for tile in tiles:
            t_probs, t_pred, t_vram = self.infer_tile_gpu(
                xyz[tile.halo_indices],
                rgb_uint16[tile.halo_indices],
                device=device,
            )
            peak_vram_mb = max(peak_vram_mb, t_vram)
            restorer.scatter_tile(tile, t_probs, t_pred)

        probs, pred = restorer.finalize()
        elapsed = time.perf_counter() - t0
        if cache is not None and cache_key is not None:
            cache.save_arrays(
                "gridnet_spt",
                cache_key,
                {"probs": probs},
                metadata={"tile_count": len(tiles), "peak_vram_mb": peak_vram_mb, "elapsed_sec": elapsed},
            )
        return GridNetInferenceResult(
            probs=probs,
            pred=pred,
            tile_count=len(tiles),
            peak_vram_mb=peak_vram_mb,
            elapsed_sec=elapsed,
        )
