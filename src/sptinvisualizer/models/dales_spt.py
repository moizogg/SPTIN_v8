"""Official SPT v3.1 (DALES) adapter with manifest gating and halo-tiled GPU inference."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import gc
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Iterator
from urllib.request import urlopen

import numpy as np

from sptinvisualizer.config.schema import TilingConfig
from sptinvisualizer.core.cache import StageCache
from sptinvisualizer.io.inspector import LasAuditReport
from sptinvisualizer.models.manifest import (
    ManifestVerificationError,
    ModelSpec,
    validate_modality_compatibility,
    verify_checkpoint_file,
    verify_repo_commit,
)
from sptinvisualizer.models.restoration import FullResRestorer, restore_from_spt_indices
from sptinvisualizer.models.tiling import plan_halo_tiles

DALES_CLASS_NAMES: tuple[str, ...] = (
    "Ground",
    "Vegetation",
    "Cars",
    "Trucks",
    "Power lines",
    "Fences",
    "Poles",
    "Buildings",
)


@dataclass
class DalesInferenceResult:
    """Full-resolution DALES SPT inference probabilities and diagnostics."""

    probs: np.ndarray
    pred: np.ndarray
    tile_count: int
    peak_vram_mb: float | None
    elapsed_sec: float
    intensity_quantiles: dict[str, float]


def normalize_dales_intensity(
    raw_intensity: np.ndarray,
    clip_max: float = 60000.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Apply verified SPT v3.1 dales.py intensity normalization without mutating source."""
    raw = np.asarray(raw_intensity, dtype=np.float32)
    if raw.ndim != 1:
        raise ValueError(f"Expected 1D intensity array, got shape {raw.shape}")
    if clip_max <= 0:
        raise ValueError(f"clip_max must be positive, got {clip_max}")

    norm = np.clip(raw, 0.0, float(clip_max)) / float(clip_max)
    norm = np.ascontiguousarray(norm, dtype=np.float32)
    if norm.size > 0:
        if float(np.min(norm)) < 0.0 or float(np.max(norm)) > 1.0:
            raise AssertionError("Normalized DALES intensity escaped [0.0, 1.0] bounds")
        q01, q50, q99 = np.percentile(norm, [1, 50, 99])
        quantiles = {
            "min": float(np.min(norm)),
            "p01": float(q01),
            "p50": float(q50),
            "p99": float(q99),
            "max": float(np.max(norm)),
        }
    else:
        quantiles = {"min": 0.0, "p01": 0.0, "p50": 0.0, "p99": 0.0, "max": 0.0}
    return norm, quantiles


def download_dales_checkpoint(spec: ModelSpec, dest_path: str | Path) -> Path:
    """Download DALES SPT checkpoint atomically and verify MD5/SHA-256 against manifest."""
    target = Path(dest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        verify_checkpoint_file(target, spec)
        return target

    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".tmp_ckpt_", suffix=".ckpt")
    os.close(fd)
    try:
        with urlopen(spec.checkpoint_url, timeout=120) as resp, open(tmp_name, "wb") as out_f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out_f.write(chunk)
        os.replace(tmp_name, target)
        verify_checkpoint_file(target, spec)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        if target.exists():
            try:
                verify_checkpoint_file(target, spec)
            except ManifestVerificationError:
                target.unlink(missing_ok=True)
        raise
    return target


@contextmanager
def _spt_repo_context(spt_repo_dir: Path) -> Iterator[None]:
    """Temporarily prepend spt_repo_dir to sys.path and set PROJECT_ROOT for Hydra."""
    repo_str = str(spt_repo_dir.resolve())
    prev_cwd = os.getcwd()
    prev_root = os.environ.get("PROJECT_ROOT")
    added = False
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
        added = True
    os.environ["PROJECT_ROOT"] = repo_str
    os.chdir(repo_str)
    try:
        yield
    finally:
        os.chdir(prev_cwd)
        if prev_root is None:
            os.environ.pop("PROJECT_ROOT", None)
        else:
            os.environ["PROJECT_ROOT"] = prev_root
        if added and repo_str in sys.path:
            sys.path.remove(repo_str)


class DalesSptAdapter:
    """Adapter executing official drprojects/superpoint_transformer v3.1 DALES inference."""

    def __init__(
        self,
        spec: ModelSpec,
        spt_repo_dir: str | Path,
        ckpt_path: str | Path,
        tiling_cfg: TilingConfig | None = None,
    ) -> None:
        self.spec = spec
        self.spt_repo_dir = Path(spt_repo_dir)
        self.ckpt_path = Path(ckpt_path)
        self.tiling_cfg = tiling_cfg or TilingConfig()
        self._runtime_bundle: dict[str, Any] | None = None

    def verify_runtime_contracts(
        self,
        *,
        audit: LasAuditReport | None = None,
        has_rgb: bool = True,
        has_intensity: bool = True,
        has_nir: bool = False,
    ) -> dict[str, Any]:
        """Verify modality compatibility, upstream git commit, and checkpoint digests."""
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
        head_sha = verify_repo_commit(self.spt_repo_dir, self.spec)
        ckpt_meta = verify_checkpoint_file(self.ckpt_path, self.spec)
        return {"repo_commit": head_sha, "checkpoint": ckpt_meta}

    def _load_runtime_bundle(self, device: str) -> dict[str, Any]:
        """Lazy-load official SPT v3.1 Hydra config, transforms, and strict checkpoint."""
        if self._runtime_bundle is not None:
            return self._runtime_bundle

        import hydra
        import torch

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested for DalesSptAdapter, but CUDA is unavailable.")

        with _spt_repo_context(self.spt_repo_dir):
            from src.data import Data
            from src.transforms import instantiate_transforms
            from src.utils import init_config

            cfg = init_config(
                overrides=[
                    "experiment=semantic/dales_11g",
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
            "device": device,
        }
        return self._runtime_bundle

    def infer_tile_gpu(
        self,
        tile_xyz: np.ndarray,
        tile_intensity: np.ndarray,
        *,
        device: str = "cuda",
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Run official SPT v3.1 pre_transform, forward pass, and exact restoration on one tile."""
        import torch

        n_tile = len(tile_xyz)
        if n_tile == 0:
            raise ValueError("Cannot run SPT inference on an empty tile")

        bundle = self._load_runtime_bundle(device)
        Data = bundle["Data"]
        pre_transform = bundle["pre_transform"]
        on_device_test_transform = bundle["on_device_test_transform"]
        model = bundle["model"]

        clip_max = float(
            self.spec.normalization.get("intensity", {}).get("clip_max", 60000.0)
        )
        norm_intensity, _ = normalize_dales_intensity(tile_intensity, clip_max=clip_max)

        pos_offset = np.min(tile_xyz.astype(np.float64), axis=0)
        local_xyz = (tile_xyz.astype(np.float64) - pos_offset).astype(np.float32)

        data = Data(
            pos=torch.from_numpy(local_xyz),
            pos_offset=torch.from_numpy(pos_offset.astype(np.float64)),
            intensity=torch.from_numpy(norm_intensity),
        )

        with _spt_repo_context(self.spt_repo_dir):
            nag = pre_transform(data)

            # Gate-3/4 NAG & graph invariants (prevents Failure 2: no edges in Data)
            if getattr(nag, "num_levels", 0) < 2:
                raise RuntimeError(f"Expected NAG num_levels >= 2, got {getattr(nag, 'num_levels', 0)}")
            if getattr(nag[0], "sub", None) is None:
                raise RuntimeError("Missing nag[0].sub inverse index mapping (load_full_res_idx=True required)")
            if getattr(nag[1], "edge_index", None) is None or nag[1].edge_index.numel() == 0:
                raise RuntimeError("SPT pre_transform produced empty level-1 horizontal graph edges")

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

    def infer_cloud_tiled(
        self,
        xyz: np.ndarray,
        raw_intensity: np.ndarray,
        *,
        device: str = "cuda",
        cache: StageCache | None = None,
        cache_key: str | None = None,
        audit: LasAuditReport | None = None,
        max_halo_points: int = 1_200_000,
        verbose: bool = True,
    ) -> DalesInferenceResult:
        """Run halo-tiled SPT v3.1 inference and restore 1-to-1 full-resolution probabilities."""
        t0 = time.perf_counter()
        n = len(xyz)
        _, intensity_q = normalize_dales_intensity(
            raw_intensity,
            clip_max=float(self.spec.normalization.get("intensity", {}).get("clip_max", 60000.0)),
        )

        if cache is not None and cache_key is not None and cache.exists("dales_spt", cache_key):
            arrays, meta = cache.load_arrays("dales_spt", cache_key)
            probs = arrays["probs"].astype(np.float16)
            pred = np.argmax(probs, axis=1).astype(np.uint8)
            if verbose:
                print(
                    f"[SPT v3.1] Cache HIT ({cache_key}): {len(probs):,} pts, "
                    f"{int(meta.get('tile_count', 0))} tiles",
                    flush=True,
                )
            return DalesInferenceResult(
                probs=probs,
                pred=pred,
                tile_count=int(meta.get("tile_count", 0)),
                peak_vram_mb=meta.get("peak_vram_mb"),
                elapsed_sec=time.perf_counter() - t0,
                intensity_quantiles=intensity_q,
            )

        self.verify_runtime_contracts(audit=audit)
        tiles = plan_halo_tiles(
            xyz[:, :2],
            tile_size_m=float(self.tiling_cfg.tile_size_m),
            halo_m=float(self.tiling_cfg.halo_m),
            max_halo_points=max_halo_points,
        )
        if verbose:
            print(
                f"[SPT v3.1] Planned {len(tiles)} halo tiles for {n:,} pts "
                f"(tile={self.tiling_cfg.tile_size_m}m, halo={self.tiling_cfg.halo_m}m, "
                f"max_halo_pts={max_halo_points:,})",
                flush=True,
            )
        restorer = FullResRestorer(n_points=n, num_classes=self.spec.num_classes)
        peak_vram_mb = 0.0
        tiles_dir: Path | None = None
        if cache is not None and cache_key is not None:
            tiles_dir = cache.entry_dir("dales_spt", cache_key) / "tiles"
            tiles_dir.mkdir(parents=True, exist_ok=True)

        torch_mod = None
        if device.startswith("cuda"):
            import torch as torch_mod  # type: ignore[no-redef]

        resumed_count = 0
        ran_count = 0
        t_infer_start = time.perf_counter()

        for idx_t, tile in enumerate(tiles, start=1):
            t_tile = time.perf_counter()
            n_core = int(np.sum(tile.core_mask))
            tile_cache_path = tiles_dir / f"{tile.tile_id}.npz" if tiles_dir is not None else None
            loaded_from_tile_cache = False

            if tile_cache_path is not None and tile_cache_path.is_file():
                try:
                    with np.load(tile_cache_path) as npz:
                        c_probs = npz["core_probs"]
                        c_pred = npz["core_pred"]
                    if c_probs.shape == (n_core, self.spec.num_classes) and c_pred.shape == (n_core,):
                        restorer.scatter_core(tile, c_probs, c_pred)
                        loaded_from_tile_cache = True
                        resumed_count += 1
                except Exception:
                    loaded_from_tile_cache = False

            if loaded_from_tile_cache:
                if verbose:
                    print(
                        f"[SPT v3.1] Tile {idx_t}/{len(tiles)} ({tile.tile_id}): "
                        f"RESUMED from cache ({n_core:,} core)",
                        flush=True,
                    )
                continue

            tile_probs, tile_pred, tile_vram = self.infer_tile_gpu(
                xyz[tile.halo_indices],
                raw_intensity[tile.halo_indices],
                device=device,
            )
            peak_vram_mb = max(peak_vram_mb, tile_vram)
            core_probs = np.ascontiguousarray(tile_probs[tile.core_mask], dtype=np.float16)
            core_pred = np.ascontiguousarray(tile_pred[tile.core_mask], dtype=np.uint8)
            restorer.scatter_core(tile, core_probs, core_pred)
            del tile_probs, tile_pred

            if tile_cache_path is not None:
                fd, tmp_npz = tempfile.mkstemp(dir=tiles_dir, prefix=f".tmp_{tile.tile_id}_", suffix=".npz")
                os.close(fd)
                try:
                    np.savez(tmp_npz, core_probs=core_probs, core_pred=core_pred)
                    os.replace(tmp_npz, tile_cache_path)
                except Exception:
                    if os.path.exists(tmp_npz):
                        os.unlink(tmp_npz)
                    raise
            del core_probs, core_pred

            if torch_mod is not None and device.startswith("cuda"):
                torch_mod.cuda.empty_cache()
            gc.collect()
            ran_count += 1

            if verbose:
                dt_tile = time.perf_counter() - t_tile
                elapsed_gpu = time.perf_counter() - t_infer_start
                eta_min = ((elapsed_gpu / max(ran_count, 1)) * (len(tiles) - idx_t)) / 60.0
                print(
                    f"[SPT v3.1] Tile {idx_t}/{len(tiles)} ({tile.tile_id}): "
                    f"{len(tile.halo_indices):,} halo ({n_core:,} core) | "
                    f"{dt_tile:.1f}s | peak VRAM {tile_vram:.0f} MB | ETA {eta_min:.1f}m",
                    flush=True,
                )

        probs, pred = restorer.finalize()
        elapsed = time.perf_counter() - t0

        if cache is not None and cache_key is not None:
            cache.save_arrays(
                "dales_spt",
                cache_key,
                {"probs": probs},
                metadata={
                    "tile_count": len(tiles),
                    "resumed_tiles": resumed_count,
                    "peak_vram_mb": peak_vram_mb,
                    "elapsed_sec": elapsed,
                    "commit_sha": self.spec.commit_sha,
                    "checkpoint_sha256": self.spec.sha256,
                },
            )
            if tiles_dir is not None and tiles_dir.exists():
                shutil.rmtree(tiles_dir, ignore_errors=True)

        return DalesInferenceResult(
            probs=probs,
            pred=pred,
            tile_count=len(tiles),
            peak_vram_mb=peak_vram_mb,
            elapsed_sec=elapsed,
            intensity_quantiles=intensity_q,
        )
