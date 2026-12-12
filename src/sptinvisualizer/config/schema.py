"""Typed configuration schema, YAML I/O, and canonical hashing for SPTinVisualizer v8."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ExportConfig:
    """ASPRS LAS/LAZ export policy settings."""

    profile: str = "A"
    write_laz: bool = False
    write_extra_bytes: bool = True

    def validate(self) -> None:
        if self.profile not in {"A", "B"}:
            raise ValueError(f"ExportConfig.profile must be 'A' or 'B', got {self.profile!r}")


@dataclass
class PreprocessingConfig:
    """Non-destructive anomaly, terrain, DTM/HAG, and PCA settings."""

    elm_cell_m: float = 10.0
    elm_class: int = 7
    elm_threshold_m: float = 1.0
    sor_mean_k: int = 12
    sor_multiplier: float = 3.0

    smrf_cell_m: float = 0.75
    smrf_window_m: float = 30.0
    smrf_slope: float = 0.15
    smrf_threshold_m: float = 0.35
    smrf_scalar: float = 1.1
    smrf_returns_default: str = "last,only"
    smrf_returns_zero_fallback: str = "first,intermediate,last,only"

    csf_resolution_m: float = 1.0
    csf_rigidness: int = 2
    csf_threshold_m: float = 0.35
    csf_smooth: bool = True
    csf_hdiff_m: float = 0.30

    dtm_resolution_m: float = 0.75
    hag_delaunay_count: int = 10
    hag_max_nearest_dist_m: float = 10.0
    collinear_area_eps: float = 1e-6
    duplicate_xy_eps_m: float = 1e-4

    pca_knn: int = 18


@dataclass
class TilingConfig:
    """Spatial tiling parameters with halo overlap for neural inference."""

    tile_size_m: float = 100.0
    halo_m: float = 15.0


@dataclass
class ModelsConfig:
    """Model manifest and optional specialist gating configuration."""

    manifest_path: str = "configs/model_compatibility_manifest.json"
    enable_dales_spt: bool = True
    enable_gridnet_spt: bool = False
    gridnet_tile_size_m: float = 50.0


@dataclass
class GeometryConfig:
    """Configurable experimental thresholds for Gate-7 geometric specialists."""

    # Building roof refinement
    roof_min_hag_m: float = 1.5
    roof_shed_min_hag_m: float = 1.0
    roof_pca_knn: int = 18
    roof_normal_angle_deg: float = 12.5
    roof_plane_dist_m: float = 0.12
    roof_overhang_dist_m: float = 0.25
    roof_min_area_m2: float = 10.0

    # Pass-1 vertical support slicing & span pairing
    support_radius_xy_m: float = 0.7
    support_slice_dz_m: float = 2.0
    support_bin_height_m: float = 0.75
    support_min_hag_max_m: float = 5.0
    support_max_hag_min_m: float = 1.5
    support_canopy_reject_r_m: float = 1.75
    span_min_length_m: float = 10.0
    span_max_length_m: float = 400.0

    # Pass-2 wire candidates & 3D Catenary RANSAC
    wire_min_hag_m: float = 3.0
    wire_min_linearity: float = 0.70
    catenary_delta_m: float = 0.55
    catenary_min_inliers: int = 7
    catenary_max_nz: float = 1e-8
    catenary_min_sag_a_m: float = 5.0
    catenary_max_sag_a_m: float = 50000.0

    # Child support thresholds
    tower_min_hag_max_m: float = 15.0
    tower_min_footprint_m: float = 3.0
    tower_min_points: int = 100
    utility_pole_max_width_m: float = 1.5
    light_pole_road_buffer_m: float = 8.0


@dataclass
class FusionConfig:
    """Hierarchical ontology calibration and abstention settings."""

    tau_abstain: float = 0.50
    tau_disagree: float = 0.30
    require_labeled_val_for_calibration: bool = True
    spatial_block_buffer_m: float = 20.0


@dataclass
class PipelineConfig:
    """Top-level SPTinVisualizer v8 configuration."""

    project_version: str = "8.0.0.dev0"
    cache_dir: str = "cache"
    artifacts_dir: str = "artifacts"
    logs_dir: str = "logs"
    checkpoints_dir: str = "checkpoints"
    export: ExportConfig = field(default_factory=ExportConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    tiling: TilingConfig = field(default_factory=TilingConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)

    def validate(self) -> None:
        self.export.validate()
        if self.tiling.tile_size_m <= 0 or self.tiling.halo_m < 0:
            raise ValueError("Invalid tiling dimensions in TilingConfig.")
        if self.preprocessing.hag_max_nearest_dist_m <= 0:
            raise ValueError("hag_max_nearest_dist_m must be positive.")
        if not (0.0 <= self.fusion.tau_abstain <= 1.0):
            raise ValueError("fusion.tau_abstain must be in [0, 1].")
        if not (0.0 <= self.fusion.tau_disagree <= 1.0):
            raise ValueError("fusion.tau_disagree must be in [0, 1].")


def config_to_dict(cfg: PipelineConfig) -> dict[str, Any]:
    """Convert a PipelineConfig into a plain JSON-serializable dictionary."""
    return asdict(cfg)


def config_hash(cfg: PipelineConfig) -> str:
    """Compute canonical SHA-256 hash of a PipelineConfig."""
    payload = json.dumps(config_to_dict(cfg), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _merge_dataclass(cls: type[Any], data: dict[str, Any] | None) -> Any:
    if data is None:
        return cls()
    valid_fields = set(cls.__dataclass_fields__.keys())
    unknown = set(data.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown configuration keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a PipelineConfig from a YAML file."""
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(raw).__name__}")

    top_known = {
        "project_version",
        "cache_dir",
        "artifacts_dir",
        "logs_dir",
        "checkpoints_dir",
        "export",
        "preprocessing",
        "tiling",
        "models",
        "geometry",
        "fusion",
    }
    unknown_top = set(raw.keys()) - top_known
    if unknown_top:
        raise ValueError(f"Unknown top-level configuration keys: {sorted(unknown_top)}")

    cfg = PipelineConfig(
        project_version=raw.get("project_version", "8.0.0.dev0"),
        cache_dir=raw.get("cache_dir", "cache"),
        artifacts_dir=raw.get("artifacts_dir", "artifacts"),
        logs_dir=raw.get("logs_dir", "logs"),
        checkpoints_dir=raw.get("checkpoints_dir", "checkpoints"),
        export=_merge_dataclass(ExportConfig, raw.get("export")),
        preprocessing=_merge_dataclass(PreprocessingConfig, raw.get("preprocessing")),
        tiling=_merge_dataclass(TilingConfig, raw.get("tiling")),
        models=_merge_dataclass(ModelsConfig, raw.get("models")),
        geometry=_merge_dataclass(GeometryConfig, raw.get("geometry")),
        fusion=_merge_dataclass(FusionConfig, raw.get("fusion")),
    )
    cfg.validate()
    return cfg


def save_config(cfg: PipelineConfig, path: str | Path) -> Path:
    """Validate and write a PipelineConfig to YAML."""
    cfg.validate()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        yaml.safe_dump(config_to_dict(cfg), sort_keys=False),
        encoding="utf-8",
    )
    return out_path
