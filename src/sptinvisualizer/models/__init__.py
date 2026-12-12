"""Neural model manifests, tiling, SPT adapters, and full-resolution restoration."""

from sptinvisualizer.models.dales_spt import (
    DALES_CLASS_NAMES,
    DalesInferenceResult,
    DalesSptAdapter,
    download_dales_checkpoint,
    normalize_dales_intensity,
)
from sptinvisualizer.models.gridnet_spt import (
    GRIDNET_CLASS_NAMES,
    Gate8FeasibilityReport,
    GridNetInferenceResult,
    GridNetSptAdapter,
    normalize_gridnet_rgb_and_hsv,
)
from sptinvisualizer.models.manifest import (
    ManifestVerificationError,
    ModalityCompatibilityError,
    ModelSpec,
    load_model_manifest,
    validate_modality_compatibility,
    verify_checkpoint_file,
    verify_repo_commit,
)
from sptinvisualizer.models.restoration import (
    FullResRestorer,
    RestorationError,
    restore_from_spt_indices,
)
from sptinvisualizer.models.tiling import TileSpec, plan_halo_tiles

__all__ = [
    "DALES_CLASS_NAMES",
    "DalesInferenceResult",
    "DalesSptAdapter",
    "FullResRestorer",
    "GRIDNET_CLASS_NAMES",
    "Gate8FeasibilityReport",
    "GridNetInferenceResult",
    "GridNetSptAdapter",
    "ManifestVerificationError",
    "ModalityCompatibilityError",
    "ModelSpec",
    "RestorationError",
    "TileSpec",
    "download_dales_checkpoint",
    "load_model_manifest",
    "normalize_dales_intensity",
    "normalize_gridnet_rgb_and_hsv",
    "plan_halo_tiles",
    "restore_from_spt_indices",
    "validate_modality_compatibility",
    "verify_checkpoint_file",
    "verify_repo_commit",
]
