"""Model compatibility manifest loading, modality gating, and digest verification."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import subprocess
from typing import Any

from sptinvisualizer.core.hashing import md5_file, sha256_file


class ManifestVerificationError(RuntimeError):
    """Raised when a repo commit or checkpoint digest fails manifest verification."""


class ModalityCompatibilityError(RuntimeError):
    """Raised when a model requires sensor channels absent from the input LAS."""


@dataclass
class ModelSpec:
    """Verified specification for a neural model and checkpoint."""

    key: str
    role: str
    status: str
    repo_url: str
    git_ref: str
    commit_sha: str | None
    checkpoint_url: str
    checkpoint_filename: str
    checkpoint_bytes: int | None
    md5: str | None
    sha256: str | None
    required_modalities: list[str]
    forbidden_modalities: list[str]
    nir_required: bool
    num_classes: int
    class_names: list[str]
    normalization: dict[str, Any] = field(default_factory=dict)
    licensing: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


def load_model_manifest(manifest_path: str | Path) -> dict[str, ModelSpec]:
    """Load and parse models from configs/model_compatibility_manifest.json."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model compatibility manifest not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    models_raw = payload.get("models")
    if not isinstance(models_raw, dict) or not models_raw:
        raise ManifestVerificationError(f"Invalid manifest schema in {path}: missing 'models' map")

    specs: dict[str, ModelSpec] = {}
    for key, entry in models_raw.items():
        specs[key] = ModelSpec(
            key=key,
            role=entry["role"],
            status=entry["status"],
            repo_url=entry["repo_url"],
            git_ref=entry["git_ref"],
            commit_sha=entry.get("commit_sha"),
            checkpoint_url=entry["checkpoint_url"],
            checkpoint_filename=entry["checkpoint_filename"],
            checkpoint_bytes=entry.get("checkpoint_bytes"),
            md5=entry.get("md5"),
            sha256=entry.get("sha256"),
            required_modalities=list(entry.get("required_modalities", [])),
            forbidden_modalities=list(entry.get("forbidden_modalities", [])),
            nir_required=bool(entry.get("nir_required", False)),
            num_classes=int(entry["num_classes"]),
            class_names=list(entry["class_names"]),
            normalization=dict(entry.get("normalization", {})),
            licensing=dict(entry.get("licensing", {})),
            raw=dict(entry),
        )
    return specs


def validate_modality_compatibility(
    spec: ModelSpec,
    *,
    has_rgb: bool,
    has_intensity: bool,
    has_nir: bool,
) -> None:
    """Hard-reject models requiring missing channels (never zero-fill absent NIR/RGB)."""
    if spec.nir_required and not has_nir:
        raise ModalityCompatibilityError(
            f"Model '{spec.key}' requires NIR channel, which is absent from input LAS."
        )

    available = {
        "xyz": True,
        "rgb": has_rgb,
        "intensity": has_intensity,
        "nir": has_nir,
    }
    missing = [m for m in spec.required_modalities if not available.get(m, False)]
    if missing:
        raise ModalityCompatibilityError(
            f"Model '{spec.key}' requires missing input modalities: {missing}"
        )


def verify_checkpoint_file(ckpt_path: str | Path, spec: ModelSpec) -> dict[str, Any]:
    """Verify checkpoint byte size, MD5, and SHA-256 against the manifest."""
    path = Path(ckpt_path)
    if not path.is_file():
        raise ManifestVerificationError(f"Checkpoint file not found: {path}")

    actual_bytes = path.stat().st_size
    if spec.checkpoint_bytes is not None and actual_bytes != spec.checkpoint_bytes:
        raise ManifestVerificationError(
            f"Checkpoint size mismatch for {path.name}: expected {spec.checkpoint_bytes} bytes, got {actual_bytes}"
        )

    actual_md5 = md5_file(path)
    if spec.md5 is not None and actual_md5 != spec.md5:
        raise ManifestVerificationError(
            f"Checkpoint MD5 mismatch for {path.name}: expected {spec.md5}, got {actual_md5}"
        )

    actual_sha256 = sha256_file(path)
    if spec.sha256 is not None and actual_sha256 != spec.sha256:
        raise ManifestVerificationError(
            f"Checkpoint SHA-256 mismatch for {path.name}: expected {spec.sha256}, got {actual_sha256}"
        )

    return {
        "path": str(path),
        "bytes": actual_bytes,
        "md5": actual_md5,
        "sha256": actual_sha256,
        "verified": True,
    }


def verify_repo_commit(repo_dir: str | Path, spec: ModelSpec) -> str:
    """Verify upstream git checkout matches pinned commit SHA in manifest."""
    repo = Path(repo_dir)
    if not repo.exists():
        raise ManifestVerificationError(f"Upstream repo directory not found: {repo}")
    head_sha = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if spec.commit_sha is not None and head_sha != spec.commit_sha:
        raise ManifestVerificationError(
            f"Repo commit mismatch for {spec.key}: expected {spec.commit_sha}, got {head_sha}"
        )
    return head_sha
