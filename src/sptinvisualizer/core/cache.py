"""Atomic, hash-verified stage caching for intermediate arrays and JSON payloads."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from sptinvisualizer.core.hashing import sha256_file


class CacheIntegrityError(RuntimeError):
    """Raised when a cached stage artifact fails hash or completeness verification."""


class StageCache:
    """Content- and config-hash keyed stage cache with atomic commit markers."""

    def __init__(self, cache_root: str | Path) -> None:
        self.cache_root = Path(cache_root)
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def entry_dir(self, stage_name: str, key: str) -> Path:
        return self.cache_root / stage_name / key

    def _marker_path(self, stage_name: str, key: str) -> Path:
        return self.entry_dir(stage_name, key) / ".complete.json"

    def exists(self, stage_name: str, key: str) -> bool:
        marker = self._marker_path(stage_name, key)
        if not marker.is_file():
            return False
        try:
            manifest = json.loads(marker.read_text(encoding="utf-8"))
            payload_file = self.entry_dir(stage_name, key) / manifest["payload_filename"]
            if not payload_file.is_file():
                return False
            return sha256_file(payload_file) == manifest["payload_sha256"]
        except (OSError, KeyError, json.JSONDecodeError):
            return False

    def _atomic_write_text(self, target: Path, text: str) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".tmp_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def save_arrays(
        self,
        stage_name: str,
        key: str,
        arrays: dict[str, np.ndarray],
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Atomically persist named numpy arrays and integrity metadata."""
        d = self.entry_dir(stage_name, key)
        d.mkdir(parents=True, exist_ok=True)
        payload_path = d / "arrays.npz"

        fd, tmp_name = tempfile.mkstemp(dir=d, prefix=".tmp_", suffix=".npz")
        os.close(fd)
        try:
            np.savez(tmp_name, **arrays)
            os.replace(tmp_name, payload_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        manifest = {
            "stage_name": stage_name,
            "key": key,
            "kind": "npz",
            "payload_filename": "arrays.npz",
            "payload_sha256": sha256_file(payload_path),
            "array_shapes": {k: list(v.shape) for k, v in arrays.items()},
            "array_dtypes": {k: str(v.dtype) for k, v in arrays.items()},
            "metadata": metadata or {},
        }
        self._atomic_write_text(self._marker_path(stage_name, key), json.dumps(manifest, indent=2))
        return d

    def load_arrays(self, stage_name: str, key: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Load cached numpy arrays after verifying SHA-256 payload integrity."""
        marker = self._marker_path(stage_name, key)
        if not marker.is_file():
            raise CacheIntegrityError(f"Cache marker missing for {stage_name}/{key}")

        try:
            manifest = json.loads(marker.read_text(encoding="utf-8"))
            payload_path = self.entry_dir(stage_name, key) / manifest["payload_filename"]
            expected_hash = manifest["payload_sha256"]
        except (OSError, KeyError, json.JSONDecodeError) as exc:
            raise CacheIntegrityError(f"Corrupt cache marker for {stage_name}/{key}: {exc}") from exc

        if not payload_path.is_file():
            raise CacheIntegrityError(f"Cached payload missing: {payload_path}")

        actual_hash = sha256_file(payload_path)
        if actual_hash != expected_hash:
            raise CacheIntegrityError(
                f"Hash mismatch for {payload_path}: expected {expected_hash}, got {actual_hash}"
            )

        with np.load(payload_path, allow_pickle=False) as npz:
            arrays = {k: npz[k] for k in npz.files}
        return arrays, dict(manifest.get("metadata", {}))

    def save_json(self, stage_name: str, key: str, payload: dict[str, Any]) -> Path:
        """Atomically persist a JSON stage artifact with integrity marker."""
        d = self.entry_dir(stage_name, key)
        d.mkdir(parents=True, exist_ok=True)
        payload_path = d / "payload.json"
        self._atomic_write_text(payload_path, json.dumps(payload, indent=2, sort_keys=True))
        manifest = {
            "stage_name": stage_name,
            "key": key,
            "kind": "json",
            "payload_filename": "payload.json",
            "payload_sha256": sha256_file(payload_path),
        }
        self._atomic_write_text(self._marker_path(stage_name, key), json.dumps(manifest, indent=2))
        return payload_path

    def load_json(self, stage_name: str, key: str) -> dict[str, Any]:
        """Load a cached JSON payload after verifying SHA-256 integrity."""
        marker = self._marker_path(stage_name, key)
        if not marker.is_file():
            raise CacheIntegrityError(f"Cache marker missing for {stage_name}/{key}")
        manifest = json.loads(marker.read_text(encoding="utf-8"))
        payload_path = self.entry_dir(stage_name, key) / manifest["payload_filename"]
        if not payload_path.is_file():
            raise CacheIntegrityError(f"Cached JSON missing: {payload_path}")
        actual_hash = sha256_file(payload_path)
        if actual_hash != manifest["payload_sha256"]:
            raise CacheIntegrityError(
                f"Hash mismatch for {payload_path}: expected {manifest['payload_sha256']}, got {actual_hash}"
            )
        return json.loads(payload_path.read_text(encoding="utf-8"))
