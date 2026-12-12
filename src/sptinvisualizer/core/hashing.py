"""Deterministic cryptographic hashing utilities for files, arrays, and stage keys."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 digest of a file without modifying it."""
    h = hashlib.sha256()
    with open(Path(path), "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute MD5 digest of a file (used for upstream md5sums.txt verification)."""
    h = hashlib.md5()
    with open(Path(path), "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    """Compute SHA-256 digest encoding shape, dtype, and contiguous raw bytes."""
    contiguous = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    header = f"{contiguous.dtype.str}:{contiguous.shape}:".encode("utf-8")
    h.update(header)
    h.update(contiguous.tobytes())
    return h.hexdigest()


def stage_cache_key(
    input_sha256: str,
    stage_name: str,
    config_sha256: str,
    extra: dict[str, Any] | None = None,
) -> str:
    """Build deterministic short cache key from input, stage, config, and optional extra params."""
    payload = {
        "input_sha256": input_sha256,
        "stage_name": stage_name,
        "config_sha256": config_sha256,
        "extra": extra or {},
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]
