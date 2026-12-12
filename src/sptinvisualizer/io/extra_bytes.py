"""CloudCompare-safe diagnostic Extra Bytes definitions and idempotent attachment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import laspy
import numpy as np

CC_MAX_SAFE_INT = 1 << 24

DIAGNOSTIC_EXTRA_DIMS: list[tuple[str, np.dtype, str]] = [
    ("confidence", np.dtype(np.float32), "Posterior confidence [0,1]"),
    ("model_disagreement", np.dtype(np.float32), "Ontology JSD disagree [0,1]"),
    ("asset_type", np.dtype(np.uint8), "Asset 0=no 1=twr 2=util 3=lgt"),
    ("object_id", np.dtype(np.int32), "Object ID (<2^24 CC safe)"),
    ("classification_source", np.dtype(np.uint8), "Class src 1-7 (7=abstained)"),
    ("hag_valid", np.dtype(np.uint8), "HAG valid 0=unk 1=del 2=nn"),
    ("anomaly_flag", np.dtype(np.uint8), "Anomaly flag 0=ok 1=elm 2=sor"),
]

PROFILE_B_EXTENDED_CLASS_DIM: tuple[str, np.dtype, str] = (
    "extended_class",
    np.dtype(np.uint8),
    "Full 8-bit ASPRS class",
)


@dataclass
class DiagnosticExtraBytes:
    """Per-point diagnostic arrays aligned 1-to-1 with original LAS indices."""

    confidence: np.ndarray
    model_disagreement: np.ndarray
    asset_type: np.ndarray
    object_id: np.ndarray
    classification_source: np.ndarray
    hag_valid: np.ndarray
    anomaly_flag: np.ndarray

    @classmethod
    def zeros(cls, n_points: int) -> "DiagnosticExtraBytes":
        """Create zero-initialized diagnostic arrays of exact required dtypes."""
        return cls(
            confidence=np.zeros(n_points, dtype=np.float32),
            model_disagreement=np.zeros(n_points, dtype=np.float32),
            asset_type=np.zeros(n_points, dtype=np.uint8),
            object_id=np.zeros(n_points, dtype=np.int32),
            classification_source=np.zeros(n_points, dtype=np.uint8),
            hag_valid=np.zeros(n_points, dtype=np.uint8),
            anomaly_flag=np.zeros(n_points, dtype=np.uint8),
        )

    def validate(self, n_points: int) -> None:
        """Validate lengths, exact dtypes, and CloudCompare float32-safe integer bounds."""
        expected = {
            "confidence": np.dtype(np.float32),
            "model_disagreement": np.dtype(np.float32),
            "asset_type": np.dtype(np.uint8),
            "object_id": np.dtype(np.int32),
            "classification_source": np.dtype(np.uint8),
            "hag_valid": np.dtype(np.uint8),
            "anomaly_flag": np.dtype(np.uint8),
        }
        for name, dtype in expected.items():
            arr = getattr(self, name)
            if not isinstance(arr, np.ndarray):
                raise TypeError(f"Extra Byte '{name}' must be a numpy.ndarray")
            if arr.shape != (n_points,):
                raise ValueError(
                    f"Extra Byte '{name}' shape mismatch: expected ({n_points},), got {arr.shape}"
                )
            if arr.dtype != dtype:
                raise TypeError(
                    f"Extra Byte '{name}' dtype mismatch: expected {dtype}, got {arr.dtype}"
                )
        if n_points > 0 and int(np.max(np.abs(self.object_id))) >= CC_MAX_SAFE_INT:
            raise ValueError(
                f"object_id exceeds CloudCompare float32-safe limit (< {CC_MAX_SAFE_INT})"
            )

    def as_dict(self) -> dict[str, np.ndarray]:
        return {
            "confidence": self.confidence,
            "model_disagreement": self.model_disagreement,
            "asset_type": self.asset_type,
            "object_id": self.object_id,
            "classification_source": self.classification_source,
            "hag_valid": self.hag_valid,
            "anomaly_flag": self.anomaly_flag,
        }


def ensure_extra_dims(
    las: laspy.LasData,
    dims: Iterable[tuple[str, np.dtype, str]],
) -> None:
    """Idempotently add missing Extra Bytes dimensions without duplicating existing ones."""
    existing_map = {dim.name: dim for dim in las.point_format.extra_dimensions}
    to_add: list[laspy.ExtraBytesParams] = []
    for name, dtype, description in dims:
        np_dtype = np.dtype(dtype)
        if name in existing_map:
            existing_dtype = np.dtype(existing_map[name].dtype)
            if existing_dtype != np_dtype:
                raise ValueError(
                    f"Existing Extra Byte '{name}' has dtype {existing_dtype}, expected {np_dtype}"
                )
            continue
        desc_32 = description.encode("ascii", errors="replace")[:32].decode("ascii")
        to_add.append(laspy.ExtraBytesParams(name=name, type=np_dtype, description=desc_32))
    if to_add:
        las.add_extra_dims(to_add)


def attach_diagnostic_extra_bytes(
    las: laspy.LasData,
    extra_bytes: DiagnosticExtraBytes,
) -> None:
    """Attach validated diagnostic Extra Bytes to a LasData instance."""
    n_points = len(las.points)
    extra_bytes.validate(n_points)
    ensure_extra_dims(las, DIAGNOSTIC_EXTRA_DIMS)
    for name, arr in extra_bytes.as_dict().items():
        setattr(las, name, arr)
