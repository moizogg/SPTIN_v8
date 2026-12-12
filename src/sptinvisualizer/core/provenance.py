"""Run provenance tracking and JSON report serialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
from typing import Any


@dataclass
class RunProvenance:
    """Immutable audit record of a pipeline execution."""

    run_id: str
    code_version: str
    input_file_sha256: str
    config_sha256: str
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    git_commit: str | None = None
    environment: dict[str, Any] = field(
        default_factory=lambda: {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        }
    )
    models: dict[str, dict[str, Any]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    stage_timings_sec: dict[str, float] = field(default_factory=dict)
    gpu_info: dict[str, Any] | None = None
    calibration_applied: bool = False

    def register_model(
        self,
        model_key: str,
        *,
        commit_sha: str | None,
        checkpoint_sha256: str | None,
        commercial_clearance_obtained: bool,
        note: str = "",
    ) -> None:
        self.models[model_key] = {
            "commit_sha": commit_sha,
            "checkpoint_sha256": checkpoint_sha256,
            "commercial_clearance_obtained": commercial_clearance_obtained,
            "note": note,
        }

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path
