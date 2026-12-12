"""Non-destructive LAS/LAZ inspection, PDRF migration, and point-preserving export."""

from sptinvisualizer.io.extra_bytes import (
    CC_MAX_SAFE_INT,
    DIAGNOSTIC_EXTRA_DIMS,
    PROFILE_B_EXTENDED_CLASS_DIM,
    DiagnosticExtraBytes,
    attach_diagnostic_extra_bytes,
    ensure_extra_dims,
)
from sptinvisualizer.io.inspector import LasAuditReport, inspect_las, load_source_las
from sptinvisualizer.io.pdrf_migration import (
    PDRF_UPGRADE_MAP,
    MigrationProvenance,
    build_output_las,
)
from sptinvisualizer.io.preservation import (
    PreservationError,
    PreservationReport,
    verify_las_preservation,
)
from sptinvisualizer.io.writer import write_classified_las

__all__ = [
    "CC_MAX_SAFE_INT",
    "DIAGNOSTIC_EXTRA_DIMS",
    "DiagnosticExtraBytes",
    "LasAuditReport",
    "MigrationProvenance",
    "PDRF_UPGRADE_MAP",
    "PROFILE_B_EXTENDED_CLASS_DIM",
    "PreservationError",
    "PreservationReport",
    "attach_diagnostic_extra_bytes",
    "build_output_las",
    "ensure_extra_dims",
    "inspect_las",
    "load_source_las",
    "verify_las_preservation",
    "write_classified_las",
]
