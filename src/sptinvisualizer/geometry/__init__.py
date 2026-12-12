"""Deterministic geometry refinement, two-pass supports, and 3D catenary RANSAC."""

from sptinvisualizer.geometry.catenary_ransac import (
    CatenaryModel,
    extract_catenaries_ransac,
    fit_catenary_1d,
)
from sptinvisualizer.geometry.roads import RoadEvidenceResult, compute_road_child_evidence
from sptinvisualizer.geometry.roofs import RoofRefinementResult, refine_building_roofs
from sptinvisualizer.geometry.supports import (
    SpanHypothesis,
    SupportCandidate,
    detect_pass1_supports,
)
from sptinvisualizer.geometry.vector_export import (
    export_catenaries_dxf,
    export_catenaries_geojson,
)
from sptinvisualizer.geometry.wires import WireAndSupportResult, run_two_pass_wire_and_support

__all__ = [
    "CatenaryModel",
    "RoadEvidenceResult",
    "RoofRefinementResult",
    "SpanHypothesis",
    "SupportCandidate",
    "WireAndSupportResult",
    "compute_road_child_evidence",
    "detect_pass1_supports",
    "export_catenaries_dxf",
    "export_catenaries_geojson",
    "extract_catenaries_ransac",
    "fit_catenary_1d",
    "refine_building_roofs",
    "run_two_pass_wire_and_support",
]
