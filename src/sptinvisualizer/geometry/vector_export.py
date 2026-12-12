"""Optional external 3D catenary vector export (GeoJSON / DXF) with zero synthetic LAS points."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sptinvisualizer.geometry.catenary_ransac import CatenaryModel


def export_catenaries_geojson(
    wires: list[CatenaryModel],
    out_path: str | Path,
    *,
    num_samples: int = 25,
) -> Path:
    """Export fitted 3D catenary curves as an RFC 7946 GeoJSON FeatureCollection."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    n_pts = max(2, int(num_samples))

    features = []
    for wire in wires:
        s_vals = np.linspace(wire.s_min, wire.s_max, n_pts)
        coords = [[float(x), float(y), float(z)] for x, y, z in wire.evaluate_xyz(s_vals)]
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {
                    "wire_id": int(wire.wire_id),
                    "asprs_class": int(wire.wire_class),
                    "catenary_a": float(wire.a),
                    "catenary_s0": float(wire.s0),
                    "catenary_z0": float(wire.z0),
                    "span_length_m": float(wire.span_length_m),
                    "rmse_m": float(wire.rmse_m),
                    "inlier_count": int(len(wire.inlier_indices)),
                    "continuity_ratio": float(wire.continuity_ratio),
                },
            }
        )

    payload = {"type": "FeatureCollection", "features": features}
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def export_catenaries_dxf(
    wires: list[CatenaryModel],
    out_path: str | Path,
    *,
    num_samples: int = 25,
) -> Path:
    """Export fitted 3D catenary curves as ASCII DXF 3D POLYLINE entities."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    n_pts = max(2, int(num_samples))

    lines: list[str] = [
        "0", "SECTION",
        "2", "ENTITIES",
    ]
    for wire in wires:
        layer = "GUARD_WIRE_13" if wire.wire_class == 13 else "CONDUCTOR_14"
        lines.extend(["0", "POLYLINE", "8", layer, "66", "1", "70", "8"])
        s_vals = np.linspace(wire.s_min, wire.s_max, n_pts)
        for x, y, z in wire.evaluate_xyz(s_vals):
            lines.extend([
                "0", "VERTEX",
                "8", layer,
                "70", "32",
                "10", f"{float(x):.6f}",
                "20", f"{float(y):.6f}",
                "30", f"{float(z):.6f}",
            ])
        lines.extend(["0", "SEQEND"])

    lines.extend(["0", "ENDSEC", "0", "EOF"])
    target.write_text("\n".join(lines) + "\n", encoding="ascii")
    return target
