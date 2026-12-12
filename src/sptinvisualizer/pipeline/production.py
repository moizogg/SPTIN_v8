"""Phase 10 full production pipeline orchestrator with specialist failure isolation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np

from sptinvisualizer.config import PipelineConfig, config_hash
from sptinvisualizer.core import RunProvenance, StageCache, setup_logger, stage_cache_key
from sptinvisualizer.fusion import TemperatureScaler, resolve_hierarchical_fusion
from sptinvisualizer.geometry import (
    compute_road_child_evidence,
    export_catenaries_dxf,
    export_catenaries_geojson,
    refine_building_roofs,
    run_two_pass_wire_and_support,
)
from sptinvisualizer.io import (
    LasAuditReport,
    MigrationProvenance,
    PreservationReport,
    load_source_las,
    write_classified_las,
)
from sptinvisualizer.models import (
    DalesSptAdapter,
    GridNetSptAdapter,
    load_model_manifest,
    validate_modality_compatibility,
)
from sptinvisualizer.preprocessing import (
    classify_ground_evidence,
    compute_anomaly_flags,
    compute_local_pca_features,
    compute_robust_hag,
)


@dataclass
class ProductionRunResult:
    """Complete result bundle from run_production_pipeline."""

    output_las_path: Path
    provenance_json_path: Path
    vector_paths: dict[str, Path]
    audit: LasAuditReport
    migration_provenance: MigrationProvenance
    preservation_report: PreservationReport
    run_provenance: RunProvenance
    class_counts: dict[int, int]
    specialist_status: dict[str, str]
    cache_hits: dict[str, bool]


def run_production_pipeline(
    input_las: str | Path,
    output_las: str | Path,
    cfg: PipelineConfig,
    *,
    dales_probs: np.ndarray | None = None,
    dales_adapter: DalesSptAdapter | None = None,
    gridnet_probs: np.ndarray | None = None,
    gridnet_adapter: GridNetSptAdapter | None = None,
    calibrators: dict[str, TemperatureScaler] | None = None,
    export_vectors_dir: str | Path | None = None,
    device: str = "cuda",
    run_id: str | None = None,
) -> ProductionRunResult:
    """Execute full SPTinVisualizer v8 pipeline with isolated specialists and Gate-6 verification."""
    cfg.validate()
    if dales_probs is None and dales_adapter is None:
        raise ValueError(
            "Either precomputed dales_probs or a configured dales_adapter is required; "
            "SPTinVisualizer v8 never fabricates neural predictions."
        )

    logger = setup_logger("sptinvisualizer.production", log_dir=cfg.logs_dir)
    cache = StageCache(cfg.cache_dir)
    cfg_sha = config_hash(cfg)
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    cache_hits: dict[str, bool] = {}
    specialist_status: dict[str, str] = {}

    # Stage 1: Read-only LAS audit & load
    t0 = time.perf_counter()
    las, orig_idx, audit = load_source_las(input_las)
    n = audit.point_count
    xyz = np.column_stack(
        [
            np.asarray(las.x, dtype=np.float64),
            np.asarray(las.y, dtype=np.float64),
            np.asarray(las.z, dtype=np.float64),
        ]
    )
    ret_num = np.asarray(las.return_number, dtype=np.uint8)
    num_ret = np.asarray(las.number_of_returns, dtype=np.uint8)
    raw_intensity = (
        np.asarray(las.intensity, dtype=np.float32)
        if audit.has_intensity
        else np.zeros(n, dtype=np.float32)
    )
    raw_rgb = (
        np.column_stack(
            [
                np.asarray(las.red, dtype=np.uint16),
                np.asarray(las.green, dtype=np.uint16),
                np.asarray(las.blue, dtype=np.uint16),
            ]
        )
        if audit.has_rgb
        else None
    )
    timings["ingest_audit"] = time.perf_counter() - t0

    # Manifest & modality gate
    manifest = load_model_manifest(cfg.models.manifest_path)
    dales_spec = manifest["spt_v31_dales"]
    validate_modality_compatibility(
        dales_spec,
        has_rgb=audit.has_rgb,
        has_intensity=audit.has_intensity,
        has_nir=audit.has_nir,
    )

    # Stage 2: Cached Phase-3 preprocessing + PCA
    t0 = time.perf_counter()
    pre_key = stage_cache_key(
        audit.sha256,
        "preprocessing_prod_v8",
        cfg_sha,
        extra={"has_valid_returns": audit.has_valid_returns},
    )
    if cache.exists("preprocessing_prod", pre_key):
        arrs, _ = cache.load_arrays("preprocessing_prod", pre_key)
        anomaly_flag = arrs["anomaly_flag"]
        smrf_mask = arrs["smrf_mask"]
        csf_mask = arrs["csf_mask"]
        hag = arrs["hag"]
        hag_valid = arrs["hag_valid"]
        from sptinvisualizer.preprocessing.pca import PcaFeaturesResult

        pca = PcaFeaturesResult(
            linearity=arrs["pca_linearity"],
            planarity=arrs["pca_planarity"],
            scattering=arrs["pca_scattering"],
            verticality=arrs["pca_verticality"],
            normals=arrs["pca_normals"],
            curvature=arrs["pca_curvature"],
        )
        cache_hits["preprocessing"] = True
    else:
        base_pre_key = stage_cache_key(
            audit.sha256,
            "preprocessing_v8",
            cfg_sha,
            extra={"has_valid_returns": audit.has_valid_returns},
        )
        if cache.exists("preprocessing", base_pre_key):
            base_arrs, _ = cache.load_arrays("preprocessing", base_pre_key)
            anomaly_flag = base_arrs["anomaly_flag"]
            smrf_mask = base_arrs["smrf_mask"]
            csf_mask = base_arrs["csf_mask"]
            hag = base_arrs["hag"]
            hag_valid = base_arrs["hag_valid"]
        else:
            anom = compute_anomaly_flags(xyz, cfg.preprocessing)
            g_res = classify_ground_evidence(
                xyz,
                ret_num,
                num_ret,
                anom.anomaly_flag,
                cfg.preprocessing,
                has_valid_returns=audit.has_valid_returns,
            )
            dtm_path = cache.entry_dir("preprocessing_prod", pre_key) / "dtm_idw.tif"
            hag_res = compute_robust_hag(xyz, g_res.smrf_mask, cfg.preprocessing, dtm_path=dtm_path)
            anomaly_flag = anom.anomaly_flag
            smrf_mask = g_res.smrf_mask
            csf_mask = g_res.csf_mask
            hag = hag_res.hag
            hag_valid = hag_res.hag_valid
        pca = compute_local_pca_features(xyz, knn=cfg.preprocessing.pca_knn)
        cache.save_arrays(
            "preprocessing_prod",
            pre_key,
            {
                "orig_idx": orig_idx,
                "anomaly_flag": anomaly_flag,
                "smrf_mask": smrf_mask,
                "csf_mask": csf_mask,
                "hag": hag,
                "hag_valid": hag_valid,
                "pca_linearity": pca.linearity,
                "pca_planarity": pca.planarity,
                "pca_scattering": pca.scattering,
                "pca_verticality": pca.verticality,
                "pca_normals": pca.normals,
                "pca_curvature": pca.curvature,
            },
        )
        cache_hits["preprocessing"] = False
    timings["preprocessing"] = time.perf_counter() - t0

    # Stage 3: Primary DALES SPT v3.1 backbone
    t0 = time.perf_counter()
    if dales_probs is not None:
        probs_dales = np.asarray(dales_probs, dtype=np.float32)
        cache_hits["dales_spt"] = False
        gpu_info = None
    else:
        assert dales_adapter is not None
        dkey = stage_cache_key(audit.sha256, "dales_spt_v31", cfg_sha)
        was_cached = cache.exists("dales_spt", dkey)
        dres = dales_adapter.infer_cloud_tiled(
            xyz, raw_intensity, device=device, cache=cache, cache_key=dkey, audit=audit
        )
        probs_dales = dres.probs.astype(np.float32)
        cache_hits["dales_spt"] = was_cached
        gpu_info = {"device": device, "peak_vram_mb": dres.peak_vram_mb, "tile_count": dres.tile_count}
    specialist_status["dales_spt"] = "OK"
    timings["dales_spt"] = time.perf_counter() - t0

    # Stage 4: Optional Gate-8 GridNet-HD specialist (isolated: failure cannot invalidate pipeline)
    t0 = time.perf_counter()
    probs_gridnet: np.ndarray | None = None
    if gridnet_probs is not None:
        probs_gridnet = np.asarray(gridnet_probs, dtype=np.float32)
        specialist_status["gridnet"] = "OK (precomputed)"
        cache_hits["gridnet_spt"] = False
    elif cfg.models.enable_gridnet_spt and gridnet_adapter is not None:
        try:
            if raw_rgb is None:
                raise RuntimeError("GridNet-HD requires RGB channels absent from input LAS.")
            gkey = stage_cache_key(audit.sha256, "gridnet_spt", cfg_sha)
            was_cached_g = cache.exists("gridnet_spt", gkey)
            gres = gridnet_adapter.infer_cloud_tiled(
                xyz, raw_rgb, device=device, cache=cache, cache_key=gkey, audit=audit
            )
            probs_gridnet = gres.probs.astype(np.float32)
            cache_hits["gridnet_spt"] = was_cached_g
            specialist_status["gridnet"] = "OK"
        except Exception as exc:
            logger.warning(f"GridNet-HD specialist degraded gracefully: {exc}")
            specialist_status["gridnet"] = f"DEGRADED: {exc}"
            probs_gridnet = None
    else:
        specialist_status["gridnet"] = "DISABLED"
    timings["gridnet_spt"] = time.perf_counter() - t0

    # Stage 5: Geometry specialists (isolated per specialist)
    t0 = time.perf_counter()
    roof_res = None
    road_res = None
    wire_sup_res = None

    try:
        roof_res = refine_building_roofs(
            xyz,
            hag,
            hag_valid,
            pca,
            probs_dales[:, 7],
            ret_num,
            num_ret,
            cfg.geometry,
            has_valid_returns=audit.has_valid_returns,
            start_object_id=1,
            rgb=raw_rgb,
        )
        specialist_status["geometry_roofs"] = "OK"
    except Exception as exc:
        logger.warning(f"Building roof specialist degraded: {exc}")
        specialist_status["geometry_roofs"] = f"DEGRADED: {exc}"

    try:
        terrain_union = smrf_mask | csf_mask
        imp_prob = probs_gridnet[:, 8] if probs_gridnet is not None else None
        road_res = compute_road_child_evidence(
            xyz,
            terrain_union,
            pca,
            raw_intensity,
            rgb=raw_rgb,
            gridnet_impervious_prob=imp_prob,
        )
        specialist_status["geometry_roads"] = "OK"
    except Exception as exc:
        logger.warning(f"Road child specialist degraded: {exc}")
        specialist_status["geometry_roads"] = f"DEGRADED: {exc}"

    try:
        next_oid = int(np.max(roof_res.roof_object_id)) + 1 if roof_res is not None else 1
        wire_sup_res = run_two_pass_wire_and_support(
            xyz,
            hag,
            hag_valid,
            pca,
            probs_dales,
            cfg.geometry,
            road_mask=road_res.road_mask if road_res is not None else None,
            gridnet_probs=probs_gridnet,
            start_object_id=max(1, next_oid),
        )
        specialist_status["geometry_wires_supports"] = "OK"
    except Exception as exc:
        logger.warning(f"Wire/support specialist degraded: {exc}")
        specialist_status["geometry_wires_supports"] = f"DEGRADED: {exc}"
    timings["geometry_specialists"] = time.perf_counter() - t0

    # Stage 6: Hierarchical ontology-first fusion & JSD abstention
    t0 = time.perf_counter()
    fusion_res = resolve_hierarchical_fusion(
        probs_dales,
        smrf_mask,
        csf_mask,
        hag,
        hag_valid,
        anomaly_flag,
        cfg.fusion,
        roof_result=roof_res,
        wire_support_result=wire_sup_res,
        road_result=road_res,
        gridnet_probs=probs_gridnet,
        calibrators=calibrators,
    )
    timings["fusion"] = time.perf_counter() - t0

    # Stage 7: Point-preserving LAS 1.4 export + optional 3D catenary vector export
    t0 = time.perf_counter()
    out_path, mig_prov, pres_report = write_classified_las(
        input_las,
        output_las,
        fusion_res.classification,
        extra_bytes=fusion_res.extra_bytes if cfg.export.write_extra_bytes else None,
        profile=cfg.export.profile,
        write_laz=cfg.export.write_laz,
    )

    vector_paths: dict[str, Path] = {}
    if export_vectors_dir is not None and wire_sup_res is not None:
        vdir = Path(export_vectors_dir)
        vector_paths["geojson"] = export_catenaries_geojson(wire_sup_res.wires, vdir / "catenaries.geojson")
        vector_paths["dxf"] = export_catenaries_dxf(wire_sup_res.wires, vdir / "catenaries.dxf")

    timings["export_verify"] = time.perf_counter() - t0
    timings["total"] = time.perf_counter() - t_start

    unique_c, cnt_c = np.unique(fusion_res.classification, return_counts=True)
    class_counts = {int(c): int(cnt) for c, cnt in zip(unique_c, cnt_c)}

    resolved_run_id = run_id or f"prod-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_prov = RunProvenance(
        run_id=resolved_run_id,
        code_version=cfg.project_version,
        input_file_sha256=audit.sha256,
        config_sha256=cfg_sha,
        stage_timings_sec=timings,
        gpu_info=gpu_info,
        calibration_applied=fusion_res.calibration_applied,
    )
    run_prov.register_model(
        "spt_v31_dales",
        commit_sha=dales_spec.commit_sha,
        checkpoint_sha256=dales_spec.sha256,
        commercial_clearance_obtained=bool(
            dales_spec.licensing.get("commercial_clearance_obtained", False)
        ),
        note=dales_spec.licensing.get("commercial_gate_note", ""),
    )
    if probs_gridnet is not None and "spt_gridnet_hd" in manifest:
        gspec = manifest["spt_gridnet_hd"]
        run_prov.register_model(
            "spt_gridnet_hd",
            commit_sha=gspec.commit_sha,
            checkpoint_sha256=gspec.sha256,
            commercial_clearance_obtained=True,
            note="MIT code/ckpt, CC-BY-4.0 dataset",
        )
    for k, status in specialist_status.items():
        if status.startswith("DEGRADED"):
            run_prov.add_warning(f"Specialist {k} {status}")
    for anom_item in audit.anomalies:
        run_prov.add_warning(f"{anom_item['code']}: {anom_item['detail']}")

    prov_path = out_path.with_suffix(".provenance.json")
    run_prov.write_json(prov_path)

    return ProductionRunResult(
        output_las_path=out_path,
        provenance_json_path=prov_path,
        vector_paths=vector_paths,
        audit=audit,
        migration_provenance=mig_prov,
        preservation_report=pres_report,
        run_provenance=run_prov,
        class_counts=class_counts,
        specialist_status=specialist_status,
        cache_hits=cache_hits,
    )
