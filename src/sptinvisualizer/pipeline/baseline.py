"""Phase 6 baseline vertical-slice pipeline (SMRF/CSF + DALES SPT v3.1 + LAS 1.4)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np

from sptinvisualizer.config import PipelineConfig, config_hash
from sptinvisualizer.core import RunProvenance, StageCache, setup_logger, stage_cache_key
from sptinvisualizer.io import (
    DiagnosticExtraBytes,
    LasAuditReport,
    MigrationProvenance,
    PreservationReport,
    load_source_las,
    write_classified_las,
)
from sptinvisualizer.models import DalesSptAdapter, load_model_manifest, validate_modality_compatibility
from sptinvisualizer.preprocessing import (
    classify_ground_evidence,
    compute_anomaly_flags,
    compute_robust_hag,
)

# Classification source codes (Extra Byte: classification_source)
SRC_UNASSIGNED = 0
SRC_DALES_SPT = 1
SRC_SMRF_CSF = 2
SRC_ABSTAINED = 7


@dataclass
class BaselineRunResult:
    """Result bundle from a baseline vertical-slice execution."""

    output_las_path: Path
    provenance_json_path: Path
    audit: LasAuditReport
    migration_provenance: MigrationProvenance
    preservation_report: PreservationReport
    run_provenance: RunProvenance
    class_counts: dict[int, int]
    cache_hits: dict[str, bool]


def map_dales_baseline_ontology(
    dales_probs: np.ndarray,
    smrf_mask: np.ndarray,
    csf_mask: np.ndarray,
    hag: np.ndarray,
    hag_valid: np.ndarray,
    anomaly_flag: np.ndarray,
    *,
    tau_abstain: float = 0.50,
) -> tuple[np.ndarray, DiagnosticExtraBytes]:
    """Map DALES 8-class probabilities + SMRF/CSF terrain evidence into parent-safe ASPRS codes."""
    probs = np.asarray(dales_probs, dtype=np.float32)
    n = len(probs)
    if probs.ndim != 2 or probs.shape[1] != 8:
        raise ValueError(f"Expected dales_probs shape (N, 8), got {probs.shape}")
    for name, arr in (
        ("smrf_mask", smrf_mask),
        ("csf_mask", csf_mask),
        ("hag", hag),
        ("hag_valid", hag_valid),
        ("anomaly_flag", anomaly_flag),
    ):
        if len(arr) != n:
            raise ValueError(f"Array length mismatch for '{name}': {len(arr)} != {n}")

    dales_pred = np.argmax(probs, axis=1).astype(np.uint8)
    dales_conf = np.max(probs, axis=1).astype(np.float32)

    out_cls = np.ones(n, dtype=np.uint8)
    cls_source = np.full(n, SRC_ABSTAINED, dtype=np.uint8)
    asset_type = np.zeros(n, dtype=np.uint8)
    object_id = np.zeros(n, dtype=np.int32)
    disagreement = np.zeros(n, dtype=np.float32)

    # Disagreement proxy: SMRF vs CSF mismatch or Terrain vs Non-Terrain DALES conflict
    terrain_consensus = smrf_mask & csf_mask
    terrain_any = smrf_mask | csf_mask
    smrf_csf_disagree = smrf_mask ^ csf_mask
    dales_is_ground = dales_pred == 0
    terrain_model_disagree = terrain_any ^ dales_is_ground
    disagreement[smrf_csf_disagree] = 0.35
    disagreement[terrain_model_disagree] = np.maximum(
        disagreement[terrain_model_disagree], 0.45
    )

    # 1. Parent Terrain surface -> ASPRS 2 (Ground), never arbitrarily split to Road 11
    ground_mask = terrain_consensus | ((dales_is_ground) & (dales_conf >= tau_abstain))
    out_cls[ground_mask] = 2
    cls_source[ground_mask] = np.where(terrain_consensus[ground_mask], SRC_SMRF_CSF, SRC_DALES_SPT)

    # 2. Buildings (DALES 7) -> ASPRS 6
    bldg_mask = (~ground_mask) & (dales_pred == 7) & (dales_conf >= tau_abstain)
    out_cls[bldg_mask] = 6
    cls_source[bldg_mask] = SRC_DALES_SPT

    # 3. Power lines (DALES 4) -> ASPRS 14 (baseline candidate conductor)
    wire_mask = (~ground_mask) & (dales_pred == 4) & (dales_conf >= tau_abstain)
    out_cls[wire_mask] = 14
    cls_source[wire_mask] = SRC_DALES_SPT

    # 4. Poles (DALES 6) -> ASPRS 64 with asset_type=0 (parent Support structure, unresolved)
    pole_mask = (~ground_mask) & (dales_pred == 6) & (dales_conf >= tau_abstain)
    out_cls[pole_mask] = 64
    cls_source[pole_mask] = SRC_DALES_SPT
    asset_type[pole_mask] = 0

    # 5. Vegetation (DALES 1) -> stratified strictly where hag_valid > 0; unknown HAG abstains to 1
    veg_mask = (~ground_mask) & (dales_pred == 1) & (dales_conf >= tau_abstain)
    veg_valid_hag = veg_mask & (hag_valid > 0) & np.isfinite(hag)
    out_cls[veg_valid_hag & (hag < 0.5)] = 3
    out_cls[veg_valid_hag & (hag >= 0.5) & (hag < 2.0)] = 4
    out_cls[veg_valid_hag & (hag >= 2.0)] = 5
    cls_source[veg_valid_hag] = SRC_DALES_SPT

    # Remaining points (Cars=2, Trucks=3, Fences=5, low-confidence, or hag_valid==0 veg) stay Class 1
    confidence = np.where(
        terrain_consensus & (cls_source == SRC_SMRF_CSF),
        np.maximum(dales_conf, 0.75),
        dales_conf,
    ).astype(np.float32)

    eb = DiagnosticExtraBytes(
        confidence=confidence,
        model_disagreement=disagreement,
        asset_type=asset_type,
        object_id=object_id,
        classification_source=cls_source,
        hag_valid=np.asarray(hag_valid, dtype=np.uint8),
        anomaly_flag=np.asarray(anomaly_flag, dtype=np.uint8),
    )
    eb.validate(n)
    return out_cls, eb


def run_baseline_pipeline(
    input_las: str | Path,
    output_las: str | Path,
    cfg: PipelineConfig,
    *,
    dales_probs: np.ndarray | None = None,
    dales_adapter: DalesSptAdapter | None = None,
    device: str = "cuda",
    run_id: str | None = None,
) -> BaselineRunResult:
    """Execute the baseline vertical slice end-to-end and verify output LAS preservation."""
    cfg.validate()
    if dales_probs is None and dales_adapter is None:
        raise ValueError(
            "Either precomputed dales_probs or a configured dales_adapter must be provided; "
            "SPTinVisualizer v8 never fabricates neural predictions."
        )

    logger = setup_logger("sptinvisualizer.baseline", log_dir=cfg.logs_dir)
    cache = StageCache(cfg.cache_dir)
    cfg_sha = config_hash(cfg)
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    cache_hits: dict[str, bool] = {}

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
    raw_intensity = np.asarray(las.intensity, dtype=np.float32) if audit.has_intensity else np.zeros(n, dtype=np.float32)
    timings["ingest_audit"] = time.perf_counter() - t0

    # Validate DALES modality compatibility against input LAS before any model step
    manifest = load_model_manifest(cfg.models.manifest_path)
    dales_spec = manifest["spt_v31_dales"]
    validate_modality_compatibility(
        dales_spec,
        has_rgb=audit.has_rgb,
        has_intensity=audit.has_intensity,
        has_nir=audit.has_nir,
    )

    # Stage 2: Cached Phase-3 preprocessing (Anomaly + SMRF/CSF + DTM + Robust HAG)
    t0 = time.perf_counter()
    pre_key = stage_cache_key(
        audit.sha256,
        "preprocessing_v8",
        cfg_sha,
        extra={"has_valid_returns": audit.has_valid_returns},
    )
    if cache.exists("preprocessing", pre_key):
        arrs, _ = cache.load_arrays("preprocessing", pre_key)
        anomaly_flag = arrs["anomaly_flag"]
        smrf_mask = arrs["smrf_mask"]
        csf_mask = arrs["csf_mask"]
        hag = arrs["hag"]
        hag_valid = arrs["hag_valid"]
        cache_hits["preprocessing"] = True
        logger.info(f"Cache HIT for preprocessing key={pre_key}")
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
        dtm_path = cache.entry_dir("preprocessing", pre_key) / "dtm_idw.tif"
        hag_res = compute_robust_hag(xyz, g_res.smrf_mask, cfg.preprocessing, dtm_path=dtm_path)
        anomaly_flag = anom.anomaly_flag
        smrf_mask = g_res.smrf_mask
        csf_mask = g_res.csf_mask
        hag = hag_res.hag
        hag_valid = hag_res.hag_valid
        cache.save_arrays(
            "preprocessing",
            pre_key,
            {
                "orig_idx": orig_idx,
                "anomaly_flag": anomaly_flag,
                "smrf_mask": smrf_mask,
                "csf_mask": csf_mask,
                "hag": hag,
                "hag_valid": hag_valid,
            },
            metadata={"ground_diagnostics": g_res.diagnostics, "hag_diagnostics": hag_res.diagnostics},
        )
        cache_hits["preprocessing"] = False
    timings["preprocessing"] = time.perf_counter() - t0

    # Stage 3: DALES SPT probabilities
    t0 = time.perf_counter()
    if dales_probs is not None:
        probs = np.asarray(dales_probs, dtype=np.float16)
        cache_hits["dales_spt"] = False
        gpu_info = None
    else:
        assert dales_adapter is not None
        dales_key = stage_cache_key(
            audit.sha256,
            "dales_spt_v31",
            cfg_sha,
            extra={"commit": dales_spec.commit_sha, "ckpt_sha256": dales_spec.sha256},
        )
        was_cached = cache.exists("dales_spt", dales_key)
        dales_res = dales_adapter.infer_cloud_tiled(
            xyz,
            raw_intensity,
            device=device,
            cache=cache,
            cache_key=dales_key,
            audit=audit,
        )
        probs = dales_res.probs
        cache_hits["dales_spt"] = was_cached
        gpu_info = {"device": device, "peak_vram_mb": dales_res.peak_vram_mb, "tile_count": dales_res.tile_count}
    timings["dales_spt"] = time.perf_counter() - t0

    # Stage 4: Baseline ontology mapping
    t0 = time.perf_counter()
    out_cls, extra_bytes = map_dales_baseline_ontology(
        probs,
        smrf_mask,
        csf_mask,
        hag,
        hag_valid,
        anomaly_flag,
        tau_abstain=cfg.fusion.tau_abstain,
    )
    timings["ontology_mapping"] = time.perf_counter() - t0

    # Stage 5: Atomic export + reopen preservation check + provenance record
    t0 = time.perf_counter()
    out_path, mig_prov, pres_report = write_classified_las(
        input_las,
        output_las,
        out_cls,
        extra_bytes=extra_bytes if cfg.export.write_extra_bytes else None,
        profile=cfg.export.profile,
        write_laz=cfg.export.write_laz,
    )
    timings["las_export_verify"] = time.perf_counter() - t0
    timings["total"] = time.perf_counter() - t_start

    unique_cls, counts = np.unique(out_cls, return_counts=True)
    class_counts = {int(c): int(cnt) for c, cnt in zip(unique_cls, counts)}

    resolved_run_id = run_id or f"baseline-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_prov = RunProvenance(
        run_id=resolved_run_id,
        code_version=cfg.project_version,
        input_file_sha256=audit.sha256,
        config_sha256=cfg_sha,
        stage_timings_sec=timings,
        gpu_info=gpu_info,
        calibration_applied=False,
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
    for anom_item in audit.anomalies:
        run_prov.add_warning(f"{anom_item['code']}: {anom_item['detail']}")

    prov_path = out_path.with_suffix(".provenance.json")
    run_prov.write_json(prov_path)

    return BaselineRunResult(
        output_las_path=out_path,
        provenance_json_path=prov_path,
        audit=audit,
        migration_provenance=mig_prov,
        preservation_report=pres_report,
        run_provenance=run_prov,
        class_counts=class_counts,
        cache_hits=cache_hits,
    )
