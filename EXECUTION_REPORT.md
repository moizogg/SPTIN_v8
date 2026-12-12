# SPTinVisualizer_v8 — Execution Report

**Report Date:** 2026-12-12  
**Workspace:** `d:\Coding\sptin\new_sptin`  
**Verification Scope:** Local CPU geospatial, I/O preservation, preprocessing, geometry, catenary RANSAC, GridNet-HD contract, hierarchical JSD fusion, validation metrics, and end-to-end synthetic production pipeline (`65 passed, 3 skipped, 0 failed`).  
**GPU / Live Inference Status:** **`NOT TESTED`** locally (no local NVIDIA GPU; live inference requires Google Colab NVIDIA T4 execution via `notebooks/SPTinVisualizer_v8_Production.ipynb`).

---

## 1. Environment & Hardware Inventory

### 1.1 Local Verification Environment (`env-geo-pdal`)
- **Host OS:** Windows (`Windows-10-10.0.19045-SP0`)
- **GPU Present Locally:** None (CPU verification host only)
- **Conda/Mamba Prefix:** `%LOCALAPPDATA%\sptinvisualizer_v8\micromamba\envs\env-geo-pdal`
- **Interpreter & Verified Core Packages:**
  - `python`: `3.11.18`
  - `pdal`: `2.10.0` / `python-pdal`: `3.5.3`
  - `laspy`: `2.7.0` (`lazrs` LAZ backend available: `True`)
  - `numpy`: `1.26.4`
  - `scipy`: `1.17.1`
  - `scikit-learn`: `1.9.1`
  - `rasterio`: `1.4.4`
  - `shapely`: `2.2.0`
  - `matplotlib`: `3.11.2` (`MPLBACKEND=Agg`)
  - `pyyaml`: `6.0.3`
  - `pytest`: `9.2.0`

### 1.2 Google Colab T4 GPU Environments (Scripted, `NOT TESTED` Locally)
- **`env-spt-v31`:** Provisioned by [`environment/install_spt_v31_colab.sh`](environment/install_spt_v31_colab.sh) and verified by [`environment/verify_spt_v31_colab.py`](environment/verify_spt_v31_colab.py) — Python `3.10`, `torch==2.2.0+cu121`, `CUDA 12.1`, `GCC 11`, prebuilt `pgeof`/`pycut-pursuit`/`pygrid-graph`/`torch-graph-components` wheels, compiled `FRNN`, skipping optional `TorchSparse`.
- **`env-gridnet-spt` (Gate 8A/8B):** Provisioned in isolation by [`environment/install_gridnet_colab.sh`](environment/install_gridnet_colab.sh) due to legacy source compilation of `point_geometric_features`, `parallel-cut-pursuit`, and `grid-graph`.

---

## 2. Verified Model & Checkpoint Provenance

| Model Role | Upstream Repository / Ref | Checkpoint | Verified Size & Cryptographic Hashes | Modality Contract |
|---|---|---|---|---|
| **Primary Aerial Backbone (`spt_v31_dales`)** | `drprojects/superpoint_transformer` (`v3.1` branch, commit `fe3787fd4415a2e3c04915e9bec0e2d24fc1f7a6`) | `spt-2_dales.ckpt` | `1,986,906` bytes; MD5 `0619419a9a25d5517c33bec55cd004e5`; SHA-256 `fb6555c5ba27423b67fe4359b470a741858e054d3d39538f8757f940780bd686` | `xyz` + `intensity` (`clip(0, 60000) / 60000`); no NIR, no RGB, no returns |
| **Gated Electrical Specialist (`spt_gridnet_hd`)** | `heig-vd-geo/SPT_GridNet-HD_baseline` (`main` branch) | `epoch_249.ckpt` | `2,869,460` bytes; SHA-256 `1e35cff1e9e39f5bef36258d959bf801b5e1a13f6fa6e9e2adb3665617bc98dc` | `xyz` + `rgb` (`rgb + hsv + geometry`); no intensity, no NIR, no returns |

---

## 3. Real Input Audit & Local Verification on `Sample PCD las.las`

- **Source File (Strictly Read-Only):** `C:\Users\Moiz\Downloads\Sample PCD las.las`
- **SHA-256 Verified Unchanged Pre/Post Testing:** `122e9126c99b7727d33b24cc6beed3a8191e6d9f30b428766b5e2bd29daa1d12`
- **File Size:** `15,055,111` bytes
- **Format & Header:** LAS `1.2`, PDRF `2` (`26` bytes/pt), `0` VLRs (no CRS VLR), `SystemIdentifier="Unreal Engine 4"`, `GeneratingSoftware="LiDAR Point Cloud Plugin"`.
- **Point Count:** `579,034` points (`dx = 331.984 m`, `dy = 309.162 m`, `dz = 18.902 m`).
- **Confirmed Input Anomalies & Mitigations:**
  1. **UE4 Scrambled Header Bbox:** Header doubles ordered `(MaxX, MaxY, MaxZ, MinX, MinY, MinZ)` at byte 179. Mitigated by scanning actual coordinates on ingest and writing repaired ASPRS min/max headers on export.
  2. **100% Zero Return Numbers:** `ReturnNumber == 0` and `NumberOfReturns == 0` for all `579,034` points. Mitigated by automatic `has_valid_returns=False`, PDAL `"first,intermediate,last,only"` SMRF/CSF fallback, and zero-return roof overhang fallback.
  3. **No NIR & No `gps_time`:** `nir_required=False` enforced (NIR-dependent models hard-rejected without zero-filling). Profile A exports PDRF `2 → 7` with `gps_time = 0.0` and `gps_time_synthesized = true`.
- **Real File Local Verification Executed:**
  - `test_real_sample_pcd_read_only_audit_and_roundtrip`: Verified full `579,034`-point Profile A (`PDRF 2 → 7`) round-trip preservation, exact `[0..N-1]` index parity, header bbox repair, 7 Extra Bytes VLRs, and unchanged source SHA-256 (`122e9126...`).
  - `test_real_sample_pcd_tile_phase3_smoke`: Verified non-destructive ELM/SOR anomaly flagging, zero-return SMRF/CSF ground agreement, cached IDW GeoTIFF DTM, 5-check `hag_valid`, and local PCA features on a `60 m × 60 m` spatial crop of `Sample PCD las.las`.

---

## 4. Verification Summary (`.\environment\run_local.ps1 pytest -v`)

Executed after the final code edit (`hag.py` IDW `radius` fix):
- **Total Collected:** `68` tests
- **Passed:** **`65`**
- **Skipped (`NOT TESTED` GPU Markers):** **`3`**
- **Failed:** **`0`**
- **Duration:** `52.12s`

| Test Suite | Passed | Skipped (`NOT TESTED`) | Scope Verified |
|---|---:|---:|---|
| `tests/unit/test_env_and_core.py` | 8 | 1 (`test_colab_gpu_runtime_smoke`) | `env-geo-pdal` imports, `MPLBACKEND=Agg`, PDAL CPU execution, config hashing, `StageCache`, provenance |
| `tests/unit/test_las_preservation.py` | 16 | 0 | All PDRFs `0–7, 9`, Profile A/B, LAZ `lazrs`, Extra Bytes, scrambled bbox repair, real `579,034`-pt round-trip |
| `tests/unit/test_ground_and_hag.py` | 13 | 0 | ELM/SOR flags, SMRF/CSF + zero-return fallback, IDW DTM nodata, 5-check `hag_valid`, PCA, real `60 m` tile smoke |
| `tests/unit/test_dales_adapter.py` | 5 | 1 (`test_dales_gpu_forward_pass_marker`) | Manifest verification, no-NIR rejection, bad-hash rejection, `clip(0,60000)/60000`, halo-tile bijection |
| `tests/unit/test_restoration.py` | 3 | 0 | Exact 2-level inverse gather (`full_res_semantic_pred()`), multi-tile core-box scatter, zero sentinels |
| `tests/integration/test_baseline_vertical_slice.py` | 1 | 0 | Synthetic baseline pipeline, parent-safe ontology, unknown-HAG abstention, StageCache reuse, Gate-6 preservation |
| `tests/integration/test_notebook_structure.py` | 2 | 0 | 12-cell notebook JSON/AST parse + honest `NOT TESTED` status in `CELL_TEST_REPORT.md` |
| `tests/unit/test_geometry_roofs.py` | 4 | 0 | Sloped/flat roof planes, zero-return & multi-return overhang filtering, unknown-HAG `NaN` gate |
| `tests/unit/test_catenary_ransac.py` | 3 | 0 | Single & 4-wire parallel 3D Catenary RANSAC across 6 m dropouts, span rejection, GeoJSON/DXF export |
| `tests/unit/test_geometry_supports_and_roads.py` | 2 | 0 | Two-pass Tower `15` / Utility `64/2` / Light `64/3` / Abstain `1` + Road `11` vs Ground `2` |
| `tests/unit/test_gridnet_adapter.py` | 2 | 1 (`test_gridnet_gate8a_single_tile_t4_marker`) | GridNet-HD manifest/modality contract, `rgb/65535.0` & HSV normalization without altering raw LAS RGB |
| `tests/unit/test_fusion.py` | 4 | 0 | No arbitrary parent splitting (`Terrain surface`, `Support structure`), competence masks, NLL/ECE calibration, aligned JSD & abstention |
| `tests/acceptance/test_production_acceptance.py` | 2 | 0 | Full synthetic production pipeline + GridNet degradation isolation + `>=20 m` spatial blocking + dual-tier metrics + Rule 12 label guard |

### Mandatory Integrity Declarations
- **No Fabricated Outputs (Rule 5):** Neither `Sample_PCD_las_V8_Baseline.las` nor `Sample_PCD_las_V8_Production.las` has been fabricated locally; both require genuine Colab T4 GPU `SPT v3.1` inference (and Gate 7A pilot calibration for the final production deliverable).
- **Zero Unverified Accuracy Claims (Rules 11, 12, 13):** No quantitative accuracy/mIoU numbers are claimed on `Sample PCD las.las` because no labeled Pilot or Validation ground truth exists yet.

---

## 5. Google Colab T4 Execution Runbook (Required to Generate Production LAS)

1. Open Google Colab with an **NVIDIA T4 (16 GB)** GPU runtime (`Runtime -> Change runtime type -> T4 GPU`) and upload or mount `d:\Coding\sptin\new_sptin` plus read-only `Sample PCD las.las`.
2. Open [`notebooks/SPTinVisualizer_v8_Production.ipynb`](notebooks/SPTinVisualizer_v8_Production.ipynb) and execute Cells `1` through `10` sequentially:
   - Installs `env-spt-v31` (`install_spt_v31_colab.sh`) and verifies `CUDA 12.1`, `FRNN`, and SPT commit `fe3787fd` (`verify_spt_v31_colab.py`).
   - Runs read-only input audit, non-destructive PDAL preprocessing (`StageCache`), verified `spt-2_dales.ckpt` download, tiled SPT inference with official `full_res_semantic_pred()`, and Gate-6 preservation export of `Sample_PCD_las_V8_Baseline.las`.
3. **(Gate 7A / Calibration):** Export an unlabeled `~100 m` pilot tile via `export_pilot_tile_for_cloudcompare()`, annotate ground-truth pilot labels in CloudCompare on non-overlapping spatial blocks (`>= 20 m` buffer via `create_spatial_block_split`), calibrate `TemperatureCalibrator`, and tune corridor geometry thresholds.
4. **(Gate 8A / 8B — Optional Electrical Specialist):** Run `environment/install_gridnet_colab.sh`, benchmark `epoch_249.ckpt` single-tile T4 VRAM & runtime (Gate 8A) and sparse-ALS F1 lift on electrical classes (Gate 8B). Enable `cfg.models.enable_gridnet_spt = True` only if both gates pass.
5. Execute Cell `11` (`run_production_pipeline`) and Cell `12` (`execution_summary.json`) to produce verified **`Sample_PCD_las_V8_Production.las`** (`579,034` pts, exact index order `[0..579033]`, 7 Extra Bytes, Gate-6 preserved) plus optional `catenaries.geojson` / `catenaries.dxf`.

---

## 6. Engineering Errors & Repairs Log (Phases 0–10)

1. **Windows `tar -xjf` missing `bzip2` / `D:` disk limit (Phase 1):** Extracted `micromamba` with Python `bz2`+`tarfile` and placed `env-geo-pdal` under `%LOCALAPPDATA%\sptinvisualizer_v8\micromamba` (`C:`).
2. **PowerShell `run_local.ps1` `param(...)` binding clash (Phase 2):** Removed `param(...)` block and forwarded `$args` directly so CLI flags like `python -c` pass unmodified.
3. **ASPRS Extra Bytes 32-byte description limit (Phase 2):** Trimmed all 7 Extra Bytes descriptions to `<= 32` ASCII bytes and enforced clamping in `ensure_extra_dims()`.
4. **`laspy` `IncompatibleDataFormat` during Profile B / copy (Phase 2):** Pre-registered `src_extra_dims` via `ensure_extra_dims()` before copying point records.
5. **PDAL `2.10.0` rejected `returns="all"` (Phase 3):** Updated zero-return SMRF/CSF fallback to `"first,intermediate,last,only"`.
6. **Geometry Specialist Threshold Refinements (Phase 7):** Switched vertical wall detection to `|normals[:, 2]| < 0.30 & planarity > 0.45`, tightened pole cluster radius to `support_radius_xy_m` excluding linear wires, checked mid-span catenary attachment across full `[s_min - r, s_max + r]`, and added multiplicative smooth gate in `roads.py`.
7. **JSD Zero-Weight Mask & Parallel Twin-Conductor Planarity (Phase 9/10):** Added per-point active `(N, K)` competence mask support to `ontology_aligned_jsd()` and allowed neural wire evidence on co-planar twin conductors in `wires.py`.
8. **Sparse-Ground IDW DTM `nodata` Over Wires (Phase 10):** Added `"radius": max(3.0 * resolution_m, 2.5)` to `build_cached_dtm()` PDAL `writers.gdal` config in [`src/sptinvisualizer/preprocessing/hag.py`](src/sptinvisualizer/preprocessing/hag.py), eliminating inter-point `nodata` pixels over elevated span wires while preserving wide-void nodata detection.

---

## 7. Mandatory Licensing Notice

While `drprojects/superpoint_transformer`, `heig-vd-geo/SPT_GridNet-HD_baseline`, `spt-2_dales.ckpt`, and `epoch_249.ckpt` carry MIT code/weight licenses, the upstream **DALES training dataset** carries an unresolved commercial licensing restriction requiring formal written permission from the University of Dayton / DALES authors. Research and internal evaluation may proceed; **commercial deployment of any DALES-derived model or checkpoint remains blocked until written rights-holder clearance is obtained.**
