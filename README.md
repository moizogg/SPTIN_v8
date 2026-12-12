# SPTinVisualizer v8 (`SPTIN_v8`)

Clean-slate, point-preserving ASPRS LAS 1.4 semantic classification pipeline engineered for sparse, no-NIR Airborne Laser Scanning (ALS) point clouds (`~10.28 pts/m²`).

- **GitHub Repository:** https://github.com/moizogg/SPTIN_v8
- **Open Colab Notebook:** https://colab.research.google.com/github/moizogg/SPTIN_v8/blob/main/notebooks/SPTinVisualizer_v8_Production.ipynb
- **Step-by-Step Colab T4 Guide:** [`COLAB_GUIDE.md`](COLAB_GUIDE.md)

## Architecture Overview

1. **Non-Destructive Ingest & Ground Evidence:** Preserves 100% of original points (`filters.elm` / `filters.outlier` produce `anomaly_flag` masks only), computes `Terrain surface` parent evidence via PDAL `filters.smrf` + `filters.csf`, caches an IDW GeoTIFF DTM, and builds a 5-check `hag_valid` mask (catching degenerate Delaunay `HAG=0` traps and outside-bbox zeros).
2. **Primary General Aerial Backbone (`SPT v3.1`):** `drprojects/superpoint_transformer` (`v3.1` branch) with `spt/spt-2_dales.ckpt`, exact `clip(0, 60000)/60000` internal intensity normalization, official Hydra `pre_transform`, and exact `full_res_semantic_pred()` restoration.
3. **Geometry & Two-Pass Support/Wire Specialists:** Locally calibrated building roof refinement, Pass-1 anisotropic vertical support slicing + plausible span pairing, Pass-2 **3D Catenary RANSAC** (`Class 14` conductors & `Class 13` guard wires), and Tower (`15`) / Utility Pole (`64/2`) / Light Pole (`64/3`) classification.
4. **Gated Electrical Specialist (Gate 8A/8B):** Conditional `SPT_GridNet-HD_baseline` (`RGB + HSV + geometry`), integrated only after passing single-tile T4 VRAM/runtime and sparse-ALS lift checks.
5. **Hierarchical Ontology-First Fusion & LAS 1.4 Export:** Aligns DALES `Ground` (`Terrain surface`) and `Pole` (`Support structure`) strictly at parent level before calibration and ontology-aligned JSD abstention (`Class 1`), exporting Profile A (audited LAS 1.4 PDRF `6–10`) or Profile B (legacy + `extended_class`) with 7 CloudCompare-safe Extra Bytes.

## Execution Environments

- **Local CPU (`env-geo-pdal`):** Isolated `micromamba` Python 3.11 environment for PDAL, `laspy`, geometry, fusion, and `pytest` verification.
- **Google Colab T4 GPU (`env-spt-v31`):** `notebooks/SPTinVisualizer_v8_Production.ipynb` runs `SPT v3.1` (`TORCH=2.2.0`, `CUDA 12.1`, `GCC 11`, `FRNN`, prebuilt graph wheels).

## Quickstart

### 1. Local CPU Verification (Windows)
Run the isolated `env-geo-pdal` test suite (verifies LAS preservation, PDAL preprocessing, geometry/catenary RANSAC, GridNet contracts, fusion, and synthetic acceptance):
```powershell
.\environment\run_local.ps1 pytest -v
```
*(GPU tests remain skipped with `NOT TESTED` until run on a live CUDA runtime. See [`EXECUTION_REPORT.md`](EXECUTION_REPORT.md) for verified local results.)*

### 2. Google Colab T4 GPU Production Run
See [`COLAB_GUIDE.md`](COLAB_GUIDE.md) for the complete walkthrough, Drive output backup, CloudCompare class legend, and troubleshooting. Quick launch:
1. Open [`notebooks/SPTinVisualizer_v8_Production.ipynb`](https://colab.research.google.com/github/moizogg/SPTIN_v8/blob/main/notebooks/SPTinVisualizer_v8_Production.ipynb) directly in Google Colab on a **T4 GPU** runtime (`16 GB` VRAM).
2. Cell `03` automatically clones `https://github.com/moizogg/SPTIN_v8.git` (`main`) and mounts Google Drive; run Cells `1–10` to provision `env-spt-v31` + `env-geo-pdal`, verify `spt-2_dales.ckpt`, run halo-tiled inference with official `full_res_semantic_pred()`, and export `Sample_PCD_las_V8_Baseline.las`.
3. Optionally evaluate Gate 8A/8B (`environment/install_gridnet_colab.sh`) and run Cells `11–12` to generate `Sample_PCD_las_V8_Production.las` (`579,034` preserved points, 7 Extra Bytes, GeoJSON/DXF vectors).

### 3. Pilot Tile & Calibration Workflow (Gate 7A / Validation)
- Crop an unlabeled `~100 m` pilot tile for CloudCompare ground-truth labeling via `export_pilot_tile_for_cloudcompare()`.
- Split labeled pilot blocks with a strict `>= 20 m` buffer using `create_spatial_block_split()` before fitting `TemperatureCalibrator` or reporting metrics (`evaluate_point_classification()`, `evaluate_ground_sithole_vosselman()`, `evaluate_building_objects_rutzinger()`, `evaluate_support_centroids()`).

## Licensing Notice

While `drprojects/superpoint_transformer` code and `spt-2_dales.ckpt` on Hugging Face carry MIT licenses, the upstream **DALES training dataset** carries an unresolved commercial licensing restriction requiring written permission from the University of Dayton / DALES authors. Research and internal evaluation may proceed; **commercial deployment is blocked until formal written rights-holder clearance is obtained.**
