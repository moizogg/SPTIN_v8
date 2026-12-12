# SPTinVisualizer_v8 — Colab Notebook Cell Test Report

**Notebook:** [`notebooks/SPTinVisualizer_v8_Production.ipynb`](notebooks/SPTinVisualizer_v8_Production.ipynb)  
**Last Updated:** 2026-12-12  
**Live Colab Runtime Status:** No Google Colab MCP connected locally; GPU/Colab cells remain **`NOT TESTED`** until executed on an actual NVIDIA T4 Colab runtime.

| Cell ID | Title / Responsibility | Runtime Target | Static JSON/AST Check | Colab Runtime Execution | Notes |
|---|---|---|---|---|---|
| `cell-01-overview` | Architecture & Legal-Clearance Overview | Markdown | PASSED | N/A | Clearly separates Baseline vs. Production |
| `cell-02-gpu-check` | GPU, VRAM & Disk Preconditions | Colab GPU | PASSED | **NOT TESTED** | Verifies `nvidia-smi` and `MPLBACKEND=Agg` |
| `cell-03-paths-config` | Paths, Repo & Input Preconditions | Colab | PASSED | **NOT TESTED** | Checks `INPUT_LAS` read-only presence |
| `cell-04-install-env` | Provision `env-spt-v31` + `env-geo-pdal` | Colab GPU | PASSED | **NOT TESTED** | Calls `environment/install_spt_v31_colab.sh` |
| `cell-05-verify-env` | Verify CUDA, FRNN & SPT Commit | Colab GPU | PASSED | **NOT TESTED** | Calls `environment/verify_spt_v31_colab.py` |
| `cell-06-audit-input` | Read-Only LAS Audit (`inspect_las`) | Colab CPU (`env-geo-pdal`) | PASSED | **NOT TESTED** | Emits `input_audit.json` |
| `cell-07-ground-hag` | Anomaly Flags, SMRF/CSF, DTM & `hag_valid` | Colab CPU (`env-geo-pdal`) | PASSED | **NOT TESTED** | Caches arrays in `StageCache` |
| `cell-08-download-ckpt` | Download & Verify `spt-2_dales.ckpt` | Colab (`env-spt-v31`) | PASSED | **NOT TESTED** | Verifies MD5 & SHA-256 |
| `cell-09-dales-infer` | SPT v3.1 Tiled Inference & Restoration | Colab T4 GPU (`env-spt-v31`) | PASSED | **NOT TESTED** | Uses official `full_res_semantic_pred()` |
| `cell-10-baseline-export` | Export `Sample_PCD_las_V8_Baseline.las` | Colab CPU (`env-geo-pdal`) | PASSED | **NOT TESTED** | Verifies Gate-6 preservation |
| `cell-11-refinement-hook` | Full Production Refinement (`Sample_PCD_las_V8_Production.las`) | Colab CPU (`env-geo-pdal`) | PASSED | **NOT TESTED** | Runs `run_production_pipeline()` + vector export |
| `cell-12-execution-summary` | Execution Summary & Provenance | Colab | PASSED | **NOT TESTED** | Emits `execution_summary.json` |
