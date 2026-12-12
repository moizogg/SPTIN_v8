# SPTinVisualizer v8 (`SPTIN_v8`) — Google Colab T4 Execution Guide

> **Live GPU Status:** Because development ran on a GPU-less Windows host, live Google Colab NVIDIA T4 execution is **`NOT TESTED`** yet. This guide walks you through running the full notebook end-to-end on Colab T4, saving outputs to Google Drive, and inspecting results.

---

## 1. Quick Start (5 Minutes to Launch)

1. **Upload your read-only LAS file to Google Drive:**
   - Place `cables PCD las.las` at `MyDrive/cables PCD las.las` in Google Drive (never edit the original file; the pipeline opens it read-only). To run any other `.las` file, simply change `INPUT_LAS` in Cell 03.
2. **Open the Colab notebook directly:**
   - **Open in Colab:** https://colab.research.google.com/github/moizogg/SPTIN_v8/blob/main/notebooks/SPTinVisualizer_v8_Production.ipynb
3. **Select a T4 GPU runtime:**
   - In Colab: **Runtime -> Change runtime type -> Hardware accelerator: `T4 GPU` -> Save**.
4. **Run Cells `02` through `12` in order** (`Runtime -> Run all` or cell-by-cell with `Shift+Enter`).
   - When prompted in **Cell 03**, authorize Google Drive access so `/content/drive/MyDrive/cables PCD las.las` is visible.

---

## 2. What Each Notebook Cell Does (`Cells 01–12`)

| Cell | Title | Environment | What It Does & Produces |
|---|---|---|---|
| `cell-01-overview` | Architecture & Legal Notice | Markdown | Links to `SPTIN_v8` repo, baseline vs. production rules, DALES license note |
| `cell-02-gpu-check` | GPU & Disk Preconditions | Colab Host | Runs `nvidia-smi`, sets `MPLBACKEND=Agg`, verifies `/content` disk free space |
| `cell-03-paths-config` | Repo Auto-Clone & Drive Mount | Colab Host | Clones/pulls `https://github.com/moizogg/SPTIN_v8.git` (`main`) into `/content/SPTIN_v8` and mounts Google Drive if needed |
| `cell-04-install-env` | Provision Isolated Envs | `micromamba` | Runs [`install_spt_v31_colab.sh`](environment/install_spt_v31_colab.sh) (`env-spt-v31`: Python `3.10`, `torch==2.2.0+cu121`, `GCC 11`, `FRNN`, `SPT v3.1` @ `fe3787fd`) + builds `env-geo-pdal` (Python `3.11`, `pdal`, `laspy`, `rasterio`) |
| `cell-05-verify-env` | Verify CUDA & SPT | `env-spt-v31` | Runs [`verify_spt_v31_colab.py`](environment/verify_spt_v31_colab.py) and saves `/content/outputs_v8/env_spt_v31_verify.json` |
| `cell-06-audit-input` | Read-Only LAS Audit | `env-geo-pdal` | Audits `INPUT_LAS` (checks `579,034` pts, PDRF `2`, zero returns, scrambled UE4 bbox) -> `input_audit.json` |
| `cell-07-ground-hag` | Ground, IDW DTM & 5-Check HAG | `env-geo-pdal` | Runs `ELM`/`SOR` (`anomaly_flag`), `SMRF`+`CSF` (`"first,intermediate,last,only"` fallback), cached IDW DTM, 5-check `hag_valid` (`NaN` when invalid) |
| `cell-08-download-ckpt` | Download `spt-2_dales.ckpt` | `env-spt-v31` | Downloads and verifies exact checkpoint size (`1,986,906` bytes), MD5, and SHA-256 |
| `cell-09-dales-infer` | Halo-Tiled SPT v3.1 Inference | `env-spt-v31` (GPU) | Normalizes intensity internally (`clip(0, 60000)/60000`), runs official `pre_transform` + CUDA inference + exact `full_res_semantic_pred()` restoration -> `dales_infer_meta.json` |
| `cell-10-baseline-export` | Baseline Vertical Slice LAS | `env-geo-pdal` | Exports **`/content/outputs_v8/cables_PCD_las_V8_Baseline.las`** (raw DALES + SMRF/CSF parent-safe mapping + Gate-6 preservation verification) |
| `cell-11-refinement-hook` | Full Production Pipeline | `env-geo-pdal` | Runs **Phases 7–10** (`run_production_pipeline`): building roof/wall/ExG refiner, Road `11` cues, 2-pass Support + 3D Catenary RANSAC (`13`/`14`/`15`/`64`), hierarchical JSD fusion + abstention -> **`cables_PCD_las_V8_Production.las`** + GeoJSON/DXF vectors |
| `cell-12-execution-summary` | Summary & Provenance Manifest | Colab Host | Writes `/content/outputs_v8/execution_summary.json` |

---

## 3. Saving Outputs Permanently to Google Drive

Colab's `/content/outputs_v8/` folder is temporary and disappears when the runtime disconnects. Add and run a final cell at the bottom (or copy manually) to save all outputs to Drive:

```python
import shutil
from pathlib import Path

dst = Path("/content/drive/MyDrive/SPTIN_v8_outputs")
dst.mkdir(parents=True, exist_ok=True)
shutil.copytree("/content/outputs_v8", dst, dirs_exist_ok=True)
print("Saved outputs to:", dst)
```

Files you will get in `SPTIN_v8_outputs/` (automatically named from `INPUT_LAS.stem`):
- **`cables_PCD_las_V8_Baseline.las`** + `.provenance.json` (Baseline vertical slice)
- **`cables_PCD_las_V8_Production.las`** + `.provenance.json` (Full refined production LAS `1.4`, PDRF `7`, exact preserved point count in `[0..N-1]` order)
- **`vectors/catenaries.geojson`** & **`vectors/catenaries.dxf`** (Fitted 3D catenary curve vectors)
- **`input_audit.json`**, **`env_spt_v31_verify.json`**, **`dales_infer_meta.json`**, **`execution_summary.json`**

---

## 4. Inspecting Results in CloudCompare / Your Visualizer

### ASPRS Classification Codes
| Code | Meaning | How It Is Produced |
|---:|---|---|
| `1` | Unclassified / Abstained | Low confidence, high cross-model JSD disagreement, ambiguous poles, or unknown HAG (`hag_valid == 0`) on height-gated classes |
| `2` | Ground | `Terrain surface` parent without paved-road cues |
| `3` / `4` / `5` | Low / Medium / High Vegetation | DALES Vegetation split by HAG (`<0.5 m`, `0.5–2.0 m`, `>=2.0 m`) + roof-overhanging canopy stripped to `5` |
| `6` | Building | DALES Building + SVD planar roof facets (merged across ridges), lower walls down to `0.30 m`, RGB `ExG` foliage guard |
| `11` | Road Surface | `Terrain surface` parent + roughness/planarity/neutral-RGB/intensity cues |
| `13` | Wire – Guard | Upper span wire above conductors (`Pass-2 3D Catenary RANSAC`) |
| `14` | Wire – Conductor | Parallel electrified catenary spans (`Pass-2 3D Catenary RANSAC`) |
| `15` | Transmission Tower | Lattice/tall pylon support validated by wire attachments (`asset_type = 1`) |
| `64` | Poles | Utility Pole (`asset_type = 2`) or Light Pole (`asset_type = 3`); ambiguous masts abstain to `Class 1` |

### Extra Bytes Scalar Fields (CloudCompare-Safe)
- `confidence` (`0..1`)
- `model_disagreement` (ontology-aligned JSD `>= 0`)
- `asset_type` (`0 = None`, `1 = Transmission Tower`, `2 = Utility Pole`, `3 = Light Pole`)
- `object_id` (`< 2^24` unique IDs per building, wire span, or support pole)
- `classification_source` (which engine/specialist set the final label)
- `hag_valid` (`0 = unknown/NaN`, `1 = valid Delaunay`, `2 = valid nearest fallback`)
- `anomaly_flag` (non-destructive ELM/SOR bitmask)

---

## 5. Optional Next Gates (After Your First Baseline/Production Inspection)

### A. Pilot Tile Annotation & Real-Data Calibration (Gate 7A)
If you see buildings, roads, wires, or poles that need threshold tuning or temperature calibration:
1. Export an unlabeled `~100 m` crop via `export_pilot_tile_for_cloudcompare(INPUT_LAS, "/content/outputs_v8/pilot_100m.las")`.
2. Label that tile cleanly in CloudCompare and split blocks with `>= 20 m` buffer using `create_spatial_block_split()`.
3. Fit `TemperatureScaler` on validation splits and tune [`configs/default_v8.yaml`](configs/default_v8.yaml).

### B. Gated Electrical Specialist (`SPT_GridNet-HD_baseline` — Gate 8A/8B)
Cell 11 keeps `ENABLE_GRIDNET = False` by default because Gate 8A/8B has not been benchmarked on Colab T4 yet:
- To test GridNet-HD separately in Colab, run `bash /content/SPTIN_v8/environment/install_gridnet_colab.sh` to create the isolated `/content/micromamba/envs/env-gridnet-spt` environment, measure single-tile T4 VRAM & latency, and check electrical F1 lift on labeled sparse ALS data before enabling it in production.

---

## 6. Troubleshooting First-Run Colab Issues

- **`AssertionError: Expected NVIDIA GPU runtime` (Cell 02):** You are on CPU/TPU. Switch via **Runtime -> Change runtime type -> T4 GPU**.
- **`Input LAS not found` (Cell 03):** Ensure your file is at `MyDrive/cables PCD las.las` (exact capitalization and spaces), or edit `INPUT_LAS = Path(...)` in Cell 03 to match your Drive path.
- **Cell 04 takes ~5–10 minutes:** Expected on a fresh Colab VM (creates two isolated `micromamba` environments + compiles `FRNN` for `sm_75`). It is idempotent — if Cell 04 finishes and you re-run Cells `05–12`, you do not need to rebuild unless the VM resets.
- **T4 VRAM Tight in Cell 09 (`CUDA out of memory`):** Reduce `tiling.tile_size_m` from `100.0` to `70.0` in [`configs/default_v8.yaml`](configs/default_v8.yaml) (keeping `halo_m: 15.0`) and clear `cache/dales_spt` if partial, then re-run Cell 09.
- **What to Share if Anything Fails:** Copy the failing cell name + full traceback (and `/content/outputs_v8/env_spt_v31_verify.json` if Cell 05 ran) and share it to get an exact fix pushed to `main`.

---

## 7. Mandatory Licensing Notice

While `drprojects/superpoint_transformer`, `heig-vd-geo/SPT_GridNet-HD_baseline`, `spt-2_dales.ckpt`, and `epoch_249.ckpt` carry MIT code/weight licenses, the upstream **DALES training dataset** carries an unresolved commercial licensing restriction. Research and internal evaluation may proceed; **commercial deployment remains blocked until written permission is obtained from the DALES / University of Dayton rights holders.**
