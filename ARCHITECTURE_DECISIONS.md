# SPTinVisualizer_v8 — Architecture Decisions

Inherits all approved decisions from [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md) (Revision 3) and adds Phase-0 empirical verification decisions from upstream repository inspection and `Sample PCD las.las` header audit.

---

## 1. Inherited Decisions (`docs/DECISION_LOG.md`)

- **DEC-01 — Primary Backbone (`SPT v3.1` `spt/spt-2_dales.ckpt`) + Commercial Legal-Clearance Gate:** Selected as no-NIR general aerial backbone (`82.8%` official DALES val mIoU, exact `full_res_semantic_pred()`). Research/internal evaluation proceeds; commercial deployment is gated on written rights-holder clearance due to DALES dataset license inconsistency (CC BY 3.0 link vs. non-commercial dataset clause).
- **DEC-02 — Hierarchical Two-Parent Ontology:** Models two parent categories: `Terrain surface` (`Ground 2` | `Road 11`) and `Support structure` (`Utility pole 64/2` | `Light pole 64/3` | `Transmission tower 15`). DALES `Ground` and `Pole` remain strictly parent-level; never arbitrarily split.
- **DEC-03 — Non-Destructive Anomaly Flagging:** Zero pre-classification point deletion. `filters.elm` / `filters.outlier` populate `anomaly_flag` only.
- **DEC-04 — SMRF (+ CSF Cross-Check) + Multi-Condition `hag_valid`:** Terrain parent evidence with 5-check `hag_valid` (global bbox exclusion, degenerate Delaunay collinear/duplicate `HAG=0` detection, local triangulation vs. fallback tracking, `d_max` distance bound, DTM nodata check). Unsupported HAG is strictly `NaN`.
- **DEC-05 — Two-Pass Support/Wire Bootstrapping Hypothesis + 3D Catenary RANSAC:** Pass 1 generates tentative supports & plausible spans; Pass 2 runs 3D Catenary RANSAC (`|n_z| <= 1e-8`, `δ ∈ [0.4, 0.7] m`, `t >= 7`) for conductors (`14`) and guard wires (`13`), refines supports, and abstains (`Class 1`) on ambiguity.
- **DEC-06 — Deterministic Locally Calibrated Building Refinement:** No separate building neural model; valid-HAG + PCA planarity + smoothness region growing + plane fit + multi-return overhang filtering.
- **DEC-07 — Complete LAS 1.4 Conversion Semantics & Two-Mode Export Policy:** Profile A (audited PDRF `0–5 → 6–10` migration separating bit-exact preserved attributes from transformed/initialized fields) and Profile B (zero-conversion legacy + `extended_class` Extra Byte).
- **DEC-08 — Ontology-First Calibration & JSD Abstention (`Class 1`):** Align experts into the hierarchical ontology with competence masks $M_{m,c}$ before temperature scaling and JSD.
- **DEC-09 — 1-Tile Pilot Annotation Protocol:** Annotate 1 representative `100 m × 100 m` tile in CloudCompare first to measure hours and rare-class counts before scoping remaining validation/test tiles.
- **DEC-10 — Isolated Environments:** Separate CPU geospatial (`env-geo-pdal`), DALES SPT GPU (`env-spt-v31`), and optional Gate-8 GridNet GPU (`env-gridnet-spt`) communicating via ordinal-aligned sidecars, with `MPLBACKEND=Agg`.

---

## 2. Deferred & Technically Unsuitable Alternatives (`docs/DECISION_LOG.md`)

- **Deferred (`DEF-01`..`DEF-04`):** `SPT_GridNet-HD_baseline` (Gate 8A T4 test + Gate 8B sparse-ALS lift), `Point-SAM` (known-pylon assumption + `torkit3d`/`apex` build overhead), `EZ-SP` (`TorchSparse` overhead), `Pointcept PTv3`/`KPConv`/`PointNeXt`/`SparseUNet` (no official public DALES checkpoints).
- **Technically Unsuitable (`UNS-01`..`UNS-06`):** `Myria3D FRACTAL` & `Racine-Lidar-F` (NIR/NDVI/NDWI dependency), `ImageVote` & `LateFusionMLP_GridNet-HD` (require oblique RGB imagery), `TriplClust` (severe sparse-ALS gap splitting), isotropic 3D pole cylinder RANSAC (under-constrained at `5–30` hits), official `RandLA-Net` (CC BY-NC-SA 4.0 + TF), destructive outlier deletion, blind logit averaging.

---

## 3. Phase-0 Verified Engineering Decisions

| ID | Decision | Verified Evidence Basis | Impact |
|---|---|---|---|
| **DEC-11** | **Pin `drprojects/superpoint_transformer` to branch `v3.1` (`fe3787fd4415a2e3c04915e9bec0e2d24fc1f7a6`) and intensity normalization `clip(0, 60000) / 60000`** | Direct GitHub API & raw inspection: tags stop at `v3.0.0`; `v3.1` exists as a Git branch; `src/datasets/dales.py` uses `.clip(min=0, max=60000) / 60000`; `install.sh` pins `TORCH=2.2.0`, `CUDA 11.8/12.1`, `torch_geometric==2.3.0`, `torchmetrics==0.11.4`, prebuilt graph wheels, `FRNN`. | Eliminates branch/tag ambiguity and resolves Previous Failure 3 & 4 (`5000` vs `60000`). |
| **DEC-12** | **Repair UE4 Scrambled Header Bounding Box on Export While Preserving Raw `int32` XYZ, Scales, and Offsets** | Byte-level read of `C:\Users\Moiz\Downloads\Sample PCD las.las`: Unreal Engine 4 `LiDAR Point Cloud Plugin` wrote the 6 bbox doubles at header offset 179 as `(MaxX, MaxY, MaxZ, MinX, MinY, MinZ)` instead of ASPRS `(MaxX, MinX, MaxY, MinY, MaxZ, MinZ)`. Actual points span metric `X=[4721467.089, 4721799.073]`, `Y=[15198265.001, 15198574.162]`, `Z=[521.330, 540.232]`. | Ingest must compute extents from actual point records (not trust header bbox doubles blindly) and write ASPRS-compliant header min/max on export. |
| **DEC-13** | **Explicit Zero-Return Detection & Fallback for `Sample PCD las.las`** | Full 579,034-point scan confirmed `ReturnNumber == 0` and `NumberOfReturns == 0` for 100% of points (`PDAL#2634` case). | `io/inspector.py` emits `has_valid_returns=False`. SMRF/CSF automatically use `returns="all"` instead of `"last,only"` (which would yield 0 points), and building overhang / lattice-tower heuristics disable multi-return-only gates and rely on valid geometric/neural cues. |
| **DEC-14** | **Isolate Local CPU Development in Standalone `micromamba` Python 3.11 (`env-geo-pdal`)** | Host Windows machine runs Python `3.15.1` with no `conda`/`micromamba`, no NVIDIA GPU, and no connected Colab MCP. | Local geospatial/PDAL/laspy stack runs in `micromamba` Python 3.11 with `PYTHONNOUSERSITE=1`; GPU execution runs on Colab T4 (`notebooks/SPTinVisualizer_v8_Production.ipynb`), keeping local vs. GPU test status strictly separated. |
| **DEC-15** | **Profile A Default Target for `Sample PCD las.las` Is `PDRF 2 → PDRF 7` (with Explicit `gps_time_synthesized` Provenance)** | `Sample PCD las.las` is LAS `1.2`, `PDRF 2` (16-bit RGB, no GPS time, no waveforms, `NumVLRs=0`). | Per `MASTER_DOC.md` §14.1 (`2 → 7`), Profile A upgrades to LAS 1.4 PDRF 7 (`gps_time=0.0`, `gps_time_synthesized=true`, `scanner_channel=0`, preserved RGB/intensity/XYZ/scales/offsets/flags + 7 Extra Bytes). |
| **DEC-16** | **Log `docs/IMPLEMENTATION_ROADMAP.md` Duplication Discrepancy Without Modifying `docs/`** | `docs/IMPLEMENTATION_ROADMAP.md` duplicates `docs/MASTER_DOC.md` verbatim (with search-wrapped URLs). | `docs/` remains strictly untouched; `IMPLEMENTATION_PLAN.md` is the authoritative phase/gate execution tracker. |
