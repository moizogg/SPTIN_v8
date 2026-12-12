# Architectural Decision Log (Final Sign-Off Edition — Revision 3)

**Project:** SPTinVisualizer (Clean-Slate Phase 1 Research)  
**Research Date:** December 12, 2026  
**Status:** Phase 1 Design Approved as Foundation (Unresolved Matters Tracked as Explicit Acceptance Gates)

---

## 1. Accepted Architectural Decisions

| ID | Decision | Evidence Basis & Rationale | Consequences & Acceptance Gate |
|---|---|---|---|
| **DEC-01** | **Select `SPT v3.1.0` (`spt/spt-2_dales.ckpt`) as Primary General Aerial Backbone — Subject to Commercial Legal-Clearance Gate** | **[Verified Repo/Spec Fact]** Official `v3.1.0` no-NIR checkpoint ([`superpoint-transformer/checkpoints`](https://huggingface.co/superpoint-transformer/checkpoints)), exact `full_res_semantic_pred()`, prebuilt graph wheels, `dales_11g.yaml`. **[Published Benchmark]:** **`82.8% DALES validation mIoU reported by the official v3.1.0 checkpoint collection`** (not independent test accuracy). | **Legal-Clearance Gate:** SPT code (MIT) and checkpoint (MIT) do **not** alone grant unrestricted commercial rights because the DALES download page cites CC 3.0 / links CC BY 3.0 while separately prohibiting commercial use without contacting the authors. Written rights-holder clarification is mandatory before commercial deployment. |
| **DEC-02** | **Hierarchical Internal Ontology with Two Parent Categories (`Terrain surface`, `Support structure`)** | **[Verified Repo/Spec Fact]** Native DALES `Ground` merges impervious surfaces (roads), grass, and rough terrain; DALES `Pole` merges power-line poles, light poles, and transmission towers ([Varney et al., 2020](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w11/Varney_DALES_A_Large-Scale_Aerial_LiDAR_Data_Set_for_Semantic_Segmentation_CVPRW_2020_paper.pdf)). | DALES probabilities remain strictly **parent-level evidence** (`Terrain surface`, `Support structure`). Never arbitrarily split coarse DALES probabilities into child classes; resolve children (`Ground 2` vs. `Road 11`; `Utility pole 64/2` vs. `Light pole 64/3` vs. `Tower 15`) strictly via independent GridNet, geometric, and topological evidence. |
| **DEC-03** | **Non-Destructive Anomaly Flagging (Zero Pre-Classification Point Deletion)** | **[Engineering Requirement]** Destructive ELM/statistical outlier removal risks deleting sparse wire or pole returns at `10.28 pts/m²`. | Preserve 100% of `579,034` points; store ELM/outlier outputs strictly as non-destructive `anomaly_flag` masks. |
| **DEC-04** | **SMRF (+ CSF Cross-Check) as Terrain Parent Evidence + Multi-Condition `hag_valid` Mask** | **[Verified Repo/Spec Fact]** `filters.smrf` defaults to `returns: "last,only"` (last returns are not always ground). `filters.hag_delaunay` distinguishes local triangulation support, nearest-ground fallback, outside-bounding-box points, and `0`-assignment when `allow_extrapolation=false` outside the global ground bounding box. | Do not define `hag_valid` solely via global convex hull; combine local triangulation/fallback support, max nearest-ground distance, DTM nodata check, and outside-bbox exclusion. Keep unsupported HAG strictly as `unknown` (`NaN`). Treat prior `89.5%` ground figure neutrally as unvalidated until Gate 7. |
| **DEC-05** | **Two-Pass Support/Wire Bootstrapping Strategy (Explicitly Labeled Unvalidated Hypothesis)** | **[Published Benchmark]** PowLiDFR's `87/101` (`0` splits) RANSAC metric ([`arXiv:2611.21438v2`](https://arxiv.org/abs/2611.21438)) was evaluated on **ground-truth foreground with known pylons**, not end-to-end production. | **Pass 1:** Independent tentative support candidates + plausible span pairing (never assuming all pairs are electrified). **Pass 2:** Conductor candidates + plausible orientation testing + 3D Catenary RANSAC + support refinement + abstention on ambiguity. Validated at Gate 7. |
| **DEC-06** | **Deterministic Locally Calibrated Building Refinement (No Separate Building Neural Model)** | **[Engineering Assumption]** Roof/canopy overhangs are geometric boundary problems solvable via valid HAG, PCA planarity, roof-plane growing, and multi-return filtering. | All geometric/HAG/PCA/plane/area thresholds are **initial experimental ranges** calibrated on local validation tiles at Gate 7. |
| **DEC-07** | **Complete LAS 1.4 Conversion Semantics & Two-Mode Export Policy (Profile A vs. Profile B)** | **[Verified Repo/Spec Fact]** Migrating legacy PDRF `0–5` to LAS 1.4 PDRF `6–10` transforms multiple fields (bits 0–4 class, bits 5–7 synthetic/key-point/withheld flags, overlap flag from Class 12, 4-bit returns, `0.006°` scan angle, mandatory `gps_time`, scanner channel, PDRF 4/5→9/10 waveforms). | Clearly separate bit-exact preserved source fields from transformed/newly initialized fields; enforce full **Gate-6 conversion test suite**; never claim bit-exactness on transformed fields. |
| **DEC-08** | **Ontology-First Calibration & JSD Abstention (`Class 1`)** | **[Engineering Requirement]** Temperature scaling and Jensen-Shannon divergence (JSD) are invalid across unaligned taxonomies or unmarginalized parent-vs-child vectors. | Align all models into the hierarchical ontology with competence masks $M_{m,c}$ **before** calibration and JSD calculation (Gate 9). |
| **DEC-09** | **1-Tile Pilot Annotation Protocol** | **[Engineering Requirement]** Unverified hour estimates risk misallocating effort or missing rare-class coverage. | Annotate **1 representative pilot tile** at Gate 7A first to measure actual hours and rare-class density before scoping remaining tiles. |
| **DEC-10** | **Isolated Environments (`env-geo-pdal`, `env-spt-v31`, Gate-8 `env-gridnet-spt`)** | **[Verified Repo/Spec Fact]** Prevents dependency monoliths and Colab Python 3.13 / CUDA 13.0 / GCC 12 build failures. | Enforce `MPLBACKEND=Agg` and pinned lockfiles (Gate 1). |

---

## 2. Deferred from Initial Implementation (Not Permanently Rejected as Unsuitable)

| ID | Deferred Option | Reason for Deferral & Re-Entry Gate |
|---|---|---|
| **DEF-01** | **`SPT_GridNet-HD_baseline` (MIT)** | Passes no-NIR gate (`gridnet.yaml`: RGB, HSV, geometry; `intensity` commented out; returns/scan angle not verified checkpoint inputs), but has a `20×–78×` density gap and unverified T4 VRAM/time profile. **Re-entry:** Gate 8A single-tile T4 test + Gate 8B sparse-ALS lift evaluation. |
| **DEF-02** | **`Point-SAM` (`PowLiDFR` Front-End, MIT)** | Known-pylon dependency, modest unsupervised F1 (`~0.67`), and `torkit3d`/`apex` (`g++=9.3.0`) build overhead. **Re-entry:** Revisit if Pass-1 support localization supplies reliable automated prompts and clean container builds exist. |
| **DEF-03** | **`EZ-SP` (`v3.1.0`, MIT)** | Optional `TorchSparse` + `google-sparsehash` build overhead; `81.6%` vs. SPT-2 `82.8%` DALES validation mIoU; same DALES commercial legal-clearance gate. |
| **DEF-04** | **`Pointcept PTv3`, `KPConv`/`KPConvX`, `PointNeXt`, `SparseUNet`** | Lack official high-accuracy public DALES/aerial pretrained checkpoints. |

---

## 3. Technically Unsuitable for Current Input or Production Constraints

| ID | Technically Unsuitable Option | Technical Root Cause |
|---|---|---|
| **UNS-01** | **`Myria3D FRACTAL` & `Racine-Lidar-F`** | Hard NIR + NDVI (+ NDWI) dependencies fail the no-NIR gate; missing electrical classes; Racine non-commercial license. |
| **UNS-02** | **`ImageVote` & `LateFusionMLP_GridNet-HD_baseline`** | Require synchronized oblique `1.5 cm`-GSD RGB imagery unavailable in standalone `.las`. |
| **UNS-03** | **`TriplClust` (Primary Sparse-ALS Wire Reconstructor)** | Severe wire splitting across sparse-ALS dropouts (`20` splits + `18` split&merge vs. `0` for 3D Catenary RANSAC). |
| **UNS-04** | **Isotropic 3D Cylinder RANSAC for Sparse ALS Poles** | Physically under-constrained on `5–30`-point single-sided ALS pole hits. |
| **UNS-05** | **Official `RandLA-Net` Repository** | Non-commercial `CC BY-NC-SA 4.0` license, legacy TensorFlow stack, no aerial checkpoint. |
| **UNS-06** | **Destructive Outlier Deletion, Arbitrary Parent-Class Splitting & Blind Logit Averaging** | Destroys sparse wire/pole hits and mathematically corrupts hierarchical/mismatched taxonomies. |

---

## 4. Unresolved Matters Tracked as Explicit Acceptance Gates

| ID | Unresolved Matter | Explicit Gate |
|---|---|---|
| **OPEN-01** | **DALES Commercial Licensing Inconsistency** (CC BY 3.0 link vs. non-commercial dataset notice). | **Legal-Clearance Gate** (required prior to any commercial deployment). |
| **OPEN-02** | Exact `SPT v3.1.0` `dales.py` intensity clip, `install.sh` pins, issue `#256` per-class table, and `Sample PCD las.las` source PDRF/units. | **Gate 0** |
| **OPEN-03** | Actual CloudCompare pilot annotation velocity, rare-class counts, calibrated geometric ranges, and end-to-end Two-Pass Wire Bootstrapping F1/RMSE. | **Gate 7A & Gate 7B** |
| **OPEN-04** | Exact `gridnet.yaml` verification, softmax-export CLI, and empirical single-tile T4 peak VRAM/runtime for `SPT_GridNet-HD_baseline`. | **Gate 8A** |
| **OPEN-05** | Whether `github.com/cdalitz/powlidfr` ships reference RANSAC scripts or dataset-only. | **Gate 7B** |
