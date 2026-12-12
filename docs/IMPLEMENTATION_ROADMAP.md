# SPTinVisualizer — Clean-Slate Airborne LiDAR Intelligent Classification System

## Phase 1 Master Architecture & Technical Feasibility Document (Final Sign-Off Edition — Revision 3.1)

**Document Type:** Phase 1 Research & Master Architecture Specification (Final Sign-Off — Two-Item Technical Amendment)

**Research Date:** December 12, 2026

**Project Status:** Clean-Slate Design Approved as Foundation (Phase 1 — Research & Architecture Only; Zero Implementation Code)

**Target Input Regime:** Sparse, No-NIR Airborne Laser Scanning (`10.28 pts/m²`, `579,034` points, XYZ + 16-bit RGB + Intensity `p99 ≈ 20,303` + Returns)

**Primary Objective:** High-accuracy, point-preserving ASPRS LAS 1.4 semantic classification of buildings, power lines/conductors, utility poles, transmission towers, and ground.

**Evidence Labeling Convention:**

* **\[Verified Repo/Spec Fact\]:** Confirmed directly from official repositories, model/dataset cards, or published technical standards (ASPRS LAS 1.4 R15, PDAL docs).

* **\[Published Benchmark Result\]:** Quantitative metric reported by authors in peer-reviewed papers or official model cards on their benchmark datasets (does not imply transfer to `Sample PCD las.las`).

* **\[Engineering Assumption\]:** Domain-grounded design inference not yet measured on `Sample PCD las.las`.

* **\[Proposed Experiment / Hypothesis\]:** Unvalidated pipeline design or parameter range requiring empirical verification in Phase 2.

## 1. Executive Summary

This document defines the sign-off clean-slate architecture for **SPTinVisualizer**, a hybrid airborne LiDAR semantic classification system engineered for **sparse, no-NIR airborne laser scanning (ALS)** point clouds anchored to `Sample PCD las.las` (`579,034` points, `10.28 pts/m²`, median nearest-neighbor spacing `0.197 m`, XYZ + 16-bit RGB + Intensity `p99 ≈ 20,303` + Returns, **no NIR**).

1. **General Aerial Backbone (`SPT v3.1.0` — `spt/spt-2_dales.ckpt`) & Commercial Legal-Clearance Gate:** **\[Verified Repo/Spec Fact\]** Superpoint Transformer `v3.1.0` ([drprojects/superpoint_transformer](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fdrprojects%2Fsuperpoint_transformer), MIT source-code license) with official DALES checkpoint `spt/spt-2_dales.ckpt` ([superpoint-transformer/checkpoints](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2Fsuperpoint-transformer%2Fcheckpoints), MIT checkpoint license) is the strongest no-NIR general aerial model with an official pretrained checkpoint (**\[Published Benchmark Result\]:** **`82.8% DALES validation mIoU reported by the official v3.1.0 checkpoint collection`**—not independent test accuracy) and an exact full-resolution restoration API (`full_res_semantic_pred()`). **Licensing Gate:** Because the DALES training dataset download page exhibits an unresolved license inconsistency (referencing Creative Commons 3.0 / linking CC BY 3.0 while separately stating the annotated dataset may not be used commercially without contacting the authors), **MIT checkpoint licensing alone does NOT establish unrestricted commercial rights**; commercial deployment is gated behind a formal **Legal-Clearance Gate**.

2. **Deferred / Gated Electrical Infrastructure Specialist (`SPT_GridNet-HD_baseline`):** **\[Verified Repo/Spec Fact\]** `GridNet-HD` ([heig-vd-geo/GridNet-HD](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2Fdatasets%2Fheig-vd-geo%2FGridNet-HD), CC-BY-4.0, [arXiv:2601.13052](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F2601.13052)) is a no-NIR UAV dataset (`200–800 pts/m²`). In `SPT_GridNet-HD_baseline` ([heig-vd-geo/SPT_GridNet-HD_baseline](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2Fheig-vd-geo%2FSPT_GridNet-HD_baseline), MIT License), `configs/datamodule/semantic/gridnet.yaml` configures `point_hf` with **RGB, HSV, and geometric features**, with **`intensity` commented out**; return numbers and scan angle are **not** verified checkpoint input features. **\[Proposed Experiment\]:** Deferred from initial vertical-slice implementation and gated behind a **Gate 8A single-tile T4 memory/time feasibility experiment** and Gate 8B sparse-ALS evaluation.

3. **Two-Pass Wire & Support Bootstrapping Hypothesis:** **\[Published Benchmark Result\]** Dalitz et al. (`PowLiDFR`, [arXiv:2611.21438v2](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F2611.21438), Nov 2026) report `87/101` exact individual wire extractions (`0` splits) for 3D Catenary RANSAC **strictly on ground-truth foreground with known pylon positions**—not end-to-end production accuracy. **\[Proposed Experiment / Hypothesis\]:** We define an explicit **two-pass automated bootstrapping strategy** (Pass 1: tentative support candidates + plausible span pairing without assuming every pair is electrified; Pass 2: conductor candidates + span orientation testing + 3D Catenary RANSAC + support refinement + abstention on ambiguity), labeled strictly as an unvalidated hypothesis until tested at Gate 7.

4. **Non-Destructive Ground, Robust `hag_valid`, and Hierarchical Ontology:** PDAL `filters.smrf` ([PDAL SMRF docs](https://www.google.com/search?q=https%3A%2F%2Fpdal.io%2Fen%2Flatest%2Fstages%2Ffilters.smrf.html)) + `filters.csf` provide terrain evidence while preserving **100% of original points** (non-destructive `anomaly_flag` masks). `hag_valid` incorporates local triangulation support, degenerate Delaunay triangulation detection (collinear/duplicate neighbors yielding spurious `HAG = 0`), nearest-ground fallback tracking, nearest-ground distance bounds, DTM nodata validity, and exclusion of `allow_extrapolation=false` outside-bounding-box zeros (keeping unsupported HAG strictly as `unknown`). The internal ontology defines two parent categories—**`Terrain surface` (`Ground` / `Road`)** and **`Support structure` (`Utility pole` / `Light pole` / `Transmission tower`)**—keeping DALES probabilities strictly at parent level without arbitrary child splitting.

5. **Complete LAS 1.4 Conversion Semantics:** Export clearly separates bit-exact preserved source attributes from transformed or newly initialized LAS 1.4 fields (including point-for-point migration of legacy Scan Direction Flag bit 6 and Edge of Flight Line bit 7 into extended flag byte bits 6 and 7, legacy classification bits 0–4, synthetic/key-point/withheld flags bits 5–7, Class `12` → overlap flag migration, 4-bit returns, scan-angle conversion, GPS time policy, scanner channel initialization, and PDRF 4/5→9/10 waveform packet migration), with explicit Gate-6 conversion tests.

## 2. Project Requirements

### 2.1 Functional Objectives

* **Input:** Standard `.las` and `.laz` airborne LiDAR files with explicitly verified metric coordinates.

* **Primary Target Classes:** Buildings (`ASPRS 6`), Power-line conductors and guard wires (`ASPRS 14`, `13`), Utility/distribution poles (`ASPRS 64` + `asset_type=2`), Light poles (`ASPRS 64` + `asset_type=3`), Transmission towers/pylons (`ASPRS 15` + `asset_type=1`), and Ground/bare earth (`ASPRS 2`).

* **Secondary Target Classes:** Low, Medium, and High Vegetation (`3`, `4`, `5`—subdivided *only* where `hag_valid > 0`), Road Surface (`11`), Water (`9`), Wire-Structure Connectors/Insulators (`16`), and Unclassified (`1`) for abstained/ambiguous points.

* **Output:** One unified, point-preserving ASPRS-compliant `.las`/`.laz` file viewable in CloudCompare and standard GIS tools, accompanied by per-point diagnostic Extra Bytes and optional external vector asset geometries (zero synthetic LiDAR points).

### 2.2 Non-Functional & Engineering Constraints

* **Clean-Slate Rule:** Zero reuse, inspection, or migration of legacy source code, notebooks, checkpoints, or environments.

* **Modality & Licensing Discipline:** Strict no-NIR gate; zero fabrication or silent zero-filling of missing spectral bands; formal **Legal-Clearance Gate** before any commercial deployment of DALES-derived weights.

* **Non-Destructive Point Preservation:** Output must contain all `579,034` original points in identical index order; outlier/anomaly detectors flag evidence only and never delete sparse wire or pole returns.

* **Efficiency & Isolation:** Smallest justified specialist set (no model tournament), reproducible isolated environments, cacheable intermediate features, empirically tested GPU feasibility, and specialist failure isolation.

## 3. Input Data Profile

All architectural evaluations are anchored to `Sample PCD las.las` (**\[Verified Repo/Spec Fact\]** from project brief):

| Property | Verified Value | Architectural Implication | 
| ----- | ----- | ----- | 
| Total points | `579,034` | \~20× smaller than a single DALES tile (\~12M pts) and \~100× smaller than a GridNet-HD UAV zone (\~60M pts). | 
| Point density | `10.28 pts/m²` | Sparse ALS regime (`~56,326 m²` / `~237 m × 237 m` equivalent footprint). | 
| Median nearest-neighbor distance | `0.197 m` | Nominal post spacing `~0.31 m`; thin conductors and utility poles yield sparse returns. | 
| XYZ coordinates | Available, **Metres** (confirmed) | Source LAS header unit metadata previously reported as unknown; validate units explicitly at Gate 0/1 ingest. | 
| RGB | Available, 16-bit | Usable by `SPT_GridNet-HD_baseline` (via RGB + derived HSV) and visual QA; unused by zero-shot DALES SPT. | 
| Intensity | Available, `p99 ≈ 20,303` | Used by DALES SPT (clipping constant verified at Gate 0); commented out in `gridnet.yaml`. Raw LAS intensity is preserved untouched. | 
| NIR | **Absent** | Hard technical exclusion gate against NIR-dependent pretrained checkpoints (`Myria3D FRACTAL`, `Racine-Lidar-F`). | 
| Return information | Available | Used for terrain evidence, roof-overhang filtering, and lattice-tower cues; not verified as a neural input in either DALES SPT or GridNet-HD SPT. | 

## 4. Challenges of No-NIR Sparse ALS

1. **No Spectral Vegetation Index (NDVI/NDWI Absent):** **\[Engineering Assumption\]** Vegetation-vs-building and road-vs-water separation must rely on multi-return ratios (`NumberOfReturns > 1`), local 3D PCA geometry, surface normal coherence, and RGB/intensity cues where valid.

2. **Severe Density Mismatch vs. Pretrained Benchmarks:** **\[Verified Repo/Spec Fact\]** DALES is `~50 pts/m²` ([Varney et al., CVPRW 2020](https://www.google.com/search?q=https%3A%2F%2Fopenaccess.thecvf.com%2Fcontent_CVPRW_2020%2Fpapers%2Fw11%2FVarney_DALES_A_Large-Scale_Aerial_LiDAR_Data_Set_for_Semantic_Segmentation_CVPRW_2020_paper.pdf), `~5×` denser); GridNet-HD is `200–800 pts/m²` ([arXiv:2601.13052](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F2601.13052), `20×–78×` denser). **\[Engineering Assumption\]** Lower density expands fixed-$k$ neighborhoods and risks Cut-Pursuit superpoint merging of thin wires or poles into canopy.

3. **Sparse Sampling Physics of Thin Infrastructure:** **\[Engineering Assumption\]** At `10.28 pts/m²` nadir/low-off-nadir ALS, ordinary utility poles (`0.20–0.35 m` diameter) often yield only `~5–30` hits (or `< 5` if occluded); isotropic cylinder fitting is under-constrained.

4. **Gapped Conductor Spans:** **\[Published Benchmark Result\]** Sparse ALS spans down to `8.7 pts/m²` ([arXiv:2611.21438v2](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F2611.21438)) exhibit multi-meter point dropouts that split local clusterers (`TriplClust`), motivating global catenary models.

## 5. Previous Engineering Failures and Lessons

Ten documented failures from the prior attempt directly inform this architecture (full analysis in `PREVIOUS_FAILURES_AND_SOLUTIONS.md`):

 1. **Colab Environment Incompatibility (`Python 3.13 / PyTorch 2.14.1 / CUDA 13.0`):** Resolved by pinning official supported stacks (`CUDA 11.8/12.1`, `GCC 11`), using SPT `v3.1.0`'s prebuilt wheels (`pgeof`, `pycut-pursuit`, `pygrid-graph`), isolating environments, and forcing `MPLBACKEND=Agg`.

 2. **Incomplete SPT Preprocessing (`AssertionError: no edges in Data`):** Resolved by executing the official `v3.1.0` Hydra `pre_transform` pipeline (`AdjacencyGraph` → `CutPursuitPartition`) verbatim with a Gate-3 unit test.

 3. **Checkpoint / Code Version Mismatch:** Resolved via a formal **Checkpoint Compatibility Manifest** locking exact Git tag (`v3.1.0`), commit SHA, `md5sums.txt` hash, and Hydra config.

 4. **Guessed Intensity Normalization (`5,000` vs. `60,000`):** Resolved by inspecting `src/datasets/dales.py` verbatim at Gate 0 and keeping normalized intensity strictly internal.

 5. **Approximate Full-Resolution Restoration:** Resolved by using SPT's official `full_res_semantic_pred()` (`load_full_res_idx=True`) and asserting 1-to-1 original-index mapping.

 6. **NIR-Dependent Models Considered:** Resolved via a strict **Model Capability Gate** marking NIR-dependent checkpoints as `Technically Unsuitable`.

 7. **Underestimated Density & Domain Mismatch:** Resolved via density-gap auditing, halo-tiled inference, and offline density-downsampling augmentation (`6–15 pts/m²`) if fine-tuning is needed.

 8. **Unvalidated Geometry-Only Ground (`~89.5%` Ground):** Treated strictly as an **unvalidated observation** (never assumed right *or* wrong without ground truth); resolved by non-destructive anomaly flagging, SMRF+CSF disagreement tracking, and preserving a separate paved-road (`Class 11`) path.

 9. **Model Tournament Complexity:** Resolved by one general backbone + at most one gated electrical specialist + deterministic geometry/catenary modules fused into one LAS deliverable.

10. **Building Full Abstraction Before End-to-End Validation:** Resolved by proving Gates 0–6 on a single representative tile before scaling.

## 6. General Aerial Model Comparison & DALES Licensing / Taxonomy Audit

Full tabular matrix is in `MODEL_COMPARISON.csv`.

### 6.1 Superpoint Transformer (`SPT v3.1.0`) — **SELECTED PRIMARY (Subject to Commercial Legal-Clearance Gate)**

* **\[Verified Repo/Spec Fact\]:** Official repo [drprojects/superpoint_transformer](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fdrprojects%2Fsuperpoint_transformer) and checkpoint hub [superpoint-transformer/checkpoints](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2Fsuperpoint-transformer%2Fcheckpoints). The `v3.1.0` hub explicitly warns that `v3.1` checkpoints require `v3.1` code and preprocessing (incompatible with `v3.0`). `configs/datamodule/semantic/dales.yaml` uses `partition_hf = ['linearity', 'planarity', 'scattering', 'elevation']` and `point_hf = ['intensity', 'linearity', 'planarity', 'scattering', 'verticality', 'elevation']` (6 channels; **no NIR, no RGB, no return numbers**). Official `src/utils/output_semantic.py` provides `full_res_semantic_pred()`. `v3.1.0` distributes prebuilt wheels for `pgeof`, `pycut-pursuit`, and `pygrid-graph`; `configs/experiment/semantic/dales_11g.yaml` targets 11 GB GPUs (GTX 1080 Ti).

* **\[Published Benchmark Result\]:** `spt/spt-2_dales.ckpt` (`~212k` params, 2.9 MB) achieves **`82.8% DALES validation mIoU reported by the official v3.1.0 checkpoint collection`** (best of 3 seeds at best validation epoch—**not** independent test accuracy; `spt-2_nano_dales.ckpt`: `80.1%` validation mIoU; ICCV'23 paper [arXiv:2306.08045](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F2306.08045): `79.6%` DALES mIoU).

* **\[Verified Licensing Distinction & Commercial Legal-Clearance Gate\]:**

| Artifact | License / Stated Terms | Commercial Deployment Status | 
| ----- | ----- | ----- | 
| **SPT Source Code** (`drprojects/superpoint_transformer`) | **MIT License** | Permissive for research and commercial code use. | 
| **SPT DALES Checkpoint** (`spt/spt-2_dales.ckpt`) | Distributed under **MIT License** on Hugging Face | **Does NOT by itself establish unrestricted commercial rights** if upstream training-dataset restrictions propagate to derivative weights. | 
| **DALES Training Dataset** (University of Dayton, Varney et al. 2020) | **Unresolved License Inconsistency:** The DALES authors' download page identifies a Creative Commons 3.0 license and links to **CC BY 3.0**, *but separately states that the annotated dataset may not be used commercially and that commercial usage requires contacting the authors*. | **LEGAL-CLEARANCE GATE REQUIRED:** Do not silently resolve this inconsistency. Research/internal evaluation may proceed, but **commercial deployment requires written clarification/permission from the relevant rights holders** (DALES authors / University of Dayton) and legal review before production release. | 

* **\[Verified Native DALES Taxonomy Limitations\]** ([Varney et al., CVPRW 2020](https://www.google.com/search?q=https%3A%2F%2Fopenaccess.thecvf.com%2Fcontent_CVPRW_2020%2Fpapers%2Fw11%2FVarney_DALES_A_Large-Scale_Aerial_LiDAR_Data_Set_for_Semantic_Segmentation_CVPRW_2020_paper.pdf)):

  * **DALES `Ground`** merges **impervious surfaces (paved roads/parking), grass, and rough terrain** into one coarse class.

  * **DALES `Pole`** merges **multiple support-structure types, including power-line poles, light poles, and transmission towers** into one coarse class.

  * Consequently, DALES probabilities for `Ground` and `Pole` must be treated strictly as **parent-level evidence** in our internal ontology (Section 13), never arbitrarily split into child classes.

* **\[Proposed Experiment / Gate-0 Audit\]:** Verify exact intensity clipping constant in `v3.1.0` `src/datasets/dales.py`, exact `install.sh` pins, `md5sums.txt`, and full 8-class breakdown in GitHub issue `#256` directly upon checkout.

### 6.2 EZ-SP (`v3.1.0`, ICRA 2026, MIT License) — **DEFERRED FROM INITIAL IMPLEMENTATION**

* **\[Verified Repo/Spec Fact\] & \[Published Benchmark Result\]:** Companion GPU-partitioning variant (`ezsp_partition_dales.ckpt` + `ezsp_semantic_dales.ckpt`, [arXiv:2512.00385](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F2512.00385)) reporting `81.6%` DALES validation mIoU in `v3.1.0` (`~392k` params). Deferred due to optional `TorchSparse` + `google-sparsehash` build overhead while SPT-2 scores higher; subject to the same DALES commercial legal-clearance gate.

### 6.3 Other General Aerial Candidates (Separated by Status)

* **Deferred / Research-Only (Lack Official Public DALES Weights):** `Pointcept PTv3` (MIT; third-party [jayakumarpujar/Ptv3](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2Fjayakumarpujar%2FPtv3) reports `69.29%` DALES mIoU with fp16 AMP NaNs), `KPConv` (MIT; `81.1%` paper mIoU), `KPConvX`, `PointNeXt` (MIT), `SparseUNet` (`MinkowskiEngine`/`SpConv`, `#706`).

* **Technically Unsuitable for Current Production Requirements:** `RandLA-Net` (CC BY-NC-SA 4.0 Non-Commercial, legacy TF, no aerial checkpoint), `Myria3D FRACTAL` (hard NIR+NDVI dependency, missing electrical classes), and `Racine-Lidar-F` (hard NIR+NDVI+NDWI dependency, non-commercial license, missing electrical classes).

## 7. Electrical Infrastructure Model Comparison

### 7.1 `SPT_GridNet-HD_baseline` (`heig-vd-geo`, MIT License) — **DEFERRED TO GATE 8 (GATED SPECIALIST)**

* **\[Verified Repo/Spec Fact — Dataset vs. Model Feature Audit\]:**

  * **Dataset ([heig-vd-geo/GridNet-HD](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2Fdatasets%2Fheig-vd-geo%2FGridNet-HD), CC-BY-4.0, [arXiv:2601.13052](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F2601.13052)):** UAV-borne DJI Matrice 350 RTK + Zenmuse L2 across 4 Swiss regions (`2.5B` points, 36 zones, **`200–800 pts/m²`**). Raw `.las` dataset files store XYZ, RGB, Intensity, Returns, and Scan Angle (**no NIR**).

  * **Actual Checkpoint Input Features (`configs/datamodule/semantic/gridnet.yaml`):** In [heig-vd-geo/SPT_GridNet-HD_baseline](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2Fheig-vd-geo%2FSPT_GridNet-HD_baseline), **`point_hf` includes RGB, HSV, and geometric features, with `intensity` commented out**. **Return numbers and scan angle are NOT verified checkpoint input features** (verify verbatim upon Gate 8A repo checkout).

  * **Full-Resolution Restoration:** `notebooks/demo.ipynb` documents `full_res_semantic_pred()` with `datamodule.load_full_res_idx=True`, and sibling baselines confirm `float16` per-point softmax export aligned by source-LAS ordinal.

* **\[Published Benchmark Result\]:** On GridNet-HD UAV test zones: **Pylon `92.75%`**, **Conductor cable `91.05%`**, **Structural cable `70.51%`**, **Insulator `80.60%`**, Impervious soil/Road `73.57%`, High veg `85.15%`, Herbaceous `84.64%`, Low veg `55.91%`, Building `57.38%`, Rock/soil `40.63%`, Water `3.69%` (overall `66.90%` mIoU).

* **\[Hardware Reality\]:** Official GridNet-HD baselines ran on **A40 (48 GB VRAM) / 256 GB RAM** for `60M+`-point UAV zones; this is **not** a proven minimum requirement, nor is T4 16 GB usage verified yet. **Gate 8A** runs a mandatory **single-tile T4 memory/time feasibility experiment** before integration.

* **Role:** Deferred to Gate 8; provides child-class electrical evidence (`Transmission tower`, `Conductor`, `Structural cable`, `Insulator`, and optional `Road/Impervious`), never used for general ground, buildings, or water.

### 7.2 Other Electrical Specialist Alternatives

* **`PTv3_GridNet-HD_baseline`:** Deferred/deprioritized (`46.2M` params, `4× A40`, lower wire IoUs than SPT).

* **`ImageVote` / `LateFusionMLP_GridNet-HD_baseline`:** **Technically unsuitable** for standalone `.las` inputs (require oblique `1.5 cm`-GSD RGB imagery).

## 8. Building Classification Approaches

**Recommended Strategy: DALES SPT Neural Evidence + Locally Calibrated Geometric Roof Refinement (No Separate Building Neural Model).**

* **\[Proposed Experiment / Hypothesis — Initial Experimental Ranges Calibrated at Gate 7\]:**

  * **Valid-HAG Gate:** Require `hag_valid > 0` and an initial experimental HAG range of `>= 1.5–2.0 m` (`>= 1.0 m` for low sheds); where `hag_valid == 0`, fall back to neural + planar geometry without substituting `HAG = 0`.

  * **Local PCA & Normals ([Weinmann et al., 2015](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1016%2Fj.isprsjprs.2015.01.016)):** PDAL `filters.covariancefeatures` (initial range: `knn: 16–20` or `radius: 1.0–1.5 m`) and `filters.normal`.

  * **Smoothness-Constrained Region Growing + Per-Component Plane Fit (Rabbani et al., 2006; [Schnabel et al., 2007](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1111%2Fj.1467-8659.2007.01016.x)):** Initial tolerances: normal angle `θ ∈ [10°, 15°]`, plane distance `ξ ∈ [0.10, 0.15] m`.

  * **Overhanging Tree Removal & Wall Connectivity:** Reassign points above fitted roof planes (initial range: `signed_dist > +0.20 to +0.35 m`) with `ReturnNumber == 1, NumberOfReturns > 1` and high `Scattering` to High Vegetation (`Class 5`); attach vertical walls (`Verticality > 0.7`, `Planarity > 0.5`) and filter small canopy false positives (initial area range `>= 10 m²`).

## 9. Wire and Conductor Extraction Research (Two-Pass Bootstrapping Hypothesis)

### 9.1 Qualified Evaluation of PowLiDFR (`arXiv:2611.21438v2`, Dalitz et al., Nov 2026)

* **\[Verified Repo/Spec Fact\]:** [arXiv:2611.21438v2](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F2611.21438) introduces [github.com/cdalitz/powlidfr](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fcdalitz%2Fpowlidfr) (25 IGN LiDAR HD ALS spans, `8.7–45.5 pts/m²`) and explicitly assumes **pylon positions are known a priori** for its corridor rotation and unsupervised Point-SAM prompting.

* **\[Published Benchmark Result — Strict Qualification\]:**

  * *Candidate Wire Segmentation (known pylons):* Shen et al. rule baseline: `0.52 ± 0.27` mean F1; unsupervised Point-SAM: `+0.15` F1 (`~0.67`).

  * *Individual Conductor Extraction (strictly on **ground-truth foreground** — Table 2):* **3D Catenary RANSAC** (`δ = 0.7 m`, `t = 7`): **`87` exact 1-to-1 wires, `13` missed, `0` split, `0` merge, `1` split&merge** vs. **TriplClust** (`25` correct, `20` split, `1` merge, `18` split&merge).

  * **Not End-to-End Accuracy:** The `87/101` result is **NOT** end-to-end automatic conductor classification; RANSAC degrades more sharply in mean(IoU) than TriplClust when fed noisy pre-segmentation.

* **Status:** **Point-SAM** (`zyc00/point-sam`, MIT) is **deferred from initial implementation** (known-pylon dependency + `~0.67` F1 + `torkit3d`/`apex` build overhead). **TriplClust** is **technically unsuitable** as primary sparse-ALS reconstructor due to severe gap-splitting.

### 9.2 Two-Pass Automated Support/Wire Bootstrapping Strategy (**\[Proposed Experiment / Hypothesis\]**)

This entire automated integration strategy is explicitly labeled an **unvalidated hypothesis** until tested against reference data at Gate 7:

* **Pass 1 — Independent Tentative Support Localization & Plausible Span Pairing:**

  1. Independently generate tentative `Support structure` candidates from DALES `Pole` parent-level probabilities and anisotropic vertical geometry (Section 10), without relying on known cadastral pylon coordinates.

  2. Pair spatially plausible support candidates (within an initial experimental span-length range) into **candidate span hypotheses**—explicitly **never assuming** that all candidate pairs represent real electrical connections (e.g., adjacent light poles, trees, or non-electrified structures).

* **Pass 2 — Conductor Extraction, Catenary Validation & Support Refinement:**

  1. Generate elevated conductor candidates (`hag_valid > 0` + initial `HAG >= 3.0 m`, high local PCA `Linearity`, DALES `powerlines`, and optional Gate-8 GridNet-HD `conductor`/`structural cable`).

  2. Test physically plausible span orientations derived from Pass 1 (and unconstrained linear corridors where Pass 1 supports are sparse/occluded).

  3. Execute **3D Catenary RANSAC** (Dalitz et al., 2026, Eqs. 1–11; initial experimental tolerance `δ ∈ [0.4, 0.7] m`, `t >= 7`) to validate real catenary conductors (`Class 14`) and tower-top guard wires (`Class 13`, referencing [Guo et al., 2016](https://www.google.com/search?q=https%3A%2F%2Fwww.mdpi.com%2F2072-4292%2F8%2F1%2F36)).

  4. Use validated catenary endpoints and attachment evidence to **refine Pass-1 support locations** and provide child-class evidence separating energized utility poles (`Class 64`, `asset_type=2`) and transmission towers (`Class 15`, `asset_type=1`) from unattached light poles (`Class 64`, `asset_type=3`).

  5. **Abstain (`Class 1`)** wherever support/span association or catenary fit remains ambiguous.

## 10. Pole and Tower Detection Approaches

At `10.28 pts/m²`, ordinary utility/light poles (`~5–30` points) and transmission towers (`~150–1,500+` points) require distinct child-class evidence under the **`Support structure`** parent category (**\[Proposed Experiment / Hypothesis\]** — all thresholds are initial experimental ranges calibrated at Gate 7):

* **Isotropic Cylinder RANSAC:** Technically unsuitable at `10.28 pts/m²` (under-constrained at `5–30` hits).

* **Pass-1 / Pass-2 Multi-Cue Stack:**

  * *Anisotropic Vertical Slicing:* Vertical cylinders (`r_xy ∈ [0.5, 0.8] m`, `dz = ±2.0 m`, bins `0.5–1.0 m`), near-ground contact (`hag_valid > 0`, `HAG_min <= 1.5 m`, `HAG_max >= 5.0 m`), and canopy-crown rejection (`r_xy > 1.5–2.0 m`).

  * *Parent vs. Child Evidence:* DALES `Pole` supplies **`Support structure` parent evidence only**. Child-class assignment uses independent evidence:

    * **Transmission Tower (`ASPRS 15`, `asset_type=1`):** Gate-8 GridNet-HD `pylon` + tall wide-footprint lattice geometry (initial range: `HAG_max >= 15–18 m`, footprint `>= 3 m`, `>= 100–150` pts, multi-return lattice penetration) + HV catenary attachments.

    * **Utility / Distribution Pole (`ASPRS 64`, `asset_type=2`):** Compact vertical shaft (initial range: `HAG_max 6–15 m`, `< 1.5 m` width) + Pass-2 validated conductor attachment.

    * **Light Pole (`ASPRS 64`, `asset_type=3`):** Compact vertical shaft along Road (`Class 11`) corridors with luminaire/cantilever top geometry and **no** Pass-2 conductor attachment (or abstained to `Support structure` / `Class 1` if ambiguous).

## 11. Ground Classification Comparison & Robust HAG Validity

Full algorithm comparison is in `ALGORITHM_COMPARISON.csv`.

### 11.1 Non-Destructive Anomaly Handling & SMRF Terrain Evidence

* **Non-Destructive Anomaly Flags:** Preserve **100% of original `579,034` points**. Run `filters.elm` / `filters.outlier` strictly to create non-destructive `anomaly_flag` masks (used transiently during DTM fitting so sparse wire/pole returns are never deleted).

* **PDAL `filters.smrf` Return Handling ([PDAL SMRF docs](https://www.google.com/search?q=https%3A%2F%2Fpdal.io%2Fen%2Flatest%2Fstages%2Ffilters.smrf.html)):** Defaults to `returns: "last,only"` (last-of-many and single returns), reducing canopy commission while noting that **last/only returns are NOT always ground** (roofs, vehicles, and dense shrubs also generate last/only returns). Audit zero return numbers (`PDAL#2634`) and compare `last,only` vs. `all` returns on transient copies if metadata is degraded.

* **Neutral Treatment of Prior `89.5%` Ground Observation:** Treated strictly as an **unvalidated observation**—not an anomaly—until Gate-7 reference labels measure actual Type I/II error.

* **Terrain Parent Evidence & Road (`Class 11`) Separation:** Treat SMRF (cross-checked by `filters.csf`) strictly as **`Terrain surface` parent evidence**. Separate **Paved Road Surfaces (`ASPRS Class 11`)** from natural **Ground (`ASPRS Class 2`)** using independent child-class cues (intensity uniformity, RGB, low roughness/planarity, slope continuity, and optional Gate-8 GridNet-HD `impervious`).

### 11.2 Accurate PDAL `filters.hag_delaunay` Mechanics & Robust `hag_valid` Mechanism

* **\[Verified Repo/Spec Fact\]** ([PDAL filters.hag_delaunay docs](https://www.google.com/search?q=https%3A%2F%2Fpdal.io%2Fen%2Fstable%2Fstages%2Ffilters.hag_delaunay.html)): Five distinct geometric regimes must be distinguished when computing HAG:

  1. **Local triangulation support:** When a query point lies inside a valid non-degenerate 2D Delaunay triangle formed by its `count` nearest Class 2 ground neighbors, HAG is linearly interpolated on that triangle facet.

  2. **Degenerate Delaunay triangulation failure (collinear or duplicate neighbor XY coordinates):** When local Delaunay triangulation construction fails due to collinear or duplicate neighbor coordinates, **PDAL's exception handler sets the reference ground elevation equal to the point's own `Z`, producing a spurious `HAG = 0`**. This must never be interpreted as valid zero height.

  3. **Nearest-ground fallback:** Inside the global ground bounding box (or when `allow_extrapolation=true`), if the `count` nearest ground points do not enclose the query point in a local Delaunay triangle, `filters.hag_delaunay` falls back to subtracting the elevation of the single nearest ground point.

  4. **Points outside the global ground-point bounding box:** Points whose `(X, Y)` lies outside the axis-aligned XY bounding box of all Class 2 ground points.

  5. **Zero-assignment when `allow_extrapolation=false`:** Outside that global ground-point bounding box, `filters.hag_delaunay` sets `HeightAboveGround = 0`—which does **not** mean the point is on the ground.

* **Robust `hag_valid` Mechanism (NOT Solely Global Convex Hull Membership):** Define `hag_valid` (`uint8`: `0 = invalid/unknown`, `1 = valid non-degenerate local triangulation`, `2 = valid nearest-ground fallback within distance bound`) by combining five checks:

  1. Exclude all points outside the global ground-point bounding box (never accepting `allow_extrapolation=false` zero assignments).

  2. **Detect degenerate Delaunay triangulation:** Independently check local ground neighbors for duplicate XY coordinates or collinearity (near-zero triangle area / rank-deficient 2D covariance), and cross-check any non-ground point where `filters.hag_delaunay == 0` against `filters.hag_nn` / cached DTM `filters.hag_dem`; any point triggered by a degenerate local triangulation exception is marked **`hag_valid = 0` (`unknown`)** (never valid zero height).

  3. Verify **local ground/interpolation support** (non-degenerate local enclosing triangle vs. nearest-ground fallback).

  4. Enforce a **maximum nearest-ground horizontal distance bound** (`d_nearest_ground <= d_max`, initial experimental range `5–15 m`, calibrated at Gate 7) so points over wide ground voids without local ground support are flagged unsupported.

  5. Verify **non-nodata DTM cell validity** when querying cached `filters.hag_dem` rasters.

* **Downstream Rule:** Whenever `hag_valid == 0`, store internal HAG as **`unknown` (`NaN`)**—never `0.0`—and require downstream height-dependent rules (vegetation `3/4/5`, building roofs, wire elevation, pole ground contact) to abstain or rely on HAG-free cues.

## 12. Domain Adaptation and Fine-Tuning

* **\[Engineering Assumption\]:** Local fine-tuning will likely be required for sparse wires and poles given the `5×–78×` density gaps, to be decided empirically at Gate 7.

* **\[Proposed Experiment\]:** If Gate 7 shows density-shift degradation, apply **offline density-downsampling augmentation (`6–15 pts/m²`)**, staged fine-tuning of SPT (`~212k` params), and composite $\alpha$**-Focal + Lovász-Softmax loss** ([Lin et al., 2017](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F1708.02002); [Berman et al., 2018](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F1705.08790)).

* **Pilot-First Annotation Sizing:** Execute a **1-tile pilot annotation** (`100 m × 100 m`) in CloudCompare first to measure actual labeling hours and rare-class coverage before projecting total effort for remaining tiles.

## 13. Class-Aware Fusion Architecture (Hierarchical Ontology-First Calibration & JSD)

### 13.1 Hierarchical Internal Semantic Ontology

Because DALES merges `Ground + Road` and `Utility pole + Light pole + Transmission tower`, the fusion ontology explicitly models **two parent categories** with child specializations:

* **Parent: `Terrain surface`** → Children: **`Ground (ASPRS 2)`** | **`Road (ASPRS 11)`**

* **Parent: `Support structure`** → Children: **`Utility pole (ASPRS 64, asset_type=2)`** | **`Light pole (ASPRS 64, asset_type=3)`** | **`Transmission tower (ASPRS 15, asset_type=1)`**

* **Flat Leaf Categories:** `Vegetation (3/4/5 via valid HAG)`, `Building (6)`, `Water (9)`, `Conductor (14)`, `Guard wire (13)`, `Insulator (16)`, `Other / Unclassified (1)`.

### 13.2 Five-Stage Hierarchical Ontology-First Resolver

1. **Stage 1 — Hierarchical Model-to-Ontology Mapping (Before Calibration or JSD):**

   * **DALES SPT** maps `ground` strictly to parent **`P_DALES(Terrain surface)`** and `poles` strictly to parent **`P_DALES(Support structure)`**. **Never** arbitrarily split coarse DALES parent probabilities into child classes (`Ground` vs. `Road`, or `Utility pole` vs. `Light pole` vs. `Tower`).

   * **GridNet-HD SPT (Gate 8)** maps `pylon` → `Transmission tower`, `conductor` → `Conductor`, `structural cable` → `Guard wire / structural`, `insulator` → `Insulator`, and `impervious` → `Road` child evidence (with competence mask $M_{m,c}=0$ for `Ground`, `Building`, `Water`).

   * **Independent Geometric/Topological Modules** provide parent `Terrain surface` evidence (SMRF/CSF) and child-level conditional likelihoods `P(child | parent)`.

2. **Stage 2 — Post-Hoc Probability Calibration on Aligned Ontology:** Fit scalar temperature $T_m > 0$ per neural expert on the spatially disjoint validation split minimizing NLL ([Guo et al., ICML 2017](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F1706.04599)) **at each expert's native ontology level** (parent level for DALES `Terrain surface` and `Support structure`; leaf level for leaf classes). Calibrate geometric/topological child likelihoods `P(child | parent)` separately on validation data.

3. **Stage 3 — Hierarchical Routing & Factorized Child Decision:** Resolve parent-level posteriors first, then factorize child probabilities strictly via independent child evidence: `P(child) = P_fused(parent) * P_child_experts(child | parent)`.

| Target ASPRS Class | Parent-Level Evidence | Independent Child-Class Evidence | Excluded Experts ($M_{m,c}=0$) | 
| ----- | ----- | ----- | ----- | 
| `2` Ground | `Terrain surface`: PDAL SMRF/CSF + DALES `ground` | Non-road terrain cues (roughness, RGB/intensity, non-impervious) | GridNet-HD `rock/soil` (`40.6%` IoU); never arbitrary DALES split | 
| `11` Road Surface | `Terrain surface`: PDAL SMRF/CSF + DALES `ground` | Intensity uniformity, RGB, low roughness/planarity, slope continuity + optional Gate-8 GridNet `impervious` (`73.6%`) | DALES `ground` alone | 
| `3 / 4 / 5` Vegetation | DALES `vegetation` | Validated `hag_valid > 0` HAG bands + multi-return (if `hag_valid == 0`, keep generic veg/abstain) | GridNet-HD `low veg` (`55.9%` IoU) | 
| `6` Building | DALES `building` | Calibrated roof-plane region growing, PCA planarity, overhang multi-return filter | GridNet-HD `building` (`57.4%` IoU) | 
| `14` / `13` Wires | DALES `powerlines` + Pass-2 3D Catenary RANSAC + Gate-8 GridNet `conductor`/`structural` | Vertical tower-top position & parallel-span grouping for `13` (Guard) vs. `14` (Conductor) | Ground/roof modules | 
| `15` Transmission Tower | `Support structure`: DALES `poles` + Pass-1 vertical geometry | Gate-8 GridNet `pylon` + wide/tall lattice multi-return geometry + HV catenary attachment | DALES `poles` alone | 
| `64` Utility Pole (`asset_type=2`) | `Support structure`: DALES `poles` + Pass-1 vertical geometry | Compact shaft + Pass-2 validated conductor attachment | DALES `poles` alone; GridNet `pylon` alone | 
| `64` Light Pole (`asset_type=3`) | `Support structure`: DALES `poles` + Pass-1 vertical geometry | Compact shaft along Road (`11`) corridor + luminaire top + **no** conductor attachment | DALES `poles` alone; GridNet `pylon` | 
| `16` Insulator | Gate-8 GridNet `insulator` | Wire-to-support junction proximity | DALES SPT | 
| `9` Water | Flatness/low-return/intensity + `hag_valid` rules (low-confidence without NIR) | Visual/hydrographic QA | GridNet-HD `water` (`3.7%`), DALES SPT | 

4. **Stage 4 — Superpoint/Object Pooling & Spatial Graph Reasoning:** Pool posteriors over homogeneous superpoints/objects and enforce topological consistency (Pass-2 catenary attachments, valid-HAG ground contact, roof overhang removal).

5. **Stage 5 — Ontology-Aligned Jensen-Shannon Divergence & Abstention:** Compute JSD strictly over experts sharing the **same ontology level and active class support**. Abstain to **ASPRS Class `1` (`Unclassified`)** when confidence `< tau_abstain` or aligned JSD `> tau_disagree`.

## 14. Complete LAS 1.4 Preservation & Conversion Semantics

### 14.1 ASPRS LAS 1.4 R15 Standards & Two-Mode Export Policy

* **\[Verified Repo/Spec Fact\]** ([ASPRS LAS 1.4 – R15](https://www.google.com/search?q=https%3A%2F%2Fwww.asprs.org%2Fwp-content%2Fuploads%2F2019%2F07%2FLAS_1_4_r15.pdf)): Extended ASPRS classes (`11, 13–16, 64–255`) require PDRF `6–10` (8-bit classification, Table 17). Legacy PDRF `0–5` use 5-bit classification (`0–31`, Table 9) packed with 3 flag bits in one byte.

* **Case 1 — Source Is Already PDRF 6–10 (LAS 1.4):** Preserve exact source PDRF unchanged (zero format conversion).

* **Case 2 — Source Is Legacy PDRF 0–5:**

  * **Profile A (Default ASPRS LAS 1.4 Extended Profile):** Minimal upgrade (`0/1 → 6`, `2/3 → 7`, `4 → 9`, `5 → 10`) with transparent provenance logging for all transformed/initialized fields.

  * **Profile B (Strict Zero-Conversion Legacy Profile):** Keep source PDRF `0–5` untouched (zero GPS placeholder, zero scan-angle scaling, zero flag/waveform migration), write legacy-safe codes (`1, 2, 3–6, 9`) to 5-bit `classification`, and store full 8-bit classes (`11, 13–16, 64`) in Extra Bytes `extended_class` (`uint8`).

### 14.2 Explicit Separation of Preserved Source Attributes vs. Transformed / Newly Initialized Fields (Profile A)

Never make unsupported bit-exact claims for fields transformed across a PDRF `0–5 → 6–10` migration. Gate 6 must verify two distinct groups:

1. **Bit-Exact Preserved Source Attributes (`np.array_equal` Required):**

   * Point count (`579,034`), exact point index order `[0 .. N-1]`, raw `int32 X, Y, Z`, `header.scales`, `header.offsets`, CRS VLRs/EVLRs, `intensity`, `red/green/blue` (when present), `point_source_id`, `user_data`, and existing source Extra Bytes. Never round-trip coordinates through `float32`.

2. **Transformed or Newly Initialized Output Attributes (Explicit Gate-6 Conversion Tests Required):**

| Migrated / New Field | Legacy PDRF 0–5 Representation | LAS 1.4 PDRF 6–10 Representation | Mandatory Gate-6 Conversion Verification Test | 
| ----- | ----- | ----- | ----- | 
| **Legacy Classification (bits 0–4)** | 5-bit value (`0–31`) in `raw_classification & 0x1F` | 8-bit `classification` (`0–255`) | Verify pre-update legacy class bits `0–4` unpack losslessly before writing new classifier labels. | 
| **Synthetic (bit 5), Key-Point (bit 6), Withheld (bit 7)** | Upper 3 bits of legacy classification byte | Dedicated 4-bit `classification_flags` (bits 0, 1, 2) | Assert exact 1-to-1 boolean equality for `synthetic`, `key_point`, and `withheld` flags after migration. | 
| **Overlap Flag Handling (Legacy Class `12`)** | Legacy Class `12` (`Overlap Points` in Table 9) | Bit 3 of `classification_flags` (`overlap = True`; Class `12` is Reserved in Table 17) | Explicitly test source Class `12` points: assert migration to LAS 1.4 `overlap = True` flag and assert **zero points** are written with extended classification `12`. | 
| **Scan Direction Flag (bit 6)** | Bit 6 of legacy return-information byte | Bit 6 of extended format flag byte (`scan_direction_flag`) | Explicitly migrate point-for-point (`np.array_equal`); **never** initialize to zero. | 
| **Edge of Flight Line (bit 7)** | Bit 7 of legacy return-information byte | Bit 7 of extended format flag byte (`edge_of_flight_line`) | Explicitly migrate point-for-point (`np.array_equal`); **never** initialize to zero. | 
| **Return Number & Number of Returns** | 3-bit fields (`0–7`) in bits 0–2 & 3–5 of legacy return byte | 4-bit fields (`0–15`) in extended return byte | Assert exact integer equality on `return_number` and `number_of_returns` across all points. | 
| **Scan-Angle Conversion** | 1-byte signed `scan_angle_rank` (`1°` steps, `[-90°, +90°]`) | 2-byte signed `scan_angle` (`0.006°` steps, `[-30,000, +30,000]`) | Assert `abs(out_deg - src_deg) <= 0.006°` (explicitly noting non-bit-exact `1 / 0.006` rounding). | 
| **GPS Time Policy** | Present in PDRF `1, 3, 4, 5`; **absent** in PDRF `0, 2` | Mandatory 8-byte `gps_time` | If present in source: assert bit-exact equality. If absent (`0/2`): assert `gps_time == 0.0` AND provenance flag `gps_time_synthesized = true`. | 
| **Scanner Channel** | Absent in PDRF `0–5` | 2-bit `scanner_channel` (`0–3`, bits 4–5 of extended flag byte) | Assert newly initialized `scanner_channel == 0` and document as newly initialized field. | 
| **Waveform Packet Data (PDRF `4/5 → 9/10`)** | Waveform Packet Descriptor VLRs (`ID 100–355`), point byte offsets/sizes/vectors, and waveform data (EVLR/external `.wdp`) | Same VLR descriptors + extended PDRF `9/10` waveform fields | Assert all Waveform Packet Descriptor VLRs, point waveform packet indices/offsets/return-point locations, and waveform payloads survive migration intact. | 
| **New Diagnostic Extra Bytes** | None | 7 CloudCompare-safe Extra Bytes (`float32` SF safe, ints `< 2^24`): `confidence`, `model_disagreement`, `asset_type`, `object_id`, `classification_source`, `hag_valid`, `anomaly_flag` | Assert valid LAS 1.4 Extra Bytes VLR (`ID 4`), exact dtypes, and CloudCompare scalar-field loadability. | 

## 15. Environment and Dependency Strategy

Full matrix in `ENVIRONMENT_COMPATIBILITY.md`. Use isolated Micromamba/Docker environments communicating via `float16`/NumPy sidecars indexed by original LAS ordinal: `env-geo-pdal` (CPU-only `conda-forge` PDAL/laspy/SciPy), `env-spt-v31` (pinned strictly to `SPT v3.1.0` `install.sh`, `CUDA 11.8/12.1`, `GCC 11`, prebuilt `pgeof`/`pycut-pursuit`/`pygrid-graph` wheels, `FRNN`, **skip `TorchSparse`**), and optional Gate-8 `env-gridnet-spt`. Always set `MPLBACKEND=Agg` in subprocesses.

## 16. GPU and Deployment Requirements

| Stage | Compute Target | Memory / Runtime Status | Execution Strategy | 
| ----- | ----- | ----- | ----- | 
| Ingest, Non-Destructive Anomaly Flags, SMRF/CSF, DTM/HAG, `hag_valid`, PCA | CPU (4–8 cores) | **\[Engineering Assumption\]:** Lightweight on `579k` pts; measure at Gate 3. | Cache DTM GeoTIFF, HAG, `hag_valid`, and PCA arrays keyed by input SHA-256. | 
| `SPT v3.1.0` (`spt-2_dales.ckpt`) | **1× NVIDIA T4 (16 GB)** or 11 GB+ GPU | **\[Verified Repo/Spec Fact\]:** Official `dales_11g.yaml` targets 11 GB GTX 1080 Ti; verify peak VRAM on `Sample PCD las.las` at Gate 4. | Whole-cloud or 100 m tiles with 15 m halo + exact original-index tracking. | 
| `SPT_GridNet-HD_baseline` (Gate 8) | **Unverified on T4 — Single-Tile Feasibility Experiment Required** | **\[Verified Repo/Spec Fact\]:** Official A40 48 GB / 256 GB RAM evaluation setup is **not** a proven minimum requirement; T4 VRAM is unverified. | Run **Gate 8A Single-Tile T4 Memory/Time Feasibility Experiment** (`50 m` and `100 m` tiles) before full-cloud use. | 
| Roof Refinement, Two-Pass Wire RANSAC, Pole Graph, Fusion, LAS Export | CPU (NumPy/SciPy) | **\[Engineering Assumption\]:** Deterministic CPU execution; benchmark at Gate 7. | Specialist failures degrade gracefully via sidecar isolation. | 

## 17. Validation Strategy

Detailed protocol in `VALIDATION_PLAN.md`:

* **No Premature Accuracy Claims:** Zero accuracy figures claimed on `Sample PCD las.las` until reference labels exist.

* **Pilot-First Annotation Protocol:** Annotate **1 representative pilot tile** (`100 m × 100 m`) in CloudCompare first to measure actual hours and rare-class coverage before scoping remaining tiles.

* **Leakage-Free Spatial Blocking:** Spatially disjoint Train / Validation / Test blocks separated by `>= 15–20 m` exclusion buffers ([Roberts et al., 2017](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1111%2Fecog.02881)).

* **Dual-Tier & Conversion Metrics:** Full-resolution point-level P/R/F1/IoU, macro-mIoU, confusion matrix, parent-vs-child ontology calibration (ECE), risk–coverage curves; object-level Ground Type I/II error, Building `>= 50%` overlap quality, separate Pole (`64` utility vs. light) and Tower (`15`) centroid P/R/F1, wire continuity + catenary fit RMSE; plus complete **Gate-3 `hag_valid` degenerate-triangulation tests** and **Gate-6 LAS 1.4 conversion tests**.

## 18. Risks and Unresolved Questions (Tracked as Explicit Acceptance Gates)

1. **Legal-Clearance Gate — DALES Dataset Commercial Licensing Inconsistency:** Must obtain written clarification from DALES rights holders before any commercial deployment of `spt-2_dales.ckpt`.

2. **Gate 0 / Gate 8A — Unverified Repo Constants & T4 Memory Profile:** Exact `dales.py` intensity clip, `v3.1.0` `install.sh` pins, `gridnet.yaml` exact config/softmax CLI, `Sample PCD las.las` source PDRF, and empirical `SPT_GridNet-HD_baseline` T4 VRAM/runtime.

3. **Gate 7 — Unvalidated Density Shift & Two-Pass Wire Bootstrapping Hypothesis:** Zero-shot sparse-ALS recall (`5×–78×` density gap) and end-to-end Pass-1/Pass-2 wire automation F1/RMSE remain unmeasured until Gate 7.

4. **Gate 1 & Gate 7 — `FRNN` CUDA Build Sensitivity & Sparse-ALS Pole Visibility Floor:** Mitigate `FRNN` via pinned `CUDA 11.8/12.1 + GCC 11`; document empirical minimum hit count for detectable poles at Gate 7.

## 19. Final Recommended Architecture

```
flowchart TD
    A["Input LAS/LAZ (579,034 pts, 10.28 pts/m², No NIR)"] --> B["Stage 1: Non-Destructive Ingest, Unit/PDRF Audit & Anomaly Flags (Zero Points Deleted)"]
    B --> C["Stage 2: Terrain Parent Evidence (PDAL SMRF Primary + CSF Cross-Check)"]
    C --> D["Cached DTM (GeoTIFF), HAG (hag_delaunay), Robust hag_valid Mask & Ground Agreement"]
    B --> E["Stage 3: General Aerial Backbone (SPT v3.1.0 spt-2_dales.ckpt — Parent Terrain/Support Evidence)"]
    B --> F["Stage 4: Deferred Electrical Specialist (SPT_GridNet-HD_baseline, Gate 8A T4 Test + Gate 8B Eval)"]
    D --> G["Stage 5A: Calibrated Building Refinement (PCA Planarity + Roof Planes + Overhang Filter)"]
    E --> G
    D --> H["Stage 5B: Two-Pass Support/Wire Bootstrapping Hypothesis (Pass 1 Supports/Spans -> Pass 2 3D Catenary RANSAC + Refinement)"]
    E --> H
    F --> H
    D --> I["Stage 5C: Child Support Classifier (Tower 15 vs Utility Pole 64/2 vs Light Pole 64/3)"]
    E --> I
    F --> I
    H --> I
    D --> J["Stage 6: Hierarchical Ontology Alignment -> Calibration -> Class-Aware Fusion, Road (11) & JSD Abstention (1)"]
    E --> J
    F --> J
    G --> J
    H --> J
    I --> J
    J --> K["Stage 7: Complete LAS 1.4 Export (Profile A Audited Conversion / Profile B Legacy + 7 Extra Bytes)"]
    H --> L["Optional External Vector Assets (3D Catenary GeoJSON/DXF — Zero Synthetic LAS Points)"]

```

## 20. Deferred vs. Technically Unsuitable Alternatives

* **Deferred from Initial Implementation:** `SPT_GridNet-HD_baseline` (Gate 8A/8B), `Point-SAM` (known-pylon dependency + `~0.67` F1 + `torkit3d`/`apex` build overhead), `EZ-SP` (`TorchSparse` overhead), `Pointcept PTv3` / `KPConv` / `KPConvX` / `PointNeXt` / `SparseUNet` (no official public DALES checkpoints).

* **Technically Unsuitable for Current Input / Requirements:** `Myria3D FRACTAL` & `Racine-Lidar-F` (hard NIR/NDVI/NDWI + missing electrical classes), `ImageVote` / `LateFusionMLP_GridNet-HD_baseline` (require oblique RGB imagery), `TriplClust` (sparse-ALS gap splitting), isotropic 3D pole cylinder RANSAC (under-constrained at `5–30` hits), official `RandLA-Net` (CC BY-NC-SA 4.0 + no aerial weights), destructive outlier deletion, and blind logit averaging.

## 21. Phased Implementation Plan

Detailed 10-gate plan + Commercial Legal-Clearance Gate in `IMPLEMENTATION_ROADMAP.md`:

* **Gate 0:** Repo & input header audit (`dales.py`, `install.sh`, `Sample PCD las.las` PDRF/units, Profile A/B selection).

* **Gates 1–6 (Vertical Slice on 1 Tile):** Isolated environments → MD5 checkpoint load → non-destructive ingest + robust `hag_valid` (incl. degenerate Delaunay triangulation detection) + official SPT preprocessing → real inference → exact `full_res_semantic_pred()` → complete LAS 1.4 conversion & preservation test suite.

* **Gate 7:** 1-tile pilot annotation → spatially disjoint reference tiles → calibration of geometric/RANSAC/SMRF ranges → empirical test of the Two-Pass Wire Bootstrapping Hypothesis.

* **Gate 8:** Gate 8A single-tile T4 VRAM/time test for `SPT_GridNet-HD_baseline` → Gate 8B sparse-ALS lift ablation (+ optional fine-tuning).

* **Gates 9–10 + Legal-Clearance Gate:** Hierarchical ontology-first fusion & JSD abstention → full `579,034`-point validation → Docker/CLI packaging → **written DALES commercial licensing clearance required prior to any commercial deployment**.

## 22. Final Recommendation — Explicit Answers to Key Architecture Questions

 1. **Which general aerial model should we use?** `SPT v3.1.0` (`spt/spt-2_dales.ckpt`), which achieves **`82.8% DALES validation mIoU reported by the official v3.1.0 checkpoint collection`**, supports no-NIR inputs, and provides exact full-resolution restoration—subject to the **Commercial Legal-Clearance Gate** for DALES training data rights.

 2. **Should we use the current official DALES SPT checkpoint?** Yes for research/internal prototyping (pinned strictly at `v3.1.0` with Gate-0 `dales.py` verification), while requiring written rights-holder clearance before commercial production deployment.

 3. **Is GridNet-HD SPT sufficiently compatible with our actual input?** Modality-compatible (no NIR; `gridnet.yaml` uses RGB, HSV, and geometry with intensity commented out), deferred to **Gate 8A/8B** pending a single-tile T4 memory/time test and sparse-ALS lift verification.

 4. **What is the best realistic wire detection strategy?** Test the **Two-Pass Support/Wire Bootstrapping Hypothesis** (Pass 1 tentative supports & plausible spans → Pass 2 conductor candidates, 3D Catenary RANSAC, support refinement, and abstention) at Gate 7, recognizing PowLiDFR's `87/101` metric was on ground-truth foreground with known pylons.

 5. **What is the best building detection strategy?** DALES SPT building evidence refined by locally calibrated `hag_valid`, PCA planarity, roof-plane region growing, and multi-return overhang filtering—no separate building neural model.

 6. **What is the best pole/tower strategy?** Treat DALES `Pole` strictly as **`Support structure` parent evidence**, then resolve child classes (**Transmission Tower `15`**, **Utility Pole `64/2`**, **Light Pole `64/3`**) using independent GridNet `pylon`, calibrated vertical/lattice geometry, road-corridor cues, and Pass-2 catenary attachments.

 7. **Should SMRF remain our primary ground filter?** Yes—as **`Terrain surface` parent evidence** (non-destructive anomaly flags, cross-checked by CSF, robust `hag_valid` mask covering degenerate Delaunay cases) with a separate downstream path to classify paved roads as **ASPRS Class 11**, without assuming last returns are always ground or judging the prior `89.5%` ground figure without reference labels.

 8. **Should the classifier use class-specific experts?** Yes—via the **Hierarchical Ontology-First Resolver** (`Terrain surface` and `Support structure` parents) aligning taxonomies *before* temperature calibration and JSD abstention (`Class 1`).

 9. **Will local fine-tuning be necessary?** Likely for sparse wires/poles given `5×–78×` density gaps, decided empirically at Gate 7 after a **1-tile pilot annotation** establishes actual labeling effort and baseline metrics.

10. **What GPU/runtime configuration offers the best balance?** Isolated Linux Micromamba/Docker environments (`env-geo-pdal` CPU + `env-spt-v31` on `CUDA 11.8/12.1 + GCC 11`) targeting a single T4 (16 GB), with `SPT_GridNet-HD_baseline` VRAM/runtime measured empirically at Gate 8A.

11. **What should be implemented first?** Gates 0–6 vertical slice on a single representative tile (non-destructive ingest, robust `hag_valid`, official `SPT v3.1.0` inference, exact restoration, and complete LAS 1.4 conversion tests).

12. **What should we avoid implementing?** Avoid NIR-dependent models (`Myria3D`/`Racine`), destructive outlier deletion, TriplClust, isotropic pole cylinder fitting, arbitrary splitting of coarse DALES parent classes, blind logit averaging, unverified hardcoded thresholds, synthetic LiDAR points, and commercial deployment without DALES rights clearance.