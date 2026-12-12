# Objective Validation, Annotation & Benchmarking Plan (Final Sign-Off Edition — Revision 3)

**Project:** SPTinVisualizer (Clean-Slate Phase 1 Research)  
**Research Date:** December 12, 2026  
**Baseline Rule:** Because `Sample PCD las.las` (`579,034` points, `10.28 pts/m²`) currently has **no complete manually labeled ground truth**, no accuracy figure is claimed in Phase 1. All heuristic calibration, Two-Pass Wire Bootstrapping evaluation, and specialist gating are governed by this protocol.

---

## 1. Pilot-First CloudCompare Reference Annotation Strategy

### 1.1 Step 7A: 1-Tile Pilot Annotation (Measure Before Scoping)
Do **not** assume unverified total annotation hours upfront. First annotate **1 representative pilot tile** (`100 m × 100 m`, `~100k` points) in CloudCompare covering buildings, overhanging trees, road/terrain transitions, overhead conductors, and support structures:
- Measure exact wall-clock annotation time and QA pass time.
- Count actual reference points and object instances per class (especially rare conductors, utility poles, light poles, and transmission towers).
- Use the measured pilot velocity and rare-class density to scope the remaining **2–4 spatially disjoint tiles** (`80 m × 80 m` to `100 m × 100 m`) so all target morphologies (flat/sloped roofs, fences, ground/low-veg boundaries, roads, conductors, utility poles, light poles, towers) have adequate test support.

### 1.2 Mandatory Labeling Rules
- **Terrain Surface Children:** Label natural bare earth as **ASPRS `Class 2`** and paved road decks as **ASPRS `Class 11`** so SMRF terrain evidence and road separation can be evaluated independently.
- **Support Structure Children:** Label transmission towers as **ASPRS `Class 15`** (`asset_type=1`), utility/distribution poles as **ASPRS `Class 64`** (`asset_type=2`), and light poles as **ASPRS `Class 64`** (`asset_type=3`).
- **Vegetation Stratification:** Assign `Class 3 / 4 / 5` only where `hag_valid > 0` confirms valid ground support.
- **Ambiguous Points:** Label genuinely unresolvable points as `Class 1` (`Unclassified`).

---

## 2. Leakage-Free Spatial Train / Validation / Test Splitting

- Enforce **strict spatially disjoint Train / Validation / Test blocks** separated by a **`>= 15–20 m` exclusion buffer** exceeding the maximum superpoint/receptive-field radius ([Roberts et al., *Ecography*, 2017](https://doi.org/10.1111/ecog.02881)).
- Reserve the Validation block exclusively for calibrating initial experimental ranges (SMRF/CSF, `hag_valid` distance bound, roof refinement, Two-Pass Wire RANSAC, pole/tower rules), fitting per-expert temperature scaling ($T_m$), and selecting abstention thresholds.
- Lock the Held-Out Test block for final untouched reporting.

---

## 3. Dual-Tier Evaluation Metrics & LAS Conversion Audit

### 3.1 Point-Level & Ontology-Aligned Metrics (Original Full Resolution)
- **Per-Class Precision, Recall, F1, IoU**, **Macro-mIoU**, and **Macro-F1** across all present ASPRS classes (`2, 3, 4, 5, 6, 9, 11, 13, 14, 15, 16, 64`), evaluated separately at both **parent level** (`Terrain surface`, `Support structure`) and **child level** (`Ground 2` vs. `Road 11`; `Tower 15` vs. `Utility pole 64/2` vs. `Light pole 64/3`).
- **Confusion Matrices:** Explicitly audit Building vs. High Veg, Ground (`2`) vs. Road (`11`) vs. Low Veg (`3`), Utility Pole (`64/2`) vs. Light Pole (`64/3`) vs. Tree Trunk (`5`), Tower (`15`) vs. Utility Pole (`64/2`), and Conductor (`14`) vs. Fence/Noise.
- **Calibration & Abstention:** Expected Calibration Error (ECE) before vs. after temperature scaling on the aligned ontology ([Guo et al., 2017](https://arxiv.org/abs/1706.04599)), plus risk–coverage curves verifying that JSD/confidence abstention (`Class 1`) strictly improves retained-point accuracy.

### 3.2 Object-Level, Two-Pass Wire & `hag_valid` Metrics

| Target Domain | Metric | Operational Definition & Reference Basis |
|---|---|---|
| **Ground (`2`) & Road (`11`)** | **Type I (Omission), Type II (Commission), Total Error, DTM RMSE (m), Road F1/IoU** | [Sithole & Vosselman (2004)](https://doi.org/10.1016/j.isprsjprs.2004.05.004); objectively evaluates actual terrain fraction (replacing any assumption about the prior `89.5%` figure). |
| **`hag_valid` Mask** | **Coverage Breakdown (`0=unknown`, `1=triangulated`, `2=nearest-fallback`)** | Verify zero downstream height rules fire on `hag_valid == 0` (`unknown`) or outside-bbox `0`-assigned points. |
| **Buildings (`6`)** | **Object Completeness, Correctness, Quality (IoU)** | [Rutzinger et al. (2009)](https://doi.org/10.1109/JSTARS.2009.2012488) at `>= 50%` overlap, stratified by area (`< 50 m²` vs. `>= 50 m²`), plus roof-overhang FP rate. |
| **Two-Pass Wire Bootstrapping (`13`, `14`)** | **Pass-1 Support Recall & Span Precision; Pass-2 End-to-End 1-to-1 / Split / Merge / Missed Wire Counts, Continuity (%), 3D Catenary Fit RMSE (cm), Abstention Rate** | Explicitly benchmarks **end-to-end automatic classification** (distinct from PowLiDFR's ground-truth-foreground `87/101` metric) and tests sensitivity to Pass-1 false span pairs. |
| **Support Structures (`15`, `64/2`, `64/3`)** | **Object P, R, F1 & Centroid Error (m) per Child Class** | Evaluated separately for Towers (`15`, `2.5 m` radius), Utility Poles (`64/2`, `1.0 m`), and Light Poles (`64/3`, `1.0 m`); log empirical minimum hit count of detected vs. missed poles. |

### 3.3 Mandatory Gate-6 LAS 1.4 Conversion & Preservation Test Suite
Every exported LAS file must pass automated assertions separating preserved source fields from transformed/initialized fields:
1. **Bit-Exact Preserved Source Fields (`np.array_equal`):** Point count (`579,034`), point order, `int32 X/Y/Z`, header scales/offsets, `intensity`, `RGB`, `point_source_id`, `user_data`, CRS VLRs, and existing source Extra Bytes.
2. **Explicit Legacy-to-LAS-1.4 Conversion Tests (Profile A):**
   - Legacy classification bits `0–4` unpack losslessly prior to relabeling.
   - Legacy **synthetic (bit 5)**, **key-point (bit 6)**, and **withheld (bit 7)** flags migrate 1-to-1 into extended `classification_flags`.
   - Legacy Class `12` migrates to `classification_flags` **overlap (bit 3)** without emitting Reserved Class `12`.
   - `return_number` and `number_of_returns` migrate losslessly from 3-bit to 4-bit fields.
   - `scan_angle_rank` (`1°`) → `scan_angle` (`0.006°`) verified within `±0.006°` tolerance (documented non-bit-exact scaling).
   - `gps_time` bit-exact when present in source; `0.0` + `gps_time_synthesized = true` provenance when absent in PDRF `0/2`.
   - `scanner_channel` initialized to `0` and logged as newly initialized.
   - PDRF `4/5 → 9/10` Waveform Packet Descriptor VLRs, point waveform packet references/offsets, and waveform payloads preserved intact.
   - All 7 new Extra Bytes (`confidence`, `model_disagreement`, `asset_type`, `object_id`, `classification_source`, `hag_valid`, `anomaly_flag`) verified as CloudCompare-safe (`float32` / integers `< 2^24`).

---

## 4. Visual QA Complement (CloudCompare Protocol)

Filter exported Extra Bytes scalar fields in CloudCompare after quantitative scoring:
1. `hag_valid == 0` — inspect boundary/void zones where HAG was marked `unknown`.
2. `model_disagreement > 0.30` and `classification_source == 7` (`Class 1`) — audit high-conflict boundaries and abstained support/span associations.
3. `object_id` and `asset_type` — visually inspect building footprints, wire span continuity, and separation of Towers (`15`), Utility Poles (`64/2`), and Light Poles (`64/3`).
