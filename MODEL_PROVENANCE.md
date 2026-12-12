# SPTinVisualizer_v8 — Model & Checkpoint Provenance

This register documents exact verified upstream provenance, preprocessing contracts, licensing status, and restoration mechanisms for all evaluated models.

---

## 1. Selected Primary General Aerial Backbone — `SPT v3.1` (`spt/spt-2_dales.ckpt`)

- **Official Repository:** `https://github.com/drprojects/superpoint_transformer`
- **Release / Branch:** Branch `v3.1` *(note: Git tags stop at `v3.0.0`; `v3.1` is maintained on branch `v3.1`)*
- **Verified Commit SHA:** `fe3787fd4415a2e3c04915e9bec0e2d24fc1f7a6`
- **Checkpoint Hub:** `https://huggingface.co/superpoint-transformer/checkpoints`
- **Checkpoint URL:** `https://huggingface.co/superpoint-transformer/checkpoints/resolve/main/spt/spt-2_dales.ckpt`
- **Checkpoint Size:** `1,986,906` bytes (`~212k` parameters)
- **Verified MD5 (`spt/md5sums.txt`):** `0619419a9a25d5517c33bec55cd004e5`
- **Verified SHA-256 (HF LFS oid):** `fb6555c5ba27423b67fe4359b470a741858e054d3d39538f8757f940780bd686`
- **Verified Environment Pins (`install.sh` on `v3.1`):** `TORCH=2.2.0`, `CUDA_SUPPORTED=(11.8, 12.1)`, `torch_geometric==2.3.0`, `torchmetrics==0.11.4`, prebuilt wheels `pgeof`, `pycut-pursuit`, `pygrid-graph`, `torch-graph-components`, `torch-ransac3d`, `"rich<=14.0"`, compiled CUDA extension `FRNN`, optional `TorchSparse` skipped.
- **Configuration (`configs/datamodule/semantic/dales.yaml` + `configs/experiment/semantic/dales_11g.yaml`):**
  - `partition_hf`: `['linearity', 'planarity', 'scattering', 'elevation']`
  - `point_hf`: `['intensity', 'linearity', 'planarity', 'scattering', 'verticality', 'elevation']` (6 channels; **NO NIR, NO RGB, NO return numbers**)
  - `voxel`: `0.1`, `knn`: `25`, `knn_r`: `10`, `pcp_regularization`: `[0.1, 0.2, 0.3]`, `pcp_cutoff`: `[10, 30, 100]`
- **Exact Intensity Normalization (`src/datasets/dales.py`):**
  - `torch.tensor(intensity, dtype=torch.float).clip(min=0, max=60000) / 60000`
  - Strictly internal transient feature; raw 16-bit LAS intensity is never mutated.
- **Exact Class Taxonomy (`src/datasets/dales_config.py`, `DALES_NUM_CLASSES = 8`):**
  - `0: Ground` (mapped to parent `Terrain surface` — merges grass, bare earth, and paved roads)
  - `1: Vegetation`
  - `2: Cars`
  - `3: Trucks`
  - `4: Power lines`
  - `5: Fences`
  - `6: Poles` (mapped to parent `Support structure` — merges utility poles, light poles, and transmission towers)
  - `7: Buildings`
  - (`8: Unknown`)
- **Inference & Full-Resolution Restoration:**
  - Halo-tiled inference (`100 m` tiles, `15 m` halo) or whole-cloud on T4 16 GB.
  - Official `SemanticSegmentationOutput.full_res_semantic_pred()` with `datamodule.load_full_res_idx=True`, scattered into `[N, 8]` `float16` array by core-bbox `orig_idx`.
- **License & Commercial Legal-Clearance Gate:**
  - Source code (`drprojects/superpoint_transformer`): **MIT License**.
  - Checkpoint (`spt/spt-2_dales.ckpt`): **MIT License** on Hugging Face.
  - **Upstream Training Dataset (`DALES`, University of Dayton):** Unresolved license inconsistency — download page cites Creative Commons 3.0 / links CC BY 3.0 while separately stating the annotated dataset may not be used commercially without contacting the authors. **Research/internal evaluation is permitted under project assumptions; commercial deployment is strictly blocked until written rights-holder clearance is obtained.**

---

## 2. Conditional Gated Electrical Specialist (Gate 8A/8B) — `SPT_GridNet-HD_baseline`

- **Official Repository:** `https://huggingface.co/heig-vd-geo/SPT_GridNet-HD_baseline`
- **Checkpoint URL:** `https://huggingface.co/heig-vd-geo/SPT_GridNet-HD_baseline/resolve/main/epoch_249.ckpt`
- **Checkpoint Size:** `2,869,460` bytes
- **Verified SHA-256 (HF LFS oid):** `1e35cff1e9e39f5bef36258d959bf801b5e1a13f6fa6e9e2adb3665617bc98dc`
- **License:** MIT License (model fork); `heig-vd-geo/GridNet-HD` dataset is CC-BY-4.0 (`arXiv:2601.13052`, UAV `200–800 pts/m²`).
- **Build & Isolation Note (`install.sh`):** Forked prior to SPT v3.1 prebuilt wheels; `install.sh` compiles `FRNN`, `point_geometric_features`, `parallel-cut-pursuit`, and `grid-graph` from source (`TORCH=2.2.0`, `CUDA 11.8/12.1`, `PYTHON=3.8`). Must run in isolated `env-gridnet-spt` (never merged into `env-spt-v31`).
- **Configuration (`configs/datamodule/semantic/gridnet.yaml`):**
  - `partition_hf`: `['rgb', 'hsv', 'linearity', 'planarity', 'scattering', 'verticality', 'elevation']`
  - `point_hf`: `['rgb', 'hsv', 'linearity', 'planarity', 'scattering', 'verticality', 'elevation']` (`# - 'intensity'` is commented out; return numbers and scan angle are NOT verified inputs)
  - `voxel`: `0.1`, `knn`: `25`, `load_full_res_idx: True`
- **Exact Feature Normalization (`src/datasets/gridnet.py`):**
  - `rgb`: `uint16 / 65535` → `to_float_rgb()` (`float32` in `[0, 1]`); `hsv` derived from `rgb`.
- **Exact 11-Class Taxonomy (`src/datasets/gridnet_config.py`, `GRIDNET_NUM_CLASSES = 11`):**
  - `0: Pylone`, `1: Conductor cable`, `2: Structural cable`, `3: Insulator`, `4: High vegetation`, `5: Low vegetation`, `6: Herbaceous vegetation`, `7: Rock, gravel, soil`, `8: Impervious soil (Road)`, `9: Water`, `10: Building` (`11: Unassigned-Unlabeled`).
- **Inference & Restoration:** Official `inference.py` + `full_res_semantic_pred()` (`load_full_res_idx=True`) exporting `float16` softmax logits. **Gated behind Gate 8A (single-tile T4 VRAM/time test) and Gate 8B (sparse-ALS lift evaluation).**

---

## 3. Deferred & Rejected Models (Summary)

| Model | Status | Root Cause |
|---|---|---|
| **`EZ-SP` (`v3.1`)** | Deferred | Requires `TorchSparse` + `google-sparsehash` source build; slightly lower DALES val mIoU (`81.6%` vs `82.8%`); same DALES commercial gate. |
| **`Point-SAM` (`zyc00/point-sam`)** | Deferred | Requires known pylon coordinates (`PowLiDFR`), `~0.67` F1, and brittle `torkit3d`/`apex` (`g++=9.3.0`) builds. |
| **`Pointcept PTv3`, `KPConv`, `PointNeXt`, `SparseUNet`** | Deferred | Lack official high-accuracy public DALES aerial checkpoints. |
| **`PTv3_GridNet-HD_baseline`** | Rejected | `46.2M` params (`220×` larger than SPT), lower conductor/structural cable IoU than `SPT_GridNet-HD`. |
| **`Myria3D FRACTAL` & `Racine-Lidar-F`** | **Technically Unsuitable** | Hard NIR + NDVI (+ NDWI) dependencies; zero-filling absent NIR invalidates weights; missing electrical classes. |
| **`ImageVote` / `LateFusionMLP_GridNet-HD`** | **Technically Unsuitable** | Require oblique `1.5 cm`-GSD RGB imagery absent in standalone `.las`. |
| **`RandLA-Net` (Official)** | **Technically Unsuitable** | `CC BY-NC-SA 4.0` non-commercial license, legacy TF, no aerial checkpoint. |
