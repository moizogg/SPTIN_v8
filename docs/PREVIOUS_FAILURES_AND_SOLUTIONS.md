# Previous Engineering Failures and Clean-Slate Solutions

**Project:** SPTinVisualizer (Clean-Slate Phase 1 Research)  
**Research Date:** December 12, 2026  
**Purpose:** Forensic catalog of all ten engineering failures documented from the prior attempt, paired with concrete architectural preventions and automated early-detection gates for the new system.

---

## Failure 1 — Modern Colab Environment Incompatibility
- **What Happened:** Attempting to install SPT and PyTorch Geometric extensions onto the default rolling Colab stack (`Python 3.13`, `PyTorch 2.14.1`, `CUDA 13.0`) triggered cascading build failures across `torch_scatter`, `torch_geometric`, `FRNN`, NVCC/GCC 12 `pybind11` compilation, removed `pkg_resources` in newer `setuptools`, and subprocess crashes from inherited `MPLBACKEND=module://matplotlib_inline.backend_inline`.
- **Why It Happened:** Bleeding-edge Python/CUDA/compiler toolchains outpace prebuilt PyG wheels and custom CUDA extension compatibility. Mixing all models and geospatial libraries into one environment amplified dependency conflicts.
- **Engineering Lesson:** Always anchor environments to the official repository's tested release stack, isolate incompatible frameworks, prefer prebuilt wheels, and control subprocess environment variables explicitly.
- **Clean-Slate Solution:** Split into two small, pinned Micromamba/Docker environments: `env-geo-pdal` (CPU-only `conda-forge` PDAL/laspy/SciPy) and `env-spt-v31` (`CUDA 11.8/12.1`, `GCC 11`, pinned `v3.1.0` `install.sh` dependencies, precompiled `pgeof`/`pycut-pursuit`/`pygrid-graph` wheels, skipping optional `TorchSparse`). Force `MPLBACKEND=Agg` in all subprocess launchers.
- **Early Detection (Gate 1):** Automated environment smoke test verifying `torch.cuda.is_available()`, `torch_scatter`, `FRNN`, `pycut_pursuit`, `pgeof`, `pdal`, and headless `matplotlib` import before any pipeline code runs.

---

## Failure 2 — Incomplete SPT Preprocessing Caused Graph Construction Failure
- **What Happened:** Manually invoking subsets of SPT transforms (`KNN`, `PointFeatures`, `CutPursuitPartition`) without the complete official graph-construction sequence crashed with `AssertionError: Cannot compute partition, no edges in Data`.
- **Why It Happened:** SPT's hierarchical `NAG` (Nested Adjacency Graph) requires point-level adjacency edges (`AdjacencyGraph`) and exact transform ordering before `CutPursuitPartition` and `RadiusHorizontalGraph` can run.
- **Engineering Lesson:** Never reverse-engineer or partially reconstruct a neural architecture's preprocessing pipeline from isolated API examples.
- **Clean-Slate Solution:** Load and execute the official `SPT v3.1.0` Hydra `pre_transform` configuration (`GridSampling3D` → `GroundElevation` → `KNN` → `PointFeatures` → `AdjacencyGraph` → `CutPursuitPartition` → `SegmentFeatures` → `RadiusHorizontalGraph`) verbatim.
- **Early Detection (Gate 3):** Adapter unit test on a `10k`-point tile asserting non-empty `edge_index`, exact 6-channel `point_hf` dimensions, valid multi-level `NAG` hierarchy (`num_levels >= 2`), and zero isolated-node partition crashes.

---

## Failure 3 — Checkpoint and Repository Version Mismatch Risk
- **What Happened:** Older SPT code and preprocessing were mixed with newer checkpoint expectations. The official Hugging Face collection (`superpoint-transformer/checkpoints`) now explicitly warns that **`v3.1` checkpoints are incompatible with `v3.0` code and preprocessing**.
- **Why It Happened:** Code, Hydra configs, and checkpoint files were treated as loosely coupled artifacts rather than an atomic versioned bundle.
- **Engineering Lesson:** Code release, preprocessing config, and checkpoint weights form a single indivisible contract.
- **Clean-Slate Solution:** Maintain a formal **Checkpoint Compatibility Manifest** (JSON/YAML) per model pinning exact repository URL, Git tag/commit SHA (`v3.1.0`), checkpoint URL, `md5sums.txt` digest, Hydra config path, input channel order, and class taxonomy. Refuse to run inference if the SHA/MD5 check fails.
- **Early Detection (Gate 2):** Automated pre-inference manifest verifier that checks Git tag/commit and verifies checkpoint MD5 hash before loading weights into `strict=True` `state_dict` validation.

---

## Failure 4 — Incorrect or Guessed Intensity Normalization
- **What Happened:** An arbitrary intensity clipping maximum of `5,000` was used for DALES, whereas prior loader inspection suggested clipping/dividing by `60,000`—materially distorting inputs for `Sample PCD las.las` (`p99 ≈ 20,303`).
- **Why It Happened:** Intensity scaling was assumed instead of verified directly against the checkpoint's training-time dataset loader.
- **Engineering Lesson:** Radiometric normalization constants are model-specific hyperparameters, not guesses; raw LAS intensity must never be overwritten.
- **Clean-Slate Solution:** Inspect `src/datasets/dales.py` (at tag `v3.1.0`) and `SPT_GridNet-HD_baseline` configs verbatim at Gate 0/8, record exact clipping/divisor constants in the Checkpoint Manifest, keep normalized intensity strictly as an internal transient feature, and preserve raw 16-bit LAS intensity bit-for-bit.
- **Early Detection (Gate 0 & Gate 3):** Assert normalized internal intensity falls strictly inside `[0.0, 1.0]` with logged quantile diagnostics (`p01, p50, p99`) and assert output LAS intensity equals input LAS intensity (`np.array_equal`).

---

## Failure 5 — Full-Resolution Prediction Restoration
- **What Happened:** Mapping voxelized/superpoint predictions back to all `579,034` original LAS points risked approximate nearest-neighbor label bleed along roof edges, thin wires, and poles.
- **Why It Happened:** Downsampled inference outputs were treated as a simple post-processing interpolation step rather than an exact index-tracking contract.
- **Engineering Lesson:** Always use the architecture's native inverse mapping (`SaveNodeIndex` / `sub` hierarchy) and track exact original LAS indices across any spatial tiling.
- **Clean-Slate Solution:** Use official `SemanticSegmentationOutput.full_res_semantic_pred()` (`load_full_res_idx=True`) in both `SPT v3.1.0` and `SPT_GridNet-HD_baseline`. For halo-tiled inference, assign every point its original 0-based LAS ordinal (`orig_idx`), discard halo duplicates outside each tile's core bounding box, and scatter predictions into a pre-allocated `[579,034]` array.
- **Early Detection (Gate 5 & Gate 6):** Assert `len(pred) == 579_034`, zero unassigned sentinel values (`-1`), exact `orig_idx` bijection (`0 .. N-1`), and bit-exact `X/Y/Z` preservation in the reopened output LAS.

---

## Failure 6 — NIR-Dependent Models Considered for No-NIR Data
- **What Happened:** High-performing IGN LiDAR HD models (Myria3D FRACTAL, Racine-Lidar-F) were evaluated despite `Sample PCD las.las` lacking Near-Infrared (NIR).
- **Why It Happened:** Benchmark mIoU was evaluated before enforcing a hard input-modality compatibility gate.
- **Engineering Lesson:** Zero-filling missing NIR, NDVI, or NDWI channels corrupts feature distributions and invalidates pretrained weights.
- **Clean-Slate Solution:** Enforce a formal **Model Capability Gate** declaring every model as `Compatible`, `Compatible with Verified Missing-Channel Support`, `Requires Retraining`, `Research-Only`, or `INCOMPATIBLE`. Both Myria3D FRACTAL (`NIR + NDVI`) and Racine-Lidar-F (`nir_norm + ndvi + ndwi`, 3 of 10 channels) are locked out as `INCOMPATIBLE`.
- **Early Detection (Gate 0):** Schema-level channel checker comparing `input_las_dimensions` against `manifest.required_channels` prior to model download or execution.

---

## Failure 7 — Density and Domain Mismatch Underestimated
- **What Happened:** Models trained on dense ALS (`DALES ~50 pts/m²`, `~5×` denser) and ultra-dense UAV scans (`GridNet-HD 200–800 pts/m²`, `20×–78×` denser) were expected to transfer directly to `10.28 pts/m²` sparse ALS without adjustment.
- **Why It Happened:** Benchmark IoU scores were treated as domain-invariant metrics.
- **Engineering Lesson:** Density drops expand fixed-$k$ neighborhoods, blur local PCA descriptors, and cause Cut-Pursuit superpoints to merge thin conductors and poles into background canopy.
- **Clean-Slate Solution:** Document exact training-to-target density ratios in `MODEL_COMPARISON.csv`, pair neural priors with sparse-ALS-native geometry (3D Catenary RANSAC tested down to `8.7 pts/m²`, anisotropic vertical slicing), gate `GridNet-HD` behind real sparse-ALS validation, and plan for offline density-downsampling augmentation (`6–15 pts/m²`) during fine-tuning.
- **Early Detection (Gate 7 & Gate 8):** Stratify validation metrics specifically on thin/sparse classes (`powerlines`, `poles`, `towers`) and inspect superpoint purity on labeled sparse tiles.

---

## Failure 8 — Geometry-Only Ground Results Treated Too Confidently
- **What Happened:** Prior SMRF (`515,536` pts), CSF (`530,567` pts), and consensus (`518,418` pts) labeled `~89.5%` of the entire cloud as ground without manual ground-truth verification.
- **Why It Happened:** Agreement between two unvalidated parameter sets was mistaken for ground truth; loose vertical thresholds (`0.5 m`, `scalar 1.25`) or unfiltered low outliers can easily absorb low vegetation or wide roofs.
- **Engineering Lesson:** An unusually high ground percentage is an anomaly to audit, never proof of correctness; early geometric labels must not permanently lock points before neural and validation checks.
- **Clean-Slate Solution:** Run mandatory outlier removal (`filters.elm` + `filters.outlier`) before SMRF (`threshold: 0.30–0.40 m`, `window: 24–36 m`) and CSF (`threshold: 0.35 m`, `smooth: true`), compute per-point `ground_agreement`, audit DTM elevation residuals (`|Z_SMRF - Z_CSF| > 0.35 m`) and multi-return ground anomalies (`ReturnNumber < NumberOfReturns`), and route disagreed points to the unified fusion resolver.
- **Early Detection (Gate 7):** Automated sanity checks on ground fraction, multi-return ground count, SMRF-vs-CSF DTM residual maps, and Sithole & Vosselman Type I/II error metrics on manually annotated reference tiles.

---

## Failure 9 — Model Tournament Created Unnecessary Complexity
- **What Happened:** Building multiple independent model adapters and exporting competing classified LAS files inflated code complexity without improving final classification quality.
- **Why It Happened:** Parallel evaluation was conflated with production architecture.
- **Engineering Lesson:** Production pipelines should run the smallest justified set of complementary experts routed through one unified resolver to produce one authoritative LAS output.
- **Clean-Slate Solution:** Standardize on **one** general aerial backbone (`SPT v3.1.0` DALES), **at most one** gated electrical specialist (`SPT_GridNet-HD_baseline`, added at Gate 8 only if validated), and lightweight deterministic geometry/catenary modules fused via a **Class-Aware Expert Routing Matrix** into a single ASPRS LAS 1.4 deliverable.
- **Early Detection (Gate 8):** Strict ablation gate—any additional model must demonstrate statistically meaningful validation lift on target classes to justify its operational cost.

---

## Failure 10 — Building a Complete System Before Validating One Complete Inference Path
- **What Happened:** Broad pipeline abstractions and multi-model wrappers were built while core full-resolution neural inference still failed end-to-end.
- **Why It Happened:** Bottom-up infrastructure coding preceded a verified vertical slice.
- **Engineering Lesson:** Prove one complete end-to-end path—load LAS → official preprocessing → real checkpoint forward pass → exact full-resolution restoration → verified LAS 1.4 export—on a small tile before writing any secondary module.
- **Clean-Slate Solution:** Enforce the 10-Gate Roadmap (`IMPLEMENTATION_ROADMAP.md`), prohibiting Gate 7–10 work (specialists, fusion, packaging) until Gates 0–6 pass cleanly on a real representative tile of `Sample PCD las.las`.
- **Early Detection (Gates 1–6):** Hard CI/manual sign-off checklist after each vertical-slice gate; zero progression on partial/mocked passes.
