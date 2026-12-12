# Environment & Dependency Compatibility Matrix

**Project:** SPTinVisualizer (Clean-Slate Phase 1 Research)  
**Research Date:** December 12, 2026  
**Target Compute:** Linux (Ubuntu 22.04 recommended), 1× NVIDIA T4 (16 GB VRAM) or equivalent CUDA GPU, 16–32 GB CPU RAM.

---

## 1. Core Environment Philosophy: Isolation Over Monoliths

The previous project failed primarily because it attempted to install legacy/compiled point-cloud CUDA extensions (`torch_scatter`, `torch_geometric`, `FRNN`, `parallel-cut-pursuit`) directly onto a bleeding-edge default Colab runtime (**Python 3.13 + PyTorch 2.14.1 + CUDA 13.0**), encountering NVCC/GCC 12 incompatibilities, `pybind11` failures, removed `pkg_resources` in newer `setuptools`, and subprocess `MPLBACKEND` crashes.

The clean-slate architecture eliminates this class of failure through **strict environment isolation**:

1. **Never install bleeding-edge Python/PyTorch/CUDA** unless explicitly verified by the model's official release.
2. **Never combine incompatible neural frameworks in one Python environment.** Separate geospatial/CPU processing from GPU neural inference using lightweight, pinned Micromamba (or Docker) environments communicating via memory-mapped NumPy/Parquet sidecar files indexed by original LAS point ordinal (`0 .. 579,033`).
3. **Never compile optional CUDA extensions** that are not on the chosen inference path (specifically: skip `TorchSparse`, `torkit3d`, `apex`, and `MinkowskiEngine`).
4. **Control subprocess environment variables explicitly:** Always set `MPLBACKEND=Agg`, `PYTHONNOUSERSITE=1`, and pinned `CUDA_HOME` / `CC` / `CXX` in subprocess launchers.

---

## 2. Master Installation Compatibility Matrix

| Component / Environment | Python | PyTorch | CUDA Toolkit | GCC / G++ | Core Dependencies | Required CUDA Extensions | Wheel Availability | Install Complexity | Expected VRAM (`579k` pts) | Known Compatibility Risks & Mitigations |
|---|---|---|---|---|---|---|---|---|---|---|
| **`env-geo-pdal`** (Ingest, SMRF, CSF, DTM/HAG, PCA, Roofs, 3D Catenary RANSAC, Pole Graph, Fusion, LAS 1.4 Export) | `3.11` | None | None (CPU-only) | System default (no CUDA build) | `pdal`, `python-pdal`, `laspy[lazrs]`, `numpy`, `scipy`, `scikit-learn`, `shapely`, `rasterio` | **None** | **100% Conda-Forge / PyPI prebuilt** | **Low** (minutes; zero compilation) | `0 GB` VRAM (`< 4 GB` RAM) | Minimal risk. Pin `pdal` + `python-pdal` strictly from `conda-forge` to avoid GDAL/PROJ ABI conflicts. |
| **`env-spt-v31`** (Primary Backbone: `drprojects/superpoint_transformer` @ tag **`v3.1.0`**, `spt-2_dales.ckpt`) | Pin per `v3.1.0` `install.sh` (verify at Gate 0; typically `3.10` or `3.11`) | Pin per `v3.1.0` `install.sh` (CUDA 11.8/12.1 compatible) | **`11.8` or `12.1`** (officially tested) | **`GCC / G++ 11`** (avoids GCC 12 + CUDA 12.1 `pybind11` errors) | `torch`, `torch-geometric`, `torch-scatter`, `hydra-core`, `pytorch-lightning`, `pgeof`, `pycut-pursuit`, `pygrid-graph`, `torch-graph-components`, `laspy` | **`FRNN`** (compiled GPU KNN); **skip `TorchSparse`** | **`pgeof`, `pycut-pursuit`, `pygrid-graph` now ship as prebuilt wheels**; PyG/PyTorch wheels exist for CUDA 11.8/12.1; `FRNN` compiles from source | **Medium** (1 compiled extension: `FRNN`) | `< 6–8 GB` VRAM (`dales_11g.yaml` tested on 11 GB GTX 1080 Ti) | **Risk 1:** `FRNN` NVCC/GCC mismatch → pin `gcc=11` + `cuda=11.8/12.1`. **Risk 2:** `v3.0` vs `v3.1` checkpoint mismatch → lock tag `v3.1.0` + `md5sums.txt`. **Risk 3:** `setuptools` removing `pkg_resources` → pin `setuptools<70` if required by `v3.1.0`. |
| **`env-gridnet-spt`** (Gate 8 Optional Specialist: `heig-vd-geo/SPT_GridNet-HD_baseline`) | Pin per HF repo README / `install.sh` (verify at Gate 8; sibling GridNet baselines use `3.12` on Ubuntu 22.04) | Pin per HF repo (verify at Gate 8; sibling baselines use `2.7+cu126`, while SPT fork may pin older PyTorch) | Match HF repo pin (verify at Gate 8) | Match CUDA toolkit version | Forked `superpoint_transformer` deps + `laspy` | `FRNN` + fork's required SPT graph ops (verify at Gate 8) | Verify PyG/wheel alignment at Gate 8 | **Medium–High** (fork may lag upstream `v3.1.0` wheels) | `< 8–10 GB` VRAM via 50–100 m tiles (0.21M params; A40 48 GB only needed for 60M-pt UAV zones) | **Never merge into `env-spt-v31`** if PyTorch/SPT versions differ. Communicate strictly via `float16` softmax sidecar files. |
| **EZ-SP (`v3.1.0` Optional — Deferred)** | Same as `env-spt-v31` | Same as `env-spt-v31` | `11.8` or `12.1` | `GCC 11` | Same as `env-spt-v31` + `google-sparsehash` | `FRNN` + **`TorchSparse`** (`./install.sh with_torchsparse`) | `TorchSparse` requires source build | **High** | `< 4–6 GB` VRAM (`< 2 MB` model weights) | **Deferred:** Unnecessary build fragility for `579k` points where CPU Cut-Pursuit is already fast. |
| **Point-SAM (PowLiDFR Front-End — REJECTED)** | `>= 3.8` | `>= 2.1.0` | `11.8` / `12.1` | **`g++=9.3.0`** (author recommendation) | `timm`, `accelerate`, `torchvision` | **`torkit3d` + `apex`** (custom C++/CUDA builds) | No standard wheels for `torkit3d`/`apex` | **Very High** | `8–16 GB` VRAM (ViT-L) | **Rejected:** Fragile `g++=9.3.0` + `apex` build and requires known pylon coordinates. |

---

## 3. Mapping Previous Failure 1 Problems to Clean-Slate Solutions

| Previous Colab Failure | Root Cause | Clean-Slate Prevention |
|---|---|---|
| Python 3.13 + PyTorch 2.14.1 + CUDA 13.0 crashes | Inherited default rolling Colab image unsupported by PyG/SPT | Provision isolated Micromamba environment or pinned Docker image (`nvidia/cuda:12.1.1-devel-ubuntu22.04` or `11.8.0-devel-ubuntu22.04`). |
| `torch_scatter` / `torch_geometric` ABI mismatch | Installed PyG extensions from source against unaligned PyTorch/CUDA | Install `torch-scatter` / `torch-sparse` strictly from PyG's matching wheel index (`https://data.pyg.org/whl/torch-<VER>+<CUDA>.html`). |
| `parallel-cut-pursuit` / `grid-graph` build failures | Older SPT release required manual C++/Cython compilation | Upgrade to **`SPT v3.1.0`**, which officially distributes precompiled wheels (`pip install -U pgeof pycut-pursuit pygrid-graph`). |
| `FRNN` NVCC / GCC 12 `pybind11` compilation error | Host compiler GCC 12 incompatible with CUDA 12.1 NVCC | Install `gxx_linux-64=11.*` inside the Micromamba environment and export `CC`/`CXX`/`CUDAHOSTCXX` explicitly before building `FRNN`. |
| `pkg_resources` `ModuleNotFoundError` | Newer `setuptools` (>=70/81) deprecated/removed `pkg_resources` | Pin `setuptools` in the environment lockfile (`conda-lock` / `environment.yml`). |
| Matplotlib backend failure in subprocesses | Inherited Colab `MPLBACKEND=module://matplotlib_inline.backend_inline` | Unset or override `MPLBACKEND=Agg` in every CLI entry point and subprocess `env` dictionary. |

---

## 4. Gate-0 Pre-Installation Verification Checklist (Required Before Phase 2)

Before creating any virtual environment in Phase 2, execute these read-only repository checks:

1. **Checkout `drprojects/superpoint_transformer` at exact tag `v3.1.0`** and inspect `install.sh` verbatim to record exact `python`, `torch`, `torchvision`, `torch-geometric`, and `setuptools` pins.
2. **Verify `md5sums.txt`** on `huggingface.co/superpoint-transformer/checkpoints` for `spt/spt-2_dales.ckpt`.
3. **Skip `with_torchsparse`** during installation so only `FRNN` requires CUDA compilation.
4. **Defer `env-gridnet-spt`** until Gate 8; when reached, inspect `heig-vd-geo/SPT_GridNet-HD_baseline`'s README and `install.sh` verbatim to confirm whether it can share `env-spt-v31` or requires a separate isolated environment.
5. **Freeze lockfiles** (`micromamba env export --explicit` and `pip freeze`) and commit them to the new repository as Gate 1 exit criteria.
