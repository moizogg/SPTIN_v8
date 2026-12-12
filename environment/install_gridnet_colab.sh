#!/usr/bin/env bash
# Isolated Colab T4 GPU installer for Gate-8 optional SPT_GridNet-HD_baseline (env-gridnet-spt)
# NEVER merge into env-spt-v31 because GridNet-HD compiles legacy SPT graph deps from source.
set -euo pipefail

export MPLBACKEND="Agg"
export PYTHONNOUSERSITE="1"
export TORCH_CUDA_ARCH_LIST="7.5"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MAMBA_ROOT="${MICROMAMBA_ROOT:-/content/micromamba}"
MAMBA_BIN="${MAMBA_ROOT}/bin/micromamba"
ENV_PREFIX="${GRIDNET_ENV_PREFIX:-${MAMBA_ROOT}/envs/env-gridnet-spt}"
GRIDNET_REPO_DIR="${GRIDNET_REPO_DIR:-/content/SPT_GridNet-HD_baseline}"

echo "=== [1/5] Ensuring micromamba at ${MAMBA_BIN} ==="
mkdir -p "${MAMBA_ROOT}/bin"
if [[ ! -x "${MAMBA_BIN}" ]]; then
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "${MAMBA_ROOT}/bin" --strip-components=1 bin/micromamba
fi
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT}"

echo "=== [2/5] Provisioning isolated Python 3.10 + GCC 11 + CUDA 12.1 + libstdcxx-ng ==="
if [[ ! -d "${ENV_PREFIX}" ]]; then
    "${MAMBA_BIN}" create -y -p "${ENV_PREFIX}" \
        -c nvidia -c conda-forge --override-channels \
        python=3.10 \
        "gcc_linux-64=11.*" \
        "gxx_linux-64=11.*" \
        cuda-toolkit=12.1 \
        libstdcxx-ng \
        git ninja pip "setuptools<70" wheel
fi

export CC="${ENV_PREFIX}/bin/x86_64-conda-linux-gnu-gcc"
export CXX="${ENV_PREFIX}/bin/x86_64-conda-linux-gnu-g++"
export CUDAHOSTCXX="${CXX}"
export CUDA_HOME="${ENV_PREFIX}"
export PATH="${ENV_PREFIX}/bin:${PATH}"

echo "=== [3/5] Cloning heig-vd-geo/SPT_GridNet-HD_baseline ==="
if [[ ! -d "${GRIDNET_REPO_DIR}/.git" ]]; then
    git clone https://huggingface.co/heig-vd-geo/SPT_GridNet-HD_baseline "${GRIDNET_REPO_DIR}"
fi

echo "=== [4/5] Installing PyTorch 2.2.0+cu121, PyG 2.3.0, and GridNet dependencies ==="
"${MAMBA_BIN}" run -p "${ENV_PREFIX}" python -m pip install --no-cache-dir \
    torch==2.2.0 torchvision --index-url https://download.pytorch.org/whl/cu121
"${MAMBA_BIN}" run -p "${ENV_PREFIX}" python -m pip install --no-cache-dir torchmetrics==0.11.4
"${MAMBA_BIN}" run -p "${ENV_PREFIX}" python -m pip install --no-cache-dir \
    pyg_lib torch_scatter torch_cluster -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
"${MAMBA_BIN}" run -p "${ENV_PREFIX}" python -m pip install --no-cache-dir \
    torch_geometric==2.3.0 hydra-core hydra-colorlog pytorch-lightning pyrootutils \
    numba h5py plyfile colorhash "rich<=14.0" "laspy[lazrs]>=2.5" pyyaml scipy scikit-learn

echo "=== [5/5] Compiling FRNN, pgeof, parallel-cut-pursuit, and grid-graph from source ==="
FRNN_DIR="${GRIDNET_REPO_DIR}/src/dependencies/FRNN"
if ! "${MAMBA_BIN}" run -p "${ENV_PREFIX}" python -c "import frnn" >/dev/null 2>&1; then
    if [[ ! -d "${FRNN_DIR}" ]]; then
        git clone --recursive https://github.com/lxxue/FRNN.git "${FRNN_DIR}"
    fi
    "${MAMBA_BIN}" run -p "${ENV_PREFIX}" python -m pip install --no-build-isolation --no-deps "${FRNN_DIR}/external/prefix_sum"
    "${MAMBA_BIN}" run -p "${ENV_PREFIX}" python -m pip install --no-build-isolation --no-deps "${FRNN_DIR}"
fi

if ! "${MAMBA_BIN}" run -p "${ENV_PREFIX}" python -c "import pgeof" >/dev/null 2>&1; then
    "${MAMBA_BIN}" run -p "${ENV_PREFIX}" python -m pip install --no-cache-dir git+https://github.com/drprojects/point_geometric_features.git
fi

PCP_DIR="${GRIDNET_REPO_DIR}/src/dependencies/parallel_cut_pursuit"
GG_DIR="${GRIDNET_REPO_DIR}/src/dependencies/grid_graph"
if [[ ! -d "${PCP_DIR}" ]]; then
    git clone https://gitlab.com/1a7r0ch3/parallel-cut-pursuit.git "${PCP_DIR}"
fi
if [[ ! -d "${GG_DIR}" ]]; then
    git clone https://gitlab.com/1a7r0ch3/grid-graph.git "${GG_DIR}"
fi
(cd "${GRIDNET_REPO_DIR}" && "${MAMBA_BIN}" run -p "${ENV_PREFIX}" python scripts/setup_dependencies.py build_ext)

if [[ -f "${REPO_ROOT}/pyproject.toml" ]]; then
    "${MAMBA_BIN}" run -p "${ENV_PREFIX}" python -m pip install --no-deps -e "${REPO_ROOT}"
fi
echo "env-gridnet-spt installation complete. Run Gate 8A single-tile T4 test before full-cloud use."
