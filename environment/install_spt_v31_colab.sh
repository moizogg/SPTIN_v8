#!/usr/bin/env bash
# Idempotent Colab T4 GPU installer for SPTinVisualizer_v8 (env-spt-v31)
# Targets: Python 3.10, PyTorch 2.2.0, CUDA 12.1, GCC 11, SPT v3.1 (commit fe3787fd)
set -euo pipefail

export MPLBACKEND="Agg"
export PYTHONNOUSERSITE="1"
export TORCH_CUDA_ARCH_LIST="7.5"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MAMBA_ROOT="${MICROMAMBA_ROOT:-/content/micromamba}"
MAMBA_BIN="${MAMBA_ROOT}/bin/micromamba"
ENV_PREFIX="${SPT_ENV_PREFIX:-${MAMBA_ROOT}/envs/env-spt-v31}"
SPT_REPO_DIR="${SPT_REPO_DIR:-/content/superpoint_transformer}"
SPT_COMMIT="fe3787fd4415a2e3c04915e9bec0e2d24fc1f7a6"

echo "=== [1/6] Ensuring micromamba is installed at ${MAMBA_BIN} ==="
mkdir -p "${MAMBA_ROOT}/bin"
if [[ ! -x "${MAMBA_BIN}" ]]; then
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "${MAMBA_ROOT}/bin" --strip-components=1 bin/micromamba
fi
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT}"

echo "=== [2/6] Provisioning isolated Python 3.10 + GCC 11 + CUDA 12.1 env ==="
if [[ ! -d "${ENV_PREFIX}" ]]; then
    "${MAMBA_BIN}" create -y -p "${ENV_PREFIX}" \
        -c nvidia -c conda-forge --override-channels \
        python=3.10 \
        "gcc_linux-64=11.*" \
        "gxx_linux-64=11.*" \
        cuda-toolkit=12.1 \
        git ninja pip "setuptools<70" wheel
fi

export CC="${ENV_PREFIX}/bin/x86_64-conda-linux-gnu-gcc"
export CXX="${ENV_PREFIX}/bin/x86_64-conda-linux-gnu-g++"
export CUDAHOSTCXX="${CXX}"
export CUDA_HOME="${ENV_PREFIX}"
export PATH="${ENV_PREFIX}/bin:${PATH}"

echo "=== [3/6] Cloning & pinning drprojects/superpoint_transformer @ v3.1 (${SPT_COMMIT}) ==="
if [[ ! -d "${SPT_REPO_DIR}/.git" ]]; then
    git clone --branch v3.1 --single-branch https://github.com/drprojects/superpoint_transformer.git "${SPT_REPO_DIR}"
fi
git -C "${SPT_REPO_DIR}" fetch --all --tags
git -C "${SPT_REPO_DIR}" checkout "${SPT_COMMIT}"
ACTUAL_SHA="$(git -C "${SPT_REPO_DIR}" rev-parse HEAD)"
if [[ "${ACTUAL_SHA}" != "${SPT_COMMIT}" ]]; then
    echo "ERROR: Expected commit ${SPT_COMMIT}, got ${ACTUAL_SHA}" >&2
    exit 1
fi

echo "=== [4/6] Installing pinned PyTorch 2.2.0+cu121, PyG 2.3.0, and prebuilt SPT graph wheels ==="
"${MAMBA_BIN}" run -p "${ENV_PREFIX}" python -m pip install --no-cache-dir \
    torch==2.2.0 torchvision --index-url https://download.pytorch.org/whl/cu121
"${MAMBA_BIN}" run -p "${ENV_PREFIX}" python -m pip install --no-cache-dir torchmetrics==0.11.4
"${MAMBA_BIN}" run -p "${ENV_PREFIX}" python -m pip install --no-cache-dir \
    pyg_lib torch_scatter torch_cluster -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
"${MAMBA_BIN}" run -p "${ENV_PREFIX}" python -m pip install --no-cache-dir \
    torch_geometric==2.3.0 \
    pgeof==0.3.4 \
    pycut-pursuit==0.1.4 \
    pygrid-graph==0.0.4 \
    torch-graph-components==0.1.1 \
    torch-ransac3d \
    hydra-core hydra-colorlog pytorch-lightning pyrootutils \
    numba h5py plyfile colorhash "rich<=14.0" "laspy[lazrs]>=2.5" pyyaml scipy scikit-learn

echo "=== [5/6] Compiling FRNN for T4 (sm_75) with GCC 11 (TorchSparse intentionally skipped) ==="
FRNN_DIR="${SPT_REPO_DIR}/src/dependencies/FRNN"
if ! "${MAMBA_BIN}" run -p "${ENV_PREFIX}" python -c "import frnn" >/dev/null 2>&1; then
    if [[ ! -d "${FRNN_DIR}" ]]; then
        git clone --recursive https://github.com/lxxue/FRNN.git "${FRNN_DIR}"
    fi
    "${MAMBA_BIN}" run -p "${ENV_PREFIX}" python -m pip install --no-build-isolation --no-deps "${FRNN_DIR}/external/prefix_sum"
    "${MAMBA_BIN}" run -p "${ENV_PREFIX}" python -m pip install --no-build-isolation --no-deps "${FRNN_DIR}"
fi

echo "=== [6/6] Installing sptinvisualizer package (editable) & running verification ==="
if [[ -f "${REPO_ROOT}/pyproject.toml" ]]; then
    "${MAMBA_BIN}" run -p "${ENV_PREFIX}" python -m pip install --no-deps -e "${REPO_ROOT}"
fi

"${MAMBA_BIN}" run -p "${ENV_PREFIX}" python "${SCRIPT_DIR}/verify_spt_v31_colab.py" --spt-repo "${SPT_REPO_DIR}"
