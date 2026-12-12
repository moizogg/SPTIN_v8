"""Phase 1 tests: isolated env-geo-pdal imports, PDAL execution, config, hashing, cache, provenance."""

from __future__ import annotations

import json
import os
from pathlib import Path
import py_compile
import sys

import numpy as np
import pytest

from sptinvisualizer.config import PipelineConfig, config_hash, load_config, save_config
from sptinvisualizer.core import (
    CacheIntegrityError,
    RunProvenance,
    StageCache,
    build_clean_subprocess_env,
    md5_file,
    setup_logger,
    sha256_array,
    sha256_bytes,
    sha256_file,
    stage_cache_key,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.unit
def test_env_imports_and_mplbackend() -> None:
    """Verify isolated Python 3.11 env-geo-pdal packages and Agg matplotlib backend."""
    assert sys.version_info[:2] == (3, 11), f"Expected Python 3.11, got {sys.version}"
    os.environ["MPLBACKEND"] = "Agg"

    import laspy  # noqa: F401
    import matplotlib
    import pdal  # noqa: F401
    import rasterio  # noqa: F401
    import scipy  # noqa: F401
    import shapely  # noqa: F401
    import sklearn  # noqa: F401
    import yaml  # noqa: F401

    assert laspy.LazBackend.Lazrs.is_available(), "lazrs LAZ backend must be available"
    assert matplotlib.get_backend().lower() == "agg"


@pytest.mark.unit
def test_pdal_cpu_pipeline_executes() -> None:
    """Verify PDAL executes an in-memory pipeline cleanly."""
    import pdal

    pipeline_spec = json.dumps(
        {
            "pipeline": [
                {
                    "type": "readers.faux",
                    "mode": "uniform",
                    "bounds": "([0, 10], [0, 10], [0, 5])",
                    "count": 25,
                },
                {"type": "filters.stats"},
            ]
        }
    )
    pipe = pdal.Pipeline(pipeline_spec)
    count = pipe.execute()
    assert count == 25
    assert len(pipe.arrays) == 1
    assert len(pipe.arrays[0]) == 25


@pytest.mark.unit
def test_subprocess_env_overrides_colab_mplbackend() -> None:
    """Ensure Colab inline MPLBACKEND is overridden to Agg and PYTHONNOUSERSITE=1 is set."""
    noisy_env = {
        "PATH": os.environ.get("PATH", ""),
        "MPLBACKEND": "module://matplotlib_inline.backend_inline",
        "PYTHONNOUSERSITE": "0",
    }
    clean = build_clean_subprocess_env(noisy_env, extra={"CUSTOM_FLAG": "1"})
    assert clean["MPLBACKEND"] == "Agg"
    assert clean["PYTHONNOUSERSITE"] == "1"
    assert clean["CUSTOM_FLAG"] == "1"


@pytest.mark.unit
def test_config_load_default_and_canonical_hash(tmp_path: Path) -> None:
    """Verify default_v8.yaml loads, round-trips, and produces sensitive canonical hashes."""
    default_yaml = REPO_ROOT / "configs" / "default_v8.yaml"
    cfg = load_config(default_yaml)
    assert isinstance(cfg, PipelineConfig)
    assert cfg.export.profile == "A"
    assert cfg.models.enable_dales_spt is True
    assert cfg.models.enable_gridnet_spt is False

    h1 = config_hash(cfg)
    out_yaml = tmp_path / "roundtrip.yaml"
    save_config(cfg, out_yaml)
    cfg2 = load_config(out_yaml)
    assert config_hash(cfg2) == h1

    cfg2.geometry.catenary_delta_m = 0.65
    assert config_hash(cfg2) != h1


@pytest.mark.unit
def test_hashing_file_and_array(tmp_path: Path) -> None:
    """Verify file and array cryptographic hashes are deterministic and type-sensitive."""
    sample = tmp_path / "sample.bin"
    payload = b"SPTinVisualizer_v8"
    sample.write_bytes(payload)

    assert sha256_file(sample) == sha256_bytes(payload)
    assert len(md5_file(sample)) == 32

    arr_f32 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    arr_f64 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    arr_2d = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    assert sha256_array(arr_f32) == sha256_array(arr_f32.copy())
    assert sha256_array(arr_f32) != sha256_array(arr_f64)
    assert sha256_array(arr_f32) != sha256_array(arr_2d)

    k1 = stage_cache_key("abc", "hag", "cfg1")
    k2 = stage_cache_key("abc", "hag", "cfg2")
    assert len(k1) == 24 and k1 != k2


@pytest.mark.unit
def test_stage_cache_atomic_hit_miss_and_corruption(tmp_path: Path) -> None:
    """Verify StageCache detects misses, hits, config changes, and payload tampering."""
    cache = StageCache(tmp_path / "cache")
    key = stage_cache_key("input_hash", "ground", "cfg_hash")
    assert not cache.exists("ground", key)

    arrays = {
        "orig_idx": np.arange(10, dtype=np.int64),
        "hag": np.linspace(0.0, 5.0, 10, dtype=np.float32),
    }
    entry = cache.save_arrays("ground", key, arrays, metadata={"note": "unit"})
    assert cache.exists("ground", key)

    loaded, meta = cache.load_arrays("ground", key)
    assert meta["note"] == "unit"
    assert np.array_equal(loaded["orig_idx"], arrays["orig_idx"])
    assert np.array_equal(loaded["hag"], arrays["hag"])

    # Corrupt payload and ensure CacheIntegrityError is raised
    payload_file = entry / "arrays.npz"
    payload_file.write_bytes(b"corrupted")
    assert not cache.exists("ground", key)
    with pytest.raises(CacheIntegrityError):
        cache.load_arrays("ground", key)


@pytest.mark.unit
def test_provenance_and_logger(tmp_path: Path) -> None:
    """Verify RunProvenance serialization and JSONL logger creation."""
    logger = setup_logger("sptinvisualizer.test_phase1", log_dir=tmp_path / "logs")
    logger.info("Phase 1 logging check")
    jsonl = tmp_path / "logs" / "sptinvisualizer_test_phase1.jsonl"
    assert jsonl.is_file()
    line = json.loads(jsonl.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert line["message"] == "Phase 1 logging check"

    prov = RunProvenance(
        run_id="run-001",
        code_version="8.0.0.dev0",
        input_file_sha256="122e9126",
        config_sha256="abcdef",
    )
    prov.register_model(
        "spt_v31_dales",
        commit_sha="fe3787fd4415a2e3c04915e9bec0e2d24fc1f7a6",
        checkpoint_sha256="fb6555c5ba27423b67fe4359b470a741858e054d3d39538f8757f940780bd686",
        commercial_clearance_obtained=False,
        note="DALES commercial legal-clearance gate active",
    )
    out = prov.write_json(tmp_path / "prov.json")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["models"]["spt_v31_dales"]["commercial_clearance_obtained"] is False
    assert data["calibration_applied"] is False


@pytest.mark.unit
def test_colab_verify_script_compiles() -> None:
    """Static syntax compile check for Colab T4 verification script (runtime is NOT TESTED locally)."""
    script = REPO_ROOT / "environment" / "verify_spt_v31_colab.py"
    py_compile.compile(str(script), doraise=True)


@pytest.mark.gpu
def test_colab_gpu_runtime_smoke() -> None:
    """GPU smoke test; skipped locally as NOT TESTED until executed on live Colab T4."""
    try:
        import torch
    except ImportError:
        pytest.skip("NOT TESTED: torch not installed in local CPU env-geo-pdal")
    if not torch.cuda.is_available():
        pytest.skip("NOT TESTED: requires live Colab NVIDIA T4 GPU runtime")
    x = torch.randn((64, 64), device="cuda")
    assert torch.isfinite(x @ x).all()
