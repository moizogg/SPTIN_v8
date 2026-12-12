"""Standalone Colab T4 verification script for env-spt-v31."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

EXPECTED_SPT_COMMIT = "fe3787fd4415a2e3c04915e9bec0e2d24fc1f7a6"


def main() -> int:
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["PYTHONNOUSERSITE"] = "1"

    parser = argparse.ArgumentParser(description="Verify SPT v3.1 Colab GPU environment.")
    parser.add_argument(
        "--spt-repo",
        type=Path,
        default=Path("/content/superpoint_transformer"),
        help="Path to pinned superpoint_transformer checkout.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write verification JSON report.",
    )
    args = parser.parse_args()

    report: dict[str, object] = {
        "python_version": sys.version,
        "mplbackend": os.environ.get("MPLBACKEND"),
        "pythonnousersite": os.environ.get("PYTHONNOUSERSITE"),
        "checks": {},
        "passed": False,
    }
    checks: dict[str, object] = {}

    import torch

    checks["torch_version"] = torch.__version__
    checks["cuda_available"] = bool(torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; Colab GPU runtime is required.")

    checks["device_count"] = torch.cuda.device_count()
    checks["device_name"] = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    checks["total_vram_gb"] = round(props.total_memory / (1024**3), 2)

    # Real GPU tensor operation
    a = torch.randn((512, 512), device="cuda", dtype=torch.float32)
    b = torch.randn((512, 512), device="cuda", dtype=torch.float32)
    c = a @ b
    torch.cuda.synchronize()
    checks["gpu_matmul_finite"] = bool(torch.isfinite(c).all().item())
    checks["peak_vram_allocated_mb"] = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2)

    import frnn
    import hydra
    import laspy
    import pgeof
    import pycut_pursuit
    import grid_graph
    import torch_cluster
    import torch_geometric
    import torch_scatter

    checks["imports"] = {
        "torch_geometric": getattr(torch_geometric, "__version__", "ok"),
        "torch_scatter": getattr(torch_scatter, "__version__", "ok"),
        "torch_cluster": getattr(torch_cluster, "__version__", "ok"),
        "frnn": getattr(frnn, "__file__", "ok"),
        "pgeof": getattr(pgeof, "__file__", "ok"),
        "pycut_pursuit": getattr(pycut_pursuit, "__file__", "ok"),
        "grid_graph": getattr(grid_graph, "__file__", "ok"),
        "laspy": getattr(laspy, "__version__", "ok"),
        "hydra": getattr(hydra, "__version__", "ok"),
    }

    if not args.spt_repo.exists():
        raise FileNotFoundError(f"SPT repo not found at {args.spt_repo}")
    head_sha = subprocess.check_output(
        ["git", "-C", str(args.spt_repo), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    checks["spt_repo_commit"] = head_sha
    if head_sha != EXPECTED_SPT_COMMIT:
        raise RuntimeError(
            f"SPT repo commit mismatch: expected {EXPECTED_SPT_COMMIT}, got {head_sha}"
        )

    spt_str = str(args.spt_repo.resolve())
    if spt_str not in sys.path:
        sys.path.insert(0, spt_str)
    from src.data import Data  # noqa: F401
    from src.transforms import instantiate_transforms  # noqa: F401
    checks["spt_src_imports"] = True

    report["checks"] = checks
    report["passed"] = bool(checks["cuda_available"] and checks["gpu_matmul_finite"])

    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
