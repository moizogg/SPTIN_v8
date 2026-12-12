"""Subprocess environment isolation helpers preventing Colab MPLBACKEND/site leakage."""

from __future__ import annotations

import os
from typing import Mapping


def build_clean_subprocess_env(
    base_env: Mapping[str, str] | None = None,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return a clean environment dict forcing MPLBACKEND=Agg and PYTHONNOUSERSITE=1."""
    env = dict(os.environ if base_env is None else base_env)
    if extra:
        env.update(extra)
    env["MPLBACKEND"] = "Agg"
    env["PYTHONNOUSERSITE"] = "1"
    return env
