"""Phase 6 structural and AST validation for the Colab T4 production notebook."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "SPTinVisualizer_v8_Production.ipynb"
CELL_REPORT_PATH = REPO_ROOT / "CELL_TEST_REPORT.md"


@pytest.mark.integration
def test_notebook_schema_and_code_cells_parse() -> None:
    """Verify valid nbformat 4 JSON, clean AST syntax, and baseline/production separation."""
    assert NOTEBOOK_PATH.is_file()
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    assert len(cells) == 12

    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert len(code_cells) == 11

    for cell in code_cells:
        raw_src = "".join(cell["source"])
        cleaned_lines = [
            line
            for line in raw_src.splitlines()
            if not line.lstrip().startswith(("!", "%"))
        ]
        ast.parse("\n".join(cleaned_lines), filename=cell.get("id", "<cell>"))

    # Ensure baseline export cell exports V8_Baseline.las and does NOT mislabel it Production.las
    baseline_cell = next(c for c in cells if c.get("id") == "cell-10-baseline-export")
    baseline_src = "".join(baseline_cell["source"])
    assert "Sample_PCD_las_V8_Baseline.las" in baseline_src
    assert "Sample_PCD_las_V8_Production.las" not in baseline_src


@pytest.mark.integration
def test_cell_test_report_marks_gpu_cells_not_tested() -> None:
    """Verify CELL_TEST_REPORT.md exists and marks unexecuted Colab cells NOT TESTED."""
    assert CELL_REPORT_PATH.is_file()
    text = CELL_REPORT_PATH.read_text(encoding="utf-8")
    assert "NOT TESTED" in text
    assert "cell-09-dales-infer" in text
    assert "cell-10-baseline-export" in text
