# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the project-template sequential decision analytics skill."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

_SKILL_DIR = (
    Path(__file__).parents[1]
    / "inventory_arena"
    / "project_template"
    / ".agents"
    / "skills"
    / "sequential-decision-analytics"
)


def test_graph_assets_regenerate_outside_skill_working_directory(tmp_path: Path) -> None:
    """Helper defaults resolve from the installed skill instead of the process cwd."""
    skill_dir = tmp_path / "installed" / "sequential-decision-analytics"
    scripts_dir = skill_dir / "scripts"
    corpus_dir = skill_dir / "references" / "sequential-decision-analytics"
    scripts_dir.mkdir(parents=True)
    corpus_dir.mkdir(parents=True)
    for script_name in ("compile_decision_graph.py", "render_decision_graph_html.py"):
        shutil.copy2(_SKILL_DIR / "scripts" / script_name, scripts_dir / script_name)
    (corpus_dir / "index.md").write_text(
        "# Sequential Decision Analytics\n\n## Summary\n\nA minimal test corpus.\n",
        encoding="utf-8",
    )

    for script_name in ("compile_decision_graph.py", "render_decision_graph_html.py"):
        result = subprocess.run(
            [sys.executable, str(scripts_dir / script_name)],
            cwd=tmp_path,
            capture_output=True,
            check=False,
            text=True,
        )
        assert result.returncode == 0, result.stderr

    references_dir = skill_dir / "references"
    assert (references_dir / "sequential-decision-analytics.graph.jsonl").is_file()
    assert (references_dir / "sequential-decision-analytics-html" / "index.html").is_file()
    assert (references_dir / "sequential-decision-analytics-html" / "graph.html").is_file()
