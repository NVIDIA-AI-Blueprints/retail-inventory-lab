"""Tests for the repository-owned Vulture dead-code check."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

AGENT_ROOT = Path(__file__).resolve().parents[1]
WHITELIST = AGENT_ROOT / "vulture_whitelist.py"


def _run_vulture(*paths: Path) -> subprocess.CompletedProcess[str]:
    """Run Vulture through the active project Python interpreter."""
    return subprocess.run(
        [sys.executable, "-m", "vulture", *(str(path) for path in paths), "--min-confidence", "60"],
        cwd=AGENT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def test_vulture_reports_unused_private_function(tmp_path: Path) -> None:
    """The required confidence level catches an unused private function."""
    fixture = tmp_path / "dead_code.py"
    fixture.write_text("def _unused_private():\n    return 1\n", encoding="utf-8")

    result = _run_vulture(fixture)

    assert result.returncode == 3
    assert "unused function '_unused_private' (60% confidence" in result.stdout


def test_vulture_whitelist_accepts_framework_callback(tmp_path: Path) -> None:
    """The reviewed whitelist preserves a representative pytest callback."""
    fixture = tmp_path / "framework_callback.py"
    fixture.write_text("def pytest_sessionfinish(_session, _exitstatus):\n    pass\n", encoding="utf-8")

    result = _run_vulture(fixture, WHITELIST)

    assert result.returncode == 0, result.stdout + result.stderr


def test_vulture_project_baseline_is_clean() -> None:
    """The configured Inventory Agent source and test baseline remains clean."""
    result = subprocess.run(
        [sys.executable, "-m", "vulture"],
        cwd=AGENT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
