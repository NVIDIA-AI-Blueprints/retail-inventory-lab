"""Fail on live NAT/OpenCode runtime references outside explicit legacy surfaces."""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

LEGACY_TOKENS = (
    "NAT",
    "OpenCode",
    "nat_",
    "opencode",
    "nvidia-nat",
    "nat-workflow",
    "NatTraceRecord",
    "OpenCodeRunRecord",
)

LEGACY_PATTERNS = (("nat", re.compile(r"(?<![A-Za-z0-9])nat(?![A-Za-z0-9])")),)

SCAN_ROOTS = (
    "pyproject.toml",
    "uv.lock",
    "configs",
    "src",
    "scripts",
    "tests",
    "README.md",
    "docs",
    "implementation-notes.html",
    "PLAN.md",
)

ALLOWED_PREFIXES = ("docs/",)

ALLOWED_PATHS = {
    "README.md",
    "implementation-notes.html",
    "PLAN.md",
    "scripts/check_discovery_docs.py",
    "scripts/check_legacy_agent_runtime_refs.py",
    "src/inventory_lab/discovery/legacy_agent_artifacts.py",
    "tests/regression/test_discovery_legacy_agent_artifacts.py",
    "tests/regression/test_discovery_contract_check.py",
}

FORBIDDEN_PATHS = (
    "configs/discovery/nat",
    "src/inventory_lab/discovery/nat_runner.py",
    "src/inventory_lab/discovery/nat_register.py",
    "src/inventory_lab/discovery/nat_tools.py",
    "src/inventory_lab/discovery/opencode_contract.py",
    "src/inventory_lab/discovery/opencode_harness.py",
    "src/inventory_lab/discovery/live_opencode_smoke.py",
    "scripts/run_live_opencode_smoke.py",
    "scripts/run_live_nat_opencode_smoke.py",
    "scripts/smoke_llm.py",
    "tests/regression/test_discovery_nat_config.py",
    "tests/regression/test_discovery_opencode.py",
    "tests/regression/test_discovery_opencode_redaction.py",
    "tests/regression/test_discovery_live_opencode_smoke.py",
    "tests/unit/test_opencode_harness.py",
)

SKIP_DIR_NAMES = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "artifacts",
    "htmlcov",
    "inventory_lab.egg-info",
}


def main() -> int:
    violations: list[str] = []
    for relative in FORBIDDEN_PATHS:
        path = REPO_ROOT / relative
        if (path.is_dir() and any(path.rglob("*"))) or path.is_file():
            violations.append(f"forbidden legacy runtime path still exists: {relative}")

    for path in _iter_scan_files():
        relative = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        for line_number, line in enumerate(text.splitlines(), start=1):
            matches = [token for token in LEGACY_TOKENS if token in line]
            matches.extend(label for label, pattern in LEGACY_PATTERNS if pattern.search(line))
            if not matches:
                continue
            if _allowed(relative):
                continue
            rendered = ", ".join(matches)
            violations.append(f"{relative}:{line_number}: legacy token(s): {rendered}")

    if violations:
        print("Legacy runtime reference check failed:")
        for violation in violations:
            print(f"- {violation}")
        return 1

    print("Legacy runtime reference check passed.")
    return 0


def _iter_scan_files() -> list[Path]:
    files: list[Path] = []
    for root_name in SCAN_ROOTS:
        root = REPO_ROOT / root_name
        if not root.exists():
            continue
        if root.is_file():
            files.append(root)
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if any(part in SKIP_DIR_NAMES for part in path.relative_to(REPO_ROOT).parts):
                continue
            files.append(path)
    return sorted(files)


def _allowed(relative_path: str) -> bool:
    if relative_path in ALLOWED_PATHS:
        return True
    return any(relative_path.startswith(prefix) for prefix in ALLOWED_PREFIXES)


if __name__ == "__main__":
    sys.exit(main())
