"""Static checks for discovery candidate modules.

Phase 1 scans are intentionally conservative. They reject candidate code before
import when it asks for forbidden imports, filesystem/process/network surfaces,
or known host-device synchronization APIs in rollout-facing code.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path

from inventory_lab.config.discovery import DiscoveryCandidateConfig
from inventory_lab.discovery.models import FailureCategory

_FORBIDDEN_IMPORT_ROOTS = frozenset(
    {
        "http",
        "multiprocessing",
        "os",
        "pathlib",
        "requests",
        "shutil",
        "socket",
        "subprocess",
        "urllib",
    }
)
_IMPLICIT_ALLOWED_ROOTS = frozenset(
    {
        "__future__",
        "collections",
        "dataclasses",
        "enum",
        "functools",
        "itertools",
        "math",
        "operator",
        "typing",
    }
)
_IMPLICIT_ALLOWED_MODULES = frozenset(
    {
        "inventory_lab.discovery",
        "inventory_lab.discovery.candidates",
        "inventory_lab.discovery.interfaces",
        "inventory_lab.discovery.representations",
    }
)
_FORBIDDEN_ATTRS = frozenset({"cpu", "numpy", "item", "tolist"})
_FORBIDDEN_CALL_NAMES = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "breakpoint",
    }
)
_TENSOR_TO_PYTHON_NAMES = frozenset({"bool", "int", "float", "list", "tuple"})


@dataclass(frozen=True)
class StaticFinding:
    """One static scanner finding."""

    category: FailureCategory
    message: str
    line: int | None = None


@dataclass(frozen=True)
class StaticScanResult:
    """Candidate static scan result."""

    passed: bool
    findings: list[StaticFinding] = field(default_factory=list)

    def failure_reason(self) -> str:
        return "; ".join(f.message for f in self.findings)


def scan_candidate_file(
    path: Path,
    candidate_config: DiscoveryCandidateConfig,
) -> StaticScanResult:
    """Scan candidate source for Phase 1 import/API violations."""
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        return StaticScanResult(
            passed=False,
            findings=[
                StaticFinding(
                    category="static_check_failed",
                    message=f"could not read candidate source: {type(exc).__name__}: {exc}",
                )
            ],
        )

    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return StaticScanResult(
            passed=False,
            findings=[
                StaticFinding(
                    category="static_check_failed",
                    message=f"candidate source has syntax error: {exc.msg}",
                    line=exc.lineno,
                )
            ],
        )

    allowed = set(_IMPLICIT_ALLOWED_MODULES)
    allowed_roots = set(_IMPLICIT_ALLOWED_ROOTS)
    for module in candidate_config.allowed_imports:
        normalized = module.strip()
        allowed.add(normalized)
        allowed_roots.add(normalized.split(".", 1)[0])

    findings: list[StaticFinding] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check_import(alias.name, allowed, allowed_roots, findings, node.lineno)
            continue

        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            _check_import(module, allowed, allowed_roots, findings, node.lineno)
            continue

        if isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_ATTRS:
            findings.append(
                StaticFinding(
                    category="hidden_cpu_sync",
                    message=f"forbidden tensor/host API '.{node.attr}()' referenced",
                    line=node.lineno,
                )
            )
            continue

        if isinstance(node, ast.Call):
            name = _call_name(node.func)
            if name in _FORBIDDEN_CALL_NAMES:
                findings.append(
                    StaticFinding(
                        category="static_check_failed",
                        message=f"forbidden call '{name}()' referenced",
                        line=node.lineno,
                    )
                )
            elif name in _TENSOR_TO_PYTHON_NAMES and node.args:
                findings.append(
                    StaticFinding(
                        category="hidden_cpu_sync",
                        message=f"potential tensor-to-Python conversion '{name}()' referenced",
                        line=node.lineno,
                    )
                )

    return StaticScanResult(passed=not findings, findings=findings)


def _check_import(
    module: str,
    allowed: set[str],
    allowed_roots: set[str],
    findings: list[StaticFinding],
    line: int,
) -> None:
    if not module:
        return
    root = module.split(".", 1)[0]
    if root in _FORBIDDEN_IMPORT_ROOTS:
        findings.append(
            StaticFinding(
                category="static_check_failed",
                message=f"forbidden import '{module}'",
                line=line,
            )
        )
        return
    if module in allowed or root in allowed_roots:
        return
    findings.append(
        StaticFinding(
            category="static_check_failed",
            message=f"import '{module}' is not in candidate allowed_imports",
            line=line,
        )
    )


def _call_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


__all__ = ["StaticFinding", "StaticScanResult", "scan_candidate_file"]
