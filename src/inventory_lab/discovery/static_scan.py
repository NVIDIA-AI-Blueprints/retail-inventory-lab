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
_FORBIDDEN_INVENTORY_LAB_MODULE_PREFIXES = frozenset(
    {
        "inventory_lab.config",
        "inventory_lab.discovery.artifacts",
        "inventory_lab.discovery.baseline",
        "inventory_lab.discovery.evaluator",
        "inventory_lab.discovery.promotion",
        "inventory_lab.discovery.runner",
        "inventory_lab.discovery.runtime_guard",
        "inventory_lab.discovery.seed_visibility",
        "inventory_lab.discovery.static_scan",
        "inventory_lab.envs",
        "inventory_lab.evaluation",
        "inventory_lab.graph",
        "inventory_lab.policies",
        "inventory_lab.run",
        "inventory_lab.sim",
    }
)
_FORBIDDEN_ATTRS = frozenset({"cpu", "numpy", "item", "tolist"})
_TENSOR_ARG_NAMES = frozenset({"action", "actions", "obs", "observation"})
_TENSOR_METADATA_METHODS = frozenset({"dim", "numel", "size"})
_TENSOR_FACTORY_NAMES = frozenset(
    {
        "arange",
        "as_tensor",
        "empty",
        "empty_like",
        "full",
        "full_like",
        "linspace",
        "ones",
        "ones_like",
        "rand",
        "rand_like",
        "randn",
        "randn_like",
        "tensor",
        "zeros",
        "zeros_like",
    }
)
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

    tensor_context = _collect_tensor_context(tree)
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
            if _is_tensor_expression(node.value, tensor_context):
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
            elif name in _TENSOR_TO_PYTHON_NAMES and any(
                _is_tensor_expression(arg, tensor_context) for arg in node.args
            ):
                findings.append(
                    StaticFinding(
                        category="hidden_cpu_sync",
                        message=f"potential tensor-to-Python conversion '{name}()' referenced",
                        line=node.lineno,
                    )
                )
            continue

        if isinstance(node, ast.If | ast.While | ast.Assert) and _is_tensor_expression(
            node.test, tensor_context
        ):
            findings.append(
                StaticFinding(
                    category="hidden_cpu_sync",
                    message="tensor value used as a Python truth value",
                    line=node.lineno,
                )
            )

    return StaticScanResult(passed=not findings, findings=findings)


@dataclass(frozen=True)
class _TensorContext:
    names: frozenset[str]
    torch_aliases: frozenset[str]
    torch_factory_names: frozenset[str]


def _collect_tensor_context(tree: ast.AST) -> _TensorContext:
    """Collect obvious tensor aliases for narrowly targeted host-sync checks."""
    torch_aliases = {"torch"}
    torch_factory_names = set(_TENSOR_FACTORY_NAMES)
    tensor_names = set(_TENSOR_ARG_NAMES)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch":
                    torch_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "torch":
            for alias in node.names:
                name = alias.asname or alias.name
                if alias.name == "Tensor":
                    tensor_names.add(name)
                if alias.name in _TENSOR_FACTORY_NAMES:
                    torch_factory_names.add(name)
        elif isinstance(node, ast.FunctionDef):
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                if arg.arg in _TENSOR_ARG_NAMES or _is_tensor_annotation(arg.annotation):
                    tensor_names.add(arg.arg)

    context = _TensorContext(
        names=frozenset(tensor_names),
        torch_aliases=frozenset(torch_aliases),
        torch_factory_names=frozenset(torch_factory_names),
    )
    for _ in range(4):
        next_names = set(context.names)
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign):
                targets = [node.target]
                is_tensor_value = node.value is not None and _is_tensor_expression(
                    node.value, context
                )
                if _is_tensor_annotation(node.annotation) or is_tensor_value:
                    next_names.update(_target_names(targets))
            elif isinstance(node, ast.Assign) and _is_tensor_expression(node.value, context):
                next_names.update(_target_names(node.targets))
        if len(next_names) == len(context.names):
            return context
        context = _TensorContext(
            names=frozenset(next_names),
            torch_aliases=context.torch_aliases,
            torch_factory_names=context.torch_factory_names,
        )
    return context


def _is_tensor_expression(node: ast.AST | None, context: _TensorContext) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Name):
        return node.id in context.names
    if isinstance(node, ast.Subscript):
        return _is_tensor_expression(node.value, context)
    if isinstance(node, ast.UnaryOp):
        return _is_tensor_expression(node.operand, context)
    if isinstance(node, ast.BinOp):
        return _is_tensor_expression(node.left, context) or _is_tensor_expression(
            node.right, context
        )
    if isinstance(node, ast.BoolOp):
        return any(_is_tensor_expression(value, context) for value in node.values)
    if isinstance(node, ast.Compare):
        return _is_tensor_expression(node.left, context) or any(
            _is_tensor_expression(comparator, context) for comparator in node.comparators
        )
    if isinstance(node, ast.IfExp):
        return _is_tensor_expression(node.body, context) or _is_tensor_expression(
            node.orelse, context
        )
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name):
            return func.id in context.torch_factory_names
        if isinstance(func, ast.Attribute):
            if _is_torch_namespace(func.value, context):
                return func.attr in _TENSOR_FACTORY_NAMES or any(
                    _is_tensor_expression(arg, context) for arg in node.args
                )
            if _is_tensor_expression(func.value, context):
                return func.attr not in _TENSOR_METADATA_METHODS
    return False


def _is_tensor_annotation(annotation: ast.AST | None) -> bool:
    if annotation is None:
        return False
    if isinstance(annotation, ast.Name):
        return annotation.id == "Tensor"
    if isinstance(annotation, ast.Attribute):
        return _dotted_name(annotation) in {"torch.Tensor", "Tensor"}
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        return annotation.value in {"Tensor", "torch.Tensor"}
    return False


def _is_torch_namespace(node: ast.AST, context: _TensorContext) -> bool:
    root = _root_name(node)
    return root in context.torch_aliases


def _root_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _root_name(node.value)
    return None


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        if parent is None:
            return node.attr
        return f"{parent}.{node.attr}"
    return None


def _target_names(targets: list[ast.expr]) -> set[str]:
    names: set[str] = set()
    for target in targets:
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, ast.Tuple | ast.List):
            names.update(_target_names(list(target.elts)))
    return names


def _check_import(
    module: str,
    allowed: set[str],
    allowed_roots: set[str],
    findings: list[StaticFinding],
    line: int,
) -> None:
    if not module:
        return
    if _is_forbidden_inventory_lab_module(module):
        findings.append(
            StaticFinding(
                category="semantic_drift",
                message=f"candidate import '{module}' crosses simulator/evaluator boundary",
                line=line,
            )
        )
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


def _is_forbidden_inventory_lab_module(module: str) -> bool:
    return any(
        module == prefix or module.startswith(f"{prefix}.")
        for prefix in _FORBIDDEN_INVENTORY_LAB_MODULE_PREFIXES
    )


def _call_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


__all__ = ["StaticFinding", "StaticScanResult", "scan_candidate_file"]
