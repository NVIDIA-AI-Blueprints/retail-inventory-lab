"""Static checks for discovery candidate modules.

Candidate static scans are intentionally conservative. They reject candidate
code before import when it asks for forbidden imports,
filesystem/process/network surfaces, or known host-device synchronization APIs
in rollout-facing code.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from inventory_lab.config.discovery import DiscoveryCandidateConfig
from inventory_lab.discovery.constants import CANDIDATE_FORBIDDEN_CALLS
from inventory_lab.discovery.models import FailureCategory
from inventory_lab.discovery.representations import (
    NEURAL_IMPLEMENTATION_MECHANISMS,
    NEURAL_POLICY_REPRESENTATIONS,
    SMOKE_IMPLEMENTATION_MECHANISMS,
    SMOKE_ONLY_REPRESENTATIONS,
)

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
_OBSERVATION_ARG_NAMES = frozenset({"obs", "observation"})
_OBSERVATION_OBJECT_LOOKUP_CALLS = frozenset({"getattr", "hasattr"})
_OBSERVATION_MAPPING_METHODS = frozenset({"get", "items", "keys", "values"})
_TENSOR_METADATA_METHODS = frozenset({"dim", "is_floating_point", "numel", "size"})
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
        "Tensor",
        "tensor",
        "zeros",
        "zeros_like",
    }
)
_FORBIDDEN_CALL_NAMES = frozenset(CANDIDATE_FORBIDDEN_CALLS)
_TENSOR_TO_PYTHON_NAMES = frozenset({"bool", "int", "float", "list", "tuple"})
_MAPPING_GUARD_TYPE_NAMES = frozenset(
    {
        "abc.Mapping",
        "abc.MutableMapping",
        "collections.abc.Mapping",
        "collections.abc.MutableMapping",
        "dict",
        "Mapping",
        "MutableMapping",
        "typing.Mapping",
        "typing.MutableMapping",
    }
)
_STATIC_SCAN_OWNING_CONTRACT = "src/inventory_lab/discovery/static_scan.py scan_candidate_file"
_ACT_HOT_PATH_OWNING_CONTRACT = "runtime_gpu_hot_path static_scan producer-preflight contract"
_CPU_TRANSFER_ATTRS = frozenset({"to", "cuda"})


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
    owning_contract: str = _STATIC_SCAN_OWNING_CONTRACT
    candidate_source_path: str | None = None

    def failure_reason(self) -> str:
        context = (
            f"owning_contract={self.owning_contract}; "
            f"candidate_source_path={self.candidate_source_path}"
            if self.candidate_source_path is not None
            else f"owning_contract={self.owning_contract}"
        )
        messages: list[str] = []
        for finding in self.findings:
            line = f" line={finding.line}" if finding.line is not None else ""
            messages.append(f"{finding.message}{line} ({context})")
        return "; ".join(messages)


def scan_candidate_file(
    path: Path,
    candidate_config: DiscoveryCandidateConfig,
) -> StaticScanResult:
    """Scan candidate source for candidate-local import/API violations."""
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        return StaticScanResult(
            passed=False,
            candidate_source_path=_safe_candidate_source_path(path),
            findings=[
                StaticFinding(
                    category="static_check_failed",
                    message=f"could not read candidate source: {type(exc).__name__}: {exc}",
                )
            ],
        )

    return scan_candidate_source(
        source,
        candidate_config,
        candidate_source_path=_safe_candidate_source_path(path),
    )


def scan_candidate_source(
    source: str,
    candidate_config: DiscoveryCandidateConfig,
    *,
    candidate_source_path: str | None = None,
) -> StaticScanResult:
    """Scan in-memory candidate source for candidate-local import/API violations."""
    filename = candidate_source_path or "<candidate-source>"
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return StaticScanResult(
            passed=False,
            candidate_source_path=candidate_source_path,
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
    metadata = _candidate_metadata_from_tree(tree)
    _check_representation_contract(tree, metadata, candidate_config, findings)
    _check_observation_tensor_contract(tree, findings)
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
                        category="static_check_failed",
                        message=(
                            "static host-synchronization risk: forbidden tensor/host "
                            f"API '.{node.attr}()' referenced"
                        ),
                        line=node.lineno,
                    )
                )
            continue

        if isinstance(node, ast.Call):
            name = _forbidden_call_name(node.func)
            if name is not None:
                findings.append(
                    StaticFinding(
                        category="static_check_failed",
                        message=f"forbidden call '{name}()' referenced",
                        line=node.lineno,
                    )
                )
            conversion_name = _tensor_to_python_call_name(node.func)
            if conversion_name is not None and any(
                _is_tensor_expression(arg, tensor_context) for arg in node.args
            ):
                findings.append(
                    StaticFinding(
                        category="static_check_failed",
                        message=(
                            "static host-synchronization risk: potential tensor-to-Python "
                            f"conversion '{conversion_name}()' referenced"
                        ),
                        line=node.lineno,
                    )
                )
            continue

    _check_tensor_truthiness(tree, tensor_context, findings)
    _check_act_hot_path_contract(tree, metadata, tensor_context, findings)

    return StaticScanResult(
        passed=not findings,
        findings=findings,
        candidate_source_path=candidate_source_path,
    )


def _check_observation_tensor_contract(tree: ast.AST, findings: list[StaticFinding]) -> None:
    """Reject dict/object-style observation field access.

    Candidate observations are flat tensors. Named feature ownership belongs to
    the evaluator observation layout, not candidate-authored object reflection.
    """

    observation_names = _collect_observation_aliases(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _call_name(node.func)
            if (
                name in _OBSERVATION_OBJECT_LOOKUP_CALLS
                and node.args
                and _is_observation_name(node.args[0], observation_names)
            ):
                findings.append(
                    StaticFinding(
                        category="invalid_interface",
                        message=(
                            "candidate observation is a flat torch.Tensor; do not use "
                            f"{name}() named-field lookup on observation"
                        ),
                        line=node.lineno,
                    )
                )
                continue
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in _OBSERVATION_MAPPING_METHODS
                and _is_observation_name(node.func.value, observation_names)
            ):
                findings.append(
                    StaticFinding(
                        category="invalid_interface",
                        message=(
                            "candidate observation is a flat torch.Tensor; do not use "
                            f"mapping-style observation.{node.func.attr}() access"
                        ),
                        line=node.lineno,
                    )
                )
                continue
            if _is_mapping_isinstance_guard(node, observation_names):
                findings.append(
                    StaticFinding(
                        category="invalid_interface",
                        message=(
                            "candidate observation is a flat torch.Tensor, not a dict or Mapping"
                        ),
                        line=node.lineno,
                    )
                )
                continue

        if (
            isinstance(node, ast.Subscript)
            and _is_observation_name(node.value, observation_names)
            and _is_string_literal_slice(node.slice)
        ):
            findings.append(
                StaticFinding(
                    category="invalid_interface",
                    message=(
                        "candidate observation is a flat torch.Tensor; use numeric "
                        "tensor slices instead of string-key observation access"
                    ),
                    line=node.lineno,
                )
            )


def _collect_observation_aliases(tree: ast.AST) -> frozenset[str]:
    names = set(_OBSERVATION_ARG_NAMES)
    for _ in range(4):
        next_names = set(names)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and _is_observation_expression(node.value, names):
                next_names.update(_target_names(node.targets))
            elif isinstance(node, ast.AnnAssign) and _is_observation_expression(node.value, names):
                next_names.update(_target_names([node.target]))
        if len(next_names) == len(names):
            return frozenset(names)
        names = next_names
    return frozenset(names)


def _is_observation_expression(node: ast.AST | None, names: set[str] | frozenset[str]) -> bool:
    if node is None:
        return False
    if _is_observation_name(node, names):
        return True
    if isinstance(node, ast.Subscript):
        return _is_observation_expression(node.value, names)
    return False


def _is_observation_name(node: ast.AST | None, names: set[str] | frozenset[str]) -> bool:
    return isinstance(node, ast.Name) and node.id in names


def _is_mapping_isinstance_guard(
    node: ast.Call,
    observation_names: frozenset[str],
) -> bool:
    if not isinstance(node.func, ast.Name) or node.func.id != "isinstance":
        return False
    if len(node.args) < 2 or not _is_observation_name(node.args[0], observation_names):
        return False
    return _is_mapping_type_expression(node.args[1])


def _is_string_literal_slice(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str)
    return False


def _candidate_metadata_from_tree(tree: ast.AST) -> dict[str, Any]:
    for node in getattr(tree, "body", []):
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == "CANDIDATE_METADATA"
            for target in node.targets
        ):
            continue
        try:
            value = ast.literal_eval(node.value)
        except (SyntaxError, ValueError):
            return {}
        if isinstance(value, dict):
            return value
    return {}


def _candidate_metadata_is_neural(metadata: dict[str, Any]) -> bool:
    if not metadata:
        return False
    representation = str(metadata.get("representation", "direct_policy"))
    policy_search_representation = str(metadata.get("policy_search_representation", representation))
    implementation_mechanism = str(metadata.get("implementation_mechanism", "manual_candidate"))
    return (
        policy_search_representation in NEURAL_POLICY_REPRESENTATIONS
        and implementation_mechanism in NEURAL_IMPLEMENTATION_MECHANISMS
    )


def _check_representation_contract(
    tree: ast.AST,
    metadata: dict[str, Any],
    candidate_config: DiscoveryCandidateConfig,
    findings: list[StaticFinding],
) -> None:
    if not metadata:
        return

    representation = str(metadata.get("representation", "direct_policy"))
    policy_search_representation = str(metadata.get("policy_search_representation", representation))
    implementation_mechanism = str(metadata.get("implementation_mechanism", "manual_candidate"))
    action_format = str(metadata.get("action_format", "simulator_action"))

    if implementation_mechanism not in candidate_config.implementation_mechanisms:
        findings.append(
            StaticFinding(
                category="invalid_interface",
                message=(
                    "candidate implementation_mechanism "
                    f"{implementation_mechanism!r} is not allowed by discovery config"
                ),
            )
        )
    if action_format not in candidate_config.action_formats:
        findings.append(
            StaticFinding(
                category="invalid_interface",
                message=(
                    f"candidate action_format {action_format!r} is not allowed by discovery config"
                ),
            )
        )

    if implementation_mechanism != "builtin_policy":
        if representation not in candidate_config.representations:
            findings.append(
                StaticFinding(
                    category="invalid_interface",
                    message=(
                        f"candidate representation {representation!r} is not allowed by "
                        "discovery config"
                    ),
                )
            )
        if policy_search_representation not in candidate_config.policy_search_representations:
            findings.append(
                StaticFinding(
                    category="invalid_interface",
                    message=(
                        "candidate policy_search_representation "
                        f"{policy_search_representation!r} is not allowed by discovery config"
                    ),
                )
            )

    representation_is_smoke = (
        representation in SMOKE_ONLY_REPRESENTATIONS
        or policy_search_representation in SMOKE_ONLY_REPRESENTATIONS
    )
    representation_is_neural = policy_search_representation in NEURAL_POLICY_REPRESENTATIONS

    if representation_is_smoke:
        if implementation_mechanism not in SMOKE_IMPLEMENTATION_MECHANISMS:
            findings.append(
                StaticFinding(
                    category="invalid_interface",
                    message=(
                        "smoke-only representation requires implementation_mechanism "
                        "'smoke_template' or 'action_scale_probe'"
                    ),
                )
            )
        if action_format != "raw_representation":
            findings.append(
                StaticFinding(
                    category="invalid_interface",
                    message="smoke/action-scale probe candidates must declare raw_representation",
                )
            )
        return

    if implementation_mechanism in SMOKE_IMPLEMENTATION_MECHANISMS:
        findings.append(
            StaticFinding(
                category="semantic_drift",
                message=(
                    "smoke implementation mechanism cannot back non-smoke representation "
                    f"{policy_search_representation!r}"
                ),
            )
        )

    if representation_is_neural:
        if representation != policy_search_representation:
            findings.append(
                StaticFinding(
                    category="semantic_drift",
                    message=(
                        "representation metadata mismatch: neural candidates must "
                        "declare representation equal to policy_search_representation "
                        f"({representation!r} != {policy_search_representation!r})"
                    ),
                )
            )
        if _source_has_action_scale_probe_marker(tree):
            findings.append(
                StaticFinding(
                    category="semantic_drift",
                    message=(
                        f"{policy_search_representation} source references "
                        "action_scale_probe; neural candidates must implement a "
                        "module-backed mechanism rather than a non-neural probe"
                    ),
                )
            )
        _check_neural_representation_contract(
            tree,
            metadata,
            policy_search_representation=policy_search_representation,
            implementation_mechanism=implementation_mechanism,
            action_format=action_format,
            findings=findings,
        )


def _check_neural_representation_contract(
    tree: ast.AST,
    metadata: dict[str, Any],
    *,
    policy_search_representation: str,
    implementation_mechanism: str,
    action_format: str,
    findings: list[StaticFinding],
) -> None:
    if implementation_mechanism not in NEURAL_IMPLEMENTATION_MECHANISMS:
        findings.append(
            StaticFinding(
                category="invalid_interface",
                message=(
                    f"{policy_search_representation} requires implementation_mechanism "
                    "agent_candidate, trainable_module, or trained_checkpoint"
                ),
            )
        )
    if action_format != "raw_representation":
        findings.append(
            StaticFinding(
                category="invalid_interface",
                message=(
                    f"{policy_search_representation} must declare raw_representation so "
                    "evaluator-owned action decoding is explicit"
                ),
            )
        )
    if not bool(metadata.get("uses_observation", False)):
        findings.append(
            StaticFinding(
                category="invalid_interface",
                message=(
                    f"{policy_search_representation} metadata must declare uses_observation=true"
                ),
            )
        )
    if not _uses_observation_data(tree):
        findings.append(
            StaticFinding(
                category="invalid_interface",
                message=(
                    f"{policy_search_representation} source must use observation data; "
                    "shape-only behavior using only observation shape/device is not a "
                    "neural mechanism"
                ),
            )
        )
    if _returns_constant_zero_action(tree):
        findings.append(
            StaticFinding(
                category="semantic_drift",
                message=(
                    f"{policy_search_representation} source implements constant-zero "
                    "behavior; neural candidates must use observation values and "
                    "module outputs rather than a smoke/action-scale probe"
                ),
            )
        )
    if not _has_action_decoder_metadata(metadata):
        findings.append(
            StaticFinding(
                category="invalid_interface",
                message=f"{policy_search_representation} metadata must declare an action decoder",
            )
        )
    if not _uses_context_action_dim(tree):
        findings.append(
            StaticFinding(
                category="invalid_interface",
                message=(
                    f"{policy_search_representation} source must derive action width from "
                    "context.action_dim, not hard-coded or alternate gate action shapes"
                ),
            )
        )
    _check_neural_setup_outside_act(
        tree,
        policy_search_representation=policy_search_representation,
        findings=findings,
    )

    if implementation_mechanism == "trained_checkpoint":
        if not metadata.get("checkpoint_path"):
            findings.append(
                StaticFinding(
                    category="invalid_interface",
                    message="trained_checkpoint candidates must declare checkpoint_path",
                )
            )
        if not _uses_checkpoint_loader(tree):
            findings.append(
                StaticFinding(
                    category="invalid_interface",
                    message="trained_checkpoint source must load checkpoint weights",
                )
            )
    elif not _has_trainable_module_source(tree):
        findings.append(
            StaticFinding(
                category="invalid_interface",
                message=(
                    f"{policy_search_representation} source must define or instantiate "
                    "a torch.nn.Module-backed policy"
                ),
            )
        )

    _check_feature_contract(
        metadata,
        policy_search_representation=policy_search_representation,
        findings=findings,
    )


def _check_neural_setup_outside_act(
    tree: ast.AST,
    *,
    policy_search_representation: str,
    findings: list[StaticFinding],
) -> None:
    """Reject neural module/layer construction in rollout-facing ``act``."""

    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name != "act":
            continue
        for child in ast.walk(node):
            if not isinstance(child, ast.Call):
                continue
            dotted = _dotted_name(child.func)
            if dotted is None:
                continue
            if _is_torch_nn_constructor_name(dotted):
                findings.append(
                    StaticFinding(
                        category="static_check_failed",
                        message=(
                            f"{policy_search_representation} must keep torch.nn.Module "
                            "or layer setup outside rollout-facing act()"
                        ),
                        line=getattr(child, "lineno", None),
                    )
                )


def _check_act_hot_path_contract(
    tree: ast.AST,
    metadata: dict[str, Any],
    tensor_context: _TensorContext,
    findings: list[StaticFinding],
) -> None:
    """Reject deterministic setup and transfer patterns inside ``act``."""

    module_class_names = _collect_module_class_names(tree)
    metadata_is_neural = _candidate_metadata_is_neural(metadata)
    for act in _act_functions(tree):
        cpu_factory_names = _cpu_factory_assignments(act, tensor_context)
        for node in ast.walk(act):
            if isinstance(node, ast.Call):
                _check_module_eval_mode_call_in_act(node, findings)
                _check_module_construction_in_act(node, module_class_names, findings)
                _check_tensor_factory_in_act(
                    node,
                    tensor_context,
                    findings,
                    metadata_is_neural=metadata_is_neural,
                )
                _check_cpu_transfer_in_act(node, tensor_context, cpu_factory_names, findings)
            elif isinstance(node, ast.For):
                _check_loop_in_act(node, tensor_context, findings)
            elif isinstance(
                node,
                ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp,
            ):
                _check_comprehension_loops_in_act(node, tensor_context, findings)


def _act_functions(tree: ast.AST) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == "act"
    ]


def _collect_module_class_names(tree: ast.AST) -> frozenset[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        if any(_class_base_is_torch_module(base) for base in node.bases):
            names.add(node.name)
    return frozenset(names)


def _class_base_is_torch_module(base: ast.expr) -> bool:
    dotted = _dotted_name(base) or ""
    return dotted in {"torch.nn.Module", "nn.Module", "Module"} or dotted.endswith(".Module")


def _check_module_construction_in_act(
    node: ast.Call,
    module_class_names: frozenset[str],
    findings: list[StaticFinding],
) -> None:
    dotted = _dotted_name(node.func)
    if dotted is None:
        return
    if not (_is_torch_nn_constructor_name(dotted) or dotted in module_class_names):
        return
    findings.append(
        StaticFinding(
            category="static_check_failed",
            message=(
                "module or layer construction inside act() violates the "
                f"{_ACT_HOT_PATH_OWNING_CONTRACT}; keep setup outside "
                "rollout-facing act()"
            ),
            line=getattr(node, "lineno", None),
        )
    )


def _check_module_eval_mode_call_in_act(
    node: ast.Call,
    findings: list[StaticFinding],
) -> None:
    if not isinstance(node.func, ast.Attribute):
        return
    if not _is_self_rooted_module_eval_call(node.func):
        return
    findings.append(
        StaticFinding(
            category="static_check_failed",
            message=(
                "torch module eval() mode switch inside act() violates the "
                "setup outside rollout-facing act() contract"
            ),
            line=getattr(node, "lineno", None),
        )
    )


def _check_loop_in_act(
    node: ast.For,
    tensor_context: _TensorContext,
    findings: list[StaticFinding],
) -> None:
    if not _is_per_batch_or_action_loop_iter(node.iter, tensor_context):
        return
    findings.append(
        StaticFinding(
            category="static_check_failed",
            message=(
                "obvious per-batch or per-action Python loop inside act() violates "
                f"the {_ACT_HOT_PATH_OWNING_CONTRACT}; vectorize over batch and "
                "action dimensions"
            ),
            line=node.lineno,
        )
    )


def _check_comprehension_loops_in_act(
    node: ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp,
    tensor_context: _TensorContext,
    findings: list[StaticFinding],
) -> None:
    for generator in node.generators:
        if not _is_per_batch_or_action_loop_iter(generator.iter, tensor_context):
            continue
        findings.append(
            StaticFinding(
                category="static_check_failed",
                message=(
                    "obvious per-batch or per-action comprehension inside act() "
                    f"violates the {_ACT_HOT_PATH_OWNING_CONTRACT}; vectorize over "
                    "batch and action dimensions"
                ),
                line=getattr(generator, "lineno", getattr(node, "lineno", None)),
            )
        )


def _is_per_batch_or_action_loop_iter(node: ast.AST, tensor_context: _TensorContext) -> bool:
    if _is_tensor_expression(node, tensor_context):
        return True
    if isinstance(node, ast.Call):
        name = _call_name(node.func)
        if name == "range":
            return any(_is_batch_or_action_extent(arg, tensor_context) for arg in node.args)
        if name in {"enumerate", "reversed", "sorted", "list", "tuple"}:
            return any(_is_per_batch_or_action_loop_iter(arg, tensor_context) for arg in node.args)
        if name == "zip":
            return any(_is_per_batch_or_action_loop_iter(arg, tensor_context) for arg in node.args)
    return False


def _is_batch_or_action_extent(node: ast.AST, tensor_context: _TensorContext) -> bool:
    dotted = _dotted_name(node)
    if dotted in {"context.action_dim", "context.batch_size"}:
        return True
    if isinstance(node, ast.Subscript):
        return _is_batch_or_action_extent(node.value, tensor_context)
    if isinstance(node, ast.Attribute):
        return node.attr == "shape" and _is_tensor_expression(node.value, tensor_context)
    if isinstance(node, ast.Call):
        name = _call_name(node.func)
        if name == "len" and any(_is_tensor_expression(arg, tensor_context) for arg in node.args):
            return True
        if isinstance(node.func, ast.Attribute):
            return node.func.attr == "size" and _is_tensor_expression(
                node.func.value,
                tensor_context,
            )
    return False


def _check_tensor_factory_in_act(
    node: ast.Call,
    tensor_context: _TensorContext,
    findings: list[StaticFinding],
    *,
    metadata_is_neural: bool,
) -> None:
    factory_name = _tensor_factory_call_name(node, tensor_context)
    if factory_name is None:
        return
    if factory_name.endswith("_like"):
        return
    if metadata_is_neural:
        findings.append(
            StaticFinding(
                category="static_check_failed",
                message=(
                    "static tensor factory inside act() violates the "
                    f"{_ACT_HOT_PATH_OWNING_CONTRACT}; create reusable masks, "
                    "offsets, and shape buffers in reset()"
                ),
                line=getattr(node, "lineno", None),
            )
        )
        return

    device_arg = _factory_device_arg(node)
    if device_arg is None:
        findings.append(
            StaticFinding(
                category="static_check_failed",
                message=(
                    "tensor factory inside act() must be device-native; pass "
                    "device=observation.device, context.device, or a reset-time "
                    f"device buffer under the {_ACT_HOT_PATH_OWNING_CONTRACT}"
                ),
                line=getattr(node, "lineno", None),
            )
        )
    elif _is_cpu_device_expression(device_arg):
        findings.append(
            StaticFinding(
                category="static_check_failed",
                message=(
                    "CPU tensor factory inside act() violates the "
                    f"{_ACT_HOT_PATH_OWNING_CONTRACT}; create tensors directly on "
                    "the candidate/device-native device"
                ),
                line=getattr(node, "lineno", None),
            )
        )
    elif not _is_device_native_expression(device_arg, tensor_context):
        findings.append(
            StaticFinding(
                category="static_check_failed",
                message=(
                    "tensor factory inside act() uses a non-obvious device source; "
                    f"the {_ACT_HOT_PATH_OWNING_CONTRACT} requires device-native "
                    "allocation from observation.device, context.device, or self.device"
                ),
                line=getattr(node, "lineno", None),
            )
        )

    shape_args = _factory_shape_args(node)
    if any(_is_data_dependent_shape_arg(arg, tensor_context) for arg in shape_args):
        findings.append(
            StaticFinding(
                category="static_check_failed",
                message=(
                    "tensor factory inside act() uses a data-dependent shape; "
                    f"the {_ACT_HOT_PATH_OWNING_CONTRACT} requires shape-static "
                    "batch/action dimensions"
                ),
                line=getattr(node, "lineno", None),
            )
        )


def _check_cpu_transfer_in_act(
    node: ast.Call,
    tensor_context: _TensorContext,
    cpu_factory_names: frozenset[str],
    findings: list[StaticFinding],
) -> None:
    if not isinstance(node.func, ast.Attribute):
        return
    if node.func.attr not in _CPU_TRANSFER_ATTRS:
        return
    source = node.func.value
    if not _is_cpu_factory_transfer_source(source, tensor_context, cpu_factory_names):
        return
    findings.append(
        StaticFinding(
            category="static_check_failed",
            message=(
                "CPU tensor creation followed by device transfer inside act() violates "
                f"the {_ACT_HOT_PATH_OWNING_CONTRACT}; create tensors directly on "
                "observation.device or context.device"
            ),
            line=getattr(node, "lineno", None),
        )
    )


def _cpu_factory_assignments(
    act: ast.FunctionDef | ast.AsyncFunctionDef,
    tensor_context: _TensorContext,
) -> frozenset[str]:
    names: set[str] = set()
    for node in ast.walk(act):
        value: ast.AST | None = None
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            value = node.value
            targets = list(node.targets)
        elif isinstance(node, ast.AnnAssign):
            value = node.value
            targets = [node.target]
        if value is None or not _is_cpu_tensor_factory_call(value, tensor_context):
            continue
        names.update(_target_names(targets))
    return frozenset(names)


def _is_cpu_factory_transfer_source(
    node: ast.AST,
    tensor_context: _TensorContext,
    cpu_factory_names: frozenset[str],
) -> bool:
    if isinstance(node, ast.Name) and node.id in cpu_factory_names:
        return True
    return _is_cpu_tensor_factory_call(node, tensor_context)


def _is_cpu_tensor_factory_call(node: ast.AST, tensor_context: _TensorContext) -> bool:
    if not isinstance(node, ast.Call):
        return False
    factory_name = _tensor_factory_call_name(node, tensor_context)
    if factory_name is None or factory_name.endswith("_like"):
        return False
    device_arg = _factory_device_arg(node)
    return device_arg is None or _is_cpu_device_expression(device_arg)


def _tensor_factory_call_name(
    node: ast.Call,
    tensor_context: _TensorContext,
) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id if node.func.id in tensor_context.torch_factory_names else None
    if isinstance(node.func, ast.Attribute) and _is_torch_namespace(
        node.func.value,
        tensor_context,
    ):
        return node.func.attr if node.func.attr in _TENSOR_FACTORY_NAMES else None
    return None


def _factory_device_arg(node: ast.Call) -> ast.AST | None:
    for keyword in node.keywords:
        if keyword.arg == "device":
            return keyword.value
    return None


def _factory_shape_args(node: ast.Call) -> list[ast.AST]:
    args = list(node.args)
    for keyword in node.keywords:
        if keyword.arg in {"size", "shape"}:
            args.append(keyword.value)
    return args


def _is_data_dependent_shape_arg(node: ast.AST, tensor_context: _TensorContext) -> bool:
    if _is_tensor_metadata_expression(node, tensor_context):
        return False
    if _is_tensor_value_operand(node, tensor_context):
        return True
    return any(
        _is_data_dependent_shape_arg(child, tensor_context) for child in ast.iter_child_nodes(node)
    )


def _is_device_native_expression(node: ast.AST, tensor_context: _TensorContext) -> bool:
    dotted = _dotted_name(node)
    if dotted in {"observation.device", "obs.device", "context.device", "self.device"}:
        return True
    if isinstance(node, ast.Attribute):
        return node.attr == "device" and _is_tensor_expression(node.value, tensor_context)
    if isinstance(node, ast.Name):
        return node.id in {"device", "policy_device"}
    if isinstance(node, ast.Call) and (_dotted_name(node.func) or "") in {
        "torch.device",
        "device",
    }:
        return bool(node.args) and not _is_cpu_device_expression(node.args[0])
    return False


def _is_cpu_device_expression(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return node.value == "cpu"
    if isinstance(node, ast.Call) and (_dotted_name(node.func) or "") in {
        "torch.device",
        "device",
    }:
        return bool(node.args) and _is_cpu_device_expression(node.args[0])
    return False


def _is_torch_nn_constructor_name(dotted_name: str) -> bool:
    if dotted_name.startswith("torch.nn.functional.") or dotted_name.startswith("nn.functional."):
        return False
    if dotted_name.startswith("torch.nn.") or dotted_name.startswith("nn."):
        return True
    return dotted_name in {
        "Linear",
        "Sequential",
        "ModuleList",
        "ModuleDict",
        "LayerNorm",
        "BatchNorm1d",
        "Embedding",
        "Conv1d",
    }


def _has_action_decoder_metadata(metadata: dict[str, Any]) -> bool:
    if isinstance(metadata.get("action_decoder"), str) and metadata["action_decoder"].strip():
        return True
    feature_contract = metadata.get("feature_contract")
    if isinstance(feature_contract, dict):
        decoder = feature_contract.get("action_decoder")
        return isinstance(decoder, str) and bool(decoder.strip())
    return False


def _uses_context_action_dim(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute) or node.attr != "action_dim":
            continue
        if isinstance(node.value, ast.Name) and node.value.id == "context":
            return True
    return False


def _check_feature_contract(
    metadata: dict[str, Any],
    *,
    policy_search_representation: str,
    findings: list[StaticFinding],
) -> None:
    feature_contract = metadata.get("feature_contract")
    if not isinstance(feature_contract, dict):
        findings.append(
            StaticFinding(
                category="invalid_interface",
                message=f"{policy_search_representation} metadata must declare feature_contract",
            )
        )
        return

    if policy_search_representation == "centralized_mlp":
        if feature_contract.get("observation_scope") != "global":
            findings.append(
                StaticFinding(
                    category="invalid_interface",
                    message="centralized_mlp feature_contract must use observation_scope='global'",
                )
            )
    elif policy_search_representation == "decentralized_mlp":
        if feature_contract.get("observation_scope") not in {"local", "role_scoped"}:
            findings.append(
                StaticFinding(
                    category="invalid_interface",
                    message=(
                        "decentralized_mlp feature_contract must declare local or "
                        "role_scoped observation scope"
                    ),
                )
            )
        if not feature_contract.get("local_features"):
            findings.append(
                StaticFinding(
                    category="invalid_interface",
                    message="decentralized_mlp feature_contract must declare local_features",
                )
            )
    elif policy_search_representation == "gnn_policy":
        if not feature_contract.get("graph_features"):
            findings.append(
                StaticFinding(
                    category="invalid_interface",
                    message="gnn_policy feature_contract must declare graph_features",
                )
            )
        if not feature_contract.get("message_passing"):
            findings.append(
                StaticFinding(
                    category="invalid_interface",
                    message="gnn_policy feature_contract must declare message_passing=true",
                )
            )


def _uses_observation_data(tree: ast.AST) -> bool:
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    for node in ast.walk(tree):
        if not isinstance(node, ast.Name) or node.id not in {"obs", "observation"}:
            continue
        parent = parents.get(node)
        if isinstance(parent, ast.Attribute) and parent.attr in {"shape", "device", "dtype"}:
            continue
        return True
    return False


def _source_has_action_scale_probe_marker(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "action_scale_probe" in node.value:
                return True
        elif isinstance(node, ast.Name):
            if "action_scale_probe" in node.id.lower():
                return True
        elif isinstance(node, ast.Attribute):
            if "action_scale_probe" in node.attr.lower():
                return True
        elif (
            isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
            and "action_scale_probe" in node.name.lower()
        ):
            return True
    return False


def _returns_constant_zero_action(tree: ast.AST) -> bool:
    for act in _act_functions(tree):
        zero_names: set[str] = set()
        for node in ast.walk(act):
            if isinstance(node, ast.Assign) and _is_constant_zero_expression(node.value):
                zero_names.update(_target_names(list(node.targets)))
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                if _is_constant_zero_expression(node.value) and isinstance(node.target, ast.Name):
                    zero_names.add(node.target.id)
            elif isinstance(node, ast.Return) and node.value is not None:
                if _is_constant_zero_expression(node.value):
                    return True
                if isinstance(node.value, ast.Name) and node.value.id in zero_names:
                    return True
    return False


def _is_constant_zero_expression(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return node.value == 0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return _is_constant_zero_expression(node.operand)
    if isinstance(node, ast.Call):
        dotted = _dotted_name(node.func) or _call_name(node.func) or ""
        factory_name = dotted.rsplit(".", maxsplit=1)[-1]
        if factory_name in {"zeros", "zeros_like"}:
            return True
        if factory_name in {"full", "full_like"}:
            value_args = node.args[1:] if factory_name == "full" else node.args[1:2]
            return any(_is_constant_zero_expression(arg) for arg in value_args)
    return False


def _has_trainable_module_source(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name == "torch.nn" for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if node.module == "torch" and any(alias.name == "nn" for alias in node.names):
                return True
            if node.module == "torch.nn":
                return True
        elif isinstance(node, ast.ClassDef):
            if any((_dotted_name(base) or "").endswith("Module") for base in node.bases):
                return True
        elif isinstance(node, ast.Attribute):
            dotted = _dotted_name(node)
            if dotted and (dotted.startswith("torch.nn.") or dotted.startswith("nn.")):
                return True
    return False


def _uses_checkpoint_loader(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            dotted = _dotted_name(node)
            if dotted in {"torch.load"} or node.attr == "load_state_dict":
                return True
    return False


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


def _check_tensor_truthiness(
    tree: ast.AST,
    tensor_context: _TensorContext,
    findings: list[StaticFinding],
) -> None:
    _TensorTruthinessVisitor(tensor_context=tensor_context, findings=findings).visit(tree)


class _TensorTruthinessVisitor(ast.NodeVisitor):
    def __init__(
        self,
        *,
        tensor_context: _TensorContext,
        findings: list[StaticFinding],
    ) -> None:
        self._tensor_context = tensor_context
        self._findings = findings
        self._mapping_names: frozenset[str] = frozenset()

    def visit_If(self, node: ast.If) -> None:
        self._check_test(node.test, node.lineno)
        base_mapping_names = self._mapping_names
        body_mapping_names = base_mapping_names | _mapping_guard_names_for_truthy_branch(node.test)
        orelse_mapping_names = base_mapping_names | _mapping_guard_names_for_falsy_branch(node.test)
        self._visit_with_mapping_names(node.body, body_mapping_names)
        self._visit_with_mapping_names(node.orelse, orelse_mapping_names)

    def visit_While(self, node: ast.While) -> None:
        self._check_test(node.test, node.lineno)
        base_mapping_names = self._mapping_names
        body_mapping_names = base_mapping_names | _mapping_guard_names_for_truthy_branch(node.test)
        self._visit_with_mapping_names(node.body, body_mapping_names)
        self._visit_with_mapping_names(node.orelse, base_mapping_names)

    def visit_Assert(self, node: ast.Assert) -> None:
        self._check_test(node.test, node.lineno)

    def _check_test(self, test: ast.AST, line: int | None) -> None:
        if not _is_tensor_truthiness_test(
            test,
            self._tensor_context,
            self._mapping_names,
        ):
            return
        self._findings.append(
            StaticFinding(
                category="static_check_failed",
                message=(
                    "static host-synchronization risk: tensor value used as a Python truth value"
                ),
                line=line,
            )
        )

    def _visit_with_mapping_names(
        self,
        statements: list[ast.stmt],
        mapping_names: frozenset[str],
    ) -> None:
        previous_mapping_names = self._mapping_names
        self._mapping_names = mapping_names
        try:
            for statement in statements:
                self.visit(statement)
        finally:
            self._mapping_names = previous_mapping_names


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


def _is_tensor_truthiness_test(
    node: ast.AST | None,
    context: _TensorContext,
    mapping_names: frozenset[str],
) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            scoped_mapping_names = mapping_names
            for value in node.values:
                if _is_tensor_truthiness_test(value, context, scoped_mapping_names):
                    return True
                scoped_mapping_names = (
                    scoped_mapping_names | _mapping_guard_names_for_truthy_branch(value)
                )
            return False
        return any(
            _is_tensor_truthiness_test(value, context, mapping_names) for value in node.values
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _is_tensor_truthiness_test(node.operand, context, mapping_names)
    if isinstance(node, ast.Compare):
        return _is_tensor_value_comparison(node, context, mapping_names)
    if _is_tensor_metadata_expression(node, context):
        return False
    return _is_tensor_expression(node, context)


def _is_tensor_value_comparison(
    node: ast.Compare,
    context: _TensorContext,
    mapping_names: frozenset[str],
) -> bool:
    operands = [node.left, *node.comparators]
    for index, operator in enumerate(node.ops):
        if isinstance(operator, ast.Is | ast.IsNot):
            continue
        if isinstance(operator, ast.In | ast.NotIn):
            left = operands[index]
            right = operands[index + 1]
            if _is_tensor_value_operand(left, context):
                return True
            if _is_known_mapping_membership_container(right, mapping_names):
                continue
            if _is_tensor_value_operand(right, context):
                return True
            continue
        if _is_tensor_value_operand(operands[index], context) or _is_tensor_value_operand(
            operands[index + 1], context
        ):
            return True
    return False


def _is_known_mapping_membership_container(
    node: ast.AST,
    mapping_names: frozenset[str],
) -> bool:
    if isinstance(node, ast.Name):
        return node.id in mapping_names
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        return node.func.attr == "keys" and _is_known_mapping_membership_container(
            node.func.value,
            mapping_names,
        )
    return False


def _mapping_guard_names_for_truthy_branch(node: ast.AST | None) -> frozenset[str]:
    if node is None:
        return frozenset()
    if guarded_name := _mapping_isinstance_guard_name(node):
        return frozenset({guarded_name})
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            names: set[str] = set()
            for value in node.values:
                names.update(_mapping_guard_names_for_truthy_branch(value))
            return frozenset(names)
        if not node.values:
            return frozenset()
        guaranteed_names = set(_mapping_guard_names_for_truthy_branch(node.values[0]))
        for value in node.values[1:]:
            guaranteed_names.intersection_update(_mapping_guard_names_for_truthy_branch(value))
        return frozenset(guaranteed_names)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _mapping_guard_names_for_falsy_branch(node.operand)
    return frozenset()


def _mapping_guard_names_for_falsy_branch(node: ast.AST | None) -> frozenset[str]:
    if node is None:
        return frozenset()
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _mapping_guard_names_for_truthy_branch(node.operand)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        names: set[str] = set()
        for value in node.values:
            names.update(_mapping_guard_names_for_falsy_branch(value))
        return frozenset(names)
    return frozenset()


def _mapping_isinstance_guard_name(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    if not isinstance(node.func, ast.Name) or node.func.id != "isinstance":
        return None
    if len(node.args) < 2 or not isinstance(node.args[0], ast.Name):
        return None
    if not _is_mapping_type_expression(node.args[1]):
        return None
    return node.args[0].id


def _is_mapping_type_expression(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id in _MAPPING_GUARD_TYPE_NAMES
    if isinstance(node, ast.Attribute):
        return (_dotted_name(node) or "") in _MAPPING_GUARD_TYPE_NAMES
    if isinstance(node, ast.Tuple | ast.List):
        return any(_is_mapping_type_expression(elt) for elt in node.elts)
    return False


def _is_tensor_value_operand(node: ast.AST, context: _TensorContext) -> bool:
    if _is_none_literal(node) or _is_tensor_metadata_expression(node, context):
        return False
    return _is_tensor_expression(node, context)


def _is_tensor_metadata_expression(node: ast.AST | None, context: _TensorContext) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Subscript):
        return _is_tensor_metadata_expression(node.value, context)
    if isinstance(node, ast.Attribute):
        return node.attr == "shape" and _is_tensor_expression(node.value, context)
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute):
            if func.attr == "is_tensor" and _is_torch_namespace(func.value, context):
                return True
            return func.attr in _TENSOR_METADATA_METHODS and _is_tensor_expression(
                func.value, context
            )
    return False


def _is_none_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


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


def _forbidden_call_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id if func.id in _FORBIDDEN_CALL_NAMES else None
    if isinstance(func, ast.Attribute):
        if _is_self_rooted_module_eval_call(func):
            return None
        return func.attr if func.attr in _FORBIDDEN_CALL_NAMES else None
    return None


def _tensor_to_python_call_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name) and func.id in _TENSOR_TO_PYTHON_NAMES:
        return func.id
    return None


def _is_self_rooted_module_eval_call(func: ast.Attribute) -> bool:
    return func.attr == "eval" and _root_name(func.value) == "self"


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


def _safe_candidate_source_path(path: Path) -> str:
    text = path.as_posix()
    if ".cursor/skills/" in text or "cursor/skills/" in text:
        return "[REDACTED_REPO_LOCAL_SKILL_PATH]"
    lowered = text.lower()
    if "hidden_promotion" in lowered or "hidden_stress" in lowered:
        return "[REDACTED_HIDDEN_DETAIL_PATH]"
    return text


__all__ = ["StaticFinding", "StaticScanResult", "scan_candidate_file"]
