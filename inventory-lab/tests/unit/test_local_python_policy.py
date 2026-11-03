# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused tests for the trusted local Python policy boundary."""

from __future__ import annotations

import hashlib
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Any

import pytest
import torch
from pydantic import ValidationError

from inventory_lab.config import BaselineSSPolicyConfig, LocalPythonPolicyConfig
from inventory_lab.policies import (
    BaselineSSPolicy,
    Policy,
    PolicyBuildContext,
    ValidatedPolicy,
    build_evaluation_policy,
)
from inventory_lab.sim import SimState
from tests.scenario_fixtures import load_test_scenario_components


@pytest.fixture(scope="module")
def components():
    return load_test_scenario_components("baseline", device="cpu")


def _config(**updates: Any) -> LocalPythonPolicyConfig:
    values: dict[str, Any] = {
        "kind": "local_python_policy",
        "source_path": "policy.py",
        "parameters": {"quantity": 3.0, "nested": {"value": 1}},
        "asset_paths": {"settings": "assets/settings.txt"},
    }
    values.update(updates)
    return LocalPythonPolicyConfig.model_validate(values)


@pytest.mark.parametrize(
    "source_path",
    ["", ".", "../policy.py", "/policy.py", "folder\\policy.py", "./policy.py", "policy.txt"],
)
def test_config_rejects_invalid_source_paths(source_path: str) -> None:
    with pytest.raises(ValidationError):
        _config(source_path=source_path)


@pytest.mark.parametrize("asset_name", ["", "bad/name", "bad name", "@bad"])
def test_config_rejects_invalid_asset_names(asset_name: str) -> None:
    with pytest.raises(ValidationError, match="asset names must be safe identifiers"):
        _config(asset_paths={asset_name: "asset.txt"})


@pytest.mark.parametrize(
    "asset_path", ["", ".", "../asset.txt", "/asset.txt", "a\\asset.txt", "./asset.txt"]
)
def test_config_rejects_invalid_asset_paths(asset_path: str) -> None:
    with pytest.raises(ValidationError):
        _config(asset_paths={"asset": asset_path})


def test_config_rejects_duplicate_asset_paths() -> None:
    with pytest.raises(ValidationError, match="asset paths must be unique"):
        _config(asset_paths={"first": "same.txt", "second": "same.txt"})


def test_config_is_frozen_and_has_exact_fields() -> None:
    config = _config()
    assert set(type(config).model_fields) == {
        "kind",
        "source_path",
        "parameters",
        "asset_paths",
    }
    with pytest.raises(ValidationError, match="frozen"):
        config.source_path = "other.py"  # type: ignore[misc]
    with pytest.raises(ValidationError, match="Extra inputs"):
        LocalPythonPolicyConfig.model_validate(
            {
                "kind": "local_python_policy",
                "source_path": "policy.py",
                "parameters": {},
                "asset_paths": {},
                "entrypoint": "other",
            }
        )


@pytest.mark.parametrize(
    "parameters",
    [
        {"value": float("nan")},
        {"value": float("inf")},
        {"value": float("-inf")},
        {"value": object()},
    ],
)
def test_config_rejects_non_finite_or_non_json_parameters(
    parameters: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        _config(parameters=parameters)


def test_constructs_policy_with_detached_parameters_and_immutable_assets(
    tmp_path: Path, components
) -> None:
    asset = tmp_path / "assets" / "settings.txt"
    asset.parent.mkdir()
    asset.write_text("2.5", encoding="utf-8")
    (tmp_path / "policy.py").write_text(
        """
import torch

def build_policy(context, parameters, assets):
    assert context.scenario_digest == "scenario-digest"
    assert context.graph.device == context.device
    assert list(assets) == ["settings"]
    try:
        assets["other"] = assets["settings"]
    except TypeError:
        pass
    else:
        raise AssertionError("assets must be immutable")
    quantity = float(parameters["quantity"]) + float(assets["settings"].read_text())
    parameters["nested"]["value"] = 99

    def policy(state):
        return torch.full(
            (state.inventory.shape[0], context.graph.num_actions),
            quantity,
            dtype=torch.float32,
            device=context.device,
        )
    return policy
""".lstrip(),
        encoding="utf-8",
    )
    config = _config()
    original_sys_path = list(sys.path)

    policy = build_evaluation_policy(
        config,
        components.graph,
        scenario_digest="scenario-digest",
        device="cpu",
        policy_root=tmp_path,
    )

    assert isinstance(policy, ValidatedPolicy)
    assert sys.path == original_sys_path
    assert config.parameters == {"quantity": 3.0, "nested": {"value": 1}}
    policy_contract: Policy = policy
    assert callable(policy_contract)
    state = SimState.zeros(2, components.graph, components.lead_time_module.L_max, "cpu")
    actions = policy(state)
    assert actions.shape == (2, components.graph.num_actions)
    assert torch.equal(actions, torch.full_like(actions, 5.5))


@pytest.mark.parametrize("mutated_input", ["source", "asset"])
def test_construction_input_mutation_fails_before_rollout(
    tmp_path: Path,
    components,
    mutated_input: str,
) -> None:
    asset = tmp_path / "asset.txt"
    asset.write_text("original asset", encoding="utf-8")
    source = tmp_path / "policy.py"
    mutation = (
        "Path(__file__).write_text('changed source', encoding='utf-8')"
        if mutated_input == "source"
        else "assets['asset'].write_text('changed asset', encoding='utf-8')"
    )
    source.write_text(
        f"""
from pathlib import Path

def build_policy(context, parameters, assets):
    {mutation}
    return lambda state: None
""".lstrip(),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=(
            "local policy source changed after construction"
            if mutated_input == "source"
            else "local policy asset 'asset' changed after construction"
        ),
    ):
        build_evaluation_policy(
            _config(asset_paths={"asset": "asset.txt"}),
            components.graph,
            scenario_digest="digest",
            device="cpu",
            policy_root=tmp_path,
        )
    module_name = (
        "_inventory_lab_local_policy_"
        + hashlib.sha256(str(source).encode("utf-8")).hexdigest()
    )
    assert module_name not in sys.modules


def test_verified_provenance_is_sanitized_sorted_and_detached(
    tmp_path: Path,
    components,
) -> None:
    (tmp_path / "policy.py").write_text(
        "def build_policy(context, parameters, assets):\n"
        "    return lambda state: None\n",
        encoding="utf-8",
    )
    (tmp_path / "first.txt").write_text("first", encoding="utf-8")
    (tmp_path / "second.txt").write_text("second", encoding="utf-8")
    config = _config(
        parameters={"nested": {"value": 1}},
        asset_paths={"second": "second.txt", "first": "first.txt"},
    )
    policy = build_evaluation_policy(
        config,
        components.graph,
        scenario_digest="digest",
        device="cpu",
        policy_root=tmp_path,
    )
    assert isinstance(policy, ValidatedPolicy)

    metadata = policy.verified_provenance()
    metadata["config"]["parameters"]["nested"]["value"] = 99

    reverified = policy.verified_provenance()
    assert reverified["config"] == config.model_dump(mode="json")
    assert list(reverified["asset_sha256"]) == ["first", "second"]
    assert reverified["source_sha256"] == hashlib.sha256(
        (tmp_path / "policy.py").read_bytes()
    ).hexdigest()
    assert str(tmp_path.resolve()) not in repr(reverified)


def test_module_is_registered_for_dataclass_with_postponed_annotations(
    tmp_path: Path, components
) -> None:
    source_path = tmp_path / "policy.py"
    source_path.write_text(
        """
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ConstantPolicy:
    quantity: float
    num_actions: int

    def __call__(self, state):
        return torch.full(
            (state.inventory.shape[0], self.num_actions),
            self.quantity,
            dtype=torch.float32,
            device=state.inventory.device,
        )


def build_policy(context, parameters, assets):
    return ConstantPolicy(float(parameters["quantity"]), context.graph.num_actions)
""".lstrip(),
        encoding="utf-8",
    )

    policy = build_evaluation_policy(
        _config(asset_paths={}),
        components.graph,
        scenario_digest="digest",
        device="cpu",
        policy_root=tmp_path,
    )
    module_name = type(policy.policy).__module__

    try:
        assert sys.modules[module_name].ConstantPolicy is type(policy.policy)
    finally:
        sys.modules.pop(module_name, None)


@pytest.mark.parametrize("prior_module_exists", [False, True])
def test_failed_module_execution_cleans_up_sys_modules(
    tmp_path: Path, components, prior_module_exists: bool
) -> None:
    source_path = tmp_path / "policy.py"
    source_path.write_text(
        "assert __name__ in __import__('sys').modules\n"
        "raise RuntimeError('module execution failed')\n",
        encoding="utf-8",
    )
    module_name = (
        "_inventory_lab_local_policy_"
        + hashlib.sha256(str(source_path).encode("utf-8")).hexdigest()
    )
    prior_module = ModuleType(module_name)
    if prior_module_exists:
        sys.modules[module_name] = prior_module

    try:
        with pytest.raises(RuntimeError, match="module execution failed"):
            build_evaluation_policy(
                _config(asset_paths={}),
                components.graph,
                scenario_digest="digest",
                device="cpu",
                policy_root=tmp_path,
            )
        if prior_module_exists:
            assert sys.modules[module_name] is prior_module
        else:
            assert module_name not in sys.modules
    finally:
        if prior_module_exists:
            sys.modules.pop(module_name, None)


def test_context_and_resolved_assets_are_frozen(components) -> None:
    context = PolicyBuildContext(
        graph=components.graph,
        scenario_digest="digest",
        device=torch.device("cpu"),
    )
    with pytest.raises(FrozenInstanceError):
        context.scenario_digest = "changed"  # type: ignore[misc]
    assets = MappingProxyType({"one": Path("one")})
    with pytest.raises(TypeError):
        assets["two"] = Path("two")  # type: ignore[index]


@pytest.mark.parametrize(
    ("source", "error", "message"),
    [
        ("value = 1\n", ValueError, "define top-level build_policy"),
        ("build_policy = 1\n", TypeError, "entrypoint must be callable"),
        (
            "def build_policy(context, parameters, assets):\n    return 1\n",
            TypeError,
            "must return a callable",
        ),
    ],
)
def test_invalid_factory_contract_fails_before_rollout(
    tmp_path: Path,
    components,
    source: str,
    error: type[Exception],
    message: str,
) -> None:
    (tmp_path / "policy.py").write_text(source, encoding="utf-8")
    with pytest.raises(error, match=message):
        build_evaluation_policy(
            _config(asset_paths={}),
            components.graph,
            scenario_digest="digest",
            device="cpu",
            policy_root=tmp_path,
        )


@pytest.mark.parametrize("target", ["missing", "directory"])
def test_missing_files_and_directories_fail_before_construction(
    tmp_path: Path, components, target: str
) -> None:
    source_path = "missing.py"
    if target == "directory":
        (tmp_path / "policy.py").mkdir()
        source_path = "policy.py"
    with pytest.raises(FileNotFoundError, match="regular file"):
        build_evaluation_policy(
            _config(source_path=source_path, asset_paths={}),
            components.graph,
            scenario_digest="digest",
            device="cpu",
            policy_root=tmp_path,
        )


def test_missing_asset_fails_before_factory_runs(tmp_path: Path, components) -> None:
    marker = tmp_path / "factory-ran"
    (tmp_path / "policy.py").write_text(
        "def build_policy(context, parameters, assets):\n"
        f"    open({str(marker)!r}, 'w').close()\n"
        "    return lambda state: None\n",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="asset"):
        build_evaluation_policy(
            _config(asset_paths={"missing": "missing.txt"}),
            components.graph,
            scenario_digest="digest",
            device="cpu",
            policy_root=tmp_path,
        )
    assert not marker.exists()


def test_asset_directory_fails_before_factory_runs(tmp_path: Path, components) -> None:
    (tmp_path / "policy.py").write_text(
        "def build_policy(context, parameters, assets):\n    return lambda state: None\n",
        encoding="utf-8",
    )
    (tmp_path / "asset").mkdir()
    with pytest.raises(FileNotFoundError, match="regular file"):
        build_evaluation_policy(
            _config(asset_paths={"asset": "asset"}),
            components.graph,
            scenario_digest="digest",
            device="cpu",
            policy_root=tmp_path,
        )


def test_source_and_asset_symlinks_fail_before_construction(
    tmp_path: Path, components
) -> None:
    actual_source = tmp_path / "actual.py"
    actual_source.write_text(
        "def build_policy(context, parameters, assets):\n    return lambda state: None\n",
        encoding="utf-8",
    )
    (tmp_path / "policy.py").symlink_to(actual_source)
    with pytest.raises(ValueError, match="symlinks"):
        build_evaluation_policy(
            _config(asset_paths={}),
            components.graph,
            scenario_digest="digest",
            device="cpu",
            policy_root=tmp_path,
        )

    (tmp_path / "policy.py").unlink()
    (tmp_path / "policy.py").write_text(actual_source.read_text(), encoding="utf-8")
    actual_asset = tmp_path / "actual.txt"
    actual_asset.write_text("value", encoding="utf-8")
    (tmp_path / "asset.txt").symlink_to(actual_asset)
    with pytest.raises(ValueError, match="symlinks"):
        build_evaluation_policy(
            _config(asset_paths={"asset": "asset.txt"}),
            components.graph,
            scenario_digest="digest",
            device="cpu",
            policy_root=tmp_path,
        )


def test_symlinked_parent_and_policy_root_fail(tmp_path: Path, components) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (real / "policy.py").write_text(
        "def build_policy(context, parameters, assets):\n    return lambda state: None\n",
        encoding="utf-8",
    )
    (tmp_path / "linked").symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        build_evaluation_policy(
            _config(source_path="linked/policy.py", asset_paths={}),
            components.graph,
            scenario_digest="digest",
            device="cpu",
            policy_root=tmp_path,
        )
    with pytest.raises(ValueError, match="policy root cannot be a symlink"):
        build_evaluation_policy(
            _config(asset_paths={}),
            components.graph,
            scenario_digest="digest",
            device="cpu",
            policy_root=tmp_path / "linked",
        )


def _validated_policy(result: object, components, *, device: str = "cpu") -> ValidatedPolicy:
    return ValidatedPolicy(
        policy=lambda _state: result,  # type: ignore[return-value]
        expected_num_actions=components.graph.num_actions,
        device=torch.device(device),
    )


def test_validated_policy_accepts_exact_action_contract(components) -> None:
    state = SimState.zeros(2, components.graph, 1, "cpu")
    actions = torch.zeros(2, components.graph.num_actions, dtype=torch.float32)
    assert _validated_policy(actions, components)(state) is actions


def test_validated_policy_rejects_wrong_action_type(components) -> None:
    state = SimState.zeros(2, components.graph, 1, "cpu")
    with pytest.raises(TypeError, match=r"exactly torch\.Tensor"):
        _validated_policy([[0.0]], components)(state)


def test_validated_policy_rejects_wrong_dtype(components) -> None:
    state = SimState.zeros(2, components.graph, 1, "cpu")
    actions = torch.zeros(2, components.graph.num_actions, dtype=torch.float64)
    with pytest.raises(ValueError, match=r"dtype torch\.float32"):
        _validated_policy(actions, components)(state)


@pytest.mark.parametrize("shape", [(2,), (1, 1), (2, 1, 1)])
def test_validated_policy_rejects_wrong_shape(
    components, shape: tuple[int, ...]
) -> None:
    state = SimState.zeros(2, components.graph, 1, "cpu")
    actions = torch.zeros(shape, dtype=torch.float32)
    with pytest.raises(ValueError, match="must have shape"):
        _validated_policy(actions, components)(state)


def test_validated_policy_uses_batch_size_captured_before_local_code_runs(
    components,
) -> None:
    state = SimState.zeros(2, components.graph, 1, "cpu")

    def mutating_policy(policy_state: SimState) -> torch.Tensor:
        policy_state.inventory = policy_state.inventory[:1]
        return torch.zeros(
            1,
            components.graph.num_actions,
            dtype=torch.float32,
        )

    policy = ValidatedPolicy(
        policy=mutating_policy,
        expected_num_actions=components.graph.num_actions,
        device=torch.device("cpu"),
    )

    with pytest.raises(
        ValueError,
        match=rf"must have shape \(2, {components.graph.num_actions}\)",
    ):
        policy(state)


def test_validated_policy_rejects_wrong_device(components) -> None:
    state = SimState.zeros(2, components.graph, 1, "cpu")
    actions = torch.zeros(
        2, components.graph.num_actions, dtype=torch.float32, device="meta"
    )
    with pytest.raises(ValueError, match="actions must be on the simulator device cpu"):
        _validated_policy(actions, components)(state)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")])
def test_validated_policy_rejects_non_finite_actions(
    components, invalid: float
) -> None:
    state = SimState.zeros(2, components.graph, 1, "cpu")
    actions = torch.zeros(2, components.graph.num_actions, dtype=torch.float32)
    actions[0, 0] = invalid
    with pytest.raises(RuntimeError, match="finite"):
        _validated_policy(actions, components)(state)


def test_validated_policy_rejects_negative_requests(components) -> None:
    state = SimState.zeros(2, components.graph, 1, "cpu")
    actions = torch.zeros(2, components.graph.num_actions, dtype=torch.float32)
    actions[0, 0] = -1
    with pytest.raises(RuntimeError, match="nonnegative"):
        _validated_policy(actions, components)(state)


@pytest.mark.parametrize("mutation_time", ["factory", "policy"])
def test_validated_policy_uses_action_width_captured_before_local_code_runs(
    tmp_path: Path, components, mutation_time: str
) -> None:
    original_num_actions = components.graph.num_actions
    assert original_num_actions != 1
    mutation = "context.graph.num_actions = 1" if mutation_time == "factory" else ""
    policy_mutation = (
        "        context.graph.num_actions = 1\n" if mutation_time == "policy" else ""
    )
    (tmp_path / "policy.py").write_text(
        f"""
import torch

def build_policy(context, parameters, assets):
    {mutation}
    def policy(state):
{policy_mutation}        return torch.zeros(
            (state.inventory.shape[0], context.graph.num_actions),
            dtype=torch.float32,
            device=context.device,
        )
    return policy
""".lstrip(),
        encoding="utf-8",
    )

    try:
        policy = build_evaluation_policy(
            _config(asset_paths={}),
            components.graph,
            scenario_digest="digest",
            device="cpu",
            policy_root=tmp_path,
        )
        state = SimState.zeros(1, components.graph, 1, "cpu")
        with pytest.raises(
            ValueError,
            match=rf"must have shape \(1, {original_num_actions}\)",
        ):
            policy(state)
    finally:
        components.graph.num_actions = original_num_actions


def test_evaluation_factory_preserves_baseline_ss_policy_behavior(components) -> None:
    config = BaselineSSPolicyConfig(kind="baseline_ss_policy")
    policy = build_evaluation_policy(
        config,
        components.graph,
        scenario_digest=components.scenario.digest,
        device="cpu",
    )
    assert isinstance(policy, BaselineSSPolicy)


def test_evaluation_factory_rejects_missing_root_and_unknown_config(components) -> None:
    with pytest.raises(ValueError, match="policy_root is required"):
        build_evaluation_policy(
            _config(asset_paths={}),
            components.graph,
            scenario_digest="digest",
            device="cpu",
        )
    with pytest.raises(TypeError, match="policy config must be"):
        build_evaluation_policy(  # type: ignore[arg-type]
            object(),
            components.graph,
            scenario_digest="digest",
            device="cpu",
        )
