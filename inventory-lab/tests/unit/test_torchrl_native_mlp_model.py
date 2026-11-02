# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the TorchRL-native MLP model factory."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

EXAMPLE_MODEL = Path(__file__).resolve().parents[3] / "examples" / "mlp" / "policy" / "model.py"
EXAMPLE_MLP_ROOT = EXAMPLE_MODEL.parents[1]


def _load_model_module() -> object:
    pytest.importorskip("torchrl")
    spec = importlib.util.spec_from_file_location(
        "torchrl_native_mlp_model_under_test",
        EXAMPLE_MODEL,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {EXAMPLE_MODEL}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module


def _load_bundle_module() -> object:
    pytest.importorskip("torchrl")
    sys.path.insert(0, str(EXAMPLE_MLP_ROOT))
    try:
        return __import__("policy.bundle", fromlist=["bundle"])
    finally:
        sys.path.remove(str(EXAMPLE_MLP_ROOT))


def _load_train_module() -> object:
    pytest.importorskip("torchrl")
    sys.path.insert(0, str(EXAMPLE_MLP_ROOT))
    try:
        spec = importlib.util.spec_from_file_location(
            "torchrl_native_mlp_train_repair_under_test",
            EXAMPLE_MLP_ROOT / "train.py",
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load native MLP train module")
        module = importlib.util.module_from_spec(spec)
        sys.modules[str(spec.name)] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(EXAMPLE_MLP_ROOT))


def _load_evaluate_module() -> object:
    pytest.importorskip("torchrl")
    sys.path.insert(0, str(EXAMPLE_MLP_ROOT))
    try:
        spec = importlib.util.spec_from_file_location(
            "torchrl_native_mlp_evaluate_repair_under_test",
            EXAMPLE_MLP_ROOT / "evaluate.py",
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load native MLP evaluate module")
        module = importlib.util.module_from_spec(spec)
        sys.modules[str(spec.name)] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(EXAMPLE_MLP_ROOT))


def _load_ss_evaluate_module() -> object:
    path = EXAMPLE_MLP_ROOT.parent / "ss" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("baseline_ss_evaluate_runtime_repair_under_test", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load baseline SS evaluate module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module


def test_shared_actor_critic_uses_one_bounded_global_log_std_vector() -> None:
    model = _load_model_module()
    shared = model.SharedActorCriticNetwork(  # pyright: ignore[reportAttributeAccessIssue]
        obs_dim=3,
        action_dim=2,
        hidden_sizes=(4,),
        activation="relu",
        log_std_min=-2.0,
        log_std_max=1.5,
    )
    with torch.no_grad():
        shared.log_std.copy_(torch.tensor([-100.0, 100.0]))

    loc, scale, value = shared(torch.randn(4, 3))

    assert loc.shape == (4, 2)
    assert scale.shape == (4, 2)
    assert value.shape == (4, 1)
    assert scale[:, 0].tolist() == pytest.approx([math.exp(-2.0)] * 4)
    assert scale[:, 1].tolist() == pytest.approx([math.exp(1.5)] * 4)


def test_shared_actor_critic_rejects_inverted_log_std_bounds() -> None:
    model = _load_model_module()

    with pytest.raises(ValueError, match="log_std_min"):
        model.SharedActorCriticNetwork(  # pyright: ignore[reportAttributeAccessIssue]
            obs_dim=3,
            action_dim=2,
            hidden_sizes=(4,),
            activation="relu",
            log_std_min=1.0,
            log_std_max=0.0,
        )


def test_actor_policy_state_includes_value_head_like_known_good() -> None:
    model = _load_model_module()
    actor_critic = model.make_actor_critic(  # pyright: ignore[reportAttributeAccessIssue]
        obs_dim=3,
        action_dim=2,
        hidden_sizes=(4,),
        activation="relu",
        device="cpu",
        log_std_min=-2.0,
        log_std_max=1.5,
    )

    state_keys = set(actor_critic.get_policy_operator().state_dict())

    assert any(key.endswith("shared.log_std") for key in state_keys)
    assert any(key.endswith("shared.loc_head.weight") for key in state_keys)
    assert any(key.endswith("shared.value_head.weight") for key in state_keys)


def test_bundle_scenario_validation_rejects_neural_caller_conflicts() -> None:
    from inventory_lab.config.policy import ActionConfig, ObservationConstructionConfig
    from inventory_lab.config.scenario import load_scenario_components
    from inventory_lab.envs.observations import POLICY_INPUT_FEATURE_ORDER

    bundle_module = _load_bundle_module()
    components = load_scenario_components("baseline", device="cpu")
    graph = components.graph
    bundle = {
        "schema_version": bundle_module.POLICY_BUNDLE_SCHEMA_VERSION,
        "policy_family": bundle_module.POLICY_FAMILY,
        "graph_name": graph.graph_name,
        "actor_state_dict": {},
        "model_config": {
            "obs_dim": 0,
            "action_dim": graph.num_actions,
            "hidden_sizes": [4],
            "activation": "relu",
            "log_std_min": None,
            "log_std_max": None,
        },
        "observation_config": ObservationConstructionConfig(time_scale_steps=90).model_dump(mode="json"),
        "observation_transform": None,
        "action_config": {
            "method": "softplus",
            "scale": 30.0,
            "round_to_int": True,
        },
        "policy_input_features": {
            "order": list(POLICY_INPUT_FEATURE_ORDER),
            "dimension": bundle_module._policy_input_feature_dim_for_graph(graph),  # pyright: ignore[reportAttributeAccessIssue]
        },
        "graph_contract": bundle_module._graph_contract_from_context(  # pyright: ignore[reportAttributeAccessIssue]
            SimpleNamespace(graph=graph)
        ),
    }
    bundle["model_config"]["obs_dim"] = bundle_module.compute_obs_dim(  # pyright: ignore[reportAttributeAccessIssue]
        graph, ObservationConstructionConfig(time_scale_steps=90)
    )
    bundle_module.validate_policy_bundle_for_scenario(
        bundle,
        scenario_components=components,
    )
    with pytest.raises(ValueError, match="action decoder conflicts"):
        bundle_module.validate_policy_bundle_for_scenario(
            bundle,
            scenario_components=components,
            action_decoder=ActionConfig(method="relu", scale=1.0),
        )

    altered = dict(bundle)
    altered_contract = dict(bundle["graph_contract"])
    altered_contract["action_sku"] = altered_contract["action_sku"].roll(1)
    altered["graph_contract"] = altered_contract
    with pytest.raises(ValueError, match="action_sku"):
        bundle_module.validate_policy_bundle_for_scenario(
            altered,
            scenario_components=components,
        )


@pytest.fixture
def valid_execution_bundle():
    from inventory_lab.config.policy import ObservationConstructionConfig
    from inventory_lab.config.scenario import load_scenario_components
    from inventory_lab.envs.observations import POLICY_INPUT_FEATURE_ORDER

    bundle_module = _load_bundle_module()
    components = load_scenario_components("baseline", device="cpu")
    graph = components.graph
    observation = ObservationConstructionConfig(time_scale_steps=90, normalize=True, clip=2.0)
    obs_dim = bundle_module.compute_obs_dim(graph, observation)  # pyright: ignore[reportAttributeAccessIssue]
    bundle = {
        "schema_version": bundle_module.POLICY_BUNDLE_SCHEMA_VERSION,
        "policy_family": bundle_module.POLICY_FAMILY,
        "graph_name": graph.graph_name,
        "actor_state_dict": {},
        "model_config": {
            "obs_dim": obs_dim,
            "action_dim": graph.num_actions,
            "hidden_sizes": [4],
            "activation": "relu",
            "log_std_min": -2.0,
            "log_std_max": 1.0,
        },
        "observation_config": observation.model_dump(mode="json"),
        "observation_transform": {
            "running_mean_std": {
                "mean": torch.zeros(obs_dim),
                "var": torch.ones(obs_dim),
                "count": torch.tensor(1.0),
                "eps": 1e-6,
            },
            "clip": {"low": -2.0, "high": 2.0},
        },
        "action_config": {
            "method": "softplus",
            "scale": 1.0,
            "round_to_int": True,
        },
        "policy_input_features": {
            "order": list(POLICY_INPUT_FEATURE_ORDER),
            "dimension": bundle_module._policy_input_feature_dim_for_graph(graph),  # pyright: ignore[reportAttributeAccessIssue]
        },
        "graph_contract": bundle_module._graph_contract_from_context(  # pyright: ignore[reportAttributeAccessIssue]
            SimpleNamespace(graph=graph)
        ),
    }
    bundle_module.validate_policy_bundle(bundle)
    assert bundle_module.POLICY_BUNDLE_SCHEMA_VERSION == 4

    return bundle_module, components, bundle


@pytest.fixture
def reject_before_allocation(valid_execution_bundle, monkeypatch):
    _, components, _ = valid_execution_bundle
    evaluate_module = _load_evaluate_module()
    from inventory_lab.config.evaluation import EvaluationProtocol
    from inventory_lab.config.runtime import RuntimeConfig, resolve_launcher_runtime

    allocations: list[str] = []
    monkeypatch.setattr(
        evaluate_module.NativeMLPPolicy,
        "from_checkpoint",
        lambda *args, **kwargs: allocations.append("actor"),
    )
    monkeypatch.setattr(
        evaluate_module,
        "run_scenario_evaluation",
        lambda **kwargs: allocations.append("environment"),
    )
    runtime = RuntimeConfig(device="cpu", num_envs=1)
    resolved = resolve_launcher_runtime(runtime, launcher_environment={})

    def assert_rejected_before_allocation(invalid: dict[str, object], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            evaluate_module.evaluate_serialized_policy(  # pyright: ignore[reportAttributeAccessIssue]
                scenario_components=components,
                runtime=runtime,
                resolved_runtime=resolved,
                evaluation_protocol=EvaluationProtocol(
                    num_episodes=1,
                    episode_seeds=[11],
                    metrics=["total_cost"],
                ),
                horizon=1,
                policy_bundle=invalid,
                stochastic=False,
            )
        assert allocations == []

    return assert_rejected_before_allocation


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        pytest.param(("legacy_policy",), None, "schema has unknown fields", id="unknown-top-level"),
        pytest.param(("model_config", "legacy_width"), 4, "model_config has unknown fields", id="unknown-model-field"),
        pytest.param(("model_config", "action_dim"), 38, "action_dim does not match its graph", id="action-dimension"),
        pytest.param(("model_config", "obs_dim"), 393, "obs_dim does not match its graph", id="observation-dimension"),
        pytest.param(("graph_name",), "different-graph", "graph_name does not match", id="graph-name"),
        pytest.param(
            ("graph_contract", "retailer_mask"),
            torch.ones(5, dtype=torch.int64),
            "must use torch.bool",
            id="mask-tensor-dtype",
        ),
        pytest.param(("graph_contract", "supplier_mask"), [1] * 5, "must contain Boolean", id="mask-list-type"),
        pytest.param(
            ("graph_contract", "retailer_indices"), [3.5, 4.0], "must contain integer indices", id="fractional-indices"
        ),
        pytest.param(("graph_contract", "edge_dst"), [[0]] * 7, "must contain integer indices", id="nested-indices"),
        pytest.param(("graph_contract", "edge_dst"), [0] * 6, "must have shape", id="index-shape"),
        pytest.param(("graph_contract", "action_edge"), [7] * 37, "out-of-range", id="edge-range"),
        pytest.param(("graph_contract", "action_sku"), [-1] * 37, "out-of-range", id="sku-range"),
        pytest.param(
            ("observation_config", "include_action_mask"),
            False,
            "observation_config has unknown fields",
            id="removed-observation-field",
        ),
        pytest.param(("observation_transform",), None, "observation_transform is required", id="missing-transform"),
        pytest.param(
            ("observation_transform", "clip"),
            {"low": -1.0, "high": 1.0},
            "does not match observation_config",
            id="mismatched-clip",
        ),
        pytest.param(
            ("observation_config", "normalize"), False, "running_mean_std is forbidden", id="forbidden-normalization"
        ),
        pytest.param(("observation_config", "clip"), None, "observation clip is forbidden", id="forbidden-clip"),
        pytest.param(
            ("observation_transform", "clip"),
            {"low": [[-1.0] * 392], "high": 1.0},
            "clip low has invalid shape",
            id="clip-matrix",
        ),
    ],
)
def test_invalid_bundle_field_rejected_before_allocation(
    valid_execution_bundle, reject_before_allocation, path, value, message
):
    _, _, bundle = valid_execution_bundle
    target = bundle
    for field in path[:-1]:
        target = target[field]
    target[path[-1]] = value
    reject_before_allocation(bundle, message)


@pytest.mark.parametrize("field", ["node_id_to_idx", "edge_id_to_idx", "sku_id_to_idx"])
@pytest.mark.parametrize("corruption", ["incomplete", "duplicate", "out-of-range"])
def test_bundle_identity_mapping_rejected(valid_execution_bundle, reject_before_allocation, field, corruption):
    module, _, bundle = valid_execution_bundle
    mapping = bundle["graph_contract"][field]
    first, second = tuple(mapping)[:2]
    if corruption == "incomplete":
        del mapping[first]
        message = "must contain"
    else:
        mapping[second] = mapping[first] if corruption == "duplicate" else len(mapping)
        message = "map uniquely"
    with pytest.raises(ValueError, match=message):
        module.validate_policy_bundle(bundle)
    reject_before_allocation(bundle, message)


@pytest.mark.parametrize("field", ["node_idx_to_name", "node_name_to_idx"])
@pytest.mark.parametrize("corruption", ["incomplete", "duplicate", "out-of-range", "boolean", "float"])
def test_bundle_name_mapping_rejected(valid_execution_bundle, reject_before_allocation, field, corruption):
    module, components, bundle = valid_execution_bundle
    mapping = bundle["graph_contract"][field]
    first, second = tuple(mapping)[:2]
    if corruption == "incomplete":
        del mapping[first]
    elif corruption == "duplicate":
        mapping[second] = mapping[first]
    elif corruption == "out-of-range":
        if field == "node_idx_to_name":
            mapping[components.graph.num_nodes] = mapping.pop(first)
        else:
            mapping[first] = components.graph.num_nodes
    elif field == "node_idx_to_name":
        mapping[True if corruption == "boolean" else 1.0] = mapping.pop(1)
    else:
        mapping[second] = True if corruption == "boolean" else 1.0
    if corruption in {"boolean", "float"}:
        message = "must use integer indices" if field == "node_idx_to_name" else "must map names to integer indices"
    elif field == "node_name_to_idx":
        message = "exact inverse"
    else:
        message = "unique names" if corruption == "duplicate" else "every node index"
    with pytest.raises(ValueError, match=message):
        module.validate_policy_bundle(bundle)
    reject_before_allocation(bundle, message)


@pytest.mark.parametrize("field", sorted(_load_bundle_module().GRAPH_CONTRACT_FIELDS))
def test_bundle_missing_graph_field(valid_execution_bundle, field):
    module, _, bundle = valid_execution_bundle
    del bundle["graph_contract"][field]
    with pytest.raises(ValueError, match="graph_contract is missing fields"):
        module.context_from_bundle(bundle, device=torch.device("cpu"))


@pytest.mark.parametrize("field", ["order", "dimension"])
def test_bundle_missing_feature_field(valid_execution_bundle, field):
    module, _, bundle = valid_execution_bundle
    del bundle["policy_input_features"][field]
    with pytest.raises(ValueError, match="policy_input_features is missing fields"):
        module.context_from_bundle(bundle, device=torch.device("cpu"))


@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        ("graph_contract", "retailer_count", 2, "graph_contract has unknown fields"),
        ("policy_input_features", "legacy_dimension", 1, "policy_input_features has unknown fields"),
        ("policy_input_features", "dimension", -1, "does not match its graph layout"),
    ],
)
def test_bundle_context_contract(valid_execution_bundle, section, field, value, message):
    module, _, bundle = valid_execution_bundle
    if field == "dimension":
        value = bundle[section][field] + 1
    bundle[section][field] = value
    with pytest.raises(ValueError, match=message):
        module.context_from_bundle(bundle, device=torch.device("cpu"))


@pytest.mark.parametrize("boundary", ["validate_policy_bundle", "policy_bundle_from_checkpoint"])
def test_bundle_rejects_old_schema(valid_execution_bundle, boundary):
    module, _, bundle = valid_execution_bundle
    bundle["schema_version"] = 3
    with pytest.raises(ValueError, match="schema_version must be 4"):
        getattr(module, boundary)(bundle)


@pytest.mark.parametrize(
    ("section", "field", "message"),
    [
        *[("action_config", field, "action_config is missing fields") for field in ("method", "scale", "round_to_int")],
        ("observation_transform", "running_mean_std", "running_mean_std is required"),
        ("observation_transform", "clip", "observation clip is required"),
        *[("model_config", field, "model_config is missing fields") for field in ("log_std_min", "log_std_max")],
    ],
)
def test_bundle_missing_execution_field(valid_execution_bundle, section, field, message):
    module, _, bundle = valid_execution_bundle
    del bundle[section][field]
    with pytest.raises(ValueError, match=message):
        module.validate_policy_bundle(bundle)


@pytest.mark.parametrize("scale", [0.0, float("inf"), float("nan"), 1e100, 1e-100])
def test_bundle_invalid_action_scale(valid_execution_bundle, scale):
    module, _, bundle = valid_execution_bundle
    bundle["action_config"]["scale"] = scale
    with pytest.raises(ValueError, match="action_config is invalid"):
        module.validate_policy_bundle(bundle)


@pytest.mark.parametrize("field", ["inventory_scale", "pipeline_scale", "lost_sales_scale"])
@pytest.mark.parametrize("scale", [0.0, -1.0, float("inf"), float("nan")])
def test_bundle_invalid_observation_scale(valid_execution_bundle, field, scale):
    module, _, bundle = valid_execution_bundle
    bundle["observation_config"][field] = scale
    with pytest.raises(ValueError, match="observation_config is invalid"):
        module.validate_policy_bundle(bundle)


@pytest.mark.parametrize("value", [0, -1, 1.0, 1.5, "1", True])
def test_bundle_invalid_time_scale(valid_execution_bundle, value):
    module, _, bundle = valid_execution_bundle
    bundle["observation_config"]["time_scale_steps"] = value
    with pytest.raises(ValueError, match="observation_config is invalid"):
        module.validate_policy_bundle(bundle)


@pytest.mark.parametrize("field", ["low", "high"])
@pytest.mark.parametrize("bound", [float("inf"), float("nan"), [0.0, float("nan")]])
def test_bundle_nonfinite_clip(valid_execution_bundle, field, bound):
    module, _, bundle = valid_execution_bundle
    bundle["observation_transform"]["clip"] = {"low": -1.0, "high": 1.0}
    bundle["observation_transform"]["clip"][field] = bound
    with pytest.raises(ValueError, match=f"clip {field} must be finite"):
        module.validate_policy_bundle(bundle)


@pytest.mark.parametrize("vector", [False, True])
def test_bundle_accepts_scalar_or_vector_clip(valid_execution_bundle, vector):
    module, _, bundle = valid_execution_bundle
    width = bundle["model_config"]["obs_dim"]
    bundle["observation_transform"]["clip"] = {
        "low": [-2.0] * width if vector else -2.0,
        "high": [2.0] * width if vector else 2.0,
    }
    module.validate_policy_bundle(bundle)


def test_bundle_forbids_unconfigured_transforms(valid_execution_bundle):
    module, _, bundle = valid_execution_bundle
    bundle["observation_config"]["normalize"] = False
    bundle["observation_config"]["clip"] = None
    with pytest.raises(ValueError, match="observation_transform is forbidden"):
        module.validate_policy_bundle(bundle)


@pytest.mark.parametrize("eps", [0.0, float("inf"), float("nan"), None])
def test_bundle_invalid_normalization_eps(valid_execution_bundle, eps):
    module, _, bundle = valid_execution_bundle
    running = bundle["observation_transform"]["running_mean_std"]
    if eps is None:
        del running["eps"]
        message = "running_mean_std is missing eps"
    else:
        running["eps"] = eps
        message = "normalization eps"
    with pytest.raises(ValueError, match=message):
        module.validate_policy_bundle(bundle)


@pytest.mark.parametrize("field", ["log_std_min", "log_std_max"])
def test_bundle_nonfinite_log_std(valid_execution_bundle, field):
    module, _, bundle = valid_execution_bundle
    bundle["model_config"][field] = float("inf")
    with pytest.raises(ValueError, match=f"{field} must be finite"):
        module.validate_policy_bundle(bundle)


def test_bundle_inverted_log_std(valid_execution_bundle):
    module, _, bundle = valid_execution_bundle
    bundle["model_config"]["log_std_min"] = 2.0
    bundle["model_config"]["log_std_max"] = 1.0
    with pytest.raises(ValueError, match="log_std_min must be <= log_std_max"):
        module.validate_policy_bundle(bundle)


@pytest.mark.parametrize(
    ("value", "length", "upper_bound", "message"),
    [
        ([0], 2, 3, "must have shape"),
        ([0, 3], 2, 3, "out-of-range"),
    ],
)
def test_raw_graph_indices_fail_before_tensor_materialization(
    monkeypatch: pytest.MonkeyPatch,
    value: list[int],
    length: int,
    upper_bound: int,
    message: str,
) -> None:
    bundle_module = _load_bundle_module()
    tensor_calls: list[object] = []

    def unexpected_tensor(*args: object, **kwargs: object) -> None:
        tensor_calls.append((args, kwargs))
        raise AssertionError("raw invalid sequence reached tensor construction")

    monkeypatch.setattr(bundle_module.torch, "tensor", unexpected_tensor)
    with pytest.raises(ValueError, match=message):
        bundle_module._validate_graph_tensor_encoding(  # pyright: ignore[reportAttributeAccessIssue]
            {"edge_dst": value},
            key="edge_dst",
            length=length,
            kind="index",
            upper_bound=upper_bound,
        )
    assert tensor_calls == []


def test_version_4_bundle_round_trip(tmp_path: Path) -> None:
    from tensordict import TensorDict

    from inventory_lab.config.policy import ActionConfig, ObservationConstructionConfig
    from inventory_lab.config.scenario import load_scenario_components
    from inventory_lab.envs import compute_obs_dim
    from inventory_lab.training.normalization import normalize_and_clip_transform_from_state

    bundle_module = _load_bundle_module()
    graph = load_scenario_components("baseline", device="cpu").graph
    observation = ObservationConstructionConfig(time_scale_steps=90, normalize=True, clip=2.0)
    context = bundle_module.PolicyBundleContext(
        graph=graph,
        observation_config=observation,
        action_config=ActionConfig(),
        obs_dim=compute_obs_dim(graph, observation),
        action_dim=graph.num_actions,
        hidden_sizes=(4,),
        activation="relu",
        log_std_min=None,
        log_std_max=None,
    )
    bundle = bundle_module.policy_bundle_from_checkpoint(
        {
            "collector": {
                "policy_state_dict": {"weight": torch.ones(1)},
                "env_state_dict": {
                    "observation_normalizer._extra_state": {
                        "normalization": "running_mean_std",
                        "in_keys": ["observation"],
                        "initialized": torch.tensor(True),
                        "mean": torch.arange(context.obs_dim, dtype=torch.float32),
                        "var": torch.ones(context.obs_dim),
                        "count": torch.tensor(7.0),
                        "eps": 1e-6,
                    }
                },
            }
        },
        context=context,
    )
    path = bundle_module.save_policy_bundle(bundle, tmp_path / "policy.pt")

    loaded = bundle_module.load_checkpoint(path)
    bundle_module.validate_policy_bundle(loaded)
    loaded_context = bundle_module.context_from_bundle(
        loaded,
        device=torch.device("cpu"),
    )

    assert loaded["schema_version"] == 4
    assert loaded["observation_config"] == observation.model_dump(mode="json")
    assert loaded["action_config"] == ActionConfig().model_dump(mode="json")
    assert loaded["policy_input_features"]["dimension"] == bundle_module._policy_input_feature_dim_for_graph(  # pyright: ignore[reportAttributeAccessIssue]
        graph
    )
    assert loaded["observation_transform"]["running_mean_std"]["count"] == 7.0
    assert loaded["observation_transform"]["clip"]["low"] == -2.0
    assert loaded["observation_transform"]["clip"]["high"] == 2.0
    assert loaded_context.observation_config == observation
    assert loaded_context.action_config == ActionConfig()
    assert loaded_context.obs_dim == context.obs_dim

    transform = normalize_and_clip_transform_from_state(
        loaded["observation_transform"],
        in_key="observation",
        feature_ndim=1,
        device=torch.device("cpu"),
    )
    assert transform is not None
    raw = torch.arange(context.obs_dim, dtype=torch.float32) + 4.0
    transformed = transform(TensorDict({"observation": raw.unsqueeze(0)}, batch_size=[1]))["observation"]
    expected = torch.clamp(
        (raw - torch.arange(context.obs_dim, dtype=torch.float32)) / torch.sqrt(torch.ones(context.obs_dim) + 1e-6),
        -2.0,
        2.0,
    )
    torch.testing.assert_close(transformed.squeeze(0), expected)


def test_bundle_export_rejects_missing_required_normalization_state() -> None:
    from inventory_lab.config.policy import ActionConfig, ObservationConstructionConfig
    from inventory_lab.config.scenario import load_scenario_components
    from inventory_lab.envs import compute_obs_dim

    bundle_module = _load_bundle_module()
    graph = load_scenario_components("baseline", device="cpu").graph
    observation = ObservationConstructionConfig(time_scale_steps=90, normalize=True)
    context = bundle_module.PolicyBundleContext(
        graph=graph,
        observation_config=observation,
        action_config=ActionConfig(),
        obs_dim=compute_obs_dim(graph, observation),
        action_dim=graph.num_actions,
        hidden_sizes=(4,),
        activation="relu",
        log_std_min=None,
        log_std_max=None,
    )

    with pytest.raises(ValueError, match="observation_transform is required"):
        bundle_module.policy_bundle_from_checkpoint(
            {"collector": {"policy_state_dict": {"weight": torch.ones(1)}}},
            context=context,
        )


@pytest.mark.parametrize("time_scale_steps", [True, 1.0, "1", 0, -1])
def test_policy_yaml_requires_strict_positive_time_scale(
    tmp_path: Path,
    time_scale_steps: object,
) -> None:
    import yaml

    from inventory_lab.config.policy import FreshMLPPolicyConfig

    train_module = _load_train_module()
    path = tmp_path / "policy.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "kind": "fresh_mlp",
                "architecture": {
                    "family": "mlp",
                    "hidden_sizes": [4],
                    "activation": "relu",
                },
                "observation": {"time_scale_steps": time_scale_steps},
                "action_decoder": {
                    "method": "softplus",
                    "scale": 1.0,
                    "round_to_int": True,
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="time_scale_steps"):
        train_module._load_model(path, FreshMLPPolicyConfig)  # pyright: ignore[reportAttributeAccessIssue]


def test_scenario_training_keeps_tracking_and_artifact_destinations_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inventory_lab.config.policy import (
        ActionConfig,
        FreshMLPPolicyConfig,
        ObservationConstructionConfig,
    )
    from inventory_lab.config.runtime import RuntimeConfig, resolve_launcher_runtime
    from inventory_lab.config.scenario import load_scenario_components
    from inventory_lab.config.training import (
        OptimizerConfig,
        PolicyArchConfig,
        PPOTrainingParams,
        TrainingProtocol,
    )

    train_module = _load_train_module()
    logger_calls: list[dict[str, object]] = []

    def record_logger_call(**kwargs: object) -> None:
        logger_calls.append(kwargs)

    monkeypatch.setattr(train_module, "create_torchrl_logger", record_logger_call)
    runtime = RuntimeConfig(device="cpu", num_envs=2)
    resolved = resolve_launcher_runtime(runtime, launcher_environment={})
    policy = FreshMLPPolicyConfig(
        architecture=PolicyArchConfig(family="mlp", hidden_sizes=[4], activation="tanh"),
        observation=ObservationConstructionConfig(time_scale_steps=2),
        action_decoder=ActionConfig(method="softplus", scale=1.0),
    )
    protocol = TrainingProtocol(
        optimizer=OptimizerConfig(name="adam", lr=1e-3),
        training=PPOTrainingParams(
            total_steps=2,
            rollout_length=1,
            minibatch_size=2,
            update_epochs=1,
            gamma=0.99,
            gae_lambda=0.95,
            clip_ratio=0.2,
            value_loss_coef=0.5,
            entropy_coef=0.0,
        ),
    )

    train_module.train_scenario(  # pyright: ignore[reportAttributeAccessIssue]
        scenario_components=load_scenario_components("baseline", device="cpu"),
        resolved_runtime=resolved,
        base_seed=7,
        horizon=2,
        policy=policy,
        training_protocol=protocol,
        tracking=train_module.TrackingProtocol.model_validate(
            {"backends": [{"kind": "tensorboard", "log_dir": str(tmp_path / "tracking")}]}
        ),
        output_dir=str(tmp_path / "artifacts"),
    )

    assert len(logger_calls) == 1
    assert logger_calls[0]["rank"] == 0
    assert "log_dir" not in logger_calls[0]
    tracking_config = logger_calls[0]["config"]
    assert tracking_config.backends[0].log_dir == str(tmp_path / "tracking")


def test_example_tracking_stays_on_rank_zero(tmp_path: Path) -> None:
    pytest.importorskip("tensorboard")
    train_module = _load_train_module()
    config = train_module.TrackingProtocol.model_validate(
        {"backends": [{"kind": "tensorboard", "log_dir": str(tmp_path / "tracking")}]}
    )
    assert train_module.create_torchrl_logger(config=config, run_name="test", rank=1) is None

    logger = train_module.create_torchrl_logger(config=config, run_name="test", rank=0)
    assert logger is not None
    logger.log_scalar("reward", 1.0, step=1)
    logger.close()
    assert list(tmp_path.rglob("events.out.tfevents.*"))


def test_example_tracking_rejects_removed_backend() -> None:
    train_module = _load_train_module()
    with pytest.raises(ValueError):
        train_module.TrackingProtocol.model_validate(
            {"backends": [{"kind": "mlflow", "tracking_uri": "sqlite:///mlflow.db"}]}
        )


def test_serialized_scenario_evaluation_validates_bundle_then_executes() -> None:
    from inventory_lab.config.evaluation import EvaluationProtocol
    from inventory_lab.config.policy import ObservationConstructionConfig
    from inventory_lab.config.runtime import RuntimeConfig, resolve_launcher_runtime
    from inventory_lab.config.scenario import load_scenario_components
    from inventory_lab.envs import compute_obs_dim
    from inventory_lab.envs.observations import POLICY_INPUT_FEATURE_ORDER

    bundle_module = _load_bundle_module()
    model_module = _load_model_module()
    evaluate_module = _load_evaluate_module()
    components = load_scenario_components("baseline", device="cpu")
    graph = components.graph
    observation = ObservationConstructionConfig(time_scale_steps=1)
    obs_dim = compute_obs_dim(graph, observation)
    actor = model_module.make_actor_critic(  # pyright: ignore[reportAttributeAccessIssue]
        obs_dim=obs_dim,
        action_dim=graph.num_actions,
        hidden_sizes=[4],
        activation="tanh",
        device="cpu",
    ).get_policy_operator()
    context = SimpleNamespace(graph=graph)
    bundle = {
        "schema_version": bundle_module.POLICY_BUNDLE_SCHEMA_VERSION,
        "policy_family": bundle_module.POLICY_FAMILY,
        "graph_name": graph.graph_name,
        "actor_state_dict": actor.state_dict(),
        "model_config": {
            "obs_dim": obs_dim,
            "action_dim": graph.num_actions,
            "hidden_sizes": [4],
            "activation": "tanh",
            "log_std_min": None,
            "log_std_max": None,
        },
        "observation_config": observation.model_dump(mode="json"),
        "observation_transform": None,
        "action_config": {
            "method": "softplus",
            "scale": 1.0,
            "round_to_int": True,
        },
        "policy_input_features": {
            "order": list(POLICY_INPUT_FEATURE_ORDER),
            "dimension": bundle_module._policy_input_feature_dim_for_graph(graph),  # pyright: ignore[reportAttributeAccessIssue]
        },
        "graph_contract": bundle_module._graph_contract_from_context(context),  # pyright: ignore[reportAttributeAccessIssue]
    }
    runtime = RuntimeConfig(device="cpu", num_envs=1)
    resolved = resolve_launcher_runtime(runtime, launcher_environment={})

    result = evaluate_module.evaluate_serialized_policy(  # pyright: ignore[reportAttributeAccessIssue]
        scenario_components=components,
        runtime=runtime,
        resolved_runtime=resolved,
        evaluation_protocol=EvaluationProtocol(
            num_episodes=1,
            episode_seeds=[11],
            metrics=["total_cost"],
        ),
        horizon=1,
        policy_bundle=bundle,
        stochastic=False,
    )

    assert len(result.episode_records) == 1


def _distributed_runtime() -> tuple[object, object]:
    from inventory_lab.config.runtime import RuntimeConfig, resolve_launcher_runtime
    from inventory_lab.distributed import DistInfo

    runtime = RuntimeConfig(device="cuda", num_envs=4, world_size=2)
    resolved = resolve_launcher_runtime(
        runtime,
        launcher_environment={"RANK": "1", "LOCAL_RANK": "1", "WORLD_SIZE": "2"},
    )
    return resolved, DistInfo(rank=1, world_size=2, local_rank=1, is_distributed=True)


def test_standalone_evaluation_entrypoints_initialize_once_and_pass_dist_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved, dist_info = _distributed_runtime()
    protocol = SimpleNamespace(validate_for_execution=lambda **kwargs: None)

    mlp = _load_evaluate_module()
    mlp_args = SimpleNamespace(
        scenario="baseline",
        checkpoint="bundle.pt",
        device="cuda",
        num_envs=4,
        world_size=2,
        horizon=2,
        base_seed=7,
        evaluation_protocol="evaluation.yaml",
        output_dir="output",
        trajectories=False,
        stochastic=True,
        deterministic=False,
        validate_only=False,
    )
    mlp_init_calls: list[object] = []
    mlp_evaluate_calls: list[dict[str, object]] = []
    monkeypatch.setattr(mlp, "build_parser", lambda: SimpleNamespace(parse_args=lambda: mlp_args))
    monkeypatch.setattr(mlp, "resolve_launcher_runtime", lambda runtime: resolved)
    monkeypatch.setattr(
        mlp,
        "init_resolved_runtime",
        lambda value: mlp_init_calls.append(value) or dist_info,
    )
    monkeypatch.setattr(mlp, "_load_model", lambda *args: protocol)
    monkeypatch.setattr(mlp, "load_scenario_components", lambda *args, **kwargs: object())
    monkeypatch.setattr(mlp, "load_checkpoint", lambda path: {})
    monkeypatch.setattr(mlp, "validate_policy_bundle_for_scenario", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        mlp,
        "evaluate_serialized_policy",
        lambda **kwargs: mlp_evaluate_calls.append(kwargs),
    )

    mlp.main()

    assert mlp_init_calls == [resolved]
    assert mlp_evaluate_calls[0]["dist_info"] == dist_info

    ss = _load_ss_evaluate_module()
    ss_args = SimpleNamespace(
        scenario="baseline",
        policy_config="policy.yaml",
        device="cuda",
        num_envs=4,
        world_size=2,
        horizon=2,
        base_seed=7,
        evaluation_protocol="evaluation.yaml",
        output_dir="output",
        trajectories=False,
        validate_only=False,
    )
    ss_init_calls: list[object] = []
    ss_evaluate_calls: list[dict[str, object]] = []
    monkeypatch.setattr(ss, "build_parser", lambda: SimpleNamespace(parse_args=lambda: ss_args))
    monkeypatch.setattr(ss, "resolve_launcher_runtime", lambda runtime: resolved)
    monkeypatch.setattr(
        ss,
        "init_resolved_runtime",
        lambda value: ss_init_calls.append(value) or dist_info,
    )
    monkeypatch.setattr(ss, "_load_model", lambda *args: protocol)
    monkeypatch.setattr(
        ss,
        "load_scenario_components",
        lambda *args, **kwargs: SimpleNamespace(graph=object()),
    )
    monkeypatch.setattr(ss, "build_policy", lambda *args: object())
    monkeypatch.setattr(
        ss,
        "run_scenario_evaluation",
        lambda **kwargs: ss_evaluate_calls.append(kwargs) or object(),
    )

    ss.main()

    assert ss_init_calls == [resolved]
    assert ss_evaluate_calls[0]["dist_info"] == dist_info


def test_training_entrypoint_initializes_once_and_reuses_dist_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_module = _load_train_module()
    resolved, dist_info = _distributed_runtime()
    protocol = SimpleNamespace(
        training=SimpleNamespace(minibatch_size=2),
        validate_for_execution=lambda **kwargs: None,
    )
    init_calls: list[object] = []
    train_calls: list[dict[str, object]] = []
    evaluate_calls: list[dict[str, object]] = []
    monkeypatch.setattr(train_module, "resolve_launcher_runtime", lambda *args, **kwargs: resolved)
    monkeypatch.setattr(
        train_module,
        "init_resolved_runtime",
        lambda value: init_calls.append(value) or dist_info,
    )
    monkeypatch.setattr(train_module, "_load_model", lambda *args: protocol)
    monkeypatch.setattr(train_module, "load_scenario_components", lambda *args, **kwargs: object())
    monkeypatch.setattr(train_module, "train_scenario", lambda **kwargs: train_calls.append(kwargs))
    monkeypatch.setitem(
        sys.modules,
        "evaluate",
        SimpleNamespace(evaluate_serialized_policy=lambda **kwargs: evaluate_calls.append(kwargs)),
    )

    train_module.train(  # pyright: ignore[reportAttributeAccessIssue]
        train_module.TrainConfig(  # pyright: ignore[reportAttributeAccessIssue]
            scenario="baseline",
            policy_config="policy.yaml",
            device="cuda",
            num_envs=4,
            world_size=2,
            horizon=2,
            base_seed=7,
            training_protocol="training.yaml",
            post_training_evaluation_protocol="evaluation.yaml",
            output_dir="output",
        )
    )

    assert init_calls == [resolved]
    assert train_calls[0]["dist_info"] == dist_info
    assert evaluate_calls[0]["dist_info"] == dist_info


def test_stochastic_serialized_policy_actions_are_seeded_by_base_seed_and_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluate_module = _load_evaluate_module()
    resolved, dist_info = _distributed_runtime()

    class StochasticPolicy:
        def __call__(self, state: object) -> torch.Tensor:
            return torch.rand(4)

    monkeypatch.setattr(evaluate_module, "load_checkpoint", lambda value: {})
    monkeypatch.setattr(evaluate_module, "policy_bundle_digest", lambda value: "0" * 64)
    monkeypatch.setattr(
        evaluate_module,
        "validate_policy_bundle_for_scenario",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        evaluate_module.NativeMLPPolicy,
        "from_checkpoint",
        staticmethod(lambda *args, **kwargs: StochasticPolicy()),
    )
    monkeypatch.setattr(
        evaluate_module,
        "run_scenario_evaluation",
        lambda *, policy, **kwargs: [policy(None) for _ in range(3)],
    )

    def evaluate(seed: int) -> list[torch.Tensor]:
        return evaluate_module.evaluate_serialized_policy(  # pyright: ignore[reportAttributeAccessIssue]
            scenario_components=object(),
            runtime=resolved.runtime,
            resolved_runtime=resolved,
            evaluation_protocol=SimpleNamespace(episode_seeds=[101]),
            horizon=1,
            policy_bundle={},
            base_seed=seed,
            dist_info=dist_info,
            stochastic=True,
        )

    first = evaluate(7)
    repeated = evaluate(7)
    changed = evaluate(8)

    assert all(torch.equal(left, right) for left, right in zip(first, repeated, strict=True))
    assert any(not torch.equal(left, right) for left, right in zip(first, changed, strict=True))


def test_bundle_digest_known_framing_bytes(monkeypatch):
    import hashlib

    module = _load_bundle_module()
    # Explicit byte oracle, including integer versus string keys, sequence
    # normalization, Unicode JSON, and little-endian scalar tensor storage.
    tiny = {"x": torch.tensor(1.0), 1: (True, None, "é")}
    scalar_int = b"i\x00\x00\x00\x00\x00\x00\x00\x011"
    sequence = (
        b"q\x00\x00\x00\x00\x00\x00\x00\x27"
        b"b\x00\x00\x00\x00\x00\x00\x00\x04true"
        b"n\x00\x00\x00\x00\x00\x00\x00\x04null"
        b"s\x00\x00\x00\x00\x00\x00\x00\x04\"\xc3\xa9\""
    )
    tensor = (
        b"t\x00\x00\x00\x00\x00\x00\x00\x28"
        b"s\x00\x00\x00\x00\x00\x00\x00\x09\"float32\""
        b"q\x00\x00\x00\x00\x00\x00\x00\x00"
        b"r\x00\x00\x00\x00\x00\x00\x00\x04\x00\x00\x80\x3f"
    )
    expected = (
        b"m\x00\x00\x00\x00\x00\x00\x00\x77" + scalar_int + sequence
        + b"s\x00\x00\x00\x00\x00\x00\x00\x03\"x\"" + tensor
    )
    assert module._canonical_bundle_value(tiny) == expected
    # Isolate the digest envelope from schema validation; real bundles and
    # rejection at the public boundary are covered separately below.
    validated = []
    monkeypatch.setattr(module, "validate_policy_bundle", validated.append)
    assert module.policy_bundle_digest(tiny) == hashlib.sha256(
        b"inventory-lab/mlp-bundle\0" + scalar_int + expected
    ).hexdigest()
    assert validated == [tiny]


def test_bundle_digest_equivalent_content(valid_execution_bundle, tmp_path):
    module, _, bundle = valid_execution_bundle
    bundle["actor_state_dict"] = {"weight": torch.arange(6.0).reshape(2, 3)}
    original = module.policy_bundle_digest(bundle)

    def equivalent(value):
        if isinstance(value, dict):
            return {key: equivalent(item) for key, item in reversed(list(value.items()))}
        if isinstance(value, (list, tuple)):
            return tuple(equivalent(item) for item in value)
        if isinstance(value, torch.Tensor):
            if value.ndim == 2:
                result = value.T.contiguous().T
                assert not result.is_contiguous()
                return result
            return value.clone()
        return value

    reordered = equivalent(bundle)
    assert module.policy_bundle_digest(reordered) == original
    path = module.save_policy_bundle(reordered, tmp_path / "elsewhere.pt")
    assert module.policy_bundle_digest(module.load_checkpoint(path)) == original


@pytest.mark.parametrize("section", ["weights", "normalization", "clip", "action", "model", "observation", "graph"])
def test_bundle_digest_covers_semantic_content(valid_execution_bundle, section):
    module, _, bundle = valid_execution_bundle
    original = module.policy_bundle_digest(bundle)
    if section == "weights":
        bundle["actor_state_dict"]["weight"] = torch.ones(1)
    elif section == "normalization":
        bundle["observation_transform"]["running_mean_std"]["mean"].add_(1)
    elif section == "clip":
        bundle["observation_config"]["clip"] = 3.0
        bundle["observation_transform"]["clip"] = {"low": -3.0, "high": 3.0}
    elif section == "action":
        bundle["action_config"]["scale"] = 2.0
    elif section == "model":
        bundle["model_config"]["activation"] = "tanh"
    elif section == "observation":
        bundle["observation_config"]["time_scale_steps"] += 1
    else:
        bundle["graph_contract"]["compiled_graph_id"] += "-changed"
    assert module.policy_bundle_digest(bundle) != original


@pytest.mark.parametrize("value", [object(), {1, 2}, float("nan"), float("inf"), {("tuple",): 1}])
def test_bundle_digest_rejects_unsupported_values(valid_execution_bundle, value):
    module, _, bundle = valid_execution_bundle
    bundle["actor_state_dict"]["unsupported"] = value
    with pytest.raises((TypeError, ValueError)):
        module.policy_bundle_digest(bundle)


def test_bundle_digest_scalar_types_tensor_shapes_and_empty_storage():
    module = _load_bundle_module()
    values = [None, True, 1, 1.0, "1", [], {}, torch.tensor(1.0), torch.tensor([1.0]),
              torch.empty(0), torch.empty(0, 2), torch.empty(0, dtype=torch.float64)]
    encodings = [module._canonical_bundle_value(value) for value in values]
    assert len(set(encodings)) == len(values)
    assert module._canonical_bundle_value([1, 2]) != module._canonical_bundle_value([2, 1])
    assert module._canonical_bundle_value({1: "a"}) != module._canonical_bundle_value({"1": "a"})
