"""Tests for the TorchRL-native MLP model factory."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

EXAMPLE_MODEL = Path(__file__).resolve().parents[2] / "examples" / "mlp" / "policy" / "model.py"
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
    spec = importlib.util.spec_from_file_location("dynamic_ss_evaluate_runtime_repair_under_test", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dynamic (s, S) evaluate module")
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


def test_bundle_validation_rejects_incomplete_or_invalid_execution_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from copy import deepcopy

    from inventory_lab.config.evaluation import EvaluationProtocol
    from inventory_lab.config.policy import ObservationConstructionConfig
    from inventory_lab.config.runtime import RuntimeConfig, resolve_launcher_runtime
    from inventory_lab.config.scenario import load_scenario_components
    from inventory_lab.envs.observations import POLICY_INPUT_FEATURE_ORDER

    bundle_module = _load_bundle_module()
    evaluate_module = _load_evaluate_module()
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

    unknown_top_level = deepcopy(bundle)
    unknown_top_level["legacy_policy"] = None
    assert_rejected_before_allocation(unknown_top_level, "schema has unknown fields")

    unknown_model_field = deepcopy(bundle)
    unknown_model_field["model_config"]["legacy_width"] = 4
    assert_rejected_before_allocation(unknown_model_field, "model_config has unknown fields")

    mismatched_action_dim = deepcopy(bundle)
    mismatched_action_dim["model_config"]["action_dim"] += 1
    assert_rejected_before_allocation(
        mismatched_action_dim,
        "action_dim does not match its graph",
    )

    mismatched_observation_dim = deepcopy(bundle)
    mismatched_observation_dim["model_config"]["obs_dim"] += 1
    assert_rejected_before_allocation(
        mismatched_observation_dim,
        "obs_dim does not match its graph",
    )

    malformed_graph_encodings = [
        ("retailer_mask", torch.ones(graph.num_nodes, dtype=torch.int64), "must use torch.bool"),
        ("supplier_mask", [1] * graph.num_nodes, "must contain Boolean"),
        ("retailer_indices", [3.5, 4.0], "must contain integer indices"),
        ("edge_dst", [[0]] * graph.num_edges, "must contain integer indices"),
        ("edge_dst", [0] * (graph.num_edges - 1), "must have shape"),
        ("action_edge", [graph.num_edges] * graph.num_actions, "out-of-range"),
        ("action_sku", [-1] * graph.num_actions, "out-of-range"),
    ]
    for field, value, message in malformed_graph_encodings:
        invalid = deepcopy(bundle)
        invalid["graph_contract"][field] = value
        assert_rejected_before_allocation(invalid, message)

    mapping_corruptions: list[tuple[str, dict[object, object], str]] = []
    for field in ("node_id_to_idx", "edge_id_to_idx", "sku_id_to_idx"):
        original = dict(bundle["graph_contract"][field])
        incomplete = dict(original)
        incomplete.pop(next(iter(incomplete)))
        mapping_corruptions.append((field, incomplete, "must contain"))
        duplicate = dict(original)
        first, second = tuple(duplicate)[:2]
        duplicate[second] = duplicate[first]
        mapping_corruptions.append((field, duplicate, "map uniquely"))
        out_of_range = dict(original)
        out_of_range[first] = len(original)
        mapping_corruptions.append((field, out_of_range, "map uniquely"))

    node_idx_to_name = dict(bundle["graph_contract"]["node_idx_to_name"])
    incomplete_idx_to_name = dict(node_idx_to_name)
    incomplete_idx_to_name.pop(next(iter(incomplete_idx_to_name)))
    mapping_corruptions.append(
        ("node_idx_to_name", incomplete_idx_to_name, "every node index")
    )
    duplicated_names = dict(node_idx_to_name)
    duplicated_names[1] = duplicated_names[0]
    mapping_corruptions.append(
        ("node_idx_to_name", duplicated_names, "unique names")
    )
    out_of_range_idx_to_name = dict(node_idx_to_name)
    out_of_range_idx_to_name[graph.num_nodes] = out_of_range_idx_to_name.pop(0)
    mapping_corruptions.append(
        ("node_idx_to_name", out_of_range_idx_to_name, "every node index")
    )
    for invalid_index in (True, 1.0):
        invalid_idx_to_name = dict(node_idx_to_name)
        invalid_idx_to_name[invalid_index] = invalid_idx_to_name.pop(1)
        mapping_corruptions.append(
            ("node_idx_to_name", invalid_idx_to_name, "must use integer indices")
        )

    node_name_to_idx = dict(bundle["graph_contract"]["node_name_to_idx"])
    incomplete_name_to_idx = dict(node_name_to_idx)
    incomplete_name_to_idx.pop(next(iter(incomplete_name_to_idx)))
    mapping_corruptions.append(
        ("node_name_to_idx", incomplete_name_to_idx, "exact inverse")
    )
    duplicated_name_indices = dict(node_name_to_idx)
    first_name, second_name = tuple(duplicated_name_indices)[:2]
    duplicated_name_indices[second_name] = duplicated_name_indices[first_name]
    mapping_corruptions.append(
        ("node_name_to_idx", duplicated_name_indices, "exact inverse")
    )
    out_of_range_name_to_idx = dict(node_name_to_idx)
    out_of_range_name_to_idx[first_name] = graph.num_nodes
    mapping_corruptions.append(
        ("node_name_to_idx", out_of_range_name_to_idx, "exact inverse")
    )
    for invalid_index in (True, 1.0):
        invalid_name_to_idx = dict(node_name_to_idx)
        invalid_name_to_idx[second_name] = invalid_index
        mapping_corruptions.append(
            (
                "node_name_to_idx",
                invalid_name_to_idx,
                "must map names to integer indices",
            )
        )

    for field, value, message in mapping_corruptions:
        invalid = deepcopy(bundle)
        invalid["graph_contract"][field] = value
        with pytest.raises(ValueError, match=message):
            bundle_module.validate_policy_bundle(invalid)
        assert_rejected_before_allocation(invalid, message)

    mismatched_graph_name = deepcopy(bundle)
    mismatched_graph_name["graph_name"] = "different-graph"
    assert_rejected_before_allocation(mismatched_graph_name, "graph_name does not match")

    for field in bundle_module.GRAPH_CONTRACT_FIELDS:
        missing_graph_field = deepcopy(bundle)
        del missing_graph_field["graph_contract"][field]
        with pytest.raises(ValueError, match="graph_contract is missing fields"):
            bundle_module.context_from_bundle(missing_graph_field, device=torch.device("cpu"))

    obsolete_graph_field = deepcopy(bundle)
    obsolete_graph_field["graph_contract"]["retailer_count"] = 2
    with pytest.raises(ValueError, match="graph_contract has unknown fields"):
        bundle_module.context_from_bundle(obsolete_graph_field, device=torch.device("cpu"))

    for field in bundle_module.POLICY_INPUT_FEATURE_FIELDS:
        missing_feature_field = deepcopy(bundle)
        del missing_feature_field["policy_input_features"][field]
        with pytest.raises(ValueError, match="policy_input_features is missing fields"):
            bundle_module.context_from_bundle(missing_feature_field, device=torch.device("cpu"))

    obsolete_feature_field = deepcopy(bundle)
    obsolete_feature_field["policy_input_features"]["legacy_dimension"] = 1
    with pytest.raises(ValueError, match="policy_input_features has unknown fields"):
        bundle_module.context_from_bundle(obsolete_feature_field, device=torch.device("cpu"))

    corrupt_feature_dimension = deepcopy(bundle)
    corrupt_feature_dimension["policy_input_features"]["dimension"] += 1
    with pytest.raises(ValueError, match="does not match its graph layout"):
        bundle_module.context_from_bundle(corrupt_feature_dimension, device=torch.device("cpu"))

    schema_3 = deepcopy(bundle)
    schema_3["schema_version"] = 3
    with pytest.raises(ValueError, match="schema_version must be 4"):
        bundle_module.validate_policy_bundle(schema_3)
    with pytest.raises(ValueError, match="schema_version must be 4"):
        bundle_module.policy_bundle_from_checkpoint(schema_3)

    removed_observation_field = deepcopy(bundle)
    removed_observation_field["observation_config"]["include_action_mask"] = False
    with pytest.raises(ValueError, match="observation_config has unknown fields"):
        bundle_module.validate_policy_bundle(removed_observation_field)

    for field in ("method", "scale", "round_to_int"):
        invalid = deepcopy(bundle)
        del invalid["action_config"][field]
        with pytest.raises(ValueError, match="action_config is missing fields"):
            bundle_module.validate_policy_bundle(invalid)

    for scale in (0.0, float("inf"), float("nan")):
        invalid = deepcopy(bundle)
        invalid["action_config"]["scale"] = scale
        with pytest.raises(ValueError, match="action_config is invalid"):
            bundle_module.validate_policy_bundle(invalid)

    for field in ("inventory_scale", "pipeline_scale", "lost_sales_scale"):
        for scale in (0.0, -1.0, float("inf"), float("nan")):
            invalid = deepcopy(bundle)
            invalid["observation_config"][field] = scale
            with pytest.raises(ValueError, match="observation_config is invalid"):
                bundle_module.validate_policy_bundle(invalid)

    for time_scale_steps in (0, -1, 1.0, 1.5, "1", True):
        invalid = deepcopy(bundle)
        invalid["observation_config"]["time_scale_steps"] = time_scale_steps
        with pytest.raises(ValueError, match="observation_config is invalid"):
            bundle_module.validate_policy_bundle(invalid)

    for field in ("low", "high"):
        for bound in (float("inf"), float("nan"), [0.0, float("nan")]):
            invalid = deepcopy(bundle)
            invalid["observation_transform"]["clip"] = {
                "low": -1.0,
                "high": 1.0,
            }
            invalid["observation_transform"]["clip"][field] = bound
            with pytest.raises(ValueError, match=f"clip {field} must be finite"):
                bundle_module.validate_policy_bundle(invalid)

    for low, high in ((-2.0, 2.0), ([-2.0] * obs_dim, [2.0] * obs_dim)):
        valid = deepcopy(bundle)
        valid["observation_transform"]["clip"] = {"low": low, "high": high}
        bundle_module.validate_policy_bundle(valid)

    missing_transform = deepcopy(bundle)
    missing_transform["observation_transform"] = None
    with pytest.raises(ValueError, match="observation_transform is required"):
        bundle_module.validate_policy_bundle(missing_transform)

    missing_running = deepcopy(bundle)
    del missing_running["observation_transform"]["running_mean_std"]
    with pytest.raises(ValueError, match="running_mean_std is required"):
        bundle_module.validate_policy_bundle(missing_running)

    missing_clip = deepcopy(bundle)
    del missing_clip["observation_transform"]["clip"]
    with pytest.raises(ValueError, match="observation clip is required"):
        bundle_module.validate_policy_bundle(missing_clip)

    mismatched_clip = deepcopy(bundle)
    mismatched_clip["observation_transform"]["clip"] = {"low": -1.0, "high": 1.0}
    with pytest.raises(ValueError, match="does not match observation_config"):
        bundle_module.validate_policy_bundle(mismatched_clip)

    no_transforms_configured = deepcopy(bundle)
    no_transforms_configured["observation_config"]["normalize"] = False
    no_transforms_configured["observation_config"]["clip"] = None
    with pytest.raises(ValueError, match="observation_transform is forbidden"):
        bundle_module.validate_policy_bundle(no_transforms_configured)

    normalization_not_configured = deepcopy(bundle)
    normalization_not_configured["observation_config"]["normalize"] = False
    with pytest.raises(ValueError, match="running_mean_std is forbidden"):
        bundle_module.validate_policy_bundle(normalization_not_configured)

    clip_not_configured = deepcopy(bundle)
    clip_not_configured["observation_config"]["clip"] = None
    with pytest.raises(ValueError, match="observation clip is forbidden"):
        bundle_module.validate_policy_bundle(clip_not_configured)

    invalid_matrix = deepcopy(bundle)
    invalid_matrix["observation_transform"]["clip"] = {
        "low": [[-1.0] * obs_dim],
        "high": 1.0,
    }
    with pytest.raises(ValueError, match="clip low has invalid shape"):
        bundle_module.validate_policy_bundle(invalid_matrix)

    for eps in (0.0, float("inf"), float("nan")):
        invalid = deepcopy(bundle)
        invalid["observation_transform"]["running_mean_std"]["eps"] = eps
        with pytest.raises(ValueError, match="normalization eps"):
            bundle_module.validate_policy_bundle(invalid)

    missing_eps = deepcopy(bundle)
    del missing_eps["observation_transform"]["running_mean_std"]["eps"]
    with pytest.raises(ValueError, match="running_mean_std is missing eps"):
        bundle_module.validate_policy_bundle(missing_eps)

    for field in ("log_std_min", "log_std_max"):
        missing = deepcopy(bundle)
        del missing["model_config"][field]
        with pytest.raises(ValueError, match="model_config is missing fields"):
            bundle_module.validate_policy_bundle(missing)

        nonfinite = deepcopy(bundle)
        nonfinite["model_config"][field] = float("inf")
        with pytest.raises(ValueError, match=f"{field} must be finite"):
            bundle_module.validate_policy_bundle(nonfinite)

    inverted = deepcopy(bundle)
    inverted["model_config"]["log_std_min"] = 2.0
    inverted["model_config"]["log_std_max"] = 1.0
    with pytest.raises(ValueError, match="log_std_min must be <= log_std_max"):
        bundle_module.validate_policy_bundle(inverted)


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
    from inventory_lab.config.tracking import (
        TensorBoardTrackingConfig,
        TrackingProtocol,
    )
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
        tracking=TrackingProtocol(backends=[TensorBoardTrackingConfig(log_dir=str(tmp_path / "tracking"))]),
        output_dir=str(tmp_path / "artifacts"),
    )

    assert len(logger_calls) == 1
    assert logger_calls[0]["rank"] == 0
    assert "log_dir" not in logger_calls[0]
    tracking_config = logger_calls[0]["config"]
    assert tracking_config.tensorboard.log_dir == str(tmp_path / "tracking")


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
