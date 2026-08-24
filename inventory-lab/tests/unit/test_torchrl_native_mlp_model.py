"""Tests for the TorchRL-native MLP model factory."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

EXAMPLE_MODEL = (
    Path(__file__).resolve().parents[2] / "examples" / "mlp" / "policy" / "model.py"
)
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
    spec = importlib.util.spec_from_file_location(
        "dynamic_ss_evaluate_runtime_repair_under_test", path
    )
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
    from inventory_lab.config.scenario import load_scenario_components
    from inventory_lab.config.training import ActionConfig
    from inventory_lab.envs import ObservationConfig
    from inventory_lab.envs.observations import POLICY_INPUT_FEATURE_ORDER

    bundle_module = _load_bundle_module()
    components = load_scenario_components("baseline", device="cpu")
    graph = components.graph
    bundle = {
        "schema_version": bundle_module.POLICY_BUNDLE_SCHEMA_VERSION,
        "policy_family": bundle_module.POLICY_FAMILY,
        "actor_state_dict": {},
        "model_config": {
            "obs_dim": 0,
            "action_dim": graph.num_actions,
            "hidden_sizes": [4],
            "activation": "relu",
            "log_std_min": None,
            "log_std_max": None,
        },
        "observation_config": ObservationConfig().__dict__,
        "action_config": {
            "method": "softplus",
            "scale": 30.0,
            "round_to_int": True,
        },
        "policy_input_features": {
            "order": list(POLICY_INPUT_FEATURE_ORDER),
            "dimension": 1,
        },
        "graph_contract": bundle_module._graph_contract_from_context(  # pyright: ignore[reportAttributeAccessIssue]
            SimpleNamespace(graph=graph)
        ),
    }
    bundle["model_config"]["obs_dim"] = bundle_module.compute_obs_dim(  # pyright: ignore[reportAttributeAccessIssue]
        graph, ObservationConfig()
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


def test_bundle_validation_rejects_incomplete_or_invalid_execution_contracts() -> None:
    from copy import deepcopy

    from inventory_lab.config.scenario import load_scenario_components
    from inventory_lab.envs import ObservationConfig
    from inventory_lab.envs.observations import POLICY_INPUT_FEATURE_ORDER

    bundle_module = _load_bundle_module()
    graph = load_scenario_components("baseline", device="cpu").graph
    observation = ObservationConfig()
    obs_dim = bundle_module.compute_obs_dim(graph, observation)  # pyright: ignore[reportAttributeAccessIssue]
    bundle = {
        "schema_version": bundle_module.POLICY_BUNDLE_SCHEMA_VERSION,
        "policy_family": bundle_module.POLICY_FAMILY,
        "actor_state_dict": {},
        "model_config": {
            "obs_dim": obs_dim,
            "action_dim": graph.num_actions,
            "hidden_sizes": [4],
            "activation": "relu",
            "log_std_min": -2.0,
            "log_std_max": 1.0,
        },
        "observation_config": observation.__dict__,
        "observation_transform": {
            "running_mean_std": {
                "mean": torch.zeros(obs_dim),
                "var": torch.ones(obs_dim),
                "count": torch.tensor(1.0),
                "eps": 1e-6,
            }
        },
        "action_config": {
            "method": "softplus",
            "scale": 1.0,
            "round_to_int": True,
        },
        "policy_input_features": {
            "order": list(POLICY_INPUT_FEATURE_ORDER),
            "dimension": 1,
        },
        "graph_contract": bundle_module._graph_contract_from_context(  # pyright: ignore[reportAttributeAccessIssue]
            SimpleNamespace(graph=graph)
        ),
    }
    bundle_module.validate_policy_bundle(bundle)
    assert bundle_module.POLICY_BUNDLE_SCHEMA_VERSION == 3

    version_2 = deepcopy(bundle)
    version_2["schema_version"] = 2
    with pytest.raises(ValueError, match="schema_version must be 3"):
        bundle_module.validate_policy_bundle(version_2)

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
            with pytest.raises(ValueError, match=f"{field} must be finite and positive"):
                bundle_module.validate_policy_bundle(invalid)

    for episode_length in (0, -1, 1.5, True):
        invalid = deepcopy(bundle)
        invalid["observation_config"]["episode_length"] = episode_length
        with pytest.raises(ValueError, match="episode_length must be a positive integer"):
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

    for low, high in ((-1.0, 1.0), ([-1.0] * obs_dim, [1.0] * obs_dim)):
        valid = deepcopy(bundle)
        valid["observation_transform"]["clip"] = {"low": low, "high": high}
        bundle_module.validate_policy_bundle(valid)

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


def test_version_3_bundle_round_trip(tmp_path: Path) -> None:
    from inventory_lab.config.scenario import load_scenario_components
    from inventory_lab.envs import ObservationConfig, compute_obs_dim
    from inventory_lab.envs.actions import NonNegativityMethod

    bundle_module = _load_bundle_module()
    graph = load_scenario_components("baseline", device="cpu").graph
    observation = ObservationConfig()
    context = bundle_module.PolicyBundleContext(
        graph=graph,
        obs_config=observation,
        action_method=NonNegativityMethod.SOFTPLUS,
        action_scale=30.0,
        action_round_to_int=True,
        obs_dim=compute_obs_dim(graph, observation),
        action_dim=graph.num_actions,
        hidden_sizes=(4,),
        activation="relu",
        log_std_min=None,
        log_std_max=None,
    )
    bundle = bundle_module.policy_bundle_from_checkpoint(
        {"collector": {"policy_state_dict": {"weight": torch.ones(1)}}},
        context=context,
    )
    path = bundle_module.save_policy_bundle(bundle, tmp_path / "policy.pt")

    loaded = bundle_module.load_checkpoint(path)
    bundle_module.validate_policy_bundle(loaded)
    loaded_context = bundle_module.context_from_bundle(
        loaded,
        device=torch.device("cpu"),
    )

    assert loaded["schema_version"] == 3
    assert loaded_context.obs_config == observation
    assert loaded_context.obs_dim == context.obs_dim


def test_scenario_training_keeps_tracking_and_artifact_destinations_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inventory_lab.config.policy import (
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
        ActionConfig,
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
        architecture=PolicyArchConfig(
            family="mlp", hidden_sizes=[4], activation="tanh"
        ),
        observation=ObservationConstructionConfig(),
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
        tracking=TrackingProtocol(
            backends=[
                TensorBoardTrackingConfig(log_dir=str(tmp_path / "tracking"))
            ]
        ),
        output_dir=str(tmp_path / "artifacts"),
    )

    assert len(logger_calls) == 1
    assert logger_calls[0]["rank"] == 0
    assert "log_dir" not in logger_calls[0]
    tracking_config = logger_calls[0]["config"]
    assert tracking_config.tensorboard.log_dir == str(tmp_path / "tracking")


def test_serialized_scenario_evaluation_validates_bundle_then_executes() -> None:
    from inventory_lab.config.evaluation import EvaluationProtocol
    from inventory_lab.config.runtime import RuntimeConfig, resolve_launcher_runtime
    from inventory_lab.config.scenario import load_scenario_components
    from inventory_lab.envs import ObservationConfig, compute_obs_dim
    from inventory_lab.envs.actions import NonNegativityMethod
    from inventory_lab.envs.observations import POLICY_INPUT_FEATURE_ORDER

    bundle_module = _load_bundle_module()
    model_module = _load_model_module()
    evaluate_module = _load_evaluate_module()
    components = load_scenario_components("baseline", device="cpu")
    graph = components.graph
    observation = ObservationConfig(episode_length=1)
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
        "actor_state_dict": actor.state_dict(),
        "model_config": {
            "obs_dim": obs_dim,
            "action_dim": graph.num_actions,
            "hidden_sizes": [4],
            "activation": "tanh",
            "log_std_min": None,
            "log_std_max": None,
        },
        "observation_config": observation.__dict__,
        "observation_transform": None,
        "action_config": {
            "method": NonNegativityMethod.SOFTPLUS.value,
            "scale": 1.0,
            "round_to_int": True,
        },
        "policy_input_features": {
            "order": list(POLICY_INPUT_FEATURE_ORDER),
            "dimension": 1,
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
    monkeypatch.setattr(
        train_module, "load_scenario_components", lambda *args, **kwargs: object()
    )
    monkeypatch.setattr(
        train_module, "train_scenario", lambda **kwargs: train_calls.append(kwargs)
    )
    monkeypatch.setitem(
        sys.modules,
        "evaluate",
        SimpleNamespace(
            evaluate_serialized_policy=lambda **kwargs: evaluate_calls.append(kwargs)
        ),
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
