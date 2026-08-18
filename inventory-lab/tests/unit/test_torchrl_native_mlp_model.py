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


def _load_ppo_module() -> object:
    pytest.importorskip("torchrl")
    spec = importlib.util.spec_from_file_location(
        "torchrl_native_mlp_ppo_repair_under_test",
        EXAMPLE_MLP_ROOT / "ppo.py",
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load native MLP PPO module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module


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


def test_checkpoint_collective_runs_on_all_ranks_but_only_rank_zero_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inventory_lab.distributed import DistInfo

    ppo = _load_ppo_module()
    reductions: list[torch.Tensor] = []

    def reduce_flag(flag: torch.Tensor) -> torch.Tensor:
        reductions.append(flag)
        return flag * 2

    monkeypatch.setattr(ppo, "allreduce_sum", reduce_flag)
    writes: list[Path] = []
    monkeypatch.setattr(torch, "save", lambda _state, path: writes.append(Path(path)))
    callback_calls: list[int] = []

    for rank in (0, 1):
        saver = ppo.TrainerCheckpointSaver(  # pyright: ignore[reportAttributeAccessIssue]
            trainer=SimpleNamespace(state_dict=lambda: {"weight": torch.tensor([1.0])}),
            checkpoint_path=tmp_path / "trainer.pt",
            checkpoint_every_updates=1,
            updates=1,
            dist_info=DistInfo(
                rank=rank, world_size=2, local_rank=rank, is_distributed=True
            ),
            on_checkpoint_saved=lambda *_args, rank=rank: callback_calls.append(rank),
        )
        saver(optim_steps=0, loss_values=None)

    assert len(reductions) == 2
    assert writes == [tmp_path / "trainer.pt", tmp_path / "trainer_update_000001.pt"]
    assert callback_calls == [0]

    writes.clear()
    monkeypatch.setattr(ppo, "allreduce_sum", lambda flag: flag)
    saver = ppo.TrainerCheckpointSaver(  # pyright: ignore[reportAttributeAccessIssue]
        trainer=SimpleNamespace(state_dict=lambda: {"weight": torch.tensor([1.0])}),
        checkpoint_path=tmp_path / "trainer.pt",
        checkpoint_every_updates=1,
        updates=1,
        dist_info=DistInfo(rank=0, world_size=2, local_rank=0, is_distributed=True),
    )
    saver(optim_steps=0, loss_values=None)
    assert writes == []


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


def test_torchrl_logger_does_not_allocate_a_backend_on_nonzero_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from inventory_lab.config.tracking import TensorBoardConfig, TrackingConfig
    from inventory_lab.tracking import torchrl as tracking_module

    constructions: list[dict[str, object]] = []
    monkeypatch.setattr(
        tracking_module,
        "TensorboardLogger",
        lambda **kwargs: constructions.append(kwargs),
    )

    logger = tracking_module.create_torchrl_logger(
        config=TrackingConfig(
            tensorboard=TensorBoardConfig(enabled=True, log_dir="tracking")
        ),
        run_name="scenario",
        rank=1,
    )

    assert logger is None
    assert constructions == []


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
