"""Tests for caller-owned runtime and protocol models."""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError

from inventory_lab.config import (
    ActionConfig,
    EvaluationProtocol,
    FreshMLPPolicyConfig,
    ObservationConstructionConfig,
    RuntimeConfig,
    TrainingProtocol,
)
from inventory_lab.config.training import (
    OptimizerConfig,
    PolicyArchConfig,
    PPOTrainingParams,
)


def _training_protocol(minibatch_size: int = 16) -> TrainingProtocol:
    return TrainingProtocol(
        optimizer=OptimizerConfig(name="adam", lr=3e-4),
        training=PPOTrainingParams(
            total_steps=128,
            rollout_length=8,
            minibatch_size=minibatch_size,
            update_epochs=2,
            gamma=0.99,
            gae_lambda=0.95,
            clip_ratio=0.2,
            value_loss_coef=0.5,
            entropy_coef=0.01,
        ),
    )


def test_runtime_uses_global_batch_and_derives_local_batch() -> None:
    runtime = RuntimeConfig(device="cuda", num_envs=32, world_size=4)
    assert runtime.local_num_envs == 8


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"device": "cpu", "num_envs": 8, "world_size": 2}, "device='cuda'"),
        ({"device": "cuda:0", "num_envs": 8, "world_size": 2}, "device='cuda'"),
        ({"device": "cuda", "num_envs": 7, "world_size": 2}, "divisible"),
    ],
)
def test_runtime_rejects_invalid_distributed_shapes(data: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        RuntimeConfig.model_validate(data)


def test_evaluation_protocol_validates_window_and_nonempty_rank_shards() -> None:
    protocol = EvaluationProtocol(
        num_episodes=3,
        episode_seeds=[11, 12, 13],
        warmup_steps=3,
        measurement_steps=7,
        metrics=["total_cost"],
    )
    protocol.validate_for_execution(horizon=10, world_size=3)
    with pytest.raises(ValueError, match="must equal horizon"):
        protocol.validate_for_execution(horizon=9, world_size=3)
    with pytest.raises(ValueError, match="at least world_size"):
        protocol.validate_for_execution(horizon=10, world_size=4)


def test_evaluation_protocol_accepts_signed_int64_seed_boundaries() -> None:
    seeds = [0, 2**63 - 1]
    protocol = EvaluationProtocol(
        num_episodes=len(seeds),
        episode_seeds=seeds,
        metrics=["total_cost"],
    )

    seed_tensor = torch.tensor(protocol.episode_seeds, dtype=torch.long)

    assert seed_tensor.dtype == torch.long
    assert seed_tensor.tolist() == seeds


def test_evaluation_protocol_accepts_generator_with_signed_int64_seed_boundaries() -> None:
    seeds = [0, 2**63 - 1]
    protocol = EvaluationProtocol(
        num_episodes=len(seeds),
        episode_seeds=(seed for seed in seeds),
        metrics=["total_cost"],
    )

    seed_tensor = torch.tensor(protocol.episode_seeds, dtype=torch.long)

    assert seed_tensor.dtype == torch.long
    assert seed_tensor.tolist() == seeds


@pytest.mark.parametrize(
    "seed",
    [True, 1.0, "1", -1, 2**63],
    ids=[
        "boolean",
        "integral-float",
        "numeric-string",
        "negative",
        "above-signed-int64",
    ],
)
def test_evaluation_protocol_rejects_invalid_generator_seed_identities(
    seed: object,
) -> None:
    with pytest.raises(ValidationError, match="episode_seeds"):
        EvaluationProtocol.model_validate(
            {
                "num_episodes": 1,
                "episode_seeds": (item for item in [seed]),
                "metrics": ["total_cost"],
            }
        )


@pytest.mark.parametrize(
    "episode_seeds",
    [
        [2**63],
        [-1],
        [True],
        [1.0],
        ["1"],
        [1, 1],
    ],
    ids=[
        "above-signed-int64",
        "negative",
        "boolean",
        "integral-float",
        "numeric-string",
        "duplicate",
    ],
)
def test_evaluation_protocol_rejects_invalid_seed_identities(
    episode_seeds: list[object],
) -> None:
    with pytest.raises(ValidationError, match="episode_seeds"):
        EvaluationProtocol.model_validate(
            {
                "num_episodes": len(episode_seeds),
                "episode_seeds": episode_seeds,
                "metrics": ["total_cost"],
            }
        )


def test_zero_warmup_requires_the_maintained_full_horizon_window() -> None:
    implicit_full = EvaluationProtocol(
        num_episodes=1,
        episode_seeds=[11],
        metrics=["total_cost"],
    )
    explicit_full = implicit_full.model_copy(update={"measurement_steps": 10})
    partial = implicit_full.model_copy(update={"measurement_steps": 9})

    implicit_full.validate_for_execution(horizon=10, world_size=1)
    explicit_full.validate_for_execution(horizon=10, world_size=1)
    with pytest.raises(ValueError, match="must equal horizon"):
        partial.validate_for_execution(horizon=10, world_size=1)


def test_nonzero_warmup_rejects_undersized_measurement_window() -> None:
    protocol = EvaluationProtocol(
        num_episodes=1,
        episode_seeds=[11],
        warmup_steps=2,
        measurement_steps=3,
        metrics=["total_cost"],
    )

    with pytest.raises(ValueError, match="must equal horizon"):
        protocol.validate_for_execution(horizon=10, world_size=1)


def test_training_protocol_derives_local_minibatch() -> None:
    assert _training_protocol(16).local_minibatch_size(world_size=4) == 4
    with pytest.raises(ValueError, match="divisible"):
        _training_protocol(15).local_minibatch_size(world_size=4)


@pytest.mark.parametrize(
    "field",
    ["normalize_observations", "observation_clip", "log_std_min", "log_std_max"],
)
def test_training_protocol_rejects_policy_owned_fields(field: str) -> None:
    data = _training_protocol().model_dump()
    data["training"][field] = True if field == "normalize_observations" else 1.0
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        TrainingProtocol.model_validate(data)


@pytest.mark.parametrize(
    ("log_std_min", "log_std_max"),
    [
        (float("nan"), None),
        (None, float("inf")),
        (1.0, -1.0),
    ],
)
def test_fresh_mlp_policy_rejects_invalid_log_std_bounds(log_std_min: float | None, log_std_max: float | None) -> None:
    with pytest.raises(ValidationError, match="log_std"):
        FreshMLPPolicyConfig(
            architecture=PolicyArchConfig(family="mlp", hidden_sizes=[4], activation="tanh"),
            observation=ObservationConstructionConfig(time_scale_steps=90),
            action_decoder=ActionConfig(),
            log_std_min=log_std_min,
            log_std_max=log_std_max,
        )


def test_episode_count_is_independent_of_environment_batch() -> None:
    runtime = RuntimeConfig(device="cpu", num_envs=8)
    protocol = EvaluationProtocol(
        num_episodes=20_000,
        episode_seeds=list(range(20_000)),
        metrics=["total_cost"],
    )
    assert runtime.num_envs == 8
    assert protocol.num_episodes == 20_000


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("inventory_scale", float("nan")),
        ("pipeline_scale", float("inf")),
        ("lost_sales_scale", float("-inf")),
        ("clip", float("inf")),
        ("clip", 0.0),
    ],
)
def test_observation_construction_rejects_invalid_effective_floats(field: str, value: float) -> None:
    with pytest.raises(ValidationError, match=field):
        ObservationConstructionConfig.model_validate({field: value})


@pytest.mark.parametrize("value", [True, 1.0, "1", 0, -1])
def test_observation_time_scale_requires_a_strict_positive_integer(value: object) -> None:
    with pytest.raises(ValidationError, match="time_scale_steps"):
        ObservationConstructionConfig.model_validate({"time_scale_steps": value})


@pytest.mark.parametrize(
    "config",
    [
        ObservationConstructionConfig(time_scale_steps=90),
        ActionConfig(),
    ],
)
def test_policy_construction_value_objects_are_frozen(config: object) -> None:
    with pytest.raises(ValidationError, match="frozen"):
        config.__setattr__("unexpected", True)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("lr", float("nan")),
        ("lr", float("inf")),
        ("lr", float("-inf")),
        ("eps", float("nan")),
        ("eps", 0.0),
    ],
)
def test_optimizer_rejects_invalid_effective_floats(field: str, value: float) -> None:
    data = {"name": "adam", "lr": 3e-4, field: value}
    with pytest.raises(ValidationError, match=field):
        OptimizerConfig.model_validate(data)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("gamma", float("nan")),
        ("gae_lambda", float("inf")),
        ("clip_ratio", float("-inf")),
        ("value_loss_coef", float("nan")),
        ("entropy_coef", -0.1),
        ("max_grad_norm", float("inf")),
        ("reward_clip", float("nan")),
        ("target_kl", float("inf")),
    ],
)
def test_ppo_training_rejects_invalid_effective_floats(field: str, value: float) -> None:
    data = _training_protocol().training.model_dump()
    data[field] = value
    if field == "reward_clip":
        data["normalize_rewards"] = True
    with pytest.raises(ValidationError, match=field):
        PPOTrainingParams.model_validate(data)


def test_ppo_training_allows_zero_for_bounded_and_nonnegative_coefficients() -> None:
    data = _training_protocol().training.model_dump()
    data.update(
        {
            "gamma": 0.0,
            "gae_lambda": 0.0,
            "value_loss_coef": 0.0,
            "entropy_coef": 0.0,
        }
    )
    params = PPOTrainingParams.model_validate(data)
    assert params.gamma == params.gae_lambda == 0.0
    assert params.value_loss_coef == params.entropy_coef == 0.0
