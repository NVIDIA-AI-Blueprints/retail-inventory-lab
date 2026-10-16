# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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
    resolve_launcher_runtime,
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


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"episode_seeds": [1, 1]}, "episode_seeds must not contain duplicates"),
        ({"episode_seeds": [1]}, "exactly one seed"),
        ({"metrics": ["total_cost", "total_cost"]}, "metrics must not contain duplicates"),
        ({"warmup_steps": -1}, "warmup_steps must be non-negative"),
        ({"measurement_steps": 0}, "greater than 0"),
        ({"aggregation": {"compute_quantiles": [-0.1]}}, "Quantile values"),
        ({"aggregation": {"compute_quantiles": [1.1]}}, "Quantile values"),
        ({"aggregation": {"compute_quantiles": [float("nan")]}}, "Quantile values"),
    ],
)
def test_evaluation_protocol_rejects_single_invalid_field(updates, message):
    raw = {"num_episodes": 2, "episode_seeds": [1, 2], "metrics": ["total_cost"]}
    raw.update(updates)
    with pytest.raises(ValidationError, match=message):
        EvaluationProtocol.model_validate(raw)


@pytest.mark.parametrize(
    ("horizon", "world_size", "warmup", "message"),
    [
        (0, 1, 0, "horizon must be positive"),
        (10, 0, 0, "world_size must be positive"),
        (10, 1, 10, "warmup_steps must be less"),
    ],
)
def test_evaluation_execution_window_boundaries(horizon, world_size, warmup, message):
    protocol = EvaluationProtocol(num_episodes=2, episode_seeds=[1, 2], metrics=["total_cost"], warmup_steps=warmup)
    with pytest.raises(ValueError, match=message):
        protocol.validate_for_execution(horizon=horizon, world_size=world_size)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"RANK": ""}, "requires launcher variables"),
        ({"LOCAL_RANK": ""}, "requires launcher variables"),
        ({"WORLD_SIZE": ""}, "requires launcher variables"),
        ({"RANK": "one"}, "must be integers"),
        ({"LOCAL_RANK": "1.0"}, "must be integers"),
        ({"WORLD_SIZE": "two"}, "must be integers"),
        ({"WORLD_SIZE": "4"}, "does not match"),
        ({"RANK": "-1"}, "RANK must be"),
        ({"RANK": "2"}, "RANK must be"),
        ({"LOCAL_RANK": "-1"}, "LOCAL_RANK must be"),
        ({"LOCAL_RANK": "2"}, "LOCAL_RANK must be"),
    ],
)
def test_launcher_rejects_malformed_or_conflicting_distributed_variables(updates, message):
    environment = {"RANK": "1", "LOCAL_RANK": "0", "WORLD_SIZE": "2"}
    environment.update(updates)
    with pytest.raises(ValueError, match=message):
        resolve_launcher_runtime(
            RuntimeConfig(device="cuda", num_envs=8, world_size=2), launcher_environment=environment
        )


@pytest.mark.parametrize("name", ["RANK", "LOCAL_RANK", "WORLD_SIZE"])
def test_single_process_launcher_rejects_conflicts(name):
    with pytest.raises(ValueError, match=f"{name}=.*conflicts"):
        resolve_launcher_runtime(RuntimeConfig(device="cpu", num_envs=8), launcher_environment={name: "2"})


@pytest.mark.parametrize(
    ("minibatch", "message"), [(0, "must be positive"), (-1, "must be positive"), (7, "divisible")]
)
def test_launcher_rejects_invalid_global_minibatch(minibatch, message):
    with pytest.raises(ValueError, match=message):
        resolve_launcher_runtime(
            RuntimeConfig(device="cuda", num_envs=8, world_size=2),
            launcher_environment={"RANK": "1", "LOCAL_RANK": "0", "WORLD_SIZE": "2"},
            global_minibatch_size=minibatch,
        )


@pytest.mark.parametrize(
    ("world_size", "environment", "device", "expected_device", "local_batch", "local_minibatch"),
    [
        (1, {}, "cpu", "cpu", 24, 12),
        (4, {"RANK": "3", "LOCAL_RANK": "1", "WORLD_SIZE": "4"}, "cuda", "cuda:1", 6, 3),
    ],
)
def test_launcher_derives_local_batches_and_device(
    world_size, environment, device, expected_device, local_batch, local_minibatch
):
    resolved = resolve_launcher_runtime(
        RuntimeConfig(device=device, num_envs=24, world_size=world_size),
        launcher_environment=environment,
        global_minibatch_size=12,
    )
    assert resolved.local_num_envs == local_batch
    assert resolved.local_minibatch_size == local_minibatch
    assert resolved.device == expected_device
    assert resolved.rank == int(environment.get("RANK", "0"))
    assert resolved.local_rank == int(environment.get("LOCAL_RANK", "0"))


@pytest.mark.parametrize("scale", [1e100, 1e-100, 0.0, -1.0, float("nan"), float("inf"), float("-inf")])
def test_action_scale_rejects_unsafe_float32_values(scale):
    with pytest.raises(ValidationError, match="scale"):
        ActionConfig(scale=scale)


@pytest.mark.parametrize("scale", [2.0**-149, 3.4028234663852886e38, 1.0000000001])
def test_action_scale_preserves_authored_positive_precision(scale):
    config = ActionConfig(scale=scale)
    assert config.scale == scale
    assert ActionConfig.model_validate_json(config.model_dump_json()) == config
    policy = FreshMLPPolicyConfig(
        architecture=PolicyArchConfig(family="mlp", hidden_sizes=[8], activation="relu"),
        observation=ObservationConstructionConfig(time_scale_steps=2),
        action_decoder=config,
    )
    assert FreshMLPPolicyConfig.model_validate_json(policy.model_dump_json()).action_decoder == config
