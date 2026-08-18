"""CPU-only tests for pure launcher and evaluation sharding contracts."""

from __future__ import annotations

import pytest

from inventory_lab.config import RuntimeConfig, resolve_launcher_runtime
from inventory_lab.evaluation.monte_carlo import _build_episode_plan, _shard_episode_plan
from inventory_lab.sim.randomness import derive_named_stream_seed


def test_launcher_resolution_is_pure_and_derives_rank_local_values() -> None:
    runtime = RuntimeConfig(device="cuda", num_envs=32, world_size=4)
    resolved = resolve_launcher_runtime(
        runtime,
        launcher_environment={"RANK": "2", "LOCAL_RANK": "1", "WORLD_SIZE": "4"},
        global_minibatch_size=16,
    )
    assert resolved.device == "cuda:1"
    assert resolved.local_num_envs == 8
    assert resolved.local_minibatch_size == 4
    assert resolved.is_rank_zero is False
    assert resolved.owns_filesystem_writes is False
    assert resolved.owns_tracker_writes is False
    assert resolved.owns_checkpoint_writes is False
    assert resolved.owns_bundle_writes is False
    assert resolved.owns_receipt_writes is False


@pytest.mark.parametrize(
    "environment",
    [
        {},
        {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "3"},
        {"RANK": "4", "LOCAL_RANK": "0", "WORLD_SIZE": "4"},
    ],
)
def test_launcher_mismatches_fail(environment: dict[str, str]) -> None:
    runtime = RuntimeConfig(device="cuda", num_envs=8, world_size=4)
    with pytest.raises(ValueError):
        resolve_launcher_runtime(runtime, launcher_environment=environment)


@pytest.mark.parametrize("local_rank", ["4", "5"])
def test_local_rank_must_be_within_world_size(local_rank: str) -> None:
    runtime = RuntimeConfig(device="cuda", num_envs=8, world_size=4)
    with pytest.raises(ValueError, match="LOCAL_RANK must be in"):
        resolve_launcher_runtime(
            runtime,
            launcher_environment={
                "RANK": "0",
                "LOCAL_RANK": local_rank,
                "WORLD_SIZE": "4",
            },
        )


@pytest.mark.parametrize("rank", range(4))
def test_each_local_rank_maps_to_its_cuda_ordinal(rank: int) -> None:
    runtime = RuntimeConfig(device="cuda", num_envs=8, world_size=4)
    resolved = resolve_launcher_runtime(
        runtime,
        launcher_environment={
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
            "WORLD_SIZE": "4",
        },
    )
    assert resolved.device == f"cuda:{rank}"


def test_global_episode_plan_and_named_rollout_seeds_are_world_size_invariant() -> None:
    plan = _build_episode_plan([101, 202], 11)
    assert plan == _build_episode_plan([101, 202], 11)
    expected_streams = {
        spec.episode_id: (
            derive_named_stream_seed(spec.rollout_seed, "demand"),
            derive_named_stream_seed(spec.rollout_seed, "actual_lead_time"),
        )
        for spec in plan
    }
    for world_size in (1, 2, 3, 4):
        shards = [
            _shard_episode_plan(plan, rank, world_size)
            for rank in range(world_size)
        ]
        assigned = sorted(spec.episode_id for shard in shards for spec in shard)
        assert assigned == list(range(11))
        assert len(assigned) == len(set(assigned))
        observed_streams = {
            spec.episode_id: (
                derive_named_stream_seed(spec.rollout_seed, "demand"),
                derive_named_stream_seed(spec.rollout_seed, "actual_lead_time"),
            )
            for shard in shards
            for spec in shard
        }
        assert observed_streams == expected_streams


def test_rank_zero_claims_every_external_write_surface() -> None:
    runtime = RuntimeConfig(device="cuda", num_envs=4, world_size=2)
    rank_zero = resolve_launcher_runtime(
        runtime,
        launcher_environment={"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "2"},
    )
    assert rank_zero.owns_filesystem_writes
    assert rank_zero.owns_tracker_writes
    assert rank_zero.owns_checkpoint_writes
    assert rank_zero.owns_bundle_writes
    assert rank_zero.owns_receipt_writes
