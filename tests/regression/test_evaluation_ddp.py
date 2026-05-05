"""Tests for distributed Monte Carlo evaluation helpers."""

from __future__ import annotations

from pathlib import Path

from inventory_lab.config.experiment import load_experiment
from inventory_lab.evaluation.monte_carlo import (
    _build_episode_plan,
    _merge_distributed_record_payloads,
    _shard_episode_plan,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_episode_plan_preserves_global_ids_and_master_seed_blocks() -> None:
    plan = _build_episode_plan(seeds=[10, 20], num_episodes=5)

    assert [spec.episode_id for spec in plan] == [0, 1, 2, 3, 4]
    assert [spec.master_seed for spec in plan] == [10, 10, 10, 20, 20]
    assert all(spec.rollout_seed >= 0 for spec in plan)


def test_episode_plan_round_robin_shards_cover_all_episodes_once() -> None:
    plan = _build_episode_plan(seeds=[0], num_episodes=10)

    shards = [_shard_episode_plan(plan, rank=rank, world_size=3) for rank in range(3)]
    shard_ids = [[spec.episode_id for spec in shard] for shard in shards]

    assert shard_ids == [[0, 3, 6, 9], [1, 4, 7], [2, 5, 8]]
    merged_ids = sorted(spec.episode_id for shard in shards for spec in shard)
    assert merged_ids == list(range(10))


def test_merge_distributed_record_payloads_sorts_and_trims() -> None:
    payloads = [
        {
            "rank": 0,
            "episode_records": [{"episode_id": 2.0}, {"episode_id": 0.0}],
            "node_sku_records": [{"episode_id": 2}, {"episode_id": 0}],
            "wall_clock_seconds": 1.0,
        },
        {
            "rank": 1,
            "episode_records": [{"episode_id": 3.0}, {"episode_id": 1.0}],
            "node_sku_records": [{"episode_id": 3}, {"episode_id": 1}],
            "wall_clock_seconds": 2.5,
        },
    ]

    episodes, node_sku, wall = _merge_distributed_record_payloads(payloads, num_episodes=3)

    assert [int(r["episode_id"]) for r in episodes] == [0, 1, 2]
    assert [int(r["episode_id"]) for r in node_sku] == [0, 1, 2, 3]
    assert wall == 2.5


def test_ts2_baseline_scaleout_experiment_loads() -> None:
    exp = load_experiment(
        REPO_ROOT / "configs" / "experiments" / "ts2_baseline_scaleout_experiment.yaml",
        base_dir=REPO_ROOT,
    )

    assert exp.execution is not None
    assert exp.execution.mode == "baseline_only"
    assert exp.simulator.num_envs == 12288
    assert exp.evaluation.num_episodes == 12288
    assert exp.evaluation.seeds == [0]
