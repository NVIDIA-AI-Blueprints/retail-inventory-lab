"""Scenario-native Monte Carlo evaluation regression tests."""

from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path

import pandas as pd
import pytest
import torch

from inventory_lab.config import (
    AggregationConfig,
    EvaluationProtocol,
    RuntimeConfig,
    load_scenario_components,
    scenario_components_digest,
)
from inventory_lab.evaluation import run_scenario_evaluation
from inventory_lab.evaluation.manifest import ExperimentManifest, build_scenario_manifest
from inventory_lab.evaluation.monte_carlo import (
    EpisodeSpec,
    _aggregate_summary,
    _bounded_episode_plan,
    _kpi_dict_to_flat_record,
    _merge_distributed_record_payloads,
    _shard_episode_plan,
)
from inventory_lab.evaluation.reporting import save_results
from inventory_lab.sim._trajectory import TRAJECTORY_FIELDS
from inventory_lab.sim.kpi import _var_cvar


def _protocol(*, warmup: int = 0, measured: int | None = None) -> EvaluationProtocol:
    return EvaluationProtocol(
        num_episodes=2,
        episode_seeds=[11, 22],
        warmup_steps=warmup,
        measurement_steps=measured,
        metrics=["total_cost", "fill_rate", "service_level"],
    )


def test_direct_scenario_evaluation_is_reproducible_and_self_describing() -> None:
    components = load_scenario_components("baseline", device="cpu")
    runtime = RuntimeConfig(device="cpu", num_envs=2)
    def policy(state):
        return torch.zeros(state.inventory.shape[0], components.graph.num_actions)
    first = run_scenario_evaluation(
        scenario_components=components,
        policy=policy,
        runtime=runtime,
        evaluation_protocol=_protocol(),
        horizon=3,
        include_node_sku_records=False,
    )
    second = run_scenario_evaluation(
        scenario_components=components,
        policy=policy,
        runtime=runtime,
        evaluation_protocol=_protocol(),
        horizon=3,
        include_node_sku_records=False,
    )
    assert first.episode_records == second.episode_records
    assert len(first.rollout_results) == 1
    assert first.metadata["rollout_batch_sizes"] == [2]
    assert first.metadata["rank_local_batch_sizes"] == [
        {"rank": 0, "batch_sizes": [2], "max_batch_size": 2}
    ]
    assert first.metadata["scenario_reference"] == {"id": "baseline"}
    assert first.metadata["scenario_digest"] == components.scenario.digest
    assert first.metadata["execution_identity"] == {
        "schema_version": 1,
        "algorithm": "sha256",
        "source_scenario_digest": components.scenario.digest,
        "execution_digest": scenario_components_digest(components),
    }


def test_pre_run_component_mutation_is_bound_into_execution_identity() -> None:
    components = load_scenario_components("baseline", device="cpu")
    original_digest = scenario_components_digest(components)
    components.initial_inventory_template.add_(1.0)

    result = run_scenario_evaluation(
        scenario_components=components,
        policy=lambda state: torch.zeros(
            state.inventory.shape[0], components.graph.num_actions
        ),
        runtime=RuntimeConfig(device="cpu", num_envs=2),
        evaluation_protocol=_protocol(),
        horizon=2,
        include_node_sku_records=False,
    )

    assert result.metadata["execution_identity"]["execution_digest"] != original_digest
    assert result.metadata["execution_identity"][
        "execution_digest"
    ] == scenario_components_digest(components)


def test_policy_triggered_component_mutation_fails_evaluation() -> None:
    components = load_scenario_components("baseline", device="cpu")
    mutated = False

    def mutating_policy(state):
        nonlocal mutated
        if not mutated:
            components.initial_inventory_template.add_(1.0)
            mutated = True
        return torch.zeros(state.inventory.shape[0], components.graph.num_actions)

    with pytest.raises(RuntimeError, match="mutated during evaluation"):
        run_scenario_evaluation(
            scenario_components=components,
            policy=mutating_policy,
            runtime=RuntimeConfig(device="cpu", num_envs=2),
            evaluation_protocol=_protocol(),
            horizon=2,
            include_node_sku_records=False,
        )


def test_scenario_evaluation_rejects_invalid_measurement_window_before_rollout() -> None:
    components = load_scenario_components("baseline", device="cpu")
    with pytest.raises(ValueError, match="must equal horizon"):
        run_scenario_evaluation(
            scenario_components=components,
            policy=lambda state: torch.zeros(
                state.inventory.shape[0], components.graph.num_actions
            ),
            runtime=RuntimeConfig(device="cpu", num_envs=2),
            evaluation_protocol=_protocol(warmup=1, measured=1),
            horizon=3,
        )


def test_aggregation_includes_quantiles_and_tail_metrics() -> None:
    records = [{"total_cost": float(value)} for value in range(100)]
    protocol = EvaluationProtocol(
        num_episodes=100,
        episode_seeds=list(range(100)),
        metrics=["total_cost", "var_95", "cvar_95"],
        aggregation=AggregationConfig(compute_quantiles=[0.5]),
    )

    summary = _aggregate_summary(records, protocol)

    assert summary["total_cost"]["mean"] == pytest.approx(49.5)
    assert summary["total_cost"]["std"] == pytest.approx((100 * 101 / 12) ** 0.5)
    assert summary["total_cost"]["q0.5"] == pytest.approx(49.5)
    assert summary["var_95"]["value"] == pytest.approx(94.0)
    assert summary["cvar_95"]["value"] == pytest.approx(97.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "costs, expected_var",
    [
        ([0] * 19 + [1000], 0),
        (list(range(20)), 18),
        (list(range(100)), 94),
        ([0] * 18 + [10, 10, 40], 10),
        ([7] * 30, 7),
        ([42.5], 42.5),
        (list(range(21)), 19),
        (list(range(30)), 28),
    ],
    ids=["outlier", "twenty", "hundred", "ties", "constant", "single", "21", "30"],
)
def test_tail_metrics_match_probability_mass_oracle(device, dtype, costs, expected_var):
    # Independent oracle: consume upper atoms until exactly 1/20 of the
    # empirical probability mass is filled, using exact rational weights.
    remaining = Fraction(1, 20)
    atom_mass = Fraction(1, len(costs))
    weighted_cost = Fraction(0)
    for cost in sorted(costs, reverse=True):
        take = min(atom_mass, remaining)
        weighted_cost += Fraction(cost) * take
        remaining -= take
        if remaining == 0:
            break
    expected_cvar = float(weighted_cost * 20)

    # Reverse input to ensure the result does not rely on pre-sorted samples.
    tensor = torch.tensor(costs[::-1], dtype=dtype, device=device)
    var, cvar = _var_cvar(tensor)
    for value in (var, cvar):
        assert value.shape == torch.Size([])
        assert value.dtype == dtype
        assert value.device == tensor.device
    assert var.item() == pytest.approx(expected_var)
    assert cvar.item() == pytest.approx(expected_cvar)

    protocol = EvaluationProtocol(
        num_episodes=len(costs),
        episode_seeds=list(range(len(costs))),
        metrics=["var_95", "cvar_95"],
    )
    summary = _aggregate_summary([{"total_cost": cost} for cost in costs], protocol)
    assert summary["var_95"]["value"] == pytest.approx(expected_var)
    assert summary["cvar_95"]["value"] == pytest.approx(expected_cvar)
    assert summary["cvar_95"]["value"] == pytest.approx(cvar.item())


def test_empty_aggregation_preserves_empty_summary():
    assert _aggregate_summary([], _protocol()) == {}


def test_stockout_count_conversion_and_aggregation_preserve_event_units() -> None:
    record = _kpi_dict_to_flat_record(
        {
            "service_level": torch.tensor([0.75]),
            "stockout_node_sku_days": torch.tensor([6.0]),
        },
        episode_id=3,
        master_seed=17,
    )

    assert record["stockout_node_sku_days"] == 6
    assert record["stockout_events"] == 6
    assert record["stockout_events"] != 1 - record["service_level"]

    protocol = EvaluationProtocol(
        num_episodes=2,
        episode_seeds=[17, 18],
        metrics=["stockout_events", "service_level"],
    )
    summary = _aggregate_summary(
        [record, {**record, "stockout_node_sku_days": 2.0, "stockout_events": 2.0}],
        protocol,
    )

    assert summary["stockout_events"]["mean"] == 4
    assert summary["service_level"]["mean"] == pytest.approx(0.75)


def test_lost_sales_aggregation_keeps_units_and_penalty_cost_distinct() -> None:
    protocol = EvaluationProtocol(
        num_episodes=2,
        episode_seeds=[17, 18],
        metrics=["lost_sales_units", "lost_sales_cost"],
    )
    records = [
        {"total_lost_units": 2.0, "lost_sales_cost": 40.0},
        {"total_lost_units": 6.0, "lost_sales_cost": 80.0},
    ]

    summary = _aggregate_summary(records, protocol)

    assert summary["lost_sales_units"]["mean"] == 4.0
    assert summary["lost_sales_cost"]["mean"] == 60.0


def test_ambiguous_lost_sales_selector_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown metric"):
        EvaluationProtocol(
            num_episodes=1,
            episode_seeds=[17],
            metrics=["lost_" + "sales"],
        )


def test_maintained_sources_and_protocols_drop_ambiguous_lost_sales_token() -> None:
    repository_root = Path(__file__).resolve().parents[3]
    checked_paths = [
        repository_root / "inventory-lab/src/config/evaluation.py",
        repository_root / "inventory-lab/src/evaluation/monte_carlo.py",
        repository_root / "inventory-lab/src/evaluation/reporting.py",
        *sorted(
            (repository_root / "inventory-lab/examples/configs/evaluation").glob(
                "**/*.yaml"
            )
        ),
    ]
    ambiguous_selector = re.compile(
        r"(?<![A-Za-z0-9_])lost_" + r"sales(?![A-Za-z0-9_])"
    )

    offenders = [
        str(path.relative_to(repository_root))
        for path in checked_paths
        if ambiguous_selector.search(path.read_text(encoding="utf-8"))
    ]

    assert offenders == []


def test_round_robin_sharding_and_merge_are_deterministic() -> None:
    plan = [
        EpisodeSpec(episode_id=index, master_seed=seed, rollout_seed=seed)
        for index, seed in enumerate(range(10, 20))
    ]
    shards = [_shard_episode_plan(plan, rank=rank, world_size=3) for rank in range(3)]
    assert [[spec.episode_id for spec in shard] for shard in shards] == [
        [0, 3, 6, 9],
        [1, 4, 7],
        [2, 5, 8],
    ]
    assert [
        [spec.episode_id for spec in group]
        for group in _bounded_episode_plan(shards[0], 3)
    ] == [[0, 3, 6], [9]]

    payloads = [
        {
            "episode_records": [
                {"episode_id": float(spec.episode_id)} for spec in reversed(shard)
            ],
            "node_sku_records": [
                {"episode_id": spec.episode_id} for spec in reversed(shard)
            ],
            "wall_clock_seconds": float(rank + 1),
        }
        for rank, shard in enumerate(shards)
    ]
    episodes, node_sku, wall = _merge_distributed_record_payloads(payloads, 10)
    assert [int(record["episode_id"]) for record in episodes] == list(range(10))
    assert [int(record["episode_id"]) for record in node_sku] == list(range(10))
    assert wall == 3.0


def test_four_local_episodes_fill_one_device_local_group() -> None:
    components = load_scenario_components("baseline", device="cpu")
    result = run_scenario_evaluation(
        scenario_components=components,
        policy=lambda state: torch.zeros(
            state.inventory.shape[0], components.graph.num_actions
        ),
        runtime=RuntimeConfig(device="cpu", num_envs=4),
        evaluation_protocol=EvaluationProtocol(
            num_episodes=4,
            episode_seeds=[11, 22, 33, 44],
            metrics=["total_cost"],
        ),
        horizon=2,
        include_node_sku_records=False,
    )

    assert len(result.rollout_results) == 1
    assert result.rollout_results[0].metadata["num_envs"] == 4
    assert result.rollout_results[0].num_episodes == 4
    assert result.metadata["rollout_batch_sizes"] == [4]
    assert [record["rollout_batch_size"] for record in result.episode_records] == [
        4,
        4,
        4,
        4,
    ]
    assert [record["batch_row"] for record in result.episode_records] == [0, 1, 2, 3]
    assert [record["batch_cycle"] for record in result.episode_records] == [0, 0, 0, 0]


def test_non_divisible_evaluation_uses_one_smaller_group_without_extra_rows() -> None:
    components = load_scenario_components("baseline", device="cpu")
    result = run_scenario_evaluation(
        scenario_components=components,
        policy=lambda state: torch.zeros(
            state.inventory.shape[0], components.graph.num_actions
        ),
        runtime=RuntimeConfig(device="cpu", num_envs=4),
        evaluation_protocol=EvaluationProtocol(
            num_episodes=10,
            episode_seeds=list(range(10)),
            metrics=["total_cost"],
        ),
        horizon=2,
        include_node_sku_records=False,
    )

    assert result.metadata["rollout_batch_sizes"] == [4, 4, 2]
    assert [rollout.num_episodes for rollout in result.rollout_results] == [4, 4, 2]
    assert [record["episode_id"] for record in result.episode_records] == [
        float(index) for index in range(10)
    ]
    assert [record["rollout_batch_size"] for record in result.episode_records] == [
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        2,
        2,
    ]
    assert [record["batch_row"] for record in result.episode_records[-2:]] == [0, 1]


@pytest.mark.parametrize("fields,version", [(None, 2), (TRAJECTORY_FIELDS, 2), (("actions", "inventory"), 3)])
def test_trajectory_selection_evaluation_artifact_roundtrip(tmp_path, fields, version):
    import json

    from inventory_lab.evaluation.reporting import save_results

    components = load_scenario_components("baseline", device="cpu")
    result = run_scenario_evaluation(
        scenario_components=components,
        policy=lambda state: torch.ones(state.inventory.shape[0], components.graph.num_actions),
        runtime=RuntimeConfig(device="cpu", num_envs=2),
        evaluation_protocol=EvaluationProtocol(num_episodes=5, episode_seeds=list(range(5)), metrics=["total_cost"]),
        horizon=5, store_trajectories=True, trajectory_fields=fields, trajectory_chunk_size=3,
    )
    output = save_results(result, tmp_path)
    schema = json.loads((output / "trajectories/schema.json").read_text())
    expected = tuple(result.rollout_results[0].trajectories)
    assert schema["schema_version"] == version
    assert tuple(t["name"] for t in schema["tensors"]) == expected
    if version == 3:
        assert tuple(schema["selected_fields"]) == expected == ("inventory", "actions")
    else:
        assert "selected_fields" not in schema
    for name in expected:
        tensor = torch.load(output / "trajectories" / f"{name}.pt", weights_only=True)
        torch.testing.assert_close(tensor, torch.cat([rr.trajectories[name] for rr in result.rollout_results]))


@pytest.mark.parametrize("corruption", ["unknown", "missing", "shape", "dtype", "absent"])
def test_invalid_late_trajectory_group_writes_nothing(tmp_path, corruption):
    from inventory_lab.evaluation.reporting import save_results

    components = load_scenario_components("baseline", device="cpu")
    result = run_scenario_evaluation(
        scenario_components=components,
        policy=lambda state: torch.ones(state.inventory.shape[0], components.graph.num_actions),
        runtime=RuntimeConfig(device="cpu", num_envs=1), evaluation_protocol=_protocol(),
        horizon=2, store_trajectories=True, trajectory_chunk_size=1,
    )
    last = result.rollout_results[-1]
    if corruption == "unknown":
        last.trajectories["bad"] = torch.zeros(1)
    elif corruption == "missing":
        del last.trajectories["actions"]
    elif corruption == "shape":
        last.trajectories["inventory"] = last.trajectories["inventory"][:, :1]
    elif corruption == "dtype":
        last.trajectories["inventory"] = last.trajectories["inventory"].double()
    else:
        last.trajectories = None
    with pytest.raises(ValueError, match="trajectory"):
        save_results(result, tmp_path / "uncreated")
    assert not (tmp_path / "uncreated").exists()


@pytest.mark.parametrize("entrypoint", ["scenario", "monte_carlo"])
def test_evaluation_rejects_recording_options_when_disabled(entrypoint):
    from inventory_lab.evaluation.monte_carlo import run_monte_carlo_evaluation

    components = load_scenario_components("baseline", device="cpu")
    function = run_scenario_evaluation if entrypoint == "scenario" else run_monte_carlo_evaluation
    with pytest.raises(ValueError, match="trajectory options"):
        function(scenario_components=components, policy=None, runtime=RuntimeConfig(device="cpu", num_envs=1),
                 evaluation_protocol=_protocol(), horizon=2, trajectory_chunk_size=1)


def test_full_and_selective_saves_with_same_timestamp_are_isolated(tmp_path, monkeypatch):
    from datetime import UTC, datetime

    from inventory_lab.evaluation import reporting

    class FixedDatetime:
        @staticmethod
        def now(tz):
            return datetime(2026, 1, 1, tzinfo=UTC)

    monkeypatch.setattr(reporting, "datetime", FixedDatetime)
    components = load_scenario_components("baseline", device="cpu")
    result = run_scenario_evaluation(
        scenario_components=components,
        policy=lambda state: torch.ones(state.inventory.shape[0], components.graph.num_actions),
        runtime=RuntimeConfig(device="cpu", num_envs=2), evaluation_protocol=_protocol(),
        horizon=2, store_trajectories=True,
    )
    full = reporting.save_results(result, tmp_path)
    for rr in result.rollout_results:
        rr.trajectories = {"inventory": rr.trajectories["inventory"]}
    selective = reporting.save_results(result, tmp_path)
    assert full != selective
    assert len(list((full / "trajectories").glob("*.pt"))) == 9
    assert [p.name for p in (selective / "trajectories").glob("*.pt")] == ["inventory.pt"]


@pytest.mark.parametrize("seeds", [[2**53, 2**53 + 1], [2**63 - 2, 2**63 - 1]])
def test_large_episode_identity_survives_evaluation_and_artifacts(tmp_path, seeds):
    components = load_scenario_components("baseline", device="cpu")
    runtime = RuntimeConfig(device="cpu", num_envs=2)
    protocol = EvaluationProtocol(
        num_episodes=2, episode_seeds=seeds, metrics=["total_cost"]
    )
    result = run_scenario_evaluation(
        scenario_components=components,
        policy=lambda state: torch.zeros(
            state.inventory.shape[0], components.graph.num_actions
        ),
        runtime=runtime,
        evaluation_protocol=protocol,
        horizon=2,
    )
    assert result.rollout_results[0].episode_seeds == seeds
    for key, expected in {
        "episode_id": [0, 1], "seed": seeds,
        "master_seed": seeds, "rollout_seed": seeds,
    }.items():
        actual = [record[key] for record in result.episode_records]
        assert actual == expected
        assert all(type(value) is int for value in actual)
    assert all(type(record["total_cost"]) is float for record in result.episode_records)

    manifest = build_scenario_manifest(
        scenario_components=components,
        execution_identity=result.execution_identity,
        runtime=runtime,
        evaluation_protocol=protocol,
        base_seed=seeds[0],
        horizon=2,
    )
    run_dir = save_results(result, tmp_path, manifest)
    episodes = pd.read_parquet(run_dir / "episodes.parquet")
    for key, expected in {
        "episode_id": [0, 1], "seed": seeds,
        "master_seed": seeds, "rollout_seed": seeds,
    }.items():
        assert str(episodes[key].dtype) == "int64"
        assert episodes[key].tolist() == expected
    assert episodes.groupby("seed").size().to_dict() == dict.fromkeys(seeds, 1)
    loaded = ExperimentManifest.load(run_dir / "manifest.json")
    assert loaded.seeds == seeds
    assert loaded.config_snapshot["evaluation_protocol"]["episode_seeds"] == seeds
    payload = json.loads((run_dir / "manifest.json").read_text())
    assert payload["seeds"] == seeds
    assert all(type(seed) is int for seed in payload["seeds"])
    assert json.loads((run_dir / "summary.json").read_text())["metrics"] == result.summary
