# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded standalone smoke for trusted local Python policy evaluation."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest
import torch
import yaml

from inventory_lab.config import (
    ResolvedRuntime,
    RuntimeConfig,
    ScenarioComponents,
    load_scenario_components,
)
from inventory_lab.distributed import DistInfo

INVENTORY_LAB_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_ROOT = INVENTORY_LAB_ROOT.parent / "examples" / "policy"
PROTOCOL = INVENTORY_LAB_ROOT.parent / "examples" / "configs" / "evaluation" / "cpu_smoke.yaml"


def _load_example_module() -> ModuleType:
    path = EXAMPLE_ROOT / "evaluate.py"
    spec = importlib.util.spec_from_file_location("local_policy_evaluate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_episode_seed_identity(episodes: pd.DataFrame) -> None:
    ordered = episodes.sort_values("episode_id")
    episode_ids = ordered["episode_id"].astype(int).tolist()
    master_seeds = ordered["master_seed"].astype(int).tolist()
    rollout_seeds = ordered["rollout_seed"].astype(int).tolist()

    assert episode_ids == [0, 1]
    assert master_seeds == [101, 102]
    assert rollout_seeds == [101, 102]
    assert list(zip(episode_ids, master_seeds, rollout_seeds, strict=True)) == [
        (0, 101, 101),
        (1, 102, 102),
    ]


def test_legacy_exact_float_seed_artifact_remains_consumer_readable(
    tmp_path: Path,
) -> None:
    legacy = pd.DataFrame(
        {
            "episode_id": [0.0, 1.0],
            "master_seed": [101.0, 102.0],
            "rollout_seed": [101.0, 102.0],
        }
    )
    path = tmp_path / "legacy-episodes.parquet"
    legacy.to_parquet(path, index=False)

    reloaded = pd.read_parquet(path)

    assert all(reloaded[column].dtype.kind == "f" for column in reloaded.columns)
    _assert_episode_seed_identity(reloaded)


def test_validate_only_constructs_policy_without_rollout_or_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_example_module()
    output_dir = tmp_path / "must-not-exist"

    def fail_rollout(**_kwargs: object) -> None:
        raise AssertionError("validate-only must not start rollout")

    monkeypatch.setattr(module, "run_scenario_evaluation", fail_rollout)
    output = module.evaluate_local_policy(
        scenario="baseline",
        policy_config_path=EXAMPLE_ROOT / "policy.yaml",
        runtime=RuntimeConfig(device="cpu", num_envs=2, world_size=1),
        horizon=2,
        base_seed=42,
        evaluation_protocol_path=PROTOCOL,
        output_dir=output_dir,
        store_trajectories=True,
        validate_only=True,
    )

    assert output is None
    assert not output_dir.exists()


def test_asset_mutation_during_evaluation_fails_before_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_example_module()
    policy_root = tmp_path / "policy"
    policy_root.mkdir()
    for name in ("policy.yaml", "example_policy.py", "selection.json"):
        (policy_root / name).write_bytes((EXAMPLE_ROOT / name).read_bytes())
    asset = policy_root / "selection.json"
    original_run = module.run_scenario_evaluation

    def mutate_after_evaluation(**kwargs: object) -> object:
        result = original_run(**kwargs)
        asset.write_text('{"destination_node":"changed"}', encoding="utf-8")
        return result

    def fail_output(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("mutated policy inputs must fail before output")

    monkeypatch.setattr(module, "run_scenario_evaluation", mutate_after_evaluation)
    monkeypatch.setattr(module, "print_summary_table", fail_output)
    monkeypatch.setattr(module, "save_results", fail_output)
    output_dir = tmp_path / "must-not-exist"

    with pytest.raises(
        ValueError,
        match="local policy asset 'selection' changed after construction",
    ):
        module.evaluate_local_policy(
            scenario="baseline",
            policy_config_path=policy_root / "policy.yaml",
            runtime=RuntimeConfig(device="cpu", num_envs=2, world_size=1),
            horizon=2,
            base_seed=42,
            evaluation_protocol_path=PROTOCOL,
            output_dir=output_dir,
            store_trajectories=True,
        )

    assert not output_dir.exists()


@pytest.mark.parametrize("rank", [0, 1], ids=["rank-zero", "nonzero-rank"])
@pytest.mark.parametrize(
    "peer_issue",
    ["digest-mismatch", "verification-failure"],
)
def test_distributed_peer_provenance_failure_blocks_every_rank_before_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rank: int,
    peer_issue: str,
) -> None:
    module = _load_example_module()
    runtime = RuntimeConfig(device="cuda", num_envs=2, world_size=2)
    resolved = ResolvedRuntime(
        runtime=runtime,
        rank=rank,
        local_rank=rank,
        device="cpu",
        local_num_envs=1,
        local_minibatch_size=None,
    )
    dist_info = DistInfo(
        rank=rank,
        world_size=2,
        local_rank=rank,
        is_distributed=True,
    )
    collective_calls: list[dict[str, object]] = []

    def peer_status(local_status: dict[str, object]) -> list[dict[str, object]]:
        collective_calls.append(local_status)
        peer_rank = 1 - rank
        if peer_issue == "verification-failure":
            peer = {
                "rank": peer_rank,
                "ok": False,
                "error": "ValueError: peer policy asset changed after construction",
            }
        else:
            peer_metadata = json.loads(json.dumps(local_status["metadata"]))
            peer_metadata["source_sha256"] = "0" * 64
            peer = {"rank": peer_rank, "ok": True, "metadata": peer_metadata}
        return [local_status, peer] if rank == 0 else [peer, local_status]

    def fail_output(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("provenance disagreement must fail before output")

    monkeypatch.setattr(module, "resolve_launcher_runtime", lambda _runtime: resolved)
    monkeypatch.setattr(module, "init_resolved_runtime", lambda _resolved: dist_info)
    monkeypatch.setattr(module, "all_gather_object", peer_status)
    monkeypatch.setattr(module, "run_scenario_evaluation", lambda **_kwargs: object())
    monkeypatch.setattr(module, "print_summary_table", fail_output)
    monkeypatch.setattr(module, "save_results", fail_output)
    output_dir = tmp_path / "must-not-exist"

    expected_error = (
        "verification failed across ranks"
        if peer_issue == "verification-failure"
        else "provenance differs across ranks"
    )
    with pytest.raises(ValueError, match=expected_error):
        module.evaluate_local_policy(
            scenario="baseline",
            policy_config_path=EXAMPLE_ROOT / "policy.yaml",
            runtime=runtime,
            horizon=2,
            base_seed=42,
            evaluation_protocol_path=PROTOCOL,
            output_dir=output_dir,
            store_trajectories=True,
        )

    assert len(collective_calls) == 1
    assert collective_calls[0]["rank"] == rank
    assert collective_calls[0]["ok"] is True
    assert not output_dir.exists()


@pytest.mark.parametrize("validate_only", [True, False], ids=["validate-only", "execution"])
@pytest.mark.parametrize("mismatch", ["source", "resolved"], ids=["source-digest", "resolved-components"])
def test_component_identity_drift_is_rejected_before_policy_construction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    validate_only: bool,
    mismatch: str,
) -> None:
    module = _load_example_module()
    original_load = module.load_scenario_components
    load_count = 0

    def drift_second_load(*args: object, **kwargs: object) -> ScenarioComponents:
        nonlocal load_count
        components = original_load(*args, **kwargs)
        load_count += 1
        if load_count != 2:
            return components
        if mismatch == "source":
            return replace(
                components,
                scenario=replace(components.scenario, digest="0" * 64),
            )
        components.graph.graph_name += "-drifted"
        return components

    def fail_policy_construction(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("component drift must be rejected before policy construction")

    def fail_rollout(**_kwargs: object) -> None:
        raise AssertionError("component drift must be rejected before rollout")

    monkeypatch.setattr(module, "load_scenario_components", drift_second_load)
    monkeypatch.setattr(module, "build_evaluation_policy", fail_policy_construction)
    monkeypatch.setattr(module, "run_scenario_evaluation", fail_rollout)

    expected_error = "scenario source changed" if mismatch == "source" else "resolved scenario components changed"
    output_dir = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match=expected_error):
        module.evaluate_local_policy(
            scenario="baseline",
            policy_config_path=EXAMPLE_ROOT / "policy.yaml",
            runtime=RuntimeConfig(device="cpu", num_envs=2, world_size=1),
            horizon=2,
            base_seed=42,
            evaluation_protocol_path=PROTOCOL,
            output_dir=output_dir,
            store_trajectories=True,
            validate_only=validate_only,
        )

    assert load_count == 2
    assert not output_dir.exists()


def test_two_episode_cpu_run_reloads_complete_local_policy_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_example_module()
    original_load = module.load_scenario_components
    original_build = module.build_evaluation_policy
    original_run = module.run_scenario_evaluation
    loaded_components: list[ScenarioComponents] = []
    policy_graphs: list[object] = []
    execution_components: list[ScenarioComponents] = []

    def capture_load(*args: object, **kwargs: object) -> ScenarioComponents:
        components = original_load(*args, **kwargs)
        loaded_components.append(components)
        return components

    def capture_build(*args: object, **kwargs: object) -> object:
        policy_graphs.append(args[1])
        return original_build(*args, **kwargs)

    def capture_run(**kwargs: object) -> object:
        components = kwargs["scenario_components"]
        assert isinstance(components, ScenarioComponents)
        execution_components.append(components)
        return original_run(**kwargs)

    monkeypatch.setattr(module, "load_scenario_components", capture_load)
    monkeypatch.setattr(module, "build_evaluation_policy", capture_build)
    monkeypatch.setattr(module, "run_scenario_evaluation", capture_run)
    output = module.evaluate_local_policy(
        scenario="baseline",
        policy_config_path=EXAMPLE_ROOT / "policy.yaml",
        runtime=RuntimeConfig(device="cpu", num_envs=2, world_size=1),
        horizon=2,
        base_seed=42,
        evaluation_protocol_path=PROTOCOL,
        output_dir=tmp_path,
        store_trajectories=True,
    )

    assert output is not None
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    identity = json.loads((output / "execution_identity.json").read_text(encoding="utf-8"))
    episodes = pd.read_parquet(output / "episodes.parquet")
    actions = torch.load(output / "trajectories" / "actions.pt", weights_only=True)
    schema = json.loads((output / "trajectories" / "schema.json").read_text(encoding="utf-8"))
    components = load_scenario_components("baseline", device="cpu")

    assert len(loaded_components) == 2
    execution, policy = loaded_components
    assert execution is not policy
    assert execution.scenario is not policy.scenario
    assert execution.graph is not policy.graph
    assert execution.cost_module is not policy.cost_module
    assert execution.demand_sampler is not policy.demand_sampler
    assert execution.lead_time_module is not policy.lead_time_module
    assert execution.initial_inventory_template is not policy.initial_inventory_template
    assert len(policy_graphs) == 1
    assert policy_graphs[0] is policy.graph
    assert len(execution_components) == 1
    assert execution_components[0] is execution
    assert policy_graphs[0] is not execution.graph

    assert actions.shape == (2, 2, components.graph.num_actions)
    assert actions.dtype == torch.float32
    assert torch.isfinite(actions).all()
    selected_action = (
        components.graph.edge_dst[components.graph.action_edge] == components.graph.node_name_to_idx["warehouse_0"]
    ) & (components.graph.action_sku == components.graph.sku_id_to_idx[1001])
    assert selected_action.sum().item() == 1
    assert torch.equal(actions[:, :, selected_action], torch.full((2, 2, 1), 25.0))
    assert torch.equal(actions[:, :, ~selected_action], torch.zeros_like(actions[:, :, ~selected_action]))
    _assert_episode_seed_identity(episodes)
    assert all(
        episodes[column].dtype.kind in {"i", "u"}
        for column in ("episode_id", "master_seed", "rollout_seed")
    )
    assert all(math.isfinite(float(value)) for value in episodes["total_cost"])
    assert all(math.isfinite(float(value)) for value in episodes["fill_rate"])
    assert manifest["config_snapshot"]["scenario"]["digest"] == components.scenario.digest
    assert summary["execution_identity"] == manifest["execution_identity"] == identity

    expected_config = yaml.safe_load((EXAMPLE_ROOT / "policy.yaml").read_text())
    local_policy = manifest["extra"]["local_policy"]
    assert local_policy["config"] == expected_config
    assert local_policy["source_sha256"] == _sha256(EXAMPLE_ROOT / "example_policy.py")
    assert local_policy["asset_sha256"] == {"selection": _sha256(EXAMPLE_ROOT / "selection.json")}
    assert str(EXAMPLE_ROOT.resolve()) not in json.dumps(local_policy)
    assert next(item for item in schema["tensors"] if item["name"] == "actions")["shape"] == list(actions.shape)


@pytest.mark.parametrize(
    "episodes",
    [
        pd.DataFrame(
            {
                "episode_id": [0, 1],
                "master_seed": [102, 101],
                "rollout_seed": [102, 101],
            }
        ),
        pd.DataFrame(
            {
                "episode_id": [0, 1],
                "master_seed": [101, 102],
                "rollout_seed": [102, 101],
            }
        ),
    ],
    ids=["reversed-seed-to-episode-pairing", "cross-paired-rollout-seeds"],
)
def test_episode_seed_identity_rejects_mispairing(episodes: pd.DataFrame) -> None:
    with pytest.raises(AssertionError):
        _assert_episode_seed_identity(episodes)
