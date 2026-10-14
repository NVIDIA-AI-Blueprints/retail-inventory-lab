# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persisted identity of the actual native MLP evaluation inputs."""

from __future__ import annotations

import json

import pytest

from inventory_lab.config import EvaluationProtocol, RuntimeConfig, resolve_launcher_runtime
from inventory_lab.evaluation.manifest import ExperimentManifest
from tests.unit.test_torchrl_native_mlp_model import (
    _load_evaluate_module,
    _load_model_module,
)
from tests.unit.test_torchrl_native_mlp_model import (
    valid_execution_bundle as valid_execution_bundle,
)


@pytest.fixture
def evaluated_bundle(valid_execution_bundle):
    module, components, bundle = valid_execution_bundle
    model = _load_model_module()
    actor = model.make_actor_critic(
        **bundle["model_config"], device="cpu"
    ).get_policy_operator()
    bundle["actor_state_dict"] = actor.state_dict()
    module.validate_policy_bundle(bundle)
    return module, components, bundle


def _evaluate(components, bundle, output, *, stochastic=False, base_seed=2**53 + 1):
    runtime = RuntimeConfig(device="cpu", num_envs=1)
    result = _load_evaluate_module().evaluate_serialized_policy(
        scenario_components=components,
        runtime=runtime,
        resolved_runtime=resolve_launcher_runtime(runtime, launcher_environment={}),
        evaluation_protocol=EvaluationProtocol(
            num_episodes=1, episode_seeds=[11], metrics=["total_cost"]
        ),
        horizon=1,
        policy_bundle=bundle,
        base_seed=base_seed,
        stochastic=stochastic,
        output_dir=output,
    )
    [path] = output.rglob("manifest.json")
    return result, ExperimentManifest.load(path), json.loads(path.read_text())


def test_real_saved_mlp_manifest_has_policy_provenance(evaluated_bundle, tmp_path):
    _, components, bundle = evaluated_bundle
    result, loaded, payload = _evaluate(components, bundle, tmp_path)
    assert len(result.episode_records) == 1
    assert "policy_evaluation" in payload["extra"]
    assert loaded.extra == payload["extra"]


@pytest.mark.parametrize("base_seed", [2**53 + 1, 2**63 - 1])
def test_distinct_bundles_and_modes_persist_exact_metadata(evaluated_bundle, tmp_path, base_seed):
    import copy
    import re

    from inventory_lab.distributed import SEED_STRIDE

    module, components, bundle = evaluated_bundle
    changed = copy.deepcopy(bundle)
    next(iter(changed["actor_state_dict"].values())).add_(0.25)
    identities = []
    digests = []
    for index, candidate in enumerate((bundle, changed)):
        for stochastic in (False, True):
            # Exercise the file input as well as the in-memory input.
            path = module.save_policy_bundle(candidate, tmp_path / f"bundle-{index}.pt")
            result, loaded, payload = _evaluate(
                components, path if stochastic else candidate,
                tmp_path / f"run-{index}-{stochastic}",
                stochastic=stochastic, base_seed=base_seed,
            )
            metadata = payload["extra"]["policy_evaluation"]
            assert metadata == {
                "schema_version": 1,
                "policy_family": "torchrl_native_mlp",
                "bundle_schema_version": 4,
                "bundle_digest_algorithm": "sha256",
                "bundle_digest_schema_version": 1,
                "bundle_digest": module.policy_bundle_digest(candidate),
                "stochastic": stochastic,
                "base_seed": base_seed,
                "rank_seed_stride": SEED_STRIDE,
            }
            assert re.fullmatch("[0-9a-f]{64}", metadata["bundle_digest"])
            assert type(metadata["base_seed"]) is int
            assert type(metadata["stochastic"]) is bool
            assert loaded.extra["policy_evaluation"] == metadata
            assert loaded.execution_identity.to_dict() == result.metadata["execution_identity"]
            identities.append(loaded.execution_identity)
            digests.append(metadata["bundle_digest"])
    assert len(set(identities)) == 1
    assert digests[0] == digests[1]
    assert digests[2] == digests[3]
    assert digests[0] != digests[2]


def test_older_manifest_without_policy_metadata_still_loads(evaluated_bundle, tmp_path):
    _, components, bundle = evaluated_bundle
    _, _, payload = _evaluate(components, bundle, tmp_path / "new")
    payload["extra"] = {"existing_metadata": "preserved"}
    old = tmp_path / "old.json"
    old.write_text(json.dumps(payload))
    assert ExperimentManifest.load(old).extra == {"existing_metadata": "preserved"}
    del payload["extra"]
    old.write_text(json.dumps(payload))
    assert ExperimentManifest.load(old).extra == {}


def test_digest_uses_loaded_snapshot_without_rereading_file(evaluated_bundle, tmp_path, monkeypatch):
    import copy

    module, components, bundle = evaluated_bundle
    evaluate = _load_evaluate_module()
    original_load = evaluate.load_checkpoint
    path = module.save_policy_bundle(bundle, tmp_path / "bundle.pt")
    changed = copy.deepcopy(bundle)
    changed["action_config"]["scale"] = 2.0
    loads = []

    def load_then_replace(source):
        loaded = original_load(source)
        loads.append(loaded)
        module.save_policy_bundle(changed, path)
        return loaded

    monkeypatch.setattr(evaluate, "load_checkpoint", load_then_replace)
    constructed = []
    original_construct = evaluate.NativeMLPPolicy.from_checkpoint

    def construct(snapshot, **kwargs):
        assert snapshot is loads[0]
        constructed.append(snapshot)
        return original_construct(snapshot, **kwargs)

    monkeypatch.setattr(evaluate.NativeMLPPolicy, "from_checkpoint", construct)
    # _evaluate loads a new module, so invoke this module explicitly.
    runtime = RuntimeConfig(device="cpu", num_envs=1)
    evaluate.evaluate_serialized_policy(
        scenario_components=components, runtime=runtime,
        resolved_runtime=resolve_launcher_runtime(runtime, launcher_environment={}),
        evaluation_protocol=EvaluationProtocol(num_episodes=1, episode_seeds=[11], metrics=["total_cost"]),
        horizon=1, policy_bundle=path, stochastic=False, output_dir=tmp_path / "result",
    )
    [manifest] = (tmp_path / "result").rglob("manifest.json")
    assert len(loads) == len(constructed) == 1
    digest = ExperimentManifest.load(manifest).extra["policy_evaluation"]["bundle_digest"]
    assert digest == module.policy_bundle_digest(bundle)
    assert digest != module.policy_bundle_digest(original_load(path))


def test_unencodable_bundle_fails_before_allocation_or_persistence(evaluated_bundle, tmp_path, monkeypatch):
    _, components, bundle = evaluated_bundle
    evaluate = _load_evaluate_module()
    bundle["actor_state_dict"]["unsupported"] = object()

    def unexpected(*args, **kwargs):
        pytest.fail("invalid bundle reached allocation or persistence")

    monkeypatch.setattr(evaluate.NativeMLPPolicy, "from_checkpoint", unexpected)
    monkeypatch.setattr(evaluate, "run_scenario_evaluation", unexpected)
    monkeypatch.setattr(evaluate, "save_results", unexpected)
    runtime = RuntimeConfig(device="cpu", num_envs=1)
    with pytest.raises(TypeError, match="unsupported policy bundle digest"):
        evaluate.evaluate_serialized_policy(
            scenario_components=components, runtime=runtime,
            resolved_runtime=resolve_launcher_runtime(runtime, launcher_environment={}),
            evaluation_protocol=EvaluationProtocol(num_episodes=1, episode_seeds=[11], metrics=["total_cost"]),
            horizon=1, policy_bundle=bundle, output_dir=tmp_path / "uncreated",
        )
    assert not (tmp_path / "uncreated").exists()


def test_nonzero_rank_does_not_persist(evaluated_bundle, tmp_path, monkeypatch):
    from tests.unit.test_torchrl_native_mlp_model import _distributed_runtime

    _, components, bundle = evaluated_bundle
    evaluate = _load_evaluate_module()
    resolved, dist_info = _distributed_runtime()
    sentinel = object()
    monkeypatch.setattr(evaluate.NativeMLPPolicy, "from_checkpoint", lambda *args, **kwargs: object())
    monkeypatch.setattr(evaluate, "run_scenario_evaluation", lambda **kwargs: sentinel)

    def unexpected(*args, **kwargs):
        pytest.fail("nonzero rank attempted user-facing IO")

    for name in ("build_scenario_manifest", "print_summary_table", "save_results"):
        monkeypatch.setattr(evaluate, name, unexpected)
    assert evaluate.evaluate_serialized_policy(
        scenario_components=components, runtime=resolved.runtime, resolved_runtime=resolved,
        evaluation_protocol=EvaluationProtocol(num_episodes=2, episode_seeds=[11, 12], metrics=["total_cost"]),
        horizon=1, policy_bundle=bundle, stochastic=False, dist_info=dist_info,
        output_dir=tmp_path / "uncreated",
    ) is sentinel
    assert not (tmp_path / "uncreated").exists()
