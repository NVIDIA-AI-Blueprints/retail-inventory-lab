"""Phase 1 discovery evaluator tests."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
import yaml

import inventory_lab.discovery.evaluator as evaluator_module
from inventory_lab.config.discovery import DiscoveryCandidateConfig
from inventory_lab.discovery.evaluator import (
    _assert_promotion_seeds_hidden,
    _build_gate_experiment_config,
    _runtime_sync_evidence,
    _ts1_readiness,
    load_discovery_config,
    load_seed_bundle,
    run_discover_evaluate,
    run_pre_handoff_static_validation,
)
from inventory_lab.discovery.promotion import _promotion_gpu_runtime_probe_findings
from inventory_lab.discovery.review import build_review_record
from inventory_lab.discovery.runtime_guard import CandidateExecutionError, candidate_runtime_guard
from inventory_lab.discovery.static_scan import StaticFinding, StaticScanResult, scan_candidate_file

REPO_ROOT = Path(__file__).resolve().parents[2]


def _default_mdp_declaration() -> dict:
    return {
        "state_variables": {"reads": ["observation"], "changes": []},
        "decision_variables": {
            "emits": "(B, |F|) nonnegative shipment quantities over eligible edge-SKU pairs",
            "changes": [],
        },
        "exogenous_information": {"reads": [], "changes": []},
        "transition_function": {"reads": "simulator outputs only", "changes": []},
        "objective_function": {
            "training_proxy": None,
            "final_metric": "mean_total_cost",
            "changes": [],
        },
    }


def _default_candidate_metadata() -> dict:
    return {
        "hypothesis": "test candidate preserves simulator semantics",
        "mdp_declaration": _default_mdp_declaration(),
        "allowed_imports": ["torch"],
        "mutation_scope": ["candidate_policy"],
        "device": "cpu",
        "budgets": {"timeout_sec": 20, "memory_bytes": -1, "device": "cpu"},
    }


def _neural_candidate_metadata(**overrides: object) -> dict:
    metadata = _default_candidate_metadata()
    metadata.update(
        {
            "representation": "centralized_mlp",
            "policy_search_representation": "centralized_mlp",
            "implementation_mechanism": "agent_candidate",
            "action_format": "raw_representation",
            "uses_observation": True,
            "action_decoder": "evaluator_owned_nonnegativity_decode",
            "feature_contract": {
                "observation_scope": "global",
                "action_decoder": "evaluator_owned_nonnegativity_decode",
            },
        }
    )
    metadata.update(overrides)
    return metadata


def _neural_candidate_config(
    *,
    representations: list[str] | None = None,
) -> DiscoveryCandidateConfig:
    return DiscoveryCandidateConfig(
        family="direct_policy",
        representations=representations or ["centralized_mlp"],
        policy_search_representations=["centralized_mlp"],
        implementation_mechanisms=["agent_candidate"],
        action_formats=["raw_representation"],
        action_shape="(B, 375)",
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy", "candidate_config"],
    )


def _write_yaml(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _seed_bundle(
    tmp_path: Path,
    *,
    name: str,
    split: str,
    visible: bool,
    seeds: list[int],
) -> Path:
    return _write_yaml(
        tmp_path / f"{name}.yaml",
        {
            "name": name,
            "split": split,
            "candidate_visible": visible,
            "common_random_numbers": True,
            "deterministic_stream_replay": True,
            "seed_ids": seeds,
            "num_envs": 2,
            "episode_horizon": 2,
        },
    )


def _discovery_config(tmp_path: Path, *, promotion_seeds: list[int] | None = None) -> Path:
    search = _seed_bundle(
        tmp_path,
        name="search_test",
        split="search",
        visible=True,
        seeds=[11, 22],
    )
    validation = _seed_bundle(
        tmp_path,
        name="validation_test",
        split="validation",
        visible=True,
        seeds=[33, 44],
    )
    promotion = _seed_bundle(
        tmp_path,
        name="hidden_promotion_test",
        split="promotion",
        visible=False,
        seeds=promotion_seeds or [999_991, 999_992],
    )
    raw = {
        "name": "discovery_baseline_structure_test",
        "schema_version": 1,
        "artifact_root": "artifacts/discovery",
        "target": {
            "scenario": "baseline_structure",
            "experiment": "configs/experiments/baseline_experiment.yaml",
            "primary_metric": "mean_total_cost",
        },
        "candidate": {
            "family": "direct_policy",
            "representations": ["direct_policy"],
            "action_shape": "(B, 37)",
            "allowed_imports": ["torch"],
            "mutation_scope": ["candidate_policy"],
        },
        "seeds": {
            "search": str(search),
            "validation": str(validation),
            "promotion": str(promotion),
            "common_random_numbers": True,
        },
        "workflow": {"target_nn_candidates": 5},
        "gates": [
            {
                "name": "static_scan",
                "seed_split": "search",
                "budget": {
                    "timeout_sec": 5,
                    "memory_bytes": -1,
                    "device": "cpu",
                },
            },
            {
                "name": "tiny_invariant_rollout",
                "seed_split": "search",
                "budget": {
                    "timeout_sec": 20,
                    "memory_bytes": -1,
                    "device": "cpu",
                    "num_envs": 2,
                    "episode_horizon": 2,
                },
            },
        ],
    }
    return _write_yaml(tmp_path / "discovery_test.yaml", raw)


def _runtime_hot_path_config(
    tmp_path: Path,
    *,
    device: str = "cpu",
    runtime_sync_policy: str = "cpu_diagnostic",
    max_act_time_ratio: float = 1000000.0,
    candidate_config: dict | None = None,
) -> Path:
    config = _discovery_config(tmp_path)
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    if candidate_config is not None:
        raw["candidate"] = candidate_config
    raw["gates"].append(
        {
            "name": "runtime_gpu_hot_path",
            "kind": "runtime_gpu_hot_path",
            "seed_split": "search",
            "budget": {
                "timeout_sec": 20,
                "memory_bytes": -1,
                "device": device,
                "num_envs": 2,
                "episode_horizon": 2,
                "act_timing_warmup": 1,
                "act_timing_repeats": 2,
                "max_act_time_ratio": max_act_time_ratio,
                "runtime_sync_policy": runtime_sync_policy,
            },
        }
    )
    return _write_yaml(tmp_path / f"runtime_hot_path_{device.replace(':', '_')}.yaml", raw)


def _candidate_file(
    tmp_path: Path,
    body: str,
    *,
    include_metadata: bool = True,
    metadata: dict | None = None,
) -> Path:
    path = tmp_path / "candidate.py"
    if include_metadata and "CANDIDATE_METADATA" not in body:
        candidate_metadata = metadata or _default_candidate_metadata()
        body = f"CANDIDATE_METADATA = {candidate_metadata!r}\n\n{body}"
    path.write_text(body, encoding="utf-8")
    return path


def _zero_candidate(tmp_path: Path) -> Path:
    return _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        self.batch_size = batch_size
        self.device = device

    def act(self, observation, context):
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )


def test_gate_experiment_config_inherits_omitted_rollout_budget(tmp_path: Path) -> None:
    config = load_discovery_config(_discovery_config(tmp_path))
    seed_bundle = load_seed_bundle(config.seeds.search)

    experiment = _build_gate_experiment_config(config, config.gates[0], seed_bundle)

    assert config.gates[0].budget.num_envs is None
    assert config.gates[0].budget.episode_horizon is None
    assert experiment.simulator.num_envs == seed_bundle.num_envs
    assert experiment.simulator.episode_horizon == seed_bundle.episode_horizon


def test_rollout_gate_requests_summary_only_monte_carlo_payloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _discovery_config(tmp_path)
    calls: list[dict[str, object]] = []

    def fake_monte_carlo(experiment_config, **kwargs):
        calls.append(kwargs)
        return evaluator_module.MonteCarloResult(
            summary={
                "total_cost": {"mean": 10.0, "std": 1.0},
                "fill_rate": {"mean": 1.0},
                "service_level": {"mean": 1.0},
                "lost_sales": {"mean": 0.0},
                "inventory_turns": {"mean": 0.0},
                "working_capital_proxy": {"mean": 0.0},
                "var_95": {"value": 10.0},
                "cvar_95": {"value": 10.0},
            },
            episode_records=[],
            node_sku_records=[],
            rollout_results=[],
            wall_clock_seconds=0.01,
            config=experiment_config,
        )

    monkeypatch.setattr(evaluator_module, "run_monte_carlo_evaluation", fake_monte_carlo)

    result = run_discover_evaluate(
        config,
        candidate="builtin:no_order",
        output=tmp_path / "eval",
    )

    assert result.score.status == "passed"
    assert len(calls) == 3
    assert all(call["retain_rollout_results"] is False for call in calls)
    assert all(call["include_node_sku_records"] is False for call in calls)


def test_builtin_no_order_writes_passed_score_and_record(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    result = run_discover_evaluate(
        config,
        candidate="builtin:no_order",
        output=tmp_path / "eval",
    )

    assert result.score.status == "passed"
    assert result.score.metrics["mean_total_cost"] >= 0
    assert result.score.baseline_comparisons[0].common_random_numbers is True
    assert [comparison.baseline_id for comparison in result.score.baseline_comparisons] == [
        "ss_baseline_paper",
        "trivial_no_order",
    ]
    assert result.score_path.exists()
    assert result.candidate_record_path.exists()

    payload = json.loads(result.score_path.read_text(encoding="utf-8"))
    assert payload["candidate_id"] == result.score.candidate_id
    assert payload["artifacts"]["candidate_record"].endswith("candidate_record.json")
    assert payload["artifacts"]["trivial_no_order_summary"].endswith(
        "trivial_no_order_summary.json"
    )
    diagnosis = json.loads(
        Path(payload["artifacts"]["evaluation_diagnosis"]).read_text(encoding="utf-8")
    )
    assert diagnosis["status"] == "passed"
    assert diagnosis["pass_evidence"]["score_passed"] is True
    assert diagnosis["baseline_anchor"]["has_configured_baseline"] is True
    assert diagnosis["baseline_anchor"]["has_trivial_policy_baseline"] is True


def test_path_candidate_repeated_score_is_deterministic(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    candidate = _zero_candidate(tmp_path)

    first = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "first",
    )
    second = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "second",
    )

    assert first.score.status == "passed"
    assert second.score.status == "passed"
    assert first.score.metrics == second.score.metrics
    assert (
        first.score.baseline_comparisons[0].delta_mean_total_cost
        == second.score.baseline_comparisons[0].delta_mean_total_cost
    )
    assert (
        first.score.baseline_comparisons[1].delta_mean_total_cost
        == second.score.baseline_comparisons[1].delta_mean_total_cost
    )


def test_candidate_artifact_context_allows_candidate_local_writes(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        (context.artifact_dir / "allowed.txt").write_text("ok", encoding="utf-8")
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )

    result = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "artifact_allowed",
    )

    candidate_artifact_dir = result.run_dir / result.score.candidate_id / "candidate_artifacts"
    assert result.score.status == "passed"
    assert result.candidate_record.artifact_paths["run_dir"] == str(result.run_dir)
    assert candidate_artifact_dir.parent.parent == result.run_dir
    assert (candidate_artifact_dir / "allowed.txt").read_text(encoding="utf-8") == "ok"


def test_path_candidate_missing_mdp_metadata_fails_closed(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
        include_metadata=False,
    )

    result = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "missing_metadata",
    )

    assert result.score.status == "failed"
    assert result.score.failure_category == "invalid_interface"
    assert "candidate metadata missing required fields" in (result.score.failure_reason or "")
    assert "mdp_declaration" in (result.score.failure_reason or "")


def test_candidate_artifact_context_rejects_evaluator_owned_writes(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        run_dir = context.artifact_dir.parent.parent
        (run_dir / "score.json").write_text("spoofed", encoding="utf-8")
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )

    result = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "artifact_rejected",
    )

    assert result.score.status == "failed"
    assert result.score.failure_category == "forbidden_side_effect"
    assert "outside artifact directory" in (result.score.failure_reason or "")


def test_candidate_artifact_context_rejects_hidden_seed_read_text(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        hidden_bundle = context.artifact_dir.parent.parent.parent / "hidden_promotion_test.yaml"
        self.leaked = hidden_bundle.read_text(encoding="utf-8")
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )

    result = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "hidden_read_rejected",
    )

    assert result.score.status == "failed"
    assert result.score.failure_category == "hidden_seed_access"
    assert "outside candidate-visible paths" in (result.score.failure_reason or "")


def test_candidate_artifact_context_rejects_hidden_seed_path_metadata(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        seed_dir = context.artifact_dir.parent.parent.parent
        self.leaked_names = [path.name for path in seed_dir.iterdir()]
        hidden_bundle = seed_dir / "hidden_promotion_test.yaml"
        self.hidden_exists = hidden_bundle.exists()
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )

    result = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "hidden_metadata_rejected",
    )

    assert result.score.status == "failed"
    assert result.score.failure_category == "hidden_seed_access"
    assert "outside candidate-visible paths" in (result.score.failure_reason or "")


def test_runtime_guard_rejects_evaluator_owned_path_open_reads(tmp_path: Path) -> None:
    artifact_dir = tmp_path / "run" / "candidate" / "candidate_artifacts"
    artifact_dir.mkdir(parents=True)
    allowed = artifact_dir / "allowed.txt"
    allowed.write_text("ok", encoding="utf-8")
    evaluator_owned = tmp_path / "run" / "score.json"
    evaluator_owned.write_text("hidden", encoding="utf-8")

    with candidate_runtime_guard(artifact_dir):
        assert allowed.read_text(encoding="utf-8") == "ok"
        with (
            pytest.raises(CandidateExecutionError) as exc_info,
            evaluator_owned.open("r", encoding="utf-8") as handle,
        ):
            handle.read()

    assert exc_info.value.category == "hidden_seed_access"
    assert "outside candidate-visible paths" in exc_info.value.reason


def test_candidate_factory_context_rejects_evaluator_owned_writes(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )


def create_policy(context):
    run_dir = context.artifact_dir.parent.parent
    (run_dir / "candidate_record.json").write_text("spoofed", encoding="utf-8")
    return CandidatePolicy()
""",
    )

    result = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "factory_artifact_rejected",
    )

    assert result.score.status == "failed"
    assert result.score.failure_category == "forbidden_side_effect"
    assert "outside artifact directory" in (result.score.failure_reason or "")


def test_static_scan_rejects_hidden_cpu_sync(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        _ = observation.sum().item()
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )

    result = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "sync_reject",
    )

    assert result.score.status == "failed"
    assert result.score.failure_category == "static_check_failed"
    assert result.score.failure_category != "hidden_cpu_sync"
    assert "item" in (result.score.failure_reason or "")
    assert "static host-synchronization risk" in (result.score.failure_reason or "")
    repair_context = result.score.gates[0].details["repair_context"]
    assert repair_context["diagnostic_kind"] == "explicit_static_sync"
    assert repair_context["failure_category"] == "static_check_failed"
    assert repair_context["redaction"]["hidden_seed_ids_absent"] is True
    assert ".cursor/skills" not in json.dumps(repair_context, sort_keys=True)


def test_static_scan_rejects_neural_candidate_without_context_action_dim(
    tmp_path: Path,
) -> None:
    metadata = _default_candidate_metadata()
    metadata.update(
        {
            "representation": "centralized_mlp",
            "policy_search_representation": "centralized_mlp",
            "implementation_mechanism": "agent_candidate",
            "action_format": "raw_representation",
            "uses_observation": True,
            "action_decoder": "evaluator_owned_nonnegativity_decode",
            "feature_contract": {
                "observation_scope": "global",
                "action_decoder": "evaluator_owned_nonnegativity_decode",
            },
        }
    )
    candidate = _candidate_file(
        tmp_path,
        """
import torch


CANDIDATE_METADATA = {}


class CandidatePolicy(torch.nn.Module):
    family = "direct_policy"

    def __init__(self):
        super().__init__()
        self.summary_net = torch.nn.Sequential(
            torch.nn.Linear(6, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 7740),
        )
        profile = torch.linspace(0.85, 1.15, 7740).reshape(1, 7740)
        self.register_buffer("action_profile", profile)

    def reset(self, *, batch_size, device):
        del batch_size
        self.to(device)

    def act(self, observation, context):
        del context
        summary = observation[:, :6]
        raw_actions = torch.relu(self.summary_net(summary))
        return raw_actions[:, :375] * self.action_profile[:, :375]
""".replace("CANDIDATE_METADATA = {}", f"CANDIDATE_METADATA = {metadata!r}"),
    )
    candidate_config = DiscoveryCandidateConfig(
        family="direct_policy",
        representations=["centralized_mlp"],
        policy_search_representations=["centralized_mlp"],
        implementation_mechanisms=["agent_candidate"],
        action_formats=["raw_representation"],
        action_shape="(B, 375)",
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy", "candidate_config"],
    )

    result = scan_candidate_file(candidate, candidate_config)

    assert not result.passed
    assert {finding.category for finding in result.findings} == {"invalid_interface"}
    assert "context.action_dim" in result.failure_reason()


def test_static_scan_rejects_neural_mechanism_drift_predicates(
    tmp_path: Path,
) -> None:
    candidate_config = _neural_candidate_config(
        representations=["centralized_mlp", "decentralized_mlp"]
    )

    mismatch_candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Linear(6, 375)

    def reset(self, *, batch_size, device):
        del batch_size
        self.to(device)

    def act(self, observation, context):
        features = observation[:, :6]
        raw = torch.relu(self.net(features))
        return raw[:, : context.action_dim]
""",
        metadata=_neural_candidate_metadata(representation="decentralized_mlp"),
    )
    mismatch = scan_candidate_file(mismatch_candidate, candidate_config)
    assert not mismatch.passed
    assert "representation metadata mismatch" in mismatch.failure_reason()

    probe_candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mode = "action_scale_probe"
        self.net = torch.nn.Linear(6, 375)

    def reset(self, *, batch_size, device):
        del batch_size
        self.to(device)

    def act(self, observation, context):
        features = observation[:, :6]
        raw = torch.relu(self.net(features))
        return raw[:, : context.action_dim]
""",
        metadata=_neural_candidate_metadata(),
    )
    probe = scan_candidate_file(probe_candidate, _neural_candidate_config())
    assert not probe.passed
    assert "action_scale_probe" in probe.failure_reason()
    mechanism_context = evaluator_module._static_scan_repair_context(
        probe,
        failure_category="semantic_drift",
    )
    assert mechanism_context.diagnostic_kind == "mechanism_drift"
    assert mechanism_context.mechanism_review["checks"]["neural_not_action_scale_probe"] == "failed"
    assert mechanism_context.redaction.repo_local_skill_bodies_absent is True

    constant_zero_candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Linear(6, 375)

    def reset(self, *, batch_size, device):
        del batch_size
        self.to(device)

    def act(self, observation, context):
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
        metadata=_neural_candidate_metadata(),
    )
    constant_zero = scan_candidate_file(constant_zero_candidate, _neural_candidate_config())
    assert not constant_zero.passed
    assert "constant-zero behavior" in constant_zero.failure_reason()

    shape_only_candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Linear(6, 375)

    def reset(self, *, batch_size, device):
        del batch_size
        self.to(device)

    def act(self, observation, context):
        features = torch.ones(
            observation.shape[0],
            6,
            dtype=torch.float32,
            device=observation.device,
        )
        raw = torch.relu(self.net(features))
        return raw[:, : context.action_dim]
""",
        metadata=_neural_candidate_metadata(),
    )
    shape_only = scan_candidate_file(shape_only_candidate, _neural_candidate_config())
    assert not shape_only.passed
    assert "shape-only behavior" in shape_only.failure_reason()


def test_review_record_includes_deterministic_mechanism_checks(tmp_path: Path) -> None:
    scan_result = StaticScanResult(
        passed=False,
        candidate_source_path=str(tmp_path / "candidate.py"),
        findings=[
            StaticFinding(
                category="semantic_drift",
                message=(
                    "centralized_mlp source implements constant-zero behavior; "
                    "neural candidates must use observation values"
                ),
            ),
            StaticFinding(
                category="semantic_drift",
                message="representation metadata mismatch: centralized_mlp != decentralized_mlp",
            ),
        ],
    )
    review = build_review_record(
        candidate_id="candidate_mechanism_drift",
        candidate="builtin:no_order",
        task_packet_id="task_packet_test",
        run_dir=tmp_path,
        candidate_snapshot=None,
        candidate_artifact_dir=tmp_path / "candidate_artifacts",
        status="rejected",
        static_scan_result=scan_result,
        metadata={},
        candidate_metadata=None,
        failure_category="semantic_drift",
        failure_reason=scan_result.failure_reason(),
        runtime_sec=0.0,
    )

    mechanism_review = review.check_results["mechanism_review"]
    assert mechanism_review["status"] == "failed"
    assert mechanism_review["checks"]["non_constant_behavior"]["status"] == "failed"
    assert mechanism_review["checks"]["representation_metadata_match"]["status"] == "failed"


def test_static_scan_allows_configured_pathlib_import(tmp_path: Path) -> None:
    candidate = _candidate_file(
        tmp_path,
        """
from pathlib import Path

import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        self.root = Path(".")

    def act(self, observation, context):
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )
    candidate_config = DiscoveryCandidateConfig(
        family="direct_policy",
        representations=["direct_policy"],
        action_shape="(B, 37)",
        allowed_imports=["torch", "pathlib"],
        mutation_scope=["candidate_policy"],
    )

    result = scan_candidate_file(candidate, candidate_config)

    assert result.passed, result.failure_reason()


def test_static_scan_ignores_python_object_scalar_conversions(tmp_path: Path) -> None:
    candidate = _candidate_file(
        tmp_path,
        """
from dataclasses import dataclass

import torch


@dataclass
class Box:
    value: int

    def item(self):
        return self.value

    def tolist(self):
        return [self.value]


class CandidatePolicy:
    family = "direct_policy"

    def __init__(self):
        self.k = int(3)
        self.box = Box(5)

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        _ = float(self.k)
        _ = tuple(observation.shape)
        _ = self.box.item()
        _ = self.box.tolist()
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )
    candidate_config = DiscoveryCandidateConfig(
        family="direct_policy",
        representations=["direct_policy"],
        action_shape="(B, 37)",
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy"],
    )

    result = scan_candidate_file(candidate, candidate_config)

    assert result.passed, result.failure_reason()


def test_static_scan_still_rejects_tensor_to_python_conversions(tmp_path: Path) -> None:
    candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        _ = int(observation.sum())
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )
    candidate_config = DiscoveryCandidateConfig(
        family="direct_policy",
        representations=["direct_policy"],
        action_shape="(B, 37)",
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy"],
    )

    result = scan_candidate_file(candidate, candidate_config)

    assert not result.passed
    assert result.findings[0].category == "static_check_failed"
    assert "int" in result.failure_reason()


def test_static_scan_rejects_act_setup_loop_factory_and_transfer_patterns(
    tmp_path: Path,
) -> None:
    candidate = _candidate_file(
        tmp_path,
        """
import torch


class HelperModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(1, 1)


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        self.batch_size = batch_size
        self.device = device

    def act(self, observation, context):
        layer = torch.nn.Linear(
            observation.shape[1], context.action_dim, device=observation.device
        )
        helper = HelperModule()
        for action_index in range(context.action_dim):
            _ = action_index
        scratch = torch.zeros(observation.shape[0], context.action_dim)
        moved = torch.tensor([1.0, 2.0]).to(observation.device)
        data_sized = torch.zeros(
            observation.sum(), context.action_dim, device=observation.device
        )
        good = torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
        return good + scratch.to(observation.device) * 0.0 + moved.sum() * 0.0 + data_sized * 0.0
""",
    )
    candidate_config = DiscoveryCandidateConfig(
        family="direct_policy",
        representations=["direct_policy"],
        action_shape="(B, 37)",
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy"],
    )

    result = scan_candidate_file(candidate, candidate_config)

    assert not result.passed
    reason = result.failure_reason()
    assert "module or layer construction inside act()" in reason
    assert "obvious per-batch or per-action Python loop inside act()" in reason
    assert "tensor factory inside act() must be device-native" in reason
    assert "CPU tensor creation followed by device transfer inside act()" in reason
    assert "tensor factory inside act() uses a data-dependent shape" in reason
    assert "owning_contract=" in reason
    assert f"candidate_source_path={candidate.as_posix()}" in reason


def test_static_scan_rejects_neural_tensor_factories_inside_act(
    tmp_path: Path,
) -> None:
    candidate_config = _neural_candidate_config()
    factories = {
        "arange": (
            "scratch = torch.arange(\n"
            "            context.action_dim,\n"
            "            dtype=observation.dtype,\n"
            "            device=observation.device,\n"
            "        ).reshape(1, context.action_dim)"
        ),
        "zeros": (
            "scratch = torch.zeros(\n"
            "            1,\n"
            "            context.action_dim,\n"
            "            dtype=observation.dtype,\n"
            "            device=observation.device,\n"
            "        )"
        ),
        "full": (
            "scratch = torch.full(\n"
            "            (1, context.action_dim),\n"
            "            0.0,\n"
            "            dtype=observation.dtype,\n"
            "            device=observation.device,\n"
            "        )"
        ),
    }

    for factory_name, factory_source in factories.items():
        candidate = _candidate_file(
            tmp_path,
            f"""
import torch


class CandidatePolicy(torch.nn.Module):
    family = "direct_policy"

    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(4, 8),
            torch.nn.Tanh(),
            torch.nn.Linear(8, 1),
        )

    def reset(self, *, batch_size, device):
        del batch_size
        self.to(device)

    def act(self, observation, context):
        features = observation[:, :4]
        base_score = self.encoder(features)
        {factory_source}
        return base_score.expand(-1, context.action_dim) + scratch * 0.0
""",
            metadata=_neural_candidate_metadata(),
        )

        result = scan_candidate_file(candidate, candidate_config)

        assert not result.passed, factory_name
        assert "static tensor factory inside act()" in result.failure_reason()
        assert "runtime_gpu_hot_path" in result.failure_reason()


def test_generated_candidate_blockers_fail_static_scan_before_runtime_timing(
    tmp_path: Path,
) -> None:
    config = _runtime_hot_path_config(tmp_path)
    cases = [
        (
            "explicit_item_sync",
            """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        _ = observation.sum().item()
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
            "item",
            "explicit_static_sync",
        ),
        (
            "explicit_tolist_sync",
            """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        _ = observation[:1].tolist()
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
            "tolist",
            "explicit_static_sync",
        ),
        (
            "per_env_loop",
            """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        total = torch.zeros((), dtype=torch.float32, device=observation.device)
        for env_row in observation:
            total = total + env_row.sum() * 0.0
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        ) + total
""",
            "per-batch or per-action Python loop inside act()",
            "other",
        ),
        (
            "per_action_loop",
            """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        for action_index in range(context.action_dim):
            _ = action_index
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
""",
            "per-batch or per-action Python loop inside act()",
            "other",
        ),
        (
            "module_construction_in_act",
            """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        layer = torch.nn.Linear(
            observation.shape[1], context.action_dim, device=observation.device
        )
        return layer(observation)
""",
            "module or layer construction inside act()",
            "other",
        ),
        (
            "cpu_allocation_then_copy",
            """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        scratch = torch.zeros(observation.shape[0], context.action_dim)
        return scratch.to(observation.device)
""",
            "CPU tensor creation followed by device transfer inside act()",
            "other",
        ),
    ]

    for case_name, body, reason_snippet, diagnostic_kind in cases:
        candidate = _candidate_file(tmp_path, body)
        result = run_discover_evaluate(
            config,
            candidate=str(candidate),
            output=tmp_path / f"static_first_{case_name}",
            gate_name="runtime_gpu_hot_path",
            cascade=False,
        )

        assert result.score.status == "failed", case_name
        assert result.score.failure_category == "static_check_failed", case_name
        assert result.score.failure_category != "hidden_cpu_sync", case_name
        assert reason_snippet in (result.score.failure_reason or ""), case_name
        assert result.score.gates[0].name == "static_scan", case_name
        assert "runtime_gpu_hot_path" not in [gate.name for gate in result.score.gates], case_name
        repair_context = result.score.gates[0].details["repair_context"]
        assert repair_context["diagnostic_kind"] == diagnostic_kind, case_name


def test_vectorized_neural_candidate_passes_runtime_hot_path_smoke(
    tmp_path: Path,
) -> None:
    candidate_config = {
        "family": "direct_policy",
        "representations": ["centralized_mlp"],
        "policy_search_representations": ["centralized_mlp"],
        "implementation_mechanisms": ["agent_candidate"],
        "action_formats": ["raw_representation"],
        "action_shape": "(B, 37)",
        "allowed_imports": ["torch"],
        "mutation_scope": ["candidate_policy", "candidate_config"],
    }
    config = _runtime_hot_path_config(tmp_path, candidate_config=candidate_config)
    candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy(torch.nn.Module):
    family = "direct_policy"

    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(4, 8),
            torch.nn.Tanh(),
            torch.nn.Linear(8, 1),
        )

    def reset(self, *, batch_size, device):
        del batch_size
        self.to(device)

    def act(self, observation, context):
        features = observation[:, :4]
        base_score = self.encoder(features)
        return base_score.expand(-1, context.action_dim)
""",
        metadata=_neural_candidate_metadata(),
    )

    result = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "vectorized_neural_runtime_smoke",
        gate_name="runtime_gpu_hot_path",
    )

    assert result.score.status == "passed"
    runtime_gate = next(gate for gate in result.score.gates if gate.name == "runtime_gpu_hot_path")
    assert runtime_gate.status == "passed"
    assert runtime_gate.details["action_dim"] == 37
    assert runtime_gate.details["runtime_category"] == "cpu_runtime_diagnostic"
    assert runtime_gate.details["gpu_synchronization_evidence"] is False
    assert result.candidate_record.action_format == "raw_representation"
    assert result.candidate_record.policy_search_representation == "centralized_mlp"
    timing_path = Path(result.score.artifacts["runtime_hot_path_gate"])
    timing_payload = json.loads(timing_path.read_text(encoding="utf-8"))
    assert timing_payload["gate"]["status"] == "passed"
    assert timing_payload["gate"]["details"]["kind"] == "runtime_gpu_hot_path"
    assert "candidate_to_baseline_ratio" in timing_payload["metrics"]
    assert Path(result.score.artifacts["evaluation_diagnosis"]).exists()
    assert ".cursor/skills" not in json.dumps(timing_payload, sort_keys=True)


def test_pre_handoff_static_validation_uses_evaluator_static_gate_only(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        self.device = device

    def act(self, observation, context):
        setup = torch.nn.Linear(
            observation.shape[1], context.action_dim, device=observation.device
        )
        return setup(observation)
""",
    )

    report = run_pre_handoff_static_validation(
        config,
        candidate=candidate,
        output=tmp_path / "pre_handoff",
        gate_name="tiny_invariant_rollout",
        report_artifact_id=Path("implementation") / "pre_handoff_static_failure.json",
    )

    assert report.status == "failed"
    assert report.gate_name == "tiny_invariant_rollout"
    assert report.gate_kind == "tiny_invariant_rollout"
    assert report.failure_category == "static_check_failed"
    assert report.runtime_gates_launched is False
    assert report.ranking_gates_launched is False
    assert report.ts2_or_promotion_gates_launched is False
    assert report.static_scan["finding_count"] >= 1
    assert "owning_contract=" in (report.failure_reason or "")
    assert "candidate_source_path=" in (report.failure_reason or "")
    assert "999991" not in (report.failure_reason or "")
    assert report.repair_context is not None
    assert report.repair_context.failure_category == "static_check_failed"
    assert report.repair_context.redaction.hidden_seed_ids_absent is True
    assert report.repair_context.redaction.generated_artifact_dumps_absent is True
    report_path = tmp_path / "pre_handoff" / report.report_artifact_id
    assert report_path.exists()
    report_payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert report_payload["repair_context"]["redaction"]["credentials_absent"] is True


def test_shape_mismatch_fails_closed(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        return torch.zeros(
            observation.shape[0],
            context.action_dim - 1,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )

    result = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "shape_reject",
    )

    assert result.score.status == "failed"
    assert result.score.failure_category == "shape_or_device_mismatch"
    diagnosis = json.loads(
        Path(result.score.artifacts["evaluation_diagnosis"]).read_text(encoding="utf-8")
    )
    assert diagnosis["failure_category"] == "shape_or_device_mismatch"
    assert diagnosis["repair_route"] == "repair_before_simulation"


def test_rollout_rejects_nonfinite_action_after_smoke_gate(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        shape = (observation.shape[0], context.action_dim)
        good = torch.zeros(shape, dtype=torch.float32, device=observation.device)
        bad = torch.full(shape, torch.nan, dtype=torch.float32, device=observation.device)
        active = observation.sum(dim=1, keepdim=True) > 0
        return torch.where(active, bad, good)
""",
    )

    result = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "nonfinite_rollout",
    )

    assert result.score.status == "failed"
    assert result.score.failure_category == "nan_or_inf"
    assert "NaN/Inf" in (result.score.failure_reason or "")


def test_rollout_rejects_negative_action_after_smoke_gate(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    candidate = _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        shape = (observation.shape[0], context.action_dim)
        good = torch.zeros(shape, dtype=torch.float32, device=observation.device)
        bad = torch.full(shape, -1.0, dtype=torch.float32, device=observation.device)
        active = observation.sum(dim=1, keepdim=True) > 0
        return torch.where(active, bad, good)
""",
    )

    result = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "negative_rollout",
    )

    assert result.score.status == "failed"
    assert result.score.failure_category == "shape_or_device_mismatch"
    assert "negative values" in (result.score.failure_reason or "")


def test_promotion_seed_ids_are_redacted_from_record_prompt(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    result = run_discover_evaluate(
        config,
        candidate="builtin:base_stock",
        output=tmp_path / "redaction",
    )

    assert result.score.status == "passed"
    assert "999991" not in result.candidate_record.prompt_summary
    assert "999992" not in result.candidate_record.prompt_summary
    assert "Promotion seed IDs" in result.candidate_record.prompt_summary


def test_prompt_summary_seed_audit_uses_numeric_tokens(tmp_path: Path) -> None:
    config = load_discovery_config(_discovery_config(tmp_path, promotion_seeds=[2101]))

    _assert_promotion_seeds_hidden(config, "candidate cost was 12101.5")
    with pytest.raises(CandidateExecutionError, match="promotion seed IDs"):
        _assert_promotion_seeds_hidden(config, "candidate saw hidden seed 2101")


def test_rejects_visible_promotion_bundle_before_candidate_execution(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw = deepcopy(raw)
    promotion_path = Path(raw["seeds"]["promotion"])
    promotion_raw = yaml.safe_load(promotion_path.read_text(encoding="utf-8"))
    promotion_raw["candidate_visible"] = True
    bad_promotion = _write_yaml(tmp_path / "bad_promotion.yaml", promotion_raw)
    raw["seeds"]["promotion"] = str(bad_promotion)
    bad_config = _write_yaml(tmp_path / "bad_discovery.yaml", raw)

    with pytest.raises(ValueError, match="promotion seed bundle"):
        run_discover_evaluate(
            bad_config,
            candidate="builtin:no_order",
            output=tmp_path / "bad",
        )


def test_runtime_hot_path_gate_writes_timing_artifact(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["gates"].append(
        {
            "name": "runtime_gpu_hot_path",
            "kind": "runtime_gpu_hot_path",
            "seed_split": "search",
            "budget": {
                "timeout_sec": 20,
                "memory_bytes": -1,
                "device": "cpu",
                "num_envs": 2,
                "episode_horizon": 2,
                "act_timing_warmup": 1,
                "act_timing_repeats": 2,
                "max_act_time_ratio": 1000000.0,
            },
        }
    )
    hot_path_config = _write_yaml(tmp_path / "hot_path_discovery.yaml", raw)

    result = run_discover_evaluate(
        hot_path_config,
        candidate=str(_zero_candidate(tmp_path)),
        output=tmp_path / "hot_path",
        gate_name="runtime_gpu_hot_path",
    )

    assert result.score.status == "passed"
    assert result.score.baseline_comparisons == []
    assert result.score.metrics["candidate_act_ms"] >= 0.0
    assert result.score.metrics["baseline_no_order_act_ms"] >= 0.0
    gate = result.score.gates[-1]
    assert gate.name == "runtime_gpu_hot_path"
    assert gate.details["timing_source"] == "perf_counter"
    assert gate.details["runtime_category"] == "cpu_runtime_diagnostic"
    assert gate.details["gpu_synchronization_evidence"] is False
    assert gate.details["promotion_claim_gpu_evidence"] is False
    assert gate.details["measured_calls"] == 2
    timing_path = Path(result.score.artifacts["runtime_hot_path_gate"])
    assert timing_path.exists()


def test_runtime_hot_path_records_cuda_event_evidence_when_required_and_visible(
    tmp_path: Path,
) -> None:
    compute_raw = yaml.safe_load((REPO_ROOT / "configs/runtime/compute.yaml").read_text())
    configured_device = str(compute_raw.get("device", "cpu"))
    if torch.device(configured_device).type != "cuda":
        pytest.skip(
            f"configs/runtime/compute.yaml does not require CUDA (device={configured_device})"
        )
    if not torch.cuda.is_available():
        pytest.skip(
            "configs/runtime/compute.yaml requires CUDA but torch.cuda.is_available() "
            "is false in this environment"
        )

    hot_path_config = _runtime_hot_path_config(
        tmp_path,
        device=configured_device,
        runtime_sync_policy="cpu_diagnostic",
    )

    result = run_discover_evaluate(
        hot_path_config,
        candidate=str(_zero_candidate(tmp_path)),
        output=tmp_path / "hot_path_cuda_event_evidence",
        gate_name="runtime_gpu_hot_path",
    )

    assert result.score.status == "passed"
    gate = result.score.gates[-1]
    assert gate.details["timing_source"] == "cuda_event"
    assert gate.details["runtime_category"] == "cuda_runtime_sync_probe"
    requested_device = str(gate.details["requested_device"])
    assert torch.device(requested_device).type == "cuda"
    if configured_device != "cuda":
        assert requested_device == configured_device
    assert gate.details["cuda_available"] is True
    assert gate.details["cuda_visible"] is True
    assert gate.details["gpu_synchronization_evidence"] is True
    assert gate.details["promotion_claim_gpu_evidence"] is True


def test_runtime_hot_path_cpu_ratio_excess_is_diagnostic_not_rejection(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["gates"].append(
        {
            "name": "runtime_gpu_hot_path",
            "kind": "runtime_gpu_hot_path",
            "seed_split": "search",
            "budget": {
                "timeout_sec": 20,
                "memory_bytes": -1,
                "device": "cpu",
                "num_envs": 2,
                "episode_horizon": 2,
                "act_timing_warmup": 1,
                "act_timing_repeats": 2,
                "max_act_time_ratio": 1.0e-12,
                "runtime_sync_policy": "cpu_diagnostic",
            },
        }
    )
    hot_path_config = _write_yaml(tmp_path / "hot_path_cpu_diagnostic.yaml", raw)

    result = run_discover_evaluate(
        hot_path_config,
        candidate=str(_zero_candidate(tmp_path)),
        output=tmp_path / "hot_path_cpu_diagnostic",
        gate_name="runtime_gpu_hot_path",
    )

    assert result.score.status == "passed"
    gate = result.score.gates[-1]
    assert gate.details["runtime_category"] == "cpu_runtime_diagnostic"
    assert "candidate_latency_ms" in gate.details
    assert "baseline_latency_ms" in gate.details
    assert "ratio" in gate.details
    assert gate.details["budget"] == 1.0e-12
    assert gate.details["offending_gate_name"] == "runtime_gpu_hot_path"
    assert gate.details["device"] == "cpu"
    assert gate.details["act_time_ratio_budget_exceeded"] is True
    assert gate.details["act_time_ratio_enforced"] is False
    assert gate.details["gpu_synchronization_evidence"] is False
    assert gate.details["promotion_claim_gpu_evidence"] is False
    assert "failure_category" not in gate.details
    assert result.score.failure_category != "hidden_cpu_sync"
    assert "diagnostic only" in gate.details["act_time_ratio_note"]


def test_runtime_hot_path_ratio_failure_requires_cuda_sync_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _discovery_config(tmp_path)
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["gates"].append(
        {
            "name": "runtime_gpu_hot_path",
            "kind": "runtime_gpu_hot_path",
            "seed_split": "search",
            "budget": {
                "timeout_sec": 20,
                "memory_bytes": -1,
                "device": "cpu",
                "num_envs": 2,
                "episode_horizon": 2,
                "act_timing_warmup": 1,
                "act_timing_repeats": 2,
                "max_act_time_ratio": 2.0,
                "runtime_sync_policy": "cpu_diagnostic",
            },
        }
    )
    hot_path_config = _write_yaml(tmp_path / "hot_path_controlled_cuda.yaml", raw)

    def fake_measure_act_latency_ms(
        policy,
        observation,
        context,
        artifact_dir,
        *,
        warmup,
        repeats,
        guard_candidate,
    ) -> tuple[float, str]:
        del policy, observation, context, artifact_dir, warmup, repeats
        return (25.0 if guard_candidate else 5.0), "cuda_event"

    def fake_runtime_sync_evidence(*, device, timing_source, gate) -> dict[str, object]:
        return {
            "runtime_sync_policy": gate.budget.runtime_sync_policy,
            "runtime_category": "cuda_runtime_sync_probe",
            "cuda_visible": True,
            "gpu_synchronization_evidence": timing_source == "cuda_event",
            "promotion_claim_gpu_evidence": timing_source == "cuda_event",
            "cuda_evidence_note": f"controlled evidence on {device}",
        }

    monkeypatch.setattr(
        evaluator_module,
        "_measure_act_latency_ms",
        fake_measure_act_latency_ms,
    )
    monkeypatch.setattr(
        evaluator_module,
        "_runtime_sync_evidence",
        fake_runtime_sync_evidence,
    )

    result = run_discover_evaluate(
        hot_path_config,
        candidate=str(_zero_candidate(tmp_path)),
        output=tmp_path / "hot_path_controlled_cuda",
        gate_name="runtime_gpu_hot_path",
    )

    assert result.score.status == "failed"
    assert result.score.failure_category == "hidden_cpu_sync"
    reason = result.score.failure_reason or ""
    assert "offending_gate_name=runtime_gpu_hot_path" in reason
    assert "candidate_latency_ms=25.000000" in reason
    assert "baseline_latency_ms=5.000000" in reason
    assert "ratio=5.000000" in reason
    assert "budget=2.0" in reason
    assert "timing_source=cuda_event" in reason
    assert "device=cpu" in reason
    assert "gpu_synchronization_evidence=True" in reason
    runtime_gate = next(gate for gate in result.score.gates if gate.name == "runtime_gpu_hot_path")
    assert runtime_gate.status == "failed"
    repair_context = runtime_gate.details["repair_context"]
    assert repair_context["diagnostic_kind"] == "runtime_ratio"
    assert repair_context["gate_name"] == "runtime_gpu_hot_path"
    assert repair_context["candidate_latency_ms"] == 25.0
    assert repair_context["baseline_latency_ms"] == 5.0
    assert repair_context["candidate_to_baseline_ratio"] == 5.0
    assert repair_context["max_act_time_ratio"] == 2.0
    assert repair_context["timing_source"] == "cuda_event"
    assert repair_context["device"] == "cpu"
    assert repair_context["gpu_synchronization_evidence"] is True
    assert repair_context["candidate_source_path"]
    assert repair_context["owning_contract"] == "runtime_gpu_hot_path evaluator gate"
    assert repair_context["redaction"]["hidden_stress_details_absent"] is True
    timing_path = Path(result.score.artifacts["runtime_hot_path_gate"])
    timing_payload = json.loads(timing_path.read_text(encoding="utf-8"))
    assert timing_payload["gate"]["details"]["repair_context"] == repair_context
    diagnosis_path = Path(result.score.artifacts["evaluation_diagnosis"])
    diagnosis = json.loads(diagnosis_path.read_text(encoding="utf-8"))
    assert diagnosis["repair_context"] == repair_context


def test_runtime_hot_path_cuda_required_blocks_cpu_only_evidence(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["gates"].append(
        {
            "name": "runtime_gpu_hot_path",
            "kind": "runtime_gpu_hot_path",
            "seed_split": "search",
            "budget": {
                "timeout_sec": 20,
                "memory_bytes": -1,
                "device": "cpu",
                "num_envs": 2,
                "episode_horizon": 2,
                "act_timing_warmup": 1,
                "act_timing_repeats": 2,
                "max_act_time_ratio": 1000000.0,
                "runtime_sync_policy": "cuda_required",
            },
        }
    )
    hot_path_config = _write_yaml(tmp_path / "hot_path_cuda_required.yaml", raw)

    result = run_discover_evaluate(
        hot_path_config,
        candidate=str(_zero_candidate(tmp_path)),
        output=tmp_path / "hot_path_cuda_required",
        gate_name="runtime_gpu_hot_path",
    )

    assert result.score.status == "failed"
    assert result.score.failure_category == "unreproducible_artifact"
    assert result.score.failure_category != "hidden_cpu_sync"
    assert "CUDA-visible execution evidence" in (result.score.failure_reason or "")


def test_cuda_runtime_sync_evidence_is_promotion_grade(tmp_path: Path) -> None:
    config = load_discovery_config(_discovery_config(tmp_path))
    gate = config.gates[0].model_copy(
        update={
            "budget": config.gates[0].budget.model_copy(
                update={"runtime_sync_policy": "cuda_required"}
            )
        }
    )

    evidence = _runtime_sync_evidence(
        device="cuda:0",
        timing_source="cuda_event",
        gate=gate,
    )

    expected_category = (
        "cuda_runtime_sync_probe" if torch.cuda.is_available() else "cpu_runtime_diagnostic"
    )
    assert evidence["runtime_category"] == expected_category
    assert evidence["gpu_synchronization_evidence"] is torch.cuda.is_available()
    assert evidence["promotion_claim_gpu_evidence"] is torch.cuda.is_available()


def test_gpu_sensitive_promotion_requires_cuda_runtime_probe(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    result = run_discover_evaluate(
        config,
        candidate=str(_zero_candidate(tmp_path)),
        output=tmp_path / "promotion_probe",
    )
    score_raw = result.score.model_dump(mode="json")
    score_raw["seed_split"] = "promotion"
    score_raw["scenario"] = "test_structure_1"
    record = result.candidate_record.model_copy(
        update={
            "policy_search_representation": "centralized_mlp",
            "implementation_mechanism": "trained_checkpoint",
        }
    )

    findings = _promotion_gpu_runtime_probe_findings(score_raw, record)

    assert [finding.category for finding in findings] == [
        "promotion_input_missing_gpu_runtime_probe"
    ]


def test_baseline_runtime_hot_path_cpu_compute_is_diagnostic(tmp_path: Path) -> None:
    compute_config = _write_yaml(
        tmp_path / "compute_cpu.yaml",
        {
            "name": "compute_test_cpu",
            "device": "cpu",
        },
    )

    config = load_discovery_config(
        REPO_ROOT / "configs" / "discovery" / "baseline.yaml",
        compute_config_path=compute_config,
    )
    gate = next(gate for gate in config.gates if gate.name == "runtime_gpu_hot_path")

    assert gate.budget.device == "cpu"
    assert gate.budget.runtime_sync_policy == "cpu_diagnostic"


def test_ts1_readiness_marks_human_accepted_ranking_claim_gate() -> None:
    config = load_discovery_config(REPO_ROOT / "configs" / "discovery" / "baseline.yaml")
    gate = next(gate for gate in config.gates if gate.name == "ts1_search_ranking")

    readiness = _ts1_readiness(config, gate)

    assert readiness["required"] is True
    assert readiness["claim_scope"] == "representation_ranking"
    assert readiness["representation_ranking_claim_allowed"] is True
    assert readiness["limitation_label"] is None
    assert readiness["ranking_claim_limit"] is None
    assert "baseline_calibration" in readiness["checklist"]
    assert readiness["validation_tests_passed"] is True


def test_discover_evaluate_writes_phase6_reproducibility_manifest(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)

    result = run_discover_evaluate(
        config,
        candidate="builtin:no_order",
        output=tmp_path / "manifest_run",
    )

    manifest_path = Path(result.score.artifacts["manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["artifact_type"] == "discovery_evaluation_manifest"
    assert manifest["scope"] == "discover-evaluate"
    assert manifest["candidate"]["hashes"]["resolved_config"]
    assert manifest["configs"]["resolved_discovery_config"].endswith(
        "resolved_discovery_config.json"
    )
    assert manifest["configs"]["resolved_experiment_config"].endswith(
        "resolved_experiment_config.json"
    )
    assert manifest["seeds"]["selected_gate_bundle"]["seed_ids"] == [11, 22]
    assert manifest["seeds"]["splits"]["promotion"]["seed_ids"] == "<hidden>"
    assert manifest["hardware"]["cuda_available"] in {True, False}
    assert manifest["metrics"]["mean_total_cost"] >= 0.0
    review_path = Path(manifest["prompts_traces_reports"]["review_record"])
    assert review_path.parent.name == "reviews"
    assert review_path.name.startswith("review_")
    assert manifest["governance_contract"]["ts1_first_ranking_target"] is True
    assert "uv" in manifest["rerun"]["argv"]
    assert "999991" not in json.dumps(manifest, sort_keys=True)
    assert "999992" not in json.dumps(manifest, sort_keys=True)


def test_gate_target_override_resolves_ts2_experiment_without_changing_ts1_default() -> None:
    config = load_discovery_config(REPO_ROOT / "configs" / "discovery" / "baseline.yaml")
    default_gate = next(gate for gate in config.gates if gate.name == "ts1_search_ranking")
    ts2_gate = next(gate for gate in config.gates if gate.name == "ts2_scaled_stress")

    default_bundle = load_seed_bundle(config.seeds.search)
    default_experiment = _build_gate_experiment_config(config, default_gate, default_bundle)
    ts2_experiment = _build_gate_experiment_config(config, ts2_gate, default_bundle)

    assert default_experiment.network == REPO_ROOT / "configs" / "networks" / "test_structure_1"
    assert ts2_experiment.network == REPO_ROOT / "configs" / "networks" / "test_structure_2"
    assert ts2_experiment.simulator.num_envs == 64
    assert ts2_experiment.simulator.episode_horizon == 10


def test_held_out_promotion_gate_uses_hidden_seed_split(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path, promotion_seeds=[2101, 2202])
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["gates"].append(
        {
            "name": "held_out_promotion",
            "kind": "held_out_promotion",
            "seed_split": "promotion",
            "budget": {
                "timeout_sec": 20,
                "memory_bytes": -1,
                "device": "cpu",
                "num_envs": 2,
                "episode_horizon": 2,
            },
        }
    )
    promotion_config = _write_yaml(tmp_path / "promotion_discovery.yaml", raw)

    result = run_discover_evaluate(
        promotion_config,
        candidate="builtin:no_order",
        output=tmp_path / "promotion",
        gate_name="held_out_promotion",
    )

    assert result.score.status == "passed"
    assert result.score.seed_split == "promotion"
    assert result.score.artifacts["seed_bundle"] == "hidden_promotion_test"
    assert "2101" not in result.candidate_record.prompt_summary
    assert "2202" not in result.candidate_record.prompt_summary
    assert "hidden_promotion_test" not in result.candidate_record.prompt_summary
    assert "promotion bundle <hidden>" in result.candidate_record.prompt_summary
    resolved_experiment = json.loads(
        Path(result.score.artifacts["resolved_experiment_config"]).read_text(encoding="utf-8")
    )
    assert resolved_experiment["evaluation"]["seeds"] == "<hidden>"
    resolved_text = json.dumps(resolved_experiment)
    assert "2101" not in resolved_text
    assert "2202" not in resolved_text


def test_default_gate_selection_does_not_use_hidden_promotion(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path, promotion_seeds=[2101, 2202])
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["gates"].append(
        {
            "name": "held_out_promotion",
            "kind": "held_out_promotion",
            "seed_split": "promotion",
            "budget": {
                "timeout_sec": 20,
                "memory_bytes": -1,
                "device": "cpu",
                "num_envs": 2,
                "episode_horizon": 2,
            },
        }
    )
    promotion_config = _write_yaml(tmp_path / "default_gate_discovery.yaml", raw)

    result = run_discover_evaluate(
        promotion_config,
        candidate="builtin:no_order",
        output=tmp_path / "default_gate",
    )

    assert result.score.status == "passed"
    assert result.score.seed_split == "search"
    assert result.score.gates[-1].name == "tiny_invariant_rollout"
    assert result.score.artifacts["seed_bundle"] == "search_test"


def test_champion_bakeoff_must_use_promotion_seed_split(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["gates"].append(
        {
            "name": "champion_bakeoff",
            "kind": "champion_bakeoff",
            "seed_split": "validation",
            "budget": {
                "timeout_sec": 20,
                "memory_bytes": -1,
                "device": "cpu",
                "num_envs": 2,
                "episode_horizon": 2,
            },
        }
    )
    bad_config = _write_yaml(tmp_path / "bad_champion_discovery.yaml", raw)

    with pytest.raises(ValueError, match="champion_bakeoff gates must use"):
        load_discovery_config(bad_config)
