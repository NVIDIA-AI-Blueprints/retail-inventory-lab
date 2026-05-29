"""Deep Agents candidate harness integration regressions."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from inventory_lab.discovery.artifacts import DiscoveryArtifactStore
from inventory_lab.discovery.deep_agents_candidate_harness import (
    DeepAgentsCandidateHarnessConfig,
)
from inventory_lab.discovery.deep_agents_runner import (
    DeepAgentsCandidateRunner,
    DeepAgentsCandidateRunRequest,
    DeepAgentsCandidateRunResult,
)
from inventory_lab.discovery.ideas import write_idea_records
from inventory_lab.discovery.implementation import run_discover_implement_candidate
from inventory_lab.discovery.models import CodingTaskPacket
from inventory_lab.discovery.prompts import stable_hash
from inventory_lab.run import run_discover_plan_candidates
from tests.regression.deep_agents_fixtures import MockAgentExecutor
from tests.regression.test_discovery_evaluator import _default_candidate_metadata, _discovery_config
from tests.regression.test_discovery_review import _zero_candidate_body
from tests.regression.test_discovery_task_packets import (
    _idea,
    _write_baseline_pack,
    _write_ideas_and_selector,
)


@dataclass
class FakeDeepAgentsImplementRunner(DeepAgentsCandidateRunner):
    candidate_source: str
    candidate_metadata: dict[str, Any]
    custom_output_files: Mapping[str, str] | None = None
    request: DeepAgentsCandidateRunRequest | None = None
    tool_calls: tuple[str, ...] = ("read_file", "write_file")
    session_events: tuple[Mapping[str, object], ...] = ({"type": "done"},)
    calls: list[DeepAgentsCandidateRunRequest] = field(default_factory=list)

    def run(self, request: DeepAgentsCandidateRunRequest) -> DeepAgentsCandidateRunResult:
        self.request = request
        self.calls.append(request)
        output_files = (
            dict(self.custom_output_files)
            if self.custom_output_files is not None
            else {
                "candidate.py": self.candidate_source,
                "candidate_metadata.json": (
                    json.dumps(self.candidate_metadata, indent=2, sort_keys=True) + "\n"
                ),
                "notes.md": "fake Deep Agents implementation\n",
            }
        )
        return DeepAgentsCandidateRunResult(
            output_files=output_files,
            session_events=self.session_events,
            graph_id="discovery_deep_agents_implement_candidate",
            thread_id="thread-regression",
            run_id="run-regression",
            backend_routes_hash="routes-hash",
            permission_profile_hash="permissions-hash",
            response_hash=stable_hash({"outputs": sorted(output_files)}),
            tool_calls=self.tool_calls,
        )


class APITimeoutError(RuntimeError):
    """Local stand-in matching provider timeout exception naming."""


@dataclass
class TimeoutDeepAgentsImplementRunner(DeepAgentsCandidateRunner):
    request: DeepAgentsCandidateRunRequest | None = None

    def run(self, request: DeepAgentsCandidateRunRequest) -> DeepAgentsCandidateRunResult:
        self.request = request
        raise APITimeoutError("Request timed out.")


@dataclass
class SlowDeepAgentsImplementRunner(FakeDeepAgentsImplementRunner):
    sleep_sec: float = 2.0

    def run(self, request: DeepAgentsCandidateRunRequest) -> DeepAgentsCandidateRunResult:
        self.request = request
        self.calls.append(request)
        time.sleep(self.sleep_sec)
        output_files = (
            dict(self.custom_output_files)
            if self.custom_output_files is not None
            else {
                "candidate.py": self.candidate_source,
                "candidate_metadata.json": (
                    json.dumps(self.candidate_metadata, indent=2, sort_keys=True) + "\n"
                ),
                "notes.md": "fake Deep Agents implementation\n",
            }
        )
        return DeepAgentsCandidateRunResult(
            output_files=output_files,
            session_events=self.session_events,
            graph_id="discovery_deep_agents_implement_candidate",
            thread_id="thread-regression",
            run_id="run-regression",
            backend_routes_hash="routes-hash",
            permission_profile_hash="permissions-hash",
            response_hash=stable_hash({"outputs": sorted(output_files)}),
            tool_calls=self.tool_calls,
        )


def test_deep_agents_candidate_harness_default_handoff_end_to_end(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    run_dir, bundle = _task_packet_bundle(tmp_path, config)
    metadata = _candidate_metadata(bundle.task_packet)
    runner = FakeDeepAgentsImplementRunner(
        candidate_source=_candidate_source(metadata),
        candidate_metadata=metadata,
    )

    result = run_discover_implement_candidate(
        config,
        run_dir=run_dir,
        task_packet=bundle.task_packet.task_packet_id,
        gate_name="tiny_invariant_rollout",
        cascade=False,
        deep_agents_runner=runner,
        repo_root=tmp_path,
    )

    assert result.agent_result is None
    assert result.candidate_harness_result.run_record.status == "succeeded"
    assert result.candidate_harness_result.run_record.candidate_harness_runtime == "deep_agents"
    assert result.candidate_harness_result.output_summary is not None
    assert result.candidate_path is not None
    assert result.candidate_path.exists()
    assert result.review_result is not None
    assert result.review_result.review_record.review_status == "accepted"
    assert result.evaluation_result is not None
    assert result.evaluation_result.score.status == "passed"
    assert bundle.task_packet.candidate_metadata_template["budgets"]["timeout_sec"] == 20
    assert result.candidate_harness_result.manifest.timeout_sec == 480

    metadata_payload = json.loads(
        result.candidate_path.with_name("candidate_metadata.json").read_text()
    )
    provenance = metadata_payload["implementation_provenance"]
    assert provenance["candidate_harness_manifest_path"].startswith("deep_agents/jobs/")
    assert provenance["candidate_harness_run_record_path"].startswith("deep_agents/runs/")
    assert provenance["candidate_workspace_output_summary_path"].startswith("deep_agents/runs/")
    assert provenance["review_status"] == "accepted"

    handoff = json.loads(result.handoff_path.read_text(encoding="utf-8"))
    assert handoff["candidate_harness"]["runtime"] == "deep_agents"
    assert handoff["candidate_harness"]["virtual_workspace"] is True
    assert handoff["candidate_harness"]["filesystem_tool_access"] == ("built_in_filesystem_only")
    assert ".cursor/skills" not in json.dumps(handoff, sort_keys=True)
    assert runner.request is not None
    assert sorted(runner.request.virtual_input_files) == [
        "/task/candidate_metadata_template.json",
        "/task/prompt.md",
        "/task/task_packet.json",
    ]
    assert runner.request.timeout_sec == 480


def test_deep_agents_neural_candidate_reaches_runtime_hot_path_gate(
    tmp_path: Path,
) -> None:
    config = _runtime_hot_path_neural_discovery_config(tmp_path)
    run_dir, bundle = _neural_task_packet_bundle(tmp_path, config)
    metadata = _candidate_metadata(bundle.task_packet)
    runner = FakeDeepAgentsImplementRunner(
        candidate_source=_neural_candidate_source(metadata),
        candidate_metadata=metadata,
    )

    result = run_discover_implement_candidate(
        config,
        run_dir=run_dir,
        task_packet=bundle.task_packet.task_packet_id,
        gate_name="runtime_gpu_hot_path",
        cascade=False,
        deep_agents_runner=runner,
        repo_root=tmp_path,
    )

    assert result.candidate_harness_result.run_record.status == "succeeded"
    assert result.candidate_harness_result.run_record.candidate_harness_runtime == "deep_agents"
    assert result.pre_handoff_validation is not None
    assert result.pre_handoff_validation.status == "passed"
    assert result.review_result is not None
    assert result.review_result.review_record.review_status == "accepted"
    assert result.evaluation_result is not None
    assert result.evaluation_result.score.status == "passed"

    runtime_gate = next(
        gate for gate in result.evaluation_result.score.gates if gate.name == "runtime_gpu_hot_path"
    )
    assert runtime_gate.status == "passed"
    assert runtime_gate.details["action_dim"] == 37
    assert runtime_gate.details["candidate_to_baseline_ratio"] >= 0.0
    assert result.evaluation_result.candidate_record.policy_search_representation == (
        "centralized_mlp"
    )
    assert result.evaluation_result.candidate_record.action_format == "raw_representation"

    serialized = json.dumps(
        {
            "handoff": json.loads(result.handoff_path.read_text(encoding="utf-8")),
            "score": result.evaluation_result.score.model_dump(mode="json"),
        },
        sort_keys=True,
    )
    assert ".cursor/skills" not in serialized
    assert "999991" not in serialized
    assert "999992" not in serialized


def test_deep_agents_candidate_harness_malformed_outputs_are_artifact_blockers(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    run_dir, bundle = _task_packet_bundle(tmp_path, config)
    metadata = _candidate_metadata(bundle.task_packet)
    runner = FakeDeepAgentsImplementRunner(
        candidate_source=_candidate_source(metadata),
        candidate_metadata=metadata,
        custom_output_files={
            "candidate.py": _candidate_source(metadata),
            "candidate_metadata.json": "{not json",
        },
    )

    result = run_discover_implement_candidate(
        config,
        run_dir=run_dir,
        task_packet=bundle.task_packet.task_packet_id,
        gate_name="tiny_invariant_rollout",
        cascade=False,
        deep_agents_runner=runner,
        repo_root=tmp_path,
    )

    run_record = result.candidate_harness_result.run_record
    assert run_record.status == "rejected"
    assert run_record.failure_category == "static_check_failed"
    assert run_record.contract_diagnostics
    diagnostic = run_record.contract_diagnostics[0]
    assert diagnostic.classification_impact == "blocked_artifact_contract"
    assert diagnostic.missing_or_invalid_field == "candidate_metadata.json"
    assert diagnostic.owner == "Runtime-neutral candidate harness artifact contract"
    assert result.candidate_path is None


def test_deep_agents_candidate_harness_provider_timeouts_are_environment_blockers(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    run_dir, bundle = _task_packet_bundle(tmp_path, config)
    runner = TimeoutDeepAgentsImplementRunner()

    result = run_discover_implement_candidate(
        config,
        run_dir=run_dir,
        task_packet=bundle.task_packet.task_packet_id,
        gate_name="tiny_invariant_rollout",
        cascade=False,
        deep_agents_runner=runner,
        repo_root=tmp_path,
    )

    run_record = result.candidate_harness_result.run_record
    assert run_record.status == "timeout"
    assert run_record.failure_category == "timeout"
    assert run_record.timeout_exceeded is True
    assert run_record.failure_reason == (
        "Deep Agents candidate runner timed out: APITimeoutError: Request timed out."
    )
    assert run_record.contract_diagnostics
    diagnostic = run_record.contract_diagnostics[0]
    assert diagnostic.classification_impact == "blocked_environment"
    assert diagnostic.missing_or_invalid_field == "candidate_harness_runtime.timeout_sec"
    assert result.candidate_path is None
    assert runner.request is not None
    assert runner.request.timeout_sec == 480


def test_deep_agents_candidate_harness_enforces_workflow_coding_timeout(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    run_dir, bundle = _task_packet_bundle(tmp_path, config)
    metadata = _candidate_metadata(bundle.task_packet)
    workflow_config = _candidate_workflow_config(
        tmp_path,
        model_timeout_sec=1,
        retries=0,
        candidate_coding_timeout_sec=1,
    )
    runner = SlowDeepAgentsImplementRunner(
        candidate_source=_candidate_source(metadata),
        candidate_metadata=metadata,
    )

    result = run_discover_implement_candidate(
        config,
        run_dir=run_dir,
        task_packet=bundle.task_packet.task_packet_id,
        gate_name="tiny_invariant_rollout",
        cascade=False,
        deep_agents_runtime_config=DeepAgentsCandidateHarnessConfig(
            workflow_config_path=workflow_config
        ),
        deep_agents_runner=runner,
        repo_root=tmp_path,
    )

    run_record = result.candidate_harness_result.run_record
    assert run_record.status == "timeout"
    assert run_record.failure_category == "timeout"
    assert run_record.timeout_exceeded is True
    assert run_record.failure_reason == (
        "Deep Agents candidate coding exceeded configured candidate_coding_timeout_sec=1s"
    )
    assert result.candidate_harness_result.manifest.timeout_sec == 1
    assert runner.request is not None
    assert runner.request.timeout_sec == 1


def _candidate_workflow_config(
    tmp_path: Path,
    *,
    model_timeout_sec: int,
    retries: int,
    candidate_coding_timeout_sec: int,
) -> Path:
    source = Path("configs/discovery/deep_agents/implement_candidate.yaml")
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    payload["llms"]["candidate_implementation_agent"]["timeout_sec"] = model_timeout_sec
    payload["llms"]["candidate_implementation_agent"]["retries"] = retries
    payload.setdefault("general", {})["candidate_coding_timeout_sec"] = candidate_coding_timeout_sec
    target = tmp_path / "implement_candidate_timeout.yaml"
    target.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return target


def _task_packet_bundle(tmp_path: Path, config: Path):
    run_dir = tmp_path / "implementation_run"
    baseline_path = _write_baseline_pack(run_dir)
    ideas, _decision = _write_ideas_and_selector(run_dir)
    result = run_discover_plan_candidates(
        config,
        run_dir=run_dir,
        idea_ids=[ideas[0].idea_id],
        idea_budget=1,
        candidate_budget=1,
        combine=False,
        baseline_pack=baseline_path,
        agent_executor=MockAgentExecutor(),
    )
    assert result.task_packet_bundle is not None
    return run_dir, result.task_packet_bundle


def _neural_task_packet_bundle(tmp_path: Path, config: Path):
    run_dir = tmp_path / "implementation_run"
    baseline_path = _write_baseline_pack(run_dir)
    store = DiscoveryArtifactStore(run_dir)
    idea = _idea(
        "idea_centralized_mlp",
        tag="centralized_mlp",
        state_features=["on-hand inventory I[n,k]", "pipeline inventory P[e,k,tau]"],
    )
    write_idea_records(store, [idea], hidden_seed_ids=[999_991])
    result = run_discover_plan_candidates(
        config,
        run_dir=run_dir,
        idea_ids=[idea.idea_id],
        idea_budget=1,
        candidate_budget=1,
        combine=False,
        baseline_pack=baseline_path,
        agent_executor=MockAgentExecutor(),
    )
    assert result.task_packet_bundle is not None
    return run_dir, result.task_packet_bundle


def _runtime_hot_path_neural_discovery_config(
    tmp_path: Path,
    *,
    max_act_time_ratio: float = 1000000.0,
) -> Path:
    config = _discovery_config(tmp_path)
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["candidate"].update(
        {
            "family": "policy_representation",
            "representations": ["centralized_mlp", "decentralized_mlp", "gnn_policy"],
            "policy_search_representations": [
                "centralized_mlp",
                "decentralized_mlp",
                "gnn_policy",
            ],
            "implementation_mechanisms": ["agent_candidate"],
            "action_formats": ["raw_representation"],
            "action_shape": "(B, 37)",
            "allowed_imports": ["torch"],
            "mutation_scope": ["candidate_policy", "candidate_config"],
        }
    )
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
                "max_act_time_ratio": max_act_time_ratio,
                "runtime_sync_policy": "cpu_diagnostic",
            },
        }
    )
    neural_path = tmp_path / "deep_agents_neural_runtime_hot_path.yaml"
    neural_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return neural_path


def _candidate_metadata(task_packet: CodingTaskPacket) -> dict[str, Any]:
    metadata = dict(task_packet.candidate_metadata_template)
    metadata.setdefault("hypothesis", _default_candidate_metadata()["hypothesis"])
    return metadata


def _candidate_source(metadata: dict[str, Any]) -> str:
    return f"CANDIDATE_METADATA = {metadata!r}\n\n{_zero_candidate_body()}"


def _neural_candidate_source(metadata: dict[str, Any]) -> str:
    return (
        "import torch\n\n"
        f"CANDIDATE_METADATA = {metadata!r}\n\n"
        "class CandidatePolicy(torch.nn.Module):\n"
        "    family = 'policy_representation'\n\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.encoder = torch.nn.Sequential(\n"
        "            torch.nn.Linear(4, 8),\n"
        "            torch.nn.Tanh(),\n"
        "            torch.nn.Linear(8, 1),\n"
        "        )\n\n"
        "    def reset(self, *, batch_size, device):\n"
        "        del batch_size\n"
        "        self.to(device)\n\n"
        "    def act(self, observation, context):\n"
        "        features = observation[:, :4]\n"
        "        base_score = self.encoder(features)\n"
        "        return base_score.expand(-1, context.action_dim)\n"
    )
