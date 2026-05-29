"""Phase 4 OpenCode implementation-boundary regressions."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from inventory_lab.discovery.constants import (
    OPENCODE_REQUIRED_CODING_PROFILE,
    TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD,
)
from inventory_lab.discovery.evaluator import run_discover_evaluate
from inventory_lab.discovery.models import CodingTaskPacket, OpenCodeJobManifest
from inventory_lab.discovery.opencode_harness import (
    OpenCodeHarnessConfig,
    OpenCodeProcessResult,
    OpenCodeProcessRunner,
    opencode_command_template_hash,
    run_opencode_harness,
)
from inventory_lab.discovery.prompts import stable_hash
from inventory_lab.discovery.review import run_discover_review
from inventory_lab.run import run_discover_plan_candidates
from tests.regression.test_discovery_nat_config import MockNatExecutor
from tests.regression.test_discovery_review import _zero_candidate_body
from tests.regression.test_discovery_task_packets import (
    NOW,
    _write_baseline_pack,
    _write_ideas_and_selector,
)


@dataclass
class _FakeOpenCodeRunner(OpenCodeProcessRunner):
    writes: Mapping[str, str]
    argv: list[str] = field(default_factory=list)

    def run(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        timeout_sec: int,
        stdout_path: Path,
        stderr_path: Path,
    ) -> OpenCodeProcessResult:
        del env, timeout_sec
        self.argv = list(argv)
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stdout_path.write_text('{"event":"done"}\n', encoding="utf-8")
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        stderr_path.write_text("", encoding="utf-8")
        for relative, content in self.writes.items():
            destination = cwd / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content, encoding="utf-8")
        return OpenCodeProcessResult(exit_code=0, timeout_exceeded=False)


def test_opencode_handoff_records_provenance_and_review_acceptance(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("inf_key", "fake-token")
    config = _opencode_discovery_config(tmp_path)
    run_dir, task_packet = _task_packet(tmp_path, config)

    harness_result = _run_successful_harness(run_dir, task_packet, tmp_path)
    candidate_path = harness_result.accepted_artifact_dir / "candidate.py"
    metadata = _candidate_metadata_from_source(candidate_path)
    pending = metadata["implementation_provenance"]
    assert pending["task_packet_hash"] == task_packet.task_packet_hash
    assert pending["prompt_hash"] == task_packet.prompt_hash
    assert pending["source_diff_hash"]
    assert pending["output_summary_hash"]
    assert pending["review_status"] == "blocked"
    assert pending["accepted_rejected_reason"] == "pending_deterministic_review"
    assert pending["candidate_harness_manifest_path"].startswith("opencode/jobs/")
    assert pending["candidate_harness_run_record_path"].startswith("opencode/runs/")
    assert pending["candidate_workspace_output_summary_path"].startswith("opencode/runs/")
    assert "opencode_job_manifest_path" not in pending
    assert "opencode_run_record_path" not in pending
    assert "output_summary_path" not in pending

    review = run_discover_review(
        config,
        candidate=str(candidate_path),
        output=run_dir,
        gate_name="tiny_invariant_rollout",
        task_packet_id=task_packet.task_packet_id,
    )

    assert review.review_record.review_status == "accepted"
    accepted = _candidate_metadata_from_source(candidate_path)["implementation_provenance"]
    assert accepted["review_status"] == "accepted"
    assert accepted["accepted_rejected_reason"] == "accepted"
    assert accepted["review_record_path"].startswith("reviews/")
    assert accepted["candidate_harness_manifest_path"].startswith("opencode/jobs/")

    result = run_discover_evaluate(
        config,
        candidate=str(candidate_path),
        output=run_dir,
        gate_name="tiny_invariant_rollout",
        cascade=False,
    )
    assert result.score.status == "passed"


def test_direct_evaluation_requires_accepted_review_record(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("inf_key", "fake-token")
    config = _opencode_discovery_config(tmp_path)
    run_dir, task_packet = _task_packet(tmp_path, config)
    harness_result = _run_successful_harness(run_dir, task_packet, tmp_path)
    candidate_path = harness_result.accepted_artifact_dir / "candidate.py"

    result = run_discover_evaluate(
        config,
        candidate=str(candidate_path),
        output=run_dir,
        gate_name="tiny_invariant_rollout",
        cascade=False,
    )

    assert result.score.status == "failed"
    assert result.score.failure_category == "unreproducible_artifact"
    assert "accepted deterministic review" in (result.score.failure_reason or "")


def test_review_rejects_missing_opencode_run_record(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("inf_key", "fake-token")
    config = _opencode_discovery_config(tmp_path)
    run_dir, task_packet = _task_packet(tmp_path, config)
    harness_result = _run_successful_harness(run_dir, task_packet, tmp_path)
    assert harness_result.run_record_path is not None
    harness_result.run_record_path.unlink()
    candidate_path = harness_result.accepted_artifact_dir / "candidate.py"

    review = run_discover_review(
        config,
        candidate=str(candidate_path),
        output=run_dir,
        gate_name="tiny_invariant_rollout",
        task_packet_id=task_packet.task_packet_id,
    )

    assert review.review_record.review_status == "rejected"
    assert "OpenCodeRunRecord" in (review.review_record.check_results["failure"]["reason"])


def test_review_rejects_invalid_opencode_output_summary_hash(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("inf_key", "fake-token")
    config = _opencode_discovery_config(tmp_path)
    run_dir, task_packet = _task_packet(tmp_path, config)
    harness_result = _run_successful_harness(run_dir, task_packet, tmp_path)
    assert harness_result.output_summary_path is not None
    summary = json.loads(harness_result.output_summary_path.read_text(encoding="utf-8"))
    summary["output_hashes"]["candidate.py"] = "bad-hash"
    harness_result.output_summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    candidate_path = harness_result.accepted_artifact_dir / "candidate.py"

    review = run_discover_review(
        config,
        candidate=str(candidate_path),
        output=run_dir,
        gate_name="tiny_invariant_rollout",
        task_packet_id=task_packet.task_packet_id,
    )

    assert review.review_record.review_status == "rejected"
    assert "output hashes" in review.review_record.check_results["failure"]["reason"]


def test_opencode_preflight_rejects_missing_runtime_hot_path_contract(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("inf_key", "fake-token")
    config = _opencode_discovery_config(tmp_path)
    run_dir, task_packet = _task_packet(tmp_path, config)
    drifted = task_packet.model_copy(
        update={
            "evaluation_plan": {
                key: value
                for key, value in task_packet.evaluation_plan.items()
                if key != "runtime_hot_path_contract"
            }
        }
    )

    result = _run_successful_harness(run_dir, drifted, tmp_path)

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "static_check_failed"
    assert result.run_record.failure_reason is not None
    assert "runtime_hot_path_contract" in result.run_record.failure_reason
    assert result.accepted_artifact_dir is None


def test_opencode_preflight_rejects_runtime_hot_path_source_drift(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("inf_key", "fake-token")
    config = _opencode_discovery_config(tmp_path)
    run_dir, task_packet = _task_packet(tmp_path, config)
    drifted_evaluation = {
        **task_packet.evaluation_plan,
        "runtime_hot_path_contract": {
            **task_packet.evaluation_plan["runtime_hot_path_contract"],
            "budget_source": "hardcoded prompt prose",
        },
    }
    drifted = task_packet.model_copy(update={"evaluation_plan": drifted_evaluation})

    result = _run_successful_harness(run_dir, drifted, tmp_path)

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "static_check_failed"
    assert result.run_record.failure_reason is not None
    assert "budget_source" in result.run_record.failure_reason
    assert result.accepted_artifact_dir is None


def test_opencode_preflight_rejects_missing_ts1_neural_contract(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("inf_key", "fake-token")
    config = _opencode_neural_discovery_config(tmp_path)
    run_dir, task_packet = _task_packet(tmp_path, config)
    drifted_api = dict(task_packet.candidate_api_contract)
    drifted_api.pop(TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD)
    drifted_refs = {
        **task_packet.contract_refs,
        "candidate_api_contract": {
            **task_packet.contract_refs["candidate_api_contract"],
            "hash": stable_hash(drifted_api),
        },
    }
    drifted = task_packet.model_copy(
        update={"candidate_api_contract": drifted_api, "contract_refs": drifted_refs}
    )

    result = _run_successful_harness(run_dir, drifted, tmp_path)

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "static_check_failed"
    assert result.run_record.failure_reason is not None
    assert TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD in result.run_record.failure_reason
    assert result.accepted_artifact_dir is None


def test_opencode_neural_task_packet_exposes_contract_without_skill_paths(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("inf_key", "fake-token")
    config = _opencode_neural_discovery_config(tmp_path)
    run_dir, task_packet = _task_packet(tmp_path, config)

    prompt = (run_dir / "prompts" / f"{task_packet.prompt_id}.md").read_text(encoding="utf-8")
    hot_path_contract = task_packet.evaluation_plan["runtime_hot_path_contract"]
    neural_contract = task_packet.candidate_api_contract[TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD]

    assert hot_path_contract["budget_source"] == (
        "validated DiscoveryConfig.runtime_gpu_hot_path.budget"
    )
    assert hot_path_contract["ratio_budget_metric"] == "candidate_to_baseline_ratio"
    assert hot_path_contract["gpu_synchronization_evidence_required"] is True
    assert neural_contract["action_width_source"] == "context.action_dim"
    assert neural_contract["output_shape"] == "(B, |F|)"
    assert neural_contract["evaluator_owned_action_decoding"] is True
    assert neural_contract["vectorized_device_native_act_required"] is True
    assert neural_contract["setup_outside_act_required"] is True
    assert "candidate_metadata_template" in prompt

    serialized = json.dumps(task_packet.model_dump(mode="json"), sort_keys=True) + prompt
    assert ".cursor/skills" not in serialized
    assert "999991" not in serialized
    assert "999992" not in serialized


def test_opencode_prompt_rejects_repo_local_skill_path(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("inf_key", "fake-token")
    config = _opencode_discovery_config(tmp_path)
    run_dir, task_packet = _task_packet(tmp_path, config)
    metadata = _candidate_metadata(task_packet)
    runner = _FakeOpenCodeRunner(
        writes={
            "candidate.py": f"CANDIDATE_METADATA = {metadata!r}\n\n{_zero_candidate_body()}",
            "candidate_metadata.json": json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        }
    )
    manifest = _manifest(run_dir, task_packet)

    result = run_opencode_harness(
        manifest=manifest,
        task_packet=task_packet,
        prompt_text=(
            "Implement candidate.py and candidate_metadata.json. Define "
            "CandidatePolicy and CANDIDATE_METADATA. Read task_packet.json and "
            "candidate_metadata_template.json. reset(*, batch_size: int, device: str). "
            "act(observation, context). The observation is a flat 2-D torch.Tensor. "
            "Use context.action_dim. runtime_gpu_hot_path from validated "
            "DiscoveryConfig.runtime_gpu_hot_path.budget with max_act_time_ratio "
            "act_timing_warmup act_timing_repeats runtime_sync_policy cuda_event "
            "cpu_runtime_diagnostic gpu_synchronization_evidence. CPU timing is "
            "diagnostic only. Do not use .cpu(), .numpy(), .item(), tolist(), "
            "tensor truthiness, tensor-to-Python conversion, per-environment Python loops, "
            "filesystem, network, subprocess, or agent calls in act(). "
            "ts1_neural_implementation_contract centralized_mlp decentralized_mlp "
            "gnn_policy uses observation values output shape (B, |F|) "
            "evaluator-owned action decoding vectorized device-native act setup "
            "outside rollout-facing act module-backed no action-scale probes. "
            "torch.nn.Module-backed. expected_outputs.required_metadata_fields. "
            "Read .cursor/skills/gpu-hot-path-review/SKILL.md."
        ),
        hidden_seed_ids=[999_991, 999_992],
        repo_root=tmp_path,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
        manifest_path=run_dir / "opencode" / "jobs" / f"{manifest.manifest_id}.json",
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "static_check_failed"
    assert result.run_record.failure_reason is not None
    assert ".cursor/skills/*" in result.run_record.failure_reason
    assert result.accepted_artifact_dir is None


def test_opencode_preflight_rejects_hot_path_loop_factory_and_transfer(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("inf_key", "fake-token")
    config = _opencode_discovery_config(tmp_path)
    run_dir, task_packet = _task_packet(tmp_path, config)
    metadata = _candidate_metadata(task_packet)
    runner = _FakeOpenCodeRunner(
        writes={
            "candidate.py": (
                f"CANDIDATE_METADATA = {metadata!r}\n\n"
                "import torch\n\n"
                "class CandidatePolicy:\n"
                "    family = 'direct_policy'\n\n"
                "    def reset(self, *, batch_size, device):\n"
                "        self.batch_size = batch_size\n"
                "        self.device = device\n\n"
                "    def act(self, observation, context):\n"
                "        for action_index in range(context.action_dim):\n"
                "            _ = action_index\n"
                "        weights = torch.tensor([1.0, 2.0]).to(observation.device)\n"
                "        bad = torch.zeros(observation.shape[0], context.action_dim)\n"
                "        return torch.zeros(\n"
                "            observation.shape[0], context.action_dim,\n"
                "            dtype=torch.float32, device=observation.device\n"
                "        ) + bad.to(observation.device) * 0.0 + weights.sum() * 0.0\n"
            ),
            "candidate_metadata.json": json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        }
    )
    manifest = _manifest(run_dir, task_packet)

    result = run_opencode_harness(
        manifest=manifest,
        task_packet=task_packet,
        prompt_text=(
            "Implement `candidate.py` and `candidate_metadata.json` using "
            "`task_packet.json` and `candidate_metadata_template.json`. Define "
            "`CandidatePolicy` and `CANDIDATE_METADATA`. Implement "
            "`reset(*, batch_size: int, device: str)` and "
            "`act(observation, context)`. Populate every field listed by "
            "`expected_outputs.required_metadata_fields`. Use `context.action_dim` "
            "as the action-width source of truth. The observation is a flat "
            "2-D torch.Tensor. "
            "runtime_gpu_hot_path budget from validated "
            "DiscoveryConfig.runtime_gpu_hot_path.budget: max_act_time_ratio=17.5, "
            "act_timing_warmup=2, act_timing_repeats=4, "
            "runtime_sync_policy=cpu_diagnostic. CUDA-visible timing uses "
            "cuda_event and gpu_synchronization_evidence=true; CPU timing is "
            "diagnostic only and records cpu_runtime_diagnostic. "
            "If the metadata template names a neural policy-search representation, "
            "use a torch.nn.Module-backed policy. ts1_neural_implementation_contract "
            "covers centralized_mlp, decentralized_mlp, and gnn_policy. Neural "
            "implementations must use observation values, derive output shape "
            "(B, |F|) from context.action_dim, leave evaluator-owned action decoding "
            "to the evaluator, use a vectorized device-native act, keep setup "
            "outside rollout-facing act, be module-backed, and use no action-scale "
            "probes. Do not use .cpu(), .numpy(), .item(), tolist(), tensor "
            "truthiness, tensor-to-Python conversion, per-environment Python loops, "
            "filesystem, network, subprocess, or agent calls in act()."
        ),
        hidden_seed_ids=[999_991, 999_992],
        repo_root=tmp_path,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
        manifest_path=run_dir / "opencode" / "jobs" / f"{manifest.manifest_id}.json",
    )

    assert result.run_record.status == "rejected"
    assert result.run_record.failure_category == "static_check_failed"
    reason = result.run_record.failure_reason or ""
    assert "per-batch or per-action Python loop inside act()" in reason
    assert "tensor factory inside act() must be device-native" in reason
    assert "CPU tensor creation followed by device transfer inside act()" in reason
    assert "owning_contract=" in reason
    assert "candidate_source_path=" in reason
    assert "999991" not in reason
    assert result.accepted_artifact_dir is None


def _opencode_discovery_config(tmp_path: Path) -> Path:
    search = _seed_bundle(tmp_path, name="search_test", split="search", visible=True, seeds=[11])
    validation = _seed_bundle(
        tmp_path,
        name="validation_test",
        split="validation",
        visible=True,
        seeds=[33],
    )
    promotion = _seed_bundle(
        tmp_path,
        name="hidden_promotion_test",
        split="promotion",
        visible=False,
        seeds=[999_991, 999_992],
    )
    payload = {
        "name": "phase4_opencode_discovery_test",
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
            "policy_search_representations": ["direct_policy"],
            "implementation_mechanisms": ["opencode_candidate"],
            "action_formats": ["simulator_action"],
            "action_shape": "(B, 37)",
            "allowed_imports": ["torch"],
            "mutation_scope": ["candidate_policy", "candidate_config"],
        },
        "seeds": {
            "search": str(search),
            "validation": str(validation),
            "promotion": str(promotion),
            "common_random_numbers": True,
        },
        "gates": [
            {
                "name": "static_scan",
                "seed_split": "search",
                "budget": {"timeout_sec": 5, "memory_bytes": -1, "device": "cpu"},
            },
            {
                "name": "runtime_gpu_hot_path",
                "kind": "runtime_gpu_hot_path",
                "seed_split": "search",
                "budget": {
                    "timeout_sec": 12,
                    "memory_bytes": -1,
                    "device": "cpu",
                    "num_envs": 2,
                    "episode_horizon": 1,
                    "act_timing_warmup": 2,
                    "act_timing_repeats": 4,
                    "max_act_time_ratio": 17.5,
                    "runtime_sync_policy": "cpu_diagnostic",
                },
            },
            {
                "name": "tiny_invariant_rollout",
                "seed_split": "search",
                "budget": {
                    "timeout_sec": 20,
                    "memory_bytes": -1,
                    "device": "cpu",
                    "num_envs": 1,
                    "episode_horizon": 1,
                },
            },
        ],
    }
    path = tmp_path / "opencode_discovery.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _opencode_neural_discovery_config(tmp_path: Path) -> Path:
    path = _opencode_discovery_config(tmp_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["candidate"].update(
        {
            "family": "policy_representation",
            "representations": ["centralized_mlp", "decentralized_mlp", "gnn_policy"],
            "policy_search_representations": [
                "centralized_mlp",
                "decentralized_mlp",
                "gnn_policy",
            ],
            "implementation_mechanisms": ["opencode_candidate"],
            "action_formats": ["raw_representation"],
        }
    )
    neural_path = tmp_path / "opencode_neural_discovery.yaml"
    neural_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return neural_path


def _seed_bundle(
    tmp_path: Path,
    *,
    name: str,
    split: str,
    visible: bool,
    seeds: list[int],
) -> Path:
    path = tmp_path / f"{name}.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": name,
                "split": split,
                "candidate_visible": visible,
                "common_random_numbers": True,
                "deterministic_stream_replay": True,
                "seed_ids": seeds,
                "num_envs": 1,
                "episode_horizon": 1,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def _task_packet(tmp_path: Path, config: Path) -> tuple[Path, CodingTaskPacket]:
    run_dir = tmp_path / "implementation_run"
    baseline_path = _write_baseline_pack(run_dir)
    ideas, _decision = _write_ideas_and_selector(run_dir)
    result = run_discover_plan_candidates(
        config,
        run_dir=run_dir,
        idea_ids=[idea.idea_id for idea in ideas],
        idea_budget=2,
        candidate_budget=1,
        combine=False,
        baseline_pack=baseline_path,
        nat_executor=MockNatExecutor(),
    )
    assert result.task_packet_bundle is not None
    return run_dir, result.task_packet_bundle.task_packet


def _run_successful_harness(
    run_dir: Path,
    task_packet: CodingTaskPacket,
    repo_root: Path,
):
    metadata = _candidate_metadata(task_packet)
    runner = _FakeOpenCodeRunner(
        writes={
            "candidate.py": f"CANDIDATE_METADATA = {metadata!r}\n\n{_zero_candidate_body()}",
            "candidate_metadata.json": json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            "notes.md": "implementation note\n",
        }
    )
    manifest = _manifest(run_dir, task_packet)
    return run_opencode_harness(
        manifest=manifest,
        task_packet=task_packet,
        prompt_text=(
            "Implement `candidate.py` and `candidate_metadata.json` using "
            "`task_packet.json` and `candidate_metadata_template.json`. Define "
            "`CandidatePolicy` and `CANDIDATE_METADATA`. Implement "
            "`reset(*, batch_size: int, device: str)` and "
            "`act(observation, context)`. Populate every field listed by "
            "`expected_outputs.required_metadata_fields`. Use `context.action_dim` "
            "as the action-width source of truth. The observation is a flat "
            "2-D torch.Tensor. "
            "runtime_gpu_hot_path budget from validated "
            "DiscoveryConfig.runtime_gpu_hot_path.budget: max_act_time_ratio=17.5, "
            "act_timing_warmup=2, act_timing_repeats=4, "
            "runtime_sync_policy=cpu_diagnostic. CUDA-visible timing uses "
            "cuda_event and gpu_synchronization_evidence=true; CPU timing is "
            "diagnostic only and records cpu_runtime_diagnostic. "
            "If the metadata template names a neural "
            "policy-search representation, use a torch.nn.Module-backed policy. "
            "ts1_neural_implementation_contract covers centralized_mlp, "
            "decentralized_mlp, and gnn_policy. Neural implementations must use "
            "observation values, derive output shape (B, |F|) from context.action_dim, "
            "leave evaluator-owned action decoding to the evaluator, use a "
            "vectorized device-native act, keep setup outside rollout-facing act, "
            "be module-backed, and use no action-scale probes. "
            "Do not use .cpu(), .numpy(), .item(), "
            "tolist(), tensor truthiness, tensor-to-Python conversion, "
            "per-environment Python loops, filesystem, network, subprocess, or "
            "agent calls in act()."
        ),
        hidden_seed_ids=[999_991, 999_992],
        repo_root=repo_root,
        runtime_config=OpenCodeHarnessConfig(opencode_executable="fake-opencode"),
        runner=runner,
        manifest_path=run_dir / "opencode" / "jobs" / f"{manifest.manifest_id}.json",
    )


def _candidate_metadata(task_packet: CodingTaskPacket) -> dict[str, Any]:
    metadata = dict(task_packet.candidate_metadata_template)
    metadata["hypothesis"] = "OpenCode-authored zero-order candidate for Phase 4 handoff tests"
    metadata["lineage"] = {
        "mutation_kind": "llm_edit",
        "idea_ids": list(task_packet.idea_ids),
        "selector_decision_id": task_packet.selector_decision_id,
    }
    return metadata


def _manifest(run_dir: Path, task_packet: CodingTaskPacket) -> OpenCodeJobManifest:
    required_outputs = {
        "candidate_module": "candidate.py",
        "candidate_metadata": "candidate_metadata.json",
        "run_log": "run/opencode.log",
        "file_hash_manifest": "run/file_hashes.json",
    }
    return OpenCodeJobManifest(
        manifest_id=f"opencode_job_{task_packet.task_packet_id}",
        created_at=NOW,
        task_packet_id=task_packet.task_packet_id,
        prompt_hash=task_packet.prompt_hash,
        input_artifact_hashes=task_packet.input_artifact_hashes,
        coding_agent_profile=OPENCODE_REQUIRED_CODING_PROFILE,
        run_dir=str(run_dir),
        workspace_path=str(run_dir / "opencode" / task_packet.task_packet_id),
        timeout_sec=30,
        command_template_hash=opencode_command_template_hash(
            OpenCodeHarnessConfig(opencode_executable="fake-opencode")
        ),
        redaction_status="not_scanned",
        required_outputs=required_outputs,
        allowed_output_paths=[*required_outputs.values(), "notes.md"],
        output_hashes={},
        validation_intent={"review": "discover-review", "evaluation": "discover-evaluate"},
    )


def _candidate_metadata_from_source(candidate_path: Path) -> dict[str, Any]:
    import ast

    tree = ast.parse(candidate_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(
            isinstance(target, ast.Name) and target.id == "CANDIDATE_METADATA"
            for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, dict):
                return value
    raise AssertionError("candidate source did not define literal CANDIDATE_METADATA")
