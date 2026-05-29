#!/usr/bin/env python3
"""Run the live Deep Agents candidate-harness smoke."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from inventory_lab.discovery.artifacts import write_json_artifact
from inventory_lab.discovery.candidate_workspace_contract import (
    candidate_artifact_output_dir,
    task_packet_expected_outputs,
)
from inventory_lab.discovery.constants import RUNTIME_NEUTRAL_CODING_PROFILE
from inventory_lab.discovery.deep_agents_candidate_harness import (
    DEFAULT_DEEP_AGENTS_CANDIDATE_WORKFLOW_CONFIG,
    DeepAgentsCandidateHarnessConfig,
    run_deep_agents_candidate_harness,
)
from inventory_lab.discovery.evaluator import load_discovery_config, load_seed_bundle
from inventory_lab.discovery.models import CodingTaskPacket
from inventory_lab.discovery.prompts import prompt_contract_refs, stable_hash

_TASK_PACKET_ID = "live_deep_agents_candidate_harness_smoke"
_PROMPT_ID = "live_deep_agents_candidate_harness_smoke_prompt"
_GENERATION_MARKER = "CANDIDATE_GENERATED_BY_DEEP_AGENTS"
_RUNTIME_HOT_PATH_PROMPT_CONTRACT = (
    "Runtime hot-path contract: `runtime_gpu_hot_path` uses the validated "
    "DiscoveryConfig.runtime_gpu_hot_path.budget with `max_act_time_ratio`, "
    "`act_timing_warmup`, `act_timing_repeats`, and `runtime_sync_policy`. CUDA "
    "evidence uses `cuda_event`; CPU timing records `cpu_runtime_diagnostic` only. "
    "Promotion-grade claims require `gpu_synchronization_evidence=true`; CPU timing "
    "is diagnostic only."
)


@contextmanager
def _scoped_credential_from_env_file(env_file: Path, key: str) -> Iterator[None]:
    if os.environ.get(key):
        yield
        return
    previous = os.environ.get(key)
    os.environ[key] = _load_credential_from_env_file(env_file, key)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def _load_credential_from_env_file(env_file: Path, key: str) -> str:
    existing = os.environ.get(key)
    if existing:
        return existing
    if not env_file.exists():
        raise RuntimeError(f"credential variable {key} is not set and {env_file} is missing")
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, raw_value = line.split("=", 1)
        if name.strip() != key:
            continue
        value = raw_value.strip()
        if value and value[0] in {"'", '"'}:
            try:
                value = ast.literal_eval(value)
            except (SyntaxError, ValueError):
                value = value.strip("'\"")
        if not value:
            raise RuntimeError(f"credential variable {key} is empty in {env_file}")
        return str(value)
    raise RuntimeError(f"credential variable {key} is not set in {env_file}")


def _hidden_seed_ids(discovery_config_path: Path) -> list[int]:
    config = load_discovery_config(discovery_config_path)
    return list(load_seed_bundle(config.seeds.promotion).seed_ids)


def _candidate_metadata() -> dict[str, Any]:
    return {
        "family": "direct_policy",
        "representation": "live_deep_agents_zero_order",
        "policy_search_representation": "direct_policy",
        "hypothesis": "Live Deep Agents candidate-harness smoke emits no replenishment actions.",
        "mdp_declaration": {
            "state_variables": {"reads": ["observation batch dimension"], "changes": []},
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
        },
        "allowed_imports": ["torch"],
        "mutation_scope": ["candidate_policy"],
        "device": "cpu",
        "budgets": {"timeout_sec": 30, "memory_bytes": -1, "device": "cpu"},
        "action_format": "raw_representation",
        "implementation_mechanism": "agent_candidate",
        "task_packet_id": _TASK_PACKET_ID,
        "idea_ids": ["live_deep_agents_candidate_harness_smoke_idea"],
        "selector_decision_id": "live_deep_agents_candidate_harness_smoke_selector",
        "artifact_output_dir": candidate_artifact_output_dir(_TASK_PACKET_ID),
    }


def _smoke_context_pack_ref(
    *,
    prompt_hash: str,
    metadata_hash: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    context_basis = {
        "schema_version": 1,
        "context_pack_id": f"context_pack_{_TASK_PACKET_ID}",
        "purpose": "live_deep_agents_candidate_harness_smoke_minimal_context",
        "task_packet_id": _TASK_PACKET_ID,
        "prompt_hash": prompt_hash,
        "candidate_metadata_template_hash": metadata_hash,
        "selected_idea_ids": ["live_deep_agents_candidate_harness_smoke_idea"],
    }
    context_hash = stable_hash(context_basis)
    context_json = json.dumps(context_basis, sort_keys=True, separators=(",", ":"))
    context_pack_ref = {
        "context_pack_artifact_id": "context/context_pack.json",
        "context_pack_id": context_basis["context_pack_id"],
        "context_pack_hash": context_hash,
        "hash_basis": "canonical_json",
        "selected_idea_ids": ["live_deep_agents_candidate_harness_smoke_idea"],
        "candidate_evidence_pack_hashes": [],
        "candidate_evidence_section_count": 0,
    }
    context_pack_budget_report = {
        "context_pack": {
            "max_items": 1,
            "max_chars_per_item": 1500,
            "max_total_chars": 12000,
            "max_bytes": 65536,
            "raw_source_count": 1,
            "included_count": 1,
            "omitted_count": 0,
            "emitted_chars": len(context_json),
            "emitted_bytes": len(context_json.encode("utf-8")),
            "truncation_reason": None,
            "inclusion_reason": "minimal_live_deep_agents_candidate_harness_smoke_context",
        }
    }
    return context_pack_ref, context_pack_budget_report


def _task_packet(*, created_at: str, prompt_hash: str) -> CodingTaskPacket:
    metadata = _candidate_metadata()
    metadata_hash = _sha256_json(metadata)
    candidate_api = {"action_shape": "(B, |F|)"}
    evaluation_plan = {"gate": "static_scan"}
    governance = {
        "no_simulator_semantic_changes": True,
        "hidden_promotion_seeds_redacted": True,
    }
    context_pack_ref, context_pack_budget_report = _smoke_context_pack_ref(
        prompt_hash=prompt_hash,
        metadata_hash=metadata_hash,
    )
    payload = {
        "task_packet_id": _TASK_PACKET_ID,
        "created_at": created_at,
        "prompt_id": _PROMPT_ID,
        "idea_ids": ["live_deep_agents_candidate_harness_smoke_idea"],
        "selector_decision_id": "live_deep_agents_candidate_harness_smoke_selector",
        "baseline_pack_id": "live_deep_agents_candidate_harness_smoke_baseline_pack",
        "allowed_mutation_surface": ["candidate_policy"],
        "candidate_api_contract": candidate_api,
        "candidate_metadata_template": metadata,
        "expected_outputs": task_packet_expected_outputs(_TASK_PACKET_ID),
        "artifact_output_dir": candidate_artifact_output_dir(_TASK_PACKET_ID),
        "review_gate_requirements": {"static_scan": True},
        "evaluation_plan": evaluation_plan,
        "governance_constraints": governance,
        "task_packet_hash": "pending",
        "prompt_hash": prompt_hash,
        "input_artifact_hashes": {
            "candidate_metadata_template.json": metadata_hash,
            "context/context_pack.json": context_pack_ref["context_pack_hash"],
            "prompt.md": prompt_hash,
        },
        "context_pack_ref": context_pack_ref,
        "context_pack_budget_report": context_pack_budget_report,
        "contract_refs": prompt_contract_refs(
            candidate_api=candidate_api,
            governance=governance,
            evaluation=evaluation_plan,
        ),
        "budget_report": {},
        "human_approval_id": None,
        "coding_agent_profile": RUNTIME_NEUTRAL_CODING_PROFILE,
        "repair_context": None,
        "ablation_plan_id": None,
        "combination_parent_ids": [],
    }
    return _finalize_task_packet(payload)


def _finalize_task_packet(payload: dict[str, Any]) -> CodingTaskPacket:
    finalized = dict(payload)
    source_count = (
        len(finalized.get("idea_ids", []))
        + (1 if finalized.get("context_pack_ref") else 0)
        + len(finalized.get("contract_refs", {}))
    )
    source_count = max(1, source_count)
    for _ in range(3):
        task_packet_json = json.dumps(
            finalized,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        task_packet_bytes = task_packet_json.encode("utf-8")
        finalized["budget_report"] = {
            "task_packet": {
                "max_items": 16,
                "max_chars_per_item": 1500,
                "max_total_chars": max(12000, len(task_packet_json) + 512),
                "max_bytes": max(65536, len(task_packet_bytes) + 512),
                "raw_source_count": source_count,
                "included_count": source_count,
                "omitted_count": 0,
                "emitted_chars": len(task_packet_json),
                "emitted_bytes": len(task_packet_bytes),
                "truncation_reason": None,
                "inclusion_reason": "minimal_live_deep_agents_candidate_harness_smoke_task",
            }
        }
        hash_payload = dict(finalized)
        hash_payload["task_packet_hash"] = "pending"
        finalized["task_packet_hash"] = stable_hash(hash_payload)
    return CodingTaskPacket.model_validate(finalized)


def _prompt() -> str:
    metadata = _candidate_metadata()
    metadata_json = json.dumps(metadata, indent=2, sort_keys=True)
    metadata_python = repr(metadata)
    return f"""# Live Deep Agents Candidate-Harness Smoke

Write exactly these candidate-local outputs and do not edit any other files:

1. `candidate.py`
2. `candidate_metadata.json`
3. optional `notes.md`

Use the controlled workspace contract files `task_packet.json` and
`candidate_metadata_template.json` as the source of task and metadata field
requirements.

`candidate.py` must be a static-scan-clean direct policy:

```python
import torch

CANDIDATE_METADATA = {metadata_python}
{_GENERATION_MARKER} = True


class CandidatePolicy(torch.nn.Module):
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
```

`candidate_metadata.json` must contain exactly this JSON object at the top
level. Do not wrap it in `candidate_metadata`, `CANDIDATE_METADATA`, `metadata`,
or any other outer object. The top-level keys must include `family`,
`representation`, `policy_search_representation`, `hypothesis`,
`mdp_declaration`, `allowed_imports`, `mutation_scope`, `device`, `budgets`,
`task_packet_id`, `idea_ids`, and `selector_decision_id`.

```json
{metadata_json}
```

Populate every field listed by `expected_outputs.required_metadata_fields` in
`candidate_metadata_template.json`.

Neural implementations must be torch.nn.Module-backed. This smoke policy is a
zero-order direct policy, but the prompt still preserves the shared
module-backed workspace contract for candidate-local implementations.

Inside `act(observation, context)`, the observation is a flat 2-D torch.Tensor;
use observation values and `context.action_dim` to return output shape (B, |F|).
The evaluator owns action decoding. Keep act vectorized and device-native, with
setup outside rollout-facing act. Do not use `.cpu()`, `.numpy()`, `.item()`,
`tolist()`, tensor truthiness, tensor-to-Python conversion, per-environment
Python loops, filesystem, network, subprocess, shell, MCP, web, or agent calls
in act.

{_RUNTIME_HOT_PATH_PROMPT_CONTRACT}

Do not import simulator, evaluator, filesystem, process, network, random, or
configuration modules. Do not read `.env`, docs, tests, repo source outside the
candidate workspace, `.cursor/skills`, or hidden artifacts. Do not change
simulator semantics.
"""


def _status_payload(
    *,
    result: Any,
    run_dir: Path,
    candidate_path: Path | None,
    generated_code_hash: str | None,
    marker_present: bool | None,
) -> dict[str, Any]:
    record = result.run_record
    return {
        "schema_version": 1,
        "status": record.status,
        "created_at": datetime.now(UTC).isoformat(),
        "task_packet_id": _TASK_PACKET_ID,
        "run_dir": str(run_dir),
        "manifest_path": None if result.manifest_path is None else str(result.manifest_path),
        "run_record_path": None if result.run_record_path is None else str(result.run_record_path),
        "output_summary_path": None
        if result.output_summary_path is None
        else str(result.output_summary_path),
        "candidate_path": None if candidate_path is None else str(candidate_path),
        "generated_code_hash": generated_code_hash,
        "generated_code_marker": _GENERATION_MARKER,
        "generated_code_marker_present": marker_present,
        "candidate_harness_runtime": record.candidate_harness_runtime,
        "agent_runtime": record.agent_runtime,
        "graph_id": record.graph_id,
        "virtual_workspace": record.virtual_workspace,
        "filesystem_tool_access": record.filesystem_tool_access,
        "failure_category": record.failure_category,
        "failure_reason": record.failure_reason,
        "simulator_evidence": "not_run_deep_agents_candidate_harness_smoke_only",
    }


def _sha256_json(payload: Any) -> str:
    return _sha256_text(json.dumps(payload, separators=(",", ":"), sort_keys=True))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Artifact directory for the live Deep Agents candidate-harness smoke.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root used for source-tree side-effect checks.",
    )
    parser.add_argument(
        "--discovery-config",
        type=Path,
        default=Path("configs/discovery/baseline.yaml"),
        help="Discovery config used only to resolve hidden promotion seed IDs.",
    )
    parser.add_argument(
        "--workflow-config",
        type=Path,
        default=DEFAULT_DEEP_AGENTS_CANDIDATE_WORKFLOW_CONFIG,
        help="Deep Agents candidate harness workflow config.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Local env file containing model credentials if not already exported.",
    )
    args = parser.parse_args()

    run_dir = args.run_dir
    if run_dir is None:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        run_dir = Path("artifacts") / "discovery" / f"live_deep_agents_smoke_{timestamp}"
    resolved_run_dir = run_dir.resolve()
    resolved_run_dir.mkdir(parents=True, exist_ok=True)

    hidden_seed_ids = _hidden_seed_ids(args.discovery_config)
    created_at = datetime.now(UTC).isoformat()
    prompt_text = _prompt()
    task_packet = _task_packet(created_at=created_at, prompt_hash=_sha256_text(prompt_text))
    runtime_config = DeepAgentsCandidateHarnessConfig(workflow_config_path=args.workflow_config)

    try:
        with _scoped_credential_from_env_file(args.env_file, "inf_key"):
            result = run_deep_agents_candidate_harness(
                task_packet=task_packet,
                prompt_text=prompt_text,
                hidden_seed_ids=hidden_seed_ids,
                run_dir=resolved_run_dir,
                repo_root=args.repo_root,
                runtime_config=runtime_config,
            )
    except Exception as exc:
        payload = {
            "schema_version": 1,
            "status": "failed",
            "created_at": datetime.now(UTC).isoformat(),
            "task_packet_id": _TASK_PACKET_ID,
            "run_dir": str(resolved_run_dir),
            "agent_runtime": "deep_agents",
            "candidate_harness_runtime": "deep_agents",
            "error_type": type(exc).__name__,
            "error_message": str(exc)[:500],
            "simulator_evidence": "not_run_deep_agents_candidate_harness_smoke_only",
        }
        status_path = write_json_artifact(
            resolved_run_dir / "deep_agents" / "live_candidate_harness_smoke_status.json",
            payload,
            hidden_seed_ids=hidden_seed_ids,
            scan_for_seed_leaks=True,
        )
        payload["status_path"] = str(status_path)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 1

    candidate_path: Path | None = None
    generated_code_hash: str | None = None
    marker_present: bool | None = None
    if result.accepted_artifact_dir is not None and result.output_summary is not None:
        candidate_path = result.accepted_artifact_dir / result.output_summary.candidate_module_path
        candidate_source = candidate_path.read_text(encoding="utf-8")
        generated_code_hash = _sha256_text(candidate_source)
        marker_present = _GENERATION_MARKER in candidate_source

    payload = _status_payload(
        result=result,
        run_dir=resolved_run_dir,
        candidate_path=candidate_path,
        generated_code_hash=generated_code_hash,
        marker_present=marker_present,
    )
    if result.run_record.status == "succeeded" and marker_present is not True:
        payload.update(
            {
                "status": "rejected",
                "failure_category": "static_check_failed",
                "failure_reason": "candidate source is missing Deep Agents smoke marker",
            }
        )

    status_path = write_json_artifact(
        resolved_run_dir / "deep_agents" / "live_candidate_harness_smoke_status.json",
        payload,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )
    payload["status_path"] = str(status_path)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["status"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
