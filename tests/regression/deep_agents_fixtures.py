"""Deep Agents fixture executors for discovery regression tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from inventory_lab.discovery.agent_runtime import AgentWorkflowExecutionResult
from inventory_lab.discovery.analysis import _write_analysis_artifacts_for_mock
from inventory_lab.discovery.artifacts import DiscoveryArtifactStore
from inventory_lab.discovery.combination import plan_idea_combination, write_combination_plan
from inventory_lab.discovery.deep_agents_graphs import load_deep_agents_workflow_config
from inventory_lab.discovery.ideas import IdeaCatalog, create_idea_record, write_idea_records
from inventory_lab.discovery.models import AgentTraceRecord, DiscoveryContextPack
from inventory_lab.discovery.promotion import _write_champion_promotion_artifacts_for_mock
from inventory_lab.discovery.selector import EvidenceBackedSelector, write_selector_decision
from inventory_lab.discovery.task_packets import write_task_packet_for_selector_decision

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_DISCOVERY_CONFIG = REPO_ROOT / "configs" / "discovery" / "baseline.yaml"
NOW = "2026-05-06T00:00:00+00:00"


class MockAgentExecutor:
    """Schema-valid Deep Agents executor mock used by regression tests."""

    agent_runtime = "deep_agents"

    def run(
        self,
        workflow_config_path: Path,
        *,
        run_dir: Path,
        input_artifact_ids: list[str],
        output_artifact_ids: list[str],
        proposed_command_or_task: str,
        hidden_seed_ids: list[int] | None = None,
        workflow_input: dict[str, Any] | None = None,
    ) -> AgentWorkflowExecutionResult:
        workflow = load_deep_agents_workflow_config(Path(workflow_config_path))
        hidden = hidden_seed_ids or []
        store = DiscoveryArtifactStore(run_dir)
        inputs = dict(workflow_input or {})

        if workflow.purpose == "suggest":
            idea_budget = int(inputs.get("idea_budget", 2))
            ideas = [
                create_idea_record(
                    idea_id=f"idea_mock_{idx}",
                    created_at=NOW,
                    source="mock_agent",
                    mechanism=f"mock Deep Agents idea {idx}",
                    expected_kpi_impact={"mean_total_cost": "decrease"},
                    novelty_diversity_tag=f"tag_{idx}",
                    risk="low",
                    mutation_surface=["candidate_policy"],
                    evaluation_cost_estimate={"gate": "search"},
                    prior_evidence_artifact_ids=input_artifact_ids,
                    mdp_grounding={
                        "state_features": ["on_hand_inventory", "pipeline_inventory", "time"],
                        "action_mapping": "Map bounded state features to shipment actions.",
                        "objective_kpi_hypothesis": {"mean_total_cost": "lower"},
                        "evaluation_plan": ["compare against configured baseline"],
                    },
                )
                for idx in range(idea_budget)
            ]
            write_idea_records(store, ideas, hidden_seed_ids=hidden)
        elif workflow.purpose == "plan_candidates":
            context_pack_artifact_id = str(
                inputs.get("context_pack_artifact_id") or input_artifact_ids[0]
            )
            context_pack = store.read_json(context_pack_artifact_id, DiscoveryContextPack)
            requested = list(
                inputs.get("idea_ids") or [entry.idea_id for entry in context_pack.idea_catalog]
            )
            selected_ids = requested[: int(inputs.get("idea_budget", 2))]
            ideas = (
                IdeaCatalog(run_dir)
                .records_for_ids(
                    selected_ids,
                    max_items=max(1, len(selected_ids)),
                )
                .ideas
            )
            user_preferences: dict[str, Any] = {
                "prefer_tags": inputs.get("user_preference_tags", [])
            }
            if inputs.get("interactive"):
                user_preferences.update(
                    {
                        "interactive": True,
                        "interactive_selected_idea_ids": [idea.idea_id for idea in ideas],
                        "selection_source": "human_cli",
                    }
                )
            selector = EvidenceBackedSelector(
                idea_budget=int(inputs.get("idea_budget", 2)),
                candidate_budget=int(inputs.get("candidate_budget", 1)),
            )
            decision = selector.select(
                ideas=ideas,
                input_artifact_ids=input_artifact_ids,
                user_preferences=user_preferences,
            )
            if inputs.get("combine") and len(ideas) >= 2:
                combination = plan_idea_combination(
                    ideas,
                    allowed_mutation_surface=["candidate_policy", "candidate_config"],
                    created_at=decision.created_at,
                )
                write_combination_plan(store, combination, hidden_seed_ids=hidden)
                decision = selector.select(
                    ideas=ideas,
                    input_artifact_ids=input_artifact_ids,
                    user_preferences=user_preferences,
                    combination_plan_id=combination.combination_plan_id,
                    ablation_plan=combination.ablation_plan,
                    created_at=decision.created_at,
                )
            write_selector_decision(store, decision, hidden_seed_ids=hidden)
            discovery_config_path = Path(
                inputs.get("discovery_config_path") or BASELINE_DISCOVERY_CONFIG
            )
            write_task_packet_for_selector_decision(
                discovery_config_path,
                run_dir=run_dir,
                selector_decision=decision,
                baseline_pack_path=(
                    Path(inputs["baseline_pack"]) if inputs.get("baseline_pack") else None
                ),
            )
        elif workflow.purpose == "analyze":
            _write_analysis_artifacts_for_mock(
                run_dir,
                candidate_ids=inputs.get("candidate_ids", []),
                all_evaluated=bool(inputs.get("all_evaluated", False)),
                human_notes=inputs.get("human_notes"),
                analysis_evidence_pack_ref=inputs.get("analysis_evidence_pack_ref"),
            )
        elif workflow.purpose == "promote":
            output_dir = inputs.get("output_dir")
            _write_champion_promotion_artifacts_for_mock(
                run_dir,
                candidate_node_id=str(inputs["candidate_node_id"]),
                output=Path(output_dir) if output_dir is not None else None,
                validation_commands=list(inputs.get("validation_commands", [])),
                risks=list(inputs.get("risks", [])),
            )

        traces = _write_succeeded_traces(
            workflow_config_path,
            run_dir=run_dir,
            input_artifact_ids=input_artifact_ids,
            output_artifact_ids=output_artifact_ids,
            proposed_command_or_task=proposed_command_or_task,
            workflow_input=inputs,
        )
        return AgentWorkflowExecutionResult(
            workflow_config_path=Path(workflow_config_path),
            run_dir=run_dir,
            output_artifact_ids=list(output_artifact_ids),
            traces=traces,
            trace_path=_trace_path(run_dir, workflow_config_path),
            agent_runtime="deep_agents",
        )


def _write_succeeded_traces(
    workflow_config_path: Path,
    *,
    run_dir: Path,
    input_artifact_ids: list[str],
    output_artifact_ids: list[str],
    proposed_command_or_task: str,
    workflow_input: dict[str, Any],
) -> list[AgentTraceRecord]:
    workflow = load_deep_agents_workflow_config(Path(workflow_config_path))
    traces: list[AgentTraceRecord] = []
    for index, step in enumerate(workflow.workflow.steps):
        tool_config = workflow.tools[step.tool]
        profile = workflow.llms.get(step.llm or "")
        trace = AgentTraceRecord(
            trace_id=f"deep_agents_fixture_{workflow.purpose}_{index:04d}",
            agent_role=step.agent_role,
            model_profile=step.llm,
            model_name=profile.model_name if profile is not None else "mock",
            endpoint_class=profile.endpoint_class if profile is not None else "fixture",
            workflow_config_path=str(workflow_config_path),
            graph_id=workflow.workflow.graph_id,
            thread_id=f"fixture_{workflow.purpose}",
            run_id=f"fixture_{workflow.purpose}_run",
            tool_name=step.tool,
            input_artifact_ids=list(input_artifact_ids),
            output_artifact_ids=list(output_artifact_ids),
            permissions=list(tool_config.permissions),
            backend_routes_hash="fixture-backend-routes-hash",
            status="succeeded",
            started_at=NOW,
            completed_at=NOW,
            prompt_hash=_stable_hash({"task": proposed_command_or_task, "step": step.name}),
            response_hash=_stable_hash({"outputs": output_artifact_ids, "step": step.name}),
            tool_call_hash=_stable_hash({"tool": step.tool, "inputs": input_artifact_ids}),
            redaction_status="passed",
            tool_calls=[{"tool_name": step.tool, "status": "succeeded"}],
            telemetry={
                "execution_mode": "fixture",
                "workflow": workflow.name,
                **_trace_telemetry(workflow_input),
            },
        )
        traces.append(trace)
    trace_path = _trace_path(run_dir, workflow_config_path)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("a", encoding="utf-8") as handle:
        for trace in traces:
            handle.write(trace.model_dump_json() + "\n")
    return traces


def _trace_path(run_dir: Path, workflow_config_path: Path) -> Path:
    workflow = load_deep_agents_workflow_config(Path(workflow_config_path))
    return run_dir / workflow.trace_dir / f"{workflow.name}.jsonl"


def _trace_telemetry(workflow_input: dict[str, Any]) -> dict[str, Any]:
    telemetry: dict[str, Any] = {}
    context_pack_id = workflow_input.get("context_pack_id")
    context_pack_hash = workflow_input.get("context_pack_hash")
    if isinstance(context_pack_id, str) and isinstance(context_pack_hash, str):
        telemetry.update(
            {
                "context_pack_id": context_pack_id,
                "context_pack_hash": context_pack_hash,
                "input_hash": context_pack_hash,
            }
        )
    analysis_pack_id = workflow_input.get("analysis_evidence_pack_id")
    analysis_pack_hash = workflow_input.get("analysis_evidence_pack_hash")
    if isinstance(analysis_pack_id, str) and isinstance(analysis_pack_hash, str):
        telemetry.update(
            {
                "analysis_evidence_pack_id": analysis_pack_id,
                "analysis_evidence_pack_hash": analysis_pack_hash,
                "evidence_pack_hash": analysis_pack_hash,
                "input_hash": analysis_pack_hash,
            }
        )
    promotion_input_artifacts = workflow_input.get("promotion_input_artifacts")
    if isinstance(promotion_input_artifacts, list):
        telemetry["promotion_input_artifacts"] = promotion_input_artifacts
    return telemetry


def _stable_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
