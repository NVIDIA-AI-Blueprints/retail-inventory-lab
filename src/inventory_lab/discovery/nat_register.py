"""NAT runtime registrations for inventory-lab discovery functions.

These functions are narrow artifact IO boundaries. They validate structured
inputs and write/read explicit artifacts; they do not invent agent decisions or
replace live model reasoning.
"""

import asyncio
import copy
import json
import os
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nat.builder.builder import Builder
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.function import FunctionBaseConfig
from pydantic import ConfigDict, ValidationError

from .artifacts import DiscoveryArtifactStore
from .constants import OPENCODE_REQUIRED_CODING_PROFILE
from .ideas import create_idea_record, write_idea_records
from .models import (
    AnalysisReport,
    CandidateWorkspaceOutputSummary,
    CodingTaskPacket,
    IdeaRecord,
    NatTraceRecord,
    OpenCodeJobManifest,
    OpenCodeRunRecord,
    ReviewRecord,
    SelectorDecision,
)
from .nat_tools import (
    NAT_HIDDEN_SEED_IDS_ENV,
    NatAnalysisReportInput,
    NatAnalysisReportOutput,
    NatEvaluationIntentInput,
    NatEvaluationIntentOutput,
    NatModelProfile,
    NatOpenCodeHarnessResultInput,
    NatOpenCodeHarnessResultOutput,
    NatOpenCodeJobManifestInput,
    NatOpenCodeJobManifestOutput,
    NatPromotionDraftInput,
    NatPromotionDraftOutput,
    NatPromptArtifactInput,
    NatPromptArtifactOutput,
    NatReadRedactedArtifactsInput,
    NatRedactedArtifactsOutput,
    NatReviewRecordInput,
    NatReviewRecordOutput,
    NatSelectorDecisionInput,
    NatSelectorDecisionOutput,
    NatTaskPacketInput,
    NatTaskPacketOutput,
    NatToolInputBase,
    NatTraceWriteInput,
    NatTraceWriteOutput,
    NatWriteIdeaRecordInput,
    NatWriteIdeaRecordOutput,
    create_nat_trace_record,
    load_nat_workflow_config,
    nat_function_model_registry,
    read_redacted_artifacts,
    resolve_hidden_seed_ids_for_nat_payload,
    write_nat_trace_record,
)
from .opencode_harness import OpenCodeHarnessConfig, opencode_command_template_hash
from .selector import write_selector_decision


class _StrictFunctionConfig(FunctionBaseConfig):
    """Strict NAT function config base for inventory-lab tools."""

    model_config = ConfigDict(extra="forbid")


class ReadRedactedArtifactsConfig(_StrictFunctionConfig, name="read_redacted_artifacts"):
    """Read artifact previews with hidden promotion details redacted."""


class WriteIdeaRecordConfig(_StrictFunctionConfig, name="write_idea_record"):
    """Materialize NAT idea proposals into IdeaRecord artifacts."""


class SelectHypothesesConfig(_StrictFunctionConfig, name="select_hypotheses"):
    """Write a SelectorDecision artifact supplied by a NAT agent."""


class WritePromptArtifactConfig(_StrictFunctionConfig, name="write_prompt_artifact"):
    """Write prompt markdown and metadata artifacts supplied by a NAT agent."""


class WriteTaskPacketConfig(_StrictFunctionConfig, name="write_task_packet"):
    """Write a CodingTaskPacket artifact supplied by a NAT agent."""


class PrepareOpenCodeJobManifestConfig(
    _StrictFunctionConfig,
    name="prepare_opencode_job_manifest",
):
    """Prepare a pre-run OpenCode job manifest from an explicit task packet."""


class RecordOpenCodeHarnessResultConfig(
    _StrictFunctionConfig,
    name="record_opencode_harness_result",
):
    """Record a local OpenCode harness result after repo validation."""


class WriteReviewRecordConfig(_StrictFunctionConfig, name="write_review_record"):
    """Write a ReviewRecord artifact supplied by a NAT agent."""


class ScheduleEvaluationCommandConfig(
    _StrictFunctionConfig,
    name="schedule_evaluation_command",
):
    """Write evaluator command-intent artifacts supplied by a NAT agent."""


class WriteAnalysisReportConfig(_StrictFunctionConfig, name="write_analysis_report"):
    """Write an AnalysisReport artifact supplied by a NAT agent."""


class DraftPromotionPackageConfig(_StrictFunctionConfig, name="draft_promotion_package"):
    """Write promotion draft artifacts supplied by a NAT agent."""


class WriteNatTraceConfig(_StrictFunctionConfig, name="write_nat_trace"):
    """Write a NatTraceRecord artifact supplied by a NAT workflow."""


class InventoryLabDiscoveryWorkflowConfig(
    _StrictFunctionConfig,
    name="inventory_lab_discovery_workflow",
):
    """NAT-native root function for inventory-lab workflow YAML."""

    workflow_config_path: str


def _hidden_seed_ids_for_payload(payload: NatToolInputBase) -> list[int]:
    return resolve_hidden_seed_ids_for_nat_payload(
        Path(payload.run_dir),
        payload.input_artifacts,
    )


def _read_redacted_artifacts_for_payload(
    payload: NatReadRedactedArtifactsInput,
) -> list[dict[str, Any]]:
    store = DiscoveryArtifactStore(Path(payload.run_dir))
    return read_redacted_artifacts(
        store,
        [artifact.path or artifact.artifact_id for artifact in payload.input_artifacts],
        hidden_seed_ids=_hidden_seed_ids_for_payload(payload),
        max_chars=payload.max_chars,
    )


def _idea_records_from_nat_payload(payload: NatWriteIdeaRecordInput) -> list[IdeaRecord]:
    """Materialize strict NAT proposals into repo-owned IdeaRecord artifacts."""
    input_artifact_ids = [
        artifact.path or artifact.artifact_id for artifact in payload.input_artifacts
    ]
    source = _idea_source_from_artifacts(input_artifact_ids)
    ideas: list[IdeaRecord] = []
    for proposal in payload.idea_records:
        prior_evidence_artifact_ids = list(
            dict.fromkeys([*input_artifact_ids, *proposal.prior_evidence_artifact_ids])
        )
        ideas.append(
            create_idea_record(
                source=proposal.source or source,
                mechanism=proposal.mechanism,
                expected_kpi_impact=proposal.expected_kpi_impact,
                novelty_diversity_tag=proposal.novelty_diversity_tag,
                risk=proposal.risk,
                mutation_surface=proposal.mutation_surface,
                evaluation_cost_estimate=proposal.evaluation_cost_estimate,
                prior_evidence_artifact_ids=prior_evidence_artifact_ids,
                parent_idea_ids=proposal.parent_idea_ids,
                compatible_idea_ids=proposal.compatible_idea_ids,
                conflicting_idea_ids=proposal.conflicting_idea_ids,
                ablation_requirements=proposal.ablation_requirements,
                user_preference_tags=proposal.user_preference_tags,
                selector_notes=proposal.selector_notes,
                mdp_grounding={
                    "state_features": proposal.state_features,
                    "action_mapping": proposal.action_mapping,
                    "objective_kpi_hypothesis": proposal.objective_kpi_hypothesis,
                    "evaluation_plan": proposal.evaluation_plan,
                },
            )
        )
    return ideas


def _idea_source_from_artifacts(input_artifact_ids: list[str]) -> str:
    if not input_artifact_ids:
        raise ValueError("write_idea_record requires input artifacts to derive idea source")
    return "nat:" + ",".join(input_artifact_ids)


def _artifact_path_from_ref(ref: Any) -> str:
    path = getattr(ref, "path", None)
    artifact_id = getattr(ref, "artifact_id", None)
    return str(path or artifact_id)


def _first_artifact_ref_path(payload: NatToolInputBase, artifact_kind: str) -> str:
    for artifact in payload.input_artifacts:
        if artifact.artifact_kind == artifact_kind:
            return _artifact_path_from_ref(artifact)
    raise ValueError(f"NAT payload requires an input artifact of kind {artifact_kind!r}")


def _read_payload_artifact(
    store: DiscoveryArtifactStore,
    payload: NatToolInputBase,
    artifact_kind: str,
    model_type: type[Any],
) -> Any:
    artifact_path = _first_artifact_ref_path(payload, artifact_kind)
    return store.read_json(artifact_path, model_type)


def _manifest_artifact_id(
    payload: NatOpenCodeJobManifestInput,
    task_packet: CodingTaskPacket,
) -> str:
    return payload.manifest_artifact_id or (
        f"opencode/jobs/opencode_job_{task_packet.task_packet_id}.json"
    )


def _opencode_manifest_from_nat_payload(
    payload: NatOpenCodeJobManifestInput,
) -> tuple[OpenCodeJobManifest, str]:
    store = DiscoveryArtifactStore(Path(payload.run_dir))
    task_packet = _read_payload_artifact(
        store,
        payload,
        "coding_task_packet",
        CodingTaskPacket,
    )
    if task_packet.coding_agent_profile != OPENCODE_REQUIRED_CODING_PROFILE:
        raise ValueError(
            "CodingTaskPacket must preserve "
            f"coding_agent_profile={OPENCODE_REQUIRED_CODING_PROFILE!r}"
        )
    manifest_artifact_id = _manifest_artifact_id(payload, task_packet)
    manifest = OpenCodeJobManifest(
        manifest_id=Path(manifest_artifact_id).stem,
        created_at=datetime.now(UTC).isoformat(),
        task_packet_id=task_packet.task_packet_id,
        prompt_hash=task_packet.prompt_hash,
        input_artifact_hashes=task_packet.input_artifact_hashes,
        coding_agent_profile=OPENCODE_REQUIRED_CODING_PROFILE,
        run_dir=str(Path(payload.run_dir)),
        workspace_path=str(Path(payload.run_dir) / "opencode" / task_packet.task_packet_id),
        timeout_sec=payload.timeout_sec,
        command_template_hash=opencode_command_template_hash(OpenCodeHarnessConfig()),
        redaction_status="not_scanned",
        required_outputs=payload.required_outputs,
        allowed_output_paths=payload.allowed_output_paths,
        output_hashes={},
        validation_intent=payload.validation_intent,
    )
    return manifest, manifest_artifact_id


def _opencode_result_record_payload(
    payload: NatOpenCodeHarnessResultInput,
) -> tuple[dict[str, Any], str, OpenCodeRunRecord]:
    store = DiscoveryArtifactStore(Path(payload.run_dir))
    manifest = store.read_json(payload.manifest_artifact_id, OpenCodeJobManifest)
    run_record = store.read_json(payload.run_record_artifact_id, OpenCodeRunRecord)
    if run_record.manifest_id != manifest.manifest_id:
        raise ValueError("OpenCode run record manifest_id does not match manifest")
    output_summary: CandidateWorkspaceOutputSummary | None = None
    if payload.output_summary_artifact_id is not None:
        output_summary = store.read_json(
            payload.output_summary_artifact_id,
            CandidateWorkspaceOutputSummary,
        )
        if output_summary.task_packet_id != run_record.task_packet_id:
            raise ValueError("OpenCode output summary task_packet_id does not match run record")
    if run_record.status == "succeeded" and output_summary is None:
        raise ValueError("succeeded OpenCode harness results require an output summary")

    candidate_artifact_dir = payload.candidate_artifact_dir
    if run_record.status == "succeeded":
        candidate_artifact_dir = candidate_artifact_dir or f"candidates/{run_record.task_packet_id}"
        _validate_candidate_artifact_dir(
            Path(payload.run_dir),
            candidate_artifact_dir,
            run_record,
        )

    result_artifact_id = payload.result_artifact_id or (
        f"opencode/results/{run_record.run_record_id}.json"
    )
    result_payload = {
        "schema_version": 1,
        "run_record_id": run_record.run_record_id,
        "manifest_id": manifest.manifest_id,
        "task_packet_id": run_record.task_packet_id,
        "status": run_record.status,
        "coding_agent_profile": run_record.coding_agent_profile,
        "redaction_status": run_record.redaction_status,
        "manifest_artifact_id": payload.manifest_artifact_id,
        "run_record_artifact_id": payload.run_record_artifact_id,
        "output_summary_artifact_id": payload.output_summary_artifact_id,
        "candidate_artifact_dir": candidate_artifact_dir,
        "failure_category": run_record.failure_category,
        "failure_reason": run_record.failure_reason,
        "accepted_output_paths": run_record.accepted_output_paths,
        "output_hashes": run_record.output_hashes,
    }
    return result_payload, result_artifact_id, run_record


def _validate_candidate_artifact_dir(
    run_dir: Path,
    candidate_artifact_dir: str,
    run_record: OpenCodeRunRecord,
) -> None:
    artifact_dir = run_dir / candidate_artifact_dir
    if not artifact_dir.exists():
        raise ValueError(f"candidate artifact directory is missing: {artifact_dir}")
    missing = [
        relative
        for relative in run_record.accepted_output_paths
        if not (artifact_dir / relative).exists()
    ]
    if missing:
        raise ValueError(f"candidate artifact directory is missing output(s): {missing}")


def _load_runtime_payload(payload_json: str) -> dict[str, Any]:
    try:
        payload = json.loads(payload_json)
    except json.JSONDecodeError as exc:
        raise ValueError("inventory-lab NAT runtime input must be JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("inventory-lab NAT runtime input must be a JSON object")
    required = {
        "run_dir",
        "input_artifact_ids",
        "output_artifact_ids",
        "proposed_command_or_task",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"inventory-lab NAT runtime input missing field(s): {missing}")
    return payload


def _artifact_refs(
    artifact_ids: list[str],
    artifact_kinds: list[str],
    *,
    run_dir: Path,
) -> list[dict[str, str]]:
    refs: list[dict[str, str]] = []
    for idx, artifact_id in enumerate(artifact_ids):
        refs.append(
            {
                "artifact_id": artifact_id,
                "artifact_kind": _artifact_kind_for_id(artifact_id, artifact_kinds, idx),
                "path": _artifact_path_for_run_dir(artifact_id, run_dir),
            }
        )
    return refs


def _artifact_kind_for_id(
    artifact_id: str,
    artifact_kinds: list[str],
    idx: int,
) -> str:
    inferred = _infer_artifact_kind(artifact_id)
    if inferred in artifact_kinds:
        return inferred
    if len(artifact_kinds) == 1:
        return artifact_kinds[0]
    if idx < len(artifact_kinds):
        return artifact_kinds[idx]
    return "artifact"


def _infer_artifact_kind(artifact_id: str) -> str | None:
    path = Path(artifact_id)
    name = path.name
    path_text = str(path)
    if name == "baseline_evidence_pack.json":
        return "baseline_evidence_pack"
    if name == "resolved_discovery_config.json" or (
        path.suffix in {".yaml", ".yml"} and "configs/discovery" in path_text
    ):
        return "discovery_config"
    if "ideas" in path.parts and path.suffix == ".json":
        return "idea_record"
    if name in {"score.json", "candidate_summary.json"}:
        return "candidate_score_summary"
    if name == "candidate_store.json":
        return "selector_context"
    return None


def _artifact_path_for_run_dir(artifact_id: str, run_dir: Path) -> str:
    raw_path = Path(artifact_id)
    if not raw_path.is_absolute():
        try:
            return str(raw_path.relative_to(run_dir))
        except ValueError:
            pass
        candidate = run_dir / raw_path
        if candidate.exists():
            return str(raw_path)
    try:
        return str(raw_path.resolve().relative_to(run_dir.resolve()))
    except ValueError:
        return artifact_id


def _load_hidden_seed_ids_from_env() -> list[int]:
    raw = os.environ.get(NAT_HIDDEN_SEED_IDS_ENV)
    if not raw:
        return []
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{NAT_HIDDEN_SEED_IDS_ENV} must be JSON") from exc
    if not isinstance(payload, list) or not all(isinstance(seed, int) for seed in payload):
        raise ValueError(f"{NAT_HIDDEN_SEED_IDS_ENV} must be a JSON list of integers")
    return payload


def _extract_json_object(text: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    starts = [0] if stripped.startswith("{") else []
    starts.extend(idx for idx, char in enumerate(stripped) if char == "{")
    for start in starts:
        try:
            value, _ = decoder.raw_decode(stripped[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("NAT LLM response did not contain a JSON object")


def _stringify_llm_response(response: Any) -> str:
    content = getattr(response, "content", None)
    if content is not None:
        return str(content)
    text_method = getattr(response, "text", None)
    if callable(text_method):
        return str(text_method())
    return str(response)


def _domain_guidance_for_step(
    *,
    workflow_purpose: str,
    function_name: str,
    input_model: str,
) -> str:
    if (
        workflow_purpose in {"suggest", "discovery_loop"}
        and function_name == "write_idea_record"
        and input_model == "NatWriteIdeaRecordInput"
    ):
        return (
            "Inventory-control MDP guidance for idea proposals:\n"
            "- Follow docs/algorithmic-discovery/inventory-mdp-policy-discovery.md; "
            "this prompt distills that guidance and docs/math_appendix.md.\n"
            "- You are proposing candidate-local policy ideas for a multi-echelon, "
            "multi-SKU inventory-control policy, not ideas about software agents or "
            "multi-agent reinforcement learning.\n"
            "- The policy should approximate the optimal MDP policy pi*(S_t): map "
            "simulator-owned state or observations to nonnegative shipment actions "
            "a[e,k] over eligible edge-SKU pairs F.\n"
            "- State variables include on-hand inventory I[n,k], pipeline inventory "
            "P[e,k,tau], and time. Exogenous information includes stochastic demand "
            "at retailer nodes and stochastic lead times on edges.\n"
            "- The simulator owns transition, feasibility projection, proportional "
            "rationing, costs, rewards, KPIs, demand, lead times, and graph semantics. "
            "Ideas may only change candidate-local policy code or candidate config.\n"
            "- The objective is lower expected simulator total cost while respecting "
            "fill-rate, service-level, lost-sales, inventory-turns, working-capital, "
            "runtime, and memory guardrails.\n"
            "- Every idea_records item must include MDP grounding: state_features, "
            "action_mapping, objective_kpi_hypothesis, and evaluation_plan. These "
            "fields must be specific to the inventory-control MDP and simulator "
            "validation path.\n"
            "- If runtime_inputs.idea_budget is set, return no more than that many "
            "idea_records. Prefer diverse mechanisms and novelty_diversity_tag values "
            "when proposing more than one idea.\n"
            "- Use inventory language: suppliers, warehouses, retailers, nodes, edges, "
            "SKUs, inventory position, pipeline arrivals, demand forecasts, lead-time "
            "risk, stockouts, shipment quantities, replenishment, service level, and "
            "cost trade-offs.\n"
            "- Do not introduce state variables absent from the MDP, such as "
            "candidate-owned backorders. Current inventory position is on-hand plus "
            "pipeline inventory unless a simulator-owned artifact says otherwise.\n"
            "- Do not describe the inventory policy in terms of agents, multi-agent "
            "settings, agent interactions, cooperative strategies, or agent "
            "coordination. Workflow roles such as hypothesis_agent are NAT "
            "orchestration labels only and are not inventory-domain entities.\n"
            "- Good proposal mechanisms include edge-SKU prioritization, base-stock "
            "or inventory-position features, demand/lead-time uncertainty buffers, "
            "graph message passing over supply-chain nodes and edges, and SKU-level "
            "allocation heuristics that still emit simulator-compatible actions.\n"
        )
    if function_name == "prepare_opencode_job_manifest":
        return (
            "OpenCode implementation boundary guidance:\n"
            "- Prepare only a pre-run OpenCode job manifest from the explicit "
            "CodingTaskPacket input artifact.\n"
            "- Preserve coding_agent_profile exactly as openai/openai/gpt-5.5; "
            "do not substitute aliases or fallback models.\n"
            "- OpenCode may edit only allowlisted candidate-local workspace outputs. "
            "It must not edit simulator, evaluator, rollout, graph/config, demand, "
            "lead-time, cost, reward, KPI, seed, or promotion logic.\n"
            "- The evaluator remains responsible for simulator construction, reset, "
            "rollout, baseline comparison, scoring, seeds, artifacts, and promotion "
            "evidence.\n"
            "- Do not include hidden promotion seed IDs, hidden stress details, "
            "ambient credential values, or candidate-invisible paths in any field.\n"
            "- The manifest is execution intent only. It must not contain output "
            "hashes before the local harness finalizes accepted candidate outputs.\n"
        )
    return (
        "General workflow note: role names are NAT orchestration labels only; do not "
        "treat them as inventory-domain entities.\n"
    )


def _build_model_prompt(
    *,
    workflow_name: str,
    workflow_purpose: str,
    step_name: str,
    agent_role: str,
    function_name: str,
    input_model: str,
    input_schema: dict[str, Any],
    base_payload: dict[str, Any],
    runtime_inputs: dict[str, Any],
    previous_outputs: dict[str, Any],
    validation_feedback: str | None = None,
) -> str:
    domain_guidance = _domain_guidance_for_step(
        workflow_purpose=workflow_purpose,
        function_name=function_name,
        input_model=input_model,
    )
    feedback_section = (
        "Previous response validation error:\n"
        f"{validation_feedback}\n"
        "Return a corrected complete JSON object that preserves the base payload "
        "and satisfies every required schema field.\n\n"
        if validation_feedback is not None
        else ""
    )
    return (
        "You are executing an inventory-lab discovery workflow step.\n"
        "The simulator and evaluator remain the only authority for inventory "
        "dynamics, cost, reward, KPI, feasibility, and ranking semantics.\n"
        "Return exactly one JSON object and no markdown. The object must validate "
        f"as {input_model}. Preserve the supplied base fields and add only the "
        "function-specific fields needed for this step.\n\n"
        f"{domain_guidance}\n"
        f"{feedback_section}"
        f"Workflow: {workflow_name}\n"
        f"Purpose: {workflow_purpose}\n"
        f"Step: {step_name}\n"
        f"NAT workflow role: {agent_role}\n"
        f"Function: {function_name}\n\n"
        "Base payload JSON:\n"
        f"{json.dumps(base_payload, indent=2, sort_keys=True)}\n\n"
        "Runtime inputs JSON:\n"
        f"{json.dumps(runtime_inputs, indent=2, sort_keys=True)}\n\n"
        "Previous step outputs JSON:\n"
        f"{json.dumps(previous_outputs, indent=2, sort_keys=True)}\n\n"
        "Target input schema JSON:\n"
        f"{json.dumps(input_schema, indent=2, sort_keys=True)}\n"
    )


def _validation_feedback(response_text: str, error: Exception) -> str:
    # The retry loop in ``_build_step_payload`` only catches
    # ``(ValueError, ValidationError)``. If summarizing the error itself raises
    # (e.g., a future regression in ``_validation_error_summary``), that
    # ``TypeError``/``Exception`` would bubble out of the loop and kill the
    # entire workflow instead of feeding the model a repair prompt. Guarding
    # here keeps the feedback path exception-free by contract.
    try:
        summary = _validation_error_summary(error)
    except Exception as summary_exc:
        summary = f"{error!s} (summary unavailable: {summary_exc!r})"
    return (
        f"Validation error: {type(error).__name__}: {summary}\n"
        "Invalid response text:\n"
        f"{response_text.strip()[:4000]}"
    )


def _validation_error_summary(error: Exception) -> str:
    # Use Pydantic's canonical ``ValidationError.json()`` rather than
    # ``json.dumps(error.errors(...))``. Pydantic v2 puts the originating
    # Python exception (often a ``ValueError`` from a ``@model_validator`` or
    # ``@field_validator``) in ``errors()[i]['ctx']['error']``, which the
    # stdlib ``json`` encoder cannot serialize and which previously crashed
    # the workflow with ``TypeError: Object of type ValueError is not JSON
    # serializable``. ``error.json()`` is the Pydantic-owned serializer and
    # already coerces those contexts to strings.
    if isinstance(error, ValidationError):
        return error.json(include_input=False, include_url=False)
    return str(error)


def _response_schema_name(input_model_name: str) -> str:
    cleaned = "".join(
        char if char.isalnum() or char in {"_", "-"} else "_" for char in input_model_name
    )
    return cleaned[:64] or "NatStructuredOutput"


def _structured_output_request_fields(
    profile: NatModelProfile,
    *,
    response_schema: dict[str, Any],
    response_schema_name: str,
) -> dict[str, Any]:
    if profile.structured_output == "guided_json":
        return {"guided_json": response_schema}
    if profile.structured_output == "json_schema":
        return {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": _response_schema_name(response_schema_name),
                    "strict": True,
                    "schema": _openai_strict_response_schema(response_schema),
                },
            }
        }
    raise ValueError(f"unsupported structured_output mode: {profile.structured_output}")


def _openai_strict_response_schema(response_schema: dict[str, Any]) -> dict[str, Any]:
    """Return an OpenAI strict-json-schema-compatible copy.

    OpenAI-compatible strict structured outputs require every object property to
    be listed in ``required``. Pydantic schemas omit fields that have defaults,
    so convert those schemas before sending them to a strict endpoint while
    preserving nullable fields as nullable.
    """
    strict_schema = copy.deepcopy(response_schema)
    _require_all_object_properties(strict_schema)
    return strict_schema


def _require_all_object_properties(schema: Any) -> None:
    if isinstance(schema, list):
        for item in schema:
            _require_all_object_properties(item)
        return
    if not isinstance(schema, dict):
        return
    properties = schema.get("properties")
    if isinstance(properties, dict):
        schema["required"] = sorted(str(key) for key in properties)
        schema.setdefault("additionalProperties", False)
    for value in schema.values():
        _require_all_object_properties(value)


async def _build_step_payload(
    *,
    builder: Builder,
    llm_profile: NatModelProfile | None,
    workflow_name: str,
    workflow_purpose: str,
    step_name: str,
    agent_role: str,
    function_name: str,
    input_model_name: str,
    base_payload: dict[str, Any],
    runtime_inputs: dict[str, Any],
    previous_outputs: dict[str, Any],
) -> dict[str, Any]:
    if input_model_name == "NatReadRedactedArtifactsInput":
        return base_payload
    if input_model_name == "NatOpenCodeJobManifestInput":
        return _build_opencode_manifest_step_payload(base_payload, runtime_inputs)
    if llm_profile is None:
        raise ValueError(f"NAT workflow step {step_name} requires an llm")
    model_registry = nat_function_model_registry()
    input_model = model_registry[input_model_name]
    input_schema = input_model.model_json_schema()
    validation_feedback: str | None = None
    last_error: Exception | None = None
    for _attempt in range(max(1, llm_profile.retries + 1)):
        prompt = _build_model_prompt(
            workflow_name=workflow_name,
            workflow_purpose=workflow_purpose,
            step_name=step_name,
            agent_role=agent_role,
            function_name=function_name,
            input_model=input_model_name,
            input_schema=input_schema,
            base_payload=base_payload,
            runtime_inputs=runtime_inputs,
            previous_outputs=previous_outputs,
            validation_feedback=validation_feedback,
        )
        response_text = await asyncio.to_thread(
            _invoke_model_profile,
            llm_profile,
            prompt,
            response_schema=input_schema,
            response_schema_name=input_model_name,
        )
        try:
            generated = _extract_json_object(response_text)
            merged = {**base_payload, **generated}
            validated = input_model.model_validate(merged)
            return validated.model_dump(mode="json")
        except (ValueError, ValidationError) as exc:
            last_error = exc
            validation_feedback = _validation_feedback(response_text, exc)
    error_summary = _validation_error_summary(last_error) if last_error is not None else "unknown"
    raise ValueError(
        f"NAT LLM response did not validate as {input_model_name} "
        f"after repair attempts: {error_summary}"
    ) from last_error


def _build_opencode_manifest_step_payload(
    base_payload: dict[str, Any],
    runtime_inputs: dict[str, Any],
) -> dict[str, Any]:
    """Build the administrative OpenCode manifest payload from explicit artifacts.

    NAT's implementation workflow prepares a local OpenCode job manifest; the
    real coding remains the OpenCode subprocess boundary. Keeping this payload
    deterministic avoids asking a model to invent repo-owned manifest defaults
    or dynamic validation metadata.
    """
    payload = dict(base_payload)
    manifest_artifact_id = runtime_inputs.get("manifest_artifact_id")
    if manifest_artifact_id is None:
        manifest_artifact_id = _infer_opencode_manifest_output_artifact_id(
            [str(item) for item in payload.get("output_artifact_ids", [])]
        )
    if manifest_artifact_id is not None:
        payload["manifest_artifact_id"] = str(manifest_artifact_id)
    if "timeout_sec" in runtime_inputs:
        payload["timeout_sec"] = int(runtime_inputs["timeout_sec"])
    for field_name in (
        "required_outputs",
        "allowed_output_paths",
        "validation_intent",
    ):
        if field_name in runtime_inputs and runtime_inputs[field_name] is not None:
            payload[field_name] = runtime_inputs[field_name]
    return NatOpenCodeJobManifestInput.model_validate(payload).model_dump(mode="json")


def _infer_opencode_manifest_output_artifact_id(
    output_artifact_ids: list[str],
) -> str | None:
    for artifact_id in output_artifact_ids:
        if artifact_id.startswith("opencode/jobs/") and artifact_id.endswith(".json"):
            return artifact_id
    for artifact_id in output_artifact_ids:
        if artifact_id != "nat_trace" and artifact_id.endswith(".json"):
            return artifact_id
    return None


def _invoke_model_profile(
    profile: NatModelProfile,
    prompt: str,
    *,
    response_schema: dict[str, Any],
    response_schema_name: str,
) -> str:
    if profile.endpoint_class not in {
        "nvidia_inference_api",
        "nim",
        "openai_compatible",
    }:
        raise ValueError(
            f"NAT LLM profile {profile.model_name} uses unsupported endpoint_class "
            f"for direct invocation: {profile.endpoint_class}"
        )
    if not profile.endpoint_url:
        raise ValueError(f"NAT LLM profile {profile.model_name} must configure endpoint_url")
    headers = {"Content-Type": "application/json"}
    if profile.credential_env:
        api_key = os.environ.get(profile.credential_env)
        if not api_key:
            raise ValueError(
                f"NAT LLM credential environment variable is not set: {profile.credential_env}"
            )
        headers["Authorization"] = f"Bearer {api_key}"
    payload: dict[str, Any] = {
        "model": profile.model_name,
        "messages": [{"role": "user", "content": prompt}],
    }
    payload.update(
        _structured_output_request_fields(
            profile,
            response_schema=response_schema,
            response_schema_name=response_schema_name,
        )
    )
    if profile.temperature is not None:
        payload["temperature"] = profile.temperature
    if profile.max_tokens is not None:
        payload["max_tokens"] = profile.max_tokens
    request = urllib.request.Request(
        profile.endpoint_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    attempts = max(1, profile.retries + 1)
    last_error: Exception | None = None
    for _attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=profile.timeout_sec) as response:
                raw = response.read().decode("utf-8")
            return _content_from_model_response(raw, profile.model_name)
        except OSError as exc:
            last_error = exc
    raise ValueError(
        f"NAT LLM request failed for model profile {profile.model_name}"
    ) from last_error


def _content_from_model_response(raw_response: str, model_name: str) -> str:
    try:
        payload = json.loads(raw_response)
    except json.JSONDecodeError as exc:
        raise ValueError(f"NAT LLM response for {model_name} was not JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"NAT LLM response for {model_name} must be a JSON object")
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first_choice = choices[0]
        if isinstance(first_choice, dict):
            message = first_choice.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                return message["content"]
            if isinstance(first_choice.get("text"), str):
                return first_choice["text"]
    for key in ("content", "text", "output_text"):
        value = payload.get(key)
        if isinstance(value, str):
            return value
    raise ValueError(f"NAT LLM response for {model_name} did not contain text content")


@register_function(config_type=InventoryLabDiscoveryWorkflowConfig)
async def register_inventory_lab_discovery_workflow(
    config: InventoryLabDiscoveryWorkflowConfig,
    builder: Builder,
) -> Any:
    workflow_config_path = Path(config.workflow_config_path)
    workflow_config = load_nat_workflow_config(workflow_config_path)

    async def _run(payload_json: str) -> str:
        payload = _load_runtime_payload(payload_json)
        run_dir = Path(str(payload["run_dir"]))
        input_artifact_ids = [str(item) for item in payload["input_artifact_ids"]]
        output_artifact_ids = [str(item) for item in payload["output_artifact_ids"]]
        proposed_command_or_task = str(payload["proposed_command_or_task"])
        runtime_inputs = dict(payload.get("inputs") or {})
        hidden_seed_ids = _load_hidden_seed_ids_from_env()
        store = DiscoveryArtifactStore(run_dir)
        previous_outputs: dict[str, Any] = {}

        for step in workflow_config.workflow.steps:
            function_config = workflow_config.functions[step.function]
            profile = workflow_config.llms.get(step.llm or "")
            base_payload = {
                "schema_version": 1,
                "run_dir": str(run_dir),
                "input_artifacts": _artifact_refs(
                    input_artifact_ids,
                    step.input_artifacts or workflow_config.input_artifacts,
                    run_dir=run_dir,
                ),
                "output_artifact_ids": output_artifact_ids,
                "hidden_seed_ids_redacted": True,
            }
            status = "failed"
            redaction_status = "not_scanned"
            try:
                step_payload = await _build_step_payload(
                    builder=builder,
                    llm_profile=profile,
                    workflow_name=workflow_config.name,
                    workflow_purpose=workflow_config.purpose,
                    step_name=step.name,
                    agent_role=step.agent_role,
                    function_name=step.function,
                    input_model_name=function_config.input_model,
                    base_payload=base_payload,
                    runtime_inputs=runtime_inputs,
                    previous_outputs=previous_outputs,
                )
                function = await builder.get_function(step.function)
                result = await function.ainvoke(step_payload)
                previous_outputs[step.name] = (
                    result.model_dump(mode="json") if hasattr(result, "model_dump") else result
                )
                status = "succeeded"
                redaction_status = "passed"
            except Exception:
                status = "failed"
                redaction_status = "not_scanned"
                raise
            finally:
                trace = create_nat_trace_record(
                    workflow_config,
                    workflow_config_path=workflow_config_path,
                    agent_role=step.agent_role,
                    function_name=step.function,
                    input_artifact_ids=input_artifact_ids,
                    output_artifact_ids=output_artifact_ids,
                    proposed_command_or_task=proposed_command_or_task,
                    status=status,
                    timestamp=datetime.now(UTC).isoformat(),
                    model_profile=profile.model_name if profile is not None else None,
                    endpoint_class=profile.endpoint_class if profile is not None else "nat",
                    permissions=function_config.permissions,
                    redaction_status=redaction_status,
                )
                write_nat_trace_record(
                    store,
                    workflow_config,
                    trace,
                    hidden_seed_ids=hidden_seed_ids,
                )

        return json.dumps(
            {
                "schema_version": 1,
                "workflow_name": workflow_config.name,
                "status": "succeeded",
                "output_artifact_ids": output_artifact_ids,
            },
            sort_keys=True,
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Execute a validated inventory-lab discovery workflow.",
    )


@register_function(config_type=ReadRedactedArtifactsConfig)
async def register_read_redacted_artifacts(
    _config: ReadRedactedArtifactsConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatReadRedactedArtifactsInput) -> NatRedactedArtifactsOutput:
        summaries = _read_redacted_artifacts_for_payload(payload)
        return NatRedactedArtifactsOutput(
            summaries=summaries,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Read artifact previews with hidden promotion details redacted.",
        input_schema=NatReadRedactedArtifactsInput,
    )


@register_function(config_type=WriteIdeaRecordConfig)
async def register_write_idea_record(
    _config: WriteIdeaRecordConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatWriteIdeaRecordInput) -> NatWriteIdeaRecordOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        hidden_seed_ids = _hidden_seed_ids_for_payload(payload)
        ideas = _idea_records_from_nat_payload(payload)
        write_idea_records(store, ideas, hidden_seed_ids=hidden_seed_ids)
        return NatWriteIdeaRecordOutput(
            idea_ids=[idea.idea_id for idea in ideas],
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Materialize schema-valid NAT idea proposals as IdeaRecord artifacts.",
        input_schema=NatWriteIdeaRecordInput,
    )


@register_function(config_type=SelectHypothesesConfig)
async def register_select_hypotheses(
    _config: SelectHypothesesConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatSelectorDecisionInput) -> NatSelectorDecisionOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        hidden_seed_ids = _hidden_seed_ids_for_payload(payload)
        decision = SelectorDecision.model_validate(payload.selector_decision)
        write_selector_decision(store, decision, hidden_seed_ids=hidden_seed_ids)
        return NatSelectorDecisionOutput(
            selector_decision_id=decision.selector_decision_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write a schema-valid SelectorDecision supplied by NAT.",
        input_schema=NatSelectorDecisionInput,
    )


@register_function(config_type=WritePromptArtifactConfig)
async def register_write_prompt_artifact(
    _config: WritePromptArtifactConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatPromptArtifactInput) -> NatPromptArtifactOutput:
        prompt_dir = Path(payload.run_dir) / "prompts"
        prompt_dir.mkdir(parents=True, exist_ok=True)
        (prompt_dir / f"{payload.prompt_id}.md").write_text(
            payload.prompt_markdown + "\n",
            encoding="utf-8",
        )
        (prompt_dir / f"{payload.prompt_id}.json").write_text(
            json.dumps(
                {**payload.prompt_metadata, "prompt_id": payload.prompt_id},
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return NatPromptArtifactOutput(
            prompt_id=payload.prompt_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write prompt markdown and metadata supplied by NAT.",
        input_schema=NatPromptArtifactInput,
    )


@register_function(config_type=WriteTaskPacketConfig)
async def register_write_task_packet(
    _config: WriteTaskPacketConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatTaskPacketInput) -> NatTaskPacketOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        hidden_seed_ids = _hidden_seed_ids_for_payload(payload)
        task_packet = CodingTaskPacket.model_validate(payload.task_packet)
        store.write_json(
            Path("task_packets") / f"{task_packet.task_packet_id}.json",
            task_packet,
            hidden_seed_ids=hidden_seed_ids,
            scan_for_seed_leaks=True,
        )
        return NatTaskPacketOutput(
            task_packet_id=task_packet.task_packet_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write a schema-valid CodingTaskPacket supplied by NAT.",
        input_schema=NatTaskPacketInput,
    )


@register_function(config_type=PrepareOpenCodeJobManifestConfig)
async def register_prepare_opencode_job_manifest(
    _config: PrepareOpenCodeJobManifestConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatOpenCodeJobManifestInput) -> NatOpenCodeJobManifestOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        hidden_seed_ids = _hidden_seed_ids_for_payload(payload)
        manifest, manifest_artifact_id = _opencode_manifest_from_nat_payload(payload)
        store.write_json(
            manifest_artifact_id,
            manifest,
            hidden_seed_ids=hidden_seed_ids,
            scan_for_seed_leaks=True,
        )
        return NatOpenCodeJobManifestOutput(
            manifest_id=manifest.manifest_id,
            manifest_artifact_id=manifest_artifact_id,
            task_packet_id=manifest.task_packet_id,
            workspace_path=manifest.workspace_path,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Prepare a pre-run OpenCode job manifest from an explicit task packet.",
        input_schema=NatOpenCodeJobManifestInput,
    )


@register_function(config_type=RecordOpenCodeHarnessResultConfig)
async def register_record_opencode_harness_result(
    _config: RecordOpenCodeHarnessResultConfig,
    _builder: Builder,
) -> Any:
    async def _run(
        payload: NatOpenCodeHarnessResultInput,
    ) -> NatOpenCodeHarnessResultOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        hidden_seed_ids = _hidden_seed_ids_for_payload(payload)
        result_payload, result_artifact_id, run_record = _opencode_result_record_payload(payload)
        store.write_json(
            result_artifact_id,
            result_payload,
            hidden_seed_ids=hidden_seed_ids,
            scan_for_seed_leaks=True,
        )
        return NatOpenCodeHarnessResultOutput(
            run_record_id=run_record.run_record_id,
            manifest_id=run_record.manifest_id,
            task_packet_id=run_record.task_packet_id,
            status=run_record.status,
            result_artifact_id=result_artifact_id,
            candidate_artifact_dir=result_payload["candidate_artifact_dir"],
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status=run_record.redaction_status,
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Record a validated local OpenCode harness result artifact.",
        input_schema=NatOpenCodeHarnessResultInput,
    )


@register_function(config_type=WriteReviewRecordConfig)
async def register_write_review_record(
    _config: WriteReviewRecordConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatReviewRecordInput) -> NatReviewRecordOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        review = ReviewRecord.model_validate(payload.review_record)
        store.write_json(Path("reviews") / f"{review.review_id}.json", review)
        return NatReviewRecordOutput(
            review_id=review.review_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write a schema-valid ReviewRecord supplied by NAT.",
        input_schema=NatReviewRecordInput,
    )


@register_function(config_type=ScheduleEvaluationCommandConfig)
async def register_schedule_evaluation_command(
    _config: ScheduleEvaluationCommandConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatEvaluationIntentInput) -> NatEvaluationIntentOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        store.write_json("evaluation/command_intent.json", payload.command_intent)
        return NatEvaluationIntentOutput(
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write evaluator command intent supplied by NAT.",
        input_schema=NatEvaluationIntentInput,
    )


@register_function(config_type=WriteAnalysisReportConfig)
async def register_write_analysis_report(
    _config: WriteAnalysisReportConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatAnalysisReportInput) -> NatAnalysisReportOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        report = AnalysisReport.model_validate(payload.analysis_report)
        relative_dir = Path("analysis") / report.candidate_id
        store.write_json(
            relative_dir / "analysis_report.json",
            report,
        )
        from .analysis import _render_markdown_report

        markdown_path = Path(payload.run_dir) / relative_dir / "report.md"
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(_render_markdown_report(report), encoding="utf-8")
        return NatAnalysisReportOutput(
            analysis_report_id=report.analysis_report_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write a schema-valid AnalysisReport supplied by NAT.",
        input_schema=NatAnalysisReportInput,
    )


@register_function(config_type=DraftPromotionPackageConfig)
async def register_draft_promotion_package(
    _config: DraftPromotionPackageConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatPromotionDraftInput) -> NatPromotionDraftOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        review_id = str(payload.champion_review.get("promotion_review_id", "promotion_review"))
        output_dir = (
            Path(payload.output_dir)
            if payload.output_dir is not None
            else (Path(payload.run_dir) / "promotion")
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        review_path = output_dir / "champion_review.json"
        review_path.write_text(
            json.dumps(payload.champion_review, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        store.write_json("promotion/champion_review.json", payload.champion_review)
        pr_path = output_dir / "champion_pr.md"
        pr_path.parent.mkdir(parents=True, exist_ok=True)
        pr_path.write_text(payload.champion_pr_markdown + "\n", encoding="utf-8")
        return NatPromotionDraftOutput(
            promotion_review_id=review_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write promotion draft artifacts supplied by NAT.",
        input_schema=NatPromotionDraftInput,
    )


@register_function(config_type=WriteNatTraceConfig)
async def register_write_nat_trace(
    _config: WriteNatTraceConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatTraceWriteInput) -> NatTraceWriteOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        trace = NatTraceRecord.model_validate(payload.trace_record)
        store.append_jsonl("nat/traces/runtime.jsonl", trace)
        return NatTraceWriteOutput(
            trace_id=trace.trace_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status=trace.redaction_status,
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write a schema-valid NatTraceRecord supplied by NAT.",
        input_schema=NatTraceWriteInput,
    )
