"""Deep Agents workflow executor for discovery orchestration."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .agent_runtime import AgentWorkflowExecutionResult
from .candidate_workspace_contract import (
    CANDIDATE_METADATA_PATH,
    CANDIDATE_MODULE_PATH,
    CANDIDATE_NOTES_PATH,
)
from .credentials import (
    DEFAULT_MODEL_CREDENTIAL_ENV_FILE,
    model_credential_env_names_from_workflow,
    scoped_model_credentials_from_env_file,
)
from .deep_agents_backends import (
    backend_routes_hash,
    build_candidate_virtual_workspace_backend,
    load_deep_agents_backends_config,
)
from .deep_agents_graphs import (
    build_chat_model_from_profile,
    build_deep_agent_graph,
    load_deep_agents_workflow_config,
)
from .deep_agents_permissions import (
    assert_candidate_implementation_profile_isolated,
    compile_permission_profile,
    load_deep_agents_permissions_config,
    permission_profile_hash,
)
from .deep_agents_tools import (
    DeepAgentsToolContext,
    create_agent_trace_record,
    read_redacted_artifacts,
    validate_deep_agents_tool_declaration,
    write_deep_agents_analysis_report,
    write_deep_agents_idea_records,
    write_deep_agents_prompt_artifact,
    write_deep_agents_selector_decision,
    write_deep_agents_task_packet,
    write_workflow_artifact,
)
from .models import AgentTraceRecord
from .seed_visibility import find_seed_id_leaks


class DeepAgentsWorkflowExecutionError(RuntimeError):
    """Raised when a Deep Agents workflow fails validation or execution."""

    def __init__(
        self,
        message: str,
        *,
        classification_impact: str = "blocked_artifact_contract",
        category: str = "artifact_contract",
    ) -> None:
        self.classification_impact = classification_impact
        self.category = category
        super().__init__(message)


@dataclass(frozen=True)
class DeepAgentsCandidateRunRequest:
    """Inputs for one isolated Deep Agents candidate-coding attempt."""

    workflow_config_path: Path
    virtual_input_files: Mapping[str, str]
    user_message: str
    hidden_seed_ids: list[int]
    timeout_sec: int
    max_file_bytes: int


@dataclass(frozen=True)
class DeepAgentsCandidateRunResult:
    """Virtual outputs and runtime metadata from candidate coding."""

    output_files: Mapping[str, str]
    session_events: tuple[Mapping[str, Any], ...] = ()
    graph_id: str = "discovery_deep_agents_implement_candidate"
    thread_id: str | None = None
    run_id: str | None = None
    backend_routes_hash: str = ""
    permission_profile_hash: str = ""
    response_hash: str = ""
    timeout_exceeded: bool = False
    tool_calls: tuple[str, ...] = field(default_factory=tuple)
    symlink_paths: tuple[str, ...] = field(default_factory=tuple)


class DeepAgentsCandidateRunner(Protocol):
    """Protocol for real or fixture Deep Agents candidate coding."""

    def run(self, request: DeepAgentsCandidateRunRequest) -> DeepAgentsCandidateRunResult:
        """Run candidate coding and return virtual workspace files."""
        ...


class DeepAgentsGraphCandidateRunner:
    """Run candidate coding through ``create_deep_agent`` with filesystem tools only."""

    def run(self, request: DeepAgentsCandidateRunRequest) -> DeepAgentsCandidateRunResult:
        from deepagents import create_deep_agent

        workflow = load_deep_agents_workflow_config(request.workflow_config_path)
        _validate_candidate_workflow_runtime(workflow)
        permissions_config = load_deep_agents_permissions_config(workflow.permissions_config)
        assert_candidate_implementation_profile_isolated(permissions_config)
        profile = workflow.llms["candidate_implementation_agent"]
        model = build_chat_model_from_profile(profile)
        _register_candidate_harness_profile(profile.model_name)
        permissions = compile_permission_profile(
            permissions_config,
            "candidate_implementation_agent",
        )
        backend, backend_config = build_candidate_virtual_workspace_backend(
            hidden_seed_ids=request.hidden_seed_ids,
            max_bytes=request.max_file_bytes,
        )
        state_files = _deep_agents_state_files(request.virtual_input_files)
        graph_id = workflow.workflow.graph_id
        graph = create_deep_agent(
            model=model,
            tools=[],
            system_prompt=_candidate_system_prompt(workflow),
            permissions=permissions,
            backend=backend,
            name=graph_id,
        )
        thread_id = f"{graph_id}_{_stable_hash(request.virtual_input_files)[:12]}"
        result = graph.invoke(
            {
                "messages": [{"role": "user", "content": request.user_message}],
                "files": state_files,
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        if not isinstance(result, Mapping):
            raise DeepAgentsWorkflowExecutionError(
                "Deep Agents candidate graph returned a non-mapping result"
            )
        files = _extract_workspace_files(result.get("files"))
        return DeepAgentsCandidateRunResult(
            output_files=files,
            session_events=(
                {
                    "type": "deep_agents_result",
                    "result_keys": sorted(str(key) for key in result),
                    "workspace_output_paths": sorted(files),
                },
            ),
            graph_id=graph_id,
            thread_id=thread_id,
            run_id=_metadata_text(result, "run_id"),
            backend_routes_hash=backend_routes_hash(backend_config),
            permission_profile_hash=permission_profile_hash(
                permissions_config,
                "candidate_implementation_agent",
            ),
            response_hash=_stable_hash(result),
            tool_calls=_tool_names_from_result(result),
        )


class DeepAgentsWorkflowExecutor:
    """Repo-owned Deep Agents executor with local trace persistence."""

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
        workflow_path = Path(workflow_config_path)
        workflow = load_deep_agents_workflow_config(workflow_path)
        permissions = load_deep_agents_permissions_config(workflow.permissions_config)
        backends = load_deep_agents_backends_config(workflow.backends_config)
        routes_hash = backend_routes_hash(backends)
        context = DeepAgentsToolContext(
            run_dir=run_dir,
            known_artifact_ids=frozenset(
                {
                    *input_artifact_ids,
                    *workflow.input_artifacts,
                    *[
                        artifact_id
                        for step in workflow.workflow.steps
                        for artifact_id in [*step.input_artifacts, *step.output_artifacts]
                    ],
                }
            ),
            allowed_output_artifact_ids=frozenset(
                {
                    *output_artifact_ids,
                    *workflow.output_artifacts,
                    *[
                        artifact_id
                        for step in workflow.workflow.steps
                        for artifact_id in step.output_artifacts
                    ],
                }
            ),
            hidden_seed_ids=tuple(hidden_seed_ids or ()),
            workflow_config_path=workflow_path.as_posix(),
            backend_routes_hash=routes_hash,
            permissions=tuple(sorted(_workflow_permissions(workflow.tools))),
        )
        _validate_workflow_declarations(workflow, permissions)
        run_dir.mkdir(parents=True, exist_ok=True)
        traces: list[AgentTraceRecord]
        if workflow_input and workflow_input.get("fixture_tool_calls") is not None:
            traces = self._run_fixture_workflow(
                workflow_path=workflow_path,
                run_dir=run_dir,
                workflow=workflow,
                context=context,
                proposed_command_or_task=proposed_command_or_task,
                fixture_tool_calls=workflow_input["fixture_tool_calls"],
                workflow_input=workflow_input,
            )
        else:
            try:
                traces = self._run_model_workflow(
                    workflow_path=workflow_path,
                    run_dir=run_dir,
                    workflow=workflow,
                    permissions=permissions,
                    backends=backends,
                    context=context,
                    input_artifact_ids=input_artifact_ids,
                    output_artifact_ids=output_artifact_ids,
                    proposed_command_or_task=proposed_command_or_task,
                    hidden_seed_ids=hidden_seed_ids or [],
                    workflow_input=workflow_input or {},
                )
            except DeepAgentsWorkflowExecutionError:
                raise
            except Exception as exc:
                raise _classified_deep_agents_execution_error(exc) from exc
        _validate_deep_agents_result(
            workflow,
            traces,
            run_dir=run_dir,
            output_artifact_ids=output_artifact_ids,
            hidden_seed_ids=hidden_seed_ids or [],
        )
        trace_path = _write_trace_log(run_dir, workflow.trace_dir, workflow.name, traces)
        return AgentWorkflowExecutionResult(
            workflow_config_path=workflow_path,
            run_dir=run_dir,
            output_artifact_ids=list(output_artifact_ids),
            traces=traces,
            trace_path=trace_path,
            agent_runtime="deep_agents",
        )

    def _run_fixture_workflow(
        self,
        *,
        workflow_path: Path,
        run_dir: Path,
        workflow,
        context: DeepAgentsToolContext,
        proposed_command_or_task: str,
        fixture_tool_calls: list[Mapping[str, Any]],
        workflow_input: Mapping[str, Any],
    ) -> list[AgentTraceRecord]:
        traces: list[AgentTraceRecord] = []
        for index, call in enumerate(fixture_tool_calls):
            tool_name = str(call.get("tool_name", ""))
            payload = call.get("payload")
            if not isinstance(payload, Mapping):
                raise DeepAgentsWorkflowExecutionError(
                    "fixture tool calls require mapping payloads"
                )
            step = _step_for_tool(workflow, tool_name)
            output_ids = _execute_fixture_tool(tool_name, payload, context)
            llm_key = step.llm or workflow.supervisor.llm
            profile = workflow.llms[llm_key]
            trace = create_agent_trace_record(
                trace_id=f"deep_agents_trace_{index:04d}_{_stable_hash(call)[:12]}",
                agent_role=step.agent_role,
                model_profile=llm_key,
                model_name=profile.model_name,
                endpoint_class=profile.endpoint_class,
                workflow_config_path=workflow_path.as_posix(),
                graph_id=workflow.workflow.graph_id,
                thread_id=str(call.get("thread_id")) if call.get("thread_id") else None,
                run_id=str(call.get("run_id")) if call.get("run_id") else None,
                tool_name=tool_name,
                input_artifact_ids=[artifact.artifact_id for artifact in _input_artifacts(payload)],
                output_artifact_ids=output_ids,
                permissions=_permissions_for_tool(workflow, tool_name),
                backend_routes_hash=context.backend_routes_hash,
                status="succeeded",
                prompt_hash=_stable_hash({"task": proposed_command_or_task, "tool": tool_name}),
                response_hash=_stable_hash({"fixture_output_ids": output_ids}),
                tool_payload=payload,
                telemetry={
                    "execution_mode": "fixture",
                    "workflow": workflow.name,
                    "backend_routes_hash": context.backend_routes_hash,
                    **_workflow_input_telemetry(workflow_input),
                    **_call_telemetry(call),
                },
            )
            traces.append(trace)
        return traces

    def _run_model_workflow(
        self,
        *,
        workflow_path: Path,
        run_dir: Path,
        workflow,
        permissions,
        backends,
        context: DeepAgentsToolContext,
        input_artifact_ids: list[str],
        output_artifact_ids: list[str],
        proposed_command_or_task: str,
        hidden_seed_ids: list[int],
        workflow_input: Mapping[str, Any],
    ) -> list[AgentTraceRecord]:
        credential_names = model_credential_env_names_from_workflow(workflow)
        with scoped_model_credentials_from_env_file(
            credential_names,
            env_file=DEFAULT_MODEL_CREDENTIAL_ENV_FILE,
        ):
            user_message = _model_workflow_user_message(
                workflow,
                run_dir=run_dir,
                input_artifact_ids=input_artifact_ids,
                output_artifact_ids=output_artifact_ids,
                proposed_command_or_task=proposed_command_or_task,
                workflow_input=workflow_input,
            )
            graph = build_deep_agent_graph(
                workflow=workflow,
                permissions=permissions,
                backends=backends,
                tool_context=context,
                run_dir=run_dir,
                hidden_seed_ids=hidden_seed_ids,
            )
            result = graph.invoke({"messages": [{"role": "user", "content": user_message}]})
        if not isinstance(result, Mapping):
            raise DeepAgentsWorkflowExecutionError(
                "Deep Agents graph returned a non-mapping result"
            )
        materialized_traces = _materialize_model_workflow_outputs(
            workflow_path=workflow_path,
            run_dir=run_dir,
            workflow=workflow,
            context=context,
            proposed_command_or_task=proposed_command_or_task,
            input_artifact_ids=input_artifact_ids,
            output_artifact_ids=output_artifact_ids,
            workflow_input=workflow_input,
            model_result=result,
        )
        profile_key = workflow.supervisor.llm
        profile = workflow.llms[profile_key]
        trace = create_agent_trace_record(
            trace_id=f"deep_agents_trace_model_{_stable_hash(result)[:12]}",
            agent_role=workflow.supervisor.role,
            model_profile=profile_key,
            model_name=profile.model_name,
            endpoint_class=profile.endpoint_class,
            workflow_config_path=workflow_path.as_posix(),
            graph_id=workflow.workflow.graph_id,
            thread_id=_metadata_text(result, "thread_id"),
            run_id=_metadata_text(result, "run_id"),
            tool_name="create_deep_agent",
            input_artifact_ids=list(input_artifact_ids),
            output_artifact_ids=_materialized_output_artifact_ids(
                run_dir,
                output_artifact_ids=output_artifact_ids,
            ),
            permissions=list(context.permissions),
            backend_routes_hash=context.backend_routes_hash,
            status="succeeded",
            prompt_hash=_stable_hash({"task": proposed_command_or_task}),
            response_hash=_stable_hash(result),
            tool_payload={"result_keys": sorted(str(key) for key in result)},
            telemetry={
                "execution_mode": "model",
                "workflow": workflow.name,
                "backend_routes_hash": context.backend_routes_hash,
                **_workflow_input_telemetry(workflow_input),
            },
        )
        return [trace, *materialized_traces]


def _validate_workflow_declarations(workflow, permissions) -> None:
    for name, config in workflow.tools.items():
        validate_deep_agents_tool_declaration(name, config)
    if workflow.supervisor is not None:
        compile_permission_profile(permissions, workflow.supervisor.permission_profile)
    for subagent in workflow.subagents:
        compile_permission_profile(permissions, subagent.permission_profile)


def _execute_fixture_tool(
    tool_name: str,
    payload: Mapping[str, Any],
    context: DeepAgentsToolContext,
) -> list[str]:
    if tool_name == "read_redacted_artifacts":
        output = read_redacted_artifacts(payload, context=context)
        return list(output.output_artifact_ids)
    if tool_name == "write_idea_record":
        output = write_deep_agents_idea_records(payload, context=context)
        return list(output.output_artifact_ids)
    if tool_name == "write_analysis_report":
        output = write_deep_agents_analysis_report(payload, context=context)
        return list(output.output_artifact_ids)
    if tool_name == "select_hypotheses":
        output = write_deep_agents_selector_decision(payload, context=context)
        return list(output.output_artifact_ids)
    if tool_name == "write_prompt_artifact":
        output = write_deep_agents_prompt_artifact(payload, context=context)
        return list(output.output_artifact_ids)
    if tool_name == "write_task_packet":
        output = write_deep_agents_task_packet(payload, context=context)
        return list(output.output_artifact_ids)
    if tool_name == "write_agent_trace":
        raise DeepAgentsWorkflowExecutionError(
            "fixture workflows write traces through the executor"
        )
    output = write_workflow_artifact(payload, context=context, tool_name=tool_name)
    return list(output.output_artifact_ids)


def _materialize_model_workflow_outputs(
    *,
    workflow_path: Path,
    run_dir: Path,
    workflow,
    context: DeepAgentsToolContext,
    proposed_command_or_task: str,
    input_artifact_ids: list[str],
    output_artifact_ids: list[str],
    workflow_input: Mapping[str, Any],
    model_result: Mapping[str, Any],
) -> list[AgentTraceRecord]:
    if workflow.purpose == "analyze":
        return _materialize_model_analyze_outputs(
            workflow_path=workflow_path,
            run_dir=run_dir,
            workflow=workflow,
            context=context,
            proposed_command_or_task=proposed_command_or_task,
            input_artifact_ids=input_artifact_ids,
            output_artifact_ids=output_artifact_ids,
            workflow_input=workflow_input,
            model_result=model_result,
        )
    if workflow.purpose != "plan_candidates":
        return []
    artifact_refs = _model_input_artifact_refs(
        run_dir,
        input_artifact_ids=input_artifact_ids,
        workflow_input_artifacts=workflow.input_artifacts,
    )
    context_ref = _plan_context_artifact_ref(artifact_refs, workflow_input)
    common_payload = {
        "input_artifacts": [context_ref],
        "hidden_seed_ids_redacted": True,
        "discovery_config_path": _required_workflow_text(
            workflow_input,
            "discovery_config_path",
        ),
        "context_pack_artifact_id": _required_workflow_text(
            workflow_input,
            "context_pack_artifact_id",
        ),
        "context_pack_hash": _required_workflow_text(workflow_input, "context_pack_hash"),
    }
    candidate_budget = _workflow_positive_int(
        workflow_input,
        "candidate_budget",
    )
    materialization_count = (
        _workflow_positive_int(workflow_input, "task_packet_materialization_count")
        if "task_packet_materialization_count" in workflow_input
        else candidate_budget
    )
    base_preference_tags = _workflow_text_list(workflow_input.get("user_preference_tags"))
    tool_calls: list[tuple[str, dict[str, Any]]] = [
        (
            "read_redacted_artifacts",
            {
                "input_artifacts": [context_ref],
                "output_artifact_ids": ["redacted_artifact_summary"],
                "hidden_seed_ids_redacted": True,
                "preview_bytes": 4096,
            },
        ),
    ]
    for slot_index in range(materialization_count):
        materialization_key = _task_packet_materialization_key(
            slot_index,
            materialization_count,
        )
        slot_preference_tags = list(base_preference_tags)
        if materialization_count > 1:
            slot_preference_tags.append(materialization_key)
        tool_calls.extend(
            [
                (
                    "select_hypotheses",
                    {
                        **common_payload,
                        "output_artifact_ids": ["selector/latest"],
                        "idea_ids": _workflow_text_list(workflow_input.get("idea_ids")),
                        "idea_budget": _workflow_positive_int(workflow_input, "idea_budget"),
                        "candidate_budget": candidate_budget,
                        "combine": bool(workflow_input.get("combine", True)),
                        "interactive": bool(workflow_input.get("interactive", False)),
                        "user_preference_tags": slot_preference_tags,
                    },
                ),
                (
                    "write_prompt_artifact",
                    {
                        **common_payload,
                        "output_artifact_ids": ["prompts/latest"],
                        "baseline_pack": _optional_workflow_text(
                            workflow_input.get("baseline_pack")
                        ),
                    },
                ),
                (
                    "write_task_packet",
                    {
                        **common_payload,
                        "output_artifact_ids": ["task_packets/latest"],
                        "baseline_pack": _optional_workflow_text(
                            workflow_input.get("baseline_pack")
                        ),
                        **(
                            {"materialization_key": materialization_key}
                            if materialization_count > 1
                            else {}
                        ),
                    },
                ),
            ]
        )
    traces: list[AgentTraceRecord] = []
    for index, (tool_name, payload) in enumerate(tool_calls):
        step = _step_for_tool(workflow, tool_name)
        output_ids = _execute_fixture_tool(tool_name, payload, context)
        llm_key = step.llm or workflow.supervisor.llm
        profile = workflow.llms[llm_key]
        traces.append(
            create_agent_trace_record(
                trace_id=(
                    f"deep_agents_trace_model_materialized_{index:04d}_"
                    f"{_stable_hash({'tool': tool_name, 'payload': payload})[:12]}"
                ),
                agent_role=step.agent_role,
                model_profile=llm_key,
                model_name=profile.model_name,
                endpoint_class=profile.endpoint_class,
                workflow_config_path=workflow_path.as_posix(),
                graph_id=workflow.workflow.graph_id,
                thread_id=None,
                run_id=None,
                tool_name=tool_name,
                input_artifact_ids=[artifact.artifact_id for artifact in _input_artifacts(payload)],
                output_artifact_ids=output_ids,
                permissions=_permissions_for_tool(workflow, tool_name),
                backend_routes_hash=context.backend_routes_hash,
                status="succeeded",
                prompt_hash=_stable_hash({"task": proposed_command_or_task, "tool": tool_name}),
                response_hash=_stable_hash({"model_materialized_output_ids": output_ids}),
                tool_payload=payload,
                telemetry={
                    "execution_mode": "model_materialized",
                    "workflow": workflow.name,
                    "backend_routes_hash": context.backend_routes_hash,
                    **_workflow_input_telemetry(workflow_input),
                },
            )
        )
    return traces


def _materialize_model_analyze_outputs(
    *,
    workflow_path: Path,
    run_dir: Path,
    workflow,
    context: DeepAgentsToolContext,
    proposed_command_or_task: str,
    input_artifact_ids: list[str],
    output_artifact_ids: list[str],
    workflow_input: Mapping[str, Any],
    model_result: Mapping[str, Any],
) -> list[AgentTraceRecord]:
    artifact_refs = _model_input_artifact_refs(
        run_dir,
        input_artifact_ids=input_artifact_ids,
        workflow_input_artifacts=workflow.input_artifacts,
    )
    evidence_ref = _analysis_evidence_artifact_ref(artifact_refs)
    candidate_id = _single_analysis_candidate_id(workflow_input)
    analysis_report = _model_analysis_report_payload(model_result, candidate_id=candidate_id)
    if analysis_report is None:
        analysis_text = _model_analysis_response_text(model_result)
        analysis_report = {
            "candidate_id": candidate_id,
            "prose_summary": analysis_text,
            "mechanism_interpretation": analysis_text,
            "risk_wording": [],
        }
    read_payload = {
        "input_artifacts": [evidence_ref],
        "output_artifact_ids": ["redacted_artifact_summary"],
        "hidden_seed_ids_redacted": True,
        "preview_bytes": 4096,
    }
    write_payload = {
        "input_artifacts": [evidence_ref],
        "output_artifact_ids": [
            artifact_id for artifact_id in output_artifact_ids if artifact_id != "agent_trace"
        ],
        "hidden_seed_ids_redacted": True,
        "analysis_report": analysis_report,
    }
    tool_calls = [
        ("read_redacted_artifacts", read_payload),
        ("write_analysis_report", write_payload),
    ]
    traces: list[AgentTraceRecord] = []
    for index, (tool_name, payload) in enumerate(tool_calls):
        step = _step_for_tool(workflow, tool_name)
        output_ids = _execute_fixture_tool(tool_name, payload, context)
        llm_key = step.llm or workflow.supervisor.llm
        profile = workflow.llms[llm_key]
        traces.append(
            create_agent_trace_record(
                trace_id=(
                    f"deep_agents_trace_model_materialized_{index:04d}_"
                    f"{_stable_hash({'tool': tool_name, 'payload': payload})[:12]}"
                ),
                agent_role=step.agent_role,
                model_profile=llm_key,
                model_name=profile.model_name,
                endpoint_class=profile.endpoint_class,
                workflow_config_path=workflow_path.as_posix(),
                graph_id=workflow.workflow.graph_id,
                thread_id=_metadata_text(model_result, "thread_id"),
                run_id=_metadata_text(model_result, "run_id"),
                tool_name=tool_name,
                input_artifact_ids=[artifact.artifact_id for artifact in _input_artifacts(payload)],
                output_artifact_ids=output_ids,
                permissions=_permissions_for_tool(workflow, tool_name),
                backend_routes_hash=context.backend_routes_hash,
                status="succeeded",
                prompt_hash=_stable_hash({"task": proposed_command_or_task, "tool": tool_name}),
                response_hash=_stable_hash(
                    {
                        "model_materialized_output_ids": output_ids,
                        "model_response_hash": _stable_hash(model_result),
                    }
                ),
                tool_payload=payload,
                telemetry={
                    "execution_mode": "model_materialized",
                    "workflow": workflow.name,
                    "backend_routes_hash": context.backend_routes_hash,
                    **_workflow_input_telemetry(workflow_input),
                },
            )
        )
    return traces


def _analysis_evidence_artifact_ref(
    artifact_refs: list[dict[str, Any]],
) -> dict[str, Any]:
    for ref in artifact_refs:
        artifact_id = str(ref.get("artifact_id") or "")
        path = str(ref.get("path") or artifact_id)
        if ref.get("artifact_kind") == "analysis_evidence_pack" or Path(path).name == (
            "analysis_evidence_pack.json"
        ):
            return ref
    raise DeepAgentsWorkflowExecutionError(
        "Deep Agents analyze workflow missing analysis evidence artifact ref"
    )


def _single_analysis_candidate_id(workflow_input: Mapping[str, Any]) -> str:
    candidate_ids = workflow_input.get("candidate_ids")
    if (
        not isinstance(candidate_ids, list)
        or len(candidate_ids) != 1
        or not isinstance(candidate_ids[0], str)
        or not candidate_ids[0].strip()
    ):
        raise DeepAgentsWorkflowExecutionError(
            "Deep Agents analyze workflow requires exactly one workflow_input.candidate_ids item"
        )
    return candidate_ids[0]


def _model_analysis_response_text(model_result: Mapping[str, Any]) -> str:
    messages = model_result.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            role = _message_role(message)
            if role in {"human", "user", "system", "tool"}:
                continue
            text = _content_text(_message_content(message))
            if text:
                return text
        task_text = _model_analysis_task_response_text(model_result)
        if task_text:
            return task_text
    for key in ("content", "output", "response", "text"):
        text = _content_text(model_result.get(key))
        if text:
            return text
    raise DeepAgentsWorkflowExecutionError(
        "Deep Agents analyze workflow returned no model prose to materialize"
    )


def _model_analysis_report_payload(
    model_result: Mapping[str, Any],
    *,
    candidate_id: str,
) -> dict[str, Any] | None:
    for call in reversed(_model_tool_calls(model_result)):
        if _tool_call_name(call) != "write_analysis_report":
            continue
        args = _tool_call_args(call, tool_name="write_analysis_report")
        report = args.get("analysis_report")
        if not isinstance(report, Mapping):
            raise DeepAgentsWorkflowExecutionError(
                "Deep Agents analyze write_analysis_report tool call omitted analysis_report"
            )
        payload = dict(report)
        if payload.get("candidate_id") != candidate_id:
            raise DeepAgentsWorkflowExecutionError(
                "Deep Agents analyze tool call referenced a different candidate"
            )
        return payload
    task_payload = _model_analysis_task_report_payload(
        model_result,
        candidate_id=candidate_id,
    )
    if task_payload is not None:
        return task_payload
    return None


def _model_analysis_task_report_payload(
    model_result: Mapping[str, Any],
    *,
    candidate_id: str,
) -> dict[str, Any] | None:
    for text in _model_analysis_task_response_texts(model_result):
        payload = _analysis_report_payload_from_text(text, candidate_id=candidate_id)
        if payload is not None:
            return payload
    return None


def _analysis_report_payload_from_text(
    text: str,
    *,
    candidate_id: str,
) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, Mapping):
        return None
    report = parsed.get("analysis_report")
    if report is None and {
        "candidate_id",
        "prose_summary",
        "mechanism_interpretation",
    } <= set(parsed):
        report = parsed
    if not isinstance(report, Mapping):
        return None
    payload = dict(report)
    if payload.get("candidate_id") != candidate_id:
        raise DeepAgentsWorkflowExecutionError(
            "Deep Agents analyze task result referenced a different candidate"
        )
    return payload


def _model_analysis_task_response_text(model_result: Mapping[str, Any]) -> str | None:
    return next(iter(_model_analysis_task_response_texts(model_result)), None)


def _model_analysis_task_response_texts(model_result: Mapping[str, Any]) -> list[str]:
    messages = model_result.get("messages")
    if not isinstance(messages, list):
        return []
    task_call_ids = _analysis_agent_task_tool_call_ids(model_result)
    if not task_call_ids:
        return []
    texts: list[str] = []
    for message in reversed(messages):
        if _message_role(message) != "tool":
            continue
        tool_call_id = _message_tool_call_id(message)
        if tool_call_id not in task_call_ids:
            continue
        text = _content_text(_message_content(message))
        if text:
            texts.append(text)
    return texts


def _analysis_agent_task_tool_call_ids(model_result: Mapping[str, Any]) -> set[str]:
    call_ids: set[str] = set()
    for call in _model_tool_calls(model_result):
        if _tool_call_name(call) != "task":
            continue
        args = _tool_call_args(call, tool_name="task")
        if args.get("subagent_type") != "analysis_agent":
            continue
        call_id = _tool_call_id(call)
        if call_id is not None:
            call_ids.add(call_id)
    return call_ids


def _model_tool_calls(model_result: Mapping[str, Any]) -> list[Any]:
    messages = model_result.get("messages")
    if not isinstance(messages, list):
        return []
    calls: list[Any] = []
    for message in messages:
        calls.extend(_message_tool_calls(message))
    return calls


def _message_tool_calls(message: Any) -> list[Any]:
    tool_calls = getattr(message, "tool_calls", None)
    if not tool_calls and isinstance(message, Mapping):
        tool_calls = message.get("tool_calls")
    if not tool_calls:
        additional_kwargs = (
            message.get("additional_kwargs")
            if isinstance(message, Mapping)
            else getattr(message, "additional_kwargs", None)
        )
        if isinstance(additional_kwargs, Mapping):
            tool_calls = additional_kwargs.get("tool_calls")
    return list(tool_calls) if isinstance(tool_calls, list) else []


def _tool_call_name(call: Any) -> str | None:
    if not isinstance(call, Mapping):
        return str(getattr(call, "name", "") or "") or None
    name = call.get("name")
    if isinstance(name, str) and name.strip():
        return name
    function = call.get("function")
    if isinstance(function, Mapping):
        function_name = function.get("name")
        if isinstance(function_name, str) and function_name.strip():
            return function_name
    return None


def _tool_call_id(call: Any) -> str | None:
    raw_id = call.get("id") if isinstance(call, Mapping) else getattr(call, "id", None)
    if isinstance(raw_id, str) and raw_id.strip():
        return raw_id
    return None


def _tool_call_args(call: Any, *, tool_name: str) -> Mapping[str, Any]:
    raw_args: Any
    if isinstance(call, Mapping):
        function = call.get("function")
        raw_args = call.get("args")
        if raw_args is None:
            raw_args = call.get("arguments")
        if raw_args is None and isinstance(function, Mapping):
            raw_args = function.get("arguments")
    else:
        raw_args = getattr(call, "args", None)
    if isinstance(raw_args, Mapping):
        return raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            raise DeepAgentsWorkflowExecutionError(
                f"Deep Agents {tool_name} tool call arguments were not valid JSON"
            ) from exc
        if isinstance(parsed, Mapping):
            return parsed
    raise DeepAgentsWorkflowExecutionError(
        f"Deep Agents {tool_name} tool call arguments were not a mapping"
    )


def _message_role(message: Any) -> str:
    if isinstance(message, Mapping):
        return str(message.get("role") or message.get("type") or "").lower()
    return str(getattr(message, "role", None) or getattr(message, "type", "")).lower()


def _message_content(message: Any) -> Any:
    if isinstance(message, Mapping):
        return message.get("content")
    return getattr(message, "content", None)


def _message_tool_call_id(message: Any) -> str | None:
    raw_id = (
        message.get("tool_call_id")
        if isinstance(message, Mapping)
        else getattr(message, "tool_call_id", None)
    )
    if isinstance(raw_id, str) and raw_id.strip():
        return raw_id
    return None


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, Mapping):
        for key in ("text", "content", "output"):
            text = _content_text(content.get(key))
            if text:
                return text
        return ""
    if isinstance(content, list):
        parts = [_content_text(item) for item in content]
        return "\n".join(part for part in parts if part).strip()
    return ""


def _plan_context_artifact_ref(
    artifact_refs: list[dict[str, Any]],
    workflow_input: Mapping[str, Any],
) -> dict[str, Any]:
    expected_id = _required_workflow_text(workflow_input, "context_pack_artifact_id")
    for ref in artifact_refs:
        if ref.get("artifact_id") == expected_id:
            return ref
    raise DeepAgentsWorkflowExecutionError(
        f"Deep Agents plan workflow missing context pack artifact ref: {expected_id}"
    )


def _required_workflow_text(workflow_input: Mapping[str, Any], key: str) -> str:
    value = workflow_input.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DeepAgentsWorkflowExecutionError(
            f"Deep Agents plan workflow missing workflow_input.{key}"
        )
    return value


def _optional_workflow_text(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise DeepAgentsWorkflowExecutionError(
            "Deep Agents plan workflow optional path inputs must be strings"
        )
    return value


def _task_packet_materialization_key(slot_index: int, materialization_count: int) -> str:
    return f"task_packet_materialization_{slot_index + 1:04d}_of_{materialization_count:04d}"


def _workflow_text_list(value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise DeepAgentsWorkflowExecutionError(
            "Deep Agents plan workflow list inputs must contain only strings"
        )
    return list(value)


def _workflow_positive_int(workflow_input: Mapping[str, Any], key: str) -> int:
    value = workflow_input.get(key)
    if not isinstance(value, int) or value <= 0:
        raise DeepAgentsWorkflowExecutionError(
            f"Deep Agents plan workflow_input.{key} must be a positive integer"
        )
    return value


def _input_artifacts(payload: Mapping[str, Any]):
    from .deep_agents_tools import DeepAgentsArtifactRef

    return [
        DeepAgentsArtifactRef.model_validate(item)
        for item in payload.get("input_artifacts", [])
        if isinstance(item, Mapping)
    ]


def _step_for_tool(workflow, tool_name: str):
    for step in workflow.workflow.steps:
        if step.tool == tool_name:
            return step
    raise DeepAgentsWorkflowExecutionError(f"workflow has no step for tool: {tool_name}")


def _permissions_for_tool(workflow, tool_name: str) -> list[str]:
    return list(workflow.tools[tool_name].permissions)


def _workflow_permissions(tool_configs) -> set[str]:
    permissions: set[str] = set()
    for config in tool_configs.values():
        permissions.update(config.permissions)
    return permissions


def _model_workflow_user_message(
    workflow,
    *,
    run_dir: Path,
    input_artifact_ids: list[str],
    output_artifact_ids: list[str],
    proposed_command_or_task: str,
    workflow_input: Mapping[str, Any],
) -> str:
    artifact_refs = _model_input_artifact_refs(
        run_dir,
        input_artifact_ids=input_artifact_ids,
        workflow_input_artifacts=workflow.input_artifacts,
    )
    packet = {
        "command": proposed_command_or_task,
        "workflow_name": workflow.name,
        "purpose": workflow.purpose,
        "graph_id": workflow.workflow.graph_id,
        "fail_closed": workflow.fail_closed,
        "required_steps": [
            {
                "name": step.name,
                "agent_role": step.agent_role,
                "tool": step.tool,
                "input_artifact_kinds": list(step.input_artifacts),
                "output_artifact_kinds": list(step.output_artifacts),
            }
            for step in workflow.workflow.steps
        ],
        "input_artifacts": artifact_refs,
        "required_output_artifact_ids": list(output_artifact_ids),
        "workflow_input": _prompt_visible_workflow_input(workflow_input),
    }
    guidance = [
        "Execute this inventory-lab Deep Agents workflow through the declared typed tools.",
        "Follow required_steps in order. Do not answer with prose instead of tool calls.",
        "The required_steps artifact kind lists are contract labels, not tool payload IDs.",
        "Use only the provided input_artifacts as tool input_artifacts.",
        "Set hidden_seed_ids_redacted to true on every tool call.",
        "Do not request shell, MCP, web, repo source, docs, tests, .env files, "
        "hidden seeds, or raw archives.",
        "After all required output artifacts are materialized, return a concise status.",
    ]
    if any(step.tool == "read_redacted_artifacts" for step in workflow.workflow.steps):
        guidance.append(
            "For every read_redacted_artifacts call, set output_artifact_ids exactly "
            "to ['redacted_artifact_summary']."
        )
    if workflow.purpose == "suggest":
        guidance.extend(
            [
                "For the suggest workflow, first call read_redacted_artifacts "
                "with all input_artifacts and output_artifact_ids "
                "['redacted_artifact_summary'].",
                "Then call write_idea_record once with output_artifact_ids "
                "['ideas/index.jsonl'] and exactly workflow_input.idea_budget "
                "idea_records.",
                "Each idea_record must describe a candidate-local inventory-control "
                "policy idea limited to candidate policy/config choices.",
                "Use preservation wording for authority boundaries: preserve "
                "simulator, evaluator, baseline, graph/config, reward, cost, KPI, "
                "rollout, source, and seed semantics.",
            ]
        )
    if workflow.purpose == "plan_candidates":
        guidance.extend(
            [
                "For the plan_candidates workflow, materialize exactly "
                "workflow_input.task_packet_materialization_count task packets when "
                "that field is present; otherwise materialize workflow_input.candidate_budget "
                "task packets.",
                "Each task packet must be written through write_task_packet with a distinct "
                "materialization_key when more than one packet is requested.",
                "The candidate_budget value in this workflow is a task-packet "
                "materialization count, not permission to synthesize runner candidates.",
            ]
        )
    return "\n".join(
        [
            *guidance,
            "Workflow execution packet:",
            json.dumps(packet, sort_keys=True, indent=2),
        ]
    )


def _model_input_artifact_refs(
    run_dir: Path,
    *,
    input_artifact_ids: list[str],
    workflow_input_artifacts: list[str],
) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    for index, artifact_id in enumerate(input_artifact_ids):
        artifact_text = str(artifact_id).strip()
        if not artifact_text:
            raise DeepAgentsWorkflowExecutionError(
                "Deep Agents input artifact ID must not be empty"
            )
        candidate, relative_path = _resolve_model_input_artifact_path(
            run_dir,
            artifact_text,
        )
        hash_basis = "persisted_bytes"
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        refs.append(
            {
                "artifact_id": artifact_text,
                "artifact_kind": _model_artifact_kind(
                    artifact_text,
                    workflow_input_artifacts=workflow_input_artifacts,
                    index=index,
                ),
                "path": relative_path,
                "hash": digest,
                "hash_basis": hash_basis,
                "candidate_visible": True,
            }
        )
    return refs


def _resolve_model_input_artifact_path(run_dir: Path, artifact_id: str) -> tuple[Path, str]:
    root = run_dir.resolve()
    raw_path = Path(artifact_id)
    candidates = [raw_path] if raw_path.is_absolute() else [run_dir / raw_path, raw_path]
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if not candidate.exists():
            continue
        if not candidate.is_file():
            raise DeepAgentsWorkflowExecutionError(
                f"Deep Agents input artifact must be a file: {artifact_id}"
            )
        resolved = candidate.resolve()
        try:
            relative_path = resolved.relative_to(root).as_posix()
        except ValueError as exc:
            raise DeepAgentsWorkflowExecutionError(
                f"Deep Agents input artifact must be an existing run-relative file: {artifact_id}"
            ) from exc
        return resolved, relative_path
    raise DeepAgentsWorkflowExecutionError(
        f"Deep Agents input artifact must be an existing run-relative file: {artifact_id}"
    )


def _model_artifact_kind(
    artifact_id: str,
    *,
    workflow_input_artifacts: list[str],
    index: int,
) -> str:
    lowered = artifact_id.lower()
    if "baseline_evidence_pack" in lowered:
        return "baseline_evidence_pack"
    if "analysis_evidence_pack" in lowered:
        return "analysis_evidence_pack"
    if "context_pack" in lowered:
        return "context_pack"
    if "resolved_discovery_config" in lowered or lowered.endswith((".yaml", ".yml")):
        return "discovery_config"
    if "promotion_state" in lowered:
        return "promotion_state"
    if index < len(workflow_input_artifacts):
        return str(workflow_input_artifacts[index])
    return "workflow_artifact"


def _prompt_visible_workflow_input(workflow_input: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(dict(workflow_input), sort_keys=True, default=str))


def _write_trace_log(
    run_dir: Path,
    trace_dir: Path,
    workflow_name: str,
    traces: list[AgentTraceRecord],
) -> Path:
    target_dir = run_dir / trace_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    trace_path = target_dir / f"{workflow_name}.jsonl"
    with trace_path.open("a", encoding="utf-8") as handle:
        for trace in traces:
            handle.write(trace.model_dump_json() + "\n")
    return trace_path


def _validate_deep_agents_result(
    workflow,
    traces: list[AgentTraceRecord],
    *,
    run_dir: Path,
    output_artifact_ids: list[str],
    hidden_seed_ids: list[int],
) -> None:
    if not traces:
        raise DeepAgentsWorkflowExecutionError(
            f"Deep Agents workflow {workflow.name} produced no traces"
        )
    bad_status = [
        trace.trace_id
        for trace in traces
        if trace.status != "succeeded" or trace.redaction_status != "passed"
    ]
    if bad_status:
        raise DeepAgentsWorkflowExecutionError(
            "Deep Agents workflow contains non-succeeded or redaction-failed trace(s): "
            f"{bad_status}"
        )
    unknown_tools = sorted(
        {trace.tool_name for trace in traces if trace.tool_name not in workflow.tools}
    )
    unexpected_tools = [
        tool_name for tool_name in unknown_tools if tool_name != "create_deep_agent"
    ]
    if unexpected_tools:
        raise DeepAgentsWorkflowExecutionError(
            f"Deep Agents trace(s) referenced undeclared tool(s): {unexpected_tools}"
        )
    undeclared_permissions = {
        trace.trace_id: sorted(
            set(trace.permissions) - set(workflow.tools[trace.tool_name].permissions)
        )
        for trace in traces
        if trace.tool_name in workflow.tools
        and sorted(set(trace.permissions) - set(workflow.tools[trace.tool_name].permissions))
    }
    if undeclared_permissions:
        raise DeepAgentsWorkflowExecutionError(
            "Deep Agents trace(s) referenced undeclared permission(s) for tool(s): "
            f"{undeclared_permissions}"
        )
    if not _model_only_trace(traces):
        by_step = {
            (trace.agent_role, trace.tool_name): trace
            for trace in traces
            if trace.status == "succeeded" and trace.redaction_status == "passed"
        }
        missing_steps = [
            f"{step.agent_role}:{step.tool}"
            for step in workflow.workflow.steps
            if (step.agent_role, step.tool) not in by_step
        ]
        if missing_steps:
            raise DeepAgentsWorkflowExecutionError(
                f"Deep Agents workflow skipped required step trace(s): {missing_steps}"
            )
    missing_outputs = [trace.trace_id for trace in traces if not trace.output_artifact_ids]
    if missing_outputs:
        raise DeepAgentsWorkflowExecutionError(
            f"Deep Agents trace(s) omitted output artifact IDs: {missing_outputs}"
        )
    required_trace_outputs = {
        artifact_id
        for artifact_id in output_artifact_ids
        if artifact_id != "agent_trace" and not artifact_id.endswith("/latest")
    }
    produced_trace_outputs = {
        artifact_id for trace in traces for artifact_id in trace.output_artifact_ids
    }
    missing_required_outputs = sorted(required_trace_outputs - produced_trace_outputs)
    if missing_required_outputs:
        raise DeepAgentsWorkflowExecutionError(
            "Deep Agents trace(s) did not declare required output artifact ID(s): "
            f"{missing_required_outputs}"
        )
    _validate_output_artifacts(
        run_dir,
        purpose=workflow.purpose,
        output_artifact_ids=output_artifact_ids,
        hidden_seed_ids=hidden_seed_ids,
    )


def _classified_deep_agents_execution_error(exc: Exception) -> DeepAgentsWorkflowExecutionError:
    message = f"Deep Agents workflow execution failed: {type(exc).__name__}: {exc}"
    category = _deep_agents_exception_category(exc)
    if category in {"deep_agents_runtime", "model_credentials", "model_provider"}:
        return DeepAgentsWorkflowExecutionError(
            message,
            classification_impact="blocked_environment",
            category=category,
        )
    return DeepAgentsWorkflowExecutionError(message)


def _deep_agents_exception_category(exc: Exception) -> str:
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return "deep_agents_runtime"
    text = f"{type(exc).__name__}: {exc}".lower()
    if (
        "required model credential environment variable is unset" in text
        or "credential environment variable" in text
        or "missing model credential" in text
        or "model credential" in text
        or "missing api key" in text
        or "api key is missing" in text
    ):
        return "model_credentials"
    if _is_model_provider_environment_text(text):
        return "model_provider"
    if "deepagents" in text or "deep agents runtime" in text:
        return "deep_agents_runtime"
    return "artifact_contract"


def _is_model_provider_environment_text(text: str) -> bool:
    return any(
        marker in text
        for marker in (
            "timeout",
            "timed out",
            "apitimesouterror",
            "readtimeouterror",
            "connecttimeouterror",
            "connection error",
            "service unavailable",
            "rate limit",
            "too many requests",
        )
    )


def _model_only_trace(traces: list[AgentTraceRecord]) -> bool:
    return len(traces) == 1 and traces[0].tool_name == "create_deep_agent"


def _validate_output_artifacts(
    run_dir: Path,
    *,
    purpose: str,
    output_artifact_ids: list[str],
    hidden_seed_ids: list[int],
) -> None:
    semantic_output_ids = {
        "agent_trace",
        "idea_record",
        "analysis_report",
        "redacted_artifact_summary",
    }
    for artifact_id in output_artifact_ids:
        if artifact_id in semantic_output_ids or artifact_id.endswith("/latest"):
            continue
        path = run_dir / artifact_id
        if not path.exists():
            raise DeepAgentsWorkflowExecutionError(
                f"Deep Agents output artifact is missing: {path}"
            )

    if purpose == "suggest":
        from .ideas import IdeaCatalog

        if not (run_dir / "ideas" / "index.jsonl").exists():
            raise DeepAgentsWorkflowExecutionError(
                "Deep Agents suggest workflow omitted ideas/index.jsonl"
            )
        try:
            selection = IdeaCatalog(run_dir).active_selection(max_items=10_000)
        except ValueError as exc:
            raise DeepAgentsWorkflowExecutionError(str(exc)) from exc
        if not selection.ideas:
            raise DeepAgentsWorkflowExecutionError(
                "Deep Agents suggest workflow wrote no active IdeaRecord artifacts"
            )
        _scan_paths_for_seed_leaks(
            [*(run_dir / "ideas").glob("*.json"), run_dir / "ideas" / "index.jsonl"],
            hidden_seed_ids=hidden_seed_ids,
        )
    elif purpose == "plan_candidates":
        from .artifacts import read_json_artifact
        from .models import CodingTaskPacket, SelectorDecision

        selector_paths = sorted((run_dir / "selector").glob("selector_*.json"))
        task_packet_paths = sorted((run_dir / "task_packets").glob("task_*.json"))
        prompt_metadata_paths = sorted((run_dir / "prompts").glob("prompt_*.json"))
        if not selector_paths:
            raise DeepAgentsWorkflowExecutionError(
                "Deep Agents plan workflow wrote no SelectorDecision"
            )
        if not prompt_metadata_paths:
            raise DeepAgentsWorkflowExecutionError(
                "Deep Agents plan workflow wrote no prompt metadata"
            )
        if not task_packet_paths:
            raise DeepAgentsWorkflowExecutionError(
                "Deep Agents plan workflow wrote no CodingTaskPacket"
            )
        read_json_artifact(
            max(selector_paths, key=lambda path: (path.stat().st_mtime_ns, path.name)),
            SelectorDecision,
        )
        task_packet_path = max(
            task_packet_paths,
            key=lambda path: (path.stat().st_mtime_ns, path.name),
        )
        task_packet = read_json_artifact(task_packet_path, CodingTaskPacket)
        prompt_path = run_dir / "prompts" / f"{task_packet.prompt_id}.md"
        prompt_metadata_path = run_dir / "prompts" / f"{task_packet.prompt_id}.json"
        if not prompt_path.exists() or not prompt_metadata_path.exists():
            raise DeepAgentsWorkflowExecutionError(
                "Deep Agents plan workflow omitted prompt artifacts cited by task packet"
            )
        prompt_metadata = json.loads(prompt_metadata_path.read_text(encoding="utf-8"))
        if prompt_metadata.get("prompt_hash") != task_packet.prompt_hash:
            raise DeepAgentsWorkflowExecutionError(
                "Deep Agents plan workflow prompt hash drifted from task packet"
            )
        context_ref = task_packet.context_pack_ref
        context_hash = context_ref.get("context_pack_hash") if context_ref else None
        context_artifact_id = context_ref.get("context_pack_artifact_id") if context_ref else None
        if not context_hash or not context_artifact_id:
            raise DeepAgentsWorkflowExecutionError(
                "Deep Agents plan workflow omitted context pack hash citation"
            )
        if task_packet.input_artifact_hashes.get(str(context_artifact_id)) != context_hash:
            raise DeepAgentsWorkflowExecutionError(
                "Deep Agents plan workflow context pack hash citation drifted"
            )
        _scan_paths_for_seed_leaks(
            [*selector_paths, prompt_path, prompt_metadata_path, task_packet_path],
            hidden_seed_ids=hidden_seed_ids,
        )
    elif purpose == "analyze":
        from .artifacts import read_json_artifact
        from .models import AnalysisReport
        from .solution_db import load_solution_database

        report_paths = sorted((run_dir / "analysis").glob("*/analysis_report.json"))
        if not report_paths:
            raise DeepAgentsWorkflowExecutionError(
                "Deep Agents analysis workflow wrote no AnalysisReport"
            )
        markdown_paths: list[Path] = []
        for report_path in report_paths:
            read_json_artifact(report_path, AnalysisReport)
            markdown_path = report_path.parent / "report.md"
            if not markdown_path.exists():
                raise DeepAgentsWorkflowExecutionError(
                    f"Deep Agents analysis workflow omitted markdown report: {markdown_path}"
                )
            markdown_paths.append(markdown_path)
        required_paths = [
            run_dir / "analysis_summary.json",
            run_dir / "solution_database.jsonl",
            run_dir / "solution_database_index.json",
        ]
        missing = [path.name for path in required_paths if not path.exists()]
        if missing:
            raise DeepAgentsWorkflowExecutionError(
                f"Deep Agents analysis workflow omitted required artifact(s): {missing}"
            )
        if not load_solution_database(run_dir):
            raise DeepAgentsWorkflowExecutionError(
                "Deep Agents analysis workflow wrote no solution records"
            )
        _scan_paths_for_seed_leaks(
            [*report_paths, *markdown_paths, *required_paths],
            hidden_seed_ids=hidden_seed_ids,
        )


def _scan_paths_for_seed_leaks(paths: list[Path], *, hidden_seed_ids: list[int]) -> None:
    if not hidden_seed_ids:
        return
    for path in paths:
        if not path.exists() or not path.is_file():
            continue
        leaked = find_seed_id_leaks(
            path.read_text(encoding="utf-8", errors="replace"),
            hidden_seed_ids,
        )
        if leaked:
            raise DeepAgentsWorkflowExecutionError(
                f"Deep Agents artifact leaked hidden promotion seed IDs: {path}"
            )


def _materialized_output_artifact_ids(
    run_dir: Path,
    *,
    output_artifact_ids: list[str],
) -> list[str]:
    materialized: list[str] = []
    for artifact_id in output_artifact_ids:
        if artifact_id == "agent_trace":
            continue
        if artifact_id.endswith("/latest"):
            materialized.append(artifact_id)
            continue
        if (run_dir / artifact_id).exists():
            materialized.append(artifact_id)
    return materialized


def _workflow_input_telemetry(workflow_input: Mapping[str, Any]) -> dict[str, Any]:
    telemetry: dict[str, Any] = {}
    analysis_evidence_pack_id = workflow_input.get("analysis_evidence_pack_id")
    analysis_evidence_pack_hash = workflow_input.get("analysis_evidence_pack_hash")
    if isinstance(analysis_evidence_pack_id, str) and isinstance(
        analysis_evidence_pack_hash,
        str,
    ):
        telemetry.update(
            {
                "analysis_evidence_pack_id": analysis_evidence_pack_id,
                "analysis_evidence_pack_hash": analysis_evidence_pack_hash,
                "evidence_pack_hash": analysis_evidence_pack_hash,
                "input_hash": analysis_evidence_pack_hash,
            }
        )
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
    return telemetry


def _call_telemetry(call: Mapping[str, Any]) -> dict[str, Any]:
    telemetry = call.get("telemetry")
    if not isinstance(telemetry, Mapping):
        return {}
    return {str(key): value for key, value in telemetry.items()}


def _stable_hash(payload: Mapping[str, Any]) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _metadata_text(result: Mapping[str, Any], key: str) -> str | None:
    value = result.get(key)
    if value is None:
        return None
    return str(value)


def _register_candidate_harness_profile(model_name: str) -> None:
    """Constrain Deep Agents candidate coding to built-in filesystem tools."""
    from deepagents import (
        GeneralPurposeSubagentProfile,
        HarnessProfile,
        register_harness_profile,
    )

    register_harness_profile(
        f"openai:{model_name}",
        HarnessProfile(
            excluded_tools=frozenset({"execute", "task", "write_todos"}),
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        ),
    )


def _deep_agents_state_files(files: Mapping[str, str]) -> dict[str, Mapping[str, str]]:
    """Convert repo text files to the Deep Agents state backend file shape."""
    from deepagents.backends.utils import create_file_data

    return {path: create_file_data(content) for path, content in files.items()}


def _validate_candidate_workflow_runtime(workflow) -> None:
    if workflow.purpose != "implement_candidate":
        raise DeepAgentsWorkflowExecutionError(
            "Deep Agents candidate harness requires purpose=implement_candidate"
        )
    if "candidate_implementation_agent" not in workflow.llms:
        raise DeepAgentsWorkflowExecutionError(
            "Deep Agents candidate harness requires candidate_implementation_agent model"
        )
    general = workflow.general
    if general.get("candidate_coding_tools") != "built_in_filesystem_only":
        raise DeepAgentsWorkflowExecutionError(
            "Deep Agents candidate harness config must declare built-in filesystem tools only"
        )
    if general.get("custom_tools_exposed_to_candidate") not in ([], ()):
        raise DeepAgentsWorkflowExecutionError(
            "Deep Agents candidate harness must expose no custom candidate-coding tools"
        )
    denied = set(general.get("denies", []))
    required_denies = {
        "shell",
        "mcp",
        "web",
        "repo_source",
        "docs",
        "tests",
        "env_files",
        "hidden_seeds",
        "raw_archives",
        "custom_tools",
    }
    missing = sorted(required_denies - denied)
    if missing:
        raise DeepAgentsWorkflowExecutionError(
            f"Deep Agents candidate harness config is missing deny markers: {missing}"
        )


def _candidate_system_prompt(workflow) -> str:
    for subagent in workflow.subagents:
        if subagent.name == "candidate_implementation_agent":
            return subagent.system_prompt
    if workflow.supervisor is not None:
        return workflow.supervisor.system_prompt
    return (
        "Implement the candidate by reading only /task files and writing only "
        "/workspace/candidate.py, /workspace/candidate_metadata.json, and optional "
        "/workspace/notes.md. Do not use shell, MCP, web, repo source, docs, tests, "
        ".env files, hidden artifacts, or custom tools."
    )


def _extract_workspace_files(raw_files: Any) -> dict[str, str]:
    if not isinstance(raw_files, Mapping):
        return {}
    output: dict[str, str] = {}
    for raw_path, raw_data in raw_files.items():
        path = str(raw_path)
        output_path = _candidate_output_path(path)
        if output_path is None:
            continue
        content: str | None = None
        if isinstance(raw_data, str):
            content = raw_data
        elif isinstance(raw_data, Mapping):
            raw_content = raw_data.get("content")
            if isinstance(raw_content, str):
                content = raw_content
        if content is None:
            continue
        output[output_path] = content
    return output


def _candidate_output_path(path: str) -> str | None:
    normalized = path.removeprefix("/workspace/").removeprefix("/")
    if normalized in {CANDIDATE_MODULE_PATH, CANDIDATE_METADATA_PATH, CANDIDATE_NOTES_PATH}:
        return normalized
    return None


def _tool_names_from_result(result: Mapping[str, Any]) -> tuple[str, ...]:
    names: list[str] = []
    for call in _model_tool_calls(result):
        name = _tool_call_name(call)
        if name is not None:
            names.append(name)
    return tuple(names)


__all__ = [
    "DeepAgentsCandidateRunRequest",
    "DeepAgentsCandidateRunResult",
    "DeepAgentsCandidateRunner",
    "DeepAgentsGraphCandidateRunner",
    "DeepAgentsWorkflowExecutionError",
    "DeepAgentsWorkflowExecutor",
]
