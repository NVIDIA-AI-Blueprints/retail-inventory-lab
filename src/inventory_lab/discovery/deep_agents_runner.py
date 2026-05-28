"""Deep Agents workflow executor for discovery orchestration."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .agent_runtime import AgentWorkflowExecutionResult
from .deep_agents_backends import backend_routes_hash, load_deep_agents_backends_config
from .deep_agents_graphs import build_deep_agent_graph, load_deep_agents_workflow_config
from .deep_agents_permissions import (
    compile_permission_profile,
    load_deep_agents_permissions_config,
)
from .deep_agents_tools import (
    DeepAgentsToolContext,
    create_agent_trace_record,
    read_redacted_artifacts,
    validate_deep_agents_tool_declaration,
    write_workflow_artifact,
)
from .models import AgentTraceRecord


class DeepAgentsWorkflowExecutionError(RuntimeError):
    """Raised when a Deep Agents workflow fails validation or execution."""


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
            known_artifact_ids=frozenset(input_artifact_ids),
            allowed_output_artifact_ids=frozenset(output_artifact_ids),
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
            )
        else:
            traces = self._run_model_workflow(
                workflow_path=workflow_path,
                run_dir=run_dir,
                workflow=workflow,
                permissions=permissions,
                backends=backends,
                context=context,
                proposed_command_or_task=proposed_command_or_task,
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
    ) -> list[AgentTraceRecord]:
        traces: list[AgentTraceRecord] = []
        for index, call in enumerate(fixture_tool_calls):
            tool_name = str(call.get("tool_name", ""))
            payload = call.get("payload")
            if not isinstance(payload, Mapping):
                raise DeepAgentsWorkflowExecutionError(
                    "fixture tool calls require mapping payloads"
                )
            output_ids = _execute_fixture_tool(tool_name, payload, context)
            step = _step_for_tool(workflow, tool_name)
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
        proposed_command_or_task: str,
        hidden_seed_ids: list[int],
    ) -> list[AgentTraceRecord]:
        graph = build_deep_agent_graph(
            workflow=workflow,
            permissions=permissions,
            backends=backends,
            tool_context=context,
            run_dir=run_dir,
            hidden_seed_ids=hidden_seed_ids,
        )
        result = graph.invoke(
            {"messages": [{"role": "user", "content": proposed_command_or_task}]}
        )
        if not isinstance(result, Mapping):
            raise DeepAgentsWorkflowExecutionError(
                "Deep Agents graph returned a non-mapping result"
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
            input_artifact_ids=list(context.known_artifact_ids),
            output_artifact_ids=[],
            permissions=list(context.permissions),
            backend_routes_hash=context.backend_routes_hash,
            status="succeeded",
            prompt_hash=_stable_hash({"task": proposed_command_or_task}),
            response_hash=_stable_hash(result),
            tool_payload={"result_keys": sorted(str(key) for key in result)},
            telemetry={"execution_mode": "model", "workflow": workflow.name},
        )
        return [trace]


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
        read_redacted_artifacts(payload, context=context)
        return list(payload.get("output_artifact_ids", []))
    if tool_name == "write_agent_trace":
        raise DeepAgentsWorkflowExecutionError(
            "fixture workflows write traces through the executor"
        )
    output = write_workflow_artifact(payload, context=context, tool_name=tool_name)
    return list(output.output_artifact_ids)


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


def _write_trace_log(
    run_dir: Path,
    trace_dir: Path,
    workflow_name: str,
    traces: list[AgentTraceRecord],
) -> Path:
    target_dir = run_dir / trace_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    trace_path = target_dir / f"{workflow_name}.jsonl"
    with trace_path.open("w", encoding="utf-8") as handle:
        for trace in traces:
            handle.write(trace.model_dump_json() + "\n")
    return trace_path


def _stable_hash(payload: Mapping[str, Any]) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _metadata_text(result: Mapping[str, Any], key: str) -> str | None:
    value = result.get(key)
    if value is None:
        return None
    return str(value)


__all__ = [
    "DeepAgentsWorkflowExecutionError",
    "DeepAgentsWorkflowExecutor",
]
