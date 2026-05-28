"""Deep Agents graph and model construction helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from deepagents import create_deep_agent
from langchain_core.language_models.chat_models import BaseChatModel

from inventory_lab.config.discovery import (
    DeepAgentsModelProfileConfig,
    DeepAgentsWorkflowConfig,
)

from .deep_agents_backends import DeepAgentsBackendsConfig, build_deep_agents_backend
from .deep_agents_permissions import (
    DeepAgentsPermissionsConfig,
    compile_permission_profile,
)
from .deep_agents_tools import DeepAgentsToolContext, build_deep_agents_structured_tools


def load_deep_agents_workflow_config(path: Path) -> DeepAgentsWorkflowConfig:
    """Read and validate a Deep Agents workflow YAML file."""
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Deep Agents workflow config must be a YAML mapping: {path}")
    return DeepAgentsWorkflowConfig.model_validate(raw)


def build_chat_model_from_profile(profile: DeepAgentsModelProfileConfig) -> BaseChatModel:
    """Instantiate the configured LangChain provider for one model profile."""
    api_key = _credential_from_env(profile.credential_env)
    if profile.provider_class == "ChatNVIDIA":
        from langchain_nvidia_ai_endpoints import ChatNVIDIA

        return ChatNVIDIA(
            model=profile.model_name,
            nvidia_api_key=api_key,
            api_key=api_key,
            base_url=profile.endpoint_url,
            temperature=profile.temperature,
            max_completion_tokens=profile.max_tokens,
            model_kwargs={"timeout": profile.timeout_sec, "max_retries": profile.retries},
        )
    if profile.provider_class == "ChatOpenAI":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=profile.model_name,
            api_key=api_key,
            base_url=profile.endpoint_url,
            temperature=profile.temperature,
            max_completion_tokens=profile.max_tokens,
            timeout=profile.timeout_sec,
            max_retries=profile.retries,
        )
    raise ValueError(f"unsupported Deep Agents provider class: {profile.provider_class}")


def apply_structured_output_strategy(
    model: BaseChatModel,
    *,
    profile: DeepAgentsModelProfileConfig,
    schema: type | dict[str, Any],
) -> BaseChatModel:
    """Apply the profile-selected structured-output strategy."""
    if profile.structured_output_strategy == "nvidia_guided_json":
        return model.with_structured_output(schema)
    if profile.structured_output_strategy == "json_schema":
        return model.with_structured_output(schema, method="json_schema")
    raise ValueError(
        "unsupported Deep Agents structured output strategy: "
        f"{profile.structured_output_strategy}"
    )


def build_deep_agent_graph(
    *,
    workflow: DeepAgentsWorkflowConfig,
    permissions: DeepAgentsPermissionsConfig,
    backends: DeepAgentsBackendsConfig,
    tool_context: DeepAgentsToolContext,
    run_dir: Path,
    hidden_seed_ids: list[int] | None = None,
):
    """Build a local synchronous create_deep_agent graph."""
    if workflow.supervisor is None:
        raise ValueError("Deep Agents workflow requires a supervisor")
    supervisor_profile = workflow.llms[workflow.supervisor.llm]
    supervisor_model = build_chat_model_from_profile(supervisor_profile)
    tools = build_deep_agents_structured_tools(
        tool_configs=workflow.tools,
        context=tool_context,
    )
    subagents = []
    tools_by_name = {tool.name: tool for tool in tools}
    for subagent in workflow.subagents:
        model = build_chat_model_from_profile(workflow.llms[subagent.llm])
        subagent_tools = [tools_by_name[name] for name in subagent.tools]
        subagent_spec = {
            "name": subagent.name,
            "description": subagent.description,
            "system_prompt": subagent.system_prompt,
            "tools": subagent_tools,
            "model": model,
            "permissions": compile_permission_profile(permissions, subagent.permission_profile),
        }
        subagents.append(subagent_spec)
    backend = build_deep_agents_backend(
        backends,
        run_dir=run_dir,
        hidden_seed_ids=hidden_seed_ids,
    )
    return create_deep_agent(
        model=supervisor_model,
        tools=[tools_by_name[name] for name in workflow.supervisor.tools],
        system_prompt=workflow.supervisor.system_prompt,
        subagents=subagents,
        permissions=compile_permission_profile(permissions, workflow.supervisor.permission_profile),
        backend=backend,
        name=workflow.workflow.graph_id,
    )


def _credential_from_env(name: str | None) -> str | None:
    if name is None:
        return None
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"required model credential environment variable is unset: {name}")
    return value


__all__ = [
    "apply_structured_output_strategy",
    "build_chat_model_from_profile",
    "build_deep_agent_graph",
    "load_deep_agents_workflow_config",
]
