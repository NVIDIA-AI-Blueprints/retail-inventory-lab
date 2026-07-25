"""Render complete role-specific system prompts."""

from __future__ import annotations

from pathlib import Path

from ...config import APIConfig, SubagentsConfig
from ...services.experiments.models import ExperimentStatus
from .content import (
    DASHBOARD_SYSTEM_PROMPT_TEMPLATE,
    EXPERIMENT_SYSTEM_PROMPT_TEMPLATE,
    JUDGE_INBOX_SYSTEM_PROMPT,
    JUDGE_SUBAGENT_SYSTEM_PROMPT_TEMPLATE,
    JUDGE_SYSTEM_PROMPT,
    SUBAGENT_SYSTEM_PROMPT_TEMPLATE,
    SYSTEM_PROMPT,
)


def build_manager_system_prompt(
    subagents: SubagentsConfig,
    api_config: APIConfig | None = None,
) -> str:
    """Render the manager contract and service guidance."""
    disabled_research = subagents.disabled_subagents().get("researcher")
    research_guidance = (
        f"Research is disabled: {disabled_research}"
        if disabled_research is not None
        else "Research is optional. Use it when the approved plan still has evidence gaps."
    )
    statuses = "\n".join(f"- {status.value}: {status.description}" for status in ExperimentStatus)
    sections = [
        SYSTEM_PROMPT.rstrip(),
        EXPERIMENT_SYSTEM_PROMPT_TEMPLATE.format(
            statuses=statuses,
            research_guidance=research_guidance,
        ),
        SUBAGENT_SYSTEM_PROMPT_TEMPLATE.format(
            subagent_lines=_subagent_lines(subagents),
        ),
        JUDGE_INBOX_SYSTEM_PROMPT,
    ]
    if api_config is not None:
        sections.append(
            DASHBOARD_SYSTEM_PROMPT_TEMPLATE.format(
                base_url=_browser_base_url(api_config),
            )
        )
    return "\n\n".join(sections)


def build_judge_system_prompt(
    project_root: Path,
    subagents: SubagentsConfig,
    requested_cwd: str | Path | None = None,
) -> str:
    """Render the judge contract, runtime paths, and worker capabilities."""
    project_root = project_root.resolve()
    plans_root = project_root / "plans"
    sections = [
        JUDGE_SYSTEM_PROMPT.rstrip(),
        JUDGE_SUBAGENT_SYSTEM_PROMPT_TEMPLATE.format(
            subagent_lines=_subagent_lines(subagents),
        ),
        (
            f"The project filesystem is mounted at {str(project_root)!r}. Use full absolute\n"
            f"paths when reading project files. The backend permits writes only within\n"
            f"{str(plans_root)!r}, but return plan changes as structured `update_plan` actions\n"
            "rather than editing files directly."
        ),
    ]
    if requested_cwd is not None:
        requested = Path(requested_cwd).expanduser().resolve()
        if requested != project_root:
            sections.append(
                f"The triggering job requested working directory {str(requested)!r}. "
                f"The judge remains rooted at {str(project_root)!r}."
            )
    return "\n\n".join(sections)


def _subagent_lines(subagents: SubagentsConfig) -> str:
    """Render configured and disabled worker roles without starting services."""
    lines = [
        (f"- {name} ({_role_label(name)}, resumable={str(bool(getattr(backend, 'resumable', False))).lower()})")
        for name, backend in sorted(subagents.backend_configs().items())
    ]
    lines.extend(
        f"- {name} (disabled, resumable=false): {message}"
        for name, message in sorted(subagents.disabled_subagents().items())
    )
    return "\n".join(lines)


def _role_label(name: str) -> str:
    """Describe stable worker roles without coupling prompts to a provider."""
    return "research assistant" if name == "researcher" else "development assistant"


def _browser_base_url(api_config: APIConfig) -> str:
    """Return a browser-reachable URL for the configured API bind address."""
    browser_host = "127.0.0.1" if api_config.host in {"0.0.0.0", "::", "[::]"} else api_config.host
    if ":" in browser_host and not browser_host.startswith("["):
        browser_host = f"[{browser_host}]"
    return f"http://{browser_host}:{api_config.port}"
