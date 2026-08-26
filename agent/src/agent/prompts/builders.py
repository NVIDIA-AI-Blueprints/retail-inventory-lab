"""Render the complete judge system prompt."""

from __future__ import annotations

from pathlib import Path

from ...config import SubagentsConfig
from .content import JUDGE_SUBAGENT_SYSTEM_PROMPT_TEMPLATE, JUDGE_SYSTEM_PROMPT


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
