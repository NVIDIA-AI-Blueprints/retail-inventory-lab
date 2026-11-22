# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build agent instructions from saved jobs and their experiment conversations."""

from pathlib import Path

from ..experiments.conversation import CONVERSATION_READ_HINT, format_conversation
from .models import EXPERIMENT_JOB_ROLE_METADATA_KEY, SubagentJob

_DEVELOPER_EXPORT_PROMPT = (
    "Publish the final model and all files required to load it at {policy_bundle_path}. "
    "This fixed policy-bundle directory is the only handoff to official evaluation; "
    "update it to the final candidate before completing development. "
    "Use a real policy-bundle directory containing regular files and directories only; "
    "do not use symlinks for the handoff, its ancestor directories, or any bundled files."
)


def build_developer_instructions(job: SubagentJob) -> str:
    """Describe the developer's report and final policy handoff when paths are supplied."""
    instructions = []
    report_path = job.launch_metadata.get("report_path")
    if isinstance(report_path, str) and report_path.strip():
        instructions.append(f"Write the full experiment report to {report_path}.")
    run_dir = job.launch_metadata.get("run_dir")
    if isinstance(run_dir, str) and run_dir.strip():
        instructions.append(_DEVELOPER_EXPORT_PROMPT.format(policy_bundle_path=Path(run_dir) / "policy-bundle"))
    return " ".join(instructions)


def build_subagent_prompt(job: SubagentJob) -> str:
    """Combine job context, bounded history, and instructions for its agent role.

    Build from the saved job each time so retries and continuations do not add
    duplicate wrappers to the stored conversation or user instructions.
    """
    role = job.launch_metadata.get(EXPERIMENT_JOB_ROLE_METADATA_KEY)
    if not isinstance(role, str) or not role.strip():
        role = job.subagent
    sections = [
        f"You are a {role} agent working for Inventory Agent.\n"
        f"Your persisted Arena job ID is {job.run_id}."
    ]
    context_lines = []
    for key, label in (
        ("experiment_id", "Experiment ID"),
        ("run_dir", "Run directory"),
        ("src_dir", "Source directory"),
        ("plan_path", "Plan"),
        ("report_path", "Report"),
    ):
        value = job.launch_metadata.get(key)
        if isinstance(value, str) and value.strip():
            context_lines.append(f"{label}: {value}")
    if context_lines:
        sections.append("\n".join(context_lines))
    if job.launch_metadata.get("experiment_id"):
        sections.append(CONVERSATION_READ_HINT)
    if job.messages:
        history = format_conversation(job.messages)
        sections.append(f"Experiment conversation, oldest first:\n\n{history}")
    if job.prompt:
        sections.append(job.prompt)
    instructions = (
        build_developer_instructions(job) if role == "developer" or job.subagent == "developer" else ""
    )
    if instructions:
        sections.append(instructions)
    return "\n\n".join(sections)
