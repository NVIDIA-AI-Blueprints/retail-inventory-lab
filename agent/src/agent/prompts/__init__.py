"""Role-specific prompt content and builders."""

from .builders import build_judge_system_prompt, build_manager_system_prompt
from .content import JUDGE_SYSTEM_PROMPT, SYSTEM_PROMPT

__all__ = [
    "JUDGE_SYSTEM_PROMPT",
    "SYSTEM_PROMPT",
    "build_judge_system_prompt",
    "build_manager_system_prompt",
]
