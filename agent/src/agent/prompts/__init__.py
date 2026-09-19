"""Judge prompt content and builder."""

from .builders import build_judge_system_prompt
from .content import JUDGE_SYSTEM_PROMPT

__all__ = [
    "JUDGE_SYSTEM_PROMPT",
    "build_judge_system_prompt",
]
