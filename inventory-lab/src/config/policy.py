"""Strict configuration for the maintained heuristic policy."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class DynamicSSPolicyConfig(BaseModel):
    """Select the graph-only dynamic ``(s, S)`` policy."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["dynamic_ss_policy"]


__all__ = ["DynamicSSPolicyConfig"]
