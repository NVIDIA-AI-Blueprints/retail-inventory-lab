"""Phase 2 discovery candidate protocols.

These protocols describe candidate-side extension points only. The evaluator
continues to own simulator construction, rollout, scoring, seeds, baselines,
and artifact writing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from torch import Tensor

if TYPE_CHECKING:
    from inventory_lab.discovery.candidates import CandidateContext


class DirectPolicyCandidate(Protocol):
    """Candidate that emits simulator-compatible action tensors."""

    family: str

    def reset(self, *, batch_size: int, device: str) -> None: ...

    def act(self, observation: Tensor, context: CandidateContext) -> Tensor:
        """Return actions with shape ``(B, |F|)`` on the observation device."""
        ...


class TrainableCandidate(Protocol):
    """Candidate with an evaluator-managed single-rank training recipe."""

    family: str

    def training_config(self, context: CandidateContext) -> Mapping[str, Any] | Path: ...

    def checkpoint_paths(self, artifact_dir: Path) -> Sequence[Path]: ...

    def build_policy(
        self,
        checkpoint_path: Path,
        context: CandidateContext,
    ) -> DirectPolicyCandidate:
        """Create an evaluation policy from an evaluator-owned checkpoint."""
        ...


class RewardShaper(Protocol):
    """Training-only reward shaping hook.

    Reward shapers are not part of final evaluation. Final ranking remains
    original simulator ``mean_total_cost`` plus configured KPI decomposition.
    """

    family: str

    def shape_reward(self, reward: Tensor, context: CandidateContext) -> Tensor: ...


class Curriculum(Protocol):
    """Training scenario schedule hook that cannot define target evaluation."""

    family: str

    def training_schedule(self, context: CandidateContext) -> Sequence[Mapping[str, Any]]: ...


class Analyzer(Protocol):
    """Post-hoc artifact reader that must treat simulator outputs as immutable."""

    family: str

    def analyze(
        self,
        artifacts: Mapping[str, Path],
        output_dir: Path,
    ) -> Mapping[str, Any]: ...


__all__ = [
    "Analyzer",
    "Curriculum",
    "DirectPolicyCandidate",
    "RewardShaper",
    "TrainableCandidate",
]
