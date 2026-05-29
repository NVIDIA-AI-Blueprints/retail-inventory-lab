"""Offline discovery evaluator and agent-runtime interfaces."""

from .baseline import DiscoveryBaselineResult, run_discover_baseline
from .evaluator import DiscoveryEvaluateResult, run_discover_evaluate
from .implementation import DiscoveryImplementCandidateResult, run_discover_implement_candidate
from .planning import DiscoveryPlanCandidatesResult, run_discover_plan_candidates
from .promotion import ChampionPromotionResult, build_champion_promotion_package
from .review import DiscoveryReviewResult, run_discover_review
from .runner import DiscoveryRunnerResult, run_discovery_runner

__all__ = [
    "ChampionPromotionResult",
    "DiscoveryBaselineResult",
    "DiscoveryEvaluateResult",
    "DiscoveryImplementCandidateResult",
    "DiscoveryPlanCandidatesResult",
    "DiscoveryReviewResult",
    "DiscoveryRunnerResult",
    "build_champion_promotion_package",
    "run_discover_baseline",
    "run_discover_evaluate",
    "run_discover_implement_candidate",
    "run_discover_plan_candidates",
    "run_discover_review",
    "run_discovery_runner",
]
