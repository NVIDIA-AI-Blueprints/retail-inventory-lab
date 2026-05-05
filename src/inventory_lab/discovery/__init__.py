"""Offline discovery evaluator interfaces."""

from .candidates import CandidateContext, CandidatePolicy
from .evaluator import DiscoveryEvaluateResult, map_training_failure, run_discover_evaluate
from .experiment_tree import (
    AutomatedReviewReport,
    ExperimentClaim,
    ExperimentTreeNode,
    ExperimentTreeStore,
    ReviewFinding,
    build_experiment_tree_from_runner,
    review_experiment_tree,
)
from .interfaces import (
    Analyzer,
    Curriculum,
    DirectPolicyCandidate,
    RewardShaper,
    TrainableCandidate,
)
from .models import CandidateRecord, DiscoveryScore
from .promotion import (
    ChampionPromotionArtifact,
    ChampionPromotionResult,
    build_champion_promotion_package,
)
from .representations import decode_candidate_action
from .runner import DiscoveryRunnerResult, run_discovery_runner

__all__ = [
    "Analyzer",
    "AutomatedReviewReport",
    "CandidateContext",
    "CandidatePolicy",
    "CandidateRecord",
    "ChampionPromotionArtifact",
    "ChampionPromotionResult",
    "Curriculum",
    "DirectPolicyCandidate",
    "DiscoveryEvaluateResult",
    "DiscoveryRunnerResult",
    "DiscoveryScore",
    "ExperimentClaim",
    "ExperimentTreeNode",
    "ExperimentTreeStore",
    "ReviewFinding",
    "RewardShaper",
    "TrainableCandidate",
    "build_champion_promotion_package",
    "build_experiment_tree_from_runner",
    "decode_candidate_action",
    "map_training_failure",
    "review_experiment_tree",
    "run_discover_evaluate",
    "run_discovery_runner",
]
