"""Offline discovery evaluator interfaces."""

from .artifacts import DiscoveryArtifactStore
from .baseline import DiscoveryBaselineResult, run_discover_baseline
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
from .models import (
    AnalysisReport,
    BaselineEvidencePack,
    CandidateRecord,
    CodingTaskPacket,
    DiscoveryScore,
    EvaluationGateResult,
    IdeaRecord,
    ReviewRecord,
    SelectorDecision,
    SolutionDatabaseRecord,
)
from .promotion import (
    ChampionPromotionArtifact,
    ChampionPromotionResult,
    build_champion_promotion_package,
)
from .representations import decode_candidate_action
from .runner import DiscoveryRunnerResult, run_discovery_runner

__all__ = [
    "AnalysisReport",
    "Analyzer",
    "AutomatedReviewReport",
    "BaselineEvidencePack",
    "CandidateContext",
    "CandidatePolicy",
    "CandidateRecord",
    "ChampionPromotionArtifact",
    "ChampionPromotionResult",
    "CodingTaskPacket",
    "Curriculum",
    "DirectPolicyCandidate",
    "DiscoveryArtifactStore",
    "DiscoveryBaselineResult",
    "DiscoveryEvaluateResult",
    "DiscoveryRunnerResult",
    "DiscoveryScore",
    "EvaluationGateResult",
    "ExperimentClaim",
    "ExperimentTreeNode",
    "ExperimentTreeStore",
    "IdeaRecord",
    "ReviewFinding",
    "ReviewRecord",
    "RewardShaper",
    "SelectorDecision",
    "SolutionDatabaseRecord",
    "TrainableCandidate",
    "build_champion_promotion_package",
    "build_experiment_tree_from_runner",
    "decode_candidate_action",
    "map_training_failure",
    "review_experiment_tree",
    "run_discover_baseline",
    "run_discover_evaluate",
    "run_discovery_runner",
]
