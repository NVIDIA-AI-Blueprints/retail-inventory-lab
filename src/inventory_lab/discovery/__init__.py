"""Offline discovery evaluator interfaces."""

from .artifacts import DiscoveryArtifactStore
from .baseline import DiscoveryBaselineResult, run_discover_baseline
from .candidates import CandidateContext, CandidatePolicy
from .combination import (
    CombinationConflictError,
    IdeaCombinationPlan,
    load_latest_combination_plan,
    plan_idea_combination,
    write_combination_plan,
)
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
from .ideas import (
    DiscoverySuggestResult,
    create_idea_record,
    load_idea_records,
    run_discover_suggest,
    write_idea_record,
    write_idea_records,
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
from .planning import DiscoveryPlanCandidatesResult, run_discover_plan_candidates
from .promotion import (
    ChampionPromotionArtifact,
    ChampionPromotionResult,
    build_champion_promotion_package,
)
from .representations import decode_candidate_action
from .runner import DiscoveryRunnerResult, run_discovery_runner
from .selector import (
    EvidenceBackedSelector,
    SelectorCandidateEvidence,
    candidate_evidence_from_runner_node,
    load_latest_selector_decision,
    write_selector_decision,
)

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
    "CombinationConflictError",
    "Curriculum",
    "DirectPolicyCandidate",
    "DiscoveryArtifactStore",
    "DiscoveryBaselineResult",
    "DiscoveryEvaluateResult",
    "DiscoveryPlanCandidatesResult",
    "DiscoveryRunnerResult",
    "DiscoveryScore",
    "DiscoverySuggestResult",
    "EvaluationGateResult",
    "EvidenceBackedSelector",
    "ExperimentClaim",
    "ExperimentTreeNode",
    "ExperimentTreeStore",
    "IdeaCombinationPlan",
    "IdeaRecord",
    "ReviewFinding",
    "ReviewRecord",
    "RewardShaper",
    "SelectorCandidateEvidence",
    "SelectorDecision",
    "SolutionDatabaseRecord",
    "TrainableCandidate",
    "build_champion_promotion_package",
    "build_experiment_tree_from_runner",
    "candidate_evidence_from_runner_node",
    "create_idea_record",
    "decode_candidate_action",
    "load_idea_records",
    "load_latest_combination_plan",
    "load_latest_selector_decision",
    "map_training_failure",
    "plan_idea_combination",
    "review_experiment_tree",
    "run_discover_baseline",
    "run_discover_evaluate",
    "run_discover_plan_candidates",
    "run_discover_suggest",
    "run_discovery_runner",
    "write_combination_plan",
    "write_idea_record",
    "write_idea_records",
    "write_selector_decision",
]
