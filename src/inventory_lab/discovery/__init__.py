"""Offline discovery evaluator interfaces."""

from .analysis import (
    DiscoveryAnalysisCandidateResult,
    DiscoveryAnalysisResult,
    run_discover_analyze,
)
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
from .human_interaction import (
    HumanDecisionResult,
    record_human_decision,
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
    CandidateWorkspaceOutputSummary,
    CodingTaskPacket,
    DiscoveryScore,
    EvaluationGateResult,
    HumanDecisionRecord,
    IdeaRecord,
    NatTraceRecord,
    OpenCodeJobManifest,
    OpenCodeRunRecord,
    OpenCodeRunStatus,
    ReviewRecord,
    SelectorDecision,
    SolutionDatabaseRecord,
)
from .nat_runner import (
    NatWorkflowExecutionError,
    NatWorkflowExecutionResult,
    NatWorkflowExecutor,
    NatWorkflowExecutorProtocol,
    nat_package_available,
)
from .nat_tools import (
    NatWorkflowConfig,
    create_nat_trace_record,
    load_nat_workflow_config,
    read_redacted_artifacts,
    validate_nat_permissions,
    write_nat_trace_record,
)
from .planning import DiscoveryPlanCandidatesResult, run_discover_plan_candidates
from .promotion import (
    ChampionPromotionArtifact,
    ChampionPromotionResult,
    build_champion_promotion_package,
)
from .representations import decode_candidate_action
from .review import DiscoveryReviewResult, run_discover_review
from .runner import DiscoveryRunnerResult, run_discovery_runner
from .selector import (
    EvidenceBackedSelector,
    SelectorCandidateEvidence,
    candidate_evidence_from_runner_node,
    load_latest_selector_decision,
    write_selector_decision,
)
from .solution_db import (
    SolutionDatabaseWriteResult,
    append_solution_database_records,
    load_solution_database,
    write_solution_database_index,
)
from .task_packets import (
    TaskPacketArtifactBundle,
    TaskPacketBoundaryError,
    build_coding_task_packet,
    write_task_packet_for_selector_decision,
)

__all__ = [
    "AnalysisReport",
    "Analyzer",
    "AutomatedReviewReport",
    "BaselineEvidencePack",
    "CandidateContext",
    "CandidatePolicy",
    "CandidateRecord",
    "CandidateWorkspaceOutputSummary",
    "ChampionPromotionArtifact",
    "ChampionPromotionResult",
    "CodingTaskPacket",
    "CombinationConflictError",
    "Curriculum",
    "DirectPolicyCandidate",
    "DiscoveryAnalysisCandidateResult",
    "DiscoveryAnalysisResult",
    "DiscoveryArtifactStore",
    "DiscoveryBaselineResult",
    "DiscoveryEvaluateResult",
    "DiscoveryPlanCandidatesResult",
    "DiscoveryReviewResult",
    "DiscoveryRunnerResult",
    "DiscoveryScore",
    "DiscoverySuggestResult",
    "EvaluationGateResult",
    "EvidenceBackedSelector",
    "ExperimentClaim",
    "ExperimentTreeNode",
    "ExperimentTreeStore",
    "HumanDecisionRecord",
    "HumanDecisionResult",
    "IdeaCombinationPlan",
    "IdeaRecord",
    "NatTraceRecord",
    "NatWorkflowConfig",
    "NatWorkflowExecutionError",
    "NatWorkflowExecutionResult",
    "NatWorkflowExecutor",
    "NatWorkflowExecutorProtocol",
    "OpenCodeJobManifest",
    "OpenCodeRunRecord",
    "OpenCodeRunStatus",
    "ReviewFinding",
    "ReviewRecord",
    "RewardShaper",
    "SelectorCandidateEvidence",
    "SelectorDecision",
    "SolutionDatabaseRecord",
    "SolutionDatabaseWriteResult",
    "TaskPacketArtifactBundle",
    "TaskPacketBoundaryError",
    "TrainableCandidate",
    "append_solution_database_records",
    "build_champion_promotion_package",
    "build_coding_task_packet",
    "build_experiment_tree_from_runner",
    "candidate_evidence_from_runner_node",
    "create_idea_record",
    "create_nat_trace_record",
    "decode_candidate_action",
    "load_idea_records",
    "load_latest_combination_plan",
    "load_latest_selector_decision",
    "load_nat_workflow_config",
    "load_solution_database",
    "map_training_failure",
    "nat_package_available",
    "plan_idea_combination",
    "read_redacted_artifacts",
    "record_human_decision",
    "review_experiment_tree",
    "run_discover_analyze",
    "run_discover_baseline",
    "run_discover_evaluate",
    "run_discover_plan_candidates",
    "run_discover_review",
    "run_discover_suggest",
    "run_discovery_runner",
    "validate_nat_permissions",
    "write_combination_plan",
    "write_idea_record",
    "write_idea_records",
    "write_nat_trace_record",
    "write_selector_decision",
    "write_solution_database_index",
    "write_task_packet_for_selector_decision",
]
