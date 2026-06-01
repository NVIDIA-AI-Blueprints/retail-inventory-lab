"""High-level discovery workflow orchestration.

This module sequences existing discovery commands. It does not define
simulator, evaluator, cost, reward, KPI, seed, or promotion semantics.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from inventory_lab.config.compute import DEFAULT_COMPUTE_CONFIG_PATH, load_compute_config
from inventory_lab.discovery.models import FinalFindingsReport

DEFAULT_DISCOVERY_RUN_DIR = Path("artifacts/discovery/ts1_run")
DEFAULT_WINNER_SEARCH_DIR = Path("artifacts/discovery/winner_search")
DEFAULT_CONTRACT_CHECK_OUTPUT = Path(
    "artifacts/discovery/contract_checks/ts1_contract_preflight.json"
)
DEFAULT_PARENT_SAFE_PREFLIGHT_DIRNAME = Path("repair_workflows/contract_checks")
DEFAULT_TRAINING_EXPERIMENT = Path("configs/experiments/ts1_multigpu_fast_experiment.yaml")
DEFAULT_TRAINING_STAGE = "ts1_ranking_training"
CPU_DIAGNOSTIC_TRAINING_EXPERIMENT = Path(
    "configs/experiments/ts1_trainable_cpu_diagnostic_experiment.yaml"
)
CPU_DIAGNOSTIC_TRAINING_STAGE = "ts1_ranking_training_cpu_diagnostic"
DEFAULT_SUGGEST_WORKFLOW_CONFIG = Path("configs/discovery/deep_agents/suggest.yaml")
DEFAULT_PLAN_WORKFLOW_CONFIG = Path("configs/discovery/deep_agents/plan_candidates.yaml")
DEFAULT_ANALYZE_WORKFLOW_CONFIG = Path("configs/discovery/deep_agents/analyze.yaml")
DEFAULT_PROMOTE_WORKFLOW_CONFIG = Path("configs/discovery/deep_agents/promote.yaml")
NN_PRODUCTION_TERMINAL_STOP_REASONS = {
    "target_nn_candidates_satisfied",
    "target_nn_candidates_scheduled",
    "candidate_budget_reached",
    "gate_candidate_pool_exhausted",
    "wall_clock_budget_reached",
    "gpu_hour_budget_reached",
    "max_failure_rate_exceeded",
    "max_repeated_failures_exceeded",
    "max_no_improvement_batches_exceeded",
}
GENERATED_DISCOVERY_RUN_ENTRIES = (
    "analysis",
    "analysis_evidence",
    "baseline",
    "candidate_evidence",
    "candidates",
    "context",
    "contract_checks",
    "deep_agents",
    "evaluations",
    "final_report",
    "human_decisions",
    "ideas",
    "implementation",
    "prompts",
    "selector",
    "task_packets",
    "trainable_checkpoints",
    "ts2_stress",
    "ui_launches",
)
GENERATED_DISCOVERY_RUN_FILES = (
    "analysis_summary.json",
    "automated_review.json",
    "candidate_store.json",
    "discovery_gate_catalog.json",
    "experiment_tree.json",
    "journal.jsonl",
    "manifest.json",
    "run_summary.json",
    "search_controller.json",
    "solution_database.jsonl",
    "solution_database_index.json",
    "throughput_summary.json",
)
GENERATED_PROMOTION_PACKAGE_FILES = (
    "champion_review.json",
    "champion_pr.md",
    "promotion_deterministic_state.json",
    "promotion_draft.json",
)

WorkflowStepStatus = Literal["passed", "skipped"]
UntilWinnerStatus = Literal["winner_found", "max_attempts_exhausted"]


@dataclass(frozen=True)
class TrainableCheckpointWorkflowProfile:
    """Compute-aware default profile for the workflow trainable checkpoint step."""

    training_experiment: Path
    stage: str
    reason: str


@dataclass(frozen=True)
class DiscoveryWorkflowStepResult:
    """One executed or intentionally skipped workflow step."""

    name: str
    status: WorkflowStepStatus
    elapsed_seconds: float
    artifact_paths: dict[str, str] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class WorkflowTargetCountSummary:
    """Workflow-level view of persisted configured-NN target evidence."""

    source_path: Path
    artifact_backed: bool
    target_nn_candidates: int | None
    completed_nn_candidates: int | None
    attempted_nn_candidates: int | None
    failed_attempt_count: int | None
    remaining_nn_candidates: int | None
    non_counting_candidates: int | None
    target_nn_candidates_satisfied: bool
    error: str | None = None


@dataclass(frozen=True)
class DiscoveryWorkflowOnceResult:
    """Result from one full discovery workflow pass."""

    run_dir: Path
    final_report_path: Path
    markdown_report_path: Path
    classification: str
    winner_candidate_ids: list[str]
    steps: list[DiscoveryWorkflowStepResult]
    report: FinalFindingsReport
    target_count_summary: WorkflowTargetCountSummary

    @property
    def winner_found(self) -> bool:
        """Whether one candidate beat TS1 baseline and passed TS2."""

        return bool(self.winner_candidate_ids)

    @property
    def target_nn_candidates_satisfied(self) -> bool:
        """Whether persisted NN target evidence satisfies the workflow target."""

        return self.target_count_summary.target_nn_candidates_satisfied


@dataclass(frozen=True)
class DiscoveryUntilWinnerResult:
    """Result from repeated workflow passes."""

    status: UntilWinnerStatus
    attempts: list[DiscoveryWorkflowOnceResult]
    winner_candidate_ids: list[str]

    @property
    def final_attempt(self) -> DiscoveryWorkflowOnceResult:
        """Most recent completed attempt."""

        if not self.attempts:
            raise ValueError("until-winner result has no attempts")
        return self.attempts[-1]


class DiscoveryWorkflowError(RuntimeError):
    """Raised when a required workflow step fails."""

    def __init__(self, step_name: str, cause: BaseException) -> None:
        self.step_name = step_name
        self.cause = cause
        super().__init__(f"{step_name} failed: {cause}")


def run_discovery_workflow_once(
    discovery_yaml: Path,
    *,
    output: Path = DEFAULT_DISCOVERY_RUN_DIR,
    contract_check_output: Path = DEFAULT_CONTRACT_CHECK_OUTPUT,
    max_candidates: int | None = None,
    max_workers: int = 1,
    resume: bool = True,
    idea_budget: int = 4,
    candidate_budget: int = 4,
    idea_ids: Sequence[str] | None = None,
    training_experiment: Path | None = None,
    run_docs_check: bool = True,
    repo_root: Path | None = None,
    suggest_agent_workflow_config: Path | None = DEFAULT_SUGGEST_WORKFLOW_CONFIG,
    plan_agent_workflow_config: Path | None = DEFAULT_PLAN_WORKFLOW_CONFIG,
    analyze_agent_workflow_config: Path | None = DEFAULT_ANALYZE_WORKFLOW_CONFIG,
    promote_agent_workflow_config: Path | None = DEFAULT_PROMOTE_WORKFLOW_CONFIG,
) -> DiscoveryWorkflowOnceResult:
    """Run the full documented discovery workflow once.

    ``max_candidates`` overrides ``automation.candidate_budget`` for total
    evaluated runner candidates. The completed NN target remains
    ``workflow.target_nn_candidates`` and is checked from persisted runner
    artifacts before callers treat the workflow as successful.
    """

    if idea_budget <= 0 or candidate_budget <= 0:
        raise ValueError("idea_budget and candidate_budget must be positive")
    run_dir = Path(output)
    steps: list[DiscoveryWorkflowStepResult] = []
    root = Path.cwd() if repo_root is None else Path(repo_root)
    trainable_profile = _trainable_checkpoint_profile(
        root,
        explicit_training_experiment=training_experiment,
    )

    if run_docs_check:
        _run_required_step(
            steps,
            "docs_check",
            lambda: _run_discovery_docs_check(root),
        )

    preflight_run_dir = run_dir if run_dir.exists() else None
    _run_required_step(
        steps,
        "contract_preflight",
        lambda: _run_contract_preflight(
            discovery_yaml,
            contract_check_output,
            run_dir=preflight_run_dir,
            allow_clean_regenerate=not resume,
            parent_safe_journal_path=_parent_safe_preflight_report_path(
                run_dir,
                contract_check_output,
            ),
        ),
    )
    if not resume:
        _run_required_step(
            steps,
            "clean_no_resume_run_dir",
            lambda: clean_generated_discovery_run_artifacts(run_dir),
        )

    from inventory_lab.discovery.runner import run_ts2_pass_through
    from inventory_lab.run import (
        run_discover_analyze,
        run_discover_baseline,
        run_discover_evaluate,
        run_discover_implement_candidate,
        run_discover_plan_candidates,
        run_discover_review,
        run_discover_suggest,
        run_discover_trainable_checkpoint,
        run_discovery_promote,
        run_discovery_runner,
    )

    _run_required_step(
        steps,
        "smoke_review_builtin_no_order",
        lambda: run_discover_review(
            discovery_yaml,
            candidate="builtin:no_order",
            task_packet_id="legacy_direct_evaluate",
            output=Path("artifacts/discovery/smoke/reviews/builtin_no_order_review.json"),
        ),
    )
    _run_required_step(
        steps,
        "smoke_evaluate_builtin_no_order",
        lambda: run_discover_evaluate(
            discovery_yaml,
            candidate="builtin:no_order",
            gate="baseline_smoke",
            gate_execution_mode="single_gate",
            output=Path("artifacts/discovery/smoke/evaluations/builtin_no_order"),
        ),
    )
    baseline_result = _run_required_step(
        steps,
        "ts1_baseline",
        lambda: run_discover_baseline(
            discovery_yaml,
            output=run_dir,
            gate="ts1_search_ranking",
            command_argv=[
                "inventory-lab",
                "discover-baseline",
                str(discovery_yaml),
                "--output",
                str(run_dir),
                "--gate",
                "ts1_search_ranking",
            ],
        ),
    )
    _run_required_step(
        steps,
        "suggest_ideas",
        lambda: run_discover_suggest(
            discovery_yaml,
            output=run_dir,
            baseline_pack=baseline_result.baseline_pack_path,
            idea_budget=idea_budget,
            agent_workflow_config=suggest_agent_workflow_config,
        ),
    )
    selected_idea_ids = list(idea_ids or _first_active_idea_id(run_dir))
    _run_nn_candidate_production_loop(
        discovery_yaml=discovery_yaml,
        run_dir=run_dir,
        steps=steps,
        selected_idea_ids=selected_idea_ids,
        idea_budget=idea_budget,
        candidate_budget=candidate_budget,
        baseline_pack_path=baseline_result.baseline_pack_path,
        plan_agent_workflow_config=plan_agent_workflow_config,
        trainable_profile=trainable_profile,
        training_resume=resume,
        runner_max_candidates=max_candidates,
        max_workers=max_workers,
        run_discover_plan_candidates=run_discover_plan_candidates,
        run_discover_implement_candidate=run_discover_implement_candidate,
        run_discover_trainable_checkpoint=run_discover_trainable_checkpoint,
        run_discovery_runner=run_discovery_runner,
    )
    _run_required_step(
        steps,
        "analyze_ts1",
        lambda: run_discover_analyze(
            run_dir,
            all_evaluated=True,
            agent_workflow_config=analyze_agent_workflow_config,
        ),
    )
    _run_required_step(
        steps,
        "ts2_pass_through",
        lambda: run_ts2_pass_through(
            discovery_yaml,
            run_dir=run_dir,
            output=run_dir / "ts2_stress",
        ),
    )

    ts2_finalist_id = _run_optional_selection_step(steps, "select_ts2_finalist", run_dir)
    if ts2_finalist_id is not None:
        _run_required_step(
            steps,
            "held_out_promotion_evidence",
            lambda: run_discovery_runner(
                discovery_yaml,
                output=run_dir,
                max_candidates=max_candidates,
                max_workers=max_workers,
                gate="held_out_promotion",
                gate_execution_mode="single_gate",
                resume=resume,
            ),
        )
        _run_required_step(
            steps,
            "analyze_promotion_evidence",
            lambda: run_discover_analyze(
                run_dir,
                all_evaluated=True,
                agent_workflow_config=analyze_agent_workflow_config,
            ),
        )
        promotion_candidate_id = _run_optional_selection_step(
            steps,
            "select_promotion_reviewed_candidate",
            run_dir,
            promotion_reviewed=True,
        )
        if promotion_candidate_id is not None:
            _run_required_step(
                steps,
                "promotion_package",
                lambda: run_discovery_promote(
                    run_dir,
                    candidate_node_id=promotion_candidate_id,
                    agent_workflow_config=promote_agent_workflow_config,
                ),
            )

    from inventory_lab.run import run_discover_final_report

    final_report_result = _run_required_step(
        steps,
        "final_report",
        lambda: run_discover_final_report(
            discovery_yaml,
            run_dir,
            output=run_dir / "final_report",
        ),
    )
    winner_candidate_ids = ts1_ts2_winner_candidate_ids(final_report_result.report)
    target_count_summary = _load_workflow_target_count_summary(run_dir)
    return DiscoveryWorkflowOnceResult(
        run_dir=run_dir,
        final_report_path=final_report_result.report_path,
        markdown_report_path=final_report_result.markdown_path,
        classification=final_report_result.report.classification,
        winner_candidate_ids=winner_candidate_ids,
        steps=steps,
        report=final_report_result.report,
        target_count_summary=target_count_summary,
    )


def _run_nn_candidate_production_loop(
    *,
    discovery_yaml: Path,
    run_dir: Path,
    steps: list[DiscoveryWorkflowStepResult],
    selected_idea_ids: list[str],
    idea_budget: int,
    candidate_budget: int,
    baseline_pack_path: Path,
    plan_agent_workflow_config: Path | None,
    trainable_profile: TrainableCheckpointWorkflowProfile,
    training_resume: bool,
    runner_max_candidates: int | None,
    max_workers: int,
    run_discover_plan_candidates: Any,
    run_discover_implement_candidate: Any,
    run_discover_trainable_checkpoint: Any,
    run_discovery_runner: Any,
) -> WorkflowTargetCountSummary:
    target_nn_candidates = _target_nn_candidate_count(discovery_yaml)
    runner_candidate_budget_limit = _workflow_runner_candidate_budget_limit(
        discovery_yaml,
        explicit_max_candidates=runner_max_candidates,
    )
    iteration_limit = max(target_nn_candidates, 1)
    previous_summary = _load_workflow_target_count_summary(run_dir)
    previous_progress = _target_progress_value(previous_summary)

    for iteration_index in range(1, iteration_limit + 1):
        if previous_summary.target_nn_candidates_satisfied:
            return previous_summary
        remaining = previous_summary.remaining_nn_candidates
        materialization_count = (
            min(candidate_budget, max(1, remaining))
            if previous_summary.artifact_backed and remaining is not None and remaining > 0
            else candidate_budget
        )
        plan_result = _run_required_step(
            steps,
            f"plan_candidates_{iteration_index:02d}",
            lambda materialization_count=materialization_count: run_discover_plan_candidates(
                discovery_yaml,
                run_dir=run_dir,
                idea_ids=selected_idea_ids,
                idea_budget=idea_budget,
                candidate_budget=materialization_count,
                combine=True,
                baseline_pack=baseline_pack_path,
                interactive=False,
                agent_workflow_config=plan_agent_workflow_config,
            ),
        )
        task_packet_bundles = _task_packet_bundles_for_plan_result(plan_result)
        if not task_packet_bundles:
            raise DiscoveryWorkflowError(
                f"plan_candidates_{iteration_index:02d}",
                ValueError("candidate planning did not produce any task packets"),
            )
        for task_index, bundle in enumerate(task_packet_bundles, start=1):
            _run_required_step(
                steps,
                f"implement_candidate_{iteration_index:02d}_{task_index:02d}",
                lambda bundle=bundle: run_discover_implement_candidate(
                    discovery_yaml,
                    run_dir=run_dir,
                    task_packet=bundle.task_packet_path.name,
                    gate="ts1_search_ranking",
                ),
            )
        _run_required_step(
            steps,
            f"trainable_checkpoint_{iteration_index:02d}",
            lambda: run_discover_trainable_checkpoint(
                discovery_yaml,
                run_dir=run_dir,
                training_experiment=trainable_profile.training_experiment,
                stage=trainable_profile.stage,
                resume=training_resume,
            ),
        )
        pre_runner_evaluated_count = _runner_evaluated_candidate_count(run_dir)
        slice_runner_max_candidates = min(
            runner_candidate_budget_limit,
            pre_runner_evaluated_count + len(task_packet_bundles),
        )
        runner_result = _run_required_step(
            steps,
            f"run_ts1_discovery_{iteration_index:02d}",
            lambda slice_runner_max_candidates=slice_runner_max_candidates: run_discovery_runner(
                discovery_yaml,
                output=run_dir,
                max_candidates=slice_runner_max_candidates,
                max_workers=max_workers,
                resume=training_resume,
            ),
        )
        current_summary = _load_workflow_target_count_summary(run_dir)
        if current_summary.target_nn_candidates_satisfied:
            return current_summary
        stop_reason = _runner_stop_reason(runner_result, run_dir)
        if stop_reason in NN_PRODUCTION_TERMINAL_STOP_REASONS and not (
            stop_reason == "candidate_budget_reached"
            and slice_runner_max_candidates < runner_candidate_budget_limit
        ):
            return current_summary
        current_progress = _target_progress_value(current_summary)
        if current_progress <= previous_progress:
            raise DiscoveryWorkflowError(
                f"run_ts1_discovery_{iteration_index:02d}",
                RuntimeError(
                    "NN candidate production made no artifact-backed progress; "
                    "repair accepted agent/trainable candidate artifacts or typed "
                    "runner blockers before continuing"
                ),
            )
        previous_summary = current_summary
        previous_progress = current_progress

    raise DiscoveryWorkflowError(
        "agentic_candidate_production_loop",
        RuntimeError(
            "NN candidate production iteration budget exhausted before persisted "
            "NNStudyProgress satisfied the workflow target"
        ),
    )


def _task_packet_bundles_for_plan_result(result: Any) -> list[Any]:
    bundles = getattr(result, "task_packet_bundles", None)
    if isinstance(bundles, list) and bundles:
        return list(bundles)
    bundle = getattr(result, "task_packet_bundle", None)
    return [bundle] if bundle is not None else []


def _target_nn_candidate_count(discovery_yaml: Path) -> int:
    from inventory_lab.discovery.evaluator import load_discovery_config

    return int(load_discovery_config(discovery_yaml).workflow.target_nn_candidates)


def _workflow_runner_candidate_budget_limit(
    discovery_yaml: Path,
    *,
    explicit_max_candidates: int | None,
) -> int:
    if explicit_max_candidates is not None:
        return explicit_max_candidates
    from inventory_lab.discovery.evaluator import load_discovery_config

    return int(load_discovery_config(discovery_yaml).automation.candidate_budget)


def _runner_evaluated_candidate_count(run_dir: Path) -> int:
    store_path = run_dir / "candidate_store.json"
    if not store_path.is_file():
        return 0
    try:
        payload = json.loads(store_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0
    if not isinstance(payload, list):
        return 0
    return sum(
        1
        for item in payload
        if isinstance(item, dict) and item.get("status") in {"passed", "failed"}
    )


def _target_progress_value(summary: WorkflowTargetCountSummary) -> int:
    completed = summary.completed_nn_candidates or 0
    attempted = summary.attempted_nn_candidates or 0
    return max(completed, attempted)


def _runner_stop_reason(result: Any, run_dir: Path) -> str | None:
    for candidate in (
        getattr(result, "search_controller_path", None),
        run_dir / "search_controller.json",
    ):
        path = Path(candidate) if candidate is not None else None
        if path is None or not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        reason = payload.get("stop_decision", {}).get("reason")
        if isinstance(reason, str) and reason:
            return reason
    summary_path = getattr(result, "summary_path", None) or (run_dir / "run_summary.json")
    path = Path(summary_path)
    if not path.is_file():
        return None
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    reason = (
        summary.get("automation_controls", {})
        .get("stop_conditions", {})
        .get("controller_stop_reason")
    )
    return reason if isinstance(reason, str) and reason else None


def run_discovery_until_winner(
    discovery_yaml: Path,
    *,
    output_root: Path = DEFAULT_WINNER_SEARCH_DIR,
    max_attempts: int | None = None,
    **workflow_kwargs: Any,
) -> DiscoveryUntilWinnerResult:
    """Run full workflow attempts until a TS1+TS2 baseline winner is found."""

    if max_attempts is not None and max_attempts <= 0:
        raise ValueError("max_attempts must be positive when provided")
    attempts: list[DiscoveryWorkflowOnceResult] = []
    attempt_index = 1
    while max_attempts is None or attempt_index <= max_attempts:
        attempt_output = Path(output_root) / f"attempt_{attempt_index:03d}"
        result = run_discovery_workflow_once(
            discovery_yaml,
            output=attempt_output,
            **workflow_kwargs,
        )
        attempts.append(result)
        success_blocker = workflow_result_success_blocker(result)
        if success_blocker is not None:
            raise DiscoveryWorkflowError(
                f"attempt_{attempt_index:03d}",
                RuntimeError(success_blocker),
            )
        if result.winner_found:
            return DiscoveryUntilWinnerResult(
                status="winner_found",
                attempts=attempts,
                winner_candidate_ids=result.winner_candidate_ids,
            )
        if result.classification in {"blocked_environment", "blocked_artifact_contract"}:
            raise DiscoveryWorkflowError(
                f"attempt_{attempt_index:03d}",
                RuntimeError(
                    f"workflow produced blocked final report classification {result.classification}"
                ),
            )
        attempt_index += 1
    return DiscoveryUntilWinnerResult(
        status="max_attempts_exhausted",
        attempts=attempts,
        winner_candidate_ids=[],
    )


def _trainable_checkpoint_profile(
    repo_root: Path,
    *,
    explicit_training_experiment: Path | None,
    compute_config_path: Path | None = None,
) -> TrainableCheckpointWorkflowProfile:
    """Resolve the default trainable checkpoint budget from compute config.

    The production CUDA profile remains the default when a GPU runtime is
    requested. CPU-configured workflow runs use an explicit TS1 diagnostic
    training profile so the workflow does not launch an 8-GPU batch shape
    through the in-process CPU trainer.
    """

    if explicit_training_experiment is not None:
        return TrainableCheckpointWorkflowProfile(
            training_experiment=Path(explicit_training_experiment),
            stage=DEFAULT_TRAINING_STAGE,
            reason="explicit_training_experiment",
        )

    compute_path = compute_config_path or (repo_root / DEFAULT_COMPUTE_CONFIG_PATH)
    compute = load_compute_config(compute_path)
    if compute.device == "cpu":
        return TrainableCheckpointWorkflowProfile(
            training_experiment=repo_root / CPU_DIAGNOSTIC_TRAINING_EXPERIMENT,
            stage=CPU_DIAGNOSTIC_TRAINING_STAGE,
            reason="compute_device_cpu",
        )
    return TrainableCheckpointWorkflowProfile(
        training_experiment=repo_root / DEFAULT_TRAINING_EXPERIMENT,
        stage=DEFAULT_TRAINING_STAGE,
        reason=f"compute_device_{compute.device}",
    )


def ts1_ts2_winner_candidate_ids(report: FinalFindingsReport) -> list[str]:
    """Return candidates that beat configured TS1 baseline and passed TS2."""

    winners: list[str] = []
    for candidate in report.candidates:
        if (
            candidate.ts1_status.get("status") == "passed"
            and candidate.ts1_status.get("scenario") == "test_structure_1"
            and candidate.beat_configured_ss
            and candidate.ts2_status.get("status") == "passed"
        ):
            winners.append(candidate.node_id)
    return winners


def workflow_result_success_blocker(result: Any) -> str | None:
    """Return the reason a workflow result must not be treated as success."""

    classification = str(getattr(result, "classification", ""))
    if classification in {"blocked_environment", "blocked_artifact_contract"}:
        return f"workflow final report classification is {classification}"
    summary = getattr(result, "target_count_summary", None)
    if summary is None:
        return "workflow result is missing artifact-backed NN target count evidence"
    artifact_backed = _summary_value(summary, "artifact_backed")
    satisfied = _summary_value(summary, "target_nn_candidates_satisfied")
    if artifact_backed is not True:
        error = _summary_value(summary, "error")
        suffix = f": {error}" if error else ""
        return f"workflow NN target count evidence is not artifact-backed{suffix}"
    if satisfied is not True:
        completed = _summary_value(summary, "completed_nn_candidates")
        target = _summary_value(summary, "target_nn_candidates")
        return (
            "workflow NN target count is unsatisfied "
            f"({completed}/{target} completed TS1 neural candidates)"
        )
    return None


def workflow_result_exit_code(result: Any) -> int:
    """Return CLI exit code for the artifact-backed workflow success contract."""

    return 1 if workflow_result_success_blocker(result) is not None else 0


def workflow_success_contract() -> dict[str, Any]:
    """Public probe for workflow success and contract-preflight path semantics."""

    return {
        "contract_preflight_output": DEFAULT_CONTRACT_CHECK_OUTPUT.as_posix(),
        "parent_safe_preflight_dirname": DEFAULT_PARENT_SAFE_PREFLIGHT_DIRNAME.as_posix(),
        "artifact_backed_field": "artifact_backed",
        "target_satisfied_field": "target_nn_candidates_satisfied",
        "blocked_final_report_classifications": (
            "blocked_artifact_contract",
            "blocked_environment",
        ),
    }


def _summary_value(summary: Any, key: str) -> Any:
    if isinstance(summary, dict):
        return summary.get(key)
    return getattr(summary, key, None)


def _load_workflow_target_count_summary(run_dir: Path) -> WorkflowTargetCountSummary:
    source_path = run_dir / "run_summary.json"
    if not source_path.is_file():
        return WorkflowTargetCountSummary(
            source_path=source_path,
            artifact_backed=False,
            target_nn_candidates=None,
            completed_nn_candidates=None,
            attempted_nn_candidates=None,
            failed_attempt_count=None,
            remaining_nn_candidates=None,
            non_counting_candidates=None,
            target_nn_candidates_satisfied=False,
            error="run_summary.json missing",
        )
    try:
        raw = json.loads(source_path.read_text(encoding="utf-8"))
        progress_payload = raw.get("nn_study_progress")
        if not isinstance(progress_payload, dict):
            raise ValueError("run_summary.json missing nn_study_progress object")
        from inventory_lab.discovery.runner import NNStudyProgress

        progress = NNStudyProgress.model_validate(progress_payload)
    except Exception as exc:
        return WorkflowTargetCountSummary(
            source_path=source_path,
            artifact_backed=False,
            target_nn_candidates=None,
            completed_nn_candidates=None,
            attempted_nn_candidates=None,
            failed_attempt_count=None,
            remaining_nn_candidates=None,
            non_counting_candidates=None,
            target_nn_candidates_satisfied=False,
            error=f"{type(exc).__name__}: {exc}",
        )
    return WorkflowTargetCountSummary(
        source_path=source_path,
        artifact_backed=True,
        target_nn_candidates=progress.target_nn_candidates,
        completed_nn_candidates=progress.completed_count,
        attempted_nn_candidates=progress.attempted_count,
        failed_attempt_count=progress.failed_attempt_count,
        remaining_nn_candidates=progress.remaining_count,
        non_counting_candidates=len(progress.non_counting_node_ids),
        target_nn_candidates_satisfied=progress.target_satisfied,
    )


def _run_required_step(
    steps: list[DiscoveryWorkflowStepResult],
    name: str,
    fn: Any,
) -> Any:
    start = time.perf_counter()
    try:
        result = fn()
    except Exception as exc:
        raise DiscoveryWorkflowError(name, exc) from exc
    _assert_required_result_succeeded(name, result)
    steps.append(
        DiscoveryWorkflowStepResult(
            name=name,
            status="passed",
            elapsed_seconds=time.perf_counter() - start,
            artifact_paths=_artifact_paths_for_result(result),
            details=_details_for_result(result),
        )
    )
    return result


def _assert_required_result_succeeded(name: str, result: Any) -> None:
    score = getattr(result, "score", None)
    if score is not None and getattr(score, "status", None) != "passed":
        raise RuntimeError(
            f"{name} score status was {getattr(score, 'status', None)}: "
            f"{getattr(score, 'failure_category', None)} {getattr(score, 'failure_reason', None)}"
        )
    review_record = getattr(result, "review_record", None)
    if review_record is not None and getattr(review_record, "review_status", None) != "accepted":
        raise RuntimeError(
            f"{name} review status was {getattr(review_record, 'review_status', None)}"
        )
    harness_result = getattr(result, "candidate_harness_result", None)
    if (
        harness_result is not None
        and getattr(harness_result.run_record, "status", None) != "succeeded"
    ):
        raise RuntimeError(
            f"{name} candidate harness status was "
            f"{getattr(harness_result.run_record, 'status', None)}: "
            f"{getattr(harness_result.run_record, 'failure_category', None)} "
            f"{getattr(harness_result.run_record, 'failure_reason', None)}"
        )
    nested_review = getattr(result, "review_result", None)
    if nested_review is not None:
        nested_record = getattr(nested_review, "review_record", None)
        if (
            nested_record is not None
            and getattr(nested_record, "review_status", None) != "accepted"
        ):
            raise RuntimeError(
                f"{name} review status was {getattr(nested_record, 'review_status', None)}"
            )
    nested_evaluation = getattr(result, "evaluation_result", None)
    if nested_evaluation is not None:
        nested_score = getattr(nested_evaluation, "score", None)
        if nested_score is not None and getattr(nested_score, "status", None) != "passed":
            raise RuntimeError(
                f"{name} evaluation status was {getattr(nested_score, 'status', None)}: "
                f"{getattr(nested_score, 'failure_category', None)} "
                f"{getattr(nested_score, 'failure_reason', None)}"
            )


def _run_optional_selection_step(
    steps: list[DiscoveryWorkflowStepResult],
    name: str,
    run_dir: Path,
    *,
    promotion_reviewed: bool = False,
) -> str | None:
    from inventory_lab.discovery.selector import (
        PromotionEligibilitySelectionError,
        select_promotion_review_candidate,
        select_ts2_finalist_candidate,
    )

    start = time.perf_counter()
    try:
        result = (
            select_promotion_review_candidate(run_dir)
            if promotion_reviewed
            else select_ts2_finalist_candidate(run_dir)
        )
    except PromotionEligibilitySelectionError as exc:
        steps.append(
            DiscoveryWorkflowStepResult(
                name=name,
                status="skipped",
                elapsed_seconds=time.perf_counter() - start,
                details={"reason": str(exc)},
            )
        )
        return None
    selected_candidate_id = result.selected_candidate_id
    steps.append(
        DiscoveryWorkflowStepResult(
            name=name,
            status="passed",
            elapsed_seconds=time.perf_counter() - start,
            details={"selected_candidate_id": selected_candidate_id},
        )
    )
    return selected_candidate_id


def _run_discovery_docs_check(repo_root: Path) -> dict[str, str]:
    script = repo_root / "scripts" / "check_discovery_docs.py"
    if not script.exists():
        raise FileNotFoundError(f"discovery docs check script not found: {script}")
    completed = subprocess.run(
        [sys.executable, str(script)],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        output = (completed.stdout + "\n" + completed.stderr).strip()
        raise RuntimeError(output or f"{script} exited {completed.returncode}")
    return {"stdout": completed.stdout.strip()}


def _run_contract_preflight(
    discovery_yaml: Path,
    output: Path,
    *,
    run_dir: Path | None = None,
    allow_clean_regenerate: bool = False,
    parent_safe_journal_path: Path | None = None,
) -> Any:
    from inventory_lab.discovery.contract_check import (
        report_exit_code,
        report_to_human,
        report_to_json,
        run_discovery_contract_check,
    )

    report = run_discovery_contract_check(discovery_yaml, run_dir=run_dir)
    payload = report_to_json(report) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload, encoding="utf-8")
    if parent_safe_journal_path is not None:
        parent_safe_journal_path.parent.mkdir(parents=True, exist_ok=True)
        parent_safe_journal_path.write_text(payload, encoding="utf-8")
    exit_code = report_exit_code(report)
    if exit_code != 0:
        if allow_clean_regenerate and _report_allows_clean_regenerate(report):
            return report
        raise RuntimeError(report_to_human(report))
    return report


def _report_allows_clean_regenerate(report: Any) -> bool:
    if getattr(report, "next_action", None) != "clean_regenerate":
        return False
    hard_diagnostics = [
        diagnostic
        for diagnostic in getattr(report, "diagnostics", [])
        if getattr(diagnostic, "severity", None) in {"error", "fatal"}
    ]
    return bool(hard_diagnostics) and all(
        getattr(diagnostic, "repair_action", None) == "clean_regenerate"
        and getattr(diagnostic, "classification_impact", None) == "none"
        for diagnostic in hard_diagnostics
    )


def _parent_safe_preflight_report_path(run_dir: Path, report_output: Path) -> Path:
    safe_run_name = _safe_artifact_name(run_dir.name or "run")
    safe_report_name = _safe_artifact_name(report_output.name or "preflight.json")
    return (
        run_dir.parent
        / DEFAULT_PARENT_SAFE_PREFLIGHT_DIRNAME
        / (f"{safe_run_name}_{safe_report_name}")
    )


def _safe_artifact_name(value: str) -> str:
    safe = "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in value)
    return safe.strip("._") or "artifact"


def clean_generated_discovery_run_artifacts(run_dir: Path) -> dict[str, Any]:
    """Remove only generated discovery artifacts from one configured run directory."""

    run_dir = Path(run_dir)
    removed: list[str] = []
    preserved: list[str] = []
    if not run_dir.exists():
        return {"run_dir": str(run_dir), "removed": removed, "preserved": preserved}
    if not run_dir.is_dir():
        raise ValueError(f"configured discovery output is not a directory: {run_dir}")
    for name in GENERATED_DISCOVERY_RUN_ENTRIES:
        _remove_generated_path(run_dir, run_dir / name, removed=removed)
    for name in GENERATED_DISCOVERY_RUN_FILES:
        _remove_generated_path(run_dir, run_dir / name, removed=removed)
    for review_path in sorted(run_dir.glob("*/champion_review.json")):
        package_dir = review_path.parent
        for name in GENERATED_PROMOTION_PACKAGE_FILES:
            _remove_generated_path(run_dir, package_dir / name, removed=removed)
        _remove_empty_generated_dir(run_dir, package_dir, removed=removed)
    for child in sorted(run_dir.iterdir()):
        if child.exists():
            preserved.append(_run_relative_artifact_path(run_dir, child))
    return {"run_dir": str(run_dir), "removed": removed, "preserved": preserved}


def _remove_generated_path(run_dir: Path, path: Path, *, removed: list[str]) -> None:
    if not path.exists():
        return
    _assert_cleanup_path_inside_run_dir(run_dir, path)
    relative = _run_relative_artifact_path(run_dir, path)
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    removed.append(relative)


def _remove_empty_generated_dir(run_dir: Path, path: Path, *, removed: list[str]) -> None:
    if not path.exists() or not path.is_dir():
        return
    _assert_cleanup_path_inside_run_dir(run_dir, path)
    try:
        next(path.iterdir())
    except StopIteration:
        path.rmdir()
        removed.append(_run_relative_artifact_path(run_dir, path))


def _assert_cleanup_path_inside_run_dir(run_dir: Path, path: Path) -> None:
    try:
        path.resolve().relative_to(run_dir.resolve())
    except ValueError as exc:
        raise ValueError(f"refusing to clean path outside discovery run dir: {path}") from exc


def _run_relative_artifact_path(run_dir: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(run_dir.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _first_active_idea_id(run_dir: Path) -> list[str]:
    from inventory_lab.discovery.ideas import IdeaCatalog

    ideas = IdeaCatalog(run_dir).active_selection(max_items=1).ideas
    if not ideas:
        raise ValueError(f"no active ideas found in live index under {run_dir / 'ideas'}")
    return [ideas[0].idea_id]


def _artifact_paths_for_result(result: Any) -> dict[str, str]:
    paths: dict[str, str] = {}
    for name in (
        "baseline_pack_path",
        "score_path",
        "review_path",
        "index_path",
        "selector_decision_path",
        "context_pack_path",
        "handoff_path",
        "workflow_record_path",
        "summary_path",
        "manifest_path",
        "analysis_evidence_pack_path",
        "review_artifact_path",
        "pr_body_path",
        "report_path",
        "markdown_path",
    ):
        value = getattr(result, name, None)
        if value is not None:
            paths[name] = str(value)
    return paths


def _details_for_result(result: Any) -> dict[str, Any]:
    if isinstance(result, dict):
        return dict(result)
    details: dict[str, Any] = {}
    if hasattr(result, "status"):
        details["status"] = str(result.status)
    if hasattr(result, "classification"):
        details["classification"] = str(result.classification)
    score = getattr(result, "score", None)
    if score is not None and hasattr(score, "status"):
        details["score_status"] = str(score.status)
    review_record = getattr(result, "review_record", None)
    if review_record is not None and hasattr(review_record, "review_status"):
        details["review_status"] = str(review_record.review_status)
    if hasattr(result, "report"):
        details["classification"] = str(result.report.classification)
    return details


__all__ = [
    "DEFAULT_CONTRACT_CHECK_OUTPUT",
    "DEFAULT_DISCOVERY_RUN_DIR",
    "DEFAULT_WINNER_SEARCH_DIR",
    "DiscoveryUntilWinnerResult",
    "DiscoveryWorkflowError",
    "DiscoveryWorkflowOnceResult",
    "DiscoveryWorkflowStepResult",
    "WorkflowTargetCountSummary",
    "run_discovery_until_winner",
    "run_discovery_workflow_once",
    "ts1_ts2_winner_candidate_ids",
    "workflow_result_exit_code",
    "workflow_result_success_blocker",
    "workflow_success_contract",
]
