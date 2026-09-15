"""Experiment service for tracking assistant-run policy experiments."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from contextlib import suppress
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, cast
from uuid import uuid4

import yaml
from pydantic import TypeAdapter
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode

from inventory_lab import __version__ as inventory_lab_version
from inventory_lab.config import load_scenario

from .. import config as assistant_config
from ..config import EXPERIMENT_STORE, EXPERIMENT_WORKSPACE_ROOT, REPO_ROOT, ExperimentConfig, repository_state_root
from ..experiment_metrics import MetricCatalog, MetricDefinition
from ..subagents.models import SubagentJob
from ..utilities.eventbus import AssistantService, EventBus
from ..utilities.registry import Registry
from ..utilities.time import utc_now
from .events import ExperimentCreated, ExperimentResultsChanged, ExperimentStatusChanged
from .models import (
    Experiment,
    ExperimentActivity,
    ExperimentStatus,
    ExperimentStatusDetail,
    ExperimentSummary,
    MetricValue,
)
from .run_claim import RunClaim
from .run_receipt import ProducedArtifact, RunReceipt, canonical_run_receipt_bytes
from .run_spec import (
    DecisionContextTreatment,
    EvaluateRunSpec,
    LocalPythonRunPolicy,
    SerializedMLPRunPolicy,
    TrainRunSpec,
    canonical_run_spec_bytes,
    run_spec_digest,
    validate_run_spec,
)

if TYPE_CHECKING:
    from ..subagents.service import SubagentService

EXPERIMENT_ID_METADATA_KEY = "experiment_id"
EXPERIMENT_JOB_ROLE_METADATA_KEY = "experiment_job_role"
_RESEARCHER_ROLE = "researcher"
_DEVELOPER_ROLE = "developer"
_LOGGER = logging.getLogger(__name__)


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate RunSpec keys."""


def _construct_unique_mapping(loader: _UniqueKeyLoader, node: MappingNode, deep: bool = False) -> dict[object, object]:
    mapping: dict[object, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)  # type: ignore[no-untyped-call]
        if not isinstance(key, str):
            raise ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                "mapping keys must be strings",
                key_node.start_mark,
            )
        if key in mapping:
            raise ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                "found duplicate mapping key",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)  # type: ignore[no-untyped-call]
    return mapping


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping)

ALLOWED_TRANSITIONS: dict[ExperimentStatus, frozenset[ExperimentStatus]] = {
    ExperimentStatus.DRAFT: frozenset({ExperimentStatus.RESEARCH, ExperimentStatus.DEVELOP}),
    ExperimentStatus.RESEARCH: frozenset({ExperimentStatus.DEVELOP}),
    ExperimentStatus.DEVELOP: frozenset({ExperimentStatus.EVALUATE}),
    ExperimentStatus.EVALUATE: frozenset(
        {
            ExperimentStatus.RESEARCH,
            ExperimentStatus.DEVELOP,
            ExperimentStatus.SUCCESS,
            ExperimentStatus.FAIL,
        }
    ),
    ExperimentStatus.SUCCESS: frozenset(),
    ExperimentStatus.FAIL: frozenset(),
}


class InvalidExperimentTransitionError(ValueError):
    """Raised when an experiment lifecycle transition is not allowed."""

    def __init__(self, experiment_id: str, current: ExperimentStatus, requested: ExperimentStatus) -> None:
        self.experiment_id = experiment_id
        self.current = current
        self.requested = requested
        super().__init__(f"Experiment {experiment_id} cannot transition from {current} to {requested}.")


class ExperimentService(AssistantService):
    """Manage experiment records and their persisted state."""

    service_name = "experiments"

    def __init__(
        self,
        *,
        registry: Registry[Experiment],
        metric_catalog: MetricCatalog | None = None,
        repo_root: Path = REPO_ROOT,
        workspace_root: Path | None = None,
        subagents: SubagentService | None = None,
        event_bus: EventBus | None = None,
    ) -> None:
        super().__init__(event_bus=event_bus)
        self._metric_catalog = (MetricCatalog() if metric_catalog is None else metric_catalog).model_copy(deep=True)
        self._registry = registry
        self._repo_root = repo_root.expanduser().resolve()
        configured_workspace_root = (
            EXPERIMENT_WORKSPACE_ROOT
            if workspace_root is None and self._repo_root == REPO_ROOT
            else repository_state_root(self._repo_root) / "experiment-workspaces"
            if workspace_root is None
            else workspace_root
        )
        self._workspace_root = configured_workspace_root.expanduser().resolve()
        self._subagents = subagents

    @classmethod
    def from_config(
        cls,
        config: ExperimentConfig | None = None,
        *,
        registry_path: Path | str | None = None,
        repo_root: Path = REPO_ROOT,
        workspace_root: Path | None = None,
        subagents: SubagentService | None = None,
        event_bus: EventBus | None = None,
    ) -> ExperimentService:
        """Build from explicit settings or the active configuration used by workers."""
        settings = assistant_config.get_config().experiments if config is None else config
        return cls(
            registry=Registry(
                EXPERIMENT_STORE if registry_path is None else registry_path,
                record_type=Experiment,
                key=lambda experiment: experiment.id,
            ),
            metric_catalog=settings.metric_catalog,
            repo_root=repo_root,
            workspace_root=workspace_root,
            subagents=subagents,
            event_bus=event_bus,
        )

    def create(
        self,
        *,
        name: str,
        slug: str,
        parent_id: str | None = None,
    ) -> Experiment:
        """Create a draft experiment and its standard artifact paths."""
        if parent_id is not None:
            self.get(parent_id)
        slug_path = Path(slug)
        if not slug or slug_path.is_absolute() or len(slug_path.parts) != 1 or slug in {".", ".."}:
            raise ValueError("Experiment slug must be one non-empty relative path segment.")

        root = self._repo_root
        src_dir_path = root / "src" / slug
        plan_md_path = root / "plans" / f"{slug}.md"
        workspace_path = self._workspace_root / slug
        run_spec_path = workspace_path / "run.yaml"
        run_dir_path = workspace_path / "runs"
        report_md_path = workspace_path / "reports" / "final-report.md"

        artifact_paths = (src_dir_path, plan_md_path, workspace_path)
        existing_paths = [path for path in artifact_paths if path.exists()]
        if existing_paths:
            paths = ", ".join(str(path) for path in existing_paths)
            raise FileExistsError(f"Experiment slug {slug!r} is not unique; artifact paths already exist: {paths}")

        created_paths: list[Path] = []
        possibly_new_parents = [self._workspace_root, src_dir_path.parent, plan_md_path.parent]
        existing_parents = {path for path in possibly_new_parents if path.exists()}
        try:
            self._workspace_root.mkdir(mode=0o700, parents=True, exist_ok=True)
            workspace_path.mkdir(mode=0o700)
            created_paths.append(workspace_path)
            run_dir_path.mkdir(mode=0o700)
            report_md_path.parent.mkdir(mode=0o700)
            src_dir_path.mkdir(parents=True)
            created_paths.append(src_dir_path)
            plan_md_path.parent.mkdir(parents=True, exist_ok=True)
            plan_md_path.touch(exist_ok=False)
            created_paths.append(plan_md_path)

            now = utc_now()
            experiment = Experiment(
                name=name,
                created_at=now,
                updated_at=now,
                parent_id=parent_id,
                plan_md_path=plan_md_path,
                src_dir_path=src_dir_path,
                run_dir_path=run_dir_path,
                report_md_path=report_md_path,
                workspace_path=workspace_path,
                run_spec_path=run_spec_path,
            )
            self._registry.save(experiment)
        except Exception:
            for path in reversed(created_paths):
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)
            for path in possibly_new_parents:
                if path not in existing_parents:
                    with suppress(OSError):
                        path.rmdir()
            raise
        self._publish(ExperimentCreated(_experiment_payload(experiment)))
        _LOGGER.info("Created experiment %s with status %s.", experiment.id, experiment.status.value)
        return experiment

    def load_run_spec(self, experiment_id: str, *, run_id: str | None = None) -> EvaluateRunSpec | TrainRunSpec:
        """Load a validated draft or one immutable claimed snapshot."""
        experiment = self.get(experiment_id)
        if run_id is None:
            workspace, path = self._require_workspace_paths(experiment)
            _reject_symlink_path(workspace, path, description="RunSpec draft")
            run_spec = _load_run_spec_yaml(path)
            if run_spec.metadata.experiment_id != experiment.id:
                raise ValueError("RunSpec metadata.experiment_id must match the experiment record")
            return run_spec
        try:
            claim = experiment.run_claims[run_id]
        except KeyError as exc:
            raise KeyError(f"Unknown run claim {run_id!r} for experiment {experiment_id}") from exc
        if claim.run_id != run_id:
            raise ValueError(f"Run claim identity mismatch for run {run_id!r}")
        workspace, _ = self._require_workspace_paths(experiment)
        runs_root = workspace / "runs"
        expected_path = runs_root / run_id / "run-spec.json"
        if claim.run_spec_path != expected_path:
            raise ValueError(f"Run claim path mismatch for run {run_id!r}")
        _reject_symlink_path(workspace, expected_path, description="Run claim snapshot")
        if not expected_path.is_file():
            raise ValueError(f"Run claim snapshot for run {run_id!r} must be a regular file")
        raw = expected_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != claim.run_spec_digest:
            raise ValueError(f"Claimed RunSpec snapshot digest mismatch for run {run_id!r}")
        run_spec = validate_run_spec(_load_json_mapping(raw, source=expected_path))
        if run_spec_digest(run_spec) != claim.run_spec_digest:
            raise ValueError(f"Claimed RunSpec snapshot is not canonical for run {run_id!r}")
        if run_spec.metadata.experiment_id != experiment_id:
            raise ValueError(f"Claimed RunSpec experiment identity mismatch for run {run_id!r}")
        if run_spec.scenario_digest != claim.scenario_digest:
            raise ValueError(f"Claimed RunSpec scenario identity mismatch for run {run_id!r}")
        self._verify_run_spec_inputs(run_spec, workspace)
        return run_spec

    def register_run_receipt(
        self,
        experiment_id: str,
        run_id: str,
        *,
        artifact_paths: list[str],
    ) -> RunReceipt:
        """Exclusively create and register one verified claimed-run receipt."""
        _validate_safe_segment(run_id, field_name="run_id")
        experiment = self.get(experiment_id)
        run_spec = self.load_run_spec(experiment_id, run_id=run_id)
        claim = experiment.run_claims[run_id]
        if run_id in experiment.run_receipts:
            raise FileExistsError(f"Run {run_id!r} already has a registered receipt")

        workspace, _ = self._require_workspace_paths(experiment)
        run_dir = self._resolve_output_root(workspace, "runs") / run_id
        receipt_path = run_dir / "receipt.json"
        _reject_symlink_path(workspace, receipt_path, description="Run receipt", allow_missing=True)
        if receipt_path.exists():
            raise FileExistsError(f"Run {run_id!r} already has a receipt")

        allowed_roots = tuple(PurePosixPath(value) for value in _run_artifact_paths(run_spec))
        produced: list[ProducedArtifact] = []
        for relative_path in sorted(artifact_paths):
            candidate = PurePosixPath(relative_path)
            if not any(candidate == root or root in candidate.parents for root in allowed_roots):
                raise ValueError(f"Produced artifact {relative_path!r} is outside RunSpec artifact routes")
            path = workspace.joinpath(*candidate.parts)
            _reject_symlink_path(workspace, path, description=f"Produced artifact {relative_path}")
            path = _contained(run_dir, path, description="produced artifact path")
            if not path.is_file():
                raise ValueError(f"Produced artifact {relative_path!r} must be a regular file")
            produced.append(
                ProducedArtifact(path=relative_path, digest=hashlib.sha256(path.read_bytes()).hexdigest())
            )

        receipt = RunReceipt(
            experiment_id=experiment_id,
            run_id=run_id,
            run_spec_digest=claim.run_spec_digest,
            scenario_digest=claim.scenario_digest,
            approved_plan_digest=claim.approved_plan_digest,
            inventory_lab_version=inventory_lab_version,
            artifacts=tuple(produced),
        )
        _exclusive_atomic_write(receipt_path, canonical_run_receipt_bytes(receipt))
        experiment.run_receipts[run_id] = receipt
        experiment.updated_at = utc_now()
        self._registry.save(experiment)
        return receipt

    def write_run_spec(self, experiment_id: str, value: object) -> dict[str, str]:
        """Validate all bound inputs, then atomically replace the mutable draft."""
        experiment = self.get(experiment_id)
        workspace, run_spec_path = self._require_workspace_paths(experiment)
        try:
            run_spec = validate_run_spec(value)
        except Exception:
            raise ValueError("Invalid RunSpec") from None
        if run_spec.metadata.experiment_id != experiment.id:
            raise ValueError("RunSpec metadata.experiment_id must match the experiment record")
        scenario_digest = self._verify_run_spec_inputs(run_spec, workspace)
        payload = yaml.safe_dump(
            run_spec.model_dump(mode="json", exclude_none=False), sort_keys=True, allow_unicode=True
        ).encode("utf-8")
        _reject_symlink_path(workspace, run_spec_path, description="RunSpec draft", allow_missing=True)
        _atomic_write(run_spec_path, payload)
        return {"run_spec_digest": run_spec_digest(run_spec), "scenario_digest": scenario_digest}

    def claim_run(self, experiment_id: str, run_id: str) -> RunClaim:
        """Freeze one exclusive canonical snapshot and persist its approved-plan identity."""
        _validate_safe_segment(run_id, field_name="run_id")
        experiment = self.get(experiment_id)
        workspace, _ = self._require_workspace_paths(experiment)
        if run_id in experiment.run_claims:
            raise FileExistsError(f"Run {run_id!r} is already claimed")
        if experiment.plan_md_path is None:
            raise ValueError("A tracked experiment plan is required before claiming a run")
        run_spec = self.load_run_spec(experiment_id)
        scenario_digest = self._verify_run_spec_inputs(run_spec, workspace)
        expected_prefix = ("runs", run_id)
        for path in _run_artifact_paths(run_spec):
            parts = PurePosixPath(path).parts
            if parts[:2] != expected_prefix:
                raise ValueError(f"Run artifact path {path!r} must be inside runs/{run_id}/")
            if len(parts) >= 3 and parts[2] in {"run-spec.json", "receipt.json"}:
                raise ValueError(f"Run artifact path {path!r} overlaps claim-owned metadata")

        snapshot = canonical_run_spec_bytes(run_spec)
        plan_digest = hashlib.sha256(self._read_approved_plan(experiment.plan_md_path)).hexdigest()
        runs_root = self._resolve_output_root(workspace, "runs")
        run_dir = runs_root / run_id
        snapshot_path = run_dir / "run-spec.json"
        run_dir.mkdir(mode=0o700, exist_ok=False)
        try:
            _exclusive_write(snapshot_path, snapshot)
            claim = RunClaim(
                run_id=run_id,
                run_spec_path=snapshot_path,
                run_spec_digest=hashlib.sha256(snapshot).hexdigest(),
                scenario_digest=scenario_digest,
                approved_plan_digest=plan_digest,
            )
            experiment.run_claims[run_id] = claim
            experiment.updated_at = utc_now()
            self._registry.save(experiment)
        except Exception:
            shutil.rmtree(run_dir)
            raise
        return claim

    def _require_workspace_paths(self, experiment: Experiment) -> tuple[Path, Path]:
        if experiment.workspace_path is None or experiment.run_spec_path is None:
            raise ValueError("Historical experiment has no managed workspace")
        if experiment.workspace_path.is_symlink():
            raise ValueError("Experiment workspace cannot be a symlink")
        workspace = _contained(self._workspace_root, experiment.workspace_path, description="workspace")
        if not workspace.is_dir():
            raise ValueError("Experiment workspace must be an existing directory")
        run_spec_path = _contained(workspace, experiment.run_spec_path, description="run_spec_path")
        if run_spec_path != workspace / "run.yaml":
            raise ValueError("Experiment run_spec_path must be workspace/run.yaml")
        return workspace, run_spec_path

    def _resolve_output_root(self, workspace: Path, root_name: str) -> Path:
        """Validate one fixed workspace output directory."""
        if root_name not in {"runs", "reports"}:
            raise ValueError("Unsupported workspace output root")
        root = workspace / root_name
        if root.is_symlink():
            raise ValueError(f"Workspace {root_name} root cannot be a symlink")
        if not root.is_dir():
            raise ValueError(f"Workspace {root_name} root must be an existing directory")
        return root

    def _verify_run_spec_inputs(self, run_spec: EvaluateRunSpec | TrainRunSpec, workspace: Path) -> str:
        if run_spec.scenario.path is not None and PurePosixPath(run_spec.scenario.path).parts[0] != "scenarios":
            raise ValueError("Workspace scenario paths must resolve inside scenarios/")
        loaded = load_scenario(run_spec.scenario, workspace_root=workspace)
        if loaded.digest != run_spec.scenario_digest:
            raise ValueError("RunSpec scenario_digest does not match the selected scenario bundle")
        if isinstance(run_spec.policy, SerializedMLPRunPolicy):
            _verify_file_digest(workspace, run_spec.policy.bundle_path, run_spec.policy.bundle_digest)
        if isinstance(run_spec.policy, LocalPythonRunPolicy):
            _verify_file_digest(workspace, run_spec.policy.source.path, run_spec.policy.source.digest)
            for reference in run_spec.policy.assets.values():
                _verify_file_digest(workspace, reference.path, reference.digest)
        if isinstance(run_spec, TrainRunSpec) and run_spec.resume_checkpoint is not None:
            _verify_file_digest(workspace, run_spec.resume_checkpoint.path, run_spec.resume_checkpoint.digest)
        if isinstance(run_spec.treatment, DecisionContextTreatment):
            _verify_file_digest(workspace, run_spec.treatment.driver.path, run_spec.treatment.driver.digest)
        return cast(str, loaded.digest)

    def _read_approved_plan(self, plan_path: Path) -> bytes:
        """Read the direct, non-symlink repository plan selected for a claim."""
        plans_root = self._repo_root / "plans"
        if plan_path.parent != plans_root or not plan_path.name:
            raise ValueError("Experiment plan must be a direct child of the repository plans directory")
        if plan_path.is_symlink() or not plan_path.is_file():
            raise ValueError("Approved experiment plan must be a regular non-symlink file")
        return plan_path.read_bytes()

    def disabled_subagent_message(self, subagent_name: str) -> str | None:
        """Return guidance when an experiment subagent role is disabled."""
        if self._subagents is None:
            return None
        return self._subagents.disabled_message(subagent_name)

    def get(self, experiment_id: str) -> Experiment:
        """Return an experiment by id."""
        experiment = self._registry.get(experiment_id)
        if experiment is None:
            raise KeyError(experiment_id)
        return experiment

    def list_all(self) -> list[Experiment]:
        """Return all experiments."""
        return self._registry.list_all()

    def list_metric_definitions(self) -> list[MetricDefinition]:
        """Return detached metric definitions in configured display order."""
        return [
            metric.model_copy(deep=True)
            for metric in sorted(self._metric_catalog.metrics, key=lambda metric: metric.display_order)
        ]

    def list_statuses(self) -> list[ExperimentStatusDetail]:
        """Return ordered lifecycle status metadata."""
        return [
            ExperimentStatusDetail(
                status=status,
                label=status.value.title(),
                description=status.description,
                terminal=not ALLOWED_TRANSITIONS[status],
                tone=status.tone,
            )
            for status in ExperimentStatus
        ]

    def list_summaries(self) -> list[ExperimentSummary]:
        """Return experiments with current linked-job activity."""
        active_experiment_ids: set[str] = set()
        if self._subagents is not None:
            for job in self._subagents.list_jobs(alive_only=True):
                experiment_id = job.launch_metadata.get(EXPERIMENT_ID_METADATA_KEY)
                if isinstance(experiment_id, str):
                    active_experiment_ids.add(experiment_id)
        return [
            ExperimentSummary(
                **experiment.model_dump(),
                is_running=experiment.id in active_experiment_ids,
            )
            for experiment in self.list_all()
        ]

    def get_activity(self, experiment_id: str) -> ExperimentActivity:
        """Return an experiment with jobs derived from authoritative subagent records."""
        experiment = self.get(experiment_id)
        jobs = self._require_subagents().list_jobs(launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id})
        researcher_jobs: list[SubagentJob] = []
        developer_jobs: list[SubagentJob] = []
        jobs_by_role = {_RESEARCHER_ROLE: researcher_jobs, _DEVELOPER_ROLE: developer_jobs}
        for job in jobs:
            jobs_by_role[_experiment_job_role(job)].append(job)
        return ExperimentActivity(
            experiment=experiment,
            researcher_jobs=researcher_jobs,
            developer_jobs=developer_jobs,
            plan_markdown=_read_markdown(experiment.plan_md_path),
            report_markdown=_read_markdown(experiment.report_md_path),
        )

    def set_status(self, experiment_id: str, status: ExperimentStatus) -> Experiment:
        """Update an experiment lifecycle status."""
        if status in {ExperimentStatus.SUCCESS, ExperimentStatus.FAIL}:
            raise ValueError("Use finalize_experiment to apply a terminal experiment status.")
        updated = self.get(experiment_id)
        previous_status = updated.status
        if previous_status is status:
            return updated
        if status not in ALLOWED_TRANSITIONS[previous_status]:
            raise InvalidExperimentTransitionError(experiment_id, previous_status, status)
        updated.status = status
        updated.updated_at = utc_now()
        self._registry.save(updated)
        payload = _experiment_payload(updated)
        payload["previous_status"] = previous_status.value
        self._publish(ExperimentStatusChanged(payload))
        _LOGGER.info(
            "Experiment %s transitioned from %s to %s.",
            updated.id,
            previous_status.value,
            updated.status.value,
        )
        return updated

    def finalize(
        self,
        experiment_id: str,
        *,
        status: ExperimentStatus,
        report_markdown: str,
        metrics: dict[str, float] | None = None,
        claimed_run_id: str | None = None,
    ) -> Experiment:
        """Write the report, promote configured metrics, and finish an experiment."""
        if status not in {ExperimentStatus.SUCCESS, ExperimentStatus.FAIL}:
            raise ValueError("Final experiment status must be SUCCESS or FAIL.")
        current = self.get(experiment_id)
        previous_status = current.status
        if status not in ALLOWED_TRANSITIONS[current.status]:
            raise InvalidExperimentTransitionError(experiment_id, current.status, status)
        report = report_markdown.strip()
        if not report:
            raise ValueError("Final experiment report must not be empty.")

        if status is ExperimentStatus.SUCCESS and claimed_run_id is None:
            raise ValueError("Successful finalization requires claimed_run_id")
        if status is ExperimentStatus.SUCCESS:
            assert claimed_run_id is not None
            self._load_registered_receipt(experiment_id, claimed_run_id)
        elif claimed_run_id is not None:
            _validate_safe_segment(claimed_run_id, field_name="claimed_run_id")
            self.load_run_spec(experiment_id, run_id=claimed_run_id)

        merged = dict(current.metrics)
        if metrics is not None:
            merged.update(TypeAdapter(dict[str, MetricValue]).validate_python(metrics))
        validated_metrics = TypeAdapter(dict[str, MetricValue]).validate_python(merged)
        definitions = {metric.key: metric for metric in self._metric_catalog.metrics}
        for key, value in validated_metrics.items():
            if key not in definitions:
                raise ValueError(f"Unknown metric: {key}")
            definition = definitions[key]
            if definition.minimum is not None and value < definition.minimum:
                raise ValueError(f"Metric {key} must be >= {definition.minimum}")
            if definition.maximum is not None and value > definition.maximum:
                raise ValueError(f"Metric {key} must be <= {definition.maximum}")
        if status is ExperimentStatus.SUCCESS:
            missing = definitions.keys() - validated_metrics.keys()
            if missing:
                raise ValueError(f"Successful experiments require all configured metrics: {', '.join(sorted(missing))}")
        replacement = current.model_dump()
        replacement.update(metrics=validated_metrics, status=status, updated_at=utc_now())
        validated = Experiment.model_validate(replacement)
        if current.report_md_path is None:
            raise ValueError("Experiment has no report path.")

        workspace, _ = self._require_workspace_paths(current)
        reports_root = self._resolve_output_root(workspace, "reports")
        report_path = _contained(reports_root, current.report_md_path, description="report path")
        if report_path != reports_root / "final-report.md" or report_path.is_symlink():
            raise ValueError("Experiment report path must be reports/final-report.md")
        previous_report = report_path.read_bytes() if report_path.exists() else None
        report_payload = f"{report}\n".encode()
        _atomic_write(report_path, report_payload)
        try:
            self._registry.save(validated)
        except Exception:
            if previous_report is None:
                report_path.unlink(missing_ok=True)
            else:
                _atomic_write(report_path, previous_report)
            raise
        self._publish(ExperimentResultsChanged(_experiment_payload(validated)))
        payload = _experiment_payload(validated)
        payload["previous_status"] = previous_status.value
        self._publish(ExperimentStatusChanged(payload))
        _LOGGER.info(
            "Finalized experiment %s from %s with status %s.",
            validated.id,
            previous_status.value,
            validated.status.value,
        )
        return validated

    def _load_registered_receipt(self, experiment_id: str, run_id: str) -> RunReceipt:
        """Load and revalidate the receipt required for successful finalization."""
        _validate_safe_segment(run_id, field_name="claimed_run_id")
        experiment = self.get(experiment_id)
        claim = experiment.run_claims.get(run_id)
        receipt = experiment.run_receipts.get(run_id)
        if claim is None or receipt is None:
            raise ValueError("Successful finalization requires a registered run receipt")
        workspace, _ = self._require_workspace_paths(experiment)
        receipt_path = workspace / "runs" / run_id / "receipt.json"
        _reject_symlink_path(workspace, receipt_path, description="Run receipt")
        if not receipt_path.is_file() or receipt_path.read_bytes() != canonical_run_receipt_bytes(receipt):
            raise ValueError("Registered run receipt does not match receipt.json")
        if (
            receipt.experiment_id != experiment_id
            or receipt.run_id != run_id
            or receipt.run_spec_digest != claim.run_spec_digest
            or receipt.scenario_digest != claim.scenario_digest
            or receipt.approved_plan_digest != claim.approved_plan_digest
        ):
            raise ValueError("Registered run receipt does not match the immutable claim")
        self.load_run_spec(experiment_id, run_id=run_id)
        for artifact in receipt.artifacts:
            _verify_file_digest(workspace, artifact.path, artifact.digest)
        return receipt

    async def dispatch_researcher(
        self,
        experiment_id: str,
        prompt: str,
        *,
        launch_metadata: dict[str, object] | None = None,
    ) -> SubagentJob:
        """Dispatch research and link the new job to its experiment."""
        experiment = self.get(experiment_id)
        if experiment.status not in {ExperimentStatus.DRAFT, ExperimentStatus.RESEARCH, ExperimentStatus.EVALUATE}:
            raise InvalidExperimentTransitionError(experiment_id, experiment.status, ExperimentStatus.RESEARCH)
        job = await self._dispatch(
            _RESEARCHER_ROLE,
            experiment_id,
            prompt,
            launch_metadata=launch_metadata,
        )
        self.set_status(experiment_id, ExperimentStatus.RESEARCH)
        return job

    async def dispatch_developer(
        self,
        experiment_id: str,
        prompt: str,
        *,
        thread_id: str | None = None,
        launch_metadata: dict[str, object] | None = None,
    ) -> SubagentJob:
        """Dispatch development and link the new job to its experiment."""
        experiment = self.get(experiment_id)
        if experiment.status not in {
            ExperimentStatus.DRAFT,
            ExperimentStatus.RESEARCH,
            ExperimentStatus.DEVELOP,
            ExperimentStatus.EVALUATE,
        }:
            raise InvalidExperimentTransitionError(experiment_id, experiment.status, ExperimentStatus.DEVELOP)
        job = await self._dispatch(
            _DEVELOPER_ROLE,
            experiment_id,
            prompt,
            thread_id=thread_id,
            launch_metadata=launch_metadata,
        )
        self.set_status(experiment_id, ExperimentStatus.DEVELOP)
        return job

    async def continue_job(self, experiment_id: str, run_id: str, prompt: str) -> SubagentJob:
        """Continue an interrupted experiment job and retain its role in job history."""
        self.get(experiment_id)
        subagents = self._require_subagents()
        try:
            original = subagents.get_job(run_id)
        except KeyError as exc:
            raise ValueError(f"Subagent job {run_id} is not linked to experiment {experiment_id}.") from exc
        if original.launch_metadata.get(EXPERIMENT_ID_METADATA_KEY) != experiment_id:
            raise ValueError(f"Subagent job {run_id} is not linked to experiment {experiment_id}.")
        _experiment_job_role(original)
        return await subagents.continue_interrupted_job(run_id, prompt)

    def _publish(self, event: ExperimentCreated | ExperimentStatusChanged | ExperimentResultsChanged) -> None:
        """Publish an experiment event when the service has an event bus."""
        if self._event_bus is not None:
            event.publish(self._event_bus)

    def _require_subagents(self) -> SubagentService:
        """Return the configured subagent service or raise a clear error."""
        if self._subagents is None:
            raise RuntimeError("Experiment subagent integration is not configured.")
        return self._subagents

    async def _dispatch(
        self,
        role: str,
        experiment_id: str,
        prompt: str,
        *,
        thread_id: str | None = None,
        launch_metadata: dict[str, object] | None = None,
    ) -> SubagentJob:
        """Dispatch experiment work with durable routing metadata."""
        metadata = dict(launch_metadata or {})
        metadata[EXPERIMENT_ID_METADATA_KEY] = experiment_id
        metadata[EXPERIMENT_JOB_ROLE_METADATA_KEY] = role
        job = await self._require_subagents().dispatch(
            role,
            prompt,
            thread_id=thread_id,
            launch_metadata=metadata,
        )
        _LOGGER.info("Dispatched %s job %s for experiment %s.", role, job.run_id, experiment_id)
        return job


def _experiment_payload(experiment: Experiment) -> dict[str, object]:
    """Return the standard event payload for an experiment record."""
    return experiment.model_dump(mode="json")


def _experiment_job_role(job: SubagentJob) -> str:
    """Return and validate an experiment job's persisted role metadata."""
    role = job.launch_metadata.get(EXPERIMENT_JOB_ROLE_METADATA_KEY)
    role = cast(str | None, role)
    if role not in {_RESEARCHER_ROLE, _DEVELOPER_ROLE}:
        raise ValueError(f"Subagent job {job.run_id} has invalid experiment role metadata: {role!r}.")
    return role


def _read_markdown(path: Path | None) -> str | None:
    """Return markdown artifact content when the path exists."""
    if path is None or not path.is_file():
        return None
    content = path.read_text(encoding="utf-8").strip()
    return content or None


def _validate_safe_segment(value: str, *, field_name: str) -> None:
    path = Path(value)
    if not value or path.is_absolute() or len(path.parts) != 1 or value in {".", ".."}:
        raise ValueError(f"{field_name} must be one non-empty relative path segment")


def _contained(root: Path, path: Path, *, description: str) -> Path:
    resolved_root = root.expanduser().resolve()
    candidate = path.expanduser()
    if not candidate.is_absolute():
        candidate = resolved_root / candidate
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"{description} must resolve inside {resolved_root}") from exc
    return resolved


def _verify_file_digest(workspace: Path, relative_path: str, expected: str) -> None:
    path = workspace.joinpath(*PurePosixPath(relative_path).parts)
    _reject_symlink_path(workspace, path, description=f"Input file {relative_path}")
    path = _contained(workspace, path, description="input path")
    if not path.is_file():
        raise ValueError(f"Input file {relative_path} must be a regular file")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Input digest mismatch for {relative_path}")


def _reject_symlink_path(root: Path, path: Path, *, description: str, allow_missing: bool = False) -> None:
    relative = path.relative_to(root)
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"{description} cannot contain symlinks")
        if not current.exists():
            if allow_missing:
                return
            raise ValueError(f"{description} does not exist")


def _atomic_write(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        _exclusive_write(temporary, payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _exclusive_write(path: Path, payload: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as file:
            descriptor = -1
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
    except Exception:
        path.unlink(missing_ok=True)
        raise
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _exclusive_atomic_write(path: Path, payload: bytes) -> None:
    """Publish a complete new file atomically without replacing an existing path."""
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        _exclusive_write(temporary, payload)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_run_spec_yaml(source: Path) -> EvaluateRunSpec | TrainRunSpec:
    if not source.is_file():
        raise FileNotFoundError(f"RunSpec draft does not exist: {source}")
    try:
        value = yaml.load(source.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except ConstructorError as exc:
        detail = ": duplicate key" if "duplicate mapping key" in str(exc) else ""
        raise ValueError(f"Invalid RunSpec YAML at {source}{detail}") from None
    except (UnicodeDecodeError, yaml.YAMLError):
        raise ValueError(f"Invalid RunSpec YAML at {source}") from None
    if not isinstance(value, dict):
        raise ValueError(f"RunSpec YAML must contain a mapping: {source}")
    return validate_run_spec(value)


def _load_json_mapping(payload: bytes, *, source: Path) -> dict[str, object]:
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid claimed RunSpec JSON at {source}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Claimed RunSpec JSON must contain a mapping: {source}")
    return cast(dict[str, object], value)


def _run_artifact_paths(run_spec: EvaluateRunSpec | TrainRunSpec) -> list[str]:
    artifacts = run_spec.artifacts
    return [
        path
        for path in (
            artifacts.run_output_dir,
            artifacts.checkpoint_dir,
            artifacts.policy_bundle_path,
        )
        if path is not None
    ]
