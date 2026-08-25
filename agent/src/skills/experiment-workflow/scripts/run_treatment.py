#!/usr/bin/env python3
"""Execute one immutable assistant-managed evaluation run claim."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import importlib.util
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Any, cast
from urllib.parse import urlparse

sys.dont_write_bytecode = True

import torch  # noqa: E402

from inventory_lab.config import (  # noqa: E402
    DynamicSSPolicyConfig,
    LocalPythonPolicyConfig,
    MLflowConfig,
    MLflowTrackingConfig,
    TensorBoardConfig,
    TensorBoardTrackingConfig,
    TrackingConfig,
    TrackingProtocol,
    load_scenario_components,
    resolve_launcher_runtime,
)
from inventory_lab.distributed import init_resolved_runtime  # noqa: E402
from inventory_lab.evaluation import run_scenario_evaluation, save_results  # noqa: E402
from inventory_lab.evaluation.manifest import ExecutionIdentity  # noqa: E402
from inventory_lab.policies import build_evaluation_policy  # noqa: E402
from inventory_lab.tracking import create_tracker  # noqa: E402

_DRIVER_RESULT_KEYS = frozenset({"policy_input_provider", "action_metric_mask", "metadata"})


def _load_driver_module(driver_path: Path) -> ModuleType:
    module_name = f"_inventory_lab_treatment_{hashlib.sha256(str(driver_path).encode()).hexdigest()}"
    spec = importlib.util.spec_from_file_location(module_name, driver_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"could not load treatment driver: {driver_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


def _load_driver_factory(driver_path: Path) -> Callable[..., Any]:
    module = _load_driver_module(driver_path)
    factory = getattr(module, "build_treatment", None)
    if not callable(factory):
        raise ValueError("treatment driver must expose callable build_treatment")
    return cast(Callable[..., Any], factory)


def _strict_json_mapping(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    try:
        decoded = json.loads(json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain only finite JSON values") from exc
    return cast(dict[str, Any], decoded)


def _validate_driver_result(result: Any, components: Any) -> dict[str, Any]:
    if not isinstance(result, Mapping) or set(result) != _DRIVER_RESULT_KEYS:
        raise ValueError(f"driver result must contain exactly {sorted(_DRIVER_RESULT_KEYS)!r}")
    provider = result["policy_input_provider"]
    if provider is not None and not callable(getattr(provider, "resolve", None)):
        raise ValueError("policy_input_provider must expose callable resolve")
    mask = result["action_metric_mask"]
    if mask is not None:
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
            raise ValueError("action_metric_mask must be a Boolean tensor")
        if tuple(mask.shape) != (components.graph.num_actions,):
            raise ValueError("action_metric_mask shape does not match the scenario graph")
        if mask.device != torch.device(components.device):
            raise ValueError("action_metric_mask must be on the simulator device")
    return {
        "policy_input_provider": provider,
        "action_metric_mask": mask,
        "metadata": _strict_json_mapping(result["metadata"], label="driver metadata"),
    }


def _workspace_path(service: Any, experiment_id: str) -> Path:
    workspace = service.get(experiment_id).workspace_path
    if workspace is None:
        raise ValueError("historical experiment has no managed workspace")
    return cast(Path, workspace)


def _resolve_workspace_file(workspace: Path, relative_path: str) -> Path:
    path = workspace.joinpath(*PurePosixPath(relative_path).parts)
    resolved = path.resolve(strict=True)
    if path.is_symlink() or not resolved.is_relative_to(workspace.resolve()) or not resolved.is_file():
        raise ValueError("bound treatment driver must be a regular workspace file")
    return resolved


def _output_path(workspace: Path, relative_path: str, run_id: str) -> Path:
    path = workspace.joinpath(*PurePosixPath(relative_path).parts)
    claimed_run_dir = workspace / "runs" / run_id
    if not path.is_relative_to(claimed_run_dir):
        raise ValueError("run output directory must stay inside the claimed run")
    current = claimed_run_dir
    for part in ("", *path.relative_to(claimed_run_dir).parts):
        current = current if not part else current / part
        if current.is_symlink():
            raise ValueError("run output directory cannot contain symlinks")
        if not current.exists():
            break
    resolved = path.resolve(strict=False)
    run_dir = claimed_run_dir.resolve()
    if not resolved.is_relative_to(run_dir):
        raise ValueError("run output directory must stay inside the claimed run")
    if resolved == run_dir:
        entries = list(resolved.iterdir())
        if len(entries) != 1 or entries[0].name != "run-spec.json":
            raise ValueError("claimed run directory must contain only run-spec.json before execution")
    elif resolved.exists():
        raise ValueError("run output directory must be absent before execution")
    return resolved


def _managed_local_path(
    value: str,
    *,
    workspace: Path,
    output_root: Path,
    label: str,
) -> Path:
    relative = PurePosixPath(value)
    if value != relative.as_posix() or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{label} must be a safe workspace-relative path")
    path = workspace.joinpath(*relative.parts)
    resolved = path.resolve(strict=False)
    if not resolved.is_relative_to(output_root.resolve(strict=False)):
        raise ValueError(f"{label} must stay inside the run output directory")
    current = workspace
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"{label} cannot contain symlinks")
        if not current.exists():
            break
    return resolved


def _managed_uri(
    value: str,
    *,
    workspace: Path,
    output_root: Path,
    label: str,
) -> tuple[str, bool]:
    parsed = urlparse(value)
    if parsed.scheme not in {"", "file", "sqlite"}:
        return value, False
    if parsed.query or parsed.fragment or parsed.params:
        raise ValueError(f"{label} local URI cannot contain parameters, a query, or a fragment")
    if parsed.scheme == "file":
        if parsed.netloc not in {"", "localhost"}:
            raise ValueError(f"{label} local file URI cannot name a remote host")
        raw_path = parsed.path.lstrip("/")
    elif parsed.scheme == "sqlite":
        prefix = "sqlite:///"
        if not value.startswith(prefix) or value.startswith("sqlite:////"):
            raise ValueError(f"{label} must use a workspace-relative sqlite:/// URI")
        raw_path = value[len(prefix) :]
    else:
        raw_path = value
    path = _managed_local_path(
        raw_path,
        workspace=workspace,
        output_root=output_root,
        label=label,
    )
    if parsed.scheme == "file":
        return path.as_uri(), True
    if parsed.scheme == "sqlite":
        return f"sqlite:///{path}", True
    return str(path), True


def _managed_tracking_config(
    protocol: TrackingProtocol,
    *,
    workspace: Path,
    output_root: Path,
) -> TrackingConfig:
    tensorboard = TensorBoardConfig(enabled=False)
    mlflow = MLflowConfig(enabled=False)
    for backend in protocol.backends:
        if isinstance(backend, TensorBoardTrackingConfig):
            log_dir = _managed_local_path(
                backend.log_dir,
                workspace=workspace,
                output_root=output_root,
                label="TensorBoard log_dir",
            )
            tensorboard = TensorBoardConfig(enabled=True, log_dir=str(log_dir))
            continue
        if not isinstance(backend, MLflowTrackingConfig):
            raise ValueError(f"unsupported tracking backend: {backend.kind}")
        tracking_uri, tracking_is_local = _managed_uri(
            backend.tracking_uri,
            workspace=workspace,
            output_root=output_root,
            label="MLflow tracking_uri",
        )
        artifact_location = backend.artifact_location
        if artifact_location is None and tracking_is_local:
            artifact_location = str(output_root / "mlflow-artifacts")
        elif artifact_location is not None:
            artifact_location, _ = _managed_uri(
                artifact_location,
                workspace=workspace,
                output_root=output_root,
                label="MLflow artifact_location",
            )
        mlflow = MLflowConfig(
            enabled=True,
            tracking_uri=tracking_uri,
            artifact_location=artifact_location,
            experiment_name=backend.experiment_name,
            run_name=backend.run_name,
            tags=backend.tags,
        )
    return TrackingConfig(tensorboard=tensorboard, mlflow=mlflow)


@contextlib.contextmanager
def _frozen_tracking_environment() -> Any:
    names = ("MLFLOW_TRACKING_URI", "MLFLOW_ARTIFACT_URI")
    saved = {name: os.environ.pop(name) for name in names if name in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)


def _validate_completed_result_identity(result: Any, *, scenario_digest: str) -> None:
    """Validate a completed evaluation identity before activating output backends."""
    metadata = getattr(result, "metadata", None)
    if not isinstance(metadata, Mapping):
        raise ValueError("evaluation result metadata must be a mapping")
    raw_identity = metadata.get("execution_identity")
    if not isinstance(raw_identity, Mapping):
        raise ValueError("evaluation result metadata must contain execution_identity")
    identity = ExecutionIdentity.from_mapping(raw_identity)
    if getattr(result, "execution_identity", None) != identity:
        raise ValueError("evaluation result execution identity does not match metadata")
    if metadata.get("scenario_digest") != scenario_digest:
        raise ValueError("evaluation result scenario digest does not match the claimed RunSpec")
    if identity.source_scenario_digest != scenario_digest:
        raise ValueError("execution identity source digest does not match the claimed RunSpec")


def _execute(service: Any, experiment_id: str, run_id: str) -> dict[str, Any] | None:
    # Loading verifies the snapshot and every digest-bound input before simulator allocation.
    run_spec = service.load_run_spec(experiment_id, run_id=run_id)
    if run_spec.mode != "evaluate" or run_spec.policy.kind not in {
        "dynamic_ss_policy",
        "local_python_policy",
    }:
        raise ValueError("this worker supports dynamic and local-Python evaluation claims only")
    resolved_runtime = resolve_launcher_runtime(run_spec.runtime)
    dist_info = init_resolved_runtime(resolved_runtime)
    workspace = _workspace_path(service, experiment_id)
    output_root = _output_path(workspace, run_spec.artifacts.run_output_dir, run_id)
    tracking_config = _managed_tracking_config(
        run_spec.tracking,
        workspace=workspace,
        output_root=output_root,
    )
    execution_components = load_scenario_components(
        run_spec.scenario,
        device=resolved_runtime.device,
        workspace_root=workspace,
    )

    treatment: dict[str, Any] = {
        "policy_input_provider": None,
        "action_metric_mask": None,
        "metadata": {},
    }
    if run_spec.treatment.kind == "decision_context":
        driver_path = _resolve_workspace_file(workspace, run_spec.treatment.driver.path)
        factory = _load_driver_factory(driver_path)
        treatment_components = load_scenario_components(
            run_spec.scenario,
            device=resolved_runtime.device,
            workspace_root=workspace,
        )
        treatment = _validate_driver_result(
            factory(treatment_components, dict(run_spec.treatment.parameters)),
            execution_components,
        )

    if isinstance(run_spec.policy, DynamicSSPolicyConfig):
        policy_config: DynamicSSPolicyConfig | LocalPythonPolicyConfig = run_spec.policy
        policy_components = execution_components
        policy_root: Path | None = None
    else:
        policy_config = LocalPythonPolicyConfig(
            source_path=run_spec.policy.source.path,
            parameters=run_spec.policy.parameters,
            asset_paths={name: reference.path for name, reference in run_spec.policy.assets.items()},
        )
        policy_components = load_scenario_components(
            run_spec.scenario,
            device=resolved_runtime.device,
            workspace_root=workspace,
        )
        policy_root = workspace
    policy = build_evaluation_policy(
        policy_config,
        policy_components.graph,
        scenario_digest=run_spec.scenario_digest,
        device=resolved_runtime.device,
        policy_root=policy_root,
    )
    result = run_scenario_evaluation(
        scenario_components=execution_components,
        policy=policy,
        runtime=run_spec.runtime,
        resolved_runtime=resolved_runtime,
        evaluation_protocol=run_spec.evaluation_protocol,
        horizon=run_spec.horizon,
        dist_info=dist_info,
        policy_input_provider=treatment["policy_input_provider"],
        action_metric_mask=treatment["action_metric_mask"],
    )
    _validate_completed_result_identity(result, scenario_digest=run_spec.scenario_digest)

    if dist_info.rank != 0:
        return None

    with _frozen_tracking_environment():
        tracker = create_tracker(tracking_config)
    tracker.start_run(
        run_name=run_id,
        params={
            "experiment_id": experiment_id,
            "run_id": run_id,
            "scenario_digest": run_spec.scenario_digest,
        },
    )
    try:
        tracker.log_summary(result.summary)
        run_dir = save_results(result, output_dir=output_root, tracker=tracker)
    finally:
        tracker.end_run()
    if run_dir is None:
        raise RuntimeError("Inventory Lab did not persist evaluation outputs")
    claim_snapshot = workspace / "runs" / run_id / "run-spec.json"
    artifact_paths = sorted(
        path.relative_to(workspace).as_posix()
        for path in output_root.rglob("*")
        if path.is_file() and path != claim_snapshot
    )
    receipt = service.register_run_receipt(
        experiment_id,
        run_id,
        artifact_paths=artifact_paths,
    )
    return {
        "experiment_id": experiment_id,
        "run_id": run_id,
        "run_spec_digest": receipt.run_spec_digest,
        "status": "completed",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Execute one immutable assistant-managed run claim.")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--run-id", required=True)
    return parser


def _flush_native_stdio_buffers() -> None:
    process_library = ctypes.CDLL(None, use_errno=True)
    fflush = process_library.fflush
    fflush.argtypes = (ctypes.c_void_p,)
    fflush.restype = ctypes.c_int
    if fflush(None) != 0:
        raise OSError(ctypes.get_errno(), "failed to flush native stdio buffers")


@contextlib.contextmanager
def _redirect_runtime_stdout_to_stderr() -> Any:
    sys.stdout.flush()
    saved_stdout_fd = os.dup(1)
    try:
        os.dup2(2, 1)
        with contextlib.redirect_stdout(sys.stderr):
            yield
    finally:
        try:
            sys.stderr.flush()
            _flush_native_stdio_buffers()
        finally:
            os.dup2(saved_stdout_fd, 1)
            os.close(saved_stdout_fd)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        with _redirect_runtime_stdout_to_stderr():
            experiments = importlib.import_module("inventory_lab_assistant.experiments")
            payload = _execute(experiments.ExperimentService.from_config(), args.experiment_id, args.run_id)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if payload is not None:
        print(json.dumps(payload, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
