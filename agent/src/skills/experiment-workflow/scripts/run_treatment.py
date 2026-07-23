#!/usr/bin/env python3
"""Run or validate one trusted local Inventory Lab treatment."""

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
from pathlib import Path
from types import ModuleType
from typing import Any

# Validate-only must not create import caches, including beside a trusted driver.
# Set this before importing repository modules or loading the driver.
sys.dont_write_bytecode = True

import torch  # noqa: E402

from inventory_lab.config import load_experiment  # noqa: E402
from inventory_lab.envs import (  # noqa: E402
    ExperimentComponents,
    load_experiment_components,
)
from inventory_lab.evaluation import (  # noqa: E402
    build_manifest,
    run_monte_carlo_evaluation,
    save_results,
)

WORKER_CONTRACT_VERSION = 1
_DRIVER_RESULT_KEYS = frozenset(
    {
        "policy",
        "lead_time_forecaster",
        "action_metric_mask",
        "metadata",
    }
)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_non_finite_constant(value: str) -> Any:
    raise ValueError(f"non-JSON numeric constant: {value}")


def parse_parameters_json(value: str) -> dict[str, Any]:
    """Decode a strict JSON object while rejecting duplicate keys."""
    try:
        decoded = json.loads(
            value,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite_constant,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"invalid parameters JSON: {exc}") from exc
    if not isinstance(decoded, dict):
        raise argparse.ArgumentTypeError("--parameters-json must decode to a JSON object")
    try:
        _strict_json_mapping(decoded, label="parameters JSON")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid parameters JSON: {exc}") from exc
    return decoded


def parse_treatment_id(value: str) -> str:
    """Require a nonempty stable treatment identifier."""
    if not value.strip():
        raise argparse.ArgumentTypeError("--treatment-id must not be empty")
    return value


def resolve_driver_reference(value: str) -> tuple[Path, str, str]:
    """Resolve ``FILE:CALLABLE`` into an absolute file and canonical reference."""
    if value.count(":") != 1:
        raise ValueError("--driver must use the form FILE:CALLABLE")
    file_text, callable_name = value.split(":", maxsplit=1)
    if not file_text or not callable_name or not callable_name.isidentifier():
        raise ValueError("--driver must use the form FILE:CALLABLE")

    driver_path = Path(file_text).expanduser().resolve()
    if not driver_path.is_file():
        raise ValueError(f"driver file does not exist: {driver_path}")
    return driver_path, callable_name, f"{driver_path}:{callable_name}"


def _load_driver_module(driver_path: Path) -> ModuleType:
    module_suffix = hashlib.sha256(str(driver_path).encode()).hexdigest()
    module_name = f"_inventory_lab_treatment_driver_{module_suffix}"
    spec = importlib.util.spec_from_file_location(module_name, driver_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"could not load driver module: {driver_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


def load_driver_factory(value: str) -> tuple[Callable[..., Any], str]:
    """Load and validate the trusted local factory named by ``FILE:CALLABLE``."""
    driver_path, callable_name, canonical_reference = resolve_driver_reference(value)
    module = _load_driver_module(driver_path)
    factory = getattr(module, callable_name, None)
    if not callable(factory):
        raise ValueError(f"driver factory is not callable: {canonical_reference}")
    return factory, canonical_reference


def _strict_json_mapping(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    try:
        encoded = json.dumps(
            value,
            allow_nan=False,
            check_circular=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        decoded = json.loads(encoded)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain only finite JSON values: {exc}") from exc
    if not isinstance(decoded, dict):
        raise ValueError(f"{label} must serialize to a JSON object")
    return decoded


def validate_driver_result(
    result: Any,
    components: ExperimentComponents,
) -> dict[str, Any]:
    """Validate the driver's exact version-1 result mapping."""
    if not isinstance(result, Mapping):
        raise ValueError("driver factory result must be a mapping")

    result_keys = set(result.keys())
    if result_keys != _DRIVER_RESULT_KEYS:
        missing = sorted(_DRIVER_RESULT_KEYS - result_keys)
        extra = sorted(repr(key) for key in result_keys - _DRIVER_RESULT_KEYS)
        raise ValueError(
            "driver factory result must contain exactly "
            f"{sorted(_DRIVER_RESULT_KEYS)!r}; missing={missing!r}, extra={extra!r}"
        )

    policy = result["policy"]
    if not callable(policy):
        raise ValueError("driver result 'policy' must be callable")

    forecaster = result["lead_time_forecaster"]
    if forecaster is not None and not callable(getattr(forecaster, "forecast", None)):
        raise ValueError(
            "driver result 'lead_time_forecaster' must be None or expose a callable forecast"
        )

    action_metric_mask = result["action_metric_mask"]
    if action_metric_mask is not None:
        if not isinstance(action_metric_mask, torch.Tensor):
            raise ValueError("driver result 'action_metric_mask' must be None or a torch.Tensor")
        expected_shape = (components.graph.num_actions,)
        if action_metric_mask.dtype != torch.bool:
            raise ValueError("driver result 'action_metric_mask' must have dtype torch.bool")
        if tuple(action_metric_mask.shape) != expected_shape:
            raise ValueError(
                "driver result 'action_metric_mask' must have shape "
                f"{expected_shape}, got {tuple(action_metric_mask.shape)}"
            )
        expected_device = torch.device(components.device)
        if action_metric_mask.device != expected_device:
            raise ValueError(
                "driver result 'action_metric_mask' must be on the simulator device "
                f"{expected_device}, got {action_metric_mask.device}"
            )

    metadata = _strict_json_mapping(result["metadata"], label="driver result 'metadata'")
    return {
        "policy": policy,
        "lead_time_forecaster": forecaster,
        "action_metric_mask": action_metric_mask,
        "metadata": metadata,
    }


def _runtime_presence(treatment: Mapping[str, Any]) -> dict[str, bool]:
    return {
        "action_metric_mask_active": treatment["action_metric_mask"] is not None,
        "lead_time_forecaster_active": treatment["lead_time_forecaster"] is not None,
    }


def _validation_payload(
    *,
    components: ExperimentComponents,
    experiment_path: Path,
    base_dir: Path | None,
    driver_reference: str,
    treatment_id: str,
    parameters: dict[str, Any],
    treatment: Mapping[str, Any],
) -> dict[str, Any]:
    experiment = components.experiment
    evaluation = experiment.evaluation
    return {
        "experiment": {
            "base_dir": str(base_dir) if base_dir is not None else None,
            "device": components.device,
            "episode_horizon": experiment.simulator.episode_horizon,
            "measurement_steps": evaluation.measurement_steps,
            "name": experiment.metadata.name,
            "num_episodes": evaluation.num_episodes,
            "path": str(experiment_path),
            "seeds": evaluation.seeds,
            "warmup_steps": evaluation.warmup_steps,
        },
        "mode": "validate-only",
        "status": "validated",
        "treatment": {
            "driver": driver_reference,
            "id": treatment_id,
            "metadata": treatment["metadata"],
            "parameters": parameters,
            "runtime": _runtime_presence(treatment),
        },
        "worker_contract_version": WORKER_CONTRACT_VERSION,
    }


def _emit_success(payload: Mapping[str, Any]) -> None:
    sys.stdout.write(
        json.dumps(
            payload,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    )


def _flush_native_stdio_buffers() -> None:
    """Flush process-wide C stdio buffers before restoring stdout."""
    process_library = ctypes.CDLL(None, use_errno=True)
    fflush = process_library.fflush
    fflush.argtypes = (ctypes.c_void_p,)
    fflush.restype = ctypes.c_int
    if fflush(None) != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, "failed to flush native stdio buffers")


@contextlib.contextmanager
def _redirect_runtime_stdout_to_stderr() -> Any:
    """Route Python and inherited process stdout to stderr during runtime."""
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


def _claim_output_root(output_dir: Path) -> None:
    """Exclusively claim the final output-root component."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        output_dir.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise ValueError(f"--output-dir must name an absent path: {output_dir}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate or execute one trusted local Inventory Lab treatment."
    )
    parser.add_argument("--experiment", required=True, type=Path, help="Base experiment YAML.")
    parser.add_argument(
        "--base-dir",
        type=Path,
        help="Optional config root passed to load_experiment.",
    )
    parser.add_argument(
        "--driver",
        required=True,
        help="Trusted local treatment factory as FILE:CALLABLE.",
    )
    parser.add_argument(
        "--treatment-id",
        required=True,
        type=parse_treatment_id,
        help="Nonempty stable treatment identifier.",
    )
    parser.add_argument(
        "--parameters-json",
        required=True,
        type=parse_parameters_json,
        help="JSON object passed unchanged to the driver factory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Absent output root required for execution.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate without simulation or worker-owned filesystem writes.",
    )
    return parser


def _run(args: argparse.Namespace) -> dict[str, Any]:
    if args.validate_only:
        if args.output_dir is not None:
            raise ValueError("--output-dir is forbidden with --validate-only")
    elif args.output_dir is None:
        raise ValueError("--output-dir is required for execution")

    output_dir = (
        args.output_dir.expanduser().absolute() if args.output_dir is not None else None
    )
    parameters_snapshot = _strict_json_mapping(
        args.parameters_json,
        label="parameters JSON",
    )

    experiment_path = args.experiment.expanduser().resolve()
    base_dir = args.base_dir.expanduser().resolve() if args.base_dir is not None else None
    if base_dir is None:
        experiment = load_experiment(experiment_path)
    else:
        experiment = load_experiment(experiment_path, base_dir=base_dir)
    components = load_experiment_components(experiment)

    factory, driver_reference = load_driver_factory(args.driver)
    driver_result = factory(components, args.parameters_json)
    treatment = validate_driver_result(driver_result, components)

    if args.validate_only:
        return _validation_payload(
            components=components,
            experiment_path=experiment_path,
            base_dir=base_dir,
            driver_reference=driver_reference,
            treatment_id=args.treatment_id,
            parameters=parameters_snapshot,
            treatment=treatment,
        )

    assert output_dir is not None
    _claim_output_root(output_dir)
    runtime_presence = _runtime_presence(treatment)
    manifest = build_manifest(
        components.experiment,
        run_type="evaluate",
        device=components.device,
        extra={
            "worker_contract_version": WORKER_CONTRACT_VERSION,
            "treatment": {
                "id": args.treatment_id,
                "driver": driver_reference,
                "parameters": parameters_snapshot,
                "metadata": treatment["metadata"],
                "runtime": runtime_presence,
            },
        },
    )
    result = run_monte_carlo_evaluation(
        components.experiment,
        treatment["policy"],
        graph=components.graph,
        device=components.device,
        lead_time_forecaster=treatment["lead_time_forecaster"],
        action_metric_mask=treatment["action_metric_mask"],
    )
    manifest.finalize(result.wall_clock_seconds)
    run_dir = save_results(result, output_dir=output_dir, manifest=manifest)
    if run_dir is None:
        raise RuntimeError("Inventory Lab did not create a run directory")
    return {
        "run_dir": str(run_dir.resolve()),
        "status": "completed",
        "treatment_id": args.treatment_id,
        "worker_contract_version": WORKER_CONTRACT_VERSION,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        with _redirect_runtime_stdout_to_stderr():
            payload = _run(args)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    _emit_success(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
