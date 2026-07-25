"""Focused tests for the generic single-treatment worker."""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import math
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

WORKER_PATH = (
    Path(__file__).resolve().parents[1]
    / "src/skills/experiment-workflow/scripts/run_treatment.py"
)
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _load_worker() -> Any:
    spec = importlib.util.spec_from_file_location("experiment_treatment_worker", WORKER_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def worker() -> Any:
    return _load_worker()


@pytest.fixture(autouse=True)
def configured_policy(worker: Any, monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Keep worker unit tests focused on orchestration around policy construction."""
    policy = Mock()
    monkeypatch.setattr(worker, "build_policy", Mock(return_value=policy))
    return policy


@pytest.fixture
def components() -> SimpleNamespace:
    experiment = SimpleNamespace(
        metadata=SimpleNamespace(name="tiny", seed=11),
        policy=object(),
        simulator=SimpleNamespace(episode_horizon=5),
        evaluation=SimpleNamespace(
            measurement_steps=3,
            num_episodes=2,
            seeds=[11, 12],
            warmup_steps=2,
        ),
    )
    return SimpleNamespace(
        device="cpu",
        experiment=experiment,
        graph=SimpleNamespace(num_actions=3),
    )


def _valid_result() -> dict[str, Any]:
    return {
        "policy_input_provider": None,
        "action_metric_mask": torch.tensor([True, False, True]),
        "metadata": {"family": "test"},
    }


@pytest.mark.parametrize(
    "raw",
    [
        "[]",
        "1",
        '"value"',
        "null",
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"factor": 1e400}',
        '{"x": 1, "x": 2}',
        "{",
    ],
)
def test_experiment_treatment_worker_rejects_invalid_parameters_json(
    worker: Any,
    raw: str,
) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        worker.parse_parameters_json(raw)


def test_experiment_treatment_worker_preserves_parameters_object(worker: Any) -> None:
    decoded = worker.parse_parameters_json('{"nested":{"value":0.25}}')
    assert decoded == {"nested": {"value": 0.25}}


def test_experiment_treatment_worker_rejects_overflow_before_factory_or_evaluator(
    worker: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = Mock()
    evaluator = Mock()
    monkeypatch.setattr(worker, "load_driver_factory", factory)
    monkeypatch.setattr(worker, "run_monte_carlo_evaluation", evaluator)

    with pytest.raises(SystemExit):
        worker.main(
            [
                "--experiment",
                "unused.yaml",
                "--driver",
                "unused.py:build",
                "--treatment-id",
                "candidate",
                "--parameters-json",
                '{"factor":1e400}',
                "--validate-only",
            ]
        )

    factory.assert_not_called()
    evaluator.assert_not_called()


@pytest.mark.parametrize("value", ["", " ", "\t"])
def test_experiment_treatment_worker_rejects_empty_treatment_id(
    worker: Any,
    value: str,
) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        worker.parse_treatment_id(value)


def test_experiment_treatment_worker_loads_local_driver_factory_once(
    worker: Any,
    tmp_path: Path,
) -> None:
    driver = tmp_path / "driver.py"
    driver.write_text(
        "calls = 0\n"
        "def build(components, parameters):\n"
        "    global calls\n"
        "    calls += 1\n"
        "    return components, parameters\n"
    )

    factory, reference = worker.load_driver_factory(f"{driver}:build")
    components = object()
    parameters = {"value": 2}

    assert factory(components, parameters) == (components, parameters)
    assert factory.__module__ in sys.modules
    assert sys.modules[factory.__module__].calls == 1
    assert reference == f"{driver.resolve()}:build"


@pytest.mark.parametrize(
    "reference",
    [
        "missing-separator",
        ":build",
        "driver.py:",
        "driver.py:build:extra",
        "driver.py:not.dotted",
    ],
)
def test_experiment_treatment_worker_rejects_malformed_driver_reference(
    worker: Any,
    reference: str,
) -> None:
    with pytest.raises(ValueError, match="FILE:CALLABLE"):
        worker.resolve_driver_reference(reference)


def test_experiment_treatment_worker_rejects_missing_and_noncallable_driver(
    worker: Any,
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        worker.load_driver_factory(f"{tmp_path / 'missing.py'}:build")

    driver = tmp_path / "driver.py"
    driver.write_text("build = 3\n")
    with pytest.raises(ValueError, match="not callable"):
        worker.load_driver_factory(f"{driver}:build")


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda result: result.pop("metadata"), "exactly"),
        (lambda result: result.pop("policy_input_provider"), "exactly"),
        (lambda result: result.update({"policy": Mock()}), "exactly"),
        (
            lambda result: result.update({"policy_input_provider": object()}),
            "policy_input_provider",
        ),
        (lambda result: result.update({"action_metric_mask": [True]}), "torch.Tensor"),
        (
            lambda result: result.update(
                {"action_metric_mask": torch.tensor([1, 0, 1])}
            ),
            "dtype",
        ),
        (
            lambda result: result.update(
                {"action_metric_mask": torch.tensor([True, False])}
            ),
            "shape",
        ),
        (lambda result: result.update({"metadata": []}), "mapping"),
        (lambda result: result.update({"metadata": {"value": math.inf}}), "finite JSON"),
        (lambda result: result.update({"metadata": {"value": object()}}), "finite JSON"),
    ],
)
def test_experiment_treatment_worker_rejects_invalid_driver_result(
    worker: Any,
    components: SimpleNamespace,
    mutate: Any,
    message: str,
) -> None:
    result = _valid_result()
    mutate(result)
    with pytest.raises(ValueError, match=message):
        worker.validate_driver_result(result, components)


def test_experiment_treatment_worker_rejects_wrong_action_mask_device(
    worker: Any,
    components: SimpleNamespace,
) -> None:
    components.device = "meta"
    result = _valid_result()
    with pytest.raises(ValueError, match="simulator device"):
        worker.validate_driver_result(result, components)


def test_experiment_treatment_worker_validate_only_has_no_worker_writes_or_evaluation(
    worker: Any,
    components: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    experiment_path = tmp_path / "experiment.yaml"
    driver_path = tmp_path / "driver.py"
    parameters = {"factor": 0.25}
    factory = Mock(
        return_value={
            "policy_input_provider": None,
            "action_metric_mask": None,
            "metadata": {"resolved": 0.25},
        }
    )
    config = object()
    load_experiment = Mock(return_value=config)
    load_components = Mock(return_value=components)
    evaluator = Mock(side_effect=AssertionError("must not evaluate"))
    save_results = Mock(side_effect=AssertionError("must not write"))
    build_manifest = Mock(side_effect=AssertionError("must not build manifest"))
    monkeypatch.setattr(worker, "load_experiment", load_experiment)
    monkeypatch.setattr(worker, "load_experiment_components", load_components)
    monkeypatch.setattr(
        worker,
        "load_driver_factory",
        Mock(return_value=(factory, f"{driver_path.resolve()}:build")),
    )
    monkeypatch.setattr(worker, "run_monte_carlo_evaluation", evaluator)
    monkeypatch.setattr(worker, "save_results", save_results)
    monkeypatch.setattr(worker, "build_manifest", build_manifest)

    exit_code = worker.main(
        [
            "--experiment",
            str(experiment_path),
            "--driver",
            f"{driver_path}:build",
            "--treatment-id",
            "candidate-a",
            "--parameters-json",
            '{"factor":0.25}',
            "--validate-only",
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr()
    assert output.err == ""
    assert output.out.endswith("\n")
    assert output.out.count("\n") == 1
    payload = json.loads(output.out)
    assert payload == {
        "experiment": {
            "base_dir": None,
            "device": "cpu",
            "episode_horizon": 5,
            "measurement_steps": 3,
            "name": "tiny",
            "num_episodes": 2,
            "path": str(experiment_path.resolve()),
            "seeds": [11, 12],
            "warmup_steps": 2,
        },
        "mode": "validate-only",
        "status": "validated",
        "treatment": {
            "driver": f"{driver_path.resolve()}:build",
            "id": "candidate-a",
            "metadata": {"resolved": 0.25},
            "parameters": parameters,
            "runtime": {
                "action_metric_mask_active": False,
                "policy_input_provider_active": False,
            },
        },
        "worker_contract_version": 2,
    }
    assert output.out == json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
    load_experiment.assert_called_once_with(experiment_path.resolve())
    load_components.assert_called_once_with(config)
    factory.assert_called_once_with(components, parameters)
    evaluator.assert_not_called()
    save_results.assert_not_called()
    build_manifest.assert_not_called()
    assert list(tmp_path.iterdir()) == []


def test_experiment_treatment_worker_validate_only_disables_bytecode_writes(
    tmp_path: Path,
) -> None:
    experiment_path = tmp_path / "experiment.yaml"
    experiment_path.write_text(
        (
            REPOSITORY_ROOT
            / "inventory-lab/configs/experiments/ts1_lead_time_evaluation_base.yaml"
        ).read_text()
    )
    driver_path = tmp_path / "driver.py"
    driver_path.write_text(
        "def build(components, parameters):\n"
        "    return {\n"
        "        'policy_input_provider': None,\n"
        "        'action_metric_mask': None,\n"
        "        'metadata': parameters,\n"
        "    }\n"
    )
    initial_entries = {
        path.relative_to(tmp_path) for path in tmp_path.rglob("*")
    }
    env = os.environ.copy()
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    env.pop("PYTHONPYCACHEPREFIX", None)

    completed = subprocess.run(
        [
            sys.executable,
            str(WORKER_PATH),
            "--experiment",
            str(experiment_path),
            "--base-dir",
            str(REPOSITORY_ROOT / "inventory-lab"),
            "--driver",
            f"{driver_path}:build",
            "--treatment-id",
            "candidate",
            "--parameters-json",
            "{}",
            "--validate-only",
        ],
        cwd=REPOSITORY_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["status"] == "validated"
    assert {path.relative_to(tmp_path) for path in tmp_path.rglob("*")} == initial_entries


def test_experiment_treatment_worker_validate_only_forbids_output_dir(
    worker: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = worker.main(
        [
            "--experiment",
            "unused.yaml",
            "--driver",
            "unused.py:build",
            "--treatment-id",
            "candidate",
            "--parameters-json",
            "{}",
            "--output-dir",
            str(tmp_path / "out"),
            "--validate-only",
        ]
    )
    output = capsys.readouterr()
    assert exit_code == 1
    assert output.out == ""
    assert "forbidden" in output.err


def test_experiment_treatment_worker_driver_mutation_does_not_change_validation_parameters(
    worker: Any,
    components: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    received_parameters: list[dict[str, Any]] = []

    def factory(
        components: Any,
        parameters: dict[str, Any],
    ) -> dict[str, Any]:
        del components
        assert parameters == {"nested": {"factor": 0.25}}
        received_parameters.append(parameters)
        parameters["nested"]["factor"] = 99
        return {
            "policy_input_provider": None,
            "action_metric_mask": None,
            "metadata": {},
        }

    monkeypatch.setattr(worker, "load_experiment", Mock(return_value=object()))
    monkeypatch.setattr(
        worker,
        "load_experiment_components",
        Mock(return_value=components),
    )
    monkeypatch.setattr(
        worker,
        "load_driver_factory",
        Mock(return_value=(factory, f"{tmp_path / 'driver.py'}:build")),
    )
    args = argparse.Namespace(
        base_dir=None,
        driver=f"{tmp_path / 'driver.py'}:build",
        experiment=tmp_path / "experiment.yaml",
        output_dir=None,
        parameters_json={"nested": {"factor": 0.25}},
        treatment_id="candidate",
        validate_only=True,
    )

    payload = worker._run(args)

    assert received_parameters == [{"nested": {"factor": 99}}]
    assert payload["treatment"]["parameters"] == {"nested": {"factor": 0.25}}


def test_experiment_treatment_worker_rejects_output_collision_before_evaluation(
    worker: Any,
    components: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "existing"
    output_dir.mkdir()
    load_experiment = Mock(return_value=object())
    evaluator = Mock()
    monkeypatch.setattr(worker, "load_experiment", load_experiment)
    monkeypatch.setattr(
        worker,
        "load_experiment_components",
        Mock(return_value=components),
    )
    monkeypatch.setattr(
        worker,
        "load_driver_factory",
        Mock(
            return_value=(
                lambda components, parameters: _valid_result(),
                f"{tmp_path / 'driver.py'}:build",
            )
        ),
    )
    monkeypatch.setattr(worker, "run_monte_carlo_evaluation", evaluator)
    monkeypatch.setattr(worker, "build_manifest", Mock())

    exit_code = worker.main(
        [
            "--experiment",
            "unused.yaml",
            "--driver",
            "unused.py:build",
            "--treatment-id",
            "candidate",
            "--parameters-json",
            "{}",
            "--output-dir",
            str(output_dir),
        ]
    )

    output = capsys.readouterr()
    assert exit_code == 1
    assert output.out == ""
    assert "absent path" in output.err
    load_experiment.assert_called_once()
    evaluator.assert_not_called()


def test_experiment_treatment_worker_preserves_claimed_root_after_evaluation_failure(
    worker: Any,
    components: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "failed-output"
    monkeypatch.setattr(worker, "load_experiment", Mock(return_value=object()))
    monkeypatch.setattr(
        worker,
        "load_experiment_components",
        Mock(return_value=components),
    )
    monkeypatch.setattr(
        worker,
        "load_driver_factory",
        Mock(
            return_value=(
                lambda components, parameters: _valid_result(),
                f"{tmp_path / 'driver.py'}:build",
            )
        ),
    )
    monkeypatch.setattr(worker, "build_manifest", Mock(return_value=Mock()))
    monkeypatch.setattr(
        worker,
        "run_monte_carlo_evaluation",
        Mock(side_effect=RuntimeError("evaluation failed")),
    )

    exit_code = worker.main(
        [
            "--experiment",
            str(tmp_path / "experiment.yaml"),
            "--driver",
            f"{tmp_path / 'driver.py'}:build",
            "--treatment-id",
            "candidate",
            "--parameters-json",
            "{}",
            "--output-dir",
            str(output_dir),
        ]
    )

    output = capsys.readouterr()
    assert exit_code == 1
    assert output.out == ""
    assert "evaluation failed" in output.err
    assert output_dir.is_dir()


def test_experiment_treatment_worker_atomically_claims_output_root(
    worker: Any,
    components: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "shared-output"
    barrier = threading.Barrier(2)

    def factory(components: Any, parameters: dict[str, Any]) -> dict[str, Any]:
        del components, parameters
        barrier.wait()
        return {
            "policy_input_provider": None,
            "action_metric_mask": None,
            "metadata": {},
        }

    result = SimpleNamespace(wall_clock_seconds=1.0)
    manifest = Mock()
    evaluator = Mock(return_value=result)
    monkeypatch.setattr(worker, "load_experiment", Mock(return_value=object()))
    monkeypatch.setattr(
        worker,
        "load_experiment_components",
        Mock(return_value=components),
    )
    monkeypatch.setattr(
        worker,
        "load_driver_factory",
        Mock(return_value=(factory, f"{tmp_path / 'driver.py'}:build")),
    )
    monkeypatch.setattr(worker, "build_manifest", Mock(return_value=manifest))
    monkeypatch.setattr(worker, "run_monte_carlo_evaluation", evaluator)
    monkeypatch.setattr(
        worker,
        "save_results",
        Mock(return_value=output_dir / "tiny" / "run"),
    )
    args = argparse.Namespace(
        base_dir=None,
        driver=f"{tmp_path / 'driver.py'}:build",
        experiment=tmp_path / "experiment.yaml",
        output_dir=output_dir,
        parameters_json={},
        treatment_id="candidate",
        validate_only=False,
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(worker._run, args) for _ in range(2)]
    successes = []
    failures = []
    for future in futures:
        try:
            successes.append(future.result())
        except ValueError as exc:
            failures.append(exc)

    assert len(successes) == 1
    assert len(failures) == 1
    assert "absent path" in str(failures[0])
    assert output_dir.is_dir()
    evaluator.assert_called_once()


def test_experiment_treatment_worker_rejects_dangling_output_symlink_before_evaluation(
    worker: Any,
    components: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "dangling-output"
    output_dir.symlink_to(tmp_path / "missing-target", target_is_directory=True)
    evaluator = Mock()
    monkeypatch.setattr(worker, "load_experiment", Mock(return_value=object()))
    monkeypatch.setattr(
        worker,
        "load_experiment_components",
        Mock(return_value=components),
    )
    monkeypatch.setattr(
        worker,
        "load_driver_factory",
        Mock(
            return_value=(
                lambda components, parameters: _valid_result(),
                f"{tmp_path / 'driver.py'}:build",
            )
        ),
    )
    monkeypatch.setattr(worker, "build_manifest", Mock())
    monkeypatch.setattr(worker, "run_monte_carlo_evaluation", evaluator)

    exit_code = worker.main(
        [
            "--experiment",
            str(tmp_path / "experiment.yaml"),
            "--driver",
            f"{tmp_path / 'driver.py'}:build",
            "--treatment-id",
            "candidate",
            "--parameters-json",
            "{}",
            "--output-dir",
            str(output_dir),
        ]
    )

    output = capsys.readouterr()
    assert exit_code == 1
    assert output.out == ""
    assert "absent path" in output.err
    evaluator.assert_not_called()


def test_experiment_treatment_worker_execution_forwards_runtime_objects(
    worker: Any,
    configured_policy: Mock,
    components: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    experiment_path = tmp_path / "experiment.yaml"
    driver_path = tmp_path / "driver.py"
    base_dir = tmp_path / "config-root"
    output_dir = tmp_path / "output"
    run_dir = output_dir / "tiny" / "20260723_120000"
    provider = SimpleNamespace(resolve=Mock())
    action_mask = torch.tensor([True, False, True])
    parameters = {"factor": 0.5}
    metadata = {"resolved": 0.5}
    factory = Mock(
        return_value={
            "policy_input_provider": provider,
            "action_metric_mask": action_mask,
            "metadata": metadata,
        }
    )
    config = object()
    result = SimpleNamespace(wall_clock_seconds=1.25)
    manifest = Mock()
    load_experiment = Mock(return_value=config)
    evaluator = Mock(return_value=result)
    save_results = Mock(return_value=run_dir)
    build_manifest = Mock(return_value=manifest)
    monkeypatch.setattr(worker, "load_experiment", load_experiment)
    monkeypatch.setattr(
        worker,
        "load_experiment_components",
        Mock(return_value=components),
    )
    monkeypatch.setattr(
        worker,
        "load_driver_factory",
        Mock(return_value=(factory, f"{driver_path.resolve()}:build")),
    )
    monkeypatch.setattr(worker, "run_monte_carlo_evaluation", evaluator)
    monkeypatch.setattr(worker, "save_results", save_results)
    monkeypatch.setattr(worker, "build_manifest", build_manifest)

    exit_code = worker.main(
        [
            "--experiment",
            str(experiment_path),
            "--base-dir",
            str(base_dir),
            "--driver",
            f"{driver_path}:build",
            "--treatment-id",
            "candidate",
            "--parameters-json",
            '{"factor":0.5}',
            "--output-dir",
            str(output_dir),
        ]
    )

    output = capsys.readouterr()
    assert exit_code == 0
    assert output.err == ""
    payload = json.loads(output.out)
    assert payload == {
        "run_dir": str(run_dir.resolve()),
        "status": "completed",
        "treatment_id": "candidate",
        "worker_contract_version": 2,
    }
    assert output.out == json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
    load_experiment.assert_called_once_with(
        experiment_path.resolve(),
        base_dir=base_dir.resolve(),
    )
    factory.assert_called_once_with(components, parameters)
    worker.build_policy.assert_called_once_with(
        components.experiment.policy,
        components.graph,
    )
    build_manifest.assert_called_once_with(
        components.experiment,
        run_type="evaluate",
        device="cpu",
        extra={
            "worker_contract_version": 2,
            "treatment": {
                "id": "candidate",
                "driver": f"{driver_path.resolve()}:build",
                "parameters": parameters,
                "metadata": metadata,
                "runtime": {
                    "action_metric_mask_active": True,
                    "policy_input_provider_active": True,
                },
            },
        },
    )
    evaluator.assert_called_once_with(
        components.experiment,
        configured_policy,
        graph=components.graph,
        device="cpu",
        policy_input_provider=provider,
        action_metric_mask=action_mask,
    )
    manifest.finalize.assert_called_once_with(1.25)
    save_results.assert_called_once_with(
        result,
        output_dir=output_dir.resolve(),
        manifest=manifest,
    )


def test_experiment_treatment_worker_driver_mutation_does_not_change_manifest_parameters(
    worker: Any,
    components: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    manifest = Mock()

    def factory(
        components: Any,
        parameters: dict[str, Any],
    ) -> dict[str, Any]:
        del components
        assert parameters == {"nested": {"factor": 0.25}}
        parameters["nested"]["factor"] = 99
        return {
            "policy_input_provider": None,
            "action_metric_mask": None,
            "metadata": {},
        }

    build_manifest = Mock(return_value=manifest)
    monkeypatch.setattr(worker, "load_experiment", Mock(return_value=object()))
    monkeypatch.setattr(
        worker,
        "load_experiment_components",
        Mock(return_value=components),
    )
    monkeypatch.setattr(
        worker,
        "load_driver_factory",
        Mock(return_value=(factory, f"{tmp_path / 'driver.py'}:build")),
    )
    monkeypatch.setattr(worker, "build_manifest", build_manifest)
    monkeypatch.setattr(
        worker,
        "run_monte_carlo_evaluation",
        Mock(return_value=SimpleNamespace(wall_clock_seconds=1.0)),
    )
    monkeypatch.setattr(
        worker,
        "save_results",
        Mock(return_value=output_dir / "tiny" / "run"),
    )
    args = argparse.Namespace(
        base_dir=None,
        driver=f"{tmp_path / 'driver.py'}:build",
        experiment=tmp_path / "experiment.yaml",
        output_dir=output_dir,
        parameters_json={"nested": {"factor": 0.25}},
        treatment_id="candidate",
        validate_only=False,
    )

    worker._run(args)

    extra = build_manifest.call_args.kwargs["extra"]
    assert extra["treatment"]["parameters"] == {"nested": {"factor": 0.25}}


def test_experiment_treatment_worker_failure_emits_no_success_object(
    worker: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(worker, "_run", Mock(side_effect=ValueError("bad treatment")))
    exit_code = worker.main(
        [
            "--experiment",
            "experiment.yaml",
            "--driver",
            "driver.py:build",
            "--treatment-id",
            "candidate",
            "--parameters-json",
            "{}",
            "--validate-only",
        ]
    )
    output = capsys.readouterr()
    assert exit_code == 1
    assert output.out == ""
    assert "bad treatment" in output.err


def test_experiment_treatment_worker_redirects_runtime_diagnostics_to_stderr(
    worker: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    payload = {
        "mode": "validate-only",
        "status": "validated",
        "worker_contract_version": 2,
    }

    def noisy_run(args: argparse.Namespace) -> dict[str, Any]:
        del args
        print("driver diagnostic")
        return payload

    monkeypatch.setattr(worker, "_run", noisy_run)
    exit_code = worker.main(
        [
            "--experiment",
            "experiment.yaml",
            "--driver",
            "driver.py:build",
            "--treatment-id",
            "candidate",
            "--parameters-json",
            "{}",
            "--validate-only",
        ]
    )
    output = capsys.readouterr()
    assert exit_code == 0
    assert output.out == json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
    assert output.err == "driver diagnostic\n"


def test_experiment_treatment_worker_redirects_native_and_child_stdout_to_stderr(
    tmp_path: Path,
) -> None:
    experiment_path = tmp_path / "experiment.yaml"
    experiment_path.write_text(
        (
            REPOSITORY_ROOT
            / "inventory-lab/configs/experiments/ts1_lead_time_evaluation_base.yaml"
        ).read_text()
    )
    driver_path = tmp_path / "driver.py"
    driver_path.write_text(
        "import os\n"
        "import subprocess\n"
        "import sys\n"
        "os.write(1, b'native import diagnostic\\n')\n"
        "def build(components, parameters):\n"
        "    subprocess.run(\n"
        "        [sys.executable, '-c', "
        "\"import os; os.write(1, b'child diagnostic\\\\n')\"],\n"
        "        check=True,\n"
        "    )\n"
        "    return {\n"
        "        'policy_input_provider': None,\n"
        "        'action_metric_mask': None,\n"
        "        'metadata': parameters,\n"
        "    }\n"
    )

    completed = subprocess.run(
        [
            sys.executable,
            str(WORKER_PATH),
            "--experiment",
            str(experiment_path),
            "--base-dir",
            str(REPOSITORY_ROOT / "inventory-lab"),
            "--driver",
            f"{driver_path}:build",
            "--treatment-id",
            "candidate",
            "--parameters-json",
            "{}",
            "--validate-only",
        ],
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.count("\n") == 1
    assert json.loads(completed.stdout)["status"] == "validated"
    assert "native import diagnostic\n" in completed.stderr
    assert "child diagnostic\n" in completed.stderr


def test_experiment_treatment_worker_flushes_buffered_native_stdout_to_stderr(
    tmp_path: Path,
) -> None:
    experiment_path = tmp_path / "experiment.yaml"
    experiment_path.write_text(
        (
            REPOSITORY_ROOT
            / "inventory-lab/configs/experiments/ts1_lead_time_evaluation_base.yaml"
        ).read_text()
    )
    driver_path = tmp_path / "driver.py"
    driver_path.write_text(
        "import ctypes\n"
        "ctypes.CDLL(None).printf(b'buffered native diagnostic')\n"
        "def build(components, parameters):\n"
        "    return {\n"
        "        'policy_input_provider': None,\n"
        "        'action_metric_mask': None,\n"
        "        'metadata': parameters,\n"
        "    }\n"
    )

    completed = subprocess.run(
        [
            sys.executable,
            str(WORKER_PATH),
            "--experiment",
            str(experiment_path),
            "--base-dir",
            str(REPOSITORY_ROOT / "inventory-lab"),
            "--driver",
            f"{driver_path}:build",
            "--treatment-id",
            "candidate",
            "--parameters-json",
            "{}",
            "--validate-only",
        ],
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    expected = json.dumps(
        {
            "experiment": {
                "base_dir": str((REPOSITORY_ROOT / "inventory-lab").resolve()),
                "device": "cpu",
                "episode_horizon": 1095,
                "measurement_steps": 730,
                "name": "ts1_lead_time_evaluation",
                "num_episodes": 1000,
                "path": str(experiment_path.resolve()),
                "seeds": [0, 1, 2, 3, 4],
                "warmup_steps": 365,
            },
            "mode": "validate-only",
            "status": "validated",
            "treatment": {
                "driver": f"{driver_path.resolve()}:build",
                "id": "candidate",
                "metadata": {},
                "parameters": {},
                "runtime": {
                    "action_metric_mask_active": False,
                    "policy_input_provider_active": False,
                },
            },
            "worker_contract_version": 2,
        },
        separators=(",", ":"),
        sort_keys=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == expected + "\n"
    assert completed.stderr == "buffered native diagnostic"
