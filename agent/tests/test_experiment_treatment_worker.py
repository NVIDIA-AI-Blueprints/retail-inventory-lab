"""Focused tests for the immutable claimed-run treatment worker."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from inventory_lab.config import load_scenario
from inventory_lab_assistant.experiments import validate_run_spec

WORKER_PATH = (
    Path(__file__).resolve().parents[1]
    / "src/skills/experiment-workflow/scripts/run_treatment.py"
)


@pytest.fixture
def worker() -> Any:
    spec = importlib.util.spec_from_file_location("claimed_run_worker_test", WORKER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _spec(
    experiment_id: str,
    *,
    treatment: dict[str, object] | None = None,
    run_output_dir: str = "runs/r1/output",
    tracking: dict[str, object] | None = None,
) -> Any:
    return validate_run_spec(
        {
            "schema_version": 1,
            "mode": "evaluate",
            "metadata": {"experiment_id": experiment_id},
            "base_seed": 7,
            "horizon": 2,
            "scenario": {"id": "baseline"},
            "scenario_digest": load_scenario("baseline").digest,
            "policy": {"kind": "dynamic_ss_policy"},
            "runtime": {"device": "cpu", "num_envs": 1},
            "tracking": tracking or {"backends": []},
            "treatment": treatment or {"kind": "none"},
            "artifacts": {"run_output_dir": run_output_dir},
            "evaluation_protocol": {
                "num_episodes": 1,
                "episode_seeds": [101],
                "measurement_steps": 2,
                "metrics": ["total_cost"],
            },
        }
    )


def test_parser_accepts_only_claim_identity(worker: Any) -> None:
    args = worker.build_parser().parse_args(["--experiment-id", "e1", "--run-id", "r1"])
    assert vars(args) == {"experiment_id": "e1", "run_id": "r1"}
    with pytest.raises(SystemExit):
        worker.build_parser().parse_args(
            ["--experiment-id", "e1", "--run-id", "r1", "--experiment-" + "config", "legacy.yaml"]
        )


def test_input_revalidation_precedes_allocation(worker: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    class RejectingService:
        def load_run_spec(self, experiment_id: str, *, run_id: str) -> Any:
            raise ValueError("Input digest mismatch")

    monkeypatch.setattr(
        worker,
        "load_scenario_components",
        lambda *args, **kwargs: pytest.fail("allocation must not occur"),
    )
    with pytest.raises(ValueError, match="Input digest mismatch"):
        worker._execute(RejectingService(), "e1", "r1")


def test_worker_executes_frozen_spec_and_registers_produced_files(
    worker: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "runs" / "r1").mkdir(parents=True)
    run_spec = _spec("e1")
    calls: list[str] = []

    class Service:
        def load_run_spec(self, experiment_id: str, *, run_id: str) -> Any:
            calls.append("load")
            assert (experiment_id, run_id) == ("e1", "r1")
            return run_spec

        def get(self, experiment_id: str) -> Any:
            return SimpleNamespace(workspace_path=workspace)

        def register_run_receipt(self, experiment_id: str, run_id: str, **kwargs: Any) -> Any:
            calls.append("receipt")
            assert kwargs["artifact_paths"] == [
                "runs/r1/output/baseline/20260818_000000/summary.json"
            ]
            return SimpleNamespace(run_spec_digest="a" * 64)

    components = SimpleNamespace(
        graph=SimpleNamespace(num_actions=1),
        device="cpu",
    )
    runtime = SimpleNamespace(
        device="cpu",
        rank=0,
        world_size=1,
        local_rank=0,
        is_distributed=False,
    )
    dist_info = SimpleNamespace(
        rank=0,
        world_size=1,
        local_rank=0,
        is_distributed=False,
    )
    monkeypatch.setattr(worker, "resolve_launcher_runtime", lambda value: runtime)
    monkeypatch.setattr(
        worker,
        "init_resolved_runtime",
        lambda value: calls.append("initialize") or dist_info,
    )
    monkeypatch.setattr(
        worker,
        "load_scenario_components",
        lambda *args, **kwargs: calls.append("allocate") or components,
    )
    monkeypatch.setattr(worker, "build_policy", lambda *args: object())
    result = SimpleNamespace(summary={})

    def run_scenario_evaluation(**kwargs: object) -> object:
        assert kwargs["dist_info"] is dist_info
        return result

    monkeypatch.setattr(worker, "run_scenario_evaluation", run_scenario_evaluation)

    def save_results(result: object, *, output_dir: Path, tracker: object) -> Path:
        calls.append("save")
        run_dir = output_dir / "baseline" / "20260818_000000"
        run_dir.mkdir(parents=True)
        (run_dir / "summary.json").write_text("{}\n", encoding="utf-8")
        return run_dir

    monkeypatch.setattr(worker, "save_results", save_results)
    payload = worker._execute(Service(), "e1", "r1")
    assert calls == ["load", "initialize", "allocate", "save", "receipt"]
    assert payload == {
        "experiment_id": "e1",
        "run_id": "r1",
        "run_spec_digest": "a" * 64,
        "status": "completed",
    }


def test_tracking_local_destination_outside_output_is_rejected_before_allocation(
    worker: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "runs" / "r1").mkdir(parents=True)

    class Service:
        def load_run_spec(self, experiment_id: str, *, run_id: str) -> Any:
            return _spec(
                "e1",
                tracking={
                    "backends": [
                        {"kind": "tensorboard", "log_dir": "runs/r1/tracking"}
                    ]
                },
            )

        def get(self, experiment_id: str) -> Any:
            return SimpleNamespace(workspace_path=workspace)

    monkeypatch.setattr(worker, "resolve_launcher_runtime", lambda value: SimpleNamespace(device="cpu"))
    monkeypatch.setattr(worker, "init_resolved_runtime", lambda value: SimpleNamespace(rank=0))
    monkeypatch.setattr(
        worker,
        "load_scenario_components",
        lambda *args, **kwargs: pytest.fail("allocation must not occur"),
    )
    with pytest.raises(ValueError, match="inside the run output directory"):
        worker._execute(Service(), "e1", "r1")


def test_nonzero_rank_evaluates_without_publishing(
    worker: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "runs" / "r1").mkdir(parents=True)
    run_spec = _spec("e1")

    class Service:
        def load_run_spec(self, experiment_id: str, *, run_id: str) -> Any:
            return run_spec

        def get(self, experiment_id: str) -> Any:
            return SimpleNamespace(workspace_path=workspace)

        def register_run_receipt(self, experiment_id: str, run_id: str, **kwargs: Any) -> Any:
            pytest.fail("nonzero rank must not register a receipt")

    components = SimpleNamespace(
        graph=SimpleNamespace(num_actions=1),
        device="cpu",
    )
    resolved_runtime = SimpleNamespace(device="cpu")
    dist_info = SimpleNamespace(rank=1)
    monkeypatch.setattr(worker, "resolve_launcher_runtime", lambda value: resolved_runtime)
    monkeypatch.setattr(worker, "init_resolved_runtime", lambda value: dist_info)
    monkeypatch.setattr(worker, "load_scenario_components", lambda *args, **kwargs: components)
    monkeypatch.setattr(worker, "build_policy", lambda *args: object())

    def run_scenario_evaluation(**kwargs: object) -> object:
        assert kwargs["dist_info"] is dist_info
        return object()

    monkeypatch.setattr(worker, "run_scenario_evaluation", run_scenario_evaluation)
    monkeypatch.setattr(
        worker,
        "save_results",
        lambda *args, **kwargs: pytest.fail("nonzero rank must not save results"),
    )

    assert worker._execute(Service(), "e1", "r1") is None


def test_main_suppresses_nonzero_rank_completion(
    worker: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    experiments = SimpleNamespace(ExperimentService=SimpleNamespace(from_config=lambda: object()))
    monkeypatch.setattr(worker.importlib, "import_module", lambda name: experiments)
    monkeypatch.setattr(worker, "_execute", lambda *args: None)

    assert worker.main(["--experiment-id", "e1", "--run-id", "r1"]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_output_route_must_be_unclaimed_and_inside_run(worker: Any, tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    run_dir = workspace / "runs" / "r1"
    run_dir.mkdir(parents=True)
    with pytest.raises(ValueError, match="inside the claimed run"):
        worker._output_path(workspace, "runs/other/output", "r1")
    existing = run_dir / "output"
    existing.mkdir()
    with pytest.raises(ValueError, match="absent before execution"):
        worker._output_path(workspace, "runs/r1/output", "r1")


def test_intermediate_output_symlink_is_rejected_before_allocation(
    worker: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    workspace = tmp_path / "workspace"
    run_dir = workspace / "runs" / "r1"
    target = run_dir / "target"
    target.mkdir(parents=True)
    (run_dir / "route").symlink_to(target, target_is_directory=True)

    class Service:
        def load_run_spec(self, experiment_id: str, *, run_id: str) -> Any:
            return _spec("e1", run_output_dir="runs/r1/route/output")

        def get(self, experiment_id: str) -> Any:
            return SimpleNamespace(workspace_path=workspace)

    monkeypatch.setattr(
        worker,
        "load_scenario_components",
        lambda *args, **kwargs: pytest.fail("allocation must not occur"),
    )
    with pytest.raises(ValueError, match="cannot contain symlinks"):
        worker._execute(Service(), "e1", "r1")
    assert not (target / "output").exists()


def test_claim_directory_output_accepts_only_run_spec(worker: Any, tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    run_dir = workspace / "runs" / "r1"
    run_dir.mkdir(parents=True)
    (run_dir / "run-spec.json").write_text("{}\n", encoding="utf-8")

    assert worker._output_path(workspace, "runs/r1", "r1") == run_dir


@pytest.mark.parametrize("existing_entry", ["output", "receipt.json"])
def test_claim_directory_partial_output_is_rejected_before_allocation(
    worker: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    existing_entry: str,
) -> None:
    workspace = tmp_path / "workspace"
    run_dir = workspace / "runs" / "r1"
    run_dir.mkdir(parents=True)
    (run_dir / "run-spec.json").write_text("{}\n", encoding="utf-8")
    entry = run_dir / existing_entry
    if existing_entry == "output":
        entry.mkdir()
    else:
        entry.write_text("{}\n", encoding="utf-8")

    class Service:
        def load_run_spec(self, experiment_id: str, *, run_id: str) -> Any:
            return _spec("e1", run_output_dir="runs/r1")

        def get(self, experiment_id: str) -> Any:
            return SimpleNamespace(workspace_path=workspace)

    monkeypatch.setattr(
        worker,
        "load_scenario_components",
        lambda *args, **kwargs: pytest.fail("allocation must not occur"),
    )
    with pytest.raises(ValueError, match=r"contain only run-spec\.json"):
        worker._execute(Service(), "e1", "r1")
