"""Focused tests for the immutable claimed-run treatment worker."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from inventory_lab.config import load_scenario
from inventory_lab.evaluation.manifest import ExecutionIdentity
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


def _completed_result(scenario_digest: str) -> Any:
    identity = ExecutionIdentity(
        schema_version=1,
        algorithm="sha256",
        source_scenario_digest=scenario_digest,
        execution_digest="b" * 64,
    )
    return SimpleNamespace(
        summary={},
        execution_identity=identity,
        metadata={
            "scenario_digest": scenario_digest,
            "execution_identity": identity.to_dict(),
        },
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
                "runs/r1/output/baseline/20260818_000000/execution_identity.json",
                "runs/r1/output/baseline/20260818_000000/summary.json"
            ]
            return SimpleNamespace(schema_version=1, run_spec_digest="a" * 64)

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
    result = _completed_result(run_spec.scenario_digest)

    def run_scenario_evaluation(**kwargs: object) -> object:
        assert kwargs["dist_info"] is dist_info
        return result

    monkeypatch.setattr(worker, "run_scenario_evaluation", run_scenario_evaluation)

    def save_results(result: object, *, output_dir: Path, tracker: object) -> Path:
        calls.append("save")
        run_dir = output_dir / "baseline" / "20260818_000000"
        run_dir.mkdir(parents=True)
        (run_dir / "summary.json").write_text("{}\n", encoding="utf-8")
        (run_dir / "execution_identity.json").write_text("{}\n", encoding="utf-8")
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


def test_decision_context_uses_isolated_components_for_driver(
    worker: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    workspace = tmp_path / "workspace"
    driver_path = workspace / "runs" / "inputs" / "driver.py"
    driver_path.parent.mkdir(parents=True)
    driver_path.write_text("# digest-bound test driver\n", encoding="utf-8")
    (workspace / "runs" / "r1").mkdir()
    run_spec = _spec(
        "e1",
        treatment={
            "kind": "decision_context",
            "treatment_id": "scheduled-inputs",
            "parameters": {"holding_scale_by_step": [2.0]},
            "driver": {"path": "runs/inputs/driver.py", "digest": "1" * 64},
        },
    )

    class Service:
        def load_run_spec(self, experiment_id: str, *, run_id: str) -> Any:
            return run_spec

        def get(self, experiment_id: str) -> Any:
            return SimpleNamespace(workspace_path=workspace)

        def register_run_receipt(self, experiment_id: str, run_id: str, **kwargs: Any) -> Any:
            return SimpleNamespace(run_spec_digest="a" * 64)

    def components(label: str) -> Any:
        return SimpleNamespace(
            label=label,
            graph=SimpleNamespace(num_actions=1),
            cost_module=SimpleNamespace(
                _actual_parameters=SimpleNamespace(holding=torch.tensor([1.0]))
            ),
            device="cpu",
        )

    execution_components = components("execution")
    treatment_components = components("treatment")
    loaded: list[tuple[object, object, object]] = []
    component_sets = iter((execution_components, treatment_components))

    def load_components(reference: object, *, device: object, workspace_root: object) -> Any:
        loaded.append((reference, device, workspace_root))
        return next(component_sets)

    provider = SimpleNamespace(resolve=lambda state: state)

    def factory(received: Any, parameters: dict[str, object]) -> dict[str, object]:
        assert received is treatment_components
        assert parameters == {"holding_scale_by_step": [2.0]}
        received.graph.num_actions = 2
        received.cost_module._actual_parameters.holding.fill_(999.0)
        return {
            "policy_input_provider": provider,
            "action_metric_mask": torch.tensor([True]),
            "metadata": {"schedule_semantics": "zero_based_hold_last"},
        }

    resolved_runtime = SimpleNamespace(device="cpu")
    dist_info = SimpleNamespace(rank=0)
    monkeypatch.setattr(worker, "resolve_launcher_runtime", lambda value: resolved_runtime)
    monkeypatch.setattr(worker, "init_resolved_runtime", lambda value: dist_info)
    monkeypatch.setattr(worker, "load_scenario_components", load_components)
    monkeypatch.setattr(worker, "_load_driver_factory", lambda path: factory)

    def build_policy(config: object, graph: object) -> object:
        assert graph is execution_components.graph
        return object()

    monkeypatch.setattr(worker, "build_policy", build_policy)

    def evaluate(**kwargs: Any) -> Any:
        assert kwargs["scenario_components"] is execution_components
        assert kwargs["policy_input_provider"] is provider
        assert torch.equal(kwargs["action_metric_mask"], torch.tensor([True]))
        assert execution_components.graph.num_actions == 1
        assert execution_components.cost_module._actual_parameters.holding.item() == 1.0
        return _completed_result(run_spec.scenario_digest)

    monkeypatch.setattr(worker, "run_scenario_evaluation", evaluate)

    def save_results(result: object, *, output_dir: Path, tracker: object) -> Path:
        run_dir = output_dir / "baseline"
        run_dir.mkdir(parents=True)
        return run_dir

    monkeypatch.setattr(worker, "save_results", save_results)

    assert worker._execute(Service(), "e1", "r1") is not None
    assert loaded == [
        (run_spec.scenario, resolved_runtime.device, workspace),
        (run_spec.scenario, resolved_runtime.device, workspace),
    ]
    assert execution_components is not treatment_components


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
        return _completed_result(run_spec.scenario_digest)

    monkeypatch.setattr(worker, "run_scenario_evaluation", run_scenario_evaluation)
    monkeypatch.setattr(
        worker,
        "save_results",
        lambda *args, **kwargs: pytest.fail("nonzero rank must not save results"),
    )

    assert worker._execute(Service(), "e1", "r1") is None


def test_policy_mutation_failure_precedes_tracking_and_output(
    worker: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "runs" / "r1").mkdir(parents=True)
    output_root = workspace / "runs" / "r1" / "output"
    run_spec = _spec(
        "e1",
        tracking={
            "backends": [
                {
                    "kind": "tensorboard",
                    "log_dir": "runs/r1/output/tensorboard",
                }
            ]
        },
    )
    calls: list[str] = []

    class Service:
        def load_run_spec(self, experiment_id: str, *, run_id: str) -> Any:
            return run_spec

        def get(self, experiment_id: str) -> Any:
            return SimpleNamespace(workspace_path=workspace)

        def register_run_receipt(self, experiment_id: str, run_id: str, **kwargs: Any) -> Any:
            pytest.fail("a mutation-invalid evaluation must not register a receipt")

    components = SimpleNamespace(graph=SimpleNamespace(num_actions=1), device="cpu")
    resolved_runtime = SimpleNamespace(device="cpu")
    dist_info = SimpleNamespace(rank=0)
    monkeypatch.setattr(worker, "resolve_launcher_runtime", lambda value: resolved_runtime)
    monkeypatch.setattr(worker, "init_resolved_runtime", lambda value: dist_info)
    monkeypatch.setattr(worker, "load_scenario_components", lambda *args, **kwargs: components)

    def policy(state: object) -> torch.Tensor:
        components.graph.num_actions = 2
        return torch.zeros(1)

    monkeypatch.setattr(worker, "build_policy", lambda *args: policy)

    def evaluate(**kwargs: Any) -> Any:
        kwargs["policy"](None)
        raise RuntimeError("scenario components mutated during evaluation")

    monkeypatch.setattr(worker, "run_scenario_evaluation", evaluate)
    monkeypatch.setattr(
        worker,
        "create_tracker",
        lambda config: calls.append("create_tracker") or pytest.fail(
            "tracker construction must follow successful identity verification"
        ),
    )

    with pytest.raises(RuntimeError, match="scenario components mutated during evaluation"):
        worker._execute(Service(), "e1", "r1")

    assert calls == []
    assert not output_root.exists()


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
