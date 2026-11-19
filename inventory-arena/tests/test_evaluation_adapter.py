# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the installed Inventory Lab adapter and standalone evaluator helpers."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from inventory_arena.cli.project_setup import create_project_files
from inventory_arena.services.evaluation import (
    EvaluationRequest,
    evaluation_input_hashes,
    validate_evaluation_result,
)


def _load_script(path: Path, name: str, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import an installed project script without depending on an Arena runtime."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def adapter_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[ModuleType, ModuleType, EvaluationRequest]:
    """Install the real scripts and declare small, frozen evaluator inputs."""
    create_project_files(tmp_path, ())
    monkeypatch.chdir(tmp_path)
    contract = _load_script(tmp_path / "scripts" / "evaluation_contract.py", "evaluation_contract", monkeypatch)
    adapter = _load_script(tmp_path / "scripts" / "evaluate_inventory_lab.py", "evaluate_inventory_lab", monkeypatch)
    bundle = tmp_path / "policy"
    bundle.mkdir()
    (bundle / "bundle.json").write_text(
        json.dumps({"format": "staged-policy-v1", "adapter": "child", "files": {}, "entrypoint": "policy.py"}),
        encoding="utf-8",
    )
    (tmp_path / "protocol.yaml").write_text("episode_seeds: [11]\n", encoding="utf-8")
    (tmp_path / "configs" / "evaluation.yaml").write_text("scenario: example\nhorizon: 3\n", encoding="utf-8")
    inputs = {"policy_bundle": Path("policy"), "protocol": Path("protocol.yaml")}
    request = EvaluationRequest(
        request_id="adapter-test",
        config_path=Path("configs/evaluation.yaml"),
        inputs=inputs,
        input_hashes=evaluation_input_hashes(tmp_path, Path("configs/evaluation.yaml"), inputs),
        runner=["bash", "scripts/run-evaluation.sh"],
        result_path=Path("runs/attempt/evaluation.json"),
        log_path=Path("runs/attempt.log"),
    )
    (tmp_path / "request.json").write_text(request.model_dump_json(), encoding="utf-8")
    return adapter, contract, request


def _install_native_evaluator(
    adapter: ModuleType,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mutation: str | None = None,
) -> list[list[str]]:
    """Replace native computation while checking its actual CLI and receipt contract."""
    commands: list[list[str]] = []

    def run(command: list[str], *, check: bool) -> None:
        """Publish a native receipt or a selected realistic failure after execution."""
        assert check
        assert command[:5] == ["uv", "run", "python", "-m", "inventory_lab.evaluation"]
        commands.append(command)
        options = dict(zip(command[5::2], command[6::2], strict=True))
        output = Path(options["--output"])
        assert output.parent == root / "runs" / "attempt"
        assert not output.exists()
        output.mkdir()
        (output / "summary.json").write_text("{}", encoding="utf-8")
        receipt = {
            "status": "complete",
            "request_id": options["--request-id"],
            "bundle_hash": adapter._bundle_identity(Path(options["--bundle"])),
            "protocol_sha256": adapter.hashlib.sha256(Path(options["--protocol"]).read_bytes()).hexdigest(),
            "scenario_reference": options["--scenario"],
            "execution": {
                "horizon": int(options["--horizon"]),
                "device": options["--device"],
                "num_envs": int(options["--num-envs"]),
                "policy_seed": int(options["--policy-seed"]),
            },
            "metrics": {"mean_total_cost": 12.5},
            "artifacts": {"summary": "summary.json"},
        }
        if mutation in {"request_id", "bundle_hash", "protocol_sha256", "scenario_reference", "status"}:
            receipt[mutation] = "wrong-value"
        elif mutation == "execution":
            receipt["execution"]["horizon"] = 999
        elif mutation == "missing-artifact":
            (output / "summary.json").unlink()
        elif mutation == "changed-input":
            (root / "protocol.yaml").write_text("episode_seeds: [99]\n", encoding="utf-8")
        (output / "evaluation.json").write_text(json.dumps(receipt), encoding="utf-8")
        if mutation == "nonzero":
            raise subprocess.CalledProcessError(7, command)

    monkeypatch.setattr(adapter.subprocess, "run", run)
    return commands


def test_inventory_lab_adapter_publishes_generic_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adapter_project: tuple[ModuleType, ModuleType, EvaluationRequest],
) -> None:
    """The default adapter preserves native evidence and satisfies Arena's generic validator."""
    adapter, _contract, request = adapter_project
    commands = _install_native_evaluator(adapter, tmp_path, monkeypatch)

    adapter.evaluate(tmp_path / "request.json", tmp_path / request.result_path.parent)

    assert len(commands) == 1
    result = validate_evaluation_result(tmp_path, request)
    assert result.metrics == {"mean_total_cost": 12.5}
    assert result.input_hashes == request.input_hashes
    assert result.artifacts == {
        "native_receipt": Path("native/evaluation.json"),
        "native_outputs": Path("native"),
    }
    assert result.metadata["evaluator"] == "inventory-lab"


@pytest.mark.parametrize(
    "mutation",
    [
        "request_id",
        "bundle_hash",
        "protocol_sha256",
        "scenario_reference",
        "status",
        "execution",
        "missing-artifact",
        "changed-input",
        "nonzero",
    ],
)
def test_inventory_lab_adapter_rejects_incomplete_or_mismatched_native_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adapter_project: tuple[ModuleType, ModuleType, EvaluationRequest],
    mutation: str,
) -> None:
    """Failed execution, changed inputs, or incompatible native evidence never publish success."""
    adapter, _contract, request = adapter_project
    _install_native_evaluator(adapter, tmp_path, monkeypatch, mutation=mutation)

    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        adapter.evaluate(tmp_path / "request.json", tmp_path / request.result_path.parent)

    assert not (tmp_path / request.result_path).exists()


def test_adapter_rejects_changed_inputs_before_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adapter_project: tuple[ModuleType, ModuleType, EvaluationRequest],
) -> None:
    """The runner verifies actual files before allowing native computation to begin."""
    adapter, _contract, request = adapter_project
    commands = _install_native_evaluator(adapter, tmp_path, monkeypatch)
    (tmp_path / "protocol.yaml").write_text("episode_seeds: [99]\n", encoding="utf-8")

    with pytest.raises(ValueError, match="dispatched input hashes"):
        adapter.evaluate(tmp_path / "request.json", tmp_path / request.result_path.parent)

    assert commands == []
    assert not (tmp_path / request.result_path.parent).exists()


@pytest.mark.parametrize("invalid", [True, float("nan"), 10**1000, "12.5"])
def test_standalone_contract_rejects_invalid_metrics(
    tmp_path: Path,
    adapter_project: tuple[ModuleType, ModuleType, EvaluationRequest],
    invalid: object,
) -> None:
    """The reusable helper enforces finite JSON numbers without silent coercion."""
    _adapter, contract, request = adapter_project
    loaded = contract.load_request(tmp_path / "request.json", tmp_path / request.result_path.parent)
    loaded.output_directory.mkdir(parents=True)

    with pytest.raises(ValueError, match="finite numeric"):
        contract.publish_result(loaded, metrics={"score": invalid}, artifacts={})

    assert not (tmp_path / request.result_path).exists()


def test_custom_evaluator_starter_fails_with_an_actionable_message(tmp_path: Path) -> None:
    """A freshly installed custom evaluator cannot produce fabricated success evidence."""
    create_project_files(tmp_path, (), evaluator="custom")

    completed = subprocess.run(
        [sys.executable, "scripts/evaluate_custom.py", "request.json", "output"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode != 0
    assert "Implement scripts/evaluate_custom.py" in completed.stderr
    assert not (tmp_path / "output").exists()
