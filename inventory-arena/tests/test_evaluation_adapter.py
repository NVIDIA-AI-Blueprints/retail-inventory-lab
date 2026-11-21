# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the installed Inventory Lab adapter and standalone evaluator helpers."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from inventory_arena.cli.project_setup import create_project_files
from inventory_arena.services.subagents.backends.evaluation.contract import (
    EvaluationRequest,
    evaluation_input_hashes,
    validate_evaluation_result,
)

_EXAMPLES_ROOT = Path(__file__).resolve().parents[2] / "examples"


@pytest.fixture(params=["scaffold", "examples"])
def evaluator_project(tmp_path: Path, request: pytest.FixtureRequest) -> str:
    """Install either the packaged scaffold or the actual checked-in example evaluator."""
    create_project_files(tmp_path, ())
    variant = str(request.param)
    if variant == "examples":
        shutil.copytree(_EXAMPLES_ROOT / "evaluation", tmp_path / "evaluation", dirs_exist_ok=True)
    return variant


def test_default_runner_owns_all_native_settings_and_protocol(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evaluator_project: str,
) -> None:
    """Both runners supply fixed settings without reading a separate runtime config file."""
    binary_directory = tmp_path / "bin"
    binary_directory.mkdir()
    executable = binary_directory / "uv"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "Path('runner-arguments.json').write_text(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{binary_directory}{os.pathsep}{os.environ['PATH']}")

    subprocess.run(["bash", "evaluation/run.sh", str(tmp_path / "runs" / "attempt")], cwd=tmp_path, check=True)

    command = json.loads((tmp_path / "runner-arguments.json").read_text())
    assert command[:3] == ["run", "python", "evaluation/evaluate_inventory_lab.py"]
    assert command[-1:] == [str(tmp_path / "runs" / "attempt")]
    assert dict(zip(command[3:-1:2], command[4:-1:2], strict=True)) == {
        "--scenario": "constrained_economic_sku_classes",
        "--horizon": "545" if evaluator_project == "examples" else "455",
        "--device": "cuda" if evaluator_project == "examples" else "cpu",
        "--num-envs": "32" if evaluator_project == "examples" else "1",
        "--policy-seed": "42" if evaluator_project == "examples" else "0",
        "--protocol": "evaluation/protocol.yaml",
    }
    assert not (tmp_path / "configs" / "evaluation.yaml").exists()
    protocol = yaml.safe_load((tmp_path / "evaluation" / "protocol.yaml").read_text())
    assert protocol["warmup_steps"] == (180 if evaluator_project == "examples" else 90)
    assert protocol["measurement_steps"] == 365
    episodes = 1000 if evaluator_project == "examples" else 16
    assert protocol["num_episodes"] == len(set(protocol["episode_seeds"])) == episodes
    if evaluator_project == "examples":
        historical_protocol = yaml.safe_load(
            (_EXAMPLES_ROOT / "configs" / "evaluation" / "research_confirmation.yaml").read_text()
        )
        # List equality preserves the historical seed order as well as its set.
        assert protocol["episode_seeds"] == historical_protocol["episode_seeds"]
        assert protocol == historical_protocol
    else:
        assert protocol["metrics"] == ["total_cost", "fill_rate", "service_level", "var_95", "cvar_95"]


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
    evaluator_project: str,
) -> tuple[ModuleType, ModuleType, EvaluationRequest]:
    """Install the real scripts and declare small, frozen evaluator inputs."""
    monkeypatch.chdir(tmp_path)
    contract = _load_script(tmp_path / "evaluation" / "evaluation_contract.py", "evaluation_contract", monkeypatch)
    adapter = _load_script(tmp_path / "evaluation" / "evaluate_inventory_lab.py", "evaluate_inventory_lab", monkeypatch)
    bundle = tmp_path / "runs" / "attempt" / "policy-bundle"
    bundle.mkdir(parents=True)
    (bundle / "policy.py").write_text("def load_policy(bundle_dir): pass\n", encoding="utf-8")
    (tmp_path / "evaluation" / "protocol.yaml").write_text("episode_seeds: [11]\n", encoding="utf-8")
    run_dir = Path("runs/attempt")
    inputs = {"policy_bundle": run_dir / "policy-bundle"}
    request = EvaluationRequest(
        request_id="adapter-test",
        evaluation_path=Path("evaluation"),
        inputs=inputs,
        input_hashes=evaluation_input_hashes(tmp_path, Path("evaluation"), inputs, run_dir_path=run_dir),
        run_dir_path=run_dir,
        runner=["bash", "evaluation/run.sh"],
        result_path=run_dir / "policy-bundle/eval/adapter-test/evaluation.json",
        log_path=run_dir / "evaluation-adapter-test.log",
    )
    monkeypatch.setenv("ARENA_EVALUATION_REQUEST_ID", request.request_id)
    digest = hashlib.sha256(
        json.dumps(request.input_hashes, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    monkeypatch.setenv("ARENA_EVALUATION_INPUT_DIGEST", digest)
    monkeypatch.setenv("ARENA_EVALUATION_OUTPUT_DIR", str(tmp_path / request.result_path.parent))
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
    bundle_hash = adapter._bundle_identity(adapter.load_run(root / "runs" / "attempt"))

    def run(command: list[str], *, check: bool) -> None:
        """Publish a native receipt or a selected realistic failure after execution."""
        assert check
        assert command[:5] == ["uv", "run", "python", "-m", "inventory_lab.evaluation"]
        commands.append(command)
        options = dict(zip(command[5::2], command[6::2], strict=True))
        output = Path(options["--output"])
        assert output.parent == root / "runs/attempt/policy-bundle/eval/adapter-test"
        assert not output.exists()
        output.mkdir()
        (output / "summary.json").write_text("{}", encoding="utf-8")
        receipt = {
            "status": "complete",
            "request_id": options["--request-id"],
            "bundle_hash": bundle_hash,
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
            (root / "evaluation" / "protocol.yaml").write_text("episode_seeds: [99]\n", encoding="utf-8")
        (output / "evaluation.json").write_text(json.dumps(receipt), encoding="utf-8")
        if mutation == "nonzero":
            raise subprocess.CalledProcessError(7, command)

    monkeypatch.setattr(adapter.subprocess, "run", run)
    return commands


def _run_adapter(adapter: ModuleType, root: Path, request: EvaluationRequest) -> None:
    """Invoke the adapter with the same explicit settings boundary as run.sh."""
    adapter.evaluate(
        root / request.run_dir_path,
        protocol_path=root / "evaluation" / "protocol.yaml",
        settings={"scenario": "example", "horizon": 3, "device": "cpu", "num_envs": 1, "policy_seed": 0},
    )


def test_inventory_lab_adapter_publishes_generic_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adapter_project: tuple[ModuleType, ModuleType, EvaluationRequest],
) -> None:
    """The default adapter preserves native evidence and satisfies Arena's generic validator."""
    adapter, _contract, request = adapter_project
    commands = _install_native_evaluator(adapter, tmp_path, monkeypatch)

    _run_adapter(adapter, tmp_path, request)

    assert len(commands) == 1
    result = validate_evaluation_result(tmp_path, request)
    assert result.metrics == {"mean_total_cost": 12.5}
    assert result.input_hashes == request.input_hashes
    assert result.artifacts == {
        "native_receipt": Path("native/evaluation.json"),
        "native_outputs": Path("native"),
        "settings": Path("settings.json"),
    }
    assert result.metadata["evaluator"] == "inventory-lab"
    output = tmp_path / request.result_path.parent
    settings = json.loads((output / "settings.json").read_text())
    assert settings == result.metadata["settings"]
    assert settings == {
        "scenario": "example",
        "horizon": 3,
        "device": "cpu",
        "num_envs": 1,
        "policy_seed": 0,
        "protocol": "evaluation/protocol.yaml",
        "protocol_sha256": hashlib.sha256((tmp_path / "evaluation/protocol.yaml").read_bytes()).hexdigest(),
    }
    assert not (output / "evaluator").exists()
    assert not (tmp_path / "request.json").exists()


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
        _run_adapter(adapter, tmp_path, request)

    assert not (tmp_path / request.result_path).exists()


def test_adapter_rejects_changed_inputs_before_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adapter_project: tuple[ModuleType, ModuleType, EvaluationRequest],
) -> None:
    """The runner verifies actual files before allowing native computation to begin."""
    adapter, _contract, request = adapter_project
    commands = _install_native_evaluator(adapter, tmp_path, monkeypatch)
    (tmp_path / "evaluation" / "protocol.yaml").write_text("episode_seeds: [99]\n", encoding="utf-8")

    with pytest.raises(ValueError, match="dispatched input hashes"):
        _run_adapter(adapter, tmp_path, request)

    assert commands == []
    assert not (tmp_path / request.result_path.parent).exists()


def test_adapter_requires_protocol_within_frozen_evaluator_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adapter_project: tuple[ModuleType, ModuleType, EvaluationRequest],
) -> None:
    """The native protocol cannot be replaced by an unfrozen experiment-specific file."""
    adapter, _contract, request = adapter_project
    commands = _install_native_evaluator(adapter, tmp_path, monkeypatch)
    outside_protocol = tmp_path / "experiment-protocol.yaml"
    outside_protocol.write_text("episode_seeds: [99]\n", encoding="utf-8")

    with pytest.raises(ValueError, match="within the evaluator directory"):
        adapter.evaluate(
            tmp_path / request.run_dir_path,
            protocol_path=outside_protocol,
            settings={"scenario": "example", "horizon": 3, "device": "cpu", "num_envs": 1, "policy_seed": 0},
        )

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
    loaded = contract.load_run(tmp_path / request.run_dir_path)
    loaded.output_directory.mkdir(parents=True)

    with pytest.raises(ValueError, match="finite numeric"):
        contract.publish_result(loaded, metrics={"score": invalid}, artifacts={})

    assert not (tmp_path / request.result_path).exists()


def test_manual_runner_needs_only_experiment_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adapter_project: tuple[ModuleType, ModuleType, EvaluationRequest],
) -> None:
    """Standalone use creates an attempt without an Arena request file or environment."""
    _adapter, contract, request = adapter_project
    for name in ("ARENA_EVALUATION_REQUEST_ID", "ARENA_EVALUATION_INPUT_DIGEST", "ARENA_EVALUATION_OUTPUT_DIR"):
        monkeypatch.delenv(name)
    loaded = contract.load_run(tmp_path / request.run_dir_path)
    assert loaded.policy_bundle == tmp_path / "runs/attempt/policy-bundle"
    assert loaded.output_directory.parent == loaded.policy_bundle / "eval"
    assert loaded.request_id != request.request_id


def test_runner_excludes_previous_attempts_and_detects_policy_changes(
    tmp_path: Path,
    adapter_project: tuple[ModuleType, ModuleType, EvaluationRequest],
) -> None:
    """Past results do not alter the candidate; changing a regular policy asset does."""
    _adapter, contract, request = adapter_project
    run_dir = tmp_path / request.run_dir_path
    bundle = run_dir / "policy-bundle"
    previous = bundle / "eval/previous"
    previous.mkdir(parents=True)
    (previous / "evaluation.json").write_text("{}")
    loaded = contract.load_run(run_dir)
    assert loaded.input_hashes == request.input_hashes
    weights = bundle / "weights"
    weights.write_bytes(b"first model")
    frozen = contract.input_hashes(tmp_path, tmp_path / "evaluation", bundle)
    weights.write_bytes(b"second model")
    assert contract.input_hashes(tmp_path, tmp_path / "evaluation", bundle) != frozen


@pytest.mark.parametrize(
    "location",
    ["bundle", "bundle-dangling", "bundle-cycle", "ancestor", "file", "directory", "dangling", "cycle", "output"],
)
def test_standalone_runner_rejects_policy_bundle_symlinks(
    tmp_path: Path,
    adapter_project: tuple[ModuleType, ModuleType, EvaluationRequest],
    location: str,
) -> None:
    """Both installed runners require a real, self-contained policy handoff."""
    _adapter, contract, request = adapter_project
    run_directory = tmp_path / request.run_dir_path
    bundle = run_directory / "policy-bundle"
    if location in {"bundle", "bundle-dangling", "bundle-cycle"}:
        actual = tmp_path / "actual-bundle"
        bundle.rename(actual)
        if location == "bundle-dangling":
            target = Path("missing-bundle")
        elif location == "bundle-cycle":
            target = Path("policy-bundle")
        else:
            target = actual
        bundle.symlink_to(target, target_is_directory=True)
    elif location == "ancestor":
        actual = tmp_path / "actual-run"
        run_directory.rename(actual)
        run_directory.symlink_to(actual, target_is_directory=True)
    elif location == "file":
        (bundle / "linked-policy.py").symlink_to("policy.py")
    elif location == "directory":
        (bundle / "assets").mkdir()
        (bundle / "linked-assets").symlink_to("assets", target_is_directory=True)
    elif location == "dangling":
        (bundle / "missing.pt").symlink_to("absent.pt")
    elif location == "cycle":
        (bundle / "loop").symlink_to("loop")
    else:
        previous = bundle / "eval/previous"
        previous.mkdir(parents=True)
        (previous / "linked-policy.py").symlink_to(bundle / "policy.py")

    with pytest.raises(ValueError, match="symlinks"):
        contract.load_run(run_directory)


def test_adapter_records_hashes_for_cache_like_evaluator_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    adapter_project: tuple[ModuleType, ModuleType, EvaluationRequest],
) -> None:
    """Retain evaluator input hashes without archiving its source."""
    adapter, contract, request = adapter_project
    evaluation = tmp_path / "evaluation"
    (evaluation / ".cache").write_text("a real evaluator input")
    (evaluation / "assets.pyc").mkdir()
    (evaluation / "assets.pyc" / "data.json").write_text("{}")
    hashes = evaluation_input_hashes(
        tmp_path,
        Path("evaluation"),
        request.inputs,
        run_dir_path=request.run_dir_path,
    )
    assert hashes["evaluation/.cache"] == hashlib.sha256(
        b"a real evaluator input"
    ).hexdigest()
    assert hashes["evaluation/assets.pyc/data.json"] == hashlib.sha256(
        b"{}"
    ).hexdigest()
    request = request.model_copy(update={"input_hashes": hashes})
    monkeypatch.setenv(
        "ARENA_EVALUATION_INPUT_DIGEST", contract._input_digest(hashes)
    )
    _install_native_evaluator(adapter, tmp_path, monkeypatch)

    _run_adapter(adapter, tmp_path, request)

    result = validate_evaluation_result(tmp_path, request)
    assert result.input_hashes == hashes
    assert not (tmp_path / request.result_path.parent / "evaluator").exists()


@pytest.mark.parametrize("cache_name", [".cache", "__pycache__"])
def test_standalone_helper_rejects_output_alias_hidden_by_cache_name(
    tmp_path: Path,
    adapter_project: tuple[ModuleType, ModuleType, EvaluationRequest],
    cache_name: str,
) -> None:
    """Cache pruning cannot conceal a policy dependency on generated evaluation output."""
    _adapter, contract, request = adapter_project
    bundle = tmp_path / request.run_dir_path / "policy-bundle"
    (bundle / "eval").mkdir()
    (bundle / cache_name).symlink_to("eval", target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        contract.input_hashes(tmp_path, tmp_path / "evaluation", bundle)
