# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise experiment evaluation through a real managed process, without agents."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import textwrap
from pathlib import Path

import pytest

from inventory_arena.cli.project_setup import create_project_files
from inventory_arena.config import EvaluationConfig
from inventory_arena.services.experiments import (
    Experiment,
    ExperimentActionRejectedError,
    ExperimentService,
    ExperimentStatus,
)
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import SubagentJob, SubagentJobStatus, SubagentService


def _install_local_evaluator(root: Path) -> Path:
    """Supply a tiny CLI fixture while preserving the exact production argument list."""
    binary_directory = root / "bin"
    binary_directory.mkdir()
    uv = binary_directory / "uv"
    uv.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "assert sys.argv[1:3] == ['run', 'python']\n"
        "os.execv(sys.executable, [sys.executable, *sys.argv[3:]])\n",
        encoding="utf-8",
    )
    uv.chmod(0o755)
    package = root / "inventory_lab"
    package.mkdir()
    (package / "__init__.py").write_text('"""Native evaluator fixture package."""\n', encoding="utf-8")
    (package / "evaluation.py").write_text(
        textwrap.dedent('''\
            """Publish a known receipt to exercise process orchestration only."""
            import argparse
            import hashlib
            import json
            import sys
            from pathlib import Path

            parser = argparse.ArgumentParser()
            for name in ("bundle", "scenario", "protocol", "output", "device", "request-id"):
                parser.add_argument("--" + name, required=True)
            for name in ("horizon", "num-envs", "policy-seed"):
                parser.add_argument("--" + name, type=int, required=True)
            args = parser.parse_args()
            output = Path(args.output)
            output.mkdir(parents=True, exist_ok=False)
            manifest_path = Path(args.bundle) / "bundle.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            canonical_manifest = json.dumps(
                {key: value for key, value in manifest.items() if value is not None},
                sort_keys=True,
                separators=(",", ":"),
            )
            metrics = {
                "mean_total_cost": 123.0,
                "mean_fill_rate_percentage": 98.0,
                "mean_service_level_percentage": 97.0,
                "total_cost_std": 4.0,
                "cvar_95_total_cost": 130.0,
            }
            receipt = {
                "status": "complete",
                "request_id": args.request_id,
                "bundle_hash": hashlib.sha256(canonical_manifest.encode("utf-8")).hexdigest(),
                "scenario_reference": args.scenario,
                "protocol_sha256": hashlib.sha256(Path(args.protocol).read_bytes()).hexdigest(),
                "execution": {
                    "horizon": args.horizon, "device": args.device,
                    "num_envs": args.num_envs, "policy_seed": args.policy_seed,
                },
                "metrics": metrics,
            }
            (output / "evaluation.json").write_text(json.dumps(receipt))
            Path("invocation.json").write_text(json.dumps(sys.argv))
            print("Direct evaluator fixture completed.")
        '''),
        encoding="utf-8",
    )
    return binary_directory


@pytest.mark.skipif(os.name != "posix", reason="The executable uv fixture uses a POSIX shebang.")
@pytest.mark.parametrize("runner_mode", ["starter", "custom", "failed-collection"])
def test_experiment_executes_evaluation_without_any_agent_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner_mode: str,
) -> None:
    """Persist a request, execute the CLI, capture logs, and finalize from its receipt."""
    create_project_files(tmp_path, agent_types=())
    binary_directory = _install_local_evaluator(tmp_path)
    monkeypatch.setenv("PATH", f"{binary_directory}{os.pathsep}{os.environ['PATH']}")
    evaluation_config = EvaluationConfig()
    if runner_mode != "starter":
        script = tmp_path / "scripts" / "site runner.sh"
        invocation = (
            'bash scripts/run-evaluation.sh "$@"\nexit 9\n'
            if runner_mode == "failed-collection"
            else 'exec bash scripts/run-evaluation.sh "$@"\n'
        )
        script.write_text(
            '#!/usr/bin/env bash\n'
            'set -euo pipefail\n'
            '[[ "$1" == ";literal argument" ]]\n'
            'shift\n'
            '[[ "$1" == /* && "$2" == /* ]]\n'
            'echo "Custom runner invoked"\n'
            + invocation,
            encoding="utf-8",
        )
        evaluation_config.runner = ["bash", "scripts/site runner.sh", ";literal argument"]

    async def run_test() -> None:
        """Run the owning services with no configured developer or ACP backend."""
        subagents = SubagentService(
            backends={},
            registry=Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda job: job.run_id),
            workspace_root=tmp_path,
        )
        experiments = ExperimentService(
            registry=Registry(tmp_path / "experiments", record_type=Experiment, key=lambda experiment: experiment.id),
            repo_root=tmp_path,
            subagents=subagents,
            evaluation_config=evaluation_config,
        )
        experiment = experiments.create(name="Code execution", slug="code-execution")
        experiments.set_status(experiment.id, ExperimentStatus.DEVELOP)
        assert experiment.report_md_path is not None
        report_path = experiments.artifact_path(experiment.report_md_path)
        report_path.write_text("# Development report\n\nThe frozen policy is ready.\n", encoding="utf-8")
        original_report = report_path.read_bytes()
        bundle = tmp_path / "frozen policy"
        bundle.mkdir()
        (bundle / "bundle.json").write_text("{}\n", encoding="utf-8")
        (tmp_path / "protocol.yaml").write_text("episode_seeds: [11]\n", encoding="utf-8")
        try:
            job = await experiments.dispatch_evaluation(
                experiment.id,
                policy_bundle=bundle.name,
                scenario="fixture",
                evaluation_protocol="protocol.yaml",
                horizon=3,
            )
            spec = experiments.get(experiment.id).evaluation
            assert spec is not None

            async def wait_for_completion() -> SubagentJob:
                """Bound the integration test while allowing the real process to finish."""
                while True:
                    current = subagents.get_job(job.run_id)
                    if current.finished_at is not None:
                        return current
                    await asyncio.sleep(0.01)

            finished = await asyncio.wait_for(wait_for_completion(), timeout=10)
            expected_status = SubagentJobStatus.FAIL if runner_mode == "failed-collection" else SubagentJobStatus.DONE
            assert finished.status is expected_status, finished.response
            assert finished.subagent == "evaluator"
            assert [item["name"] for item in subagents.list_subagents()] == ["evaluator"]
            assert json.loads((tmp_path / "invocation.json").read_text())[1:] == spec.argv()[5:]
            assert "Direct evaluator fixture completed." in experiments.artifact_path(spec.log_path).read_text()
            request_file = experiments.artifact_path(spec.result_path.parent.with_suffix(".request.json"))
            request = json.loads(request_file.read_text(encoding="utf-8"))
            assert request["request_id"] == spec.request_id
            assert request["argv"] == spec.argv()
            assert request["runner"] == spec.runner == evaluation_config.runner
            if runner_mode != "starter":
                assert "Custom runner invoked" in experiments.artifact_path(spec.log_path).read_text()
            assert report_path.read_bytes() == original_report
            receipt = json.loads(experiments.artifact_path(spec.result_path).read_text())
            if runner_mode == "failed-collection":
                with pytest.raises(ExperimentActionRejectedError, match="runner must finish successfully"):
                    experiments.finalize(experiment.id, status=ExperimentStatus.SUCCESS, metrics=receipt["metrics"])
                assert experiments.get(experiment.id).status is ExperimentStatus.EVALUATE
                return
            completed = experiments.finalize(experiment.id, status=ExperimentStatus.SUCCESS, metrics=receipt["metrics"])
            assert completed.status is ExperimentStatus.SUCCESS
            assert completed.metrics == receipt["metrics"]
        finally:
            await subagents.stop_all()

    asyncio.run(run_test())
