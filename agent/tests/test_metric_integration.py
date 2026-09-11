"""Exercise configured results from manager tools through persisted API data to JS."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from inventory_lab.config import load_scenario
from inventory_lab_assistant.api.service import APIService
from inventory_lab_assistant.config import APIConfig, ExperimentConfig
from inventory_lab_assistant.experiments import ExperimentMiddleware, ExperimentService, ExperimentStatus
from inventory_lab_assistant.experiments.events import ExperimentResultsChanged, ExperimentStatusChanged
from inventory_lab_assistant.utilities.eventbus import EventBus


class _NoJobs:
    def list_jobs(self, **_: object) -> list[object]:
        return []


def _profile(name: str) -> tuple[ExperimentConfig, list[dict[str, float]]]:
    if name == "default":
        return ExperimentConfig(), [
            {"mean_total_cost": cost, "mean_fill_rate_percentage": fill,
             "mean_service_level_percentage": 100, "total_cost_std": 0,
             "cvar_95_total_cost": cost}
            for cost, fill in [(10, 100), (0, 98.7), (0, 100)]
        ]
    if name == "empty":
        return ExperimentConfig.model_validate({"metric_catalog": {"metrics": []}}), [{}]
    config = ExperimentConfig.model_validate({"metric_catalog": {"metrics": [
        {"key": "reward", "label": "Reward", "format": "number", "direction": "maximize",
         "display_order": 1, "leaderboard_priority": 1, "minimum": 0, "maximum": 10, "unit": "points"},
        {"key": "latency", "label": "Latency", "format": "number", "direction": "minimize",
         "display_order": 0, "leaderboard_priority": 2, "minimum": 0, "unit": "ms"},
        {"key": "observations", "label": "Observations", "format": "number", "direction": "none",
         "display_order": 2, "minimum": 0},
    ]}})
    return config, [
        {"reward": 0, "latency": 0, "observations": 1000},
        {"reward": 10, "latency": 5, "observations": 1000},
        {"reward": 10, "latency": 1, "observations": 0},
    ]


@pytest.mark.parametrize("profile", ["default", "custom", "empty"])
def test_metric_integration(tmp_path: Path, profile: str) -> None:
    """Real local receipts remain mandatory for every profile, including empty."""
    config, values = _profile(profile)
    bus = EventBus()

    def service() -> ExperimentService:
        return ExperimentService.from_config(
            config, registry_path=tmp_path / "registry", repo_root=tmp_path / "repository",
            workspace_root=tmp_path / "workspaces", subagents=_NoJobs(), event_bus=bus,
        )

    experiments = service()
    finalize = next(tool for tool in ExperimentMiddleware(experiments).tools if tool.name == "finalize_experiment")
    ids = []

    async def record() -> None:
        for index, metrics in enumerate(values):
            experiment = experiments.create(name=f"Result {index}", slug=f"result-{index}",
                                            parent_id=ids[-1] if ids else None)
            ids.append(experiment.id)
            assert experiment.plan_md_path is not None
            experiment.plan_md_path.write_text("# Approved local evidence\n", encoding="utf-8")
            experiments.write_run_spec(experiment.id, {
                "schema_version": 1, "mode": "evaluate", "metadata": {"experiment_id": experiment.id},
                "base_seed": 7, "horizon": 2, "scenario": {"id": "baseline"},
                "scenario_digest": load_scenario("baseline").digest,
                "policy": {"kind": "dynamic_ss_policy"}, "runtime": {"device": "cpu", "num_envs": 1},
                "tracking": {"backends": []}, "artifacts": {"run_output_dir": "runs/r1/output"},
                "evaluation_protocol": {"num_episodes": 1, "episode_seeds": [101],
                                        "measurement_steps": 2, "metrics": ["total_cost"]},
            })
            experiments.claim_run(experiment.id, "r1")
            experiments.set_status(experiment.id, ExperimentStatus.DEVELOP)
            experiments.set_status(experiment.id, ExperimentStatus.EVALUATE)
            arguments = {"experiment_id": experiment.id, "status": "SUCCESS", "metrics": metrics,
                         "report_markdown": "# Verified result", "claimed_run_id": "r1"}
            rejected = json.loads(finalize.invoke(arguments))
            assert rejected["finalized"] is False
            assert "registered run receipt" in rejected["error"]
            assert experiments.get(experiment.id).status is ExperimentStatus.EVALUATE
            assert experiment.report_md_path is not None and not experiment.report_md_path.exists()
            assert experiment.workspace_path is not None
            artifact = experiment.workspace_path / "runs/r1/output/result.json"
            artifact.parent.mkdir()
            artifact.write_text(json.dumps(metrics), encoding="utf-8")
            experiments.register_run_receipt(experiment.id, "r1", artifact_paths=["runs/r1/output/result.json"])
            result_event = bus.wait_for(ExperimentResultsChanged)
            status_event = bus.wait_for(ExperimentStatusChanged)
            result = json.loads(finalize.invoke(arguments))
            assert result["status"] == "SUCCESS" and result["metrics"] == metrics
            assert "kpis" not in result
            for event in [await result_event, await status_event]:
                assert event.payload["id"] == experiment.id
                assert event.payload["metrics"] == metrics
                assert "kpis" not in event.payload
            assert json.loads(finalize.invoke(arguments))["finalized"] is False

    asyncio.run(record())
    reloaded = service()
    for experiment_id, metrics in zip(ids, values, strict=True):
        stored = reloaded.get(experiment_id)
        assert stored.metrics == metrics and all(type(value) is float for value in stored.metrics.values())
        assert stored.status is ExperimentStatus.SUCCESS and "r1" in stored.run_receipts
    api = APIService.from_config(APIConfig(), experiments=reloaded, event_bus=bus)
    with TestClient(api.app) as client:
        definitions = client.get("/api/experiment-metrics").json()
        records = client.get("/api/experiments").json()
        assert definitions == [item.model_dump(mode="json") for item in reloaded.list_metric_definitions()]
        assert {item["id"]: item["metrics"] for item in records} == dict(zip(ids, values, strict=True))
        for experiment_id in ids:
            detail = client.get(f"/api/experiments/{experiment_id}").json()["experiment"]
            assert detail["metrics"] == reloaded.get(experiment_id).metrics and "kpis" not in detail
        payload = {"profile": profile, "definitions": definitions, "experiments": records, "ids": ids}
    fixture = tmp_path / "api-metrics.json"
    fixture.write_text(json.dumps(payload), encoding="utf-8")
    # The Node test reads real response JSON, not a separately maintained transport schema.
    completed = subprocess.run(
        ["node", "--test", "--test-name-pattern=serialized API profile",
         str(Path(__file__).with_name("dashboard_metrics.test.cjs"))],
        env={**os.environ, "METRIC_API_FIXTURE": str(fixture)}, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
