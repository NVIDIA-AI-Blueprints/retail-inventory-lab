# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cross-layer integration tests for configured experiment metrics."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi.testclient import TestClient
from fastmcp import Client

from inventory_arena.config import InventoryAgentConfig
from inventory_arena.services.api.mcp import build_mcp_server
from inventory_arena.services.api.service import APIService
from inventory_arena.services.eventbus import EventBus
from inventory_arena.services.experiments import ExperimentStatus
from pipeline_test_utils import FakeSubagents, build_service, end_run


def test_custom_metric_catalog_flows_through_service_rest_and_mcp(tmp_path: Path, monkeypatch) -> None:
    """One custom catalog validates the evaluator's metrics and drives both public metadata surfaces."""
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """\
experiments:
  metric_catalog:
    metrics:
      - key: reward
        label: Mean reward
        unit: points
        format: number
        direction: maximize
        display_order: 1
        leaderboard_priority: 1
      - key: latency_ms
        label: Evaluation latency
        unit: ms
        format: number
        minimum: 0
        direction: minimize
        display_order: 0
        leaderboard_priority: 2
subagents:
  developer: {type: codex}
""",
        encoding="utf-8",
    )
    runtime_config = InventoryAgentConfig.from_yaml_file(config_path)
    event_bus = EventBus()
    subagents = FakeSubagents(tmp_path)
    experiments = build_service(
        tmp_path, subagents, event_bus=event_bus, metric_catalog=runtime_config.experiments.metric_catalog,
    )

    # Only the configured metrics of a valid evaluation result are recorded.
    experiment = experiments.create(name="Custom policy", slug="custom-policy")

    async def evaluate() -> None:
        await experiments.move(experiment.id, ExperimentStatus.EVALUATE)
        await end_run(
            experiments, subagents.latest("evaluator"),
            metrics={"reward": 91.4, "latency_ms": 18.7, "episodes": 100},
        )
        judge = subagents.latest("judge")
        await experiments.move(
            experiment.id, ExperimentStatus.SUCCESS, message="Checks pass.", actor_run_id=judge.run_id,
        )

    asyncio.run(evaluate())
    assert experiments.get(experiment.id).metrics == {"reward": 91.4, "latency_ms": 18.7}

    # REST exposes the ordered definitions and the generic result mapping.
    api = APIService.from_config(
        runtime_config.api, experiments=experiments, subagents=subagents, event_bus=event_bus,  # type: ignore[arg-type]
    )
    with TestClient(api.app) as client:
        definitions = client.get("/api/experiment-metrics").json()
        records = client.get("/api/experiments").json()
    assert [definition["key"] for definition in definitions] == ["latency_ms", "reward"]
    assert records[0]["metrics"] == {"reward": 91.4, "latency_ms": 18.7}
    assert records[0]["status"] == "SUCCESS"

    # MCP returns the same configured definitions and persisted values.
    async def inspect_mcp() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        async with Client(build_mcp_server(experiments, subagents)) as client:  # type: ignore[arg-type]
            metric_result = await client.call_tool("list_experiment_metrics", {})
            experiment_result = await client.call_tool("list_experiments", {})
        return json.loads(metric_result.data), json.loads(experiment_result.data)

    mcp_definitions, mcp_records = asyncio.run(inspect_mcp())
    assert mcp_definitions == definitions
    assert mcp_records[0]["metrics"] == records[0]["metrics"]
