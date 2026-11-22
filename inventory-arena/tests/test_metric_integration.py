# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cross-layer integration tests for configured experiment metrics."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from fastmcp import Client

from evaluation_test_utils import record_evaluation
from inventory_arena.config import InventoryAgentConfig
from inventory_arena.services.api.mcp import build_mcp_server
from inventory_arena.services.api.service import APIService
from inventory_arena.services.eventbus import EventBus
from inventory_arena.services.experiments import Experiment, ExperimentService, ExperimentStatus
from inventory_arena.services.inbox import JudgeInboxService
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import SubagentJob, SubagentService


def test_custom_metric_catalog_flows_through_service_rest_and_mcp(tmp_path: Path, monkeypatch) -> None:
    """One custom catalog drives validation and both public metadata surfaces."""
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """\
judge:
  model: {url: http://localhost, name: test}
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

    # Load the public configuration and inject its catalog into the owning service.
    runtime_config = InventoryAgentConfig.from_yaml_file(config_path)
    event_bus = EventBus()
    subagents = MagicMock(spec=SubagentService)
    jobs: dict[str, SubagentJob] = {}
    subagents.list_jobs.side_effect = lambda **filters: [] if filters.get("alive_only") else list(jobs.values())
    subagents.list_pending_permissions.return_value = []
    judge_inbox = MagicMock(spec=JudgeInboxService)
    judge_inbox.is_judging.return_value = False
    judge_inbox.is_blocked.return_value = False
    judge_inbox.list_blocked.return_value = []
    registry = Registry(tmp_path / "experiments", record_type=Experiment, key=lambda item: item.id)
    experiments = ExperimentService(
        metric_catalog=runtime_config.experiments.metric_catalog,
        registry=registry,
        repo_root=tmp_path,
        subagents=subagents,
        event_bus=event_bus,
    )

    # Persist a result that can only pass when the custom catalog is active.
    experiment = experiments.create(name="Custom policy", slug="custom-policy")
    experiments.set_status(experiment.id, ExperimentStatus.DEVELOP)
    assert experiment.report_md_path is not None
    (tmp_path / experiment.report_md_path).write_text("# Custom policy report\n", encoding="utf-8")
    record_evaluation(experiments, registry, experiment.id, {"reward": 91.4, "latency_ms": 18.7}, jobs=jobs)
    experiments.finalize(
        experiment.id,
        status=ExperimentStatus.SUCCESS,
        metrics={"reward": 91.4, "latency_ms": 18.7},
    )

    # REST exposes the ordered definitions and the generic result mapping.
    api = APIService.from_config(
        runtime_config.api,
        experiments=experiments,
        subagents=subagents,
        judge_inbox=judge_inbox,
        event_bus=event_bus,
    )
    with TestClient(api.app) as client:
        definitions = client.get("/api/experiment-metrics").json()
        records = client.get("/api/experiments").json()
    assert [definition["key"] for definition in definitions] == ["latency_ms", "reward"]
    assert records[0]["metrics"] == {"reward": 91.4, "latency_ms": 18.7}

    # MCP returns the same configured definitions and persisted values.
    async def inspect_mcp() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        async with Client(build_mcp_server(experiments, subagents, judge_inbox)) as client:
            metric_result = await client.call_tool("list_experiment_metrics", {})
            experiment_result = await client.call_tool("list_experiments", {})
        return json.loads(metric_result.data), json.loads(experiment_result.data)

    mcp_definitions, mcp_records = asyncio.run(inspect_mcp())
    assert mcp_definitions == definitions
    assert mcp_records[0]["metrics"] == records[0]["metrics"]
