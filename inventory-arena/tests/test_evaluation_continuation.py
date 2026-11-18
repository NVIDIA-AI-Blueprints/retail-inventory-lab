# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check that interrupted evaluations require a fresh process dispatch."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from inventory_arena.services.experiments import ExperimentActionRejectedError, ExperimentStatus
from inventory_arena.services.subagents import SubagentJobStatus
from test_experiment_service import _evaluation_inputs, _FakeSubagents, _service


def test_developer_continuation_cannot_overlap_evaluation(tmp_path: Path) -> None:
    """An old developer cannot invalidate a request while its evaluator runs."""

    async def run_test() -> None:
        """Attempt developer recovery after evaluation has started."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Recovery", slug="recovery")
        developer = await service.dispatch(experiment.id, "Develop a policy.")
        developer.status = SubagentJobStatus.INTERRUPTED
        bundle, protocol = _evaluation_inputs(tmp_path)
        await service.dispatch_evaluation(
            experiment.id,
            policy_bundle=bundle,
            scenario="example",
            evaluation_protocol=protocol,
            horizon=3,
        )
        spec = service.get(experiment.id).evaluation

        with pytest.raises(ExperimentActionRejectedError, match="active experiment work"):
            await service.continue_job(experiment.id, developer.run_id, "Change the policy.")

        current = service.get(experiment.id)
        assert current.status is ExperimentStatus.EVALUATE
        assert current.evaluation == spec
        assert len(subagents.dispatches) == 2

    asyncio.run(run_test())


@pytest.mark.parametrize("backend_name", ["evaluator", "developer"])
@pytest.mark.parametrize("changed_input", ["unchanged", "output", "bundle", "protocol", "missing_protocol"])
def test_evaluator_continuation_requires_fresh_dispatch(
    tmp_path: Path,
    backend_name: str,
    changed_input: str,
) -> None:
    """Process and legacy agent evaluations cannot resume through a prompt."""

    async def run_test() -> None:
        """Reject recovery without creating another worker or replacing evidence."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Frozen recovery", slug="frozen-recovery")
        service.set_status(experiment.id, ExperimentStatus.DEVELOP)
        bundle, protocol = _evaluation_inputs(tmp_path)
        evaluator = await service.dispatch_evaluation(
            experiment.id,
            policy_bundle=bundle,
            scenario="example",
            evaluation_protocol=protocol,
            horizon=3,
        )
        evaluator.status = SubagentJobStatus.INTERRUPTED
        evaluator.subagent = backend_name
        spec = service.get(experiment.id).evaluation
        assert spec is not None
        if changed_input == "output":
            service.artifact_path(spec.result_path.parent).mkdir(parents=True)
        elif changed_input == "bundle":
            (tmp_path / bundle / "loader.py").write_text("# Modified policy\n", encoding="utf-8")
        elif changed_input == "protocol":
            (tmp_path / protocol).write_text("episode_seeds: [44, 55]\n", encoding="utf-8")
        elif changed_input == "missing_protocol":
            (tmp_path / protocol).unlink()

        with pytest.raises(ExperimentActionRejectedError, match="dispatch a new"):
            await service.continue_job(experiment.id, evaluator.run_id, "Retry evaluation.")

        assert len(subagents.dispatches) == 1
        assert service.get(experiment.id).evaluation == spec

    asyncio.run(run_test())


def test_interrupted_evaluator_can_be_replaced_by_fresh_dispatch(tmp_path: Path) -> None:
    """A new evaluation gets a new request and preserves its interrupted history."""

    async def run_test() -> None:
        """Dispatch an independent process after the previous attempt stops."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Serialized recovery", slug="serialized-recovery")
        service.set_status(experiment.id, ExperimentStatus.DEVELOP)
        bundle, protocol = _evaluation_inputs(tmp_path)
        evaluator = await service.dispatch_evaluation(
            experiment.id,
            policy_bundle=bundle,
            scenario="example",
            evaluation_protocol=protocol,
            horizon=3,
        )
        evaluator.status = SubagentJobStatus.INTERRUPTED
        previous_spec = service.get(experiment.id).evaluation
        replacement = await service.dispatch_evaluation(
            experiment.id,
            policy_bundle=bundle,
            scenario="example",
            evaluation_protocol=protocol,
            horizon=3,
        )

        current = service.get(experiment.id)
        assert current.status is ExperimentStatus.EVALUATE
        assert current.evaluation is not None
        assert previous_spec is not None
        assert current.evaluation.request_id != previous_spec.request_id
        assert current.evaluation.result_path != previous_spec.result_path
        assert replacement.parent_run_id is None
        assert replacement.subagent == "evaluator"
        assert replacement.experiment_role == "evaluator"
        assert replacement.launch_metadata["evaluation_request_id"] == current.evaluation.request_id
        assert evaluator.status is SubagentJobStatus.INTERRUPTED
        assert evaluator.resolution_run_id is None
        assert len(subagents.dispatches) == 2

    asyncio.run(run_test())
