# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check that worker recovery preserves the current frozen evaluation request."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from inventory_arena.services.experiments import ExperimentActionRejectedError, ExperimentStatus
from inventory_arena.services.subagents import SubagentJob, SubagentJobStatus
from test_experiment_service import _evaluation_inputs, _FakeSubagents, _service


class _BlockingContinuationSubagents(_FakeSubagents):
    """Hold a continuation before job creation to expose concurrent dispatches."""

    def __init__(self) -> None:
        """Create synchronization points within the active event loop."""
        super().__init__()
        self.continuation_started = asyncio.Event()
        self.continuation_release = asyncio.Event()

    async def continue_interrupted_job(self, run_id: str, prompt: str) -> SubagentJob:
        """Wait until the test permits the resumed worker to be persisted."""
        self.continuation_started.set()
        await self.continuation_release.wait()
        return await super().continue_interrupted_job(run_id, prompt)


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


@pytest.mark.parametrize("changed_input", ["output", "bundle", "protocol", "missing_protocol"])
def test_evaluator_continuation_requires_unstarted_unchanged_inputs(tmp_path: Path, changed_input: str) -> None:
    """Started or changed attempts require a fresh request and output directory."""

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
        spec = service.get(experiment.id).evaluation
        assert spec is not None
        if changed_input == "output":
            service.artifact_path(spec.result_path.parent).mkdir(parents=True)
        elif changed_input == "bundle":
            (tmp_path / bundle / "loader.py").write_text("# Modified policy\n", encoding="utf-8")
        elif changed_input == "protocol":
            (tmp_path / protocol).write_text("episode_seeds: [44, 55]\n", encoding="utf-8")
        else:
            (tmp_path / protocol).unlink()

        with pytest.raises(ExperimentActionRejectedError, match="dispatch a new"):
            await service.continue_job(experiment.id, evaluator.run_id, "Retry evaluation.")

        assert len(subagents.dispatches) == 1
        assert service.get(experiment.id).evaluation == spec

    asyncio.run(run_test())


def test_unstarted_evaluator_continuation_serializes_with_development(tmp_path: Path) -> None:
    """Continuation reserves its experiment until the resumed job is visible."""

    async def run_test() -> None:
        """Hold recovery while a competing developer dispatch waits on its lock."""
        subagents = _BlockingContinuationSubagents()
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
        continuation = asyncio.create_task(
            service.continue_job(experiment.id, evaluator.run_id, "Continue evaluation.")
        )
        await subagents.continuation_started.wait()
        development = asyncio.create_task(service.dispatch(experiment.id, "Change the policy."))
        await asyncio.sleep(0)
        assert not development.done()

        subagents.continuation_release.set()
        resumed = await continuation
        with pytest.raises(ExperimentActionRejectedError, match="active evaluation"):
            await development

        current = service.get(experiment.id)
        assert current.status is ExperimentStatus.EVALUATE
        assert current.evaluation is not None
        assert resumed.parent_run_id == evaluator.run_id
        assert resumed.experiment_role == "evaluator"
        assert resumed.launch_metadata["evaluation_request_id"] == current.evaluation.request_id
        assert "python -m inventory_lab.evaluation" in resumed.prompt

    asyncio.run(run_test())
