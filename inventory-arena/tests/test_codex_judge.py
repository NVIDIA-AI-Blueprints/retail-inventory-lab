# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cover direct Codex judging without a network call or real credentials."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from inventory_arena.agent.codex_judge import CodexJudge, CodexVerdict
from inventory_arena.config import CodexJudgeConfig, InventoryAgentConfig
from inventory_arena.services.eventbus import EventBus
from inventory_arena.services.experiments.models import Experiment
from inventory_arena.services.experiments.operations import ExperimentOperations
from inventory_arena.services.inbox import JudgeInboxItem, JudgeInboxService
from inventory_arena.services.subagents.events import JobEnd


def _cli(tmp_path: Path, monkeypatch, script: str, *, timeout: float = 5) -> CodexJudge:
    executable = tmp_path / "codex"
    login = (
        "import sys\nif sys.argv[-2:] == ['login', 'status']:\n    print('Logged in using ChatGPT')\n    sys.exit(0)\n"
    )
    executable.write_text(f"#!{sys.executable}\n{login}{script}", encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    return CodexJudge(
        CodexJudgeConfig(type="codex", model="test-model", timeout=timeout), Mock(spec=ExperimentOperations)
    )


def test_codex_judge_configuration() -> None:
    config = {"judge": {"type": "codex"}, "subagents": {"developer": {"type": "claude-code"}}}
    assert isinstance(InventoryAgentConfig.model_validate(config).judge, CodexJudgeConfig)
    config["judge"]["model"] = {"url": "https://example.invalid", "name": "endpoint-only"}
    with pytest.raises(ValidationError):
        InventoryAgentConfig.model_validate(config)


def test_codex_judge_uses_login_and_validates_output(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text('cli_auth_credentials_store = "keyring"\n')
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setenv("CODEX_API_KEY", "unused")
    judge = _cli(
        tmp_path,
        monkeypatch,
        """
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
assert args[0] == "exec" and args[-1] == "-"
assert args[args.index("--model")+1] == "test-model"
assert "--ignore-user-config" in args and "--ephemeral" in args
assert 'forced_login_method="chatgpt"' in args and 'cli_auth_credentials_store="keyring"' in args
assert Path.cwd() != Path(os.environ["CODEX_HOME"])
assert "OPENAI_API_KEY" not in os.environ and "CODEX_API_KEY" not in os.environ
assert Path(args[args.index("--output-schema")+1]).is_file()
assert "synthetic-plan" in sys.stdin.read()
Path(args[args.index("--output-last-message")+1]).write_text(json.dumps(
    {"summary": "Needs intervention", "action": {"kind": "block", "message": "Restore data."}}))
""",
    )
    verdict = asyncio.run(judge.decide({"plan": "synthetic-plan"}))
    asyncio.run(verdict.apply(judge.operations, "exp-1", "run-1", "thread-1"))
    judge.operations.block_experiment.assert_awaited_once_with("exp-1", "Restore data.")


@pytest.mark.parametrize("reuse", [True, False])
def test_dispatch_scopes_ids_and_deduplicates(reuse) -> None:
    verdict = CodexVerdict.model_validate(
        {"summary": "Retry", "action": {"kind": "dispatch", "prompt": "Measure latency.", "reuse_thread": reuse}}
    )
    ops = Mock(spec=ExperimentOperations)
    asyncio.run(verdict.apply(ops, "exp-1", "completion-1", "thread-1"))
    ops.dispatch_experiment_development.assert_awaited_once_with(
        "exp-1", "Measure latency.", "thread-1" if reuse else None, action_id="completion-1"
    )


def test_api_key_login_blocks_before_inference(tmp_path, monkeypatch) -> None:
    judge = _cli(tmp_path, monkeypatch, "")
    executable = Path(judge.executable)
    executable.write_text(
        f"#!{sys.executable}\nimport sys\n"
        "assert sys.argv[-2:] == ['login', 'status']\nprint('Logged in using an API key')\n"
    )
    with pytest.raises(RuntimeError, match="Run 'codex login' with ChatGPT"):
        asyncio.run(judge.decide({}))


def test_timeout_reaps_codex(tmp_path, monkeypatch) -> None:
    pid_file = tmp_path / "pid"
    judge = _cli(
        tmp_path,
        monkeypatch,
        f"""
import os, time
from pathlib import Path
Path({str(pid_file)!r}).write_text(str(os.getpid()))
time.sleep(60)
""",
        timeout=0.5,
    )
    with pytest.raises(RuntimeError, match="timeout"):
        asyncio.run(judge.decide({}))
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


@pytest.mark.parametrize(
    "action",
    [
        {"kind": "cancel", "experiment_id": "other"},
        {"kind": "delete"},
        {"kind": "finish", "metrics": [{"key": "m", "value": "3"}]},
    ],
)
def test_rejects_invalid_actions(action) -> None:
    with pytest.raises(ValidationError):
        CodexVerdict.model_validate({"summary": "verdict", "action": action})


def test_cli_error_blocks_and_resume_rejudges(tmp_path, monkeypatch) -> None:
    judge = _cli(tmp_path, monkeypatch, "raise SystemExit(1)")
    experiments = Mock()
    experiments.get.return_value = Experiment(name="test", id="exp-1")
    experiments.read_artifact.return_value = "report or plan"
    experiments.list_metric_definitions.return_value = []
    service = JudgeInboxService.from_config(
        graph=judge, experiments=experiments, registry_path=tmp_path / "inbox", event_bus=EventBus(), max_concurrent=1
    )

    async def run():
        await service.start()
        await service.handle_events(
            JobEnd(
                {
                    "run_id": "run-1",
                    "thread_id": "thread-1",
                    "response": "private chat",
                    "launch_metadata": {"experiment_id": "exp-1"},
                }
            )
        )
        await asyncio.gather(*service._experiment_tasks.values())
        assert "codex login status" in service.get("run-1").block.message
        verdict = CodexVerdict.model_validate({"summary": "Complete.", "action": {"kind": "finish", "metrics": []}})
        judge.decide = AsyncMock(return_value=verdict)
        service.resume("run-1")
        await asyncio.gather(*service._experiment_tasks.values())
        item = service.get("run-1")
        assert item.consumed_at and item.output == "Complete."
        evidence = judge.decide.await_args.args[0]
        assert "private chat" not in json.dumps(evidence)
        assert evidence["user_requested_retry"] and evidence["report"] == "report or plan"
        judge.operations.finish_experiment.assert_awaited_once_with("exp-1", {})
        await service.close()

    asyncio.run(run())


def test_recovery_applies_saved_verdict_without_calling_cli(tmp_path, monkeypatch) -> None:
    judge = _cli(tmp_path, monkeypatch, "raise SystemExit(99)")
    experiments = Mock()
    experiments.get.return_value = Experiment(name="test", id="exp-1")
    service = JudgeInboxService.from_config(
        graph=judge, experiments=experiments, registry_path=tmp_path / "inbox", event_bus=EventBus(), max_concurrent=1
    )
    item = JudgeInboxItem.model_validate(
        {
            "event_id": "run-1",
            "experiment_id": "exp-1",
            "sequence": 1,
            "payload": {},
            "codex_verdict": {"summary": "Stop.", "action": {"kind": "cancel"}},
        }
    )
    service._registry.save(item)

    async def run():
        await service.start()
        await asyncio.gather(*service._experiment_tasks.values())
        assert service.get("run-1").consumed_at
        judge.operations.cancel_experiment.assert_awaited_once_with("exp-1")
        await service.close()

    asyncio.run(run())
