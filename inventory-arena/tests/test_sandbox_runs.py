# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for sandboxed runs: the per-run decision, the sandbox lifecycle, mounts, policy and fallbacks.

The OpenShell CLI is a fake executable placed first on PATH; it records its argv,
keeps its sandboxes in a state directory, and never runs anything real. The
sandboxed agent is ``scripted_acp_agent.py``, started through the real spawn
function with the command substituted. No test uses a network or a fixed port.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml

import inventory_arena.config as inventory_config
import inventory_arena.services.subagents.backends.acp.backend as acp_backend_module
import inventory_arena.services.subagents.backends.acp.process as acp_process_module
import inventory_arena.services.subagents.sandbox.lifecycle as lifecycle
from inventory_arena.config import CodexSubagentConfig, default_judge_config
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import (
    ARENA_TOKEN_HEADER,
    SessionOptions,
    SubagentActivityKind,
    SubagentJob,
    SubagentJobStatus,
    SubagentService,
    SubagentSessionContext,
    SubagentStatus,
    SubagentTurnResult,
)
from inventory_arena.services.subagents.backends.protocol import SubagentActivitySink
from inventory_arena.services.subagents.sandbox import ArenaListener, SandboxSettings
from inventory_arena.services.subagents.sandbox.openshell import sandbox_name


def _free_port() -> int:
    """Return a loopback port that is free now; nothing stays bound and no test connects to it."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


SCRIPT = Path(__file__).with_name("scripted_acp_agent.py")
PROJECT = "0123456789abcdef"
HOST_JUDGE_URL = f"http://127.0.0.1:{_free_port()}/mcp-judge/"
LISTENER_PORT = _free_port()
LISTENER = ArenaListener(host="172.17.0.1", port=LISTENER_PORT)
JUDGE_SESSION = SessionOptions(read_only=True, isolated=True, arena_mcp="judge")
CODEX_HOME = "/arena/state/codex"
REFUSAL_HINT = "Set openshell to auto or false to run this agent on the host."
_FALLBACK_NOTICE = "Ran on the host: OpenShell sandbox unavailable (sandbox-start-failed)."
TERMINAL = {SubagentJobStatus.DONE, SubagentJobStatus.FAIL, SubagentJobStatus.CANCELLED}

_FAKE_OPENSHELL = '''#!__PYTHON__
import json
import os
import shutil
import sys
from pathlib import Path

state = Path(os.environ["FAKE_OPENSHELL_STATE"])
mode = os.environ.get("FAKE_OPENSHELL_MODE", "ok")
argv = sys.argv[1:]
with (state / "calls.jsonl").open("a", encoding="utf-8") as log:
    log.write(json.dumps(argv) + "\\n")
if argv[:1] != ["sandbox"]:
    sys.exit(97)
action = argv[1]
NOT_FOUND = 'Error:  x sandbox lookup failed\\n  message: "sandbox not found"\\n'


def flag(name):
    return argv[argv.index(name) + 1]


if action == "create":
    if mode == "create-fail":
        print("create rejected", file=sys.stderr)
        sys.exit(1)
    name = flag("--name")
    shutil.copyfile(flag("--policy"), state / f"policy-{name}.yaml")
    labels = {}
    for index, token in enumerate(argv):
        if token == "--label":
            key, _, value = argv[index + 1].partition("=")
            labels[key] = value
    phase = "Provisioning" if mode == "never-ready" else "Ready"
    (state / f"{name}.json").write_text(json.dumps({"present": True, "phase": phase}))
    print(json.dumps({"name": name, "id": f"id-{name}", "phase": phase, "labels": labels}))
    sys.exit(0)
if action in ("get", "delete"):
    name = argv[2]
    record = state / f"{name}.json"
    data = json.loads(record.read_text()) if record.exists() else {"present": False, "phase": ""}
    if action == "get":
        if not data["present"]:
            print(NOT_FOUND, file=sys.stderr)
            sys.exit(1)
        print(json.dumps({"name": name, "id": f"id-{name}", "phase": data["phase"], "labels": {}}))
        sys.exit(0)
    if mode == "delete-fail":
        print("delete refused", file=sys.stderr)
        sys.exit(1)
    if data["present"] and mode != "delete-stuck":
        record.write_text(json.dumps({"present": False, "phase": "Deleted"}))
    sys.exit(0)
sys.exit(97)
'''


@dataclass
class FakeOpenShell:
    """Control and inspect the fake CLI."""

    state: Path
    monkeypatch: pytest.MonkeyPatch

    def mode(self, value: str) -> None:
        """Choose how the fake answers create, get and delete."""
        self.monkeypatch.setenv("FAKE_OPENSHELL_MODE", value)

    def calls(self, action: str) -> list[list[str]]:
        """Return the argv of every recorded call to one sandbox action."""
        path = self.state / "calls.jsonl"
        if not path.exists():
            return []
        calls = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        return [call for call in calls if call[:2] == ["sandbox", action]]

    def present(self, name: str) -> bool:
        """Return whether the fake still reports the sandbox as present."""
        record = self.state / f"{name}.json"
        return record.exists() and bool(json.loads(record.read_text(encoding="utf-8"))["present"])

    def policy(self, name: str) -> dict[str, Any]:
        """Return the policy document that was submitted with a sandbox's create call."""
        loaded: dict[str, Any] = yaml.safe_load((self.state / f"policy-{name}.yaml").read_text(encoding="utf-8"))
        return loaded

    def driver_mounts(self, create: list[str]) -> list[dict[str, object]]:
        """Return the bind mounts of a create call's driver configuration."""
        driver = json.loads(create[create.index("--driver-config-json") + 1])
        mounts: list[dict[str, object]] = driver["docker"]["mounts"]
        return mounts


class _Launches:
    """Record the local commands the sandboxed backends launch, and optionally fail them."""

    def __init__(self, record: Path) -> None:
        self.record = record
        self.commands: list[tuple[str, tuple[str, ...]]] = []
        self.prompt_mode = "reply"
        self.fail_launch = False


class _HostBackend:
    """A host backend double: it records what the host path does and finishes turns at once."""

    resumable = True

    def __init__(self, name: str, *, type_: str = "acp") -> None:
        self.name = name
        self.type = type_
        self.description = f"{name} on the host"
        self.invoked: list[str] = []
        self.new_contexts: list[SubagentSessionContext | None] = []
        self.released: list[str] = []
        self.closed = 0
        self.activity_sink: SubagentActivitySink | None = None

    def prepare_prompt(self, launch_metadata: dict[str, object]) -> str:
        """Save no prompt, like an agent backend."""
        del launch_metadata
        return ""

    async def new(self, context: SubagentSessionContext | None = None) -> str:
        """Start a host thread."""
        self.new_contexts.append(context)
        return "host-thread"

    async def resume(self, thread_id: str, *, read_only: bool = False) -> str:
        """Resume the thread it was given."""
        del read_only
        return thread_id

    async def release(self, thread_id: str) -> None:
        """Record the release."""
        self.released.append(thread_id)

    async def invoke(self, job: SubagentJob) -> SubagentTurnResult:
        """Finish a host turn."""
        assert job.thread_id is not None
        self.invoked.append(job.run_id)
        return SubagentTurnResult(thread_id=job.thread_id, state="completed", output="host reply")

    async def reconcile(self, job: SubagentJob) -> Any:
        """Unused by these tests."""
        raise AssertionError(job.run_id)

    async def stop(self, thread_id: str) -> None:
        """Accept a stop request."""
        del thread_id

    async def resolve_permission(self, thread_id: str, permission_id: str, option_id: str) -> None:
        """Unused by these tests."""
        raise AssertionError((thread_id, permission_id, option_id))

    async def close(self) -> None:
        """Count closes."""
        self.closed += 1

    def status(self) -> SubagentStatus:
        """Report an idle host backend."""
        return SubagentStatus(name=self.name, type="acp", state="idle")

    def set_workspace_root(self, workspace_root: Path) -> None:
        """Accept the workspace root."""
        del workspace_root

    def set_activity_sink(self, sink: SubagentActivitySink | None) -> None:
        """Keep the activity sink."""
        self.activity_sink = sink


@pytest.fixture(autouse=True)
def no_openshell_on_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Start every test with an empty PATH, so the real /usr/bin/openshell is never reachable."""
    empty = tmp_path / "no-cli"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    return empty


@pytest.fixture
def base(tmp_path: Path) -> Path:
    """Return the test's resolved base directory, outside any checkout."""
    return tmp_path.resolve()


@pytest.fixture
def agent_root(base: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep host session directories under a test-owned AGENT_ROOT."""
    root = base / "agent-root"
    root.mkdir()
    monkeypatch.setattr(inventory_config, "AGENT_ROOT", root)
    return root


@pytest.fixture
def repo(base: Path) -> Path:
    """Return a checkout with one run directory and one source directory for the developer."""
    root = base / "repo"
    (root / "runs" / "a").mkdir(parents=True)
    (root / "src" / "a").mkdir(parents=True)
    return root


@pytest.fixture
def fake_openshell(base: Path, monkeypatch: pytest.MonkeyPatch) -> FakeOpenShell:
    """Put the fake openshell first on PATH and point it at a fresh state directory."""
    bin_dir = base / "fake-bin"
    bin_dir.mkdir()
    script = bin_dir / "openshell"
    script.write_text(_FAKE_OPENSHELL.replace("__PYTHON__", sys.executable), encoding="utf-8")
    script.chmod(0o755)
    state = base / "fake-state"
    state.mkdir()
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_OPENSHELL_STATE", str(state))
    monkeypatch.setenv("FAKE_OPENSHELL_MODE", "ok")
    return FakeOpenShell(state=state, monkeypatch=monkeypatch)


@pytest.fixture
def launches(base: Path, monkeypatch: pytest.MonkeyPatch) -> _Launches:
    """Run every sandboxed adapter as the scripted agent, through the real spawn function."""
    record = base / "agent-record.jsonl"
    recorded = _Launches(record)
    real_spawn = acp_process_module.spawn_isolated_agent_process

    def substitute(client: Any, command: str, *args: str, env: Any = None, cwd: Any = None) -> Any:
        recorded.commands.append((command, tuple(args)))
        if recorded.fail_launch:
            raise FileNotFoundError("openshell")
        merged = {**(env or {}), "SCRIPT_RECORD": str(record), "SCRIPT_PROMPT": recorded.prompt_mode}
        return real_spawn(client, sys.executable, str(SCRIPT), env=merged, cwd=cwd)

    monkeypatch.setattr(acp_backend_module, "spawn_isolated_agent_process", substitute)
    return recorded


@pytest.fixture
def fast_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shrink the sandbox waits so that failure paths finish at once."""
    monkeypatch.setattr(lifecycle, "READY_POLL_SECONDS", 0.01)
    monkeypatch.setattr(lifecycle, "ABSENCE_POLL_SECONDS", 0.01)
    monkeypatch.setattr(lifecycle, "ABSENCE_TIMEOUT_SECONDS", 0.05)


def _sandbox(base: Path, *, gpus: Any = "all", device_dir: Path | None = None) -> SandboxSettings:
    return SandboxSettings(
        image="registry.example.com/arena/agent@sha256:" + "a" * 64,
        providers=("arena-model",),
        gpus=gpus,
        gateway=None,
        project=PROJECT,
        state_root=base / "state",
        agents={"developer": CodexSubagentConfig(), "judge": default_judge_config()},
        listener=LISTENER,
        device_dir=device_dir if device_dir is not None else base / "dev",
    )


def _service(
    base: Path,
    *,
    openshell: Any,
    sandbox: SandboxSettings | None,
    developer: _HostBackend | None = None,
    judge: _HostBackend | None = None,
) -> tuple[SubagentService, _HostBackend, _HostBackend]:
    host_developer = developer or _HostBackend("developer")
    host_judge = judge or _HostBackend("judge")
    service = SubagentService(
        backends={"developer": host_developer, "judge": host_judge},
        registry=Registry(base / "jobs", record_type=SubagentJob, key=lambda job: job.run_id),
        workspace_root=base / "repo",
        arena_mcp_urls={"judge": HOST_JUDGE_URL},
        openshell=openshell,
        sandbox=sandbox,
    )
    return service, host_developer, host_judge


def _dispatch(service: SubagentService, subagent: str, session: SessionOptions | None = None) -> SubagentJob:
    return service.dispatch(
        subagent,
        messages=[],
        experiment_id="exp-1",
        run_dir=Path("runs/a"),
        src_dir=Path("src/a"),
        session=session,
    )


async def _ended(service: SubagentService, run_id: str) -> SubagentJob:
    for _ in range(1500):
        job = service.get_job(run_id)
        if job.status in TERMINAL:
            return job
        await asyncio.sleep(0.01)
    raise AssertionError(f"job did not end: {run_id}")


async def _until(predicate: Callable[[], bool]) -> None:
    for _ in range(1500):
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition was not reached")


def _notices(service: SubagentService, run_id: str) -> list[str]:
    return [entry.message for entry in service.list_job_activity(run_id) if entry.kind is SubagentActivityKind.NOTICE]


def _refusal(reason: str, subagent: str = "developer") -> str:
    return (
        f"The {subagent} session could not start: OpenShell sandbox unavailable ({reason}): {REFUSAL_HINT}"
    )


# Decisions on the host.


def test_host_setting_runs_on_the_host_and_never_touches_openshell(
    base: Path, fake_openshell: FakeOpenShell,
) -> None:
    """With openshell false, a run is a host run: no sandbox, no execution record, no notice."""

    async def scenario() -> None:
        service, host_developer, _ = _service(base, openshell=False, sandbox=_sandbox(base))
        job = _dispatch(service, "developer")
        ended = await _ended(service, job.run_id)

        assert ended.status is SubagentJobStatus.DONE
        assert ended.response == "host reply"
        assert host_developer.invoked == [job.run_id]
        assert "execution" not in ended.launch_metadata
        assert _notices(service, job.run_id) == []
        assert fake_openshell.calls("create") == []
        await service.stop_all()

    asyncio.run(scenario())


def test_auto_without_the_cli_runs_quietly_on_the_host(base: Path, caplog: pytest.LogCaptureFixture) -> None:
    """With auto and no openshell on PATH, the run is a host run with no warning and no notice."""

    async def scenario() -> None:
        service, host_developer, _ = _service(base, openshell="auto", sandbox=_sandbox(base))
        job = _dispatch(service, "developer")
        ended = await _ended(service, job.run_id)

        assert ended.status is SubagentJobStatus.DONE
        assert host_developer.invoked == [job.run_id]
        assert _notices(service, job.run_id) == []
        await service.stop_all()

    with caplog.at_level(logging.WARNING):
        asyncio.run(scenario())
    assert "runs on the host" not in caplog.text


def test_auto_with_an_incomplete_sandbox_falls_back_with_a_warning_and_a_notice(
    base: Path, fake_openshell: FakeOpenShell, caplog: pytest.LogCaptureFixture,
) -> None:
    """Auto runs the job on the host, logs one warning, and records the fallback as a notice in the run's activity."""

    async def scenario() -> None:
        service, host_developer, _ = _service(base, openshell="auto", sandbox=None)
        job = _dispatch(service, "developer")
        ended = await _ended(service, job.run_id)

        assert ended.status is SubagentJobStatus.DONE
        assert host_developer.invoked == [job.run_id]
        notices = service.list_job_activity(job.run_id)
        notice_entries = [entry for entry in notices if entry.kind is SubagentActivityKind.NOTICE]
        assert len(notice_entries) == 1
        assert notice_entries[0].thread_id is None
        assert notice_entries[0].message == _FALLBACK_NOTICE.replace("sandbox-start-failed", "sandbox-incomplete")
        assert "execution" not in ended.launch_metadata
        assert fake_openshell.calls("create") == []
        await service.stop_all()

    with caplog.at_level(logging.WARNING):
        asyncio.run(scenario())
    assert caplog.text.count("runs on the host") == 1


def test_true_without_the_cli_refuses_the_run_with_the_fixed_first_line(base: Path) -> None:
    """With true and no CLI, the run fails with the refusal line and the host backend never runs."""

    async def scenario() -> None:
        service, host_developer, _ = _service(base, openshell=True, sandbox=_sandbox(base))
        job = _dispatch(service, "developer")
        ended = await _ended(service, job.run_id)

        assert ended.status is SubagentJobStatus.FAIL
        assert ended.response is not None
        assert ended.response.splitlines()[0] == _refusal("cli-missing")
        assert host_developer.invoked == []
        await service.stop_all()

    asyncio.run(scenario())


def test_true_with_an_incomplete_sandbox_refuses_the_run(base: Path, fake_openshell: FakeOpenShell) -> None:
    """With true and no sandbox settings, the run is refused rather than run on the host."""

    async def scenario() -> None:
        service, host_developer, _ = _service(base, openshell=True, sandbox=None)
        job = _dispatch(service, "developer")
        ended = await _ended(service, job.run_id)

        assert ended.status is SubagentJobStatus.FAIL
        assert ended.response == _refusal("sandbox-incomplete")
        assert host_developer.invoked == []
        assert _notices(service, job.run_id) == []
        await service.stop_all()

    asyncio.run(scenario())


def test_a_subagent_without_an_acp_backend_stays_on_the_host_quietly(
    base: Path, fake_openshell: FakeOpenShell,
) -> None:
    """The evaluator never runs in a sandbox, so even true neither refuses it nor records a notice."""

    async def scenario() -> None:
        evaluator = _HostBackend("evaluator", type_="process")
        service = SubagentService(
            backends={"evaluator": evaluator},
            registry=Registry(base / "jobs", record_type=SubagentJob, key=lambda job: job.run_id),
            workspace_root=base / "repo",
            openshell=True,
            sandbox=_sandbox(base),
        )
        job = service.dispatch(
            "evaluator", messages=[], experiment_id="exp-1", run_dir=Path("runs/a"), src_dir=Path("src/a"),
        )
        ended = await _ended(service, job.run_id)

        assert ended.status is SubagentJobStatus.DONE
        assert evaluator.invoked == [job.run_id]
        assert _notices(service, job.run_id) == []
        assert fake_openshell.calls("create") == []
        await service.stop_all()

    asyncio.run(scenario())


# Sandboxed runs.


def test_a_sandboxed_developer_run_creates_runs_and_verifies_deletion(
    base: Path, repo: Path, agent_root: Path, fake_openshell: FakeOpenShell, launches: _Launches,
) -> None:
    """A sandboxed developer run starts its agent inside the sandbox, deletes the sandbox, and verifies absence."""

    async def scenario() -> None:
        service, host_developer, _ = _service(base, openshell=True, sandbox=_sandbox(base))
        job = _dispatch(service, "developer")
        ended = await _ended(service, job.run_id)

        name = sandbox_name(PROJECT, job.run_id)
        assert ended.status is SubagentJobStatus.DONE, ended.response
        assert ended.response == "scripted reply"
        assert host_developer.invoked == []
        assert ended.launch_metadata["execution"] == {"mode": "sandbox", "sandbox": name, "cleanup": "verified"}
        assert len(fake_openshell.calls("create")) == 1
        assert len(fake_openshell.calls("delete")) == 1
        assert not fake_openshell.present(name)
        assert not (base / "state" / "scratch" / job.run_id).exists()
        assert not (base / "state" / "policies" / f"{name}.yaml").exists()
        assert (base / "state" / "agent-state" / "developer" / "exp-1").is_dir()
        await service.stop_all()

    asyncio.run(scenario())


def test_the_developer_mount_plan_policy_and_exec_argv_are_exact(
    base: Path, repo: Path, agent_root: Path, fake_openshell: FakeOpenShell, launches: _Launches,
) -> None:
    """The developer mounts only the checkout read-only with its run, source, scratch and state directories writable."""

    async def scenario() -> None:
        service, _, _ = _service(base, openshell=True, sandbox=_sandbox(base))
        job = _dispatch(service, "developer")
        await _ended(service, job.run_id)
        name = sandbox_name(PROJECT, job.run_id)
        scratch = str(base / "state" / "scratch" / job.run_id)
        run_dir, src_dir = repo / "runs" / "a", repo / "src" / "a"
        (create,) = fake_openshell.calls("create")

        assert fake_openshell.driver_mounts(create) == [
            {"type": "bind", "source": str(repo), "target": str(repo), "read_only": True},
            {"type": "bind", "source": str(run_dir), "target": str(run_dir), "read_only": False},
            {"type": "bind", "source": str(src_dir), "target": str(src_dir), "read_only": False},
            {"type": "bind", "source": scratch, "target": scratch, "read_only": False},
            {
                "type": "bind",
                "source": str(base / "state" / "agent-state" / "developer" / "exp-1"),
                "target": CODEX_HOME,
                "read_only": False,
            },
        ]
        policy = fake_openshell.policy(name)
        assert policy["network_policies"] == {}
        assert policy["landlock"] == {"compatibility": "hard_requirement"}
        assert str(repo / "runs" / "a") in policy["filesystem_policy"]["read_write"]
        assert str(repo) in policy["filesystem_policy"]["read_only"]
        assert "--gpu" in create

        (command, args), = launches.commands
        assert command == "openshell"
        assert list(args) == [
            "sandbox", "exec", "-n", name, "--no-tty", "--no-login-shell", "--timeout", "0",
            "--workdir", str(repo),
            "--env", f"CODEX_HOME={CODEX_HOME}",
            "--env", "INITIAL_AGENT_MODE=agent",
            "--env", f"TMPDIR={scratch}",
            "--env", f"SQLITE_TMPDIR={scratch}",
            "--env", f"HOME={scratch}",
            "--", "npx", "-y", "@agentclientprotocol/codex-acp@latest",
        ]
        await service.stop_all()

    asyncio.run(scenario())


def test_the_judge_run_uses_the_listener_url_and_revokes_its_credential(
    base: Path, repo: Path, agent_root: Path, fake_openshell: FakeOpenShell, launches: _Launches,
) -> None:
    """A sandboxed judge reaches its endpoint through the listener, works in scratch, and loses its credential."""

    async def scenario() -> None:
        service, _, host_judge = _service(base, openshell=True, sandbox=_sandbox(base))
        job = _dispatch(service, "judge", JUDGE_SESSION)
        ended = await _ended(service, job.run_id)

        name = sandbox_name(PROJECT, job.run_id)
        scratch = base / "state" / "scratch" / job.run_id
        state = base / "state" / "judge-state" / job.run_id
        assert ended.status is SubagentJobStatus.DONE, ended.response
        assert host_judge.invoked == []
        assert ended.launch_metadata["execution"]["cleanup"] == "verified"

        (create,) = fake_openshell.calls("create")
        assert fake_openshell.driver_mounts(create) == [
            {"type": "bind", "source": str(repo), "target": str(repo), "read_only": True},
            {"type": "bind", "source": str(scratch), "target": str(scratch), "read_only": False},
            {"type": "bind", "source": str(state), "target": CODEX_HOME, "read_only": False},
        ]
        policy = fake_openshell.policy(name)
        endpoint = policy["network_policies"]["arena_mcp"]["endpoints"][0]
        assert (endpoint["host"], endpoint["port"]) == ("172.17.0.1", LISTENER_PORT)
        assert {rule["allow"]["path"] for rule in endpoint["rules"]} == {"/mcp-judge/"}
        assert str(repo / "runs" / "a") not in policy["filesystem_policy"]["read_write"]

        records = [json.loads(line) for line in launches.record.read_text(encoding="utf-8").splitlines()]
        (session,) = [record for record in records if record["event"] == "new_session"]
        assert session["cwd"] == str(scratch)
        (server,) = session["mcp_servers"]
        assert server["url"] == f"http://172.17.0.1:{LISTENER_PORT}/mcp-judge/"
        token = next(header["value"] for header in server["headers"] if header["name"] == ARENA_TOKEN_HEADER)
        assert service.resolve_session_token(token) is None
        assert not scratch.exists()
        assert not state.exists()
        assert not fake_openshell.present(name)
        await service.stop_all()

    asyncio.run(scenario())


def test_gpu_device_nodes_are_writable_only_when_gpus_are_enabled(
    base: Path, repo: Path, agent_root: Path, fake_openshell: FakeOpenShell, launches: _Launches,
) -> None:
    """With GPUs enabled the policy lists the device nodes that exist; with none it lists nothing and adds no flag."""
    device_dir = base / "dev"
    (device_dir / "nvidia-caps").mkdir(parents=True)
    for node in ("nvidiactl", "nvidia0", "nvidia-uvm", "nvidia-uvm-tools", "nvidia-caps/nvidia-cap1"):
        (device_dir / node).write_text("", encoding="utf-8")

    async def scenario() -> None:
        service, _, _ = _service(base, openshell=True, sandbox=_sandbox(base, device_dir=device_dir))
        with_gpus = _dispatch(service, "developer")
        await _ended(service, with_gpus.run_id)
        (create,) = fake_openshell.calls("create")
        gpu_policy = fake_openshell.policy(sandbox_name(PROJECT, with_gpus.run_id))
        nodes = ("nvidia-caps/nvidia-cap1", "nvidia-uvm", "nvidia-uvm-tools", "nvidia0", "nvidiactl")
        devices = [str(device_dir / node) for node in nodes]
        assert all(device in gpu_policy["filesystem_policy"]["read_write"] for device in devices)
        assert "--gpu" in create
        assert "nvidia.com/gpu=all" in create[create.index("--driver-config-json") + 1]

        service_none, _, _ = _service(base, openshell=True, sandbox=_sandbox(base, gpus="none", device_dir=device_dir))
        without = _dispatch(service_none, "developer")
        await _ended(service_none, without.run_id)
        create_none = fake_openshell.calls("create")[1]
        none_policy = fake_openshell.policy(sandbox_name(PROJECT, without.run_id))
        assert not any(device in none_policy["filesystem_policy"]["read_write"] for device in devices)
        assert "--gpu" not in create_none
        await service.stop_all()
        await service_none.stop_all()

    asyncio.run(scenario())


def test_a_run_that_is_cancelled_still_deletes_its_sandbox(
    base: Path, repo: Path, agent_root: Path, fake_openshell: FakeOpenShell, launches: _Launches,
) -> None:
    """Stopping a sandboxed run mid-turn deletes its sandbox, verifies absence, and records the cancellation."""
    launches.prompt_mode = "hang"

    async def scenario() -> None:
        service, _, _ = _service(base, openshell=True, sandbox=_sandbox(base))
        job = _dispatch(service, "developer")
        await _until(lambda: service.get_job(job.run_id).thread_id is not None)

        await service.stop_run(job.run_id)
        ended = service.get_job(job.run_id)

        assert ended.status is SubagentJobStatus.CANCELLED
        assert ended.launch_metadata["execution"]["cleanup"] == "verified"
        assert not fake_openshell.present(sandbox_name(PROJECT, job.run_id))
        await service.stop_all()

    asyncio.run(scenario())


# Failures before the agent starts.


def test_a_create_failure_under_auto_falls_back_and_verifies_the_absent_sandbox(
    base: Path, repo: Path, agent_root: Path, fake_openshell: FakeOpenShell, launches: _Launches, fast_lifecycle: None,
) -> None:
    """A rejected create falls back to the host under auto, with a notice; the teardown still checks absence."""
    fake_openshell.mode("create-fail")

    async def scenario() -> None:
        service, host_developer, _ = _service(base, openshell="auto", sandbox=_sandbox(base))
        job = _dispatch(service, "developer")
        ended = await _ended(service, job.run_id)

        assert ended.status is SubagentJobStatus.DONE
        assert host_developer.invoked == [job.run_id]
        assert _notices(service, job.run_id) == [_FALLBACK_NOTICE]
        assert ended.launch_metadata["execution"]["cleanup"] == "verified"
        assert launches.commands == []
        await service.stop_all()

    asyncio.run(scenario())


def test_a_create_failure_under_true_refuses_the_run(
    base: Path, repo: Path, agent_root: Path, fake_openshell: FakeOpenShell, launches: _Launches, fast_lifecycle: None,
) -> None:
    """The same failure under true refuses the run, with the start-failure reason in its first line."""
    fake_openshell.mode("create-fail")

    async def scenario() -> None:
        service, host_developer, _ = _service(base, openshell=True, sandbox=_sandbox(base))
        job = _dispatch(service, "developer")
        ended = await _ended(service, job.run_id)

        assert ended.status is SubagentJobStatus.FAIL
        assert ended.response is not None
        assert ended.response.splitlines()[0] == _refusal("sandbox-start-failed")
        assert host_developer.invoked == []
        await service.stop_all()

    asyncio.run(scenario())


def test_a_sandbox_that_never_becomes_ready_is_an_environment_failure(
    base: Path, repo: Path, agent_root: Path, fake_openshell: FakeOpenShell, launches: _Launches, fast_lifecycle: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sandbox still provisioning at the readiness deadline falls back under auto and is deleted first."""
    fake_openshell.mode("never-ready")
    monkeypatch.setattr(lifecycle, "READY_TIMEOUT_SECONDS", 0.05)

    async def scenario() -> None:
        service, host_developer, _ = _service(base, openshell="auto", sandbox=_sandbox(base))
        job = _dispatch(service, "developer")
        ended = await _ended(service, job.run_id)

        assert ended.status is SubagentJobStatus.DONE
        assert host_developer.invoked == [job.run_id]
        assert len(fake_openshell.calls("delete")) == 1
        assert not fake_openshell.present(sandbox_name(PROJECT, job.run_id))
        await service.stop_all()

    asyncio.run(scenario())


def test_an_agent_that_cannot_be_launched_is_an_environment_failure(
    base: Path, repo: Path, agent_root: Path, fake_openshell: FakeOpenShell, launches: _Launches, fast_lifecycle: None,
) -> None:
    """If the sandboxed agent cannot even start, the run falls back under auto and the sandbox is gone first."""
    launches.fail_launch = True

    async def scenario() -> None:
        service, host_developer, _ = _service(base, openshell="auto", sandbox=_sandbox(base))
        job = _dispatch(service, "developer")
        ended = await _ended(service, job.run_id)

        assert ended.status is SubagentJobStatus.DONE
        assert host_developer.invoked == [job.run_id]
        assert _notices(service, job.run_id) == [_FALLBACK_NOTICE]
        assert not fake_openshell.present(sandbox_name(PROJECT, job.run_id))
        await service.stop_all()

    asyncio.run(scenario())


def test_run_directories_outside_the_checkout_layout_refuse_in_both_modes(
    base: Path, repo: Path, fake_openshell: FakeOpenShell, launches: _Launches,
) -> None:
    """A run directory outside runs/ is refused under auto and true, and no sandbox is created."""

    async def scenario() -> None:
        for mode in ("auto", True):
            service, host_developer, _ = _service(base, openshell=mode, sandbox=_sandbox(base))
            job = service.dispatch(
                "developer", messages=[], experiment_id="exp-1", run_dir=Path("src/a"), src_dir=Path("src/a"),
            )
            ended = await _ended(service, job.run_id)

            assert ended.status is SubagentJobStatus.FAIL
            assert ended.response == _refusal("run-paths-invalid")
            assert host_developer.invoked == []
            await service.stop_all()
        assert fake_openshell.calls("create") == []

    asyncio.run(scenario())


def test_an_unverified_deletion_fails_the_run_and_never_falls_back(
    base: Path, repo: Path, agent_root: Path, fake_openshell: FakeOpenShell, launches: _Launches, fast_lifecycle: None,
) -> None:
    """A sandbox still present after deletion fails the run, records the unverified cleanup, and never falls back."""
    fake_openshell.mode("delete-stuck")

    async def scenario() -> None:
        service, host_developer, _ = _service(base, openshell="auto", sandbox=_sandbox(base))
        job = _dispatch(service, "developer")
        ended = await _ended(service, job.run_id)

        assert ended.status is SubagentJobStatus.FAIL
        assert ended.response is not None
        assert ended.response.splitlines()[0].startswith(
            "The developer run ended, but OpenShell did not confirm that its sandbox was deleted"
        )
        assert ended.launch_metadata["execution"]["cleanup"] == "unverified"
        assert host_developer.invoked == []
        assert fake_openshell.present(sandbox_name(PROJECT, job.run_id))
        await service.stop_all()

    asyncio.run(scenario())


def test_a_delete_request_that_is_refused_is_judged_by_absence(
    base: Path, repo: Path, agent_root: Path, fake_openshell: FakeOpenShell, launches: _Launches, fast_lifecycle: None,
) -> None:
    """A refused delete request still counts as verified when the gateway no longer reports the sandbox."""
    fake_openshell.mode("delete-fail")

    async def scenario() -> None:
        service, _, _ = _service(base, openshell=True, sandbox=_sandbox(base))
        job = _dispatch(service, "developer")
        ended = await _ended(service, job.run_id)

        assert ended.status is SubagentJobStatus.FAIL
        assert ended.launch_metadata["execution"]["cleanup"] == "unverified"
        await service.stop_all()

    asyncio.run(scenario())
