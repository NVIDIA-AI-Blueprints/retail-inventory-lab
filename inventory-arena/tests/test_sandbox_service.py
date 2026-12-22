# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests of the sandbox service, with fake ``openshell`` and ``docker`` executables.

The fakes keep their state in files: ``openshell`` records each call and knows the
sandboxes it created, and its ``sandbox exec`` runs the command locally, so the
subagent service, runner, and backends run unchanged around a real ACP process.
Nothing here contacts a gateway or Docker.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import stat
import sys
from pathlib import Path
from typing import Any, Literal

import pytest
import yaml

from inventory_arena.config import (
    DEFAULT_SANDBOX_IMAGE,
    ACPSubagentConfig,
    APIConfig,
    CodexSubagentConfig,
    SandboxConfig,
)
from inventory_arena.services.experiments.models import STAGES, ExperimentStatus
from inventory_arena.services.registry import Registry
from inventory_arena.services.sandbox import service as service_module
from inventory_arena.services.sandbox.errors import SandboxRefusedError
from inventory_arena.services.sandbox.models import SandboxCreateSpec, SandboxedAgent
from inventory_arena.services.sandbox.openshell import sandbox_name
from inventory_arena.services.sandbox.policy import MODEL_HOSTS
from inventory_arena.services.sandbox.service import SandboxService
from inventory_arena.services.subagents import SubagentService
from inventory_arena.services.subagents.backends import ACPSubagentBackend, build_subagent_backends
from inventory_arena.services.subagents.models import SessionOptions, SubagentJob, SubagentJobStatus

# Both fakes serialize their calls with a lock, since Arena creates the agents' sandboxes concurrently.
_FAKE_OPENSHELL = r"""#!PYTHON
import fcntl, json, os, sys
state = os.environ["OPENSHELL_FAKE_STATE"]
lock = open(os.path.join(state, "lock"), "w")
fcntl.flock(lock, fcntl.LOCK_EX)
args = sys.argv[1:]
with open(os.path.join(state, "openshell.log"), "a") as log:
    log.write(json.dumps(args) + "\n")
if args[:1] == ["-g"]:
    args = args[2:]
store = os.path.join(state, "sandboxes.json")
sandboxes = json.load(open(store)) if os.path.exists(store) else {}
def save():
    json.dump(sandboxes, open(store, "w"))
def flag(name):
    return os.path.exists(os.path.join(state, name))
command = args[:2]
if command == ["sandbox", "create"]:
    if flag("create-fails"):
        sys.exit(1)
    name = args[args.index("--name") + 1]
    labels = dict(value.split("=", 1) for key, value in zip(args, args[1:]) if key == "--label")
    phase = open(os.path.join(state, "phase")).read().strip() if flag("phase") else "Ready"
    sandboxes[name] = {"name": name, "phase": phase, "labels": labels}
    save()
    if flag("create-fails-after-create"):
        sys.exit(1)
    print("{}")
elif command == ["sandbox", "get"]:
    if flag("get-fails"):
        sys.exit(1)
    name = args[2]
    if name not in sandboxes:
        print('Error:   x code: NotFound, message: "sandbox not found"', file=sys.stderr)
        sys.exit(1)
    print(json.dumps(sandboxes[name]))
    if flag("ready-after-get") and sandboxes[name]["phase"] == "Provisioning":
        sandboxes[name]["phase"] = "Ready"
        save()
elif command == ["sandbox", "delete"]:
    sandboxes.pop(args[2], None)
    save()
elif command == ["sandbox", "exec"]:
    # The sandbox's home is the subagent's home directory on the host.
    subagent = sandboxes[args[args.index("-n") + 1]]["labels"]["arena-subagent"]
    home = os.path.join(os.environ["OPENSHELL_FAKE_HOMES"], subagent)
    adapter = [part.replace("/sandbox/.arena-home", home) for part in args[args.index("--") + 1:]]
    lock.close()
    os.execvp(adapter[0], adapter)
else:
    sys.exit(2)
"""

_FAKE_DOCKER = r"""#!PYTHON
import fcntl, json, os, sys
state = os.environ["OPENSHELL_FAKE_STATE"]
lock = open(os.path.join(state, "lock"), "w")
fcntl.flock(lock, fcntl.LOCK_EX)
args = sys.argv[1:]
with open(os.path.join(state, "docker.log"), "a") as log:
    log.write(json.dumps(args) + "\n")
store = os.path.join(state, "volumes.json")
volumes = json.load(open(store)) if os.path.exists(store) else {}
if args[:2] == ["volume", "inspect"]:
    if args[2] not in volumes:
        sys.exit(1)
    print(json.dumps([volumes[args[2]]]))
elif args[:2] == ["volume", "create"]:
    options = dict(value.split("=", 1) for key, value in zip(args, args[1:]) if key == "--opt")
    labels = dict(value.split("=", 1) for key, value in zip(args, args[1:]) if key == "--label")
    volumes[args[-1]] = {"Name": args[-1], "Driver": "local", "Options": options, "Labels": labels}
    json.dump(volumes, open(store, "w"))
    print(args[-1])
else:
    sys.exit(2)
"""

# An NDJSON ACP agent that creates, loads, and completes sessions.
_AGENT = r"""
import json, os, sys
for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message or "method" not in message:
        continue
    params = message.get("params") or {}
    result = {}
    if message["method"] == "initialize":
        if "OPENSHELL_FAKE_STATE" in os.environ:  # Only the fake openshell passes it on.
            with open(os.path.join(os.environ["OPENSHELL_FAKE_STATE"], "seen-env"), "w") as seen:
                json.dump({key: os.environ.get(key) for key in ("OPENAI_API_KEY", "UNLISTED_SECRET")}, seen)
        result = {"protocolVersion": 1, "agentCapabilities": {"loadSession": True, "mcpCapabilities": {"http": True}}}
    elif message["method"] == "session/new":
        result = {"sessionId": "session-1"}
    elif message["method"] == "session/prompt":
        if os.path.exists(os.path.join(os.environ.get("OPENSHELL_FAKE_STATE", ""), "slow-prompt")):
            # Wait for the client to cancel the turn, as a long turn would.
            for other in sys.stdin:
                if json.loads(other).get("method") == "session/cancel":
                    break
            result = {"stopReason": "cancelled"}
        else:
            result = {"stopReason": "end_turn"}
    print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}), flush=True)
"""

# Where Arena keeps a project's isolated session directories, below the test's agent root.
_SESSIONS = Path("agent-root/projects/p/sessions")
_INPUTS: dict[str, Any] = {
    "messages": [], "experiment_id": "experiment-1", "run_dir": Path("runs/a"), "src_dir": Path("src/a"),
}
_JUDGE_SESSION = SessionOptions(read_only=True, isolated=True, arena_mcp="judge")


@pytest.fixture
def fakes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Put fake openshell and docker executables first on PATH and return their state directory."""
    bin_dir = tmp_path / "bin"
    state = tmp_path / "fake-state"
    bin_dir.mkdir()
    state.mkdir()
    for name, script in (("openshell", _FAKE_OPENSHELL), ("docker", _FAKE_DOCKER)):
        path = bin_dir / name
        path.write_text(script.replace("#!PYTHON", f"#!{sys.executable}"), encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("OPENSHELL_FAKE_STATE", str(state))
    monkeypatch.setenv("OPENSHELL_FAKE_HOMES", str(tmp_path / "agent-root" / "projects" / "p" / "homes"))
    monkeypatch.setattr(service_module, "POLL_SECONDS", 0.01)
    return state


def _calls(state: Path, tool: str, *command: str) -> list[list[str]]:
    log = state / f"{tool}.log"
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return [call for call in calls if call[: len(command)] == list(command)]


def _sandboxes(
    tmp_path: Path, *, enable: bool | Literal["auto"] = "auto", providers: tuple[str, ...] = ("arena-model",),
    developer_env: tuple[str, ...] = (), api_host: str = "127.0.0.1", image: str | None = None,
    hosts: tuple[str, ...] = (), developer_hosts: tuple[str, ...] = (),
) -> SandboxService:
    project = tmp_path / "project"
    (project / "evaluation" / "secrets").mkdir(parents=True, exist_ok=True)
    (project / "evaluation" / "secrets" / "protocol.yaml").write_text("episode_seeds: [9]\n")
    for directory in ("src", "configs", "runs"):
        (project / directory).mkdir(exist_ok=True)
    (project / ".git").mkdir(exist_ok=True)
    (project / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (project / "README.md").write_text("public project file\n")
    return SandboxService(
        settings=SandboxConfig(
            enable=enable, image=image or DEFAULT_SANDBOX_IMAGE, providers=list(providers), gpus="none",
            hosts=list(hosts),
        ),
        agents={
            "developer": SandboxedAgent(type="acp", env=developer_env, model_hosts=developer_hosts, writes=True),
            "judge": SandboxedAgent(
                type="codex", arena_mcp="judge", session_root=tmp_path / _SESSIONS / "judge",
            ),
        },
        project_root=project,
        state_dir=tmp_path / "agent-root" / "projects" / "p",
        api_host=api_host,
    )


def test_explicit_gpu_failure_refuses_agents_before_sandbox_creation(tmp_path: Path, fakes: Path) -> None:
    """An unsatisfied explicit GPU request cannot silently run the agent on the host."""
    project = tmp_path / "project"
    project.mkdir()
    sandboxes = SandboxService(
        settings=SandboxConfig(enable="auto", gpus=1),
        agents={"developer": SandboxedAgent(type="acp")},
        project_root=project,
        state_dir=tmp_path / "state",
        device_dir=tmp_path,
    )
    asyncio.run(sandboxes.start_all())
    agents = sandboxes.summary()["agents"]
    assert agents == [{
        "name": "developer", "state": "refused",
        "reason": "no NVIDIA GPU devices were found; See the OpenShell sandbox documentation for GPU and CDI setup.",
    }]
    assert not _calls(fakes, "openshell", "sandbox", "create")


def _subagents(tmp_path: Path, sandboxes: SandboxService) -> SubagentService:
    """Build a subagent service whose backends start processes through the sandboxes' executors."""
    agent = tmp_path / "agent.py"
    agent.write_text(_AGENT, encoding="utf-8")
    config = ACPSubagentConfig(type="acp", command=sys.executable, args=[str(agent)], env=["OPENAI_API_KEY"])
    return SubagentService(
        backends=build_subagent_backends(
            {"developer": config, "judge": config}, {"developer": "Developer", "judge": "Judge"},
            sandboxes.executors(),
        ),
        registry=Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda job: job.run_id),
        session_root=tmp_path / _SESSIONS,
        workspace_root=tmp_path / "project",
        arena_mcp_urls={"judge": sandboxes.mcp_url("judge") or "http://127.0.0.1:1/mcp-judge/"},
    )


async def _run(service: SubagentService, subagent: str = "developer", **values: Any) -> SubagentJob:
    run_id = service.dispatch(subagent, **_INPUTS, **values).run_id
    async with asyncio.timeout(20):
        while (job := service.get_job(run_id)).finished_at is None:
            await asyncio.sleep(0.01)
    return job


def _states(sandboxes: SandboxService) -> dict[str, tuple[str, str | None]]:
    return {row["name"]: (row["state"], row["reason"]) for row in sandboxes.summary()["agents"]}  # type: ignore[attr-defined]


def test_startup_creates_each_sandbox_and_every_run_starts_its_own_adapter_there(fakes: Path, tmp_path: Path) -> None:
    """Each agent's sandbox is ready before its backend is built; each developer run is one exec; shutdown deletes."""

    async def scenario() -> tuple[list[SubagentJob], dict[str, Any]]:
        sandboxes = _sandboxes(tmp_path)
        # The developer may change the project's dependencies; uv.lock does not exist yet, so it is not mounted.
        (tmp_path / "project" / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
        (tmp_path / "project" / ".venv").mkdir()
        await sandboxes.start()
        service = _subagents(tmp_path, sandboxes)
        backends = dict(service._backends)
        await service.start()
        jobs = [await _run(service), await _run(service)]
        await service.stop_all()
        await sandboxes.close()
        return jobs, backends

    jobs, backends = asyncio.run(scenario())

    assert [job.status for job in jobs] == [SubagentJobStatus.DONE, SubagentJobStatus.DONE]
    assert isinstance(backends["developer"], ACPSubagentBackend)
    project = str(tmp_path / "project")
    developer = sandbox_name(service_module.project_digest(Path(project)), "developer")
    creates = {call[call.index("--name") + 1]: call for call in _calls(fakes, "openshell", "sandbox", "create")}
    assert set(creates) == {developer, sandbox_name(service_module.project_digest(Path(project)), "judge")}
    create = creates[developer]
    # Without sandbox.image, the sandboxes run OpenShell's community base image, which OpenShell pulls itself.
    assert create[create.index("--from") + 1] == DEFAULT_SANDBOX_IMAGE
    assert create[-3:] == ["--", "sleep", "infinity"]
    assert not _calls(fakes, "docker", "pull")
    driver = json.loads(create[create.index("--driver-config-json") + 1])
    assert {(mount["target"], mount["type"], mount["read_only"]) for mount in driver["docker"]["mounts"]} == {
        (f"{project}/README.md", "bind", True),
        (f"{project}/src", "bind", False),
        (f"{project}/configs", "bind", False),
        (f"{project}/runs", "bind", False),
        (f"{project}/pyproject.toml", "bind", False),
        (f"{project}/.venv", "bind", False),
        ("/sandbox/.arena-home", "volume", False),
    }
    execs = _calls(fakes, "openshell", "sandbox", "exec")
    assert [call[call.index("-n") + 1] for call in execs] == [developer, developer], "one adapter per run"
    assert execs[0][execs[0].index("--workdir") + 1] == project
    env = {execs[0][index + 1] for index, value in enumerate(execs[0]) if value == "--env"}
    assert {
        "HOME=/sandbox/.arena-home", "TMPDIR=/tmp", "SQLITE_TMPDIR=/tmp",
        "NPM_CONFIG_PREFIX=/sandbox/.arena-home/.local",
    } <= env
    assert not any(entry.startswith(("PATH=", "AGENT_ROOT=")) for entry in env)
    assert ["sandbox", "delete", developer] in _calls(fakes, "openshell", "sandbox", "delete")
    # The agents' sandboxes are created concurrently, so their volumes are found by name.
    volume = next(call for call in _calls(fakes, "docker", "volume", "create") if call[-1].endswith("-developer"))
    assert f"device={tmp_path}/agent-root/projects/p/homes/developer" in volume
    assert (tmp_path / "agent-root/projects/p/homes/developer/.arena-volume").is_file()
    policy = yaml.safe_load((tmp_path / "agent-root/projects/p/sandbox-policies/developer.yaml").read_text())
    assert policy["process"] == {"run_as_user": str(os.getuid()), "run_as_group": str(os.getgid())}
    # A custom acp agent has no known model service; providers add theirs.
    assert set(policy["network_policies"]) == {"package_registries"}
    assert f"{project}/src" in policy["filesystem_policy"]["read_write"]
    assert f"{project}/README.md" in policy["filesystem_policy"]["read_only"]
    assert f"{project}/evaluation/secrets" not in policy["filesystem_policy"]["read_only"]
    assert f"{project}/.git" not in policy["filesystem_policy"]["read_only"]


def test_the_judge_sandbox_is_read_only_reaches_only_its_endpoint_and_stops_its_adapter(
    fakes: Path, tmp_path: Path,
) -> None:
    """The judge mounts the project read-only and its session directory, and an isolated run's adapter stops."""

    async def scenario() -> tuple[SubagentJob, dict[str, Any], str | None]:
        sandboxes = _sandboxes(tmp_path)
        await sandboxes.start()
        service = _subagents(tmp_path, sandboxes)
        await service.start()
        launch = {"arena_mcp_server": "arena_judge_0123abcd"}
        job = await _run(service, "judge", launch_metadata=launch, session=_JUDGE_SESSION)
        backend = service._backends["judge"]
        assert isinstance(backend, ACPSubagentBackend)
        sessions = dict(backend._adapters)
        await service.stop_all()
        url = sandboxes.mcp_url("judge")
        await sandboxes.close()
        return job, sessions, url

    job, sessions, url = asyncio.run(scenario())

    assert job.status is SubagentJobStatus.DONE
    assert sessions == {}, "the released session's adapter has stopped"
    assert url == "http://host.openshell.internal:57341/mcp-judge/"
    judge = sandbox_name(service_module.project_digest(tmp_path / "project"), "judge")
    create = next(call for call in _calls(fakes, "openshell", "sandbox", "create") if judge in call)
    driver = json.loads(create[create.index("--driver-config-json") + 1])
    sessions_root = str(tmp_path / _SESSIONS / "judge")
    assert {(mount["target"], mount["read_only"]) for mount in driver["docker"]["mounts"]} == {
        (str(tmp_path / "project" / "README.md"), True),
        (str(tmp_path / "project" / "src"), True),
        (str(tmp_path / "project" / "configs"), True),
        (str(tmp_path / "project" / "runs"), True),
        (sessions_root, False), ("/sandbox/.arena-home", False),
    }
    assert not any("evaluation/secrets" in mount["target"] for mount in driver["docker"]["mounts"])
    assert not any(mount["target"].endswith("/.git") for mount in driver["docker"]["mounts"])
    policy = yaml.safe_load((tmp_path / "agent-root/projects/p/sandbox-policies/judge.yaml").read_text())
    endpoint = policy["network_policies"]["arena_judge_endpoint"]["endpoints"][0]
    assert (endpoint["host"], endpoint["port"]) == ("host.openshell.internal", 57341)
    assert {rule["allow"]["path"] for rule in endpoint["rules"]} == {"/mcp-judge/"}
    assert policy["network_policies"]["model_service"]["endpoints"][0]["host"] == "api.openai.com"
    execs = _calls(fakes, "openshell", "sandbox", "exec")
    assert [call[call.index("-n") + 1] for call in execs] == [judge]


def test_auto_runs_an_agent_on_the_host_when_its_sandbox_cannot_be_created(
    fakes: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """Under auto, a failed create leaves the agent on the host with the shared backend, a warning, and a reason."""
    (fakes / "create-fails-after-create").touch()

    async def scenario() -> tuple[SubagentJob, dict[str, Any], SandboxService]:
        sandboxes = _sandboxes(tmp_path)
        await sandboxes.start()
        service = _subagents(tmp_path, sandboxes)
        await service.start()
        job = await _run(service)
        backends = dict(service._backends)
        await service.stop_all()
        await sandboxes.close()
        return job, backends, sandboxes

    with caplog.at_level(logging.WARNING):
        job, backends, sandboxes = asyncio.run(scenario())

    assert job.status is SubagentJobStatus.DONE
    assert isinstance(backends["developer"], ACPSubagentBackend) and backends["developer"].executor is None
    assert sandboxes.executors() == {} and sandboxes.mcp_url("judge") is None
    assert _states(sandboxes)["developer"] == ("host", "openshell sandbox create exited with status 1")
    assert "The developer agent runs on the host without a sandbox" in caplog.text
    assert not _calls(fakes, "openshell", "sandbox", "exec")
    deleted = [call[2] for call in _calls(fakes, "openshell", "sandbox", "delete")]
    assert sandbox_name(service_module.project_digest(tmp_path / "project"), "developer") in deleted


def test_true_refuses_every_run_when_the_sandbox_cannot_be_created(fakes: Path, tmp_path: Path) -> None:
    """Under true, the run fails, and its first line names the sandbox and how to run on the host."""
    (fakes / "create-fails").touch()

    async def scenario() -> tuple[SubagentJob, SandboxService]:
        sandboxes = _sandboxes(tmp_path, enable=True)
        await sandboxes.start()
        service = _subagents(tmp_path, sandboxes)
        await service.start()
        job = await _run(service)
        await service.stop_all()
        await sandboxes.close()
        return job, sandboxes

    job, sandboxes = asyncio.run(scenario())

    assert job.status is SubagentJobStatus.FAIL
    first_line = (job.response or "").splitlines()[0]
    assert first_line.startswith("The developer session could not start: OpenShell sandbox unavailable (openshell")
    assert "Set sandbox.enable to auto or false" in first_line
    assert _states(sandboxes)["developer"][0] == "refused"


def test_without_the_cli_auto_stays_on_the_host_quietly_and_true_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """Without openshell on PATH, auto logs one INFO line and creates nothing; true refuses each agent."""
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))

    with caplog.at_level(logging.INFO, logger=service_module.__name__):
        auto = _sandboxes(tmp_path)
        asyncio.run(auto.start())
    assert caplog.text.count("OpenShell is not installed") == 1 and "WARNING" not in caplog.text
    assert auto.executors() == {}
    assert set(_states(auto).values()) == {("host", None)}

    strict = _sandboxes(tmp_path, enable=True)
    asyncio.run(strict.start())
    assert set(_states(strict).values()) == {("refused", "the openshell CLI is not on PATH")}
    assert set(strict.executors()) == {"developer", "judge"}


def test_disabled_sandboxes_never_look_for_the_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """false keeps every agent on the host without running anything."""

    def fail(*_args: object) -> None:
        raise AssertionError("sandbox.enable: false must not look for the CLI")

    monkeypatch.setattr(service_module.shutil, "which", fail)
    sandboxes = _sandboxes(tmp_path, enable=False)
    asyncio.run(sandboxes.start())
    assert sandboxes.executors() == {} and sandboxes.mcp_url("judge") is None


def test_a_leftover_sandbox_is_replaced_and_a_foreign_one_is_never_touched(fakes: Path, tmp_path: Path) -> None:
    """A sandbox with this project's labels is deleted before a new one is made; one without them is refused."""
    project = service_module.project_digest(tmp_path / "project")
    developer, judge = sandbox_name(project, "developer"), sandbox_name(project, "judge")
    labels = {"arena-managed": "true", "arena-project": project}
    (fakes / "sandboxes.json").write_text(json.dumps({
        developer: {"name": developer, "phase": "Ready", "labels": labels},
        judge: {"name": judge, "phase": "Ready", "labels": {}},
    }))

    sandboxes = _sandboxes(tmp_path)
    asyncio.run(sandboxes.start())

    lifecycle = [call[:3] for call in _calls(fakes, "openshell", "sandbox") if call[1] in {"create", "delete"}]
    assert lifecycle == [["sandbox", "delete", developer], ["sandbox", "create", "--name"]]
    states = _states(sandboxes)
    assert states["developer"] == ("sandbox", None)
    assert states["judge"] == ("host", f"a sandbox named {judge} exists without this project's labels")


@pytest.mark.parametrize(("phase", "state"), [("Provisioning", "sandbox"), ("Error", "host")])
def test_a_starting_sandbox_is_awaited_and_a_failed_one_is_unavailable(
    fakes: Path, tmp_path: Path, phase: str, state: str,
) -> None:
    """Startup waits while a new sandbox is starting, and gives up on one that failed."""
    (fakes / "phase").write_text(phase)
    if phase == "Provisioning":
        (fakes / "ready-after-get").touch()

    sandboxes = _sandboxes(tmp_path)
    asyncio.run(sandboxes.start())
    assert _states(sandboxes)["developer"][0] == state
    if phase == "Provisioning":
        assert len(_calls(fakes, "openshell", "sandbox", "get")) >= 2


def _set_phase(state: Path, name: str, phase: str) -> None:
    store = state / "sandboxes.json"
    sandboxes = json.loads(store.read_text())
    sandboxes[name]["phase"] = phase
    store.write_text(json.dumps(sandboxes))


@pytest.mark.parametrize("enable", [True, "auto"])
def test_live_failure_and_retry_share_recovery_without_host_fallback(
    fakes: Path, tmp_path: Path, enable: bool | Literal["auto"],
) -> None:
    sandboxes = _sandboxes(tmp_path, enable=enable)
    developer = sandbox_name(service_module.project_digest(tmp_path / "project"), "developer")

    async def scenario() -> None:
        await sandboxes.start()
        try:
            assert (await sandboxes.status())["ready"] is True
            _set_phase(fakes, developer, "Error")
            status = await sandboxes.status()
            assert status["ready"] is False
            developer_status, judge_status = status["agents"]  # type: ignore[misc]
            assert developer_status["state"] == "sandbox" and developer_status["ready"] is False
            assert "phase: Error" in developer_status["reason"]
            assert judge_status["ready"] is True
            assert len(_calls(fakes, "openshell", "sandbox", "create")) == 2

            home_file = sandboxes._home("developer") / "session-state"
            home_file.write_text("existing session")
            failure = fakes / "create-fails"
            failure.touch()
            results = await asyncio.gather(
                *(sandboxes.ensure_ready("developer") for _ in range(5)), return_exceptions=True,
            )
            for result in results:
                assert isinstance(result, SandboxRefusedError)
                assert "phase: Error" in str(result) and "recovery failed" in str(result)
                assert "retry the stage" in str(result)
            assert len(_calls(fakes, "openshell", "sandbox", "create")) == 3
            assert not _calls(fakes, "openshell", "sandbox", "exec")
            developer_status, _ = (await sandboxes.status())["agents"]  # type: ignore[misc]
            assert "recovery failed" in developer_status["reason"]
            assert "developer" in sandboxes.executors()

            failure.unlink()
            await asyncio.gather(*(sandboxes.ensure_ready("developer") for _ in range(5)))
            assert (await sandboxes.status())["ready"] is True
            assert len(_calls(fakes, "openshell", "sandbox", "create")) == 4
            assert [call[2] for call in _calls(fakes, "openshell", "sandbox", "delete")] == [developer]
            assert home_file.read_text() == "existing session"

            service = _subagents(tmp_path, sandboxes)
            try:
                assert (await _run(service)).status == SubagentJobStatus.DONE
            finally:
                await service.stop_all()
        finally:
            await sandboxes.close()

    asyncio.run(scenario())


def test_gateway_failure_and_transitional_phase_do_not_trigger_replacement(fakes: Path, tmp_path: Path) -> None:
    sandboxes = _sandboxes(tmp_path, enable=True)
    developer = sandbox_name(service_module.project_digest(tmp_path / "project"), "developer")

    async def scenario() -> None:
        await sandboxes.start()
        try:
            failure = fakes / "get-fails"
            failure.touch()
            with pytest.raises(SandboxRefusedError, match="sandbox get exited with status 1"):
                await sandboxes.ensure_ready("developer")
            service = _subagents(tmp_path, sandboxes)
            try:
                job = await _run(service)
                assert job.status == SubagentJobStatus.FAIL
                assert "sandbox get exited with status 1" in (job.response or "")
                assert not _calls(fakes, "openshell", "sandbox", "exec")
            finally:
                await service.stop_all()
            failure.unlink()
            _set_phase(fakes, developer, "Restarting")
            with pytest.raises(SandboxRefusedError, match="phase: Restarting"):
                await sandboxes.ensure_ready("developer")
            assert len(_calls(fakes, "openshell", "sandbox", "create")) == 2
            assert not _calls(fakes, "openshell", "sandbox", "delete")
            _set_phase(fakes, developer, "Ready")
            await sandboxes.ensure_ready("developer")
        finally:
            await sandboxes.close()

    asyncio.run(scenario())


def test_slow_recovery_holds_dispatch_until_the_shared_repair_is_ready(
    fakes: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandboxes = _sandboxes(tmp_path, enable=True)
    developer = sandbox_name(service_module.project_digest(tmp_path / "project"), "developer")

    async def scenario() -> None:
        await sandboxes.start()
        preparing = asyncio.Event()
        resume = asyncio.Event()
        prepare = sandboxes._prepare

        async def delayed_prepare(name: str, agent: SandboxedAgent, sandbox: str) -> SandboxCreateSpec:
            preparing.set()
            await resume.wait()
            return await prepare(name, agent, sandbox)

        monkeypatch.setattr(sandboxes, "_prepare", delayed_prepare)
        try:
            _set_phase(fakes, developer, "Error")
            first = asyncio.create_task(sandboxes.ensure_ready("developer"))
            async with asyncio.timeout(10):
                await preparing.wait()
            monkeypatch.setattr(service_module, "ADMISSION_TIMEOUT_SECONDS", 0)
            with pytest.raises(SandboxRefusedError, match="Arena is recovering the sandbox"):
                await sandboxes.ensure_ready("developer")
            assert (await sandboxes.status())["ready"] is False
            assert len(_calls(fakes, "openshell", "sandbox", "create")) == 2
            resume.set()
            await first
            assert len(_calls(fakes, "openshell", "sandbox", "create")) == 3
        finally:
            await sandboxes.close()

    asyncio.run(scenario())


def test_running_as_root_is_refused_before_anything_is_created(fakes: Path, tmp_path: Path) -> None:
    """Sandboxed agents never run as root, and a refused sandbox leaves no volume or sandbox behind."""
    sandboxes = _sandboxes(tmp_path, enable=True)
    sandboxes._uid = 0
    asyncio.run(sandboxes.start())
    assert set(_states(sandboxes).values()) == {("refused", "sandbox processes must not run as root")}
    assert not _calls(fakes, "openshell", "sandbox", "create")
    assert not _calls(fakes, "docker", "volume", "create")


def test_an_api_off_loopback_keeps_only_the_judge_on_the_host(tmp_path: Path, fakes: Path) -> None:
    """A sandbox reaches the API only on 127.0.0.1, so the judge needs the API there; the developer does not."""
    sandboxes = _sandboxes(tmp_path, api_host="10.0.0.5")
    asyncio.run(sandboxes.start())
    states = _states(sandboxes)
    assert states["developer"] == ("sandbox", None)
    assert states["judge"] == ("host", "the API does not listen on 127.0.0.1, where a sandbox reaches it")
    assert sandboxes.mcp_url("judge") is None


def test_configured_env_reaches_the_sandbox_through_a_private_file(
    fakes: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """The subagent's env values reach its sandbox through its home, never on a command line; without providers or
    env values, Arena says how to sign the agent in."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-'secret'")
    monkeypatch.setenv("UNLISTED_SECRET", "not-passed")

    async def scenario() -> None:
        sandboxes = _sandboxes(tmp_path, providers=(), developer_env=("OPENAI_API_KEY",))
        await sandboxes.start()
        service = _subagents(tmp_path, sandboxes)
        await service.start()
        await _run(service)
        await service.stop_all()
        await sandboxes.close()

    with caplog.at_level(logging.WARNING):
        asyncio.run(scenario())
    seen = json.loads((fakes / "seen-env").read_text())
    assert seen == {"OPENAI_API_KEY": "sk-test-'secret'", "UNLISTED_SECRET": None}
    env_file = tmp_path / "agent-root/projects/p/homes/developer/.arena/env"
    assert env_file.stat().st_mode & 0o777 == 0o600
    assert "UNLISTED_SECRET" not in env_file.read_text()
    assert all("sk-test" not in " ".join(call) for call in _calls(fakes, "openshell"))
    assert "sk-test" not in caplog.text
    # The developer has its key; the judge has neither providers nor env values, so Arena names its sign-in.
    assert "inventory-arena sandbox login developer" not in caplog.text
    assert "To sign in once, run: inventory-arena sandbox login judge" in caplog.text


def test_login_runs_the_agents_sign_in_on_a_terminal_in_its_sandbox(tmp_path: Path) -> None:
    """Preset agents run their own sign-in; other agents get a shell. The login lands in the home volume."""
    project = tmp_path / "project"
    argv = service_module.login_argv(SandboxConfig(gateway="lab"), project, "developer", "codex")
    developer = sandbox_name(service_module.project_digest(project), "developer")
    assert argv[:7] == ["openshell", "-g", "lab", "sandbox", "exec", "-n", developer]
    assert "--tty" in argv and "--no-tty" not in argv
    assert argv[argv.index("--workdir") + 1] == "/sandbox/.arena-home"
    assert "HOME=/sandbox/.arena-home" in argv
    assert argv[argv.index("--") + 1:] == ["codex", "login", "--device-auth"]
    claude = service_module.login_argv(SandboxConfig(), project, "judge", "claude-code")
    assert claude[claude.index("--") + 1:] == ["claude", "auth", "login"]
    other = service_module.login_argv(SandboxConfig(), project, "developer", "acp")
    assert other[other.index("--") + 1:] == ["bash", "-l"]

def test_stopping_a_sandboxed_run_cancels_its_turn_and_stops_its_adapter(fakes: Path, tmp_path: Path) -> None:
    """stop_run reaches the run's own adapter; the run is cancelled and no adapter is left."""
    (fakes / "slow-prompt").touch()

    async def scenario() -> tuple[SubagentJob, dict[str, Any]]:
        sandboxes = _sandboxes(tmp_path)
        await sandboxes.start()
        service = _subagents(tmp_path, sandboxes)
        await service.start()
        run_id = service.dispatch("developer", **_INPUTS).run_id
        backend = service._backends["developer"]
        assert isinstance(backend, ACPSubagentBackend)
        async with asyncio.timeout(20):
            while not backend._adapters:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.2)
            await service.stop_run(run_id)
            while (job := service.get_job(run_id)).finished_at is None:
                await asyncio.sleep(0.01)
        await service.stop_all()
        await sandboxes.close()
        return job, dict(backend._adapters)

    job, sessions = asyncio.run(scenario())
    assert job.status is SubagentJobStatus.CANCELLED
    assert sessions == {}


def test_a_configured_image_is_used_as_is(fakes: Path, tmp_path: Path) -> None:
    """sandbox.image replaces the community base image in every sandbox."""
    configured = _sandboxes(tmp_path, image="registry.example/agent:1")
    asyncio.run(configured.start())
    creates = _calls(fakes, "openshell", "sandbox", "create")
    assert len(creates) == 2
    assert {create[create.index("--from") + 1] for create in creates} == {"registry.example/agent:1"}


def test_assistant_sandbox_allows_only_the_judge_endpoint(fakes: Path, tmp_path: Path) -> None:
    """A resumable assistant gets the stage's restricted endpoint without an isolated session mount."""
    sandboxes = SandboxService.from_config(
        SandboxConfig(gpus="none"), subagents={"assistant": CodexSubagentConfig()}, api=APIConfig(),
        project_root=tmp_path / "project", state_dir=tmp_path / "state",
        session_options={"assistant": STAGES[ExperimentStatus.SUCCESS].session}, session_root=tmp_path / "sessions",
    )

    async def scenario() -> None:
        await sandboxes.start()
        policy = yaml.safe_load((tmp_path / "state/sandbox-policies/assistant.yaml").read_text())
        network = policy["network_policies"]
        assert "arena_manager_endpoint" not in network
        endpoint = network["arena_judge_endpoint"]["endpoints"][0]
        assert {rule["allow"]["path"] for rule in endpoint["rules"]} == {"/mcp-judge/"}
        assert not (tmp_path / "sessions").exists()
        assert sandboxes.summary()["agents"] == [{"name": "assistant", "state": "sandbox", "reason": None}]
        await sandboxes.close()

    asyncio.run(scenario())


def test_configured_hosts_get_their_own_rule(fakes: Path, tmp_path: Path) -> None:
    """sandbox.hosts reach every sandbox and an agent's model_hosts only its own, beside its preset's hosts."""
    sandboxes = _sandboxes(tmp_path, hosts=("hub.example", "git.example:22::tcp"), developer_hosts=("models.example",))
    asyncio.run(sandboxes.start())

    def policy(name: str) -> dict[str, Any]:
        path = tmp_path / f"agent-root/projects/p/sandbox-policies/{name}.yaml"
        return yaml.safe_load(path.read_text())["network_policies"]

    https = {"port": 443, "protocol": "rest", "access": "read-write", "enforcement": "enforce"}
    shared = [{"host": "hub.example", **https}, {"host": "git.example", "port": 22, "protocol": "tcp"}]
    assert policy("developer")["configured_hosts"]["endpoints"] == [{"host": "models.example", **https}, *shared]
    judge = policy("judge")
    assert judge["configured_hosts"]["endpoints"] == shared
    assert [endpoint["host"] for endpoint in judge["model_service"]["endpoints"] if endpoint["protocol"] == "rest"] == [
        *MODEL_HOSTS["codex"]
    ]


def test_the_env_file_never_follows_a_link_the_agent_planted(tmp_path: Path) -> None:
    """An agent can write its home, but a link there cannot send its secrets elsewhere on the host."""
    home, elsewhere = tmp_path / "home", tmp_path / "elsewhere"
    elsewhere.mkdir()
    service_module._write_env(home, "export KEY=one\n")
    assert (home / ".arena" / "env").read_text() == "export KEY=one\n"
    assert stat.S_IMODE((home / ".arena" / "env").stat().st_mode) == 0o600

    (home / ".arena" / "env").unlink()
    (home / ".arena").rmdir()
    (home / ".arena").symlink_to(elsewhere)
    with pytest.raises(OSError):
        service_module._write_env(home, "export KEY=two\n")
    assert list(elsewhere.iterdir()) == []


def test_sandbox_launch_finds_user_installed_commands(tmp_path: Path) -> None:
    """Commands installed in the sandbox's writable user prefix are available on PATH."""
    home = tmp_path / "home"
    installed = home / ".local/bin/installed-agent"
    installed.parent.mkdir(parents=True)
    installed.write_text("#!/bin/sh\nprintf 'agent-ready'\n")
    installed.chmod(0o755)
    (home / ".arena").mkdir()
    (home / ".arena/env").write_text("")

    async def scenario() -> None:
        process = await asyncio.create_subprocess_exec(
            "sh", "-c", service_module._LOAD_ENV.replace(service_module.AGENT_HOME, str(home)),
            "sh", "installed-agent", env={**os.environ, "HOME": str(home)}, stdout=asyncio.subprocess.PIPE,
        )
        stdout, _ = await process.communicate()
        assert process.returncode == 0
        assert stdout == b"agent-ready"

    asyncio.run(scenario())
