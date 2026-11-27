# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the OpenShell CLI wrapper: argv builders, parsing, typed errors and timeouts.

The real openshell binary is never run. The end-to-end test puts a fake
executable as the only entry on PATH.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Awaitable, Mapping, Sequence
from pathlib import Path
from typing import TypeVar

import pytest

from inventory_arena.services.subagents.sandbox import openshell
from inventory_arena.services.subagents.sandbox.gpus import gpu_flags
from inventory_arena.services.subagents.sandbox.mounts import Mount
from inventory_arena.services.subagents.sandbox.openshell import (
    CliFailed,
    CliNotFound,
    CliParseError,
    CliTimeout,
    CommandResult,
    OpenShellCli,
    SandboxCreateSpec,
    SandboxInfo,
    run_command,
    sandbox_labels,
    sandbox_name,
)

PROJECT = "0123456789abcdef"
RUN_ID = "subagent-run-7f3a9c"
NAME = sandbox_name(PROJECT, RUN_ID)
POLICY = Path("/agent/sandboxes/.policy/policy.yaml")
MOUNTS = (
    Mount(Path("/ws"), Path("/ws"), read_only=True),
    Mount(Path("/ws/runs/exp-1"), Path("/ws/runs/exp-1"), read_only=False),
    Mount(Path("/agent/state/home"), Path("/arena/state/codex"), read_only=False),
)
NOT_FOUND_STDERR = (
    "Error:   \u00d7 code: 'Some requested entity was not found', message: \"sandbox not found\"\n\n[exit=1]\n"
)
WRAPPED_NOT_FOUND_STDERR = (
    "Error:   \u00d7 code: 'Some requested entity was not found',\n"
    "  \u2502 message: \"sandbox not found\"\n"
)


class RecordingRunner:
    """Returns canned results in order and records every call."""

    def __init__(self, *results: CommandResult | BaseException) -> None:
        self._results = list(results) or [CommandResult(0, "", "")]
        self.calls: list[tuple[list[str], float, dict[str, str]]] = []

    async def __call__(self, argv: Sequence[str], *, timeout: float, env: Mapping[str, str]) -> CommandResult:
        self.calls.append((list(argv), timeout, dict(env)))
        item = self._results.pop(0) if len(self._results) > 1 else self._results[0]
        if isinstance(item, BaseException):
            raise item
        return item


def _spec(**overrides: object) -> SandboxCreateSpec:
    values: dict[str, object] = {
        "name": NAME,
        "image": "registry.example.com/arena/agent@sha256:" + "a" * 64,
        "policy_file": POLICY,
        "labels": sandbox_labels(project=PROJECT, subagent="developer", run_id=RUN_ID),
        "gpu": gpu_flags("all"),
        "mounts": MOUNTS,
        "providers": ("arena-model",),
        "cpu": "2",
        "memory": "8g",
    }
    values.update(overrides)
    return SandboxCreateSpec(**values)  # type: ignore[arg-type]


T = TypeVar("T")


def _run(coro: Awaitable[T]) -> T:
    return asyncio.run(_await(coro))


async def _await(coro: Awaitable[T]) -> T:
    return await coro


def test_sandbox_name_is_arena_plus_twelve_hex_and_stable() -> None:
    name = sandbox_name(PROJECT, RUN_ID)
    assert name == sandbox_name(PROJECT, RUN_ID)
    assert len(name) == 18
    assert name.startswith("arena-")
    assert len(name[len("arena-") :]) == 12
    assert all(char in "0123456789abcdef" for char in name[len("arena-") :])
    assert sandbox_name(PROJECT, "subagent-run-other") != name


def test_sandbox_labels_are_ordered_and_bounded() -> None:
    labels = sandbox_labels(project=PROJECT, subagent="developer", run_id=RUN_ID)
    assert list(labels.items()) == [
        ("arena-managed", "true"),
        ("arena-schema", "1"),
        ("arena-project", PROJECT),
        ("arena-subagent", "developer"),
        ("arena-run", RUN_ID),
    ]
    with pytest.raises(ValueError):
        sandbox_labels(project=PROJECT, subagent="developer", run_id="r" * 64)
    with pytest.raises(ValueError):
        sandbox_labels(project="bad value", subagent="developer", run_id=RUN_ID)


def test_sandbox_name_rejects_invalid_identifiers() -> None:
    with pytest.raises(ValueError):
        sandbox_name("bad value", RUN_ID)
    with pytest.raises(ValueError):
        sandbox_name(PROJECT, "r" * 64)


def test_create_argv_is_exact_and_carries_every_flag_once() -> None:
    cli = OpenShellCli(gateway="local")
    argv = cli.sandbox_create_argv(_spec())
    driver = json.dumps(
        {
            "docker": {
                "cdi_devices": ["nvidia.com/gpu=all"],
                "mounts": [
                    {"read_only": True, "source": "/ws", "target": "/ws", "type": "bind"},
                    {"read_only": False, "source": "/ws/runs/exp-1", "target": "/ws/runs/exp-1", "type": "bind"},
                    {
                        "read_only": False,
                        "source": "/agent/state/home",
                        "target": "/arena/state/codex",
                        "type": "bind",
                    },
                ],
            }
        },
        separators=(",", ":"),
        sort_keys=True,
    )
    assert argv == [
        "openshell",
        "-g",
        "local",
        "sandbox",
        "create",
        "--name",
        NAME,
        "--from",
        "registry.example.com/arena/agent@sha256:" + "a" * 64,
        "--policy",
        str(POLICY),
        "--label",
        "arena-managed=true",
        "--label",
        "arena-schema=1",
        "--label",
        f"arena-project={PROJECT}",
        "--label",
        "arena-subagent=developer",
        "--label",
        f"arena-run={RUN_ID}",
        "--provider",
        "arena-model",
        "--gpu",
        "--cpu",
        "2",
        "--memory",
        "8g",
        "--driver-config-json",
        driver,
        "--no-credential-warnings",
        "-o",
        "json",
    ]
    assert argv.count("--driver-config-json") == 1
    assert "--all" not in argv
    assert "--auto-providers" not in argv
    assert "--no-auto-providers" not in argv


def test_create_argv_omits_optional_limits_and_gateway_pin_when_unset() -> None:
    argv = OpenShellCli().sandbox_create_argv(_spec(cpu=None, memory=None, providers=(), gpu=gpu_flags("none")))
    assert argv[0] == "openshell"
    assert argv[1] == "sandbox"
    assert "--cpu" not in argv
    assert "--memory" not in argv
    assert "--provider" not in argv
    assert "--gpu" not in argv
    driver = json.loads(argv[argv.index("--driver-config-json") + 1])
    assert driver == {"docker": {"mounts": driver["docker"]["mounts"]}}
    assert "cdi_devices" not in driver["docker"]


def test_create_driver_config_merges_cdi_device_with_mounts_once() -> None:
    argv = OpenShellCli().sandbox_create_argv(_spec(gpu=gpu_flags(3)))
    assert argv[argv.index("--gpu") : argv.index("--gpu") + 2] == ["--gpu", "3"]
    driver = json.loads(argv[argv.index("--driver-config-json") + 1])
    assert "cdi_devices" not in driver["docker"]
    assert len(driver["docker"]["mounts"]) == len(MOUNTS)


@pytest.mark.parametrize(
    "overrides",
    [
        {"name": "arena-XYZ"},
        {"name": "--all"},
        {"image": "--privileged"},
        {"image": "two words"},
        {"providers": ("bad name",)},
        {"cpu": "--memory=1"},
    ],
)
def test_create_argv_refuses_unsafe_inputs(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        OpenShellCli().sandbox_create_argv(_spec(**overrides))


def test_create_argv_refuses_arbitrary_gpu_flags() -> None:
    from inventory_arena.services.subagents.sandbox.gpus import GpuFlags

    for args in (("--all",), ("--gpu", "0"), ("--gpu", "x"), ("--driver-config-json", "{}")):
        with pytest.raises(ValueError):
            OpenShellCli().sandbox_create_argv(_spec(gpu=GpuFlags(args=args, cdi_devices=())))


def test_get_list_and_delete_argv_are_exact() -> None:
    cli = OpenShellCli(gateway="local")
    assert cli.sandbox_get_argv(NAME) == ["openshell", "-g", "local", "sandbox", "get", NAME, "-o", "json"]
    assert cli.sandbox_list_argv(PROJECT) == [
        "openshell",
        "-g",
        "local",
        "sandbox",
        "list",
        "--selector",
        f"arena-managed=true,arena-project={PROJECT}",
        "-o",
        "json",
    ]
    assert cli.sandbox_list_argv(PROJECT, page_token="tok-2")[-2:] == ["--page-token", "tok-2"]
    assert cli.sandbox_delete_argv(NAME) == ["openshell", "-g", "local", "sandbox", "delete", NAME]


@pytest.mark.parametrize("bad", ["--all", "arena-", "arena-0123456789AB", "arena-0123456789abc", "default"])
def test_name_addressed_calls_refuse_anything_but_exact_names(bad: str) -> None:
    cli = OpenShellCli()
    with pytest.raises(ValueError):
        cli.sandbox_get_argv(bad)
    with pytest.raises(ValueError):
        cli.sandbox_delete_argv(bad)


def test_exec_argv_wraps_the_adapter_in_exact_order() -> None:
    cli = OpenShellCli(gateway="local")
    argv = cli.sandbox_exec_argv(
        name=NAME,
        workdir="/ws/src/exp-1",
        env=(("HOME", "/agent/state/home"), ("TMPDIR", "/scratch")),
        command=["codex-acp", "--stdio", "--", "-x"],
    )
    assert argv == [
        "openshell",
        "-g",
        "local",
        "sandbox",
        "exec",
        "-n",
        NAME,
        "--no-tty",
        "--no-login-shell",
        "--timeout",
        "0",
        "--workdir",
        "/ws/src/exp-1",
        "--env",
        "HOME=/agent/state/home",
        "--env",
        "TMPDIR=/scratch",
        "--",
        "codex-acp",
        "--stdio",
        "--",
        "-x",
    ]
    assert "--all" not in argv


@pytest.mark.parametrize(
    ("workdir", "env", "command"),
    [
        ("relative/path", (), ["codex-acp"]),
        ("/ws", (("bad key", "v"),), ["codex-acp"]),
        ("/ws", (("KEY", "line\nbreak"),), ["codex-acp"]),
        ("/ws", (), []),
        ("/ws", (), [""]),
    ],
)
def test_exec_argv_refuses_invalid_inputs(workdir: str, env: tuple[tuple[str, str], ...], command: list[str]) -> None:
    with pytest.raises(ValueError):
        OpenShellCli().sandbox_exec_argv(name=NAME, workdir=workdir, env=env, command=command)


def test_get_parses_the_synthetic_shape_and_tolerates_missing_keys() -> None:
    full = {
        "name": NAME,
        "id": "11111111-2222-4333-8444-555555555555",
        "phase": "Ready",
        "labels": {"arena-project": PROJECT, "ignored": 3},
        "configuration_admission": {"state": "accepted", "error": ""},
        "unrelated": [1, 2],
    }
    runner = RecordingRunner(CommandResult(0, json.dumps(full), ""))
    info = _run(OpenShellCli(runner=runner).sandbox_get(NAME))
    assert info == SandboxInfo(
        name=NAME,
        sandbox_id="11111111-2222-4333-8444-555555555555",
        phase="Ready",
        labels={"arena-project": PROJECT},
        admission_state="accepted",
    )

    sparse = RecordingRunner(CommandResult(0, json.dumps({"phase": "Provisioning"}), ""))
    info = _run(OpenShellCli(runner=sparse).sandbox_get(NAME))
    assert info == SandboxInfo(name=None, sandbox_id=None, phase="Provisioning", labels={}, admission_state=None)


def test_get_returns_none_only_for_the_exact_not_found_message() -> None:
    for stderr in (NOT_FOUND_STDERR, WRAPPED_NOT_FOUND_STDERR):
        runner = RecordingRunner(CommandResult(1, "", stderr))
        assert _run(OpenShellCli(runner=runner).sandbox_get(NAME)) is None

    other_text = (
        "Error:   \u00d7 code: 'Some requested entity was not found', "
        'message: "unknown workspace"\n'
    )
    other = RecordingRunner(CommandResult(1, "", other_text))
    with pytest.raises(CliFailed):
        _run(OpenShellCli(runner=other).sandbox_get(NAME))


def test_typed_errors_never_carry_raw_output() -> None:
    secret = "SECRET-TOKEN-VALUE"
    runner = RecordingRunner(CommandResult(2, secret, secret))
    with pytest.raises(CliFailed) as failure:
        _run(OpenShellCli(runner=runner).sandbox_delete(NAME))
    assert secret not in str(failure.value)
    assert failure.value.returncode == 2

    runner = RecordingRunner(CommandResult(0, f"not json {secret}", ""))
    with pytest.raises(CliParseError) as parse_error:
        _run(OpenShellCli(runner=runner).sandbox_get(NAME))
    assert secret not in str(parse_error.value)

    runner = RecordingRunner(CommandResult(0, json.dumps([secret]), ""))
    with pytest.raises(CliParseError):
        _run(OpenShellCli(runner=runner).sandbox_get(NAME))


def test_missing_executable_is_a_typed_error() -> None:
    runner = RecordingRunner(FileNotFoundError("openshell"))
    with pytest.raises(CliNotFound) as missing:
        _run(OpenShellCli(runner=runner).version())
    assert "openshell" in str(missing.value)
    assert "/" not in str(missing.value)


def test_timeouts_use_the_module_constants_and_raise_typed_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openshell, "GET_TIMEOUT_SECONDS", 0.25)
    runner = RecordingRunner(CommandResult(0, json.dumps({"phase": "Ready"}), ""))
    _run(OpenShellCli(runner=runner).sandbox_get(NAME))
    assert runner.calls[0][1] == 0.25

    timed_out = RecordingRunner(CommandResult(124, "", "", timed_out=True))
    with pytest.raises(CliTimeout):
        _run(OpenShellCli(runner=timed_out).sandbox_delete(NAME))


def test_create_timeout_is_provisioning_budget_plus_the_grace_constant(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openshell, "CREATE_GRACE_SECONDS", 1.5)
    runner = RecordingRunner(CommandResult(0, json.dumps({"name": NAME, "phase": "Ready"}), ""))
    _run(OpenShellCli(runner=runner).sandbox_create(_spec(provision_timeout_seconds=10.0)))
    assert runner.calls[0][1] == 11.5


def test_list_follows_page_tokens_and_rejects_repeats() -> None:
    first = json.dumps({"next_page_token": "page-2", "sandboxes": [{"name": NAME}]})
    second = json.dumps({"next_page_token": "", "sandboxes": [{"name": "arena-000000000001"}]})
    runner = RecordingRunner(CommandResult(0, first, ""), CommandResult(0, second, ""))
    sandboxes = _run(OpenShellCli(runner=runner).sandbox_list(PROJECT))
    assert [item.name for item in sandboxes] == [NAME, "arena-000000000001"]
    assert runner.calls[1][0][-2:] == ["--page-token", "page-2"]

    loop = json.dumps({"next_page_token": "same", "sandboxes": []})
    repeat = RecordingRunner(CommandResult(0, loop, ""), CommandResult(0, loop, ""))
    with pytest.raises(CliParseError):
        _run(OpenShellCli(runner=repeat).sandbox_list(PROJECT))


def test_list_tolerates_missing_envelope_keys() -> None:
    runner = RecordingRunner(CommandResult(0, "{}", ""))
    assert _run(OpenShellCli(runner=runner).sandbox_list(PROJECT)) == []


def test_version_parses_the_cli_banner() -> None:
    assert _run(OpenShellCli(runner=RecordingRunner(CommandResult(0, "openshell 0.1.8\n", ""))).version()) == "0.1.8"
    with pytest.raises(CliParseError):
        _run(OpenShellCli(runner=RecordingRunner(CommandResult(0, "something else", ""))).version())


def test_default_runner_kills_a_process_that_outlives_its_timeout() -> None:
    result = _run(run_command([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.2, env={}))
    assert isinstance(result, CommandResult)
    assert result.timed_out is True
    assert result.returncode == openshell.TIMEOUT_EXIT_CODE


FAKE_OPENSHELL = """#!__PYTHON__
import json
import os
import sys

argv = sys.argv[1:]
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "calls.jsonl"), "a", encoding="utf-8") as handle:
    handle.write(json.dumps(argv) + "\\n")
name = "__NAME__"
if argv == ["--version"]:
    print("openshell 0.1.8")
elif "create" in argv:
    print(json.dumps({"name": name, "id": "fake", "phase": "Ready",
                      "labels": {}, "configuration_admission": {"state": "accepted"}}))
elif "get" in argv:
    print(json.dumps({"name": name, "phase": "Ready"}))
elif "list" in argv:
    print(json.dumps({"next_page_token": "", "sandboxes": []}))
elif "delete" in argv:
    print("deletion accepted")
else:
    sys.exit(2)
"""


def test_end_to_end_through_a_fake_openshell_on_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "openshell"
    fake.write_text(FAKE_OPENSHELL.replace("__PYTHON__", sys.executable).replace("__NAME__", NAME))
    fake.chmod(0o755)
    # Only the fake is reachable: the real binary cannot be picked up by the wrapper.
    monkeypatch.setenv("PATH", str(bin_dir))

    cli = OpenShellCli(gateway="local")
    spec = _spec()
    assert _run(cli.version()) == "0.1.8"
    created = _run(cli.sandbox_create(spec))
    assert created.name == NAME and created.admission_state == "accepted"
    fetched = _run(cli.sandbox_get(NAME))
    assert fetched is not None and fetched.phase == "Ready"
    assert _run(cli.sandbox_list(PROJECT)) == []
    assert _run(cli.sandbox_delete(NAME)) is None

    calls = [json.loads(line) for line in (bin_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert calls == [
        ["--version"],
        cli.sandbox_create_argv(spec)[1:],
        cli.sandbox_get_argv(NAME)[1:],
        cli.sandbox_list_argv(PROJECT)[1:],
        cli.sandbox_delete_argv(NAME)[1:],
    ]
    assert all("--all" not in call for call in calls)


def test_missing_fake_on_empty_path_reports_not_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    with pytest.raises(CliNotFound):
        _run(OpenShellCli().version())
