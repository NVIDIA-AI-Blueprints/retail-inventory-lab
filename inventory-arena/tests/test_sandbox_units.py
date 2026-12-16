# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the sandbox policy, home volume, host inspection, configuration, and status line."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from inventory_arena import config
from inventory_arena.cli import editors
from inventory_arena.services.sandbox import gpus, host, image, volume
from inventory_arena.services.sandbox.models import CommandResult
from inventory_arena.services.sandbox.policy import build_policy

# Policy


def test_policy_is_plain_yaml_with_the_expected_rules() -> None:
    """The policy has no YAML aliases, runs as the given user, and allows the judge path only when given."""
    text = build_policy(
        read_only=["/ws"], read_write=["/sandbox", "/ws/src"], model_hosts=["api.openai.com"],
        model_websockets=[("api.openai.com", "/v1/responses")], mcp_port=57341, endpoint="judge", uid=1000, gid=1000,
    )
    assert "&id" not in text and "*id" not in text
    policy = yaml.safe_load(text)
    assert policy["landlock"] == {"compatibility": "hard_requirement"}
    assert {"/dev/shm", "/dev/pts", "/dev/ptmx"} <= set(policy["filesystem_policy"]["read_write"])
    npm = policy["network_policies"]["package_registries"]["endpoints"][0]
    assert npm["allow_encoded_slash"] is True
    assert policy["process"] == {"run_as_user": "1000", "run_as_group": "1000"}
    assert "/ws" in policy["filesystem_policy"]["read_only"]
    assert {"/sandbox", "/ws/src", "/tmp"} <= set(policy["filesystem_policy"]["read_write"])
    network = policy["network_policies"]
    assert [endpoint["host"] for endpoint in network["package_registries"]["endpoints"]] == [
        "registry.npmjs.org", "pypi.org", "files.pythonhosted.org",
    ]
    assert all(endpoint["access"] == "read-only" for endpoint in network["package_registries"]["endpoints"])
    rest, websocket = network["model_service"]["endpoints"]
    assert (rest["host"], rest["protocol"], rest["access"]) == ("api.openai.com", "rest", "read-write")
    assert "path" not in rest
    # A WebSocket path gets its own endpoint, since OpenShell refuses an upgrade on a REST endpoint.
    assert websocket == {
        "host": "api.openai.com", "port": 443, "path": "/v1/responses", "protocol": "websocket",
        "access": "read-write", "enforcement": "enforce",
    }
    judge = network["arena_judge_endpoint"]["endpoints"][0]
    assert (judge["host"], judge["port"]) == ("host.openshell.internal", 57341)
    assert {rule["allow"]["path"] for rule in judge["rules"]} == {"/mcp-judge/"}

    manager = yaml.safe_load(build_policy(
        read_only=[], read_write=[], model_hosts=[], mcp_port=57341, endpoint="manager", uid=5, gid=5,
    ))["network_policies"]
    assert "arena_judge_endpoint" not in manager
    rules = manager["arena_manager_endpoint"]["endpoints"][0]["rules"]
    assert {rule["allow"]["path"] for rule in rules} == {"/mcp/"}

    plain = yaml.safe_load(build_policy(read_only=[], read_write=[], model_hosts=[], mcp_port=57341, uid=5, gid=5))
    assert set(plain["network_policies"]) == {"package_registries"}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"uid": 0},
        {"read_write": ["relative"]},
        {"mcp_port": 0, "endpoint": "judge"},
    ],
)
def test_policy_refuses_root_relative_paths_and_bad_ports(kwargs: dict[str, object]) -> None:
    """Root, relative paths, and an invalid judge port are refused."""
    values: dict[str, Any] = {
        "read_only": [], "read_write": [], "model_hosts": [], "mcp_port": 57341, "uid": 5, "gid": 5,
    }
    with pytest.raises(ValueError):
        build_policy(**(values | kwargs))


def test_work_tree_mounts_omit_private_subtrees(tmp_path: Path) -> None:
    """Mount sibling worktree paths while leaving excluded evaluator inputs absent."""
    root = tmp_path / "repo"
    public = root / "examples" / "evaluation" / "run.sh"
    secret = root / "examples" / "evaluation" / "secrets" / "protocol.yaml"
    public.parent.mkdir(parents=True)
    public.write_text("echo evaluate\n")
    secret.parent.mkdir()
    secret.write_text("episode_seeds: [7]\n")
    secret_alias = root / "examples" / "private-protocols"
    secret_alias.symlink_to(secret.parent, target_is_directory=True)
    git_metadata = root / ".git"
    git_metadata.mkdir()
    (git_metadata / "HEAD").write_text("ref: refs/heads/main\n")
    git_alias = root / "git-history"
    git_alias.symlink_to(git_metadata, target_is_directory=True)
    (root / "README.md").write_text("public\n")

    mounts = host.work_tree_mounts(
        root,
        excluded_paths=(root / ".git", root / "examples" / "evaluation" / "secrets"),
    )

    assert root / "README.md" in mounts
    assert public in mounts
    assert secret_alias not in mounts
    assert git_alias not in mounts
    assert root not in mounts
    assert root / ".git" not in mounts
    assert not any(path == root / ".git" or (root / ".git").is_relative_to(path) for path in mounts)
    assert not any(path == secret or secret.is_relative_to(path) for path in mounts)


# Volume


class _Docker:
    """A fake docker runner that answers inspect and records create."""

    def __init__(self, inspect: CommandResult) -> None:
        self.inspect = inspect
        self.calls: list[list[str]] = []

    async def __call__(self, argv: Sequence[str], *, timeout: float, env: Mapping[str, str]) -> CommandResult:
        self.calls.append(list(argv))
        return self.inspect if argv[1:3] == ["volume", "inspect"] else CommandResult(0, "", "")


def test_a_missing_volume_is_created_on_its_private_directory(tmp_path: Path) -> None:
    """The volume is local, bound to the directory, labelled attachable, and the directory keeps a marker."""
    directory = tmp_path / "sandboxes" / "developer"
    docker = _Docker(CommandResult(1, "", "no such volume"))
    asyncio.run(volume.ensure_volume("arena-p-developer", directory, {"arena-project": "p"}, runner=docker))

    create = docker.calls[1]
    assert create[:5] == ["docker", "volume", "create", "--driver", "local"]
    assert f"device={directory}" in create
    assert "openshell.ai/sandbox-attachable=true" in create
    assert "arena-project=p" in create
    assert create[-1] == "arena-p-developer"
    assert (directory / volume.MARKER).is_file()
    assert directory.stat().st_mode & 0o777 == 0o700


def _inspected(directory: object, labels: dict[str, str], **options: str) -> CommandResult:
    volume_options = {"type": "none", "o": "bind", "device": str(directory), **options}
    payload = [{"Driver": "local", "Options": volume_options, "Labels": labels}]
    return CommandResult(0, json.dumps(payload), "")


def test_an_existing_volume_is_reused_only_when_it_is_arenas(tmp_path: Path) -> None:
    """An existing local bind volume on the same directory with Arena's labels is kept; anything else is refused."""
    directory = tmp_path / "developer"
    labels = {"arena-project": "p"}
    same = _Docker(_inspected(directory, labels))
    asyncio.run(volume.ensure_volume("v", directory, labels, runner=same))
    assert len(same.calls) == 1

    for inspected in (
        _inspected("/elsewhere", labels),
        _inspected(directory, {}),
        _inspected(directory, labels, type="tmpfs"),
    ):
        with pytest.raises(volume.VolumeError, match="not Arena's volume"):
            asyncio.run(volume.ensure_volume("v", directory, labels, runner=_Docker(inspected)))


def test_the_marker_is_never_written_through_a_link(tmp_path: Path) -> None:
    """A link left where the marker belongs is not followed, and the marker is recreated when it is missing."""
    directory = tmp_path / "home"
    volume.prepare_directory(directory)
    marker = directory / volume.MARKER
    marker.unlink()
    target = tmp_path / "outside"
    marker.symlink_to(target)
    volume.prepare_directory(directory)
    assert not target.exists()
    marker.unlink()
    volume.prepare_directory(directory)
    assert marker.is_file()


def test_a_volume_directory_that_is_a_symlink_or_unreachable_docker_is_an_error(tmp_path: Path) -> None:
    """A symlinked backing path is refused, and a missing docker command is reported."""
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(volume.VolumeError):
        volume.prepare_directory(link)

    async def missing(argv: Sequence[str], *, timeout: float, env: Mapping[str, str]) -> CommandResult:
        raise FileNotFoundError

    with pytest.raises(volume.VolumeError, match="not on PATH"):
        asyncio.run(volume.ensure_volume("v", tmp_path / "d", {}, runner=missing))


def test_sandbox_configuration_defaults_and_validation() -> None:
    """Every sandbox field has a default; names and images are checked."""
    runtime = config.InventoryAgentConfig.model_validate({"subagents": {"developer": {"type": "codex"}}})
    assert runtime.sandbox == config.SandboxConfig() and runtime.sandbox.enable == "auto"
    assert runtime.sandbox.image == config.DEFAULT_SANDBOX_IMAGE and runtime.sandbox.gpus == "all"
    for value in ("auto", True, False):
        assert config.InventoryAgentConfig.model_validate(
            {"subagents": {"developer": {"type": "codex"}}, "sandbox": {"enable": value}}
        ).sandbox.enable == value
    invalid: list[dict[str, Any]] = [
        {"openshell": "auto"},
        {"sandbox": {"enable": "yes"}},
        {"sandbox": {"enable": None}},
        {"sandbox": {"image": "-rm"}},
        {"sandbox": {"providers": ["bad name"]}},
        {"sandbox": {"providers": ["a", "a"]}},
        {"sandbox": {"gateway": "bad gateway"}},
        {"sandbox": {"hosts": ["https://example.com"]}},
        {"sandbox": {"hosts": ["a.example", "a.example"]}},
        {"sandbox": {"hosts": ["a.example:0"]}},
        {"sandbox": {"hosts": ["a.example:22:write"]}},
        {"sandbox": {"hosts": ["a.example:22::ssh"]}},
        {"sandbox": {"hosts": ["a.example:443:full:rest:strict"]}},
        {"sandbox": {"hosts": ["a.example:443:full:rest:enforce:allowed-ip=10.0.0.0/8"]}},
        {"subagents": {"developer": {"type": "codex", "model_hosts": ["-bad.example"]}}},
        {"sandbox": {"gpus": 0}},
        {"sandbox": {"listener_host": "127.0.0.1"}},
        {"sandbox": {"container_path": "/x"}},
    ]
    for values in invalid:
        with pytest.raises(ValidationError):
            config.InventoryAgentConfig.model_validate({"subagents": {"developer": {"type": "codex"}}, **values})


def test_the_default_configuration_names_the_sandbox_switch() -> None:
    """New configurations show the switch and its default."""
    default = yaml.safe_load(editors._DEFAULT_CONFIG)
    assert default["sandbox"] == {"enable": "auto"} and "openshell" not in default
    assert config.project_digest(Path("/x")) == config.project_digest(Path("/x/."))
    assert len(config.project_digest(Path("/x"))) == 16


def test_the_work_tree_and_the_interpreter_installation_are_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The git work tree holding the project is mounted, with the venv's interpreter installed under home."""
    repo = tmp_path / "repo"
    project = repo / "examples"
    (repo / ".git").mkdir(parents=True)
    project.mkdir()
    # An empty .git directory is not a repository.
    assert host.work_tree(project) == project
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    assert host.work_tree(project) == repo
    assert host.work_tree(tmp_path) == tmp_path

    home = tmp_path / "home"
    install = home / ".local" / "share" / "uv" / "python" / "cpython-3.13.18"
    (install / "bin").mkdir(parents=True)
    (install / "lib" / "python3.13").mkdir(parents=True)
    (install / "bin" / "python3.13").touch()
    alias = install.parent / "cpython-3.13"
    alias.symlink_to(install)
    venv = project / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text(f"home = {install / 'bin'}\nversion = 3.13.18\n", encoding="utf-8")
    (venv / "bin" / "python").symlink_to(alias / "bin" / "python3.13")
    monkeypatch.setattr(host.Path, "home", classmethod(lambda cls: home))

    assert host.interpreter_paths(project, repo) == (install, alias)

    # A venv made from ~/.local/bin never exposes ~/.local, which also holds keyrings and other data.
    local_bin = home / ".local" / "bin"
    local_bin.mkdir()
    (home / ".local" / "lib" / "python3.13").mkdir(parents=True)
    (local_bin / "python3.13").symlink_to(install / "bin" / "python3.13")
    (venv / "pyvenv.cfg").write_text(f"home = {local_bin}\n", encoding="utf-8")
    (venv / "bin" / "python").unlink()
    (venv / "bin" / "python").symlink_to(local_bin / "python3.13")
    assert host.interpreter_paths(project, repo) == (install,)

    # A home-directory prefix is never mounted.
    (home / "bin").mkdir()
    (home / "lib" / "python3.13").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text(f"home = {home / 'bin'}\n", encoding="utf-8")
    (venv / "bin" / "python").unlink()
    (venv / "bin" / "python").symlink_to(home / "bin" / "python3")
    assert host.interpreter_paths(project, repo) == ()

    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (venv / "bin" / "python").unlink()
    (venv / "bin" / "python").symlink_to("/usr/bin/python3")
    assert host.interpreter_paths(project, repo) == ()


def test_the_work_tree_search_stops_below_the_home_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A repository at the home directory, such as one for dotfiles, is never mounted."""
    home = tmp_path / "home"
    project = home / "work" / "project"
    project.mkdir(parents=True)
    (home / ".git").mkdir()
    (home / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    monkeypatch.setattr(host.Path, "home", classmethod(lambda cls: home))
    assert host.work_tree(project) == project


def test_gpu_availability(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """Defaults fall back with a warning, but explicit GPU counts must be satisfied."""
    monkeypatch.setattr(gpus, "docker_cdi_status", lambda: True)
    assert gpus.available_gpus("all", tmp_path) == "none"
    assert "no NVIDIA GPU devices" in caplog.text
    with pytest.raises(ValueError, match="no NVIDIA GPU"):
        gpus.available_gpus(2, tmp_path)
    (tmp_path / "nvidiactl").touch()
    (tmp_path / "nvidia0").touch()
    assert gpus.available_gpus("all", tmp_path) == "all"
    assert gpus.available_gpus(1, tmp_path) == 1
    with pytest.raises(ValueError, match="only 1"):
        gpus.available_gpus(2, tmp_path)
    monkeypatch.setattr(gpus, "docker_cdi_status", lambda: False)
    assert gpus.available_gpus("all", tmp_path) == "none"
    assert "Docker CDI support is disabled" in caplog.text
    with pytest.raises(ValueError, match="CDI support is disabled"):
        gpus.available_gpus(1, tmp_path)
    assert gpus.available_gpus("none", tmp_path) == "none"
    monkeypatch.setattr(gpus, "docker_cdi_status", lambda: None)
    assert gpus.available_gpus("all", tmp_path) == "all"
    assert "Could not check Docker CDI" in caplog.text


def test_a_permission_choice_for_an_unknown_session_is_a_permission_error() -> None:
    """A session whose adapter has gone has no permission to resolve, and cleanup starts no adapter."""
    from inventory_arena.services.subagents.backends import ACPSubagentBackend
    from inventory_arena.services.subagents.errors import SubagentPermissionError

    async def executor(*_args: object, **_kwargs: object) -> Any:
        raise AssertionError("no adapter starts")

    backend = ACPSubagentBackend(
        name="developer",
        config=config.ACPSubagentConfig(type="acp", command="agent"),
        description="Developer",
        executor=executor,
    )
    with pytest.raises(SubagentPermissionError):
        asyncio.run(backend.resolve_permission("missing", "permission-1", "allow-once"))
    assert backend.status().state == "idle"
    asyncio.run(backend.stop("missing"))
    asyncio.run(backend.release("missing"))
    asyncio.run(backend.close())


def test_a_symlinked_home_is_still_never_mounted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The home-directory boundary compares resolved paths, so a symlinked home is recognized."""
    real_home = tmp_path / "var" / "home" / "u"
    project = real_home / "work" / "project"
    project.mkdir(parents=True)
    (real_home / ".git").mkdir()
    (real_home / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    linked = tmp_path / "home"
    linked.mkdir()
    (linked / "u").symlink_to(real_home)
    monkeypatch.setattr(host.Path, "home", classmethod(lambda cls: linked / "u"))
    assert host.work_tree(project) == project


def test_pulling_the_sandbox_image_reports_failures(caplog: pytest.LogCaptureFixture) -> None:
    """The image is pulled with Docker, and a failed pull logs Docker's output and raises a fixed sentence."""
    pulled = _Docker(CommandResult(0, "", ""))
    asyncio.run(image.pull_image("registry.example/agent:1", runner=pulled))
    assert pulled.calls == [["docker", "pull", "registry.example/agent:1"]]

    async def failing(argv: Sequence[str], *, timeout: float, env: Mapping[str, str]) -> CommandResult:
        return CommandResult(1, "", "manifest unknown")

    with pytest.raises(image.ImageError, match=r"^Docker could not pull the sandbox image registry\.example/agent:1$"):
        asyncio.run(image.pull_image("registry.example/agent:1", runner=failing))
    assert "manifest unknown" in caplog.text


def test_endpoint_entries_follow_openshells_add_endpoint_format() -> None:
    """A bare host allows HTTPS; otherwise each given field of host:port:access:protocol:enforcement is kept."""
    https = {"port": 443, "protocol": "rest", "access": "read-write", "enforcement": "enforce"}
    assert config.sandbox_endpoint("api.example.com") == {"host": "api.example.com", **https}
    assert config.sandbox_endpoint("git.example:22") == {"host": "git.example", "port": 22}
    assert config.sandbox_endpoint("git.example:22::tcp") == {"host": "git.example", "port": 22, "protocol": "tcp"}
    assert config.sandbox_endpoint("*.example.com:443:read-only:rest:audit") == {
        "host": "*.example.com", "port": 443, "access": "read-only", "protocol": "rest", "enforcement": "audit",
    }
