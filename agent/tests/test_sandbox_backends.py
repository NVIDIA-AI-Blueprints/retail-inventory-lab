"""Contract and smoke tests for manager shell sandbox backends."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest

from inventory_agent.agent.backends import BwrapBackend, SeatbeltBackend, _sandbox, build_agent_backend, factory


def _fake_executable(path: Path) -> Path:
    """Create an executable placeholder for mocked sandbox launchers."""
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o700)
    return path


def _fake_workspace_venv(workspace: Path) -> None:
    """Create the minimum workspace uv environment required by the factory."""
    python = workspace / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")


def _mocked_backends(tmp_path: Path) -> tuple[BwrapBackend, SeatbeltBackend]:
    """Build both adapters without requiring either host sandbox executable."""
    workspace = tmp_path / "workspace"
    runtime = tmp_path / "runtime"
    writable = tmp_path / "writable"
    workspace.mkdir()
    runtime.mkdir()
    writable.mkdir()
    return (
        BwrapBackend(
            workspace,
            readable_roots=[runtime],
            writable_roots=[writable],
            bwrap_path=_fake_executable(tmp_path / "bwrap"),
        ),
        SeatbeltBackend(
            workspace,
            readable_roots=[runtime],
            writable_roots=[writable],
            sandbox_exec_path=_fake_executable(tmp_path / "sandbox-exec"),
        ),
    )


@pytest.mark.parametrize(
    ("system", "backend_name"),
    [("Darwin", "SeatbeltBackend"), ("Linux", "BwrapBackend")],
)
def test_build_agent_backend_selects_and_configures_platform(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    system: str,
    backend_name: str,
) -> None:
    """The factory owns platform selection, state setup, environment, and validation."""
    captured: dict[str, object] = {}

    class FakeBackend:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        def validate_runtime(self) -> None:
            captured["validated"] = True

    workspace = tmp_path / "workspace"
    state = tmp_path / "state"
    temp = tmp_path / "temp"
    uv_cache = tmp_path / "uv-cache"
    readable = tmp_path / "readable"
    writable = tmp_path / "writable"
    for path in (workspace, readable, writable):
        path.mkdir()
    _fake_workspace_venv(workspace)

    monkeypatch.setattr(factory.platform, "system", lambda: system)
    monkeypatch.setattr(factory, backend_name, FakeBackend)
    def fake_composite_backend(
        default: FakeBackend,
        routes: dict[str, object],
        *,
        artifacts_root: str,
    ) -> FakeBackend:
        captured["artifacts_root"] = artifacts_root
        return default

    monkeypatch.setattr(factory, "CompositeBackend", fake_composite_backend)

    result = build_agent_backend(
        workspace,
        state,
        temp,
        uv_cache,
        readable_roots=[readable],
        writable_roots=[writable],
        shell_env={"TOKEN": "value", "HOME": "outside"},
    )

    assert isinstance(result, FakeBackend)
    assert captured["workspace_dir"] == workspace.resolve()
    assert readable.resolve() in captured["readable_roots"]
    assert writable.resolve() in captured["writable_roots"]
    assert state.resolve() in captured["writable_roots"]
    assert (state / "large_tool_results").resolve() in captured["writable_roots"]
    assert captured["artifacts_root"] == str(state.resolve())
    assert captured["env"]["TOKEN"] == "value"
    assert captured["env"]["HOME"] == str((state / "home").resolve())
    assert captured["env"]["TMPDIR"] == str(temp.resolve())
    assert captured["env"]["UV_CACHE_DIR"] == str(uv_cache.resolve())
    if system == "Darwin":
        assert captured["env"]["PATH"].split(os.pathsep)[1] == "/Library/Developer/CommandLineTools/usr/bin"
    assert captured["network"] is True
    assert captured["validated"] is True
    assert (state / "home").is_dir()
    assert temp.is_dir()
    assert uv_cache.is_dir()


def test_build_agent_backend_routes_readable_and_writable_roots(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The factory exposes physical roots with matching file-tool permissions."""
    workspace = tmp_path / "workspace"
    state = tmp_path / "state"
    readable = tmp_path / "readable"
    writable = tmp_path / "writable"
    for path in (workspace, readable, writable):
        path.mkdir()
    _fake_workspace_venv(workspace)

    class FakeBackend:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        def validate_runtime(self) -> None:
            return

    monkeypatch.setattr(factory.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(factory, "SeatbeltBackend", FakeBackend)

    backend = build_agent_backend(
        workspace,
        state,
        state / "tmp",
        state / "uv-cache",
        readable_roots=[readable],
        writable_roots=[writable],
        shell_env={},
    )

    assert backend.routes[f"{workspace.resolve()}/"] is backend.default
    assert backend.artifacts_root == str(state.resolve())
    assert isinstance(backend.routes[f"{readable.resolve()}/"], factory.ReadOnlyFilesystemBackend)
    assert isinstance(backend.routes[f"{writable.resolve()}/"], factory.FilesystemBackend)
    large_tool_results = (state / "large_tool_results").resolve()
    assert backend.routes["/large_tool_results/"] is backend.routes[f"{large_tool_results}/"]

    result = backend.write("/large_tool_results/tool-call-id", "large result")

    assert result.error is None
    assert (large_tool_results / "tool-call-id").read_text(encoding="utf-8") == "large result"

    history_path = f"{backend.artifacts_root}/conversation_history/thread-id.md"
    history_result = backend.write(history_path, "summarized messages")

    assert history_result.error is None
    assert (state / "conversation_history" / "thread-id.md").read_text(encoding="utf-8") == "summarized messages"


def test_build_agent_backend_keeps_workspace_runtime_writable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A runtime path below the workspace does not become a read-only route."""
    workspace = tmp_path / "workspace"
    runtime = workspace / ".venv"
    runtime_bin = runtime / "bin"
    workspace.mkdir()
    _fake_workspace_venv(workspace)
    captured: dict[str, object] = {}

    class FakeBackend:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        def validate_runtime(self) -> None:
            return

    monkeypatch.setattr(factory.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(factory, "SeatbeltBackend", FakeBackend)

    backend = build_agent_backend(
        workspace,
        tmp_path / "state",
        tmp_path / "tmp",
        tmp_path / "uv-cache",
    )

    assert backend.routes[f"{workspace.resolve()}/"] is backend.default
    assert f"{runtime.resolve()}/" not in backend.routes
    assert captured["env"]["VIRTUAL_ENV"] == str(runtime.resolve())
    assert captured["env"]["PATH"].split(os.pathsep)[0] == str(runtime_bin.resolve())


def test_build_agent_backend_rejects_native_windows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Native Windows is rejected because Inventory Agent requires WSL2."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _fake_workspace_venv(workspace)
    monkeypatch.setattr(factory.platform, "system", lambda: "Windows")

    with pytest.raises(RuntimeError, match="requires WSL2"):
        build_agent_backend(workspace, tmp_path / "state", tmp_path / "tmp", tmp_path / "uv-cache")


def test_build_agent_backend_requires_workspace_virtual_environment(tmp_path: Path) -> None:
    """The manager never falls back to the Inventory Agent harness environment."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    with pytest.raises(RuntimeError, match="Workspace uv environment is missing"):
        build_agent_backend(workspace, tmp_path / "state", tmp_path / "tmp", tmp_path / "uv-cache")


@pytest.mark.parametrize(
    ("completed", "max_output_bytes"),
    [
        (subprocess.CompletedProcess([], 0, "result\n", ""), 100_000),
        (subprocess.CompletedProcess([], 7, "result\n", "problem\n"), 100_000),
        (subprocess.CompletedProcess([], 0, "123456", ""), 3),
        (subprocess.CompletedProcess([], 0, "", ""), 100_000),
    ],
)
def test_platform_backends_return_identical_execute_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    completed: subprocess.CompletedProcess[str],
    max_output_bytes: int,
) -> None:
    """Mocked bwrap and Seatbelt launches produce exactly equal result objects."""
    bwrap, seatbelt = _mocked_backends(tmp_path)
    bwrap._max_output_bytes = max_output_bytes
    seatbelt._max_output_bytes = max_output_bytes
    monkeypatch.setattr(_sandbox.subprocess, "run", lambda *args, **kwargs: completed)

    bwrap_result = bwrap.execute("command")
    seatbelt_result = seatbelt.execute("command")

    assert bwrap_result == seatbelt_result
    assert asdict(bwrap_result) == asdict(seatbelt_result)


def test_platform_backends_return_identical_timeout_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Both adapters normalize subprocess timeouts identically."""
    bwrap, seatbelt = _mocked_backends(tmp_path)

    def raise_timeout(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd="sandbox", timeout=4)

    monkeypatch.setattr(_sandbox.subprocess, "run", raise_timeout)

    assert bwrap.execute("command", timeout=4) == seatbelt.execute("command", timeout=4)


def test_platform_backends_open_identical_interactive_shells(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Both adapters attach the terminal to the configured interactive shell."""
    bwrap, seatbelt = _mocked_backends(tmp_path)
    calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(_sandbox.subprocess, "run", fake_run)

    assert bwrap.open_shell() == 0
    assert seatbelt.open_shell() == 0
    assert [argv[-1] for argv, _kwargs in calls] == ["exec /bin/bash -i", "exec /bin/bash -i"]
    for _argv, kwargs in calls:
        assert kwargs["check"] is False
        assert kwargs["cwd"] == (tmp_path / "workspace").resolve()
        assert "capture_output" not in kwargs
        assert "stdin" not in kwargs


def test_platform_backends_share_exact_file_tool_results(tmp_path: Path) -> None:
    """Both adapters inherit the same DeepAgents virtual filesystem behavior."""
    bwrap, seatbelt = _mocked_backends(tmp_path)

    bwrap_write = bwrap.write("/result.txt", "value")
    bwrap_read = bwrap.read("/result.txt")
    (tmp_path / "workspace" / "result.txt").unlink()
    seatbelt_write = seatbelt.write("/result.txt", "value")
    seatbelt_read = seatbelt.read("/result.txt")

    assert bwrap_write == seatbelt_write
    assert bwrap_read == seatbelt_read


def test_platform_policies_preserve_absolute_paths(tmp_path: Path) -> None:
    """Both launchers use the same physical workspace and writable roots."""
    bwrap, seatbelt = _mocked_backends(tmp_path)
    workspace = str((tmp_path / "workspace").resolve())
    writable = str((tmp_path / "writable").resolve())

    bwrap_argv = bwrap._build_argv("pwd")
    seatbelt_argv = seatbelt._build_argv("pwd")

    assert bwrap.readable_roots == seatbelt.readable_roots
    assert bwrap.writable_roots == seatbelt.writable_roots
    read_only_mounts = [
        bwrap_argv[index : index + 3]
        for index, value in enumerate(bwrap_argv)
        if value == "--ro-bind"
    ]
    assert ["--ro-bind", "/", "/"] not in read_only_mounts
    assert ["--ro-bind", workspace, workspace] in read_only_mounts
    assert bwrap_argv[bwrap_argv.index("--bind") :][:3] == ["--bind", workspace, workspace]
    assert workspace in seatbelt_argv[2]
    assert writable in " ".join(bwrap_argv)
    assert writable in seatbelt_argv[2]
    assert "\n(allow file-read*)\n" not in f"\n{seatbelt_argv[2]}\n"
    assert f'(literal "{tmp_path.resolve()}")' in seatbelt_argv[2]
    assert bwrap_argv[-3:] == ["/bin/bash", "-c", "pwd"]
    assert seatbelt_argv[-3:] == ["/bin/bash", "-c", "pwd"]


def test_platform_policies_mount_readable_files_without_writable_routes(tmp_path: Path) -> None:
    """Both shell sandboxes can read an exact config file without exposing its parent."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    git_config = tmp_path / "home" / ".gitconfig"
    git_config.parent.mkdir()
    git_config.write_text("[user]\nname = Test User\n", encoding="utf-8")
    bwrap = BwrapBackend(
        workspace,
        readable_roots=[git_config],
        bwrap_path=_fake_executable(tmp_path / "bwrap"),
    )
    seatbelt = SeatbeltBackend(
        workspace,
        readable_roots=[git_config],
        sandbox_exec_path=_fake_executable(tmp_path / "sandbox-exec"),
    )

    bwrap_argv = bwrap._build_argv("true")
    seatbelt_policy = seatbelt._build_argv("true")[2]

    assert ["--ro-bind", str(git_config), str(git_config)] in [
        bwrap_argv[index : index + 3]
        for index, value in enumerate(bwrap_argv)
        if value == "--ro-bind"
    ]
    assert f'(allow file-read* (literal "{git_config}"))' in seatbelt_policy
    assert f'(allow file-read-metadata file-test-existence (literal "{git_config.parent}"))' in seatbelt_policy


def test_seatbelt_network_policy_includes_macos_dns_services(tmp_path: Path) -> None:
    """Enabled network access includes the macOS services required for DNS."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    executable = _fake_executable(tmp_path / "sandbox-exec")

    enabled = SeatbeltBackend(workspace, sandbox_exec_path=executable, network=True)
    disabled = SeatbeltBackend(workspace, sandbox_exec_path=executable, network=False)

    enabled_policy = enabled._build_argv("true")[2]
    disabled_policy = disabled._build_argv("true")[2]
    assert "com.apple.SystemConfiguration.DNSConfiguration" in enabled_policy
    assert "com.apple.SystemConfiguration.configd" in enabled_policy
    assert '(literal "/etc")' in enabled_policy
    assert '(literal "/dev/null")' in enabled_policy
    assert "com.apple.SystemConfiguration.configd" not in disabled_policy


@pytest.mark.skipif(platform.system() != "Darwin", reason="real Seatbelt is available only on macOS")
def test_real_seatbelt_allows_workspace_writes_and_denies_sibling_writes(tmp_path: Path) -> None:
    """The macOS adapter allows workspace access and denies sibling access."""
    workspace = tmp_path / "workspace"
    sibling = tmp_path / "sibling"
    workspace.mkdir()
    sibling.mkdir()
    protected = sibling / "protected.txt"
    protected.write_text("private-content", encoding="utf-8")
    backend = SeatbeltBackend(
        workspace,
        readable_roots=[
            "/bin",
            "/usr/bin",
            "/usr/lib",
            "/System/Library",
            "/private/etc",
        ],
        inherit_env=True,
    )

    allowed = backend.execute("printf ok > allowed.txt")
    denied_read = backend.execute(f"cat {protected}")
    denied = backend.execute(f"printf nope > {sibling / 'denied.txt'}")

    assert allowed.exit_code == 0
    assert (workspace / "allowed.txt").read_text(encoding="utf-8") == "ok"
    assert denied_read.exit_code != 0
    assert "private-content" not in denied_read.output
    assert denied.exit_code != 0
    assert not (sibling / "denied.txt").exists()


@pytest.mark.skipif(
    platform.system() != "Linux" or shutil.which("bwrap") is None,
    reason="real bubblewrap is unavailable",
)
def test_real_bwrap_allows_workspace_writes_and_denies_sibling_writes(tmp_path: Path) -> None:
    """The Linux adapter allows workspace access and denies sibling access."""
    workspace = tmp_path / "workspace"
    sibling = tmp_path / "sibling"
    workspace.mkdir()
    sibling.mkdir()
    protected = sibling / "protected.txt"
    protected.write_text("private-content", encoding="utf-8")
    backend = BwrapBackend(workspace, readable_roots=["/usr", "/etc"], inherit_env=True)

    allowed = backend.execute("printf ok > allowed.txt")
    denied_read = backend.execute(f"cat {protected}")
    denied = backend.execute(f"printf nope > {sibling / 'denied.txt'}")

    assert allowed.exit_code == 0
    assert (workspace / "allowed.txt").read_text(encoding="utf-8") == "ok"
    assert denied_read.exit_code != 0
    assert "private-content" not in denied_read.output
    assert denied.exit_code != 0
    assert not (sibling / "denied.txt").exists()
