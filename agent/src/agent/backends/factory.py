"""Construct the platform sandbox backend used by the manager agent."""

from __future__ import annotations

import os
import platform
from collections.abc import Iterable, Mapping
from pathlib import Path

from deepagents.backends import CompositeBackend
from deepagents.backends.filesystem import FilesystemBackend
from deepagents.backends.protocol import BackendProtocol

from .bwrap import BwrapBackend
from .read_only import ReadOnlyFilesystemBackend
from .seatbelt import SeatbeltBackend

_LARGE_TOOL_RESULTS_ROUTE = "/large_tool_results/"


def _canonical_paths(paths: Iterable[str | Path]) -> tuple[Path, ...]:
    """Return unique existing filesystem paths in canonical form."""
    canonical: list[Path] = []
    for path in paths:
        resolved = Path(path).expanduser().resolve()
        if resolved.exists() and resolved not in canonical:
            canonical.append(resolved)
    return tuple(canonical)


def _canonical_directories(paths: Iterable[str | Path]) -> tuple[Path, ...]:
    """Return unique existing directories in canonical form."""
    return tuple(path for path in _canonical_paths(paths) if path.is_dir())


def build_agent_backend(
    workspace: str | Path,
    sandbox_state: str | Path,
    tmp_dir: str | Path,
    uv_cache_dir: str | Path,
    *,
    readable_roots: Iterable[str | Path] = (),
    writable_roots: Iterable[str | Path] = (),
    shell_env: Mapping[str, str] | None = None,
) -> CompositeBackend:
    """Build and validate the manager's platform-specific DeepAgents backend."""
    workspace_path = Path(workspace).expanduser().resolve()
    sandbox_state_path = Path(sandbox_state).expanduser().resolve()
    sandbox_home = sandbox_state_path / "home"
    temp_path = Path(tmp_dir).expanduser().resolve()
    uv_cache_path = Path(uv_cache_dir).expanduser().resolve()
    large_tool_results_path = sandbox_state_path / "large_tool_results"

    # Prepare private writable locations before the sandbox resolves its policy.
    for path in (sandbox_state_path, sandbox_home, temp_path, uv_cache_path, large_tool_results_path):
        path.mkdir(mode=0o700, parents=True, exist_ok=True)

    # Prefer the project's uv environment without exposing the harness environment.
    virtual_env = workspace_path / ".venv"
    workspace_python = virtual_env / "bin" / "python"
    if not workspace_python.is_file():
        raise RuntimeError(f"Workspace uv environment is missing its Python executable: {workspace_python}")
    readable_paths = _canonical_paths(readable_roots)
    writable_paths = _canonical_directories(
        (sandbox_state_path, *writable_roots, large_tool_results_path)
    )

    # Override stateful paths while preserving the explicitly supplied host environment.
    system = platform.system()
    environment = dict(shell_env or {})
    inherited_path = environment.get("PATH", "")
    runtime_paths = [str(virtual_env / "bin")]
    if system == "Darwin":
        runtime_paths.append("/Library/Developer/CommandLineTools/usr/bin")
    runtime_paths.append(inherited_path)
    environment["PATH"] = os.pathsep.join(
        path for path in runtime_paths if path
    )
    environment.update(
        {
            "HOME": str(sandbox_home),
            "TMPDIR": str(temp_path),
            "UV_CACHE_DIR": str(uv_cache_path),
            "VIRTUAL_ENV": str(virtual_env),
        }
    )

    backend_type: type[BwrapBackend] | type[SeatbeltBackend]
    if system == "Darwin":
        backend_type = SeatbeltBackend
    elif system == "Linux":
        backend_type = BwrapBackend
    else:
        raise RuntimeError("Inventory Agent requires WSL2 when running on Windows")

    shell_backend = backend_type(
        workspace_dir=workspace_path,
        readable_roots=readable_paths,
        writable_roots=writable_paths,
        env=environment,
        network=True,
    )
    shell_backend.validate_runtime()

    # Keep everything below writable roots writable, including runtime paths inside the workspace.
    writable_route_paths = (workspace_path, *writable_paths)
    read_only_route_paths = tuple(
        path
        for path in readable_paths
        if path.is_dir()
        and not any(path == writable or path.is_relative_to(writable) for writable in writable_route_paths)
    )

    # Give file tools matching physical routes with the same permissions as shell commands.
    routes: dict[str, BackendProtocol] = {
        f"{path}/": FilesystemBackend(root_dir=path, virtual_mode=True)
        for path in writable_route_paths
    }
    routes.update(
        {
            f"{path}/": ReadOnlyFilesystemBackend(root_dir=path, virtual_mode=True)
            for path in read_only_route_paths
        }
    )
    large_tool_results_backend = FilesystemBackend(root_dir=large_tool_results_path, virtual_mode=True)
    routes[f"{large_tool_results_path}/"] = large_tool_results_backend
    routes[_LARGE_TOOL_RESULTS_ROUTE] = large_tool_results_backend
    routes[f"{workspace_path}/"] = shell_backend
    return CompositeBackend(
        default=shell_backend,
        routes=routes,
        artifacts_root=str(sandbox_state_path),
    )
