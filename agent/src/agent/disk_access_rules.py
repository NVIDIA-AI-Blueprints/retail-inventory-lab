"""Define the manager sandbox's complete host filesystem access policy."""

from __future__ import annotations

import platform
from dataclasses import dataclass
from pathlib import Path

from ..config import SandboxConfig

_MACOS_READ_ONLY_ROOTS = (
    Path("/bin"),
    Path("/usr/bin"),
    Path("/usr/lib"),
    Path("/usr/share/terminfo"),
    Path("/System/Library"),
    Path("/Library/Developer/CommandLineTools"),
    Path("/private/etc"),
    Path("/opt/homebrew"),
)
_LINUX_READ_ONLY_ROOTS = (
    Path("/usr"),
    Path("/bin"),
    Path("/sbin"),
    Path("/lib"),
    Path("/lib64"),
    Path("/usr/local/bin"),
    Path("/usr/local/lib"),
    Path("/etc"),
)


@dataclass(frozen=True)
class DiskAccessRules:
    """Canonical read-only and read/write roots for the manager sandbox."""

    read_only: tuple[Path, ...]
    read_write: tuple[Path, ...]
    git_config: Path | None
    user_config: Path | None


def create_disk_access_rules(
    workspace: str | Path,
    agent_root: str | Path,
    installed_skills: str | Path,
    sandbox_state: str | Path,
    sandbox_config: SandboxConfig,
) -> DiskAccessRules:
    """Create the manager's complete platform-specific disk access rules."""
    workspace_path = Path(workspace).expanduser().resolve()
    agent_root_path = Path(agent_root).expanduser().resolve()
    installed_skills_path = Path(installed_skills).expanduser().resolve()
    sandbox_state_path = Path(sandbox_state).expanduser().resolve()
    git_config = _user_git_config()
    user_config = _user_config_dir()

    # Keep project data writable and honor the user's explicit XDG configuration access.
    read_write = _unique_paths(
        (
            workspace_path,
            sandbox_state_path,
            *((user_config,) if user_config is not None else ()),
            *sandbox_config.read_write_mounts,
        )
    )

    # Read only the exact uv base Python, harness profile, installed skills, and OS runtime.
    read_only_candidates = (
        agent_root_path,
        installed_skills_path,
        *((git_config,) if git_config is not None else ()),
        _workspace_base_python(workspace_path),
        *_platform_runtime_roots(),
        *sandbox_config.read_only_mounts,
    )
    read_only = tuple(
        path
        for path in _unique_paths(read_only_candidates)
        if path.exists() and not any(path == writable or path.is_relative_to(writable) for writable in read_write)
    )
    return DiskAccessRules(
        read_only=read_only,
        read_write=read_write,
        git_config=git_config,
        user_config=user_config,
    )


def _user_git_config() -> Path | None:
    """Return the user's global Git configuration when it exists."""
    config_path = Path.home() / ".gitconfig"
    return config_path.resolve() if config_path.is_file() else None


def _user_config_dir() -> Path | None:
    """Return the user's XDG configuration directory when it exists."""
    config_path = Path.home() / ".config"
    return config_path.resolve() if config_path.is_dir() else None


def _workspace_base_python(workspace: Path) -> Path:
    """Return the base Python root declared by the workspace uv environment."""
    config_path = workspace / ".venv" / "pyvenv.cfg"
    if not config_path.is_file():
        raise RuntimeError(f"Workspace uv environment configuration does not exist: {config_path}")

    home_value: str | None = None
    for line in config_path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator and key.strip() == "home":
            home_value = value.strip()
            break
    if not home_value:
        raise RuntimeError(f"Workspace uv environment configuration has no home value: {config_path}")

    home = Path(home_value).expanduser()
    if not home.is_absolute():
        raise RuntimeError(f"Workspace uv environment home must be absolute: {home_value}")
    resolved_home = home.resolve()
    if not resolved_home.is_dir():
        raise RuntimeError(f"Workspace uv environment home is not a directory: {resolved_home}")
    return resolved_home.parent


def _platform_runtime_roots() -> tuple[Path, ...]:
    """Return existing base operating-system roots for this platform."""
    system = platform.system()
    candidates: tuple[Path, ...]
    if system == "Darwin":
        candidates = _MACOS_READ_ONLY_ROOTS
    elif system == "Linux":
        candidates = _LINUX_READ_ONLY_ROOTS
    else:
        raise RuntimeError("Inventory Agent requires WSL2 when running on Windows")
    return tuple(path.resolve() for path in candidates if path.is_dir())


def _unique_paths(paths: tuple[str | Path, ...]) -> tuple[Path, ...]:
    """Resolve and deduplicate paths while preserving policy order."""
    unique: list[Path] = []
    for path in paths:
        resolved = Path(path).expanduser().resolve()
        if resolved not in unique:
            unique.append(resolved)
    return tuple(unique)
