"""Bubblewrap-backed DeepAgents shell backend for Linux and WSL2."""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterable
from pathlib import Path

from ._sandbox import DEFAULT_EXECUTE_TIMEOUT, DEFAULT_MAX_OUTPUT_BYTES, SandboxedShellBackend

_DEFAULT_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
class BwrapBackend(SandboxedShellBackend):
    """DeepAgents backend that contains Linux commands with bubblewrap."""

    sandbox_name = "bwrap"

    def __init__(
        self,
        workspace_dir: str | Path,
        *,
        readable_roots: Iterable[str | Path] = (),
        writable_roots: Iterable[str | Path] = (),
        bwrap_path: str | Path | None = None,
        timeout: int = DEFAULT_EXECUTE_TIMEOUT,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        env: dict[str, str] | None = None,
        inherit_env: bool = False,
        network: bool = True,
    ) -> None:
        """Initialize the shared policy and required bubblewrap executable."""
        super().__init__(
            workspace_dir,
            readable_roots=readable_roots,
            writable_roots=writable_roots,
            timeout=timeout,
            max_output_bytes=max_output_bytes,
            env=env,
            inherit_env=inherit_env,
            network=network,
        )
        executable = Path(bwrap_path) if bwrap_path is not None else None
        if executable is None:
            located = shutil.which("bwrap")
            executable = Path(located) if located else None
        if executable is None or not executable.exists() or not os.access(executable, os.X_OK):
            raise RuntimeError("Bubblewrap is required but an executable 'bwrap' was not found")
        self._bwrap_path = executable.resolve()

    def _launcher_env(self) -> dict[str, str]:
        """Expose only PATH to the bubblewrap launcher itself."""
        return {"PATH": self._env.get("PATH", _DEFAULT_PATH)}

    def _build_argv(self, command: str) -> list[str]:
        """Build a same-path bubblewrap mount namespace for one command."""
        args = [
            str(self._bwrap_path),
            "--die-with-parent",
            "--new-session",
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--unshare-cgroup",
            "--tmpfs",
            "/",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--dir",
            "/run",
            "--dir",
            "/var",
        ]
        if not self._network:
            args.append("--unshare-net")

        # Mount only reviewed read roots into the otherwise empty namespace.
        for path in self.readable_roots:
            self._append_bind(args, path, writable=False)

        # Recreate merged-/usr compatibility links after mounting their targets.
        for path in (Path("/bin"), Path("/sbin"), Path("/lib"), Path("/lib64")):
            if path.is_symlink():
                args.extend(["--symlink", os.readlink(path), str(path)])

        # Overlay reviewed writable roots after read-only parent mounts.
        for path in self.writable_roots:
            self._append_bind(args, path, writable=True)

        # Clear the inherited environment inside the namespace, then restore the configured map.
        args.append("--clearenv")
        for key, value in sorted(self._env.items()):
            if "\x00" not in key and "\x00" not in value:
                args.extend(["--setenv", key, value])
        args.extend(["--chdir", str(self.workspace_dir), "/bin/bash", "-c", command])
        return args

    def _append_bind(self, args: list[str], path: Path, *, writable: bool) -> None:
        """Bind one allowed path to the identical path inside the namespace."""
        self._append_parent_dirs(args, path)
        args.extend(["--bind" if writable else "--ro-bind", str(path), str(path)])

    def _append_parent_dirs(self, args: list[str], path: Path) -> None:
        """Create namespace parent directories before adding a same-path bind."""
        parents: list[Path] = []
        parent = path.parent
        while parent != parent.parent:
            parents.append(parent)
            parent = parent.parent
        for item in reversed(parents):
            args.extend(["--dir", str(item)])
