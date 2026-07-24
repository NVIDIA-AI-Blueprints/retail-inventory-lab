"""Shared DeepAgents shell execution contract for platform sandboxes."""

from __future__ import annotations

import os
import shlex
import subprocess
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path

from deepagents.backends.filesystem import FilesystemBackend
from deepagents.backends.protocol import ExecuteResponse, SandboxBackendProtocol

DEFAULT_EXECUTE_TIMEOUT = 120
DEFAULT_MAX_OUTPUT_BYTES = 100_000


def _resolved_paths(paths: Iterable[str | Path]) -> tuple[Path, ...]:
    """Resolve and deduplicate existing sandbox paths."""
    result: list[Path] = []
    for path in paths:
        resolved = Path(path).expanduser().resolve()
        if resolved.exists() and resolved not in result:
            result.append(resolved)
    return tuple(result)


class SandboxedShellBackend(FilesystemBackend, SandboxBackendProtocol, ABC):
    """Shared file and command behavior for OS-enforced shell sandboxes."""

    sandbox_name: str

    def __init__(
        self,
        workspace_dir: str | Path,
        *,
        readable_roots: Iterable[str | Path] = (),
        writable_roots: Iterable[str | Path] = (),
        timeout: int = DEFAULT_EXECUTE_TIMEOUT,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        env: dict[str, str] | None = None,
        inherit_env: bool = False,
        network: bool = True,
    ) -> None:
        """Initialize the shared filesystem, environment, and execution limits."""
        if timeout <= 0:
            raise ValueError(f"timeout must be positive, got {timeout}")
        if max_output_bytes <= 0:
            raise ValueError(f"max_output_bytes must be positive, got {max_output_bytes}")

        self._workspace_dir = Path(workspace_dir).expanduser().resolve()
        super().__init__(root_dir=self._workspace_dir, virtual_mode=True, max_file_size_mb=10)

        # Keep one canonical policy input so every platform exposes the same roots.
        self._writable_roots = _resolved_paths((self._workspace_dir, *writable_roots))
        self._readable_roots = _resolved_paths((*self._writable_roots, *readable_roots))
        self._default_timeout = timeout
        self._max_output_bytes = max_output_bytes
        self._network = network
        self._sandbox_id = f"{self.sandbox_name}-{uuid.uuid4().hex[:8]}"

        # Preserve current LocalShellBackend environment behavior during the backend migration.
        base_env = os.environ.copy() if inherit_env else {}
        if env:
            base_env.update(env)
        base_env["PWD"] = str(self._workspace_dir)
        self._env = {str(key): str(value) for key, value in base_env.items()}

    @property
    def id(self) -> str:
        """Return a short identifier for this backend instance."""
        return self._sandbox_id

    @property
    def workspace_dir(self) -> Path:
        """Return the physical workspace root."""
        return self._workspace_dir

    @property
    def readable_roots(self) -> tuple[Path, ...]:
        """Return the canonical readable roots."""
        return self._readable_roots

    @property
    def writable_roots(self) -> tuple[Path, ...]:
        """Return the canonical writable roots."""
        return self._writable_roots

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """Run a shell command under the platform sandbox."""
        if not command or not isinstance(command, str):
            return ExecuteResponse(
                output="Error: Command must be a non-empty string.",
                exit_code=1,
                truncated=False,
            )

        effective_timeout = timeout if timeout is not None else self._default_timeout
        if effective_timeout <= 0:
            raise ValueError(f"timeout must be positive, got {effective_timeout}")

        try:
            result = subprocess.run(
                self._build_argv(command),
                check=False,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                text=True,
                timeout=effective_timeout,
                env=self._launcher_env(),
                cwd=self._workspace_dir,
            )
        except subprocess.TimeoutExpired:
            if timeout is not None:
                message = (
                    f"Error: Command timed out after {effective_timeout} seconds (custom timeout). "
                    "The command may be stuck or require more time."
                )
            else:
                message = (
                    f"Error: Command timed out after {effective_timeout} seconds. "
                    "For long-running commands, re-run using the timeout parameter."
                )
            return ExecuteResponse(output=message, exit_code=124, truncated=False)
        except Exception as exc:
            return ExecuteResponse(
                output=f"Error executing command ({type(exc).__name__}): {exc}",
                exit_code=1,
                truncated=False,
            )

        # Normalize subprocess output once so platform adapters cannot drift.
        output_parts: list[str] = []
        if result.stdout:
            output_parts.append(result.stdout)
        if result.stderr:
            output_parts.extend(f"[stderr] {line}" for line in result.stderr.strip().split("\n"))
        output = "\n".join(output_parts) if output_parts else "<no output>"

        truncated = False
        if len(output) > self._max_output_bytes:
            output = f"{output[: self._max_output_bytes]}\n\n... Output truncated at {self._max_output_bytes} bytes."
            truncated = True
        if result.returncode != 0:
            output = f"{output.rstrip()}\n\nExit code: {result.returncode}"

        return ExecuteResponse(output=output, exit_code=result.returncode, truncated=truncated)

    def open_shell(self) -> int:
        """Attach an interactive user shell to the sandbox."""
        shell = Path(self._env.get("SHELL", "/bin/bash")).expanduser()
        if not shell.is_absolute() or not shell.is_file() or not os.access(shell, os.X_OK):
            raise RuntimeError(f"Interactive shell is not executable: {shell}")

        result = subprocess.run(
            self._build_argv(f"exec {shlex.quote(str(shell))} -i"),
            check=False,
            env=self._launcher_env(),
            cwd=self._workspace_dir,
        )
        return result.returncode

    def validate_runtime(self) -> None:
        """Fail startup when the platform sandbox cannot execute a command."""
        result = self.execute("true")
        if result.exit_code == 0:
            return
        detail = result.output.strip() or f"exit code {result.exit_code}"
        raise RuntimeError(f"{self.sandbox_name} sandbox validation failed: {detail}")

    @abstractmethod
    def _build_argv(self, command: str) -> list[str]:
        """Build the platform sandbox command."""

    def _launcher_env(self) -> dict[str, str]:
        """Return the environment for the sandbox launcher process."""
        return self._env
