"""Seatbelt-backed DeepAgents shell backend for macOS."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from ._sandbox import DEFAULT_EXECUTE_TIMEOUT, DEFAULT_MAX_OUTPUT_BYTES, SandboxedShellBackend

_SEATBELT_EXECUTABLE = Path("/usr/bin/sandbox-exec")

# This closed-by-default baseline follows Codex's public macOS Seatbelt policy.
_SEATBELT_BASE_POLICY = """
(version 1)
(deny default)
(allow process-exec)
(allow process-fork)
(allow signal (target same-sandbox))
(allow process-info* (target same-sandbox))
; Processes must resolve their working directory without gaining access to any
; root-level subtree.
(allow file-read* file-test-existence (literal "/"))
; Resolve standard macOS compatibility symlinks without exposing their targets.
(allow file-read-metadata file-test-existence
  (literal "/etc")
  (literal "/tmp")
  (literal "/var")
  (literal "/private/etc/localtime"))
; Permit the standard null and zero devices used by shell tools.
(allow file-read* file-test-existence file-write-data
  (literal "/dev/null")
  (literal "/dev/zero"))
(allow sysctl-read)
(allow sysctl-write (sysctl-name "kern.grade_cputype"))
(allow iokit-open (iokit-registry-entry-class "RootDomainUserClient"))
(allow ipc-posix-sem)
(allow ipc-posix-shm-read-data ipc-posix-shm-write-create ipc-posix-shm-write-unlink
  (ipc-posix-name-regex #"^/__KMP_REGISTERED_LIB_[0-9]+$"))
(allow mach-lookup
  (global-name "com.apple.PowerManagement.control")
  (global-name "com.apple.system.opendirectoryd.libinfo")
  (global-name "com.apple.cfprefsd.daemon")
  (global-name "com.apple.cfprefsd.agent")
  (local-name "com.apple.cfprefsd.agent"))
(allow user-preference-read)
(allow pseudo-tty)
(allow file-read* file-write* file-ioctl (literal "/dev/ptmx"))
(allow file-ioctl (regex #"^/dev/ttys[0-9]+"))
""".strip()

_SEATBELT_NETWORK_POLICY = """
(allow network-outbound)
(allow network-inbound)
(allow system-socket
  (require-all
    (socket-domain AF_SYSTEM)
    (socket-protocol 2)))
(allow mach-lookup
  (global-name "com.apple.bsd.dirhelper")
  (global-name "com.apple.system.opendirectoryd.membership")
  (global-name "com.apple.SecurityServer")
  (global-name "com.apple.networkd")
  (global-name "com.apple.ocspd")
  (global-name "com.apple.trustd.agent")
  (global-name "com.apple.SystemConfiguration.DNSConfiguration")
  (global-name "com.apple.SystemConfiguration.configd"))
(allow sysctl-read (sysctl-name-regex #"^net.routetable"))
""".strip()


def _quote_sbpl(value: str) -> str:
    """Escape one path for a literal SBPL string."""
    return value.replace("\\", "\\\\").replace('"', '\\"')


class SeatbeltBackend(SandboxedShellBackend):
    """DeepAgents backend that contains macOS commands with Seatbelt."""

    sandbox_name = "seatbelt"

    def __init__(
        self,
        workspace_dir: str | Path,
        *,
        readable_roots: Iterable[str | Path] = (),
        writable_roots: Iterable[str | Path] = (),
        sandbox_exec_path: str | Path = _SEATBELT_EXECUTABLE,
        timeout: int = DEFAULT_EXECUTE_TIMEOUT,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        env: dict[str, str] | None = None,
        inherit_env: bool = False,
        network: bool = True,
    ) -> None:
        """Initialize the shared policy and required sandbox-exec executable."""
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
        executable = Path(sandbox_exec_path)
        if not executable.exists() or not os.access(executable, os.X_OK):
            raise RuntimeError(f"Seatbelt requires an executable sandbox-exec at {executable}")
        self._sandbox_exec_path = executable.resolve()

    def _build_argv(self, command: str) -> list[str]:
        """Build a Seatbelt command using the canonical shared path policy."""
        policy_parts = [_SEATBELT_BASE_POLICY]
        policy_parts.extend(self._ancestor_metadata_rules(self.readable_roots))
        policy_parts.extend(self._access_rules("file-read*", self.readable_roots))
        policy_parts.extend(self._access_rules("file-write*", self.writable_roots))
        if self._network:
            policy_parts.append(_SEATBELT_NETWORK_POLICY)
        policy = "\n".join(policy_parts)
        return [
            str(self._sandbox_exec_path),
            "-p",
            policy,
            "/bin/bash",
            "-c",
            command,
        ]

    def _access_rules(self, operation: str, paths: tuple[Path, ...]) -> list[str]:
        """Render one exact-root Seatbelt rule per canonical path."""
        return [
            (
                f'({operation.replace("file-", "allow file-")} '
                f'({"subpath" if path.is_dir() else "literal"} "{_quote_sbpl(str(path))}"))'
            )
            for path in paths
        ]

    def _ancestor_metadata_rules(self, paths: tuple[Path, ...]) -> list[str]:
        """Allow traversal metadata for parents without exposing their contents."""
        ancestors: list[Path] = []
        for path in paths:
            for ancestor in reversed(path.parents):
                if ancestor != Path("/") and ancestor not in ancestors:
                    ancestors.append(ancestor)
        return [
            f'(allow file-read-metadata file-test-existence (literal "{_quote_sbpl(str(path))}"))'
            for path in ancestors
        ]
