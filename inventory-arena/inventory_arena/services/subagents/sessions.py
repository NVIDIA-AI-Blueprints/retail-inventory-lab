# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Working directories, Arena MCP credentials, and release of isolated sessions.

A run of an isolated backend works in a new directory under
``<AGENT_ROOT>/<subagent>-sessions`` and, when the backend names an Arena MCP
endpoint, reaches it with a credential that exists only in memory. The
credential is revoked, and the session and its directory are released, when
the run ends, on shutdown, or at the next reconciliation.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import secrets
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from ... import config as arena_config
from .backends import SubagentBackend, SubagentMcpServer
from .models import TERMINAL_SUBAGENT_JOB_STATUSES, SubagentJob

ARENA_TOKEN_HEADER = "X-Arena-Token"
"""HTTP header that carries an isolated run's Arena MCP credential."""

_LOGGER = logging.getLogger(__name__)
# Only directories with this prefix directly inside a session root are ever deleted.
_SESSION_DIR_PREFIX = "run-"


@dataclass(frozen=True, slots=True)
class IsolatedSession:
    """What one isolated run starts its session with."""

    directory: Path
    mcp_servers: tuple[SubagentMcpServer, ...] = ()
    token: str | None = None


class IsolatedSessions:
    """Own the credentials and working directories of isolated runs.

    Raw credentials are never kept: a run's credential is stored as a hash
    that maps to its run ID until the run is released.
    """

    def __init__(self, arena_mcp_urls: Mapping[str, str] | None = None) -> None:
        self._arena_mcp_urls: dict[str, str] = dict(arena_mcp_urls or {})
        self._credentials: dict[str, str] = {}
        self._cleanup_tasks: set[asyncio.Task[None]] = set()

    def open(self, subagent_name: str, backend: SubagentBackend, metadata: dict[str, object]) -> IsolatedSession:
        """Create a run's directory and, when its backend names an Arena MCP endpoint, its server and credential.

        The injected server gets a name of its own, recorded in ``metadata`` as
        ``arena_mcp_server``, that no server from the agent's configuration can take.
        """
        servers: tuple[SubagentMcpServer, ...] = ()
        token: str | None = None
        if backend.arena_mcp is not None:
            url = self._arena_mcp_urls.get(backend.arena_mcp)
            if url is None:
                raise RuntimeError(
                    f"Subagent {subagent_name} needs Arena's {backend.arena_mcp} MCP endpoint, "
                    "whose URL is not configured."
                )
            token = secrets.token_urlsafe(32)
            server_name = f"arena_{backend.arena_mcp}_{secrets.token_hex(4)}"
            metadata["arena_mcp_server"] = server_name
            servers = (SubagentMcpServer(name=server_name, url=url, headers=((ARENA_TOKEN_HEADER, token),)),)
        return IsolatedSession(directory=_create_session_dir(subagent_name), mcp_servers=servers, token=token)

    def grant(self, session: IsolatedSession, run_id: str) -> None:
        """Let a session's credential resolve to its run."""
        if session.token is not None:
            self._credentials[_token_key(session.token)] = run_id

    def resolve(self, token: str | None) -> str | None:
        """Return the run that a credential was granted to, if it has not been revoked."""
        return self._credentials.get(_token_key(token)) if token else None

    def revoke(self, run_id: str) -> None:
        """Forget a run's credentials, so they no longer resolve."""
        for token_key in [key for key, owner in self._credentials.items() if owner == run_id]:
            del self._credentials[token_key]

    def release(self, backend: SubagentBackend | None, job: SubagentJob) -> asyncio.Task[None] | None:
        """Revoke a run's credential now and release its isolated session and directory next.

        Jobs without a session directory own no isolated resources. Returns the
        cleanup task, which callers may await.
        """
        self.revoke(job.run_id)
        if job.session_dir is None:
            return None
        cleanup = asyncio.create_task(self.release_session(backend, job.subagent, job.thread_id, job.session_dir))
        self._cleanup_tasks.add(cleanup)
        cleanup.add_done_callback(self._cleanup_tasks.discard)
        return cleanup

    async def release_session(
        self, backend: SubagentBackend | None, subagent_name: str, thread_id: str | None, session_dir: str | Path,
    ) -> None:
        """Release an isolated session in its backend, then delete its working directory."""
        if backend is not None and thread_id is not None:
            try:
                await backend.release(thread_id)
            except Exception:
                _LOGGER.warning("Unable to release session %s of subagent %s.", thread_id, subagent_name, exc_info=True)
        _remove_session_dir(subagent_name, session_dir)

    async def wait(self) -> None:
        """Wait for scheduled releases; their failures are already logged."""
        if self._cleanup_tasks:
            await asyncio.gather(*tuple(self._cleanup_tasks), return_exceptions=True)

    @staticmethod
    def remove_leftovers(jobs: Iterable[SubagentJob]) -> None:
        """Delete session directories that ended runs recorded, such as those left by a crash."""
        for job in jobs:
            if job.session_dir is not None and job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
                _remove_session_dir(job.subagent, job.session_dir)


def _token_key(token: str) -> str:
    """Return the lookup key for a credential, so the raw value is never kept."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _session_root(subagent_name: str) -> Path:
    """Return the resolved Arena-owned directory that holds a subagent's isolated session directories.

    It is ``<AGENT_ROOT>/<subagent>-sessions``, private to this user, so
    agents whose sandboxes can write the project, /tmp, or $TMPDIR cannot
    place files in another run's working directory.
    """
    return Path(os.path.realpath(Path(arena_config.AGENT_ROOT) / f"{subagent_name}-sessions"))


def _create_session_dir(subagent_name: str) -> Path:
    """Create a private, empty working directory for one isolated session."""
    root = _session_root(subagent_name)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.stat().st_mode & 0o077:
        root.chmod(0o700)
    return Path(os.path.realpath(tempfile.mkdtemp(prefix=_SESSION_DIR_PREFIX, dir=root)))


def _remove_session_dir(subagent_name: str, session_dir: str | Path) -> None:
    """Delete an isolated session directory that Arena created, refusing every other path.

    Paths come from job records, which can be edited, so only a real
    directory with Arena's prefix directly inside the subagent's session root
    under ``AGENT_ROOT``, and owned by this user, is ever removed.
    """
    path = Path(session_dir)
    if not os.path.lexists(path):
        return
    root = _session_root(subagent_name)
    if (
        not path.is_absolute()
        or root.parent != Path(os.path.realpath(arena_config.AGENT_ROOT))
        or path.parent != root
        or not path.name.startswith(_SESSION_DIR_PREFIX)
        or path.is_symlink()
        or not path.is_dir()
    ):
        _LOGGER.warning("Refusing to remove a session directory that Arena did not create: %s", path)
        return
    try:
        if path.stat().st_uid != os.getuid():
            _LOGGER.warning("Refusing to remove a session directory owned by another user: %s", path)
            return
        shutil.rmtree(path)
    except FileNotFoundError:
        return
    except OSError:
        _LOGGER.warning("Unable to remove session directory %s.", path, exc_info=True)
