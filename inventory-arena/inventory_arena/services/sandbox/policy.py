# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the OpenShell policy for one subagent's sandbox.

Network access is deny by default. Every sandbox may read the npm registry and
PyPI, since the adapters start with ``npx -y`` and coding work installs packages;
that lets a sandboxed agent download any package from them. Codex and Claude Code
sandboxes may also reach their model service, so a login saved in the sandbox
works without a provider; providers add their own rules. A sandbox whose stage
uses an MCP endpoint may reach only that path on Arena's API, which OpenShell's
supervisor reaches on the host's loopback address as ``host.openshell.internal``.

Rules match any binary (``/**``), because adapters started with ``npx`` run from
the npm cache under ``/sandbox`` rather than from fixed paths.

Landlock is a hard requirement, so a host without it cannot start the sandbox
and the sandbox counts as unavailable. Unverified against a gateway: the
``access`` shorthand and binary glob, and Landlock with these path lists. The
judge endpoint's exact-path rule was checked against a real 0.1.8 sandbox.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

import yaml

MCP_PATHS: Final = {"judge": "/mcp-judge/", "manager": "/mcp/"}
_ENDPOINT_METHODS: Final = ("DELETE", "GET", "POST")
_HTTPS_PORT: Final = 443
PACKAGE_REGISTRIES: Final = ("registry.npmjs.org", "pypi.org", "files.pythonhosted.org")
MODEL_HOSTS: Final[dict[str, tuple[str, ...]]] = {
    "codex": ("api.openai.com", "auth.openai.com", "chatgpt.com", "ab.chatgpt.com"),
    "claude-code": ("api.anthropic.com",),
}
# Model-service paths each preset opens as a WebSocket. OpenShell refuses an HTTP upgrade on a REST endpoint, so each
# gets a WebSocket endpoint of its own, which the proxy selects by its more specific path. Codex streams its responses
# over these and falls back to HTTPS when the upgrade is refused.
MODEL_WEBSOCKETS: Final[dict[str, tuple[tuple[str, str], ...]]] = {
    "codex": (("chatgpt.com", "/backend-api/codex/responses"), ("api.openai.com", "/v1/responses")),
}
SYSTEM_READ_ONLY_PATHS: Final = (
    "/bin", "/dev/random", "/dev/urandom", "/dev/zero", "/etc", "/lib", "/lib64", "/opt", "/proc", "/sbin", "/sys",
    "/usr",
)
# Shared memory for multiprocessing, and terminals for agents' shell tools.
SYSTEM_READ_WRITE_PATHS: Final = ("/dev/null", "/dev/ptmx", "/dev/pts", "/dev/shm", "/tmp")


# Where a sandbox reaches the host's loopback address, through OpenShell's supervisor.
HOST_ALIAS: Final = "host.openshell.internal"


def mcp_url(port: int, endpoint: str) -> str:
    """Return the MCP endpoint's URL as a sandbox reaches it on the API's port."""
    return f"http://{HOST_ALIAS}:{port}{MCP_PATHS[endpoint]}"


def build_policy(
    *,
    read_only: Sequence[str],
    read_write: Sequence[str],
    model_hosts: Sequence[str],
    mcp_port: int,
    endpoint: str | None = None,
    model_websockets: Sequence[tuple[str, str]] = (),
    endpoints: Sequence[Mapping[str, str | int]] = (),
    uid: int,
    gid: int,
) -> str:
    """Return the policy YAML for one sandbox.

    ``read_only`` and ``read_write`` are the sandbox paths beyond the system defaults.
    Keep these path roots aligned with the sandbox's bind mounts: allowing a parent
    directory also allows its descendants, so excluded project paths must not sit
    beneath any listed read-only path.
    Processes run as ``uid`` and ``gid``, the host user, so files written to mounted
    project directories keep the user's ownership. ``mcp_port`` is the API's port,
    used only when the stage selects an MCP endpoint. ``endpoints`` are the
    configured ``hosts`` and ``model_hosts``, as OpenShell policy endpoints.
    """
    if uid < 1 or gid < 1:
        raise ValueError("sandbox processes must not run as root")
    for path in (*read_only, *read_write):
        if not path.startswith("/") or "\0" in path or "\n" in path:
            raise ValueError("policy paths must be absolute paths on one line")
    network: dict[str, object] = {
        "package_registries": {
            "endpoints": [
                {
                    "host": host,
                    "port": _HTTPS_PORT,
                    "protocol": "rest",
                    "access": "read-only",
                    "enforcement": "enforce",
                    # Scoped npm packages are fetched as @scope%2fname.
                    **({"allow_encoded_slash": True} if host == "registry.npmjs.org" else {}),
                }
                for host in PACKAGE_REGISTRIES
            ],
            "binaries": _any_binary(),
        }
    }
    if model_hosts:
        network["model_service"] = {
            "endpoints": [
                {
                    "host": host,
                    "port": _HTTPS_PORT,
                    "protocol": "rest",
                    "access": "read-write",
                    "enforcement": "enforce",
                }
                for host in model_hosts
            ]
            + [
                {
                    "host": host,
                    "port": _HTTPS_PORT,
                    "path": path,
                    "protocol": "websocket",
                    "access": "read-write",
                    "enforcement": "enforce",
                }
                for host, path in model_websockets
            ],
            "binaries": _any_binary(),
        }
    if endpoints:
        network["configured_hosts"] = {
            "endpoints": [dict(endpoint) for endpoint in endpoints],
            "binaries": _any_binary(),
        }
    if endpoint is not None:
        if not 1 <= mcp_port <= 65535:
            raise ValueError("the MCP endpoint's port must be between 1 and 65535")
        network[f"arena_{endpoint}_endpoint"] = {
            "endpoints": [
                {
                    "host": HOST_ALIAS,
                    "port": mcp_port,
                    "protocol": "rest",
                    "enforcement": "enforce",
                    "rules": [
                        {"allow": {"method": method, "path": MCP_PATHS[endpoint]}} for method in _ENDPOINT_METHODS
                    ],
                }
            ],
            "binaries": _any_binary(),
        }
    document: dict[str, object] = {
        "version": 1,
        "filesystem_policy": {
            "include_workdir": False,
            "read_only": sorted({*SYSTEM_READ_ONLY_PATHS, *read_only}),
            "read_write": sorted({*SYSTEM_READ_WRITE_PATHS, *read_write}),
        },
        # A host without Landlock makes the sandbox fail to start, which Arena treats as unavailable.
        "landlock": {"compatibility": "hard_requirement"},
        "process": {"run_as_user": str(uid), "run_as_group": str(gid)},
        "network_policies": network,
    }
    return "# Generated by Arena. Do not edit; Arena rewrites it when it creates the sandbox.\n" + str(
        yaml.safe_dump(document, sort_keys=False, default_flow_style=False)
    )


def _any_binary() -> list[dict[str, str]]:
    """Return a new rule that matches any binary; a new list each time, so the YAML has no aliases."""
    return [{"path": "/**"}]
