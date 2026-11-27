# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the complete network and filesystem policy for one sandboxed run.

The policy is deny by default. Model access comes from the attached providers,
whose rules OpenShell composes itself, so Arena writes no provider rules and
the provider names appear only in a header comment (which changes the hash).
The judge alone gets one Arena endpoint, the bridge listener at its exact
``/mcp-judge/`` path, with the methods the streamable-HTTP transport uses.
The developer gets no Arena endpoint.

Both roles also get the package registries on port 443 (the npm registry and
PyPI, with its file host), with GET and HEAD on any path. The agent adapters
are launched with ``npx -y``, and coding work needs packages, so these hosts are
allowed for the developer and the judge alike. The consequence is that a sandboxed
agent can download any package from these registries, and that is accepted.

Unverified: that OpenShell matches ``protocol: rest`` rules on the exact path
as written here, that the glob path ``/**`` matches every path on a registry,
that the endpoint hosts and port are reachable from the sandbox, and that the
registries serve the packages these adapters need over these rules. Nothing was
validated against a running sandbox or the real registries.
"""

from __future__ import annotations

import hashlib
import ipaddress
import re
from collections.abc import Sequence
from dataclasses import dataclass

import yaml

from .mounts import Mount, Role

JUDGE_ENDPOINT_PATH = "/mcp-judge/"
ARENA_NETWORK_POLICY = "arena_mcp"
ENDPOINT_METHODS = ("DELETE", "GET", "POST")
PACKAGE_REGISTRY_NETWORK_POLICY = "package_registries"
PACKAGE_REGISTRY_HOSTS = ("registry.npmjs.org", "pypi.org", "files.pythonhosted.org")
PACKAGE_REGISTRY_PORT = 443
PACKAGE_REGISTRY_METHODS = ("GET", "HEAD")
PACKAGE_REGISTRY_PATH = "/**"
SYSTEM_READ_ONLY_PATHS = (
    "/bin",
    "/dev/random",
    "/dev/urandom",
    "/dev/zero",
    "/etc",
    "/lib",
    "/lib64",
    "/opt",
    "/proc",
    "/sbin",
    "/sys",
    "/usr",
)
SYSTEM_READ_WRITE_PATHS = ("/dev/null", "/tmp")
_PROVIDER_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")


@dataclass(frozen=True, slots=True)
class ArenaListener:
    """The judge listener's IPv4 literal on the Docker bridge, and its port."""

    host: str
    port: int


@dataclass(frozen=True, slots=True)
class GeneratedPolicy:
    """The exact policy text and its SHA-256, which is the text written to the --policy file."""

    text: str
    sha256: str


def listener_url(listener: ArenaListener) -> str:
    """Return the URL the judge's MCP server has inside a sandbox."""
    return f"http://{listener.host}:{listener.port}{JUDGE_ENDPOINT_PATH}"


def build_policy(
    *,
    role: Role,
    mounts: Sequence[Mount],
    providers: Sequence[str],
    listener: ArenaListener | None,
    uid: int,
    gid: int,
    binaries: Sequence[str] = ("/**",),
    device_paths: Sequence[str] = (),
    package_registries: Sequence[str] = PACKAGE_REGISTRY_HOSTS,
) -> GeneratedPolicy:
    """Return the policy for one run as YAML text and its hash.

    The judge requires a listener and the developer forbids one. Filesystem lists
    are the system defaults, the mount targets (writable or read-only), and the
    ``device_paths`` the run needs writable, such as GPU device nodes.
    ``package_registries`` are the hosts, on port 443, that both roles may reach.
    """
    if role == "judge" and listener is None:
        raise ValueError("the judge policy needs the Arena listener")
    if role == "developer" and listener is not None:
        raise ValueError("the developer policy must not name an Arena endpoint")
    for provider in providers:
        if _PROVIDER_PATTERN.fullmatch(provider) is None:
            raise ValueError("provider names must be OpenShell provider names")
    if uid < 1 or gid < 1:
        raise ValueError("the sandbox user and group must not be root")
    if not binaries or any(not binary.startswith("/") for binary in binaries):
        raise ValueError("sandbox binaries must be absolute paths or globs")

    if any(not path.startswith("/") or "\0" in path for path in device_paths):
        raise ValueError("device paths must be absolute paths without NUL characters")
    read_only = sorted({*SYSTEM_READ_ONLY_PATHS, *(str(m.target) for m in mounts if m.read_only)})
    read_write = sorted({*SYSTEM_READ_WRITE_PATHS, *device_paths, *(str(m.target) for m in mounts if not m.read_only)})
    if not package_registries or any(not host or "/" in host or ":" in host for host in package_registries):
        raise ValueError("package registries must be bare host names")
    network: dict[str, object] = {
        PACKAGE_REGISTRY_NETWORK_POLICY: {
            "endpoints": [
                {
                    "host": host,
                    "port": PACKAGE_REGISTRY_PORT,
                    "protocol": "rest",
                    "enforcement": "enforce",
                    "rules": [
                        {"allow": {"method": method, "path": PACKAGE_REGISTRY_PATH}}
                        for method in PACKAGE_REGISTRY_METHODS
                    ],
                }
                for host in package_registries
            ],
            "binaries": [{"path": binary} for binary in binaries],
        }
    }
    if listener is not None:
        _check_listener(listener)
        network[ARENA_NETWORK_POLICY] = {
            "endpoints": [
                {
                    "host": listener.host,
                    "port": listener.port,
                    "protocol": "rest",
                    "enforcement": "enforce",
                    "rules": [
                        {"allow": {"method": method, "path": JUDGE_ENDPOINT_PATH}} for method in ENDPOINT_METHODS
                    ],
                }
            ],
            "binaries": [{"path": binary} for binary in binaries],
        }
    document: dict[str, object] = {
        "version": 1,
        "filesystem_policy": {"include_workdir": False, "read_only": read_only, "read_write": read_write},
        "landlock": {"compatibility": "hard_requirement"},
        "process": {"run_as_user": str(uid), "run_as_group": str(gid)},
        "network_policies": network,
    }
    header = [
        "# Generated by Arena for one sandboxed run. Do not edit.",
        f"# Providers attached at creation (OpenShell composes their rules): {', '.join(providers) or 'none'}",
    ]
    text = "\n".join(header) + "\n" + str(yaml.safe_dump(document, sort_keys=False, default_flow_style=False))
    return GeneratedPolicy(text=text, sha256=hashlib.sha256(text.encode("utf-8")).hexdigest())


def _check_listener(listener: ArenaListener) -> None:
    try:
        address = ipaddress.IPv4Address(listener.host)
    except ValueError:
        raise ValueError("the listener host must be an IPv4 literal") from None
    if address.is_loopback or address.is_link_local or address.is_unspecified or address.is_multicast:
        raise ValueError("the listener host must be a routable address")
    if not 1 <= listener.port <= 65535:
        raise ValueError("the listener port must be between 1 and 65535")
