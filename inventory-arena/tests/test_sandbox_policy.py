# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the generated sandbox policy: deny by default, the judge's single endpoint, and the hash."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml

from inventory_arena.services.subagents.sandbox.mounts import Mount
from inventory_arena.services.subagents.sandbox.policy import ArenaListener, build_policy

ROOT = Path("/ws")
MOUNTS = (
    Mount(ROOT, ROOT, read_only=True),
    Mount(ROOT / "runs" / "exp-1", ROOT / "runs" / "exp-1", read_only=False),
    Mount(ROOT / "src" / "exp-1", ROOT / "src" / "exp-1", read_only=False),
    Mount(Path("/agent/scratch"), Path("/agent/scratch"), read_only=False),
    Mount(Path("/agent/state"), Path("/arena/state/codex"), read_only=False),
)
JUDGE_MOUNTS = (
    Mount(ROOT, ROOT, read_only=True),
    Mount(Path("/agent/scratch"), Path("/agent/scratch"), read_only=False),
    Mount(Path("/agent/judge-state"), Path("/arena/state/codex"), read_only=False),
)
LISTENER = ArenaListener(host="172.17.0.1", port=41723)


def _judge(**overrides: Any) -> Any:
    values: dict[str, Any] = {
        "role": "judge",
        "mounts": JUDGE_MOUNTS,
        "providers": ("arena-model",),
        "listener": LISTENER,
        "uid": 1000,
        "gid": 1000,
    }
    values.update(overrides)
    return build_policy(**values)


def _developer(**overrides: Any) -> Any:
    values: dict[str, Any] = {
        "role": "developer",
        "mounts": MOUNTS,
        "providers": ("arena-model",),
        "listener": None,
        "uid": 1000,
        "gid": 1000,
    }
    values.update(overrides)
    return build_policy(**values)


REGISTRY_RULES = [
    {"allow": {"method": "GET", "path": "/**"}},
    {"allow": {"method": "HEAD", "path": "/**"}},
]
REGISTRY_ENDPOINTS = [
    {"host": host, "port": 443, "protocol": "rest", "enforcement": "enforce", "rules": REGISTRY_RULES}
    for host in ("registry.npmjs.org", "pypi.org", "files.pythonhosted.org")
]


def test_judge_policy_allows_only_the_mcp_judge_path_on_the_listener() -> None:
    policy = _judge()
    document = yaml.safe_load(policy.text)
    assert set(document["network_policies"]) == {"arena_mcp", "package_registries"}
    entry = document["network_policies"]["arena_mcp"]
    assert entry["endpoints"] == [
        {
            "host": "172.17.0.1",
            "port": 41723,
            "protocol": "rest",
            "enforcement": "enforce",
            "rules": [
                {"allow": {"method": "DELETE", "path": "/mcp-judge/"}},
                {"allow": {"method": "GET", "path": "/mcp-judge/"}},
                {"allow": {"method": "POST", "path": "/mcp-judge/"}},
            ],
        }
    ]
    assert entry["binaries"] == [{"path": "/**"}]
    assert "mcp-developer" not in policy.text
    assert "/mcp" not in policy.text.replace("/mcp-judge/", "")


def test_developer_policy_has_no_arena_endpoint() -> None:
    policy = _developer()
    document = yaml.safe_load(policy.text)
    assert set(document["network_policies"]) == {"package_registries"}
    assert "mcp" not in policy.text
    assert "172.17" not in policy.text


@pytest.mark.parametrize("build", [_developer, _judge])
def test_both_roles_reach_only_the_package_registries_on_443(build: Any) -> None:
    """Both roles may download packages from npm and PyPI on port 443 with GET and HEAD, and nothing else."""
    document = yaml.safe_load(build().text)
    registries = document["network_policies"]["package_registries"]
    assert registries["endpoints"] == REGISTRY_ENDPOINTS
    assert registries["binaries"] == [{"path": "/**"}]


def test_registry_rules_never_allow_writes() -> None:
    """A registry endpoint allows reads only, so a sandboxed agent cannot publish to a registry."""
    methods = {rule["allow"]["method"] for endpoint in REGISTRY_ENDPOINTS for rule in endpoint["rules"]}
    assert methods == {"GET", "HEAD"}


def test_policy_is_deny_by_default_with_fixed_landlock_and_process_sections() -> None:
    document = yaml.safe_load(_developer().text)
    assert document["version"] == 1
    assert document["landlock"] == {"compatibility": "hard_requirement"}
    assert document["process"] == {"run_as_user": "1000", "run_as_group": "1000"}
    assert document["filesystem_policy"]["include_workdir"] is False
    assert "/" not in document["filesystem_policy"]["read_write"]


def test_filesystem_lists_come_from_the_mount_plan() -> None:
    document = yaml.safe_load(_developer().text)
    read_only = document["filesystem_policy"]["read_only"]
    read_write = document["filesystem_policy"]["read_write"]
    assert "/ws" in read_only
    assert "/ws/runs/exp-1" not in read_only
    assert "/ws/runs/exp-1" in read_write
    assert "/ws/src/exp-1" in read_write
    assert "/arena/state/codex" in read_write
    assert read_only == sorted(read_only)
    assert read_write == sorted(read_write)


def test_judge_filesystem_has_no_run_or_source_write_path() -> None:
    document = yaml.safe_load(_judge().text)
    assert "/ws/runs/exp-1" not in document["filesystem_policy"]["read_write"]
    assert "/ws/src/exp-1" not in document["filesystem_policy"]["read_write"]


def test_hash_is_the_sha256_of_the_exact_text_and_is_stable() -> None:
    first = _judge()
    second = _judge()
    assert first == second
    assert first.sha256 == hashlib.sha256(first.text.encode("utf-8")).hexdigest()
    assert len(first.sha256) == 64


@pytest.mark.parametrize(
    "change",
    [
        {"providers": ("arena-model", "other")},
        {"providers": ()},
        {"listener": ArenaListener(host="172.17.0.1", port=41724)},
        {"listener": ArenaListener(host="172.17.0.2", port=41723)},
        {"uid": 1001},
        {"gid": 1001},
        {"binaries": ("/usr/bin/codex-acp",)},
        {"mounts": JUDGE_MOUNTS[:2]},
        {"package_registries": ("registry.npmjs.org", "pypi.org")},
        {"package_registries": ("registry.npmjs.org", "pypi.org", "files.pythonhosted.org", "example.com")},
    ],
)
def test_hash_changes_with_every_input(change: dict[str, Any]) -> None:
    assert _judge(**change).sha256 != _judge().sha256


@pytest.mark.parametrize("change", [{"package_registries": ("pypi.org",)}])
def test_developer_hash_changes_with_the_registry_set(change: dict[str, Any]) -> None:
    assert _developer(**change).sha256 != _developer().sha256


def test_developer_and_judge_hashes_differ() -> None:
    assert _developer().sha256 != _judge().sha256


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"listener": None}, "needs the Arena listener"),
        ({"listener": ArenaListener("127.0.0.1", 41723)}, "routable"),
        ({"listener": ArenaListener("0.0.0.0", 41723)}, "routable"),
        ({"listener": ArenaListener("169.254.1.1", 41723)}, "routable"),
        ({"listener": ArenaListener("localhost", 41723)}, "IPv4 literal"),
        ({"listener": ArenaListener("172.17.0.1", 0)}, "port"),
        ({"listener": ArenaListener("172.17.0.1", 70000)}, "port"),
        ({"uid": 0}, "root"),
        ({"gid": 0}, "root"),
        ({"providers": ("bad name",)}, "provider"),
        ({"binaries": ("codex-acp",)}, "absolute"),
        ({"binaries": ()}, "absolute"),
        ({"package_registries": ()}, "bare host names"),
        ({"package_registries": ("https://pypi.org",)}, "bare host names"),
        ({"package_registries": ("pypi.org/simple",)}, "bare host names"),
        ({"package_registries": ("pypi.org:443",)}, "bare host names"),
        ({"package_registries": ("",)}, "bare host names"),
    ],
)
def test_judge_inputs_are_validated(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _judge(**overrides)


def test_developer_rejects_an_arena_listener() -> None:
    with pytest.raises(ValueError, match="must not name an Arena endpoint"):
        _developer(listener=LISTENER)
