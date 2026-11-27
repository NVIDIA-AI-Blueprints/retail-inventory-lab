# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for sandbox mount plans: exact plans and every rejection rule."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from inventory_arena.services.subagents.sandbox.mounts import (
    Mount,
    MountError,
    MountRequest,
    docker_driver_config,
    plan_mounts,
)


@pytest.fixture
def layout(tmp_path: Path) -> dict[str, Path]:
    base = tmp_path.resolve()
    root = base / "checkout"
    run = root / "runs" / "exp-1"
    src = root / "src" / "exp-1"
    for path in (run, src, base / "scratch", base / "state" / "developer-exp-1", base / "judge-state"):
        path.mkdir(parents=True)
    return {
        "base": base,
        "root": root,
        "run": run,
        "src": src,
        "scratch": base / "scratch",
        "state": base / "state" / "developer-exp-1",
        "judge_state": base / "judge-state",
    }


def _developer(layout: dict[str, Path], **overrides: object) -> MountRequest:
    values: dict[str, object] = {
        "checkout_root": layout["root"],
        "role": "developer",
        "scratch_dir": layout["scratch"],
        "state_dir": layout["state"],
        "state_container_path": "/arena/state/codex",
        "run_dir": layout["run"],
        "src_dir": layout["src"],
    }
    values.update(overrides)
    return MountRequest(**values)  # type: ignore[arg-type]


def _judge(layout: dict[str, Path], **overrides: object) -> MountRequest:
    values: dict[str, object] = {
        "checkout_root": layout["root"],
        "role": "judge",
        "scratch_dir": layout["scratch"],
        "state_dir": layout["judge_state"],
        "state_container_path": "/arena/state/claude",
    }
    values.update(overrides)
    return MountRequest(**values)  # type: ignore[arg-type]


def _expect(code: str, request: MountRequest) -> None:
    with pytest.raises(MountError) as failure:
        plan_mounts(request)
    assert failure.value.code == code


def test_developer_plan_is_exact(layout: dict[str, Path]) -> None:
    plan = plan_mounts(_developer(layout))
    scratch = layout["scratch"]
    assert plan.mounts == (
        Mount(layout["root"], layout["root"], read_only=True),
        Mount(layout["run"], layout["run"], read_only=False),
        Mount(layout["src"], layout["src"], read_only=False),
        Mount(scratch, scratch, read_only=False),
        Mount(layout["state"], Path("/arena/state/codex"), read_only=False),
    )
    assert plan.env == (("TMPDIR", str(scratch)), ("SQLITE_TMPDIR", str(scratch)))


def test_judge_plan_mounts_no_run_or_source_and_only_a_fresh_state(layout: dict[str, Path]) -> None:
    # Run and source paths are validated when given but never mounted for the judge.
    plan = plan_mounts(_judge(layout, run_dir=layout["run"], src_dir=layout["src"]))
    scratch = layout["scratch"]
    assert plan.mounts == (
        Mount(layout["root"], layout["root"], read_only=True),
        Mount(scratch, scratch, read_only=False),
        Mount(layout["judge_state"], Path("/arena/state/claude"), read_only=False),
    )
    assert plan.env == (("TMPDIR", str(scratch)), ("SQLITE_TMPDIR", str(scratch)))


def test_developer_requires_run_and_source(layout: dict[str, Path]) -> None:
    _expect("run_paths_invalid", _developer(layout, run_dir=None))
    _expect("run_paths_invalid", _developer(layout, src_dir=None))


def test_symlink_component_in_the_checkout_path_is_refused(layout: dict[str, Path]) -> None:
    link = layout["base"] / "link"
    link.symlink_to(layout["root"], target_is_directory=True)
    _expect("mount_invalid", _developer(layout, checkout_root=link, run_dir=link / "runs" / "exp-1"))


def test_symlinked_run_directory_is_refused(layout: dict[str, Path]) -> None:
    elsewhere = layout["base"] / "elsewhere"
    elsewhere.mkdir()
    alias = layout["root"] / "runs" / "alias"
    alias.symlink_to(elsewhere, target_is_directory=True)
    _expect("run_paths_invalid", _developer(layout, run_dir=alias))


def test_symlinked_source_directory_is_refused(layout: dict[str, Path]) -> None:
    elsewhere = layout["base"] / "elsewhere-src"
    elsewhere.mkdir()
    alias = layout["root"] / "src" / "alias"
    alias.symlink_to(elsewhere, target_is_directory=True)
    _expect("run_paths_invalid", _developer(layout, src_dir=alias))


def test_symlink_in_the_state_path_is_refused(layout: dict[str, Path]) -> None:
    real_state = layout["base"] / "real-state"
    real_state.mkdir()
    link = layout["base"] / "state-link"
    link.symlink_to(real_state, target_is_directory=True)
    _expect("mount_invalid", _developer(layout, state_dir=link))


def test_traversal_is_refused(layout: dict[str, Path]) -> None:
    traversal = layout["root"] / "runs" / ".." / "runs" / "exp-1"
    _expect("run_paths_invalid", _developer(layout, run_dir=traversal))
    _expect("mount_invalid", _developer(layout, scratch_dir=layout["base"] / "scratch" / ".." / "scratch"))


def test_run_outside_the_checkout_is_refused(layout: dict[str, Path]) -> None:
    outside = layout["base"] / "runs" / "exp-1"
    outside.mkdir(parents=True)
    _expect("run_paths_invalid", _developer(layout, run_dir=outside))


@pytest.mark.parametrize("name", ["bad name", "_leading", ".hidden"])
def test_run_and_source_names_must_be_one_safe_segment(layout: dict[str, Path], name: str) -> None:
    run = layout["root"] / "runs" / name
    run.mkdir()
    _expect("run_paths_invalid", _developer(layout, run_dir=run))


def test_wrong_shape_is_refused(layout: dict[str, Path]) -> None:
    nested = layout["root"] / "runs" / "a" / "exp-1"
    nested.mkdir(parents=True)
    _expect("run_paths_invalid", _developer(layout, run_dir=nested))
    # A run directory passed as the source directory has the wrong parent name.
    _expect("run_paths_invalid", _developer(layout, src_dir=layout["run"]))
    # A source directory passed as the run directory has the wrong parent name.
    _expect("run_paths_invalid", _developer(layout, run_dir=layout["src"]))


def test_missing_run_directory_is_refused(layout: dict[str, Path]) -> None:
    _expect("run_paths_invalid", _developer(layout, run_dir=layout["root"] / "runs" / "missing"))


def test_run_directory_that_is_a_file_is_refused(layout: dict[str, Path]) -> None:
    afile = layout["root"] / "runs" / "file-run"
    afile.write_text("x", encoding="utf-8")
    _expect("run_paths_invalid", _developer(layout, run_dir=afile))


def test_writable_directories_inside_the_checkout_are_refused(layout: dict[str, Path]) -> None:
    inside_scratch = layout["root"] / "scratch"
    inside_scratch.mkdir()
    _expect("mount_invalid", _developer(layout, scratch_dir=inside_scratch))
    inside_state = layout["root"] / "state"
    inside_state.mkdir()
    _expect("mount_invalid", _developer(layout, state_dir=inside_state))


def test_writable_mount_that_contains_the_checkout_is_refused(layout: dict[str, Path]) -> None:
    _expect("mount_invalid", _developer(layout, scratch_dir=layout["base"]))
    _expect("mount_invalid", _developer(layout, scratch_dir=layout["root"]))


def test_overlapping_writable_mounts_are_refused(layout: dict[str, Path]) -> None:
    shared = layout["base"] / "shared"
    nested = shared / "inner"
    nested.mkdir(parents=True)
    _expect("mount_invalid", _developer(layout, scratch_dir=shared, state_dir=nested))
    _expect("mount_invalid", _developer(layout, scratch_dir=layout["state"]))


@pytest.mark.parametrize(
    "target",
    [
        "arena/state",  # relative
        "/",  # the root directory
        "/arena/state/",  # not normalized
        "/arena//state",  # not normalized
        "/arena/../state",  # traversal
        "/arena:state",  # colon
        "/arena state",  # whitespace
        "/opt/openshell/state",  # reserved OpenShell prefix
        "/opt",  # contains a reserved prefix
        "/sandbox",  # replaces the workspace
    ],
)
def test_container_paths_must_be_absolute_normalized_and_plain(layout: dict[str, Path], target: str) -> None:
    _expect("mount_invalid", _developer(layout, state_container_path=target))


def test_container_path_below_the_sandbox_workspace_is_allowed(layout: dict[str, Path]) -> None:
    plan = plan_mounts(_developer(layout, state_container_path="/sandbox/arena-state"))
    assert plan.mounts[-1].target == Path("/sandbox/arena-state")


def test_container_path_nested_in_another_mount_is_refused(layout: dict[str, Path]) -> None:
    _expect("mount_invalid", _developer(layout, state_container_path=str(layout["root"] / "state")))
    _expect("mount_invalid", _developer(layout, state_container_path=str(layout["scratch"] / "state")))
    _expect("mount_invalid", _developer(layout, state_container_path=str(layout["scratch"])))


def test_judge_state_must_be_fresh(layout: dict[str, Path]) -> None:
    (layout["judge_state"] / "leftover.json").write_text("{}", encoding="utf-8")
    _expect("mount_invalid", _judge(layout))


def test_state_that_is_not_a_directory_is_refused(layout: dict[str, Path]) -> None:
    afile = layout["base"] / "state-file"
    afile.write_text("x", encoding="utf-8")
    _expect("mount_invalid", _developer(layout, state_dir=afile))
    _expect("mount_invalid", _developer(layout, state_dir=layout["base"] / "absent"))


def test_relative_host_paths_are_refused(layout: dict[str, Path]) -> None:
    _expect("mount_invalid", _developer(layout, checkout_root=Path("checkout")))
    _expect("mount_invalid", _developer(layout, scratch_dir=Path("scratch")))


def test_docker_driver_config_lists_mounts_and_devices() -> None:
    mounts = (Mount(Path("/ws"), Path("/ws"), read_only=True), Mount(Path("/s"), Path("/arena/s"), read_only=False))
    assert docker_driver_config(mounts, ("nvidia.com/gpu=all",)) == {
        "docker": {
            "mounts": [
                {"type": "bind", "source": "/ws", "target": "/ws", "read_only": True},
                {"type": "bind", "source": "/s", "target": "/arena/s", "read_only": False},
            ],
            "cdi_devices": ["nvidia.com/gpu=all"],
        }
    }
    assert docker_driver_config((), ()) is None
    assert docker_driver_config((), ("nvidia.com/gpu=all",)) == {"docker": {"cdi_devices": ["nvidia.com/gpu=all"]}}


def test_plan_is_deterministic_for_an_equal_request(layout: dict[str, Path]) -> None:
    request = _developer(layout)
    assert plan_mounts(request) == plan_mounts(replace(request))
