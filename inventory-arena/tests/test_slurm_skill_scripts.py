# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the project-template Slurm skill helper scripts."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

_SKILL_DIR = (
    Path(__file__).parents[1]
    / "inventory_arena"
    / "project_template"
    / ".agents"
    / "skills"
    / "run-slurm-cluster"
)
_SYNC_SCRIPT = _SKILL_DIR / "scripts" / "sync_to_cluster.sh"
_SUBMIT_SCRIPT = _SKILL_DIR / "scripts" / "submit_slurm_job.sh"


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)


def _fake_path(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}:/usr/bin:/bin"
    return bin_dir, env


@pytest.mark.parametrize("script", [_SYNC_SCRIPT, _SUBMIT_SCRIPT])
def test_slurm_helper_has_valid_bash_syntax(script: Path) -> None:
    """Template helpers remain valid Bash programs."""
    result = subprocess.run(["bash", "-n", str(script)], capture_output=True, check=False, text=True)

    assert result.returncode == 0, result.stderr


def test_sync_requires_explicit_delete_confirmation(tmp_path: Path) -> None:
    """Remote deletion cannot be enabled by one accidental flag."""
    source = tmp_path / "source"
    source.mkdir()

    result = subprocess.run(
        [
            str(_SYNC_SCRIPT),
            "--host",
            "cluster",
            "--remote-path",
            "/remote/project",
            "--source",
            str(source),
            "--delete",
        ],
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 2
    assert "requires --confirm-delete" in result.stderr


def test_sync_excludes_dotenv_and_preserves_example(tmp_path: Path) -> None:
    """The default rsync filter protects dotenv secrets but ships its example."""
    source = tmp_path / "source"
    source.mkdir()
    capture_path = tmp_path / "rsync-args"
    bin_dir, env = _fake_path(tmp_path)
    env["CAPTURE_PATH"] = str(capture_path)
    _write_executable(bin_dir / "ssh", "#!/usr/bin/env bash\nexit 0\n")
    _write_executable(
        bin_dir / "rsync",
        "#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > \"$CAPTURE_PATH\"\n",
    )

    result = subprocess.run(
        [
            str(_SYNC_SCRIPT),
            "--host",
            "cluster",
            "--remote-path",
            "/remote/project with spaces",
            "--source",
            str(source),
            "--ssh-option",
            "ProxyJump=gateway",
            "--dry-run",
        ],
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    arguments = capture_path.read_text(encoding="utf-8").splitlines()
    assert ".env.example" in arguments
    assert ".env" in arguments
    assert ".env.*" in arguments
    assert ".envrc" in arguments
    assert ".arena" in arguments
    assert arguments.index(".env.example") < arguments.index(".env.*")
    assert "--dry-run" in arguments
    assert arguments[-1] == "cluster:/remote/project\\ with\\ spaces/"


def test_submit_uses_validated_unique_remote_script(tmp_path: Path) -> None:
    """A submission uses a unique script path and preserves the intended body."""
    ssh_calls = tmp_path / "ssh-calls"
    script_body = tmp_path / "script-body"
    bin_dir, env = _fake_path(tmp_path)
    env["SSH_CALLS"] = str(ssh_calls)
    env["SCRIPT_BODY"] = str(script_body)
    _write_executable(
        bin_dir / "ssh",
        """#!/usr/bin/env bash
printf '%s\n' "$*" >> "$SSH_CALLS"
if [[ "$*" == *"squeue --me"* ]]; then
  printf '0\n'
elif [[ "$*" == *"&& sbatch "* ]]; then
  printf 'Submitted batch job 123\n'
else
  cat > "$SCRIPT_BODY"
fi
""",
    )

    result = subprocess.run(
        [
            str(_SUBMIT_SCRIPT),
            "--host",
            "cluster",
            "--remote-path",
            "/remote/project",
            "--job-name",
            "smoke",
            "--slurm-flag",
            "--time=00:05:00",
            "--command",
            "pwd && nvidia-smi",
        ],
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "Submitted batch job 123" in result.stdout
    calls = ssh_calls.read_text(encoding="utf-8")
    assert re.search(r"\.agent-slurm/smoke-\d{8}T\d{6}Z-\d+\.sbatch", calls)
    body = script_body.read_text(encoding="utf-8")
    assert "#SBATCH --job-name=smoke" in body
    assert "#SBATCH --time=00:05:00" in body
    assert body.endswith("pwd && nvidia-smi\n")


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("--host", "-oProxyCommand=bad", "--host must be an SSH hostname"),
        ("--job-name", "bad name", "--job-name must use"),
        ("--script-name", "../job.sbatch", "--script-name must be a safe basename"),
        ("--slurm-flag", "--time=1\n#SBATCH --exclusive", "--slurm-flag values must be single-line"),
    ],
)
def test_submit_rejects_unsafe_directive_inputs(option: str, value: str, message: str) -> None:
    """Names and scheduler directives cannot inject extra script lines or paths."""
    result = subprocess.run(
        [
            str(_SUBMIT_SCRIPT),
            "--host",
            "cluster" if option != "--host" else value,
            "--remote-path",
            "/remote/project",
            "--command",
            "true",
            *([] if option == "--host" else [option, value]),
        ],
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 2
    assert message in result.stderr
