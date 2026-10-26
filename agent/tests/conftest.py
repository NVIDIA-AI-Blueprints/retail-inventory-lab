# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared test environment for the Inventory Agent package."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

_AGENT_TEST_ROOT = Path(tempfile.mkdtemp(prefix="inventory-agent-tests-"))
_AGENT_CONFIG = _AGENT_TEST_ROOT / "config.yaml"
_AGENT_CONFIG.write_text(
    """
judge:
  type: deepagents
  model:
    url: http://localhost:11434/v1
    name: test-model
subagents:
  developer:
    type: acp
    command: npx
""".lstrip(),
    encoding="utf-8",
)

os.environ["AGENT_ROOT"] = str(_AGENT_TEST_ROOT)
os.environ["AGENT_CONFIG"] = str(_AGENT_CONFIG)
os.environ["AGENT_ENV_FILE"] = str(_AGENT_TEST_ROOT / ".env")
os.environ["AGENT_EXPERIMENT_STORE"] = str(_AGENT_TEST_ROOT / "experiments")
os.environ["AGENT_SUBAGENT_STORE"] = str(_AGENT_TEST_ROOT / "subagents")
os.environ["AGENT_JUDGE_INBOX_STORE"] = str(_AGENT_TEST_ROOT / "judge_inbox")


def pytest_sessionfinish() -> None:
    """Remove the temporary agent test root."""
    shutil.rmtree(_AGENT_TEST_ROOT, ignore_errors=True)
