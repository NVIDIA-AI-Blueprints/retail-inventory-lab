# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for lightweight Inventory Agent CLI argument validation."""

from __future__ import annotations

from click.testing import CliRunner

from inventory_arena.cli import main


def test_click_rejects_missing_project_agent_type() -> None:
    """Click rejects incomplete project initialization before its callback."""
    result = CliRunner().invoke(main, ["project", "init"])

    assert result.exit_code == 2
    assert "AGENT_TYPE must be one of" in result.output
