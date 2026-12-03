# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Top-level runtime command routing for Inventory Arena."""

from __future__ import annotations

from importlib import import_module
from typing import ClassVar, cast

import click
from typing_extensions import override

from .. import package_version


class _LazyCommandGroup(click.Group):
    """Load command modules only when Click resolves their command names."""

    _COMMANDS: ClassVar[dict[str, tuple[str, str]]] = {
        "edit": (".editors", "edit_group"),
        "logs": (".arena", "logs_command"),
        "project": (".project", "project_group"),
        "restart": (".arena", "restart_command"),
        "run": (".arena", "run_command"),
        "sandbox": (".sandbox", "sandbox_group"),
        "start": (".arena", "start_command"),
        "status": (".status", "status_command"),
        "stop": (".arena", "stop_command"),
    }

    @override
    def list_commands(self, ctx: click.Context) -> list[str]:
        """Return eager and lazy command names in display order."""
        return sorted({*super().list_commands(ctx), *self._COMMANDS})

    @override
    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        """Resolve one command, importing its owner only when requested."""
        command = super().get_command(ctx, cmd_name)
        if command is not None:
            return command
        target = self._COMMANDS.get(cmd_name)
        if target is None:
            return None
        module_name, attribute_name = target
        module = import_module(module_name, package=__package__)
        return cast(click.Command, getattr(module, attribute_name))


@click.group(
    "inventory-arena",
    cls=_LazyCommandGroup,
    context_settings={"help_option_names": ["-h", "--help"]},
)
@click.version_option(package_version(), prog_name="inventory-arena")
def main() -> None:
    """Run and manage Inventory Arena."""
