# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared lazy runtime state for CLI command modules."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

import click
from dotenv import load_dotenv

from .. import config
from ..logging import configure_logging, shutdown_logging

if TYPE_CHECKING:
    from ..core import Application

_T = TypeVar("_T")
_LOGGER = logging.getLogger(__name__)


@dataclass
class CliContext:
    """Lazily initialized state shared by CLI command modules."""

    _application: Application | None = None
    _logging_configured: bool = False

    def run(self, coroutine: Coroutine[object, object, _T]) -> _T:
        """Run an async command and surface failures as Click exceptions."""
        try:
            return asyncio.run(coroutine)
        except KeyboardInterrupt as exc:
            raise click.Abort() from exc
        except Exception as exc:
            _LOGGER.exception("CLI command failed.")
            raise click.ClickException(f"inventory-arena error: {exc}") from exc

    def prepare_runtime(self, ctx: click.Context) -> config.InventoryAgentConfig:
        """Load runtime configuration and logging for runtime commands."""
        require_project_root()
        load_dotenv(config.ENV_FILE)
        try:
            runtime_config = config.load_config()
        except (FileNotFoundError, ValueError) as exc:
            raise click.ClickException(f"unable to load Inventory Agent configuration: {exc}") from exc
        if not self._logging_configured:
            configure_logging(runtime_config.logging)
            self._logging_configured = True
            ctx.find_root().call_on_close(shutdown_logging)
        return runtime_config

    def application(self, ctx: click.Context) -> Application:
        """Bootstrap the application only when required."""
        if self._application is not None:
            return self._application

        # Import the composition root only when an operational command needs it.
        from ..core import Application

        self.prepare_runtime(ctx)
        application = self.run(Application.bootstrap())
        self._application = application
        ctx.find_root().call_on_close(lambda: asyncio.run(application.close()))
        return application


def require_project_root() -> Path:
    """Report an actionable CLI error when no Arena project was discovered."""
    try:
        return config.require_project_root()
    except config.InventoryAgentConfigError as exc:
        raise click.ClickException(str(exc)) from exc


def runtime_context(ctx: click.Context) -> CliContext:
    """Return the runtime state attached to the root Click context."""
    root = ctx.find_root()
    obj: object = root.obj  # pyright: ignore[reportAny]
    if not isinstance(obj, CliContext):
        obj = CliContext()
        root.obj = obj
    return obj
