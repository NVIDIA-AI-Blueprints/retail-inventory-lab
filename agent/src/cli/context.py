"""Shared lazy runtime state for CLI command modules."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
from collections.abc import Coroutine
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

import click
from dotenv import load_dotenv

from .. import config
from ..logging import LoggingRole, configure_logging, shutdown_logging

if TYPE_CHECKING:
    from ..core import Application

_T = TypeVar("_T")
_ApplicationT = TypeVar("_ApplicationT", bound="Application")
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
            raise click.ClickException(f"inventory-agent error: {exc}") from exc

    def prepare_runtime(
        self,
        ctx: click.Context,
        *,
        role: LoggingRole = "assistant",
    ) -> config.AssistantConfig:
        """Load runtime configuration and logging for runtime commands."""
        load_dotenv(config.ENV_FILE)
        try:
            runtime_config = config.load_config()
        except (FileNotFoundError, ValueError) as exc:
            raise click.ClickException(f"unable to load assistant configuration: {exc}") from exc
        if not self._logging_configured:
            configure_logging(runtime_config.logging, role=role)
            self._logging_configured = True
            ctx.find_root().call_on_close(shutdown_logging)
        if os.environ.get(config.IGNORE_SIGINT_ENV_VAR):
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        return runtime_config

    def application(
        self,
        ctx: click.Context,
        application_type: type[_ApplicationT],
    ) -> _ApplicationT:
        """Bootstrap the requested application only when required."""
        if self._application is not None:
            if not isinstance(self._application, application_type):
                raise RuntimeError(
                    f"{type(self._application).__name__} is already active; cannot start {application_type.__name__}."
                )
            return self._application
        self.prepare_runtime(ctx)
        application = self.run(application_type.bootstrap())
        self._application = application
        ctx.find_root().call_on_close(lambda: asyncio.run(application.close()))
        return application


def runtime_context(ctx: click.Context) -> CliContext:
    """Return the runtime state attached to the root Click context."""
    root = ctx.find_root()
    if not isinstance(root.obj, CliContext):
        root.obj = CliContext()
    return root.obj
