"""LangGraph Agent Server frontend for Inventory Agent."""

from __future__ import annotations

from os import PathLike
from pathlib import Path

from dotenv import load_dotenv

from .. import config
from ..agent import AgentGraph
from ..core import Application
from ..logging import configure_logging

_application: Application | None = None


async def build_graph(cwd: str | PathLike[str] | None = None) -> AgentGraph:
    """Bootstrap the application and build a graph for LangGraph Agent Server."""
    global _application

    # create the application and agent graph
    if _application is None:
        load_dotenv(config.ENV_FILE)
        runtime_config = config.load_config()
        configure_logging(runtime_config.logging)
        _application = await Application.bootstrap()
    await _application.start()
    return _application.agent_factory(cwd=Path.cwd() if cwd is None else cwd)


async def close_application() -> None:
    """Close the bootstrapped application during process shutdown."""
    if _application is None:
        return
    await _application.close()
