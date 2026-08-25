"""Lightweight command-line entry point for Inventory Agent."""

from __future__ import annotations

import sys

_PROJECT_INIT_WITHOUT_AGENT_TYPE = ("project", "init")


def entrypoint() -> None:
    """Reject incomplete project initialization before loading the agent runtime."""
    # Keep this common usage error independent of heavyweight agent imports.
    if tuple(sys.argv[1:]) == _PROJECT_INIT_WITHOUT_AGENT_TYPE:
        sys.stderr.write(
            "Usage: inventory-agent project init [OPTIONS] AGENT_TYPE [PATH]\n"
            "Try 'inventory-agent project init --help' for help.\n\n"
            "Error: Missing argument 'AGENT_TYPE'.\n"
        )
        raise SystemExit(2)

    # Import the Click application only after lightweight argument validation.
    from .runtime import main

    main()


__all__ = ["entrypoint"]
