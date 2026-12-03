# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Commands for Arena's OpenShell sandboxes: their image, and signing agents in."""

from __future__ import annotations

import asyncio
import shutil
import subprocess

import click

from .. import config
from ..services.sandbox import login_argv
from ..services.sandbox.errors import ImageError
from ..services.sandbox.image import pull_image
from ..services.sandbox.openshell import EXECUTABLE
from .context import require_project_root


@click.group("sandbox")
def sandbox_group() -> None:
    """Manage the developer and judge sandboxes."""


@sandbox_group.command("pull")
def sandbox_pull() -> None:
    """Pull the newest sandbox image, for example after updating OpenShell.

    OpenShell pulls the image when a sandbox first needs it and then keeps that
    copy. Sandboxes that are running keep their image until Arena restarts.
    """
    require_project_root()
    image = config.get_config().sandbox.image
    click.echo(f"Pulling {image}.")
    try:
        asyncio.run(pull_image(image))
    except ImageError as exc:
        raise click.ClickException(f"{exc}; see the Docker output above.") from exc
    click.echo(f"Pulled {image}. Restart Arena to use it in new sandboxes.")


@sandbox_group.command("login")
@click.argument("subagents", nargs=-1)
def sandbox_login(subagents: tuple[str, ...]) -> None:
    """Sign the named sandboxed agents in, one after another, or every one without SUBAGENTS.

    Runs the agent's own sign-in (codex login --device-auth, or claude auth
    login) in its running sandbox, or opens a shell there for other agents. The
    login is saved in the agent's home volume and outlasts the sandbox, so it
    is needed once per project. Arena must be running with its sandboxes.
    """
    project_root = require_project_root()
    runtime = config.get_config()
    reason = None
    if runtime.sandbox.enable is False:
        reason = "Sandboxes are turned off (sandbox.enable: false)"
    elif shutil.which(EXECUTABLE) is None:
        reason = "OpenShell is not installed"
    if reason is not None:
        click.echo(
            f"{reason}, so Arena's agents run on the host and use their host logins. Sandbox login is not needed."
        )
        return
    configs = runtime.subagents.backend_configs()
    agents = {name: agent.type for name, agent in configs.items() if agent.type != "process"}
    unknown = [name for name in subagents if name not in agents]
    if unknown:
        raise click.BadParameter(
            f"{', '.join(unknown)}: choose from {', '.join(sorted(agents))}", param_hint="SUBAGENTS",
        )
    for name in dict.fromkeys(subagents) if subagents else sorted(agents):
        # A header that stands out from the agent's own sign-in output, with a blank line before each one.
        click.secho(f"\n==> Signing in the {name} agent in its sandbox", fg="green", bold=True)
        status = subprocess.run(login_argv(runtime.sandbox, project_root, name, agents[name]), check=False).returncode
        if status != 0:
            raise click.ClickException(
                f"Signing in the {name} agent exited with status {status}. Its sandbox exists only while Arena runs "
                "with OpenShell; inventory-arena status shows where each agent runs."
            )
