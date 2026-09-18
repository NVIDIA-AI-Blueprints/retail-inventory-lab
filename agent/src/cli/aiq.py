"""Install and operate the packaged Inventory Agent AIQ deployment."""

from __future__ import annotations

import os
import platform
import shutil
import stat
import subprocess
import tempfile
from importlib.resources import files
from pathlib import Path
from typing import cast

import click
import yaml
from dotenv import dotenv_values

from .. import config

_AIQ_ASSET_NAMES = ("compose.aiq.yaml", "aiq-config.yaml", "aiq-init-db.sql")
_AIQ_ROLE_KEY_NAMES = (
    "AIQ_INTENT_LLM_API_KEY",
    "AIQ_RESEARCH_LLM_API_KEY",
    "AIQ_DEEP_LLM_API_KEY",
    "AIQ_SUMMARY_LLM_API_KEY",
)
_AIQ_WAIT_TIMEOUT_SECONDS = 300
_AMD64_BINFMT_PATH = Path("/proc/sys/fs/binfmt_misc/qemu-x86_64")
_AMD64_BINFMT_INSTALL_COMMAND = "docker run --privileged --rm tonistiigi/binfmt --install amd64"
_AIQ_ROOT = config.AGENT_ROOT / "aiq"
_COMPOSE_FILE = _AIQ_ROOT / "compose.aiq.yaml"


@click.group("aiq")
def aiq_group() -> None:
    """Install and operate the Inventory Agent AIQ backend."""


@aiq_group.command("install")
def install_command() -> None:
    """Install, start, validate, and configure the AIQ backend."""
    # Fail before Docker changes when required user configuration is missing.
    _require_docker_compose()
    _require_amd64_emulation()
    env = _load_aiq_environment()
    missing = _missing_secret_groups(env)
    if missing:
        names = ", ".join(missing)
        raise click.ClickException(f"AIQ requires {names}; run inventory-agent edit secrets")
    config_data = _load_config_data()

    # Install the application-owned profile and wait for both services.
    _materialize_assets()
    _run_compose("pull")
    _run_compose("up", "--wait", "--wait-timeout", str(_AIQ_WAIT_TIMEOUT_SECONDS))

    # Enable research only after the deployed backend reports healthy.
    port = _aiq_port(env)
    _configure_researcher({"type": "aiq", "url": f"http://127.0.0.1:{port}"}, config_data)
    click.echo(f"AIQ is ready at http://127.0.0.1:{port}")
    click.echo("Restart Inventory Agent to enable research.")


@aiq_group.command("start")
def start_command() -> None:
    """Start an installed AIQ backend."""
    _require_docker_compose()
    _require_installed_assets()
    _run_compose("up", "-d", "--wait", "--wait-timeout", str(_AIQ_WAIT_TIMEOUT_SECONDS))
    click.echo("AIQ started.")


@aiq_group.command("restart")
def restart_command() -> None:
    """Recreate the installed AIQ backend and wait for healthy services."""
    # Recreate containers so changes in the shared environment file take effect.
    _require_docker_compose()
    _require_installed_assets()
    _run_compose(
        "up",
        "-d",
        "--force-recreate",
        "--wait",
        "--wait-timeout",
        str(_AIQ_WAIT_TIMEOUT_SECONDS),
    )
    click.echo("AIQ restarted.")


@aiq_group.command("stop")
def stop_command() -> None:
    """Stop AIQ while preserving its data volumes."""
    _require_docker_compose()
    _require_installed_assets()
    _run_compose("down")
    click.echo("AIQ stopped.")


@aiq_group.command("uninstall")
def uninstall_command() -> None:
    """Remove the managed AIQ deployment and all persisted runtime data."""
    _require_docker_compose()
    config_data = _load_config_data()
    click.confirm(
        "Delete the local AIQ deployment and all AIQ job and checkpoint data?",
        abort=True,
    )

    # Materialize the profile so cleanup still works after managed files were deleted.
    _materialize_assets()
    _run_compose("down", "--volumes", "--remove-orphans")
    _configure_researcher({"type": "disabled"}, config_data)
    try:
        shutil.rmtree(_AIQ_ROOT)
    except OSError as exc:
        raise click.ClickException(f"unable to remove managed AIQ files: {exc}") from exc

    click.echo("AIQ uninstalled. Secrets and shared Docker images were preserved.")
    click.echo("Restart Inventory Agent to disable research.")


@aiq_group.command("status")
def status_command() -> None:
    """Print the current AIQ Compose service status."""
    _require_docker_compose()
    _require_installed_assets()
    _run_compose("ps")


@aiq_group.command("logs")
@click.option("--follow", "follow", is_flag=True, help="Continue streaming new log output.")
@click.option("--tail", "tail", default=100, show_default=True, type=click.IntRange(min=1))
def logs_command(follow: bool, tail: int) -> None:
    """Print recent AIQ service logs."""
    _require_docker_compose()
    _require_installed_assets()
    args = ["logs", "--tail", str(tail)]
    if follow:
        args.append("--follow")
    _run_compose(*args)


def _require_docker_compose() -> None:
    """Require a working Docker CLI with Compose v2."""
    docker = shutil.which("docker")
    if docker is None:
        raise click.ClickException("Docker with Compose v2 is required to install AIQ")

    # Verify the Compose plugin before any deployment work begins.
    result = subprocess.run([docker, "compose", "version"], capture_output=True, check=False, text=True)
    if result.returncode:
        raise click.ClickException("Docker Compose v2 is required to install AIQ")


def _require_amd64_emulation() -> None:
    """Require registered AMD64 emulation when installing on Linux ARM."""
    machine = platform.machine().lower()
    if platform.system() != "Linux" or not (machine == "aarch64" or machine.startswith("arm")):
        return

    # Docker requires the fix-binary flag for transparent container emulation.
    try:
        registration = _AMD64_BINFMT_PATH.read_text(encoding="utf-8")
    except OSError:
        registration = ""
    flags = next(
        (line.partition(":")[2].strip() for line in registration.splitlines() if line.startswith("flags:")),
        "",
    )
    if registration.startswith("enabled") and "F" in flags:
        return

    raise click.ClickException(
        "AIQ requires AMD64 emulation on Linux ARM. Run:\n\n"
        f"  {_AMD64_BINFMT_INSTALL_COMMAND}\n\n"
        "Then rerun inventory-agent aiq install."
    )


def _load_aiq_environment() -> dict[str, str | None]:
    """Load the existing private environment file for Compose interpolation."""
    if not config.ENV_FILE.is_file():
        raise click.ClickException("AIQ environment file is missing; run inventory-agent edit secrets")
    return dict(dotenv_values(config.ENV_FILE, interpolate=False))


def _missing_secret_groups(env: dict[str, str | None]) -> list[str]:
    """Return missing credential groups without exposing their values."""
    missing: list[str] = []
    common_model_key = env.get("OPENROUTER_API_KEY") or env.get("AIQ_LLM_API_KEY")
    role_model_keys = all(env.get(name) for name in _AIQ_ROLE_KEY_NAMES)
    if not common_model_key and not role_model_keys:
        missing.append("OPENROUTER_API_KEY, AIQ_LLM_API_KEY, or all role-specific model keys")
    if not env.get("TAVILY_API_KEY"):
        missing.append("TAVILY_API_KEY")
    return missing


def _aiq_port(env: dict[str, str | None]) -> int:
    """Return the validated AIQ host port."""
    value = env.get("AIQ_PORT") or "8000"
    try:
        port = int(value)
    except ValueError as exc:
        raise click.ClickException("AIQ_PORT must be an integer") from exc
    if not 1 <= port <= 65535:
        raise click.ClickException("AIQ_PORT must be between 1 and 65535")
    return port


def _materialize_assets() -> None:
    """Replace the managed deployment directory with packaged AIQ assets."""
    _AIQ_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    resource_root = files("inventory_agent").joinpath("aiq")
    for name in _AIQ_ASSET_NAMES:
        target = _AIQ_ROOT / name
        target.write_bytes(resource_root.joinpath(name).read_bytes())
        target.chmod(0o600)


def _require_installed_assets() -> None:
    """Require the managed AIQ deployment to have been installed."""
    missing = [name for name in _AIQ_ASSET_NAMES if not (_AIQ_ROOT / name).is_file()]
    if missing:
        raise click.ClickException("AIQ is not installed; run inventory-agent aiq install")


def _run_compose(*args: str) -> None:
    """Run Docker Compose against the managed AIQ deployment."""
    command = [
        "docker",
        "compose",
        "--env-file",
        str(config.ENV_FILE),
        "-f",
        str(_COMPOSE_FILE),
        *args,
    ]
    result = subprocess.run(command, cwd=_AIQ_ROOT, check=False)
    if result.returncode:
        raise click.ClickException(f"docker compose {' '.join(args)} failed with exit status {result.returncode}")


def _load_config_data() -> dict[str, object]:
    """Load and validate configuration data before starting AIQ."""
    if not config.CONFIG_FILE.is_file():
        raise click.ClickException("Inventory Agent configuration is missing; run inventory-agent edit config")

    # Validate the complete schema before any deployment side effects.
    try:
        config.InventoryAgentConfig.from_yaml_file(config.CONFIG_FILE)
        with config.CONFIG_FILE.open(encoding="utf-8") as file:
            raw: object = yaml.safe_load(file)  # pyright: ignore[reportAny]
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise click.ClickException(f"unable to load Inventory Agent configuration: {exc}") from exc
    if not isinstance(raw, dict):
        raise click.ClickException(f"Inventory Agent configuration must be a YAML mapping: {config.CONFIG_FILE}")
    return cast(dict[str, object], raw)


def _configure_researcher(researcher: dict[str, str], data: dict[str, object]) -> None:
    """Replace the researcher with one validated backend configuration."""
    # Preserve user-selected fields while replacing only the researcher backend.
    subagents = data.get("subagents")
    if not isinstance(subagents, dict):
        raise click.ClickException("Inventory Agent configuration must define subagents")
    subagents["researcher"] = researcher
    config.InventoryAgentConfig.model_validate(data)

    # Validate first, then atomically replace the active configuration.
    content = yaml.safe_dump(data, sort_keys=False)
    mode = stat.S_IMODE(config.CONFIG_FILE.stat().st_mode)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".config.yaml.", dir=config.CONFIG_FILE.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        temporary_path.chmod(mode)
        os.replace(temporary_path, config.CONFIG_FILE)
    finally:
        temporary_path.unlink(missing_ok=True)
