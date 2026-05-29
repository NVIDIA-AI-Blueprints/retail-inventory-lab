"""Scoped model credential loading for discovery agent runtimes."""

from __future__ import annotations

import ast
import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

DEFAULT_MODEL_CREDENTIAL_ENV_FILE = Path(".env")


@contextmanager
def scoped_model_credentials_from_env_file(
    names: Iterable[str | None],
    *,
    env_file: Path = DEFAULT_MODEL_CREDENTIAL_ENV_FILE,
    repo_root: Path | None = None,
) -> Iterator[None]:
    """Load missing model credentials from repo-local ``.env`` for one call scope."""

    credential_names = sorted({name.strip() for name in names if name and name.strip()})
    credential_file = _resolve_model_credential_env_file(env_file, repo_root=repo_root)
    previous: dict[str, str | None] = {}
    try:
        for name in credential_names:
            if os.environ.get(name):
                continue
            previous[name] = os.environ.get(name)
            os.environ[name] = _load_credential_from_env_file(credential_file, name)
        yield
    finally:
        for name, original in previous.items():
            if original is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = original


def model_credential_env_names_from_workflow(workflow: object) -> list[str]:
    """Return configured model credential variable names for a workflow config."""

    llms = getattr(workflow, "llms", {})
    names = [
        profile.credential_env
        for profile in llms.values()
        if getattr(profile, "credential_env", None)
    ]
    return sorted(set(names))


def _resolve_model_credential_env_file(env_file: Path, *, repo_root: Path | None) -> Path:
    path = Path(env_file).expanduser()
    if path.is_absolute():
        return path
    root = Path(repo_root).resolve() if repo_root is not None else _default_repo_root()
    return root / path


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _load_credential_from_env_file(env_file: Path, key: str) -> str:
    existing = os.environ.get(key)
    if existing:
        return existing
    if not env_file.exists():
        raise RuntimeError(
            f"required model credential environment variable is unset: {key} "
            "(repo-local .env missing)"
        )
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, raw_value = line.split("=", 1)
        if name.strip() != key:
            continue
        value = raw_value.strip()
        if value and value[0] in {"'", '"'}:
            try:
                value = ast.literal_eval(value)
            except (SyntaxError, ValueError):
                value = value.strip("'\"")
        if not value:
            raise RuntimeError(
                f"required model credential environment variable is empty in repo-local .env: {key}"
            )
        return str(value)
    raise RuntimeError(
        f"required model credential environment variable is unset: {key} "
        "(repo-local .env lacks key)"
    )


__all__ = [
    "DEFAULT_MODEL_CREDENTIAL_ENV_FILE",
    "model_credential_env_names_from_workflow",
    "scoped_model_credentials_from_env_file",
]
