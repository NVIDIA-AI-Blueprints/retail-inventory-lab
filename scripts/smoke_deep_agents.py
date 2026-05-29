#!/usr/bin/env python3
"""Smoke-test Deep Agents model profiles for inventory-lab discovery.

The probe validates config loading, provider routing, credentials, and a tiny
structured-output round trip. It prints only non-secret metadata.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from inventory_lab.config.discovery import DeepAgentsModelProfileConfig
from inventory_lab.discovery.deep_agents_graphs import (
    apply_structured_output_strategy,
    build_chat_model_from_profile,
    load_deep_agents_workflow_config,
)


class _SmokeProbeResponse(BaseModel):
    """Tiny structured-output schema for the smoke round trip."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = Field(description="Always the literal string 'ok'.")
    echo: str = Field(description="Echo back the word 'inventory-lab'.")


def _build_probe_prompt(model_name: str) -> str:
    return (
        "You are an inventory-lab Deep Agents connectivity smoke probe. Return "
        "exactly one JSON object and no markdown. The object must satisfy this "
        'schema: {"status": "ok", "echo": "inventory-lab"}\n'
        f"Model: {model_name}\n"
        "Respond with that JSON object and nothing else.\n"
    )


@contextmanager
def _scoped_credentials(env_file: Path, names: set[str]) -> Iterator[dict[str, str]]:
    loaded: dict[str, str] = {}
    previous: dict[str, str | None] = {}
    for name in sorted(names):
        if os.environ.get(name):
            loaded[name] = os.environ[name]
            continue
        previous[name] = os.environ.get(name)
        value = _load_credential_from_env_file(env_file, name)
        os.environ[name] = value
        loaded[name] = value
    try:
        yield loaded
    finally:
        for name in sorted(previous):
            original = previous[name]
            if original is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = original


def _load_credential_from_env_file(env_file: Path, key: str) -> str:
    existing = os.environ.get(key)
    if existing:
        return existing
    if not env_file.exists():
        raise RuntimeError(f"credential variable {key} is not set and {env_file} is missing")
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
            raise RuntimeError(f"credential variable {key} is empty in {env_file}")
        return str(value)
    raise RuntimeError(f"credential variable {key} is not set in {env_file}")


def _redact_message(message: str, credential_values: dict[str, str]) -> str:
    redacted = message
    for name, value in credential_values.items():
        if value and len(value) >= 4:
            redacted = redacted.replace(value, f"[redacted {name}]")
    return redacted[:500]


def _profile_metadata(role: str, profile: DeepAgentsModelProfileConfig) -> dict[str, object]:
    credential_env = profile.credential_env
    credential_value = os.environ.get(credential_env) if credential_env else None
    return {
        "role": role,
        "model_name": profile.model_name,
        "endpoint_class": profile.endpoint_class,
        "provider_package": profile.provider_package,
        "provider_class": profile.provider_class,
        "structured_output": profile.structured_output,
        "structured_output_strategy": profile.structured_output_strategy,
        "credential_env": credential_env,
        "credential_present": bool(credential_value),
        "credential_length": len(credential_value) if credential_value else 0,
    }


def _validate_probe_response(response: object) -> _SmokeProbeResponse:
    if isinstance(response, _SmokeProbeResponse):
        return response
    if isinstance(response, dict):
        return _SmokeProbeResponse.model_validate(response)
    if isinstance(response, str):
        return _SmokeProbeResponse.model_validate_json(response)
    return _SmokeProbeResponse.model_validate(response)


def _probe_profile(
    role: str,
    profile: DeepAgentsModelProfileConfig,
    *,
    metadata_only: bool,
    credential_values: dict[str, str],
) -> dict[str, object]:
    metadata = _profile_metadata(role, profile)
    if metadata_only:
        return {**metadata, "status": "metadata_only"}

    started = time.perf_counter()
    try:
        model = build_chat_model_from_profile(profile)
        structured_model = apply_structured_output_strategy(
            model,
            profile=profile,
            schema=_SmokeProbeResponse,
        )
        response = structured_model.invoke(_build_probe_prompt(profile.model_name))
        validated = _validate_probe_response(response)
    except Exception as exc:
        elapsed = time.perf_counter() - started
        return {
            **metadata,
            "elapsed_sec": round(elapsed, 3),
            "status": "failed",
            "error_type": type(exc).__name__,
            "error_message": _redact_message(str(exc), credential_values),
        }

    elapsed = time.perf_counter() - started
    return {
        **metadata,
        "elapsed_sec": round(elapsed, 3),
        "status": "ok",
        "response": validated.model_dump(mode="json"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workflow-config",
        type=Path,
        default=Path("configs/discovery/deep_agents/base_models.yaml"),
        help="Deep Agents workflow config whose llms section to probe.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Local env file containing model credentials if not already exported.",
    )
    parser.add_argument(
        "--role",
        action="append",
        default=None,
        help="Limit probing to the given role name; repeat to add more.",
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Validate config and credential metadata without issuing model requests.",
    )
    args = parser.parse_args()

    workflow_config = load_deep_agents_workflow_config(args.workflow_config)
    requested_roles = args.role or list(workflow_config.llms.keys())
    missing = [role for role in requested_roles if role not in workflow_config.llms]
    if missing:
        print(
            f"Unknown role(s) {missing}; available: {sorted(workflow_config.llms.keys())}",
            flush=True,
        )
        return 2

    credential_names = {
        profile.credential_env
        for role, profile in workflow_config.llms.items()
        if role in requested_roles and profile.credential_env
    }
    results: list[dict[str, object]] = []
    if args.metadata_only:
        for role in requested_roles:
            profile = workflow_config.llms[role]
            result = _probe_profile(
                role,
                profile,
                metadata_only=True,
                credential_values={},
            )
            print(json.dumps(result, indent=2, sort_keys=True), flush=True)
            results.append(result)
        credential_values_for_probe: dict[str, str] | None = None
    else:
        credential_values_for_probe = {}
    try:
        if credential_values_for_probe is not None:
            with _scoped_credentials(args.env_file, set(credential_names)) as credential_values:
                for role in requested_roles:
                    profile = workflow_config.llms[role]
                    print(
                        f"Probing role={role} model={profile.model_name} "
                        f"endpoint={profile.endpoint_class} ...",
                        flush=True,
                    )
                    result = _probe_profile(
                        role,
                        profile,
                        metadata_only=False,
                        credential_values=credential_values,
                    )
                    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
                    results.append(result)
    except Exception as exc:
        print(
            json.dumps(
                {
                    "workflow_config": str(args.workflow_config),
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc)[:500],
                },
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )
        return 1

    failures = [result for result in results if result["status"] not in {"ok", "metadata_only"}]
    summary = {
        "workflow_config": str(args.workflow_config),
        "graph_id": workflow_config.workflow.graph_id,
        "agent_runtime": "deep_agents",
        "metadata_only": args.metadata_only,
        "probed": len(results),
        "passed": len(results) - len(failures),
        "failed": len(failures),
        "failure_roles": [result["role"] for result in failures],
    }
    print("---summary---", flush=True)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
