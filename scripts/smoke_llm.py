#!/usr/bin/env python3
"""Smoke-test the NAT LLM profiles wired into inventory-lab discovery.

This script issues a single minimal structured-output round-trip against every
unique ``NatModelProfile`` registered in
``configs/discovery/nat/base_models.yaml`` (or another NAT workflow config) and
reports pass/fail + latency per profile. It is intentionally lightweight: it
does not depend on the simulator, baseline pack, or any discovery artifact. Use
it to confirm credentials, endpoint reachability, structured-output behaviour,
and JSON parsing before running the full ``discover-*`` pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Reuse the existing private helpers that the live discovery workflow uses so
# the smoke probe walks the exact same code path the production pipeline does.
from inventory_lab.discovery.live_opencode_smoke import (
    _load_credential_from_env_file as load_credential_from_env_file,
)
from inventory_lab.discovery.nat_register import _invoke_model_profile
from inventory_lab.discovery.nat_tools import (
    NatModelProfile,
    load_nat_workflow_config,
)


class _SmokeProbeResponse(BaseModel):
    """Tiny structured-output schema for the smoke round-trip.

    Kept deliberately minimal so the probe exercises the endpoint, auth, and
    structured-output mode without depending on prompt quality or model
    capability beyond returning a couple of constrained strings.
    """

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = Field(description="Always the literal string 'ok'.")
    echo: str = Field(description="Echo back the word 'inventory-lab'.")


def _build_probe_prompt(model_name: str) -> str:
    return (
        "You are an inventory-lab connectivity smoke probe. Return exactly one "
        "JSON object and no markdown. The object must satisfy this schema:\n"
        '{"status": "ok", "echo": "inventory-lab"}\n'
        f"Model: {model_name}\n"
        "Respond with that JSON object and nothing else.\n"
    )


@contextmanager
def _scoped_inf_key(env_file: Path) -> Iterator[None]:
    """Ensure ``inf_key`` is set in ``os.environ`` for the probe duration.

    Mirrors ``live_opencode_smoke._scoped_credential_from_env_file`` semantics
    but kept inline so the smoke script does not depend on the private helper's
    yielded value.
    """
    key = "inf_key"
    if os.environ.get(key):
        yield
        return
    value = load_credential_from_env_file(env_file, key)
    had_original = key in os.environ
    previous = os.environ.get(key)
    os.environ[key] = value
    try:
        yield
    finally:
        if had_original and previous is not None:
            os.environ[key] = previous
        else:
            os.environ.pop(key, None)


def _probe_profile(role: str, profile: NatModelProfile) -> dict[str, object]:
    schema = _SmokeProbeResponse.model_json_schema()
    prompt = _build_probe_prompt(profile.model_name)
    started = time.perf_counter()
    try:
        response_text = _invoke_model_profile(
            profile,
            prompt,
            response_schema=schema,
            response_schema_name="SmokeProbeResponse",
        )
    except Exception as exc:
        elapsed = time.perf_counter() - started
        return {
            "role": role,
            "model_name": profile.model_name,
            "structured_output": profile.structured_output,
            "endpoint_class": profile.endpoint_class,
            "elapsed_sec": round(elapsed, 3),
            "status": "request_failed",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }

    elapsed = time.perf_counter() - started
    try:
        parsed = json.loads(response_text)
    except json.JSONDecodeError as exc:
        return {
            "role": role,
            "model_name": profile.model_name,
            "structured_output": profile.structured_output,
            "endpoint_class": profile.endpoint_class,
            "elapsed_sec": round(elapsed, 3),
            "status": "non_json_response",
            "error_type": "JSONDecodeError",
            "error_message": str(exc),
            "raw_response_text": response_text[:512],
        }

    try:
        validated = _SmokeProbeResponse.model_validate(parsed)
    except Exception as exc:
        return {
            "role": role,
            "model_name": profile.model_name,
            "structured_output": profile.structured_output,
            "endpoint_class": profile.endpoint_class,
            "elapsed_sec": round(elapsed, 3),
            "status": "schema_validation_failed",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "raw_response_text": response_text[:512],
        }

    return {
        "role": role,
        "model_name": profile.model_name,
        "structured_output": profile.structured_output,
        "endpoint_class": profile.endpoint_class,
        "elapsed_sec": round(elapsed, 3),
        "status": "ok",
        "response": validated.model_dump(mode="json"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workflow-config",
        type=Path,
        default=Path("configs/discovery/nat/base_models.yaml"),
        help="NAT workflow config whose llms section to probe (default: base_models.yaml).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Local env file containing inf_key if it is not already exported.",
    )
    parser.add_argument(
        "--role",
        action="append",
        default=None,
        help="Limit probing to the given role name(s); repeat to add more. "
        "Defaults to every role in the workflow config.",
    )
    args = parser.parse_args()

    workflow_config = load_nat_workflow_config(args.workflow_config)
    requested_roles = args.role or list(workflow_config.llms.keys())
    missing = [role for role in requested_roles if role not in workflow_config.llms]
    if missing:
        print(
            f"Unknown role(s) {missing}; available: {sorted(workflow_config.llms.keys())}",
            flush=True,
        )
        return 2

    results: list[dict[str, object]] = []
    with _scoped_inf_key(args.env_file):
        for role in requested_roles:
            profile = workflow_config.llms[role]
            print(
                f"Probing role={role} model={profile.model_name} "
                f"structured={profile.structured_output} ...",
                flush=True,
            )
            result = _probe_profile(role, profile)
            print(json.dumps(result, indent=2, sort_keys=True), flush=True)
            results.append(result)

    failures = [r for r in results if r["status"] != "ok"]
    summary = {
        "workflow_config": str(args.workflow_config),
        "probed": len(results),
        "passed": len(results) - len(failures),
        "failed": len(failures),
        "failure_roles": [r["role"] for r in failures],
    }
    print("---summary---", flush=True)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
