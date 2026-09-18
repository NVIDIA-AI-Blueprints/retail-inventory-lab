"""AIQ HTTP and response parsing helpers."""

from __future__ import annotations

import json
import re
from http.client import HTTPResponse
from typing import cast
from urllib import parse, request

from ..models import SubagentJobStatus

HTTP_TIMEOUT_SECONDS = 120
SUCCESS_JOB_STATES = frozenset({"completed", "success"})
FAILED_JOB_STATES = frozenset({"failed", "failure", "cancelled"})
PENDING_JOB_STATES = frozenset({"pending", "queued", "created", "submitted", "unknown"})
JOB_ID_RE = re.compile(r"Job ID:\s*([0-9a-f-]{36})", re.IGNORECASE)


def request_json_sync(
    base_url: str,
    method: str,
    path: str,
    body: dict[str, object] | None,
    headers: dict[str, str],
    timeout: int,
) -> dict[str, object]:
    """Send a blocking JSON request using the standard library."""
    validate_api_path(path)
    data = None if body is None else json.dumps(body).encode("utf-8")
    request_headers = {"Accept": "application/json", **headers}
    if data is not None:
        request_headers["Content-Type"] = "application/json"
    req = request.Request(f"{base_url}{path}", data=data, headers=request_headers, method=method)
    with cast(HTTPResponse, request.urlopen(req, timeout=timeout)) as response:
        raw = response.read().decode("utf-8")
    parsed: object = json.loads(raw) if raw else {}
    if not isinstance(parsed, dict):
        raise RuntimeError("AIQ response must be a JSON object")
    return cast(dict[str, object], parsed)


def validate_base_url(url: str) -> str:
    """Return a normalized AIQ base URL."""
    raw = url.strip().rstrip("/")
    parsed = parse.urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise RuntimeError("AIQ url must be an http or https URL with a host")
    if parsed.username is not None or parsed.password is not None:
        raise RuntimeError("AIQ url must not include credentials")
    return raw


def validate_api_path(path: str) -> None:
    """Validate an AIQ API path."""
    if not path.startswith("/") or path.startswith("//") or ".." in path:
        raise RuntimeError("Invalid AIQ API path")


def extract_job_id(response: dict[str, object]) -> str | None:
    """Extract an async job ID from an AIQ chat response."""
    job_id = response.get("job_id")
    if isinstance(job_id, str) and job_id:
        return job_id
    content = extract_choice_content(response)
    if content is None:
        return None
    match = JOB_ID_RE.search(content)
    return match.group(1) if match else None


def job_status_from_aiq_state(state: str) -> SubagentJobStatus:
    """Map AIQ job status strings to subagent job statuses."""
    normalized = state.lower()
    if normalized in SUCCESS_JOB_STATES:
        return SubagentJobStatus.DONE
    if normalized in FAILED_JOB_STATES:
        return SubagentJobStatus.FAIL
    if normalized in PENDING_JOB_STATES:
        return SubagentJobStatus.PENDING
    return SubagentJobStatus.RUNNING


def extract_choice_content(response: dict[str, object]) -> str | None:
    """Extract OpenAI-style message content from a response."""
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    message = cast(dict[str, object], first).get("message")
    if not isinstance(message, dict):
        return None
    content = cast(dict[str, object], message).get("content")
    return content if isinstance(content, str) else None


def extract_output(response: dict[str, object]) -> str:
    """Extract readable output from an AIQ response."""
    content = extract_choice_content(response)
    if content:
        return content
    for key in ("report", "content", "output", "result", "message"):
        value = response.get(key)
        if isinstance(value, str):
            return value
    return json.dumps(response, indent=2, sort_keys=True)


def extract_reasoning_log(state: dict[str, object]) -> tuple[str, ...]:
    """Extract observable job activity from AIQ state artifacts."""
    entries: list[str] = []
    _collect_reasoning_entries(state, entries)
    return tuple(entries[-100:])


def _collect_reasoning_entries(value: object, entries: list[str]) -> None:
    """Collect compact observable activity entries from nested AIQ state."""
    if isinstance(value, dict):
        values = cast(dict[str, object], value)
        label = _format_reasoning_entry(values)
        if label is not None:
            entries.append(label)
        for child in values.values():
            _collect_reasoning_entries(child, entries)
    elif isinstance(value, list):
        for child in cast(list[object], value):
            _collect_reasoning_entries(child, entries)


def _format_reasoning_entry(value: dict[str, object]) -> str | None:
    """Format one AIQ state dictionary as an activity log entry."""
    parts: list[str] = []
    for key in ("event", "type", "name", "tool", "status"):
        item = value.get(key)
        if isinstance(item, str) and item:
            parts.append(f"{key}={item}")
    text = value.get("message") or value.get("content") or value.get("summary")
    if isinstance(text, str) and text:
        parts.append(text[:500])
    return " | ".join(parts) if parts else None
