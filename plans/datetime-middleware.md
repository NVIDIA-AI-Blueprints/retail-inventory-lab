# Date-Time Middleware Plan

## Goal

Give the manager agent an accurate current date, time, and timezone on every
model invocation. Add this as model-call middleware in
`agent/src/assistant/middleware.py` so every frontend receives the same context
without embedding a stale timestamp in the static system prompt.

## Behavior

- Capture the current local, timezone-aware datetime immediately before each
  manager model call.
- Append one concise line to the system message using an unambiguous ISO 8601
  value with seconds and UTC offset.
- Preserve an existing string or content-block system message through the
  shared `append_system_text()` helper.
- Support both synchronous and asynchronous model-call paths.
- Refresh the value for each new model invocation. Do not persist timestamps in
  checkpoints, configuration, or agent state.
- Do not add configuration until a concrete requirement exists for overriding
  the process timezone.

Example appended context:

```text
Current date and time: 2026-07-14T18:30:00-04:00.
```

## Implementation

### 1. Add `DateTimeMiddleware`

- Define the middleware beside `EmptyModelResponseRetryMiddleware` in
  `agent/src/assistant/middleware.py`.
- Use `datetime.now().astimezone()` so the value is timezone-aware and follows
  the process environment.
- Accept a small clock callable in the constructor for deterministic tests.
- Build the context through one private formatter shared by `wrap_model_call`
  and `awrap_model_call`.
- Override the request system message and delegate without changing messages,
  state, tools, or model configuration.

### 2. Wire manager construction

- Add `DateTimeMiddleware` to the middleware list in
  `agent/src/assistant/agent.py`.
- Place it before empty-response retry middleware so one timestamp represents
  the manager invocation while downstream retries reuse the same request
  context.
- Keep experiment, subagent, API, and repository-root middleware behavior
  unchanged.

### 3. Add focused tests

- Add `agent/tests/test_datetime_middleware.py`.
- Use a fixed aware datetime and verify the exact ISO 8601 context.
- Cover synchronous and asynchronous handlers.
- Verify existing string system prompts are preserved.
- Verify a missing system prompt is supported.
- Verify successive invocations ask the clock for a fresh value.
- Update `agent/tests/test_agent.py` to assert manager construction includes the
  middleware in the intended order.

### 4. Document the behavior

- Add a short note to `docs/inventory_lab_assistant_architecture.md` that the
  manager receives dynamic local date-time context before model calls.
- Do not add configuration-reference fields because the middleware uses the
  process timezone and has no public setting.

## Validation

- `uv run --directory agent python -m pytest tests/test_datetime_middleware.py tests/test_agent.py -q`
- `uv run --directory agent python -m ruff check src/assistant/middleware.py src/assistant/agent.py tests/test_datetime_middleware.py tests/test_agent.py`
- `uv run --directory agent python -m mypy src/assistant/middleware.py src/assistant/agent.py`
- `uv run --directory agent python -m pytest -q`

## Completion Checklist

- [ ] Every manager model call receives a fresh timezone-aware timestamp.
- [ ] Sync and async model-call paths behave consistently.
- [ ] Existing system-message content is preserved.
- [ ] Middleware ordering is explicit and tested.
- [ ] No new configuration or persisted state is introduced.
- [ ] Focused and package tests pass.
