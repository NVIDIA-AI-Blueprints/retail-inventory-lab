# Agent File Logging Plan

## Goal

Add durable assistant diagnostics using Python's built-in `logging` package.
Write logs to a file under `AGENT_ROOT` by default and allow the complete log
path to be overridden with an environment variable.

## Configuration Contract

Define the path in `agent/src/config.py` alongside the other agent-root paths:

- `LOG_FILE_DEFAULT = "assistant.log"`
- `LOG_FILE_ENV_VAR = "AGENT_LOG_FILE"`
- `LOG_FILE = _get_path(LOG_FILE_DEFAULT, LOG_FILE_ENV_VAR, kind="file")`

The default resolves to `$AGENT_ROOT/assistant.log`. `AGENT_LOG_FILE` accepts an
explicit file path, expands `~`, and creates its parent directory through the
existing `_get_path()` helper. Keep log level and format as application-owned
constants unless a demonstrated operational need requires more environment
variables.

## Implementation

### 1. Add a logging configuration module

- Add a small module responsible for configuring application logging.
- Use `logging.FileHandler` with UTF-8 encoding and the configured `LOG_FILE`.
- Use a timestamped format containing level, logger name, and message.
- Configure the application logger namespace without replacing handlers owned
  by embedding clients or third-party libraries.
- Make configuration idempotent so repeated application bootstrap does not add
  duplicate handlers.
- Create and close the handler through the application lifecycle.

### 2. Wire application startup and shutdown

- Configure file logging once during application bootstrap, after environment
  and path configuration are available.
- Ensure CLI, ACP, TUI, one-shot, and LangGraph entrypoints use the same setup
  path or explicitly initialize logging when they bypass the CLI.
- Flush and close the application-owned handler during shutdown.
- Do not write protocol output to stdout or stderr from the file handler.

### 3. Add useful diagnostic events

Use module-level `logging.getLogger(__name__)` loggers. Add concise records at
important lifecycle boundaries:

- application startup and shutdown;
- frontend startup and termination;
- subagent dispatch, start, completion, cancellation, interruption, and
  reconciliation outcomes;
- external backend connection and process failures;
- manager wakeup and follow-up failures;
- unexpected exceptions with tracebacks.

Avoid logging prompts, model responses, secrets, environment values, or full
configuration payloads by default. Prefer stable identifiers such as run ID,
thread ID, backend type, and status.

### 4. Tests

- Verify the default path is `$AGENT_ROOT/assistant.log`.
- Verify `AGENT_LOG_FILE` overrides the complete path and expands `~`.
- Verify missing parent directories are created.
- Verify configuration adds exactly one file handler when called repeatedly.
- Verify a record is written with timestamp, level, logger name, and message.
- Verify shutdown flushes and closes the handler.
- Verify sensitive prompt/config values are absent from representative lifecycle
  records.

### 5. Documentation

- Add `AGENT_LOG_FILE` to the assistant configuration reference.
- Document the default `$AGENT_ROOT/assistant.log` location.
- Document the override as a file path rather than a directory.
- Note that logs contain diagnostics and identifiers, not conversation content.

## Validation

- Run focused configuration and logging tests.
- Run the complete agent test suite.
- Run Ruff, Mypy, and Pyright.
- Start the built-in TUI and ACP server and confirm both append to the configured
  file without corrupting terminal or ACP protocol output.
- Restart the application and confirm logs append without duplicate records from
  duplicate handlers.

## Completion Checklist

- [ ] `LOG_FILE` is calculated in `config.py`.
- [ ] Default log path is `$AGENT_ROOT/assistant.log`.
- [ ] `AGENT_LOG_FILE` overrides the complete path.
- [ ] Logging setup is idempotent and application-owned.
- [ ] Shutdown flushes and closes the file handler.
- [ ] Core lifecycle and failure paths emit useful records.
- [ ] Prompts, responses, secrets, and configuration payloads are not logged.
- [ ] Tests and static checks pass.
- [ ] TUI and ACP smoke tests confirm file output and clean protocol behavior.
