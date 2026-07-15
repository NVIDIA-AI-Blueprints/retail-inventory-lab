# CLI Finalization Plan

## Goal

Finish the installed `inventory-lab-assistant` operator experience with safe
first-run setup, diagnostics, live status, version reporting, and bounded logs.
Keep scheduling external: cron, systemd, and equivalent platform schedulers
should invoke `inventory-lab-assistant exec`.

## Current Gaps

- A missing or invalid `config.yaml` prevents the CLI from loading, so the CLI
  cannot currently initialize or diagnose its own configuration.
- Every command follows the root bootstrap path. A future `status` command must
  not start the service it intends to inspect.
- Operators must manually resolve `AGENT_ROOT`, the repository key, state paths,
  skill sources, logs, and API endpoints.
- The CLI exposes no installed version.
- File handlers append indefinitely and have no retention policy.
- Experiment and subagent stores are service-owned, but the CLI does not clearly
  steer operators away from editing their SQLite-backed files.

## Command Surface

Target commands:

```text
inventory-lab-assistant init
inventory-lab-assistant doctor [--json]
inventory-lab-assistant status [--json]
inventory-lab-assistant --version
```

Preserve the existing chat, `acp`, `exec`, and `session` commands and aliases.

## 1. Separate Parsing From Runtime Bootstrap

- Stop importing and validating the complete runtime configuration before Click
  can identify the requested command.
- Introduce a small path-resolution layer for `AGENT_ROOT`, config, dotenv,
  instructions, skills, logs, and repository-scoped state.
- Load validated application configuration only for commands that need it.
- Lazily bootstrap `Application` for chat, `acp`, `exec`, and session commands.
- Ensure `init`, `doctor`, `status`, `--help`, and `--version` never start the
  manager, API, experiment service, or subagent service.
- Preserve the nearest-Git-root rule and show the resolved root when client cwd
  differs from it.

## 2. Add `init`

Create a safe first-run assistant home:

- Default to `~/.inventory-lab-assistant`, honoring `AGENT_ROOT`,
  `AGENT_CONFIG`, and `AGENT_ENV_FILE`.
- Create the root directory with user-only permissions where supported.
- Write a minimal valid `config.yaml` using current defaults and explicit
  developer/researcher examples.
- Create `.env` with comments and empty variable placeholders only. Never write,
  prompt for, receive, or print secret values.
- Optionally create empty `AGENTS.md` and `skills/` surfaces, but do not create
  project-local guidance without a user request.
- Refuse to overwrite existing files. Add an explicit future migration path
  rather than a broad `--force` option.
- Print clickable/absolute paths and tell the user exactly which placeholders
  they must populate.

Acceptance cases:

- `init` succeeds when no configuration exists.
- Re-running it is idempotent and preserves all existing files.
- Generated YAML passes `AssistantConfig` validation.
- Generated `.env` contains no secret values and is mode `0600` where supported.

## 3. Add `doctor`

Report configuration and environment readiness without starting services or
revealing secrets.

Include:

- installed version and executable path;
- resolved `AGENT_ROOT`, config, dotenv, logs, global instructions, and global
  skills paths;
- process cwd, nearest repository root, repository key, and project-state path;
- ordered skill sources: bundled, user, then repository;
- configuration parse/validation result;
- required secret variable names with only `set` or `missing` status;
- configured developer/researcher backend commands or URLs;
- required executable availability and writable-directory checks;
- warnings for direct path overrides, unsafe permissions, or missing files.

Use stable check names and severities. Human output should be concise; `--json`
should support scripts. Exit nonzero for actionable errors and zero for warnings
only. Never dump the configuration model or environment.

## 4. Add `status`

Inspect an already-running assistant without bootstrapping another one.

- Resolve `api.host` and `api.port` from validated configuration.
- Query `/health` and `/ready` with short timeouts.
- Report reachable, healthy, and ready as distinct states.
- Include the Dashboard URL and relevant log paths.
- Support stable `--json` output and useful exit codes.
- Do not query or mutate experiment/subagent SQLite files. Any future detailed
  state view must go through service-owned HTTP or tool APIs.
- Explain that `exec` may exit before a later status check because its API lives
  only for the command's duration.

## 5. Add Version Reporting

- Use installed package metadata as the source for
  `inventory-lab-assistant --version`.
- Keep ACP implementation metadata and the Python package version sourced from
  the same value instead of maintaining a second literal.
- Test installed-wheel behavior as well as source-checkout behavior.

## 6. Add Log Rotation and Retention

Bound `assistant.log`, `api.log`, `api.error.log`, and `api.access.log` without
losing shutdown flushing or privacy-safe logging.

- Add validated logging configuration for maximum file size and retained-file
  count, with conservative defaults.
- Preserve `AGENT_LOGS` path overrides.
- Use a rotation design safe for multiple assistant processes sharing the
  user-level log directory. Do not use standard `RotatingFileHandler` without
  addressing cross-process races; the TUI launches an ACP child and scheduled
  runs or different repositories may overlap.
- Keep stable base filenames so existing `tail -F` workflows continue working.
- Never add prompts, model responses, secrets, payload bodies, or complete
  configuration to make diagnostics easier.
- Document disk usage, rollover names, retention, and interaction with external
  `logrotate` or journald.

Before implementation, choose and document one cross-process-safe strategy:

1. a small, maintained locking handler dependency;
2. process-isolated files plus deterministic discovery; or
3. externally managed rotation with a watched-file handler.

Prefer the least complex option that works on supported macOS and Linux hosts.

Implemented strategy: `concurrent-log-handler` provides locked, size-based
rotation for the shared user-level log files on macOS and Linux.

## 7. Documentation and Skill Updates

- Update the README first-run and CLI sections.
- Update `docs/assistant_configuration.md` with resolved paths and logging
  settings.
- Update `docs/scheduling_agent_runs.md` only where command behavior changes;
  do not add an internal scheduler.
- Update the packaged `operate-inventory-lab-assistant` source, exposed at the
  repository root through the `skills` symlink, with the new commands and log
  behavior.
- Keep source-checkout examples on `uv run --project ...` so the repository cwd
  continues to define project scope.

## Validation

Add focused tests for:

- help, version, init, doctor, and status without a valid existing config;
- lazy bootstrap and confirmation that diagnostic commands start no services;
- safe file creation, permissions, idempotence, and no secret disclosure;
- repository-key and path-override reporting;
- human and JSON schemas plus exit codes;
- healthy, unready, unreachable, and malformed HTTP responses;
- log rollover, retention, concurrent writers, shutdown flushing, and privacy;
- wheel contents and installed entry-point behavior.

Run:

```bash
uv run --directory agent python -m ruff check src tests
uv run --directory agent python -m mypy src
uv run --directory agent python -m pytest tests/test_cli.py tests/test_config.py tests/test_logging.py -q
uv build --directory agent --wheel
git diff --check
```

## Non-Goals

- Do not add a built-in cron daemon, scheduler database, or background job
  service.
- Do not add CLI mutation of experiment or subagent registries.
- Do not expose secret values in diagnostics or JSON.
- Do not add destructive reset, purge, or force-overwrite commands.

## Completion Checklist

- [x] A new user can run `init` before configuration exists.
- [x] `doctor` explains resolved scope and actionable setup problems safely.
- [x] `status` inspects only an existing API process.
- [x] `--version` matches installed and ACP package metadata.
- [x] Logs have tested, cross-process-safe bounds and retention.
- [x] Existing chat, ACP, exec, and session behavior remains compatible.
- [x] Documentation and the operations skill match the shipped CLI.
