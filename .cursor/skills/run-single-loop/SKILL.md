---
name: run-single-loop
description: Run the inventory-lab discover-workflow-once CLI once, stop on success, or delegate terminal-error-fix to one gpt-5.5 xhigh repair sub-agent, clean generated discovery artifacts, and retry up to 10 repairs before writing blockers.md. Use when the user invokes /run-single-loop or asks for one bounded discovery workflow loop with automated terminal-error repair.
disable-model-invocation: true
---

# Run Single Loop

Run one `discover-workflow-once` attempt. If it exits and the artifacts prove
success, stop. If it fails or produces an incomplete success artifact contract,
delegate exactly one repair pass to `terminal-error-fix`, clean generated
discovery artifacts, and retry from the same CLI entry point. Stop after 10
repair attempts and write `blockers.md`.

Inventory-lab governance applies throughout. Do not weaken simulator,
discovery, seed, redaction, artifact, GPU, candidate-harness, or validation
contracts to make the command pass.

## Defaults

Unless the user supplies different arguments, run from the repo root:

```bash
uv run inventory-lab discover-workflow-once configs/discovery/baseline.yaml --output artifacts/discovery/ts1_run --no-resume
```

The generated artifact cleanup target is the configured workflow output
directory, normally `artifacts/discovery/ts1_run`. A direct invocation of this
skill is approval to delete generated discovery artifacts inside that run
directory between attempts. Never delete source files, configs, tests, `.env`,
`.venv`, git data, `artifacts/discovery/repair_workflows/`, or paths outside
the configured workflow output directory.

Hard limits:

- `MAX_REPAIRS = 10`
- one foreground repair sub-agent per failed attempt
- repair sub-agent model override: `gpt-5.5`
- repair sub-agent reasoning effort: `xhigh`

## Long-Running Execution

Each pass runs a long `discover-workflow-once` plus an `xhigh` repair sub-agent,
so a full loop can run for a long time. Keep the loop observable and prevent
false hangs:

- Run `discover-workflow-once` as a background command rather than blocking the
  whole loop on one foreground call. Size the wait to the expected runtime and
  poll for completion; do not pick round multi-minute waits when a tighter or
  much longer slice fits the command better.
- Treat a command that produces no new output for materially longer than its
  historical cadence as a candidate hang. Distinguish a real program hang from a
  tool/session yield limit before repairing: inspect run-directory progress and
  output cadence, not just elapsed wall-clock. Do not delegate a repair purely
  because a long command outlived a chat yield interval.
- After each attempt, append to the journal before launching or waiting on the
  next sub-agent, so progress is never lost if the parent context is compacted.
- Budget the parent's own attention: between attempts, summarize prior repairs
  to one line each in the journal instead of re-reading full sub-agent
  transcripts. The structured sub-agent report (not its transcript) is the
  authoritative repair record.

## Before Running

1. Read `docs/agent_governance.md`, `PLAN.md`, and
   `.cursor/skills/terminal-error-fix/SKILL.md`.
2. Run `git status --short` and record the initial dirty files. Do not revert,
   stash, stage, commit, push, checkout, or reset.
3. Resolve the exact command:
   - If the user supplied a full `discover-workflow-once` command, use it.
   - If the user supplied only config or output arguments, adapt the default
     command conservatively.
   - If the command cannot be resolved without guessing, ask before running.
4. Initialize a durable, redacted journal so this long-running loop survives
   context compaction across up to 10 repair passes. Write it to
   `artifacts/run_single_loop/journal.json` (gitignored, and outside the
   configured run-directory cleanup target). Mirror it in
   memory. Each record holds: command, attempt number, exit code, artifact
   success audit, redacted stdout/stderr tails, a `failure_signature` (see
   Stagnation Guard), durable repair report path, repair summaries (root cause,
   files changed, targeted reproduction result), validation commands, and blockers. Do not
   persist `.env` contents, credentials, hidden seed/stress IDs, repo-local skill
   bodies, or generated artifact dumps. On (re)start, if a journal from this same
   resolved command already exists, load it and continue the loop from its
   `repair_count` instead of restarting the counter.

## Attempt Loop

For each attempt:

1. Run the resolved `discover-workflow-once` command exactly.
2. If the command exits `0`, audit artifacts before declaring success. Locate
   the final report JSON, normally
   `<run_dir>/final_report/final_findings_report.json`, and the persisted
   `NNStudyProgress` evidence in `<run_dir>/run_summary.json`. Success requires:
   - final-report classification is one of `winner_found`,
     `completed_no_winner`, `completed_no_ts1_passers`, or
     `completed_no_ts2_passers`
   - final-report classification is not `blocked_environment` or
     `blocked_artifact_contract`
   - `NNStudyProgress.target_satisfied` is true for
     `workflow.target_nn_candidates`
   - redaction and required TS1/TS2 status evidence are present in the final
     report
   If any field is missing, invalid, blocked, or unsatisfied, treat the attempt
   as a failed artifact success audit with
   `failure_kind: artifact_success_contract`; capture the report path,
   classification, run-summary path, target count, completed NN count, and
   target-satisfied flag in the journal and continue to Step 3. Do not equate
   CLI exit code `0` or stdout with workflow success.
3. If the command exits non-zero or the artifact success audit fails, capture a
   structured `CommandFailureContext` for the repair sub-agent, using the exact
   field shape that
   `.cursor/skills/terminal-error-fix/SKILL.md` Step 1 consumes so the worker
   enters Parent Workflow Mode and does cheap, scoped, non-redundant repairs.
   Populate at minimum:
   - `workflow_run_id` and `workflow_journal: artifacts/run_single_loop/journal.json`
     (so the worker knows it is a delegated parent-loop repair, not a free terminal triage)
   - `command`, `cwd`, `exit_code`, `failure_kind`
   - `attempt` and `repair_count` (repairs used before this failure)
   - `stdout_tail`, `stderr_tail` (redacted)
   - `run_dir`, normally `artifacts/discovery/ts1_run`
   - `final_report_path`, `final_report_classification`,
     `nn_target_evidence_path`, `nn_target_satisfied`,
     `completed_nn_candidates`, and `target_nn_candidates` when the attempt
     reached final-report or run-summary artifacts
   - `repair_report_path:
     artifacts/run_single_loop/repair_attempt_<attempt>.json` so the worker
     writes a durable report before long validation starts
   - `validation_budget: parent_workflow_single_failure` so the worker runs a
     targeted reproduction, deterministic probe, or regression for the failing
     step rather than full suites on every one of up to 10 passes
   - `git:` block with `mode: audit`, `initial_status`, and
     `protected_initial_dirty_files` set to the dirty files recorded in
     "Before Running" Step 2
   - `prior_repairs:` one entry per prior pass with `root_cause`,
     `files_changed`, and `validation`, copied from the journal, so the worker
     does not re-attempt a fix that already failed
4. Compute this attempt's `failure_signature` and apply the Stagnation Guard
   below. If it fires, write `blockers.md` and stop without launching a
   sub-agent.
5. If `repair_count >= MAX_REPAIRS`, write `blockers.md` and stop. Do not
   launch another sub-agent.
6. Launch one foreground repair sub-agent using `gpt-5.5` with reasoning effort
   `xhigh`. In Codex, call `multi_agent_v1.spawn_agent` with
   `agent_type="worker"`, `model="gpt-5.5"`, and
   `reasoning_effort="xhigh"`, then wait for that agent before continuing.
7. After the sub-agent returns, append its structured report to the journal,
   then run the parent review gate.
8. If the parent review gate accepts the repair, clean the configured generated
   output directory only and retry from Step 1 with `repair_count += 1`. The
   parent owns the full clean `discover-workflow-once` rerun and the final
   artifact success audit after every accepted repair.
9. If the sub-agent reports an unfixable environment blocker
   (`ENVIRONMENT_BLOCKED: yes`) or the parent review gate rejects the repair,
   write `blockers.md` and stop.

### Stagnation Guard

A long loop must not spend all 10 passes circling the same dead end. Derive a
`failure_signature` for each failed attempt from the normalized failing command,
`exit_code`/`failure_kind`, and the redacted stderr tail collapsed to its stable
lines (drop timestamps, PIDs, tempdir paths, and run-specific hashes). Combine it
with the accepted repair's reported `ROOT_CAUSE` once a sub-agent returns.

Stop early and write `blockers.md` when any of these hold:

- The same `failure_signature` recurs on two consecutive attempts after a repair
  was accepted between them (the accepted fix did not change the symptom).
- A sub-agent returns a `ROOT_CAUSE` that matches a `prior_repairs[].root_cause`
  already recorded in the journal (the worker is repeating a known dead end).
- Three accepted repairs produce no change in `failure_signature`.

Record which guard fired in `blockers.md` under Findings so the next human or
engineering step starts from the stagnation point rather than re-running the
loop.

Do not skip ahead inside the workflow after a repair. Every retry starts at
`discover-workflow-once` from clean generated discovery artifacts.

## Repair Sub-Agent Prompt

Launch exactly one worker sub-agent for each failed attempt. Do not launch
parallel repair agents. In Codex, use `multi_agent_v1.spawn_agent` with
`agent_type="worker"`, `model="gpt-5.5"`, and
`reasoning_effort="xhigh"`. Use this prompt shape:

```text
You are an inventory-lab repair sub-agent. The parent is running the
run-single-loop workflow and the discover-workflow-once CLI failed.

Use only the terminal-error-fix workflow as your top-level skill:
.cursor/skills/terminal-error-fix/SKILL.md

Read and follow:
1. docs/agent_governance.md
2. .cursor/skills/terminal-error-fix/SKILL.md

The CommandFailureContext below is the authoritative failure input and puts you
in terminal-error-fix Parent Workflow Mode. Do not scan Cursor terminals unless
the context is missing the actual failure. Repair the root cause of this one
failed command. Do not run the full parent loop, do not clean artifacts, do not
launch sub-agents, and do not stage, commit, push, stash, reset, checkout, or
create a PR.

Honor `validation_budget: parent_workflow_single_failure`: run a targeted
reproduction, deterministic probe, or regression for the failing step, not full
suites and not the full parent workflow. The parent owns the clean
`discover-workflow-once` rerun after accepting your repair. Honor
`prior_repairs`: if your root cause matches one already attempted, do not repeat
that fix; advance to a different cited root cause or report ENVIRONMENT_BLOCKED
so the parent can stop early.

Before any long validation, write an initial durable repair report JSON to
`CommandFailureContext.repair_report_path` with root-cause hypothesis, files you
expect to touch, targeted validation plan, heartbeat timestamp, and status. Keep
that report current if validation runs long or the worker approaches a deadline.
The durable repair report JSON is the authoritative parse source for
`ROOT_CAUSE`, `FILES_CHANGED`, `VALIDATION_COMMANDS`,
`TARGETED_REPRODUCTION_RESULT`, and partial-validation status. The chat-text
machine-readable block is advisory for transcript readability.

CommandFailureContext:
[INSERT STRUCTURED CONTEXT]

Return this structured report:
ROOT_CAUSE:
FILES_CHANGED:
REGRESSION:
VALIDATION_COMMANDS:
TARGETED_REPRODUCTION_RESULT:
PARTIALLY_VALIDATED:
STALE_GENERATED_ARTIFACT:
ENVIRONMENT_BLOCKED:
PROTECTED_FILES_TOUCHED:
GIT_ACTIONS:
REPAIR_REPORT_PATH:
BLOCKERS:
```

`GIT_ACTIONS` must be `none`.

## Parent Review Gate

After the repair sub-agent returns:

1. Run `git status --short`, `git diff --name-only`, `git diff --stat`, and
   `git diff --check`. When the failure class, changed files, or worker
   validation includes formatting or repo-gate drift, also run
   `uv run python -m ruff format --check src/ tests/`; format-check failures
   are in-loop repairable repo-gate failures, not closeout-only blockers.
2. Confirm the changed files match the reported `FILES_CHANGED` and are tied to
   the failing command's root cause.
3. Confirm no protected initial dirty file was modified unless the repair
   report explains why that edit was necessary.
4. Reject fixes that only edit generated discovery artifacts, broadly weaken
   validators, widen allowlists, remove redaction checks, bypass GPU evidence,
   hard-code a success path, or mask the failing command. A validator precision
   fix is acceptable only when the repair report names the owning contract,
   preserves simulator, seed, redaction, GPU, and candidate-isolation boundaries,
   and adds both the allowed-case regression and a nearby forbidden-case regression
   proving the boundary still fails closed.
5. Accept `STALE_GENERATED_ARTIFACT: yes` only when the stale path is under
   the configured workflow output directory or another documented generated
   discovery artifact path, the repair changed the source producer or validator,
   and the clean retry will regenerate the artifact.
6. Require the durable repair report at
   `artifacts/run_single_loop/repair_attempt_<attempt>.json`. Parse the durable
   JSON repair report first and treat it as authoritative for `ROOT_CAUSE`,
   `FILES_CHANGED`, `VALIDATION_COMMANDS`, `TARGETED_REPRODUCTION_RESULT`, and
   partial-validation status. It must include a pre-validation heartbeat plus
   final root cause, files changed, validation, targeted reproduction or probe
   result, boundary-preservation notes, and whether any validation was partial.
   Treat the chat-text machine-readable block as advisory output only. If the
   advisory block is missing, malformed, or uses a misnamed field, allow one
   bounded recovery or re-emit request and then continue from the durable JSON
   values when the JSON report is valid. If the JSON report is absent,
   malformed, or still lacks an authoritative field after one bounded JSON parse
   recovery attempt, treat the repair as incomplete and write `blockers.md`.

When accepted, clean generated artifacts from the configured workflow output
directory only. The default `discover-workflow-once --no-resume` retry performs
that scoped cleanup itself after preserving the preflight JSON under
`artifacts/discovery/repair_workflows/contract_checks/`; if manual cleanup is
needed, remove only the run directory such as `artifacts/discovery/ts1_run`,
not the whole `artifacts/discovery/` tree. Then rerun the resolved
`discover-workflow-once` command from scratch.

## Writing `blockers.md`

Write `blockers.md` at the repo root when:

- 10 repair attempts have been used
- the Stagnation Guard fires before attempts are exhausted
- the repair sub-agent reports `ENVIRONMENT_BLOCKED: yes`
- the parent review gate rejects a repair
- the command cannot be resolved
- a governance stop condition blocks further automated repair

Use this structure:

````markdown
# Blockers

Generated by run-single-loop after <repair_count> repair attempts.

## Last Failing Command

- Command:
- Exit code:
- Attempt:
- Run directory:

## Output Tail

```text
<redacted stdout/stderr tail only>
```

## Repair Attempts

1. Root cause:
   Files changed:
   Validation:
   Rerun result:

## Current Git State

```text
<git status --short>
```

## Findings

- <specific blocker or unresolved contract>

## Suggested Next Step

- <smallest concrete user or engineering action>
````

Do not include `.env` contents, credentials, hidden seed IDs, hidden stress
details, raw generated artifact dumps, full agent traces, or full command logs.

## Final Report

On success, report:

- command that succeeded
- attempt count
- repair count
- final artifact output directory
- final report path if printed or obvious under the run directory
- final report classification and persisted NN target evidence summary
- changed source/test/docs files, if any repair occurred
- validation commands run by repair sub-agents
- final `git status --short`

On failure, report that `blockers.md` was written and summarize the last blocker
without pasting sensitive output.
