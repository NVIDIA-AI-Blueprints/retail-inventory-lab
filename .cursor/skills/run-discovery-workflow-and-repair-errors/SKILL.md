---
name: run-discovery-workflow-and-repair-errors
description: Resolve every executable statement in the README.md `### Runnable discovery workflow` bash block inside the `## Discovery Workflow` section, run it end-to-end against a fresh `artifacts/discovery/ts1_run/` each attempt, and delegate failing commands to a sub-agent terminal-error-fix run using a structured CommandFailureContext. After every successful fix, wipe the run directory and restart the sequence from the first command, continuing until the sequence completes and the artifact-backed final findings report contract is satisfied. Use when the user invokes `/run-discovery-workflow-and-repair-errors`, `/run-discovery-workflow-and-resolve-errors`, or asks to execute the README discovery commands while auto-repairing terminal errors.
disable-model-invocation: true
---

# Run Discovery Workflow and Repair Errors

User intent (verbatim):

> the README.md file contains a section Runnable discovery commands: which has a
> bunch of discovery commands that should be run in sequence. Run the commands
> in the given sequence. If there is an error run the terminal-error-fix skill
> to fix the bug. Run the terminal-error-fix skill with a sub-agent to ensure
> the context window doesn't get bloated. Once the bug is fixed start at the
> beggining of the commands and run them again. Continue this process until you
> are able to execute all the commands in sequence that are in the Runnable
> discovery commands. Ask any clarifying questions before getting started. If
> you get stuck and need advice ask questions don't assume. Questions should
> only be about code or architecture, if there is a candidate you need to
> select just select one option without my input.

Inventory-lab governance still applies on every repair: do not soften
simulator, discovery, GPU, seed, artifact, or wrapper contracts to make a
command exit zero. The terminal-error-fix sub-agent enforces this; the parent
must not undercut it.

## Workflow Outcome Contract

The workflow target is a bounded 10-NN discovery study, not an open-ended
100-candidate search or a single-finalist tournament. A completed study has:

- 10 completed TS1 neural-network candidates, counted from artifacts rather
  than stdout, chat state, or `discover-run --max-candidates` alone;
- full TS1 training/evaluation evidence, configured `(s, S)` baseline
  comparisons, and trivial-policy comparisons for those completed NN
  candidates;
- TS2 pass-through evidence for every TS1-passing NN candidate, or a typed
  artifact-backed exclusion for each candidate not evaluated on TS2;
- a durable final findings report generated from persisted artifacts.

Success is not "all README commands exited zero." Command-green is only the
execution prerequisite. The parent may report `COMPLETE` only when the final
findings report exists, cites the supporting artifacts, and classifies the run.
The report must include whether any candidate outperformed `(s,S)`, but
outperformance is a reported metric rather than a binary skill success
condition.

Valid final report classifications include:

- `winner_found`
- `completed_no_winner`
- `completed_no_ts1_passers`
- `completed_no_ts2_passers`
- `blocked_environment`
- `blocked_artifact_contract`

Do not launch `terminal-error-fix` for `completed_no_winner`,
`completed_no_ts1_passers`, or `completed_no_ts2_passers` when the final report
and source artifacts are internally valid. Those are negative research
outcomes, not command defects. Launch `terminal-error-fix` only for actual
command, schema, producer/consumer, artifact-contract, environment, or
redaction defects.

The current workflow depends on the artifact-backed 10-NN count, the
`discover-ts2-pass-through` resolver, and the `discover-final-report`
command/schema. If any of those contracts is absent or
malformed in the checked-out code, this skill must stop as
`blocked_artifact_contract` after command execution rather than declaring
success from zero exit codes alone.

`inventory-lab discover-contract-check <discovery-yaml>` is the documented
offline preflight for the same producer/consumer contracts when that command is
available. It is a diagnostic aid only: it does not replace the README sequence,
evaluator evidence, TS2 pass-through, final findings report generation, or the
blocked classification rules in this skill. Its diagnostics must preserve
hidden-seed, hidden-stress, and credential redaction.

The README workflow must run the preflight before candidate generation,
candidate implementation, evaluator work, TS1/TS2 runs, promotion packaging, or
final-report generation. When the preflight writes JSON, the parent must record
`preflight_report_path`, `diagnostic_count`, `hard_error`, and `next_action` in
the durable journal. A hard preflight diagnostic is not workflow success:

- If the diagnostic identifies source, config, README, CLI, prompt,
  task-packet, candidate harness, TS2 gate, or final-report contract drift with an
  owning source contract, set `next_action=delegate_repair`, emit a
  `CommandFailureContext` with the preflight diagnostic summary, and delegate
  one concrete root-cause defect to `terminal-error-fix`.
- If the diagnostic identifies missing or malformed persisted run artifacts,
  candidate evidence, TS2 result/exclusion evidence, final-report inputs, or
  redaction evidence without a concrete source/config/docs defect, set
  `next_action=blocked_artifact_contract` and stop before long discovery work.
- If the diagnostic is `blocked_environment`, set `next_action=blocked_environment`
  and stop with the missing external contract named. Do not delegate missing
  credentials, GPU visibility, model-runtime installation, or runtime budget as code
  repairs unless the diagnostic names a repo-owned source defect.

## Sub-Agent and Skill Boundary

Use sub-agents only as isolated repair workers. The parent agent owns workflow
state and must stay the single authority for:

- reading `docs/agent_governance.md` and the README command block;
- resolving, adapting, and executing the command sequence;
- wiping the run directory at attempt boundaries;
- maintaining the durable workflow journal and command-log index outside the
  wiped run directory;
- selecting exactly one idea, task packet, or candidate when the workflow
  requires it;
- capturing `CommandFailureContext`;
- deciding whether to restart, stop, or ask the user.

For each failed command, launch exactly ONE foreground repair sub-agent. Do not
fan out repair work. Do not launch parallel repair agents, explorer agents, or a
second repair agent for the same unresolved failure. The workflow is sequential:
a later command is not meaningful until the current failing command has a
root-cause repair and the whole README sequence has been rerun from a clean run
directory.

The repair sub-agent's only top-level skill is
`.cursor/skills/terminal-error-fix/SKILL.md`, using the supplied
`CommandFailureContext` as ground truth. It may read the domain docs that
`terminal-error-fix` requires for the touched surface, and may use the
safeguards referenced by that skill. It must not switch to broad workflow
skills such as `code-fix`, `start-phase`, `finish-phase`, or
`implement-whole-plan`; those skills have different lifecycle boundaries and
would blur ownership of this automated repair loop.

The parent must not ask a sub-agent to parse README, choose candidates, run the
full workflow, wipe artifacts, write the parent journal, commit, push, stash,
reset, or coordinate other agents. The repair worker fixes one root cause,
reruns the one failing command, adds regression coverage when feasible, and
returns a structured report.

## Long-Running Coordination Contract

This workflow may run for hours and may survive context compaction, terminal
timeouts, or multiple repair cycles. Treat chat history as advisory only. The
parent must persist enough non-secret state to resume from artifacts and git
state without replaying a bloated transcript.

Before the first attempt, create:

```text
workflow_run_id = discovery_repair_<UTC timestamp>_<short HEAD>
workflow_journal_dir = artifacts/discovery/repair_workflows/<workflow_run_id>/
workflow_journal = <workflow_journal_dir>/journal.jsonl
workflow_logs = <workflow_journal_dir>/logs/
```

`workflow_journal_dir` is outside the resolved run directory and must never be
deleted by Step 3a. `artifacts/` is ignored by git, but the final report must
still identify this directory so the operator can inspect command logs.

Append concise JSONL events for:

- `workflow_started`: README block hash, resolved run directory, git preflight.
- `command_started`: attempt, step index, command hash, log path.
- `command_finished`: exit code, duration, stdout/stderr tail hashes.
- `preflight_completed`: report path when written, diagnostic count, error
  count, warning count, hard-error status, highest severity, classification
  impacts, and next action (`continue`, `delegate_repair`,
  `blocked_artifact_contract`, or `blocked_environment`).
- `nn_candidate_count_observed`: artifact source, target NN count, completed
  count, failed-attempt count, non-counting count, and whether the target is
  satisfied.
- `ts1_completion_observed`: TS1 artifact source, TS1 status, candidate counts,
  and blocker summary if TS1 evidence is incomplete.
- `ts2_pass_through_completed`: manifest path, resolver selected/excluded
  counts, result counts, and redaction-check status.
- `final_report_located`: final report path, report hash when available,
  classification, and redaction-check status.
- `result_classified`: result classification, success or stop decision, and
  whether `terminal-error-fix` is forbidden for the classification.
- `optional_promotion_path_unavailable`: selector or promotion-review command,
  reason, and next mandatory final-report command when the one-candidate
  promotion path is unavailable but report generation can still classify the
  run.
- `failure_context_emitted`: failure-context path or inline hash.
- `repair_report_received`: root cause, files changed, validation summary.
- `parent_gate`: accepted/rejected, reason, git diff summary.
- `workflow_restarted`, `workflow_succeeded`, or `workflow_stopped`.

Do not paste full command logs, agent traces, or repair transcripts into the
parent context. Store command output under `workflow_logs` when the platform can
capture it without changing the command being tested; otherwise record the tool
output tail and the terminal/session identifier. Never wrap README commands in
`tee`, pipes, `&&`, or shell groups solely for logging because that changes the
failure envelope.

If the parent resumes after context compaction or interruption, read
`journal.jsonl`, re-run the Git Preflight comparison commands, and continue from
the last complete event. Do not infer workflow state from memory when the
journal and git state disagree.

Secret hygiene still applies: do not write `.env` contents, `inf_key`, bearer
tokens, raw credential-bearing environment dumps, or unredacted hidden seed
material into the journal, logs, sub-agent prompt, or final report. If a command
prints sensitive material, stop and fix the producer/redaction path before
continuing.

When a README workflow command fails because generated process telemetry, such
as an agent stdout/stderr capture or session transcript, contains hidden seed
material or credentials, treat it as a producer/redaction-path defect. Do not
paste the raw material into prompts, journals, `blockers.md`, or final reports.
The repair must sanitize telemetry before persistence or hashing, preserve
fail-closed behavior for credentials, add regression coverage for the telemetry
boundary, and restart from a fresh run directory. Do not ignore
`hidden_seed_access`, relax artifact scanners, patch only the generated
artifact, or classify a freshly regenerated telemetry leak as stale.

## Git Safety and Provenance

Git is an audit and ownership boundary for this workflow, not a cleanup tool.
Default to **Audit Mode**:

- Do not commit, push, stash, reset, checkout, clean, or auto-revert.
- Parent records git state before the workflow, before each repair, and after
  each repair in the durable workflow journal.
- Parent reviews changed files before restarting the README sequence.
- Sub-agents never perform git state changes.
- Git is not the resume mechanism. Use the workflow journal for workflow state
  and git only to audit source ownership.

### Optional Checkpoint Mode

Only use Checkpoint Mode when the user explicitly asks for git checkpointing or
commits. In that mode the parent, not the repair sub-agent:

1. Creates or confirms a dedicated repair branch before the first attempt.
   Do not checkpoint directly on `main` or another protected integration
   branch; create a named repair branch or ask the user which branch to use.
2. Commits exactly one verified root-cause repair at a time after the parent
   post-repair gate passes.
3. Writes commit messages that include the failing command, root cause, and
   regression test, plus the `workflow_run_id`.
4. Stages explicit source/test/docs paths only. Before committing, inspect
   `git diff --cached --name-only` and `git diff --cached --stat`.
5. Never commits generated discovery run artifacts unless repo policy and the
   user explicitly say those artifacts are part of the intended change.

If Checkpoint Mode is not explicitly requested, the final report must say that
the skill made no commits.

### Git Preflight

Before the first attempt and before deleting any run directory, parent runs from
the repo root:

```bash
git rev-parse --show-toplevel
git branch --show-current
git rev-parse HEAD
git status --porcelain=v1 -uall
```

Record `git_base_commit`, `git_branch`, and `initial_git_status`. If the tree is
dirty at workflow start, stop and ask whether to continue with those paths as a
protected initial dirty baseline. If the user approves, record
`protected_initial_dirty_files` and do not let the repair sub-agent modify those
files unless the root cause requires it and the parent explicitly calls that out
in `CommandFailureContext`.

At the start of every repair, parent records:

```bash
git status --porcelain=v1 -uall
git diff --name-only
git diff --stat
```

At the parent post-repair gate, parent runs the same three commands and compares
the changed files against the sub-agent's structured report, protected initial
dirty files, and expected generated artifact paths. If ownership is unclear,
stop and ask; do not auto-revert.

When source files changed, also run:

```bash
git diff --check
```

Treat whitespace/conflict-marker failures as part of the repair gate, not as a
separate cleanup pass.

## Step 1. Load governing context

Read in order:

1. `docs/agent_governance.md`.
2. The `## Discovery Workflow` section of `README.md`, specifically the fenced
   bash block under **`### Runnable discovery workflow`**. That block is the
   AUTHORITATIVE command sequence. The numbered prose steps and the
   `### Trainable checkpoint tier` subsection explain the command contracts,
   but the fenced block is the only executable sequence. Do not hardcode the
   sequence into this skill; re-read it every run so README edits propagate.

If the section, the `### Runnable discovery workflow` subheading, or its
fenced bash block is missing or malformed, stop and ask the user.

## Step 2. Resolve the command sequence

Walk the bash block top-to-bottom and resolve EVERY executable statement into a
separate ordered "step". Do not filter by command prefix. The README block is a
runbook, so standalone inspection commands such as `uv run python -c ...` are
part of the validation surface and must run in order.

Use shell-aware parsing, not ad hoc prefix matching:

1. Preserve original order.
2. Treat blank lines and full-line comments (`# ...`) as boundaries, not steps.
3. Join line continuations ending in `\` into one logical command.
4. Preserve quoted strings and inline Python snippets exactly.
5. Include durable variable assignments with command substitution, such as
   `DISCOVERY_TASK_PACKET=$(...)`,
   `DISCOVERY_FINALIST_CANDIDATE_REF=$(...)`, and
   `DISCOVERY_CANDIDATE_NODE_ID=$(...)`, as executable steps.
6. Include all `uv run ...` commands, whether the subcommand is
   `inventory-lab`, `python`, or another executable documented in README.
7. If the parser sees shell control operators inside one logical command
   (`&&`, `||`, `;`, pipes, subshells outside an assignment, redirection that is
   not already in README), stop and ask the user unless the command is one of
   the literal README durable assignment forms. The workflow needs one failure
   envelope per executable step.

Allowed durable assignment forms are:

- `DISCOVERY_TASK_PACKET=$(uv run python -c "...")`
- `DISCOVERY_FINALIST_CANDIDATE_REF=$(uv run inventory-lab discover-select-candidate ... --eligibility ts2-finalist --format candidate-ref)`
- `DISCOVERY_CANDIDATE_NODE_ID=$(uv run inventory-lab discover-select-candidate ...)`

The `DISCOVERY_FINALIST_CANDIDATE_REF` assignment is a current CLI
compatibility selector only. It does not satisfy the final TS2 pass-through
contract by itself. The mandatory pass-through contract is the
`discover-ts2-pass-through` command, which enumerates every TS1-passing NN
candidate and records either TS2 evidence or a typed artifact-backed exclusion
for each one.

Do not add new command-substitution forms implicitly. If README needs another
dynamic selection, update this skill and its regression tests first.

At minimum, the current README block must resolve the two context-inspection
commands:

- `uv run python -c "... context/context_pack.json ..."`
- `uv run python -c "... analysis_evidence/analysis_evidence_pack.json ..."`

If either command is omitted by resolution, stop and fix the resolver logic
before executing the workflow.

The current README block must also resolve the preflight, loop, and report
commands introduced by the 10-NN workflow phases:

- `uv run inventory-lab discover-contract-check ... --output artifacts/discovery/contract_checks/ts1_contract_preflight.json`
- `uv run inventory-lab discover-run ... --max-candidates 10 ... --resume`
- `uv run inventory-lab discover-trainable-checkpoint ... --stage ts1_ranking_training`
- `uv run inventory-lab discover-ts2-pass-through ... --output .../ts2_stress`
- `uv run inventory-lab discover-final-report ... --output .../final_report`

If any of these commands is missing from the resolved sequence while it is
present in README, stop and fix the parser. If README itself lacks one of these
mandatory commands, stop as `blocked_artifact_contract`; do not synthesize a
replacement command in the parent. The preflight command must appear before
`discover-review`, `discover-evaluate`, `discover-baseline`, `discover-run`,
`discover-implement-candidate`, `discover-ts2-pass-through`, and
`discover-final-report`; if not, stop before execution and repair README order.

### `discover-plan-candidates --interactive` adaptation

The README's `discover-plan-candidates` step passes `--interactive`, which
prompts on stdin for explicit idea selection (`_interactive_idea_ids` in
`src/inventory_lab/cli.py`). That will hang under this skill. Adapt the step:

1. Drop `--interactive` from the command line.
2. Parse `artifacts/discovery/ts1_run/ideas/index.jsonl` and pick exactly
   ONE `idea_id` using the centralized-MLP-first rule below. Append a single
   `--idea-id <id>` flag. Do not pass multiple `--idea-id` flags even though
   the CLI option is repeatable.
3. If `index.jsonl` does not exist yet (e.g., `discover-suggest` has not
   produced it), run `discover-plan-candidates` without `--interactive` and
   without `--idea-id`. Deep Agents will select ideas. If that downstream step then
   fails, the repair loop in Step 4 handles it.

No other commands in the README are rewritten except the optional promotion-path
recovery described in Step 3b. Run every other resolved step verbatim after
durable variable substitution, including the standalone `uv run python -c ...`
inspection commands, the ranking-eligible `discover-trainable-checkpoint`
command, `--resume` on `discover-run`, the candidate-set
`discover-ts2-pass-through` resolver, and the mandatory
`discover-final-report` command.

### Candidate selection autonomy: centralized-MLP-first rule

Whenever the workflow surfaces multiple candidate options (idea IDs, node
IDs, gate names, etc.), select exactly ONE option and proceed. Do not pass
multiple values, do not fan out, and do not ask the user. Bias selection
toward centralized MLP options so the automated sequence exercises the neural
policy discovery and training path capable of TS1 baseline outperformance.

Apply this priority order, picking the first non-empty tier:

1. Centralized neural policies: metadata such as `novelty_diversity_tag`,
   `policy_type`, `candidate_family`, or candidate ID contains
   `centralized_mlp` or `mlp_policy`.
2. Decentralized neural policies: matching metadata contains
   `decentralized_mlp`.
3. Graph neural policies: matching metadata contains `gnn_policy` or `gnn`.
4. Closed-form / non-trainable policies: matching metadata contains
   `base_stock`, `s_s`, `ss_policy`, or a `builtin:` candidate referenced by
   the README (e.g. `builtin:no_order`). Use this tier only when no neural
   option is available.
5. None of the above match: pick the first line of the relevant index
   (`index.jsonl`, `candidate_store.json`, etc.) deterministically.

Within a tier, break ties by lexicographic `idea_id` / `node_id` so
selection is reproducible across reruns. Biasing toward policies that can beat
the configured `(s, S)` baseline supports the research objective, but a run
that honestly reports no `(s,S)` outperformance can still be a completed
workflow outcome.

Architecture and code questions still go to the user (Step 8).

## Step 3. Execute the sequence

Initialize:

```
attempt = 1
repair_count = 0
MAX_REPAIRS = 5
```

`attempt` counts clean sequence executions from Step 3a. `repair_count` counts
delegated root-cause repair passes. The default cap is five repairs; if the user
explicitly supplies a different cap, record it in `workflow_started`.

Run the Git Preflight from "Git Safety and Provenance" before attempt 1. If
Checkpoint Mode was explicitly requested, establish the branch before any run
directory wipe or repair delegation.

### Step 3a. Wipe the run directory before every attempt

The user's intent is that each attempt starts from a clean slate so prior
ideas, candidate evaluations, agent failure diagnostics, prompts, task packets,
and traces never bias the rerun (a stale ideas pool bloated the live
`select_hypotheses` prompt to ~51 KB / 13 K tokens in one observed run, with
99 leftover input artifacts dwarfing the schema).

At the very top of EVERY attempt — including `attempt = 1` and every restart
from Step 5 — delete the discovery run directory before issuing any command:

1. Determine the run directory by reading the README "Runnable discovery
   commands" block resolved in Step 2. It is the path passed to
   `discover-baseline --output`, which is also reused as `--run-dir` for
   downstream steps and as the positional run-dir argument for
   `discover-analyze` / `discover-promote` / `discover-human-decision`. The
   current canonical value is `artifacts/discovery/ts1_run`; never hardcode a
   different path if the README is updated.
2. If the resolved path does not start with `artifacts/discovery/` or contains
   `..`, stop and ask the user. This guardrail prevents an accidental wipe
   outside the discovery-run tree.
   The resolved run directory must not be
   `artifacts/discovery/repair_workflows` or an ancestor of
   `workflow_journal_dir`.
3. Run from the repo root:

   ```bash
   rm -rf artifacts/discovery/ts1_run
   ```

   Use the literal path resolved above; do not glob. Sibling directories such
   as `artifacts/discovery/live_*_smoke_phase5*` must remain untouched —
   they're archived evidence from prior phases.
4. Confirm the wipe by listing `artifacts/discovery/`; if the run directory
   still exists after the call, stop and ask the user (filesystem
   permissions, in-use file, etc.).
5. Do NOT pre-create the run directory; `discover-baseline --output` will
   create it on its next invocation.

The wipe is deterministic and idempotent: on the very first attempt the
directory may not yet exist, which is fine. `rm -rf` on a missing path is a
no-op.

### Step 3b. Run the resolved sequence

For each attempt, run the resolved sequence in order from the repo root:

- Use the Shell tool, working directory at the repo root.
- Run one resolved step per Shell call so each failure has one exact command,
  one exit code, and one stdout/stderr tail.
- Before each Shell call, append `command_started` to the workflow journal and
  assign a command log path such as
  `logs/attempt_001_step_004_discover_suggest.log`. Record the command hash and
  original README step hash. Do not mutate the command text for logging.
- If the platform returns a long-running session id, poll that session until it
  exits. Do not launch another README step, repair agent, or git operation while
  the command is still active. Record progress tails in the journal at a coarse
  cadence, but keep full output in the command log or terminal transcript.
- Do not chain README steps with `&&`, `;`, pipes, or a persistent shell solely
  to share transient state. Chaining stateful promotion commands makes the
  failure envelope ambiguous and can duplicate artifacts during repair reruns.
- Treat `DISCOVERY_TASK_PACKET=$(...)`,
  `DISCOVERY_FINALIST_CANDIDATE_REF=$(...)`, and
  `DISCOVERY_CANDIDATE_NODE_ID=$(...)` as durable selection steps:
  1. Run only the command substitution body as the Shell command, e.g.
     `uv run python -c "... print(...)"` or
     `uv run inventory-lab discover-select-candidate ... --format id`.
  2. Capture stdout, strip whitespace, and store the value in parent state under
     the assignment variable name.
  3. Require exactly one non-empty line. Empty output or multiple lines is a
     failure and goes to Step 4.
  4. For later README steps, substitute the literal captured value for matching
     quoted variable references such as `"$DISCOVERY_TASK_PACKET"` and
     `"$DISCOVERY_FINALIST_CANDIDATE_REF"` or
     `"$DISCOVERY_CANDIDATE_NODE_ID"` before execution. The command recorded in
     the failure envelope must be the exact command as executed after
     substitution.
- Treat optional one-candidate promotion selection failures as report-recovery
  candidates, not immediate repair delegation:
  1. This applies only after the `discover-ts2-pass-through` command has
     completed and only to `DISCOVERY_FINALIST_CANDIDATE_REF=...`,
     `DISCOVERY_CANDIDATE_NODE_ID=...`, or README commands that depend solely on
     a missing `DISCOVERY_CANDIDATE_NODE_ID` value.
  2. If the failed selector or dependent promotion command indicates no eligible
     TS2 finalist, no promotion-reviewed candidate, no TS2 passer, no winner, or
     no promotion package candidate, append `optional_promotion_path_unavailable`
     and continue directly to the mandatory `discover-final-report` step.
  3. Do not apply this recovery to `DISCOVERY_TASK_PACKET`, to
     `discover-ts2-pass-through`, to `discover-final-report`, to hidden-seed or
     credential redaction failures, to malformed candidate-store/score/TS2
     artifacts, to missing environment credentials, or to command syntax errors.
     Those remain real failures and go to Step 4 or Step 7 as appropriate.
  4. After `discover-final-report` runs, classify the run from the report
     artifact. If it is `winner_found`, `completed_no_winner`,
     `completed_no_ts1_passers`, or `completed_no_ts2_passers` with internally
     valid source artifacts, go to Step 6. If it is `blocked_environment` or
     `blocked_artifact_contract`, go to Step 7. If report generation itself
     fails from a concrete command, schema, producer/consumer, artifact-contract,
     environment, or redaction defect, go to Step 4.
- Treat the `discover-contract-check` step as a preflight gate:
  1. After the command exits, load the JSON report from its `--output` path when
     present; if no output path is documented, parse the JSON stdout when
     `--format json` was used, otherwise record that only human stdout was
     available.
  2. Append `preflight_completed` with `preflight_report_path`,
     `diagnostic_count`, `hard_error`, highest severity, classification impacts,
     and `next_action`.
  3. Exit code `0` with no `error` or `fatal` diagnostics sets
     `next_action=continue`, even if warnings are present.
  4. Exit code `1` or any `error`/`fatal` diagnostic is a hard preflight error.
     Do not run candidate generation, candidate implementation,
     `discover-evaluate`, `discover-run`, `discover-ts2-pass-through`,
     promotion, or final-report commands after this hard preflight error in the
     same attempt.
  5. If the hard diagnostics name source, config, README, CLI, prompt,
     task-packet, candidate harness, TS2 gate, or final-report source-contract drift,
     set `next_action=delegate_repair` and go to Step 4 with the preflight
     summary included in `CommandFailureContext`.
  6. If the hard diagnostics name missing persisted artifacts, malformed run
     evidence, missing TS2 result/exclusion evidence, missing final-report
     inputs, or redaction evidence with no concrete source/config/docs defect,
     set `next_action=blocked_artifact_contract` and go to Step 7.
  7. If the hard diagnostics have `classification_impact=blocked_environment`,
     set `next_action=blocked_environment` and go to Step 7 unless the
     diagnostic names a repo-owned source defect.
- After each Shell call, inspect the exit code:
  - Exit code `0` and no fatal stderr: append `command_finished` and continue
    to the next step.
  - Non-zero exit code, timeout, interrupted session, or fatal stderr: append
    `command_finished` with failure metadata and go to Step 4.

If every mandatory step in the resolved sequence exits zero in a single attempt,
or if the only skipped steps were optional one-candidate promotion steps covered
by `optional_promotion_path_unavailable`, verify the final findings report
contract before going to Step 6:

1. Locate the final report artifact recorded by the README workflow or by the
   report-generation command output. It must be under the
   resolved run directory or another documented discovery artifact root.
2. Load `final_findings_report.json` and confirm it contains a result
   classification, 10-NN TS1 study status, TS2 pass-through status for every
   TS1-passing NN candidate or typed exclusions, configured `(s, S)` and
   trivial-policy comparison summaries, artifact citations, hashes where
   available, hardware/runtime evidence, and redaction-check status.
3. Append `nn_candidate_count_observed`, `ts1_completion_observed`,
   `ts2_pass_through_completed`, `final_report_located`, and
   `result_classified` from the loaded artifacts before reporting success or a
   stopped state.
4. If the report classification is `winner_found`, `completed_no_winner`,
   `completed_no_ts1_passers`, or `completed_no_ts2_passers` and the cited
   artifacts are internally valid, go to Step 6.
5. If all mandatory commands exited zero but no final report artifact exists, or if the
   report cannot prove candidate count, TS2 pass-through/exclusion status, or
   redaction status from artifacts, append a `workflow_stopped` event with
   `blocked_artifact_contract` and go to Step 7. Do not declare success and do
   not launch `terminal-error-fix` unless a concrete producer/consumer or
   command defect is identified.

## Step 4. Delegate the fix to a sub-agent

When a step fails:

1. Capture a structured `CommandFailureContext`. This context is the
   authoritative ground truth for the repair sub-agent:

   ```yaml
   workflow_run_id: <durable parent workflow id>
   workflow_journal: <artifacts/discovery/repair_workflows/.../journal.jsonl>
   readme_block_hash: <hash of authoritative bash block used for this attempt>
   step_index: <1-based index in resolved sequence>
   step_count: <number of resolved steps>
   command: <exact command as executed after any allowed substitution>
   original_readme_step: <logical README command before skill adaptation>
   adapted_command: <command after dropping --interactive or substituting node id, if different>
   cwd: <repo root or recorded cwd>
   exit_code: <integer>
   failure_kind: nonzero_exit | fatal_stderr | timeout | interrupted | invalid_assignment_output
   preflight_report_path: <optional JSON report path for discover-contract-check>
   preflight_diagnostic_count: <optional diagnostic count>
   preflight_hard_error: <optional true|false>
   preflight_next_action: <optional continue|delegate_repair|blocked_artifact_contract|blocked_environment>
   preflight_diagnostics:
     - code: <stable diagnostic code>
       severity: <info|warning|error|fatal>
       classification_impact: <none|blocked_artifact_contract|blocked_environment>
       missing_or_invalid_field: <field or null>
       producer: <redacted producer>
       consumer: <redacted consumer>
       owning_contract: <redacted owning contract>
       path_or_command: <redacted path or command>
       redacted_remediation_hint: <redacted hint>
   repair_context:
     schema_version: 1
     failure_category: <optional static_check_failed|hidden_cpu_sync|semantic_drift|unreproducible_artifact|...>
     diagnostic_kind: <optional explicit_static_sync|runtime_ratio|mechanism_drift|artifact_contract|other>
     gate_name: <optional gate name>
     gate_kind: <optional gate kind>
     candidate_latency_ms: <optional hot-path candidate latency>
     baseline_latency_ms: <optional hot-path baseline latency>
     candidate_to_baseline_ratio: <optional candidate/baseline ratio>
     max_act_time_ratio: <optional configured ratio budget>
     timing_source: <optional cuda_event|perf_counter|not_measured>
     device: <optional evaluator device>
     runtime_sync_policy: <optional cpu_diagnostic|cuda_required>
     runtime_category: <optional cuda_runtime_sync_probe|cpu_runtime_diagnostic>
     gpu_synchronization_evidence: <optional true|false>
     synchronization_evidence: <optional redacted static/runtime sync evidence>
     candidate_source_path: <optional redacted candidate source path>
     owning_contract: <owning evaluator/static/review/artifact contract>
     mechanism_review: <optional deterministic mechanism-review checks>
     artifact_contract: <optional stale/missing artifact contract evidence>
     redaction:
       hidden_seed_ids_absent: true
       hidden_stress_details_absent: true
       credentials_absent: true
       repo_local_skill_bodies_absent: true
       generated_artifact_dumps_absent: true
   stdout_tail: <last ~50 relevant stdout lines>
   stderr_tail: <last ~50 relevant stderr lines>
   command_log_path: <workflow log or terminal transcript path if available>
   command_started_at: <UTC timestamp>
   command_finished_at: <UTC timestamp>
   duration_seconds: <float>
   timeout_seconds: <optional timeout that fired>
   run_dir: <resolved discovery run directory>
   attempt: <current attempt number>
   repair_count: <repairs already delegated before this failure>
   validation_budget: parent_workflow_single_failure
   git:
     mode: audit | checkpoint
     branch: <git branch at workflow start>
     base_commit: <git rev-parse HEAD captured at preflight>
     initial_status: <initial git status --porcelain=v1 -uall>
     protected_initial_dirty_files: [<paths approved by user, if any>]
     pre_repair_status: <git status --porcelain=v1 -uall before delegation>
     pre_repair_changed_files: [<git diff --name-only before delegation>]
     pre_repair_diff_stat: <git diff --stat before delegation>
   prior_repairs:
     - root_cause: <one line>
       files_changed: [<paths>]
       validation: <rerun/test summary>
   ```

   If the command was a task-packet-selection or candidate-selection step, also
   include whether stdout was empty, multi-line, or unparsable. If the command
   was `discover-contract-check`, include only redacted diagnostics from the
   JSON report or human summary, the report path, hard-error status, and
   `next_action`; never paste hidden seed IDs, hidden stress details,
   credentials, or raw generated telemetry.
   When a failed evaluator/review/runner artifact already contains a redacted
   `repair_context`, copy only that bounded object into
   `CommandFailureContext`. Prefer `evaluation_diagnosis.json`, `score.json`
   gate details, `runtime_hot_path_gate.json`, review records, and candidate
   evidence packs as sources. Do not paste generated artifact dumps, hidden
   stress details, hidden seed IDs, credentials, or repo-local skill file
   bodies.
2. If `repair_count >= MAX_REPAIRS`, jump to Step 7. Otherwise increment
   `repair_count` and append `failure_context_emitted` to the workflow journal.
3. Launch exactly ONE foreground repair sub-agent for this failure. Use the
   platform's task/sub-agent tool; do not run it in the background and do not
   launch parallel repair agents. The sub-agent prompt must:
   - State that the parent is iterating the README "Runnable discovery
     commands" sequence and a step just failed.
   - Provide the complete `CommandFailureContext` above and state that it is the
     authoritative failure input.
   - Instruct it to read and follow
     `.cursor/skills/terminal-error-fix/SKILL.md`. If that skill asks for a
     terminal scan, use its documented `CommandFailureContext` path instead of
     Cursor terminal discovery.
   - State that `terminal-error-fix` is the only top-level skill for the repair;
     do not run `code-fix`, `start-phase`, `finish-phase`,
     `implement-whole-plan`, or another broad workflow skill.
   - If `repair_context.failure_category` is `hidden_cpu_sync`,
     `runtime_gpu_hot_path`, `semantic_drift`, or
     `unreproducible_artifact`, say that the category is repo-maintainer
     guidance for `terminal-error-fix`; do not ask the sub-agent to run a
     second top-level skill or to route repo-local skill paths, file bodies, or
     generated dumps to candidate prompts or agent runtimes.
   - Require it to rerun the failing command from `CommandFailureContext.command`
     after any fix, not a compound shell group or an earlier README step.
   - Forbid `git commit`, `git push`, PR creation, stash, reset, checkout, run
     directory wiping, README command reordering, and launching additional
     sub-agents.
   - Require it to explain any edit to a file listed in
     `git.protected_initial_dirty_files`.
   - Require a short structured report back using exactly these keys:
     `ROOT_CAUSE`, `FILES_CHANGED`, `REGRESSION`, `VALIDATION_COMMANDS`,
     `RERUN_RESULT`, `PARTIALLY_VALIDATED`, `STALE_GENERATED_ARTIFACT`,
     `ENVIRONMENT_BLOCKED`, `PROTECTED_FILES_TOUCHED`, and `GIT_ACTIONS`.
     `GIT_ACTIONS` must be `none` unless the user explicitly requested
     checkpoint commits and the parent performed them after the repair.
   - If the rerun still fails after a source fix and the sub-agent believes the
     only remaining failure is a pre-repair generated discovery artifact, require
     it to report `STALE_GENERATED_ARTIFACT: yes`, the artifact path(s), why the
     artifact was generated before the repair, why the command only consumed the
     stale artifact, and which repaired producer path will regenerate it during a
     clean restart. Do not use this label for source files, configs, environment
     failures, missing dependencies, credentials, or artifacts outside
     `CommandFailureContext.run_dir`.
4. When the sub-agent returns, record only its structured report in the
   workflow journal. Do not paste its full transcript into the parent context.
5. Parent review gate before restart:
   - Run `git status --porcelain=v1 -uall`, `git diff --name-only`, and
     `git diff --stat` from the repo root.
   - If source files changed, run `git diff --check`.
   - Confirm the reported changed files are plausibly tied to the root cause and
     the failing command surface. If unrelated files changed, stop and ask the
     user before continuing. Stop and ask the user before continuing whenever
     file ownership is unclear. Do not auto-revert user or sub-agent changes.
   - Confirm no protected initial dirty file changed unless the
     `CommandFailureContext` authorized that file and the sub-agent report
     explains why the root-cause fix required it.
   - If the repair touched generated-artifact contracts, prompts, manifests,
     output paths, allowlists, hashes, schemas, harness handoff, review lookup,
     or evaluator lookup, confirm the diff repairs the producer and consumer
     sides together. Reject fixes that only widen permissions, relax a
     downstream guard, rewrite one stale artifact, or change prompt wording
     without schema/harness validation.
   - Confirm generated discovery run artifacts are not mixed into source fixes
     or checkpoint commits unless the user explicitly approved tracking them.
   - If the report is missing any required structured key, a root cause, rerun
     result, or regression status, treat the repair as incomplete and ask the
     user how to proceed.
   - If the report is marked `PARTIALLY_VALIDATED: yes`, accept it through the
     parent gate only for one of these two explicitly bounded cases:
     - Pure environment gap: the missing evidence is environmental, no code
       change was made, and the report explains why rerunning after user or
       infrastructure action is required. This proceeds to Step 7, not a clean
       restart.
     - `STALE_GENERATED_ARTIFACT: yes`: the exact failing-command rerun still
       fails only because it reads one or more artifacts under the resolved
       `run_dir` that were generated before the repair. This is not a success
       state; it is permission for the parent to restart from Step 3 so Step 3a
       wipes the run directory and the README sequence regenerates the artifact
       through the repaired producer path.
   - Accept `STALE_GENERATED_ARTIFACT: yes` only when all of the following are
     true:
     1. The reported stale path(s) are inside `CommandFailureContext.run_dir`
        and are generated discovery outputs, not source files, configs, tests,
        committed fixtures, or files outside the resolved discovery run tree.
     2. The repair changed source/tests/docs tied to the producer or validator
        root cause and did not edit the reported generated artifact(s).
     3. The report includes a regression test or deterministic validation that
        exercises the repaired producer/validator contract and passed.
     4. Parent review confirms no generated run artifacts are staged or mixed
        into source fixes unless explicitly approved by the user.
     5. The next action is the normal Step 5 restart, which returns to Step 3a
        and wipes the whole run directory before re-running the README sequence.
        Do not patch the artifact in place, skip earlier README steps, or resume
        after the stale artifact.
   - If the same command or same invariant fails again after a clean restart
     regenerates fresh artifacts, do not classify it as stale for the same root
     cause. Treat it as an unresolved repair and delegate a new root-cause pass
     or stop at the repair cap.
   - For any other `PARTIALLY_VALIDATED: yes` report, stop and ask the user.
   - In Checkpoint Mode only, parent may stage and commit the reviewed repair
     after this gate passes. Commit only files tied to the root cause and
     regression coverage; do not stage unrelated user changes or run artifacts.
   - Append `parent_gate` to the workflow journal with accepted/rejected status
     and the git diff summary.

If the sub-agent reports `ENVIRONMENT_BLOCKED: yes` and no code change was made
(for example no GPU access, missing dependency outside repo scope, missing model
credential, or sandbox/network restriction), jump to Step 7 after recording the
blocker in the journal.

## Step 5. Restart from the beginning

After a successful sub-agent fix, or after a narrowly accepted
`STALE_GENERATED_ARTIFACT: yes` partial validation, return to Step 3. That
hands control to Step 3a, which wipes the run directory before re-running. Do
not skip already-passed steps and do not preserve any artifact written by the
previous attempt — the user's intent is to confirm the whole sequence is green
from a clean `artifacts/discovery/ts1_run/` in a single uninterrupted run.

If the README's `### Runnable discovery workflow` section was edited by the
fix, re-resolve the sequence (Step 2) before re-running so Step 3a wipes the
correct run directory.

Increment `attempt` immediately before returning to Step 3a and append
`workflow_restarted` to the journal.

## Step 6. Success report

When the mandatory sequence exits zero in one attempt, any optional
one-candidate promotion skips are journaled, and the final findings report
contract is satisfied, report to the user:

- Total attempts taken and a one-line summary of each repair sub-agent's root
  cause + files changed.
- Workflow journal directory and the final command-log path set.
- Git provenance: branch, base commit, final HEAD, final `git status --short`,
  and any checkpoint commits created. In Audit Mode, state that no commits were
  made.
- Final findings report path, result classification, candidate-count summary,
  TS1 status, TS2 pass-through or exclusion summary, redaction-check status, and
  whether any candidate outperformed the configured `(s, S)` baseline.
- The artifact tree produced under `artifacts/discovery/ts1_run/` (top-level
  paths, e.g. `baseline/`, `ideas/`, `selector/`, `task_packets/`,
  `evaluations/`, final report artifacts, and `human_decisions/` when present).
- Reminder: this skill does not commit. Ask the user before staging or
  committing.

## Step 7. Stop on cap or unfixable failure

If `repair_count >= MAX_REPAIRS`, the sub-agent reported an unfixable failure,
or command execution finished but the final findings report contract is blocked:

- Print the last failing command, exit code, and the captured output tail.
- Summarize each prior repair attempt: root cause, files changed, why the
  sequence still failed afterward.
- For `blocked_artifact_contract`, print the missing or invalid report contract
  field, such as missing final report artifact, missing 10-NN artifact count,
  missing TS2 pass-through/exclusion status, missing `(s,S)` comparison
  summary, missing artifact citations, or missing redaction evidence.
- For a stopped preflight, print the preflight report path, diagnostic count,
  hard-error status, next action, and the redacted diagnostic codes. State
  explicitly that diagnostics explain contract blockers but do not replace
  final report evidence.
- Print the workflow journal directory and the last command log path.
- Print the current git branch, base commit, final `git status --short`, and
  whether any protected initial dirty files were touched.
- Ask the user how to proceed. Do not silently retry past the cap.

## Step 8. When to ask the user

Ask a code or architecture question only when blocked. Acceptable triggers:

- The README `### Runnable discovery workflow` block is missing, malformed, or
  ambiguous and Step 2 cannot resolve a sequence.
- A failure straddles two contracts (e.g., simulator + discovery) and only
  the user can pick which side to repair.
- A sub-agent reports two distinct candidate root causes with comparable
  evidence and you must pick one to apply.

Never ask:

- Which idea / node / candidate to choose — pick the first one.
- Whether to proceed to the next command — proceed.
- Whether to retry after a fix — retry.
