---
name: run-discovery-workflow-and-repair-errors
description: Resolve every executable statement in the README.md "Automated repair workflow sequence" bash block under "Runnable discovery commands", run it end-to-end against a fresh `artifacts/discovery/ts1_run/` each attempt, and delegate any failing command to a sub-agent terminal-error-fix run using a structured CommandFailureContext. After every successful fix, wipe the run directory and restart the sequence from the first command, continuing until the entire sequence completes. Use when the user invokes `/run-discovery-workflow-and-repair-errors`, or asks to execute the README discovery commands while auto-repairing terminal errors.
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

## Sub-Agent and Skill Boundary

Use sub-agents only as isolated repair workers. The parent agent owns workflow
state and must stay the single authority for:

- reading `docs/agent_governance.md` and the README command block;
- resolving, adapting, and executing the command sequence;
- wiping the run directory at attempt boundaries;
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
full workflow, wipe artifacts, commit, push, stash, reset, or coordinate other
agents. The repair worker fixes one root cause, reruns the one failing command,
adds regression coverage when feasible, and returns a structured report.

## Git Safety and Provenance

Git is an audit and ownership boundary for this workflow, not a cleanup tool.
Default to **Audit Mode**:

- Do not commit, push, stash, reset, checkout, clean, or auto-revert.
- Parent records git state before the workflow, before each repair, and after
  each repair.
- Parent reviews changed files before restarting the README sequence.
- Sub-agents never perform git state changes.

### Optional Checkpoint Mode

Only use Checkpoint Mode when the user explicitly asks for git checkpointing or
commits. In that mode the parent, not the repair sub-agent:

1. Creates or confirms a dedicated repair branch before the first attempt.
2. Commits exactly one verified root-cause repair at a time after the parent
   post-repair gate passes.
3. Writes commit messages that include the failing command, root cause, and
   regression test.
4. Never commits generated discovery run artifacts unless repo policy and the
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

## Step 1. Load governing context

Read in order:

1. `docs/agent_governance.md`.
2. The `## Multi-Agent Policy Discovery` section of `README.md`, specifically
   the fenced bash block under **"Automated repair workflow sequence:"** inside
   **"Runnable discovery commands:"**. That block is the AUTHORITATIVE command
   sequence. Later tier snippets are operator references only. Do not hardcode
   the sequence into this skill; re-read it every run so README edits propagate.

If the section, the automated sequence heading, or its fenced bash block is
missing or malformed, stop and ask the user.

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
   `DISCOVERY_TASK_PACKET=$(...)` and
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
- `DISCOVERY_CANDIDATE_NODE_ID=$(uv run inventory-lab discover-select-candidate ...)`

Do not add new command-substitution forms implicitly. If README needs another
dynamic selection, update this skill and its regression tests first.

At minimum, the current README block must resolve the two context-inspection
commands:

- `uv run python -c "... context/context_pack.json ..."`
- `uv run python -c "... analysis_evidence/analysis_evidence_pack.json ..."`

If either command is omitted by resolution, stop and fix the resolver logic
before executing the workflow.

### `discover-plan-candidates --interactive` adaptation

The README's `discover-plan-candidates` step passes `--interactive`, which
prompts on stdin for explicit idea selection (`_interactive_idea_ids` in
`src/inventory_lab/cli.py`). That will hang under this skill. Adapt the step:

1. Drop `--interactive` from the command line.
2. Parse `artifacts/discovery/ts1_run/ideas/index.jsonl` and pick exactly
   ONE `idea_id` using the simplicity rule below. Append a single
   `--idea-id <id>` flag. Do not pass multiple `--idea-id` flags even though
   the CLI option is repeatable.
3. If `index.jsonl` does not exist yet (e.g., `discover-suggest` has not
   produced it), run `discover-plan-candidates` without `--interactive` and
   without `--idea-id`. NAT will select ideas. If that downstream step then
   fails, the repair loop in Step 4 handles it.

No other commands in the README need adaptation. Run every other resolved step
verbatim after durable variable substitution, including the standalone
`uv run python -c ...` inspection commands, `--resume` on `discover-run`, and
`--gate ts2_scaled_stress` on the finalist stress evaluation.

### Candidate selection autonomy: simplest-for-testing rule

Whenever the workflow surfaces multiple candidate options (idea IDs, node
IDs, gate names, etc.), select exactly ONE option and proceed. Do not pass
multiple values, do not fan out, and do not ask the user. Bias selection
toward the SIMPLEST option that exercises the command — the goal is to keep
the test loop fast and reduce the surface area where failures can originate.

Apply this priority order, picking the first non-empty tier:

1. Closed-form / non-trainable policies: ideas whose `novelty_diversity_tag`
   contains `base_stock`, `s_s`, `ss_policy`, or any `builtin:` candidate
   referenced by the README (e.g. `builtin:no_order`). These need no
   training, so a failure is almost certainly a real bug, not a training
   artifact.
2. Centralized neural baselines: tags containing `centralized_mlp` or
   `mlp_policy` (single network, simplest neural option).
3. Decentralized neural variants: tags containing `decentralized_mlp`.
4. Graph neural networks: tags containing `gnn_policy` or `gnn` (most
   complex, slowest to evaluate; last resort).
5. None of the above match: pick the FIRST line of the relevant index
   (`index.jsonl`, `candidate_store.json`, etc.) deterministically.

Within a tier, break ties by lexicographic `idea_id` / `node_id` so
selection is reproducible across reruns.

Architecture and code questions still go to the user (Step 8).

## Step 3. Execute the sequence

Initialize:

```
attempt = 1
MAX_ATTEMPTS = 5
```

Run the Git Preflight from "Git Safety and Provenance" before attempt 1. If
Checkpoint Mode was explicitly requested, establish the branch before any run
directory wipe or repair delegation.

### Step 3a. Wipe the run directory before every attempt

The user's intent is that each attempt starts from a clean slate so prior
ideas, candidate evaluations, NAT failure diagnostics, prompts, task packets,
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
- Do not chain README steps with `&&`, `;`, pipes, or a persistent shell solely
  to share transient state. Chaining stateful promotion commands makes the
  failure envelope ambiguous and can duplicate artifacts during repair reruns.
- Treat `DISCOVERY_TASK_PACKET=$(...)` and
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
     `"$DISCOVERY_CANDIDATE_NODE_ID"` before execution. The command recorded in
     the failure envelope must be the exact command as executed after
     substitution.
- After each Shell call, inspect the exit code:
  - Exit code `0` and no fatal stderr: continue to the next step.
  - Non-zero exit code: go to Step 4.

If every step in the resolved sequence exits zero in a single attempt, go to
Step 6.

## Step 4. Delegate the fix to a sub-agent

When a step fails:

1. Capture a structured `CommandFailureContext`. This context is the
   authoritative ground truth for the repair sub-agent:

   ```yaml
   command: <exact command as executed after any allowed substitution>
   original_readme_step: <logical README command before skill adaptation>
   adapted_command: <command after dropping --interactive or substituting node id, if different>
   cwd: <repo root or recorded cwd>
   exit_code: <integer>
   stdout_tail: <last ~50 relevant stdout lines>
   stderr_tail: <last ~50 relevant stderr lines>
   run_dir: <resolved discovery run directory>
   attempt: <current attempt number>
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
   include whether stdout was empty, multi-line, or unparsable.
2. Increment `attempt`. If `attempt > MAX_ATTEMPTS`, jump to Step 7.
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
   - Require it to rerun the failing command from `CommandFailureContext.command`
     after any fix, not a compound shell group or an earlier README step.
   - Forbid `git commit`, `git push`, PR creation, stash, reset, checkout, run
     directory wiping, README command reordering, and launching additional
     sub-agents.
   - Require it to explain any edit to a file listed in
     `git.protected_initial_dirty_files`.
   - Require a short structured report back: root cause (one line), files
     changed (paths only), regression test added or updated (path/name),
     validation commands, rerun result (exit code), and
     `PARTIALLY_VALIDATED: yes|no`.
   - If the rerun still fails after a source fix and the sub-agent believes the
     only remaining failure is a pre-repair generated discovery artifact, require
     it to report `STALE_GENERATED_ARTIFACT: yes`, the artifact path(s), why the
     artifact was generated before the repair, why the command only consumed the
     stale artifact, and which repaired producer path will regenerate it during a
     clean restart. Do not use this label for source files, configs, environment
     failures, missing dependencies, credentials, or artifacts outside
     `CommandFailureContext.run_dir`.
4. When the sub-agent returns, record only its structured report. Do not paste
   its full transcript into the parent context.
5. Parent review gate before restart:
   - Run `git status --porcelain=v1 -uall`, `git diff --name-only`, and
     `git diff --stat` from the repo root.
   - Confirm the reported changed files are plausibly tied to the root cause and
     the failing command surface. If unrelated files changed, stop and ask the
     user before continuing. Stop and ask the user before continuing whenever
     file ownership is unclear. Do not auto-revert user or sub-agent changes.
   - Confirm no protected initial dirty file changed unless the
     `CommandFailureContext` authorized that file and the sub-agent report
     explains why the root-cause fix required it.
   - Confirm generated discovery run artifacts are not mixed into source fixes
     or checkpoint commits unless the user explicitly approved tracking them.
   - If the report is missing a root cause, rerun result, or regression status,
     treat the repair as incomplete and ask the user how to proceed.
   - If the report is marked `PARTIALLY_VALIDATED: yes`, continue only for one
     of these two explicitly bounded cases:
     - Pure environment gap: the missing evidence is environmental, no code
       change was made, and the report explains why rerunning after user or
       infrastructure action is required.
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
     or stop at the attempt cap.
   - For any other `PARTIALLY_VALIDATED: yes` report, stop and ask the user.
   - In Checkpoint Mode only, parent may stage and commit the reviewed repair
     after this gate passes. Commit only files tied to the root cause and
     regression coverage; do not stage unrelated user changes or run artifacts.

If the sub-agent reports that the failure is an environment issue it cannot
fix (no GPU, missing dependency outside repo scope, etc.) and that no code
change was made, jump to Step 7.

## Step 5. Restart from the beginning

After a successful sub-agent fix, or after a narrowly accepted
`STALE_GENERATED_ARTIFACT: yes` partial validation, return to Step 3. That
hands control to Step 3a, which wipes the run directory before re-running. Do
not skip already-passed steps and do not preserve any artifact written by the
previous attempt — the user's intent is to confirm the whole sequence is green
from a clean `artifacts/discovery/ts1_run/` in a single uninterrupted run.

If the README's "Runnable discovery commands" section was edited by the fix,
re-resolve the sequence (Step 2) before re-running so Step 3a wipes the
correct run directory.

## Step 6. Success report

When the full sequence exits zero in one attempt, report to the user:

- Total attempts taken and a one-line summary of each repair sub-agent's root
  cause + files changed.
- Git provenance: branch, base commit, final HEAD, final `git status --short`,
  and any checkpoint commits created. In Audit Mode, state that no commits were
  made.
- The artifact tree produced under `artifacts/discovery/ts1_run/` (top-level
  paths, e.g. `baseline/`, `ideas/`, `selector/`, `task_packets/`,
  `evaluations/`, `human_decisions/`).
- Reminder: this skill does not commit. Ask the user before staging or
  committing.

## Step 7. Stop on cap or unfixable failure

If `attempt > MAX_ATTEMPTS` or the sub-agent reported an unfixable failure:

- Print the last failing command, exit code, and the captured output tail.
- Summarize each prior repair attempt: root cause, files changed, why the
  sequence still failed afterward.
- Print the current git branch, base commit, final `git status --short`, and
  whether any protected initial dirty files were touched.
- Ask the user how to proceed. Do not silently retry past the cap.

## Step 8. When to ask the user

Ask a code or architecture question only when blocked. Acceptable triggers:

- The README automated repair workflow block is missing, malformed, or
  ambiguous and Step 2 cannot resolve a sequence.
- A failure straddles two contracts (e.g., simulator + discovery) and only
  the user can pick which side to repair.
- A sub-agent reports two distinct candidate root causes with comparable
  evidence and you must pick one to apply.

Never ask:

- Which idea / node / candidate to choose — pick the first one.
- Whether to proceed to the next command — proceed.
- Whether to retry after a fix — retry.
