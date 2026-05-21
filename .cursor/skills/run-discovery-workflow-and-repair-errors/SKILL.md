---
name: run-discovery-workflow-and-repair-errors
description: Run the README.md "Runnable discovery commands" sequence end-to-end against a fresh `artifacts/discovery/ts1_run/` each attempt and, when any command fails, delegate the fix to a sub-agent terminal-error-fix run so the parent context window stays clean. After every successful fix, wipe the run directory and restart the sequence from the first command, continuing until the entire sequence completes. Use when the user invokes `/run-discovery-workflow-and-repair-errors`, or asks to execute the README discovery commands while auto-repairing terminal errors.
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

## Step 1. Load governing context

Read in order:

1. `docs/agent_governance.md`.
2. The `## Multi-Agent Policy Discovery` section of `README.md`, specifically
   the fenced bash block under **"Runnable discovery commands:"**. That block
   is the AUTHORITATIVE command sequence. Do not hardcode the sequence into
   this skill; re-read it every run so README edits propagate.

If the section is missing or the fenced bash block does not parse, stop and
ask the user.

## Step 2. Resolve the command sequence

Walk the bash block top-to-bottom. Each `uv run inventory-lab ...` invocation
and the inline `DISCOVERY_CANDIDATE_NODE_ID=$(...)` shell assignment is one
"step". Comments (`# ...`) mark step boundaries; preserve original order.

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

No other commands in the README need adaptation. Run everything else verbatim,
including `--resume` on `discover-run` and `--gate ts2_scaled_stress` on the
finalist stress evaluation.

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
- The `DISCOVERY_CANDIDATE_NODE_ID=$(...)` line, the `discover-promote` step,
  and the `discover-human-decision` step must share a shell session so the
  variable is available. Chain them in one Shell call with `&&`, or run them
  sequentially in the same persistent shell.
- After each Shell call, inspect the exit code:
  - Exit code `0` and no fatal stderr: continue to the next step.
  - Non-zero exit code: go to Step 4.
- Treat an empty `DISCOVERY_CANDIDATE_NODE_ID` after the python `-c` line as a
  failure (no candidate produced); fall through to Step 4.

If every step in the resolved sequence exits zero in a single attempt, go to
Step 6.

## Step 4. Delegate the fix to a sub-agent

When a step fails:

1. Capture the failing command exactly as run, the exit code, the cwd, and
   the last ~50 lines of stdout/stderr.
2. Increment `attempt`. If `attempt > MAX_ATTEMPTS`, jump to Step 7.
3. Launch ONE `generalPurpose` sub-agent (Task tool, foreground, not
   background). The sub-agent prompt must:
   - State that the parent is iterating the README "Runnable discovery
     commands" sequence and a step just failed.
   - Instruct it to read and follow
     `.cursor/skills/terminal-error-fix/SKILL.md` end to end (Steps 1-8).
   - Pre-populate the failing command, cwd, exit code, and the captured
     output tail so the sub-agent does not need to scan the terminals folder.
   - Forbid `git commit`, `git push`, or PR creation.
   - Require a short structured report back: root cause (one line), files
     changed (paths only), regression test added (path/name), rerun result
     (exit code), and any `PARTIALLY VALIDATED` flag.
4. When the sub-agent returns, record only its structured report. Do not paste
   its full transcript into the parent context.

If the sub-agent reports that the failure is an environment issue it cannot
fix (no GPU, missing dependency outside repo scope, etc.) and that no code
change was made, jump to Step 7.

## Step 5. Restart from the beginning

After a successful sub-agent fix, return to Step 3. That hands control to
Step 3a, which wipes the run directory before re-running. Do not skip
already-passed steps and do not preserve any artifact written by the previous
attempt — the user's intent is to confirm the whole sequence is green from a
clean `artifacts/discovery/ts1_run/` in a single uninterrupted run.

If the README's "Runnable discovery commands" section was edited by the fix,
re-resolve the sequence (Step 2) before re-running so Step 3a wipes the
correct run directory.

## Step 6. Success report

When the full sequence exits zero in one attempt, report to the user:

- Total attempts taken and a one-line summary of each repair sub-agent's root
  cause + files changed.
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
- Ask the user how to proceed. Do not silently retry past the cap.

## Step 8. When to ask the user

Ask a code or architecture question only when blocked. Acceptable triggers:

- The README "Runnable discovery commands" block is missing, malformed, or
  ambiguous and Step 2 cannot resolve a sequence.
- A failure straddles two contracts (e.g., simulator + discovery) and only
  the user can pick which side to repair.
- A sub-agent reports two distinct candidate root causes with comparable
  evidence and you must pick one to apply.

Never ask:

- Which idea / node / candidate to choose — pick the first one.
- Whether to proceed to the next command — proceed.
- Whether to retry after a fix — retry.
