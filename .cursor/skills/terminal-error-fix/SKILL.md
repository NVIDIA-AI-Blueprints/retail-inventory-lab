---
name: terminal-error-fix
description: Diagnose a failing command from either a structured CommandFailureContext or a Cursor terminal, identify the underlying root cause with cited evidence, reject bandaid patches, then apply and verify a senior-engineer fix. Use when the user explicitly invokes `/terminal-error-fix` or asks to root-cause and fix the most recent command failure without bandaids.
disable-model-invocation: true
---

# Terminal Error Fix

User intent (verbatim):

> review the error in the terminal. Identify the root cause of the failure.
> Suggest a fix that is not a bandaid fix and is a sr developer fix addressing
> the root cause

This skill executes that intent with explicit guardrails so the agent does not
accept a fix that hides the defect. The skill applies the fix and verifies it
in this repo. Inventory-lab governance still applies; do not soften simulator,
discovery, GPU, seed, artifact, or wrapper rules to make an error go away.

## Step 1. Locate the failing command

This skill supports two authoritative failure inputs:

1. A structured `CommandFailureContext` supplied by a parent workflow such as
   `run-discovery-workflow-and-repair-errors`.
2. A Cursor terminal failure discovered from the terminals folder.

Prefer `CommandFailureContext` when present. It is the ground truth for command,
cwd, exit code, stdout/stderr tail, run directory, and prior repair attempts;
do not scan Cursor terminals or replace it with a different terminal failure.
The expected shape is:

```yaml
command: <exact command as executed>
original_readme_step: <optional original logical README command>
adapted_command: <optional adapted command>
cwd: <working directory>
exit_code: <integer>
stdout_tail: <last relevant stdout lines>
stderr_tail: <last relevant stderr lines>
run_dir: <optional discovery run directory>
attempt: <optional parent attempt number>
git:
  mode: audit | checkpoint
  branch: <optional branch name>
  base_commit: <optional preflight commit>
  initial_status: <optional initial porcelain status>
  protected_initial_dirty_files: [<optional paths>]
  pre_repair_status: <optional porcelain status before delegation>
  pre_repair_changed_files: [<optional paths>]
  pre_repair_diff_stat: <optional diff stat before delegation>
prior_repairs:
  - root_cause: <one line>
    files_changed: [<paths>]
    validation: <rerun/test summary>
```

If no `CommandFailureContext` was supplied, use Cursor terminal discovery. The
Cursor session injects a "Terminals folder" path into the agent's system context
(e.g. `/Users/<user>/.cursor/projects/<workspace-id>/terminals/`). Each
`<id>.txt` file starts with a metadata header:

```
---
pid: <int>
cwd: <path>
last_command: <command>
last_exit_code: <int>
---
```

1. List the terminals folder. For each `*.txt`, read the header only
   (`head -n 10 *.txt` is sufficient).
2. Auto-select the terminal whose `last_exit_code` is non-zero AND whose file
   was modified most recently. Treat empty `last_exit_code` as "still running"
   and skip it unless nothing else has failed.
3. If multiple terminals tie, prefer the one whose `last_command` matches what
   the user was just working on (cwd in this repo, or command name visible in
   recent assistant turns).
4. If no failing terminal is found, stop and tell the user:
   "No terminal with a non-zero last_exit_code found. Tell me which terminal id
   to use, or paste the failing output."
5. If the selected terminal's body is truncated, ambiguous, or missing the
   actual error (only a prompt and exit code), stop and ask the user to rerun
   with verbose flags (`-v`, `--tb=long`, `RUST_BACKTRACE=1`,
   `PYTHONFAULTHANDLER=1`, etc.) instead of guessing.

Record the failing command, exit code, cwd, and the last ~50 lines of relevant
output from whichever authoritative input was selected. These are the only
ground truth allowed for the rest of the skill. If the context includes a
`git.protected_initial_dirty_files` list, do not modify those files unless the
root cause requires it; explain any such edit in the final report.

## Step 2. Load governing context

Read `docs/agent_governance.md` first. Then read additional docs based on what
the failing command touches:

- Simulator, transition, cost, reward, KPI, action, observation, rollout, or
  policy: `docs/math_appendix.md`, `docs/simulator_tests.md`.
- Discovery evaluator, candidates, score JSON, candidate records, seeds,
  artifacts, or `discover-evaluate`:
  `docs/algorithmic-discovery/discovery-subsystem.md`, plus `docs/config_schema.md`.
- Graph compilation, topology CSVs, scenario wiring, masks, dimensions:
  `docs/data_contract.md`, `configs/networks/COMPILED_GRAPH_SPEC.md`.
- Training, PPO, rollout buffers, trainable candidates, rewards, curricula:
  `docs/training_rules.md`.
- Agent orchestration, prompt context, LLM routing, NIM, NeMo Agent Toolkit,
  held-out seeds: `docs/agent_roles_and_routing.md`.

If `PLAN.md` calls out a Current Phase, note it but do not gate the fix on it;
this skill is a triage workflow, not a phase lifecycle workflow.

## Step 3. Identify the root cause (evidence-based)

Symptom is what the terminal printed. Root cause is the underlying defect that
made the symptom inevitable. They are rarely the same line.

Required steps:

1. Locate the file and line that emitted the error (traceback frame, compiler
   diagnostic, linker symbol, lint rule, etc.).
2. Read that code AND its caller(s), the contract it claims to satisfy
   (docstring, type hints, schema, config validator), and any test that exercises
   it.
3. Form a single hypothesis about the underlying defect. Common categories:
   - Broken invariant (precondition, shape, dtype, device, ordering, units).
   - Missing or wrong validation in a config / schema / serializer.
   - Race or non-determinism (seed not threaded through, shared mutable state).
   - Environment mismatch (CUDA visibility, dependency version, missing extra).
   - Contract drift (caller and callee disagree about types, units, or
     ownership).
   - Dead branch reachable due to a feature flag or new config.
4. Confirm the hypothesis by predicting one additional observable consequence
   it would produce (e.g. "if this is the cause, calling X with Y also fails")
   and checking the code or running a minimal probe. If the hypothesis cannot
   make a falsifiable prediction, it is not yet a root cause.
5. Cite evidence: terminal log excerpt, file:line ranges, and the contract
   that was violated. No fix is allowed without a cited root cause.

If after a reasonable search the evidence is still ambiguous, stop and report
what is known and what additional output would disambiguate it. Do not guess.

## Step 4. Reject bandaid patches

A bandaid is any change that makes the failing command exit zero without
repairing the underlying defect. Forbidden by default:

- Blanket `try/except: pass`, `except Exception`, or `catch (e) {}` that
  swallows the failure with no rethrow, no logging upgrade, and no real
  recovery.
- Deleting, skipping, or relaxing the failing test, assertion, validator, or
  type guard that is catching the real bug. Marking with `@pytest.mark.skip`,
  `xfail`, `xit`, `it.skip`, etc., counts as bandaid unless the test itself
  is wrong and that is documented.
- Suppressing diagnostics: `# noqa`, `# type: ignore`, `eslint-disable`,
  `@ts-ignore`, `-Wno-...`, broad linter rule disables.
- Pinning a dependency to an older version without proving the new version
  changed the contract that the caller depended on. "Worked before" is not
  evidence.
- Hardcoding a value that should come from config, env, or a compiled
  artifact, in order to bypass a config or graph-loading bug.
- Retry loops, sleeps, or timeouts wrapped around a deterministic failure.
- Adding a default value (`getattr(x, "y", None)`, `?? null`, `dict.get`) that
  hides a missing field which the caller actually requires.
- Catching the original exception only to re-log it as a warning so the run
  continues with corrupt state.
- Broadening sandbox or candidate import permissions, prompt context,
  filesystem access, or network access to make code run.

Inventory-lab specific bandaid patterns, also forbidden:

- Softening a simulator contract (transition, feasibility, cost, reward, KPI,
  inventory non-negativity, lost-sales/backorder semantics) so a test or
  rollout passes.
- Moving rollout work off GPU, calling `.cpu()`/`.numpy()`/`.item()`/Python
  loops over envs to silence a CUDA or shape error, when the true fix is
  repairing the GPU-native path.
- Changing seed semantics (search vs validation vs promotion split, hidden
  promotion seeds, CRN behavior) to make discovery look healthy.
- Letting candidate code define simulator semantics, final ranking metrics,
  or artifact paths to escape an evaluator-side bug.
- Editing a compiled graph artifact, manifest, or score JSON in place rather
  than fixing the producer.

If the only change that makes the symptom disappear is on this list, the
proposed fix is not the root-cause fix. Return to Step 3.

## Step 5. Present the senior-engineer fix

Before editing, print this block to the user. Use exactly these fields so the
output is auditable:

```
Symptom:           <one line - what the terminal showed>
Failing command:   <the exact command from last_command>
Evidence:          <log excerpt + file:line(s)>
Root cause:        <underlying defect, not the symptom>
Why bandaids fail: <name 1-2 obvious patches and why each masks the defect>
Proposed fix:      <smallest change that repairs the root cause>
Blast radius:      <other call sites or behaviors that may shift>
Verification plan: <command rerun + regression test you will add>
```

If the proposed fix touches simulator semantics, discovery contracts, GPU hot
paths, seeds, candidate sandboxing, score JSON, or compiled graphs, also state
the MDP element(s) and contract section affected. If the mapping is unclear,
stop and surface that to the user instead of editing.

## Step 6. Apply the fix

Make the smallest change that resolves the root cause. Apply the same
safeguards as `.cursor/skills/code-fix/SKILL.md` Step 4:

1. Smallest behavior change consistent with the root cause.
2. Preserve repo naming decisions; do not rename across modules opportunistically.
3. Do not broaden candidate permissions, prompt context, filesystem access,
   network access, or simulator mutation scope to make the test pass.
4. Do not add wrapper-owned feasibility, cost, reward, transition, stochastic,
   or KPI semantics.
5. Keep rollout and candidate `act()` hot paths GPU-native.
6. Prefer existing config models, serializers, CLI patterns, and test
   fixtures over new ones.
7. Leave unrelated user changes untouched.

Do not commit. Commits and PRs are out of scope unless the user asks.

## Step 7. Verify

Both verifications are required when feasible:

1. **Rerun the failing command verbatim** from the recorded `cwd`. Capture the
   new exit code and a short tail of output. Exit code zero is necessary but
   not sufficient.
2. **Add a regression check** that would have caught the original failure:
   - Python failures: add a unit, integration, or invariant test under
     `tests/` that fails on the pre-fix code and passes on the fix. Place it
     near sibling tests for the affected module.
   - Lint, type, or schema failures: add the offending input as a fixture or
     extend an existing config/schema test so the validator catches it next
     time.
   - Build, env, or tooling failures: add a check to the relevant script,
     `pyproject.toml` extra, `verify-env` checklist, or CI job. If no
     automation seam exists, document the manual check in the affected doc.
   - GPU or sandbox-only failures: add a CPU-safe regression test where
     possible; if the failure mode is genuinely GPU-only, add a `gpu`-marked
     test and note the gap in the report.

Then run the minimum repo gates from `.cursor/skills/code-fix/SKILL.md`
Step 5:

```
uv run python -m pytest --collect-only -q
uv run python -m ruff check src/ tests/
```

Plus targeted tests for whatever surface the fix touched (discovery,
simulator, graph/config, training, GPU smoke, docs hygiene). Do not stack the
full regression suite unless diagnostics require it.

If the rerun still fails, the regression test does not fail without the fix,
or a targeted test fails because of the fix, return to Step 3. Do not declare
success on partial verification; mark it `PARTIALLY VALIDATED` instead.

## Step 8. Report

Print to the user:

- Failing command, exit code, and one-line symptom.
- Root cause and the contract it violated.
- Files changed (paths only, no diffs unless asked).
- Verification: rerun result and regression test name(s).
- Any deferred follow-ups, blast-radius concerns, or risks (e.g. "this fix
  exposes a related bug in module X; recommend a follow-up").
- Whether anything was left as `PARTIALLY VALIDATED` and what evidence is
  still missing.

If the user did not ask for a commit or PR, stop here.
