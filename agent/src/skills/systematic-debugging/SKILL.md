---
name: systematic-debugging
description: "Use when diagnosing technical failures before changing code: failing tests, production bugs, build or CI failures, performance regressions, flaky behavior, integration problems, failed training/evaluation runs, broken data flow, or any situation where a quick patch is tempting but the root cause is not yet proven."
---

# Systematic Debugging

## Core Rule

Do not fix first and explain later. Establish what is failing, how to reproduce
it, where the bad state enters the system, and why the current behavior follows
from the code/config/environment.

The useful checkpoint is: "Could I explain the root cause and the evidence for
it to another engineer without handwaving?" If not, keep investigating.

## Workflow

### 1. Capture The Failure

- Read the full error, warning, stack trace, or failed assertion. Preserve exact
  paths, line numbers, inputs, exit codes, and timestamps.
- Reproduce with the smallest reliable command or interaction. Prefer a single
  test, fixture, script, or request over a full suite or long job.
- If the failure is intermittent, gather multiple observations before changing
  behavior. Record what varies: seed, timing, input shape, worker, device,
  branch, config, or environment.
- Search the repo for the exact error string, failing symbol, config key, and
  nearby function names.

Useful commands:

```bash
rg -n "exact error text|function_name|config_key" .
uv run pytest tests/path/test_file.py::test_name -vv --tb=long
pytest tests/path/test_file.py::test_name -vv --tb=long
```

### 2. Find The Boundary

- Identify the first boundary where reality diverges from expectation: caller to
  callee, API to service, config to runtime, data loader to model, scheduler to
  worker, dependency to application.
- Trace values upstream until the origin is visible. Fixing the deepest stack
  frame is usually a symptom fix.
- For multi-component systems, add temporary diagnostics at boundaries: input,
  output, selected config, environment, state mutation, and external response.
- For expensive training, Slurm, or GPU jobs, reproduce with import checks,
  config construction, tiny datasets, short horizons, or dry runs before
  spending another full run.

Useful commands:

```bash
rg -n "def function_name|function_name\\(" src tests
rg -n "ENV_VAR|config_key|dataset_name" .
git diff --stat
git diff
git log --oneline -10
```

### 3. Compare Against Working Patterns

- Find similar code that works in this repo or in the relevant upstream example.
- Read the working pattern completely enough to understand its assumptions.
- Compare data shape, lifecycle, imports, config defaults, error handling,
  async/concurrency behavior, device placement, and dependency versions.
- List meaningful differences before choosing a fix. Small differences are
  allowed to matter.

### 4. Test One Hypothesis

- State one concrete hypothesis: "I think X causes Y because Z evidence."
- Run the smallest experiment that can confirm or reject it. Change one variable
  at a time.
- Treat failed hypotheses as information. Remove throwaway diagnostics or
  speculative edits once they have served their purpose.
- If the third fix attempt fails, stop patching and reassess the model: the
  architecture, ownership boundary, test setup, or chosen pattern may be wrong.

### 5. Fix And Prove

- Add or update a regression test when feasible before implementing the final
  fix. If automation is impractical, write down the exact manual verification.
- Change the root cause, not the nearest symptom. Avoid unrelated cleanup while
  the bug is still active.
- Re-run the narrow reproduction first, then the relevant broader checks.
- Explain the fix in terms of the evidence: failure, root cause, change, and
  verification.

Useful commands:

```bash
uv run pytest tests/path/test_file.py::test_name -q
uv run pytest tests/path -q
pytest tests/path/test_file.py::test_name -q
```

## Red Flags

Pause and return to investigation when you notice any of these:

- Proposing a fix before you can reproduce or locate the failure boundary.
- Making several edits before running a focused check.
- Saying "probably" where a command, file read, or log could provide evidence.
- Explaining away a difference from a working pattern without checking it.
- Re-running slow jobs repeatedly without a smaller reproduction.
- Keeping a speculative change after its hypothesis failed.
- Preparing a fourth fix attempt without discussing architecture or assumptions.

## Reporting Pattern

When summarizing debugging work, prefer this shape:

1. Failure observed: exact command, symptom, and scope.
2. Root cause: the earliest wrong state and why it happened.
3. Evidence: files, logs, diffs, tests, or traces that prove it.
4. Fix: the minimal change made and why it addresses the cause.
5. Verification: narrow reproduction and broader checks run.
