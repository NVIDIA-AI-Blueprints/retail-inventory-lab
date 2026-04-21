Review the codebase for correctness, GPU compliance, test adequacy, and unnecessary bloat. This command runs a parallel, evidence-grounded review pipeline that delegates per-priority work to `explore` subagents which read the existing skills under `.cursor/skills/`. Follow each step exactly.

---

## Step 0: Parse arguments and set scope

Default scope is the **full** `src/` and `tests/` trees plus phase-relevant files under `configs/`.

`$ARGUMENTS` may override the default. Accept any of:

- `--paths <glob>` — restrict scope to files matching the glob (repeatable).
- `--diff <ref>` — restrict scope to files changed vs `<ref>` (e.g. `--diff main`).
- A bare subdirectory name (back-compat with the previous command) — interpret as `src/inventory_lab/<name>/` plus matching tests under `tests/` and any directly related configs/docs.

If `$ARGUMENTS` is empty, use the full default scope. Record the resolved scope explicitly so the report header can cite it.

Then capture for the reproducibility header:

- `git rev-parse --short HEAD`
- `git rev-parse --abbrev-ref HEAD`
- diff base if `--diff` was supplied
- count of files in scope

---

## Step 1: Tooling pass (mandatory, runs first)

Run these commands and capture their output. They produce ground-truth signal that outranks LLM judgment.

```
python -m ruff check src/ tests/
python -m ruff format --check src/ tests/
python -m pytest --collect-only -q
```

If a diff base was supplied, also run:

```
git diff --stat <base>...HEAD
```

Auto-promote tooling failures into findings:

- `pytest --collect-only` failure → **HIGH** (tests cannot even load).
- `ruff check` errors → **MEDIUM** unless they are syntax errors (then **HIGH**).
- `ruff format --check` failures → **NIT**.
- If the env is not active and the commands cannot run, emit a single **MEDIUM** finding noting the gap and proceed.

---

## Step 2: Lazy doc loading

Always read `CLAUDE.md` and `PLAN.md` to load governing rules and identify the current phase.

Read each of the following docs **only when its source area intersects the resolved scope**:

- `docs/math_appendix.md` ↔ `src/inventory_lab/sim/`
- `docs/config_schema.md` + `docs/data_contract.md` + `configs/networks/COMPILED_GRAPH_SPEC.md` ↔ `src/inventory_lab/graph/` or `configs/`
- `docs/simulator_tests.md` ↔ `tests/`
- `docs/training_rules.md` ↔ `src/inventory_lab/training/`

Use `PLAN.md` and the scoped configs/tests as the source of truth for scenario dimensions and active topology. Do not assume the baseline scenario dimensions in `CLAUDE.md` apply to every review scope.

---

## Step 3: Discovery → Verification → Classification rule

Every subagent in Step 4 must follow this three-phase flow. This is the rule that prevents fabricated line numbers and hallucinated findings.

- **Phase A — Discovery.** Run `rg`/Grep for candidate patterns and record raw `file:line` hits in a scratch list. No judgment yet.
- **Phase B — Verification.** For each candidate, Read ±20 lines around the hit. Decide whether it is a real violation or a justified exception (for example, an `.item()` inside an `# eval-only` logging branch). Discard candidates that are not real violations.
- **Phase C — Classification.** Only now assign severity using the ladder in Step 5. Every cited line in a final finding must have been Read in Phase B.

---

## Step 4: Parallel subagent fan-out

Launch the following five subagents **in parallel** in a single message using the `Task` tool with `subagent_type: explore`. Each subagent gets the resolved scope, the tooling-pass output, and the rule from Step 3.

### P0 — Topology / config wiring
- The subagent must Read `.cursor/skills/topology-config-wiring-audit/SKILL.md` and follow it.
- Verify compiled graph data, masks, and dimensions match the intended topology and scenario.
- Verify edge topology, SKU eligibility, and effective action-space size `|F|` come from config / compiled graph data, not hardcoded assumptions.
- Verify scaled-scenario coverage exists when topology or graph compilation changes (`tests/test_ts1_structure.py` or the equivalent).
- Flag command/docs/test guidance that would cause automated review or smoke coverage to miss the scaled scenario being changed.

### P1 — Simulator contract / MDP formulation
- Read `docs/math_appendix.md`.
- Verify the transition kernel follows the 10-step order in A.5 (any reordering or omission is **BLOCKER**).
- Verify state variables match shapes/semantics in A.2 / A.9.
- Verify cost decomposition matches the 5 named components in A.6.
- Verify proportional rationing guarantees inventory nonnegativity (T6a).
- Verify wrappers (`src/inventory_lab/envs/`, `src/inventory_lab/training/`) do not redefine transition, reward, or stochastic-process semantics.
- Verify actions and observations are derived from simulator state.
- For every change, classify which of the five MDP elements is affected (state, decision, exogenous, transition, objective). Unclear classification is a **BLOCKER** in itself.

### P2 + P3 — GPU correctness and single-GPU throughput
- The subagent must Read `.cursor/skills/gpu-hot-path-review/SKILL.md` and follow it.
- Hot-path violations (`.cpu()`, `.numpy()`, `.item()`, `.tolist()`, per-env Python loops, repeated `torch.tensor()` from scalars, `.cuda.synchronize()`, implicit syncs from data-dependent control flow) are **HIGH** in `src/inventory_lab/sim/`, `envs/`, `training/`; **MEDIUM** elsewhere.
- Single-GPU throughput opportunities (kernel fusion, in-place reuse of preallocated buffers, `torch.no_grad()` in eval rollouts, `torch.compile` candidates, mixed precision, contiguity, deferred logging) are **MEDIUM** unless they cause order-of-magnitude slowdowns (then **HIGH**).
- Do **not** flag absence of multi-GPU / DDP / multi-node support.

### P4 — Test coverage and automation readiness
- Read `docs/simulator_tests.md`.
- If graph/scenario files are in scope, also Read `.cursor/skills/scaled-network-validation-runbook/SKILL.md`.
- Verify the affected behavior is covered by the right test layers: unit, property, smoke, regression, performance.
- Cross-check that test markers and documented commands actually select the intended coverage. Mismatches that hide scaled-network coverage are **HIGH**; other gaps are **MEDIUM**.
- Flag missing seeded deterministic smoke, batched GPU rollout, baseline sanity, or throughput-sensitive checks when the touched code path requires them.

### P5 — Bloat and abstraction
- Static review for: dead code, unreachable branches, commented-out blocks, overly deep ABC/Protocol hierarchies, wrapper layers duplicating simulator-core logic, modules grown beyond their documented scope, config fields declared but never consumed.
- Most findings here are **MEDIUM**; pure style is **NIT**.

### Required finding format from each subagent

Each subagent returns a list of findings, each as a single block:

    [P<n>][<SEVERITY>] <short title>
    files: <comma-separated paths>
    evidence:
      <file>:<line> — <verbatim snippet>
      <file>:<line> — <verbatim snippet>
    risk: <one sentence>
    fix:
    ```diff
    - old line
    + new line
    ```

Subagents that find nothing must say so explicitly and may note unmeasured risks.

---

## Step 5: Severity ladder

- **BLOCKER** — violates the simulator contract or would silently change MDP semantics; cannot merge.
- **HIGH** — correctness regression, hot-path GPU violation, or test-collection failure.
- **MEDIUM** — design issue, coverage gap, non-hot-path performance, or unconfirmed risk that needs investigation.
- **NIT** — style, naming, formatting, comment quality.

When emitting the report, prefix BLOCKER findings with `[BLOCKER]` inside the heading title but keep the heading severity as `HIGH` so that the existing `/code-fix` (which parses HIGH/MEDIUM) still picks them up first. NIT findings are written but not auto-fixed.

---

## Step 6: Merge and write `code-review.md`

Merge subagent outputs, dedupe overlapping findings (same file:line + same fix), and write `code-review.md` at the repository root with this exact layout:

    # Code Review — <today's date>

    ## Reproducibility
    - Git SHA: <abbrev>
    - Branch: <name>
    - Diff base: <ref or "none">
    - Scope: <resolved scope>
    - Files reviewed: <count>
    - Subagents: P0 topology, P1 contract, P2+P3 gpu, P4 tests, P5 bloat
    - Tooling: ruff <ver>, pytest <ver>

    ## Top 3 to fix first
    1. <title> — <one-line why>
    2. <title> — <one-line why>
    3. <title> — <one-line why>

    ## Tooling output
    <ruff / pytest --collect-only / git diff --stat summary; collapsed if all clean>

    ## Findings

    ### HIGH — [BLOCKER] <title>
    - **Files:** <paths>
    - **Evidence:**
      - `<file>:<line>` — <snippet>
    - **Risk:** <one sentence>
    - **Suggested fix:**
    ```diff
    - old
    + new
    ```

    ### HIGH — <title>
    (same shape)

    ### MEDIUM — <title>
    (same shape)

    ### NIT — <title>
    (same shape; brief)

    ## Strengths
    - <patterns worth keeping or copying elsewhere>

    ## Clean areas
    - <areas/modules with no findings>

Rules for the file:

- Order: BLOCKER (under HIGH heading) → HIGH → MEDIUM → NIT.
- Every cited line must have been Read during Phase B verification.
- Every suggested fix must be a `diff` block or concrete pseudocode — no vague prose.
- Note when a finding is specific to scaled-topology coverage, config wiring, or test-command drift so `/code-fix` can validate the right scenario.
- If no issues exist in a section, write "None." rather than omitting the section.

---

## Step 7: Present results

Print a short chat summary:

- Counts per severity (BLOCKER / HIGH / MEDIUM / NIT).
- Which priorities (P0–P5) triggered findings.
- Whether scaled-network or config/topology checks were included (Y/N).
- Tooling pass status (ruff / pytest collect-only).
- Path to the output file (`code-review.md`).

Do not implement any fixes. The `/code-fix` command handles that.
