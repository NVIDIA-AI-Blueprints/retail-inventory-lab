# Plan

## Current Phase

**Current Phase:** Phase 0 - Deterministic Promotion State Authority

**Status:** pending

**Next Phase:** Phase 1 - Typed Promotion Artifact Inputs

**Approval Gate:** Phase 0 validation must prove repo-owned promotion status and
findings cannot be changed by NAT output.

This roadmap addresses the unresolved promotion-review issues surfaced by the
runnable discovery workflow repair pass. The prior bounded-context roadmap is
complete; the next work is to make promotion review typed, deterministic, and
operator-safe without changing simulator or evaluator semantics.

## Problem Statement

The README runnable discovery workflow now reaches the promotion path, but the
promotion surface still mixes search demos, shell selection glue, deterministic
review gates, NAT drafting, and human acceptance. Search-only candidates can be
selected for promotion, a promotion gate override can still store search-split
evidence, NAT inputs can include directories, live NAT can contradict
deterministic promotion gates, unattended automation can imply human acceptance,
and full promotion evidence is too heavy for the everyday runnable block.

The fix is a first-class promotion-review contract: deterministic repo code owns
eligibility, evidence, status, findings, seed policy, source artifacts, and human
decision prerequisites; NAT may draft review prose only.

## Required Reads For Every Phase

- `docs/agent_governance.md`
- `PLAN.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/discovery_operations.md`
- `docs/multi-agent-architecture.md`
- `docs/agent_roles_and_routing.md`
- `configs/discovery/seeds/`
- `README.md` Multi-Agent Policy Discovery section
- Phase-specific files listed below

## Non-Goals

- Do not change simulator transition, demand, lead-time, reward, cost, KPI,
  graph, evaluator scoring, rollout, or seed semantics.
- Do not expose hidden promotion seed IDs, hidden stress configs, or per-seed
  promotion traces to candidate prompts or NAT drafting context.
- Do not let NAT decide deterministic status, approval flags, promotion
  findings, seed policy, source artifact lists, or candidate eligibility.
- Do not treat search, validation, smoke, or cascade-first evidence as
  promotion-review evidence.
- Do not lower production promotion budgets to make README commands fast.
- Do not auto-accept a candidate from unattended automation.

## Plan-Wide Implementation Contracts

Every phase must preserve these contracts:

- `Current Phase` means the next actionable incomplete phase. Completed phases
  are recorded in their roadmap section status, not in the top marker.
- Promotion review consumes typed, persisted artifacts; README shell logic must
  not infer domain eligibility from positional JSON order.
- Stored evidence is authoritative over requested command names. If a score says
  `seed_split: search`, it is not promotion evidence.
- Deterministic promotion state is built before NAT and remains authoritative
  after NAT. `--allow-blocked` controls exit behavior only.
- NAT promotion output is constrained to human-readable drafting sections such
  as summary, risk wording, and PR body prose.
- NAT input artifacts are normalized run-relative readable files with kind,
  candidate-visibility, and hash-basis metadata.
- Human acceptance requires an explicit human action against a package whose
  deterministic status permits review.
- Hidden promotion seed IDs, hidden stress paths, and per-seed promotion traces
  remain redacted from candidate-visible and NAT drafting context.
- Documentation guardrails must continue to pass, including
  `uv run python scripts/check_discovery_docs.py`.

## Phase 0 - Deterministic Promotion State Authority

**Goal:** Remove model ownership from promotion status and findings.

**Status:** pending

**Scope:**

- Build deterministic promotion state before NAT from candidate store,
  experiment tree, promotion score, analysis, baseline and trivial comparisons,
  seed policy, automated review, and redaction checks.
- Narrow NAT promotion output to drafting-only fields.
- Reconstruct `champion_review.json` from deterministic state plus constrained
  NAT prose, then run schema and redaction validation.
- Keep `--allow-blocked` as an exit-policy control only.

**Phase-specific reads:**

- `src/inventory_lab/discovery/promotion.py`
- `src/inventory_lab/discovery/analysis.py`
- `src/inventory_lab/discovery/experiment_tree.py`
- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/nat_register.py`
- `src/inventory_lab/cli.py`
- `configs/discovery/nat/promote.yaml`
- `tests/regression/test_discovery_promotion.py`

**Acceptance checks:**

- The current `discover-promote ... --allow-blocked` blocker cannot fail because
  NAT wrote a status that contradicts deterministic gates.
- NAT cannot author or override promotion status, approval flags,
  deterministic findings, seed policy, or source artifact lists.
- Blocked packages remain blocked even when `--allow-blocked` returns success.
- Hidden-seed and schema validation run on the final reconstructed artifact.
- Focused promotion regression tests pass.

## Phase 1 - Typed Promotion Artifact Inputs

**Goal:** Make the promotion NAT handoff file-only, typed, and fail-closed.

**Status:** pending

**Scope:**

- Replace raw promotion artifact strings at the NAT boundary with typed artifact
  references containing artifact ID, run-relative path, kind, file or directory
  type, candidate visibility, and hash basis.
- Normalize promotion inputs to run-relative readable-file artifact IDs before
  NAT startup.
- Report missing files, directories, malformed references, and hash mismatches
  as structured preflight findings.
- Keep output artifact IDs runtime-owned and run-relative.

**Phase-specific reads:**

- `src/inventory_lab/discovery/promotion.py`
- `src/inventory_lab/discovery/nat_runner.py`
- `src/inventory_lab/discovery/nat_tools.py`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/artifacts.py`
- `tests/regression/test_discovery_promotion.py`
- `tests/regression/test_discovery_nat_config.py`

**Acceptance checks:**

- Directory paths and missing files fail before NAT startup with structured
  findings.
- The redacted-artifact reader receives only validated readable files.
- Invalid inputs are never silently dropped.
- Promotion traces cite normalized artifact IDs and hashes.
- Focused NAT and promotion regression tests pass.

## Phase 2 - Explicit Gate Execution Mode

**Goal:** Ensure promotion gate requests generate promotion-split evidence.

**Status:** pending

**Scope:**

- Add a typed `gate_execution_mode: cascade | single_gate` runner contract.
- Wire gate execution mode through CLI, `run.py`, serial runner execution,
  process-pool execution, and evaluator calls.
- Make promotion-review paths request single-gate promotion evaluation
  explicitly while preserving cascade behavior for normal discovery.
- Validate promotion evidence from stored score metadata, not requested gate
  names.

**Phase-specific reads:**

- `src/inventory_lab/cli.py`
- `src/inventory_lab/run.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/discovery/evaluator.py`
- `src/inventory_lab/config/discovery.py`
- `tests/regression/test_discovery_runner.py`
- `tests/smoke/test_cli.py`

**Acceptance checks:**

- `discover-run --gate held_out_promotion` in single-gate mode stores a
  `seed_split: promotion` score.
- Serial and process-pool execution both carry the same gate execution mode.
- Cascade remains the default for ordinary discovery paths.
- Promotion preflight rejects scores whose stored metadata is not promotion
  evidence.
- Focused runner and CLI regression tests pass.

## Phase 3 - Promotion Eligibility Selector

**Goal:** Replace README candidate-selection shell glue with a typed selector.

**Status:** pending

**Scope:**

- Add a CLI selector such as `discover-select-candidate --eligibility
  promotion-reviewed`, or an equivalent `discover-promote --candidate auto`
  policy.
- Verify promotion eligibility from typed artifacts: passed promotion-split
  score, promotion-stage experiment nodes, baseline and trivial comparisons,
  KPI evidence, analysis record, and redaction checks.
- Emit exactly one candidate ID, structured explanation, and rejected-candidate
  reasons citing the score, experiment-tree, analysis, and solution-memory
  artifacts used.
- Make `discover-promote` preflight report missing prerequisites before NAT.

**Phase-specific reads:**

- `src/inventory_lab/discovery/selector.py`
- `src/inventory_lab/discovery/promotion.py`
- `src/inventory_lab/discovery/evidence_memory.py`
- `src/inventory_lab/discovery/solution_db.py`
- `src/inventory_lab/cli.py`
- `README.md`
- `tests/regression/test_discovery_ideas_selector.py`
- `tests/regression/test_discovery_promotion.py`

**Acceptance checks:**

- Search-only and validation-only candidates are rejected with explicit reasons.
- Candidate store order does not affect promotion selection.
- Ambiguous or missing eligible candidates fail closed.
- README no longer needs a Python one-liner to select a promotion-reviewed
  candidate.
- Focused selector and promotion regression tests pass.

## Phase 4 - Workflow Tiers And Human Decision Boundary

**Goal:** Split runnable workflows by purpose and preserve human authority.

**Status:** pending

**Scope:**

- Split documentation into `discovery smoke`, `TS1 search workflow`, and
  `promotion review workflow` tiers.
- Keep real promotion review tied to hidden promotion evidence, baseline and
  trivial comparisons, KPI review, analysis, and redaction checks.
- Mark promotion review as long-running and give it a separate validation
  target; use reduced fixture configs only in tests.
- Remove unattended `--decision accepted` from runnable automation. Omit the
  human decision step or record deterministic rejection for unresolved findings.
- Document that accepted decisions require deterministic review eligibility plus
  explicit human action.

**Phase-specific reads:**

- `README.md`
- `docs/discovery_operations.md`
- `.cursor/skills/`
- `src/inventory_lab/discovery/promotion.py`
- `src/inventory_lab/cli.py`
- `tests/smoke/test_cli.py`
- `scripts/check_discovery_docs.py`

**Acceptance checks:**

- The everyday runnable block is a smoke workflow and does not require full
  promotion budgets.
- The promotion review workflow remains faithful to production hidden promotion
  evidence and is clearly marked long-running.
- No unattended workflow records an accepted human decision.
- `record_human_decision` acceptance prerequisites remain enforced.
- README and discovery docs pass `uv run python scripts/check_discovery_docs.py`.

## Final Closeout Criteria

- The unresolved `discover-promote ... --allow-blocked` command no longer fails
  because NAT contradicted deterministic promotion gates.
- Promotion evidence is selected from stored promotion-split artifacts, never
  from search or validation scores.
- Gate execution mode is explicit and covered in serial and process-pool paths.
- Promotion NAT inputs are typed, file-only, run-relative, hash-cited, and
  fail-closed.
- Candidate promotion eligibility is exposed as a product API, not README shell
  glue.
- README distinguishes smoke, TS1 search, and long-running promotion review.
- Automated documentation does not imply human acceptance.
- Existing simulator/evaluator semantics, seed boundaries, and GPU hot-path
  rules are unchanged.
- Validation evidence includes focused discovery tests, CLI smoke coverage,
  promotion regression tests, and `uv run python scripts/check_discovery_docs.py`.
