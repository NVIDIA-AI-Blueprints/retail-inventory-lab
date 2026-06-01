# Plan

## Current Phase

**Current Phase:** Phase 4 - Repair Report JSON-First Contract

**Status:** pending

**Next Phase:** Phase 5 - Agent Governance Repair Gate Parity

**Approval Gate:** Approved for the parent `/implement-whole-plan` coordinator;
phase workers must wait for an explicit assigned phase before implementation.

## Required Reads For Every Phase

- `docs/agent_governance.md`
- `contract-review.md`
- `.cursor/skills/start-phase/SKILL.md`
- `.cursor/skills/finish-phase/SKILL.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/discovery_operations.md`
- `docs/agent_roles_and_routing.md`
- `docs/multi-agent-architecture.md`

Seed bundle paths remain under `configs/discovery/seeds/`; phases must not
expose hidden promotion seed IDs in candidate-visible or agent-visible context.

## Phase 0 - Mutation Surface Authority

**Goal:** Stop hard-rejecting legal candidate-local mutation surfaces because of
free-text `description` prose while keeping forbidden-owner and MDP-semantic
checks fail-closed on structured `owner` and `surface_key`.

**Status:** complete

**Scope:**

- Make `owner` and `surface_key` the only authoritative inputs to forbidden
  mutation-surface detection in the structured path.
- Remove description-word scanning from `_structured_surface_mentions_forbidden_owner`
  and related broad-word/compound-context checks.
- Preserve fail-closed rejection for forbidden owners, omitted
  `mdp_semantic_change: false`, and genuine simulator-semantic mutation requests.
- Add allowed-case and nearby forbidden-case regressions at idea, combination, and
  task-packet boundaries.

**Phase-specific reads:**

- `src/inventory_lab/discovery/constants.py`
- `src/inventory_lab/discovery/ideas.py`
- `src/inventory_lab/discovery/combination.py`
- `src/inventory_lab/discovery/task_packets.py`
- `code-review-2.md`
- `loop-review.md`
- `tests/regression/test_discovery_ideas_selector.py`
- `tests/regression/test_discovery_task_packets.py`
- `tests/regression/test_discovery_deep_agents_config.py`

**Expected write surfaces:**

- `PLAN.md`
- `implementation-notes.html`
- `src/inventory_lab/discovery/constants.py`
- `tests/regression/test_discovery_ideas_selector.py`
- `tests/regression/test_discovery_task_packets.py`
- `tests/regression/test_discovery_deep_agents_config.py`

**Implementation order:**

1. Restrict structured forbidden-surface matching to `owner` and `surface_key`
   tokens only; stop scanning `description` for broad roots, compound context,
   and forbidden-owner phrases.
2. Verify idea-write, combination, and task-packet boundaries still call the
   shared checker without adding parallel prose scans.
3. Add an allowed regression where a legal candidate-local surface passes even
   when its description mentions words such as "baseline", "cost", or "reward".
4. Add forbidden regressions where forbidden `owner`/`surface_key` values and
   omitted `mdp_semantic_change: false` still fail closed.
5. Add implementation notes for the narrowed mutation-surface authority contract.

**Validation commands:**

```bash
uv run python -m pytest tests/regression/test_discovery_ideas_selector.py tests/regression/test_discovery_task_packets.py tests/regression/test_discovery_deep_agents_config.py -q
uv run inventory-lab discover-contract-check configs/discovery/baseline.yaml --format json
uv run python -m ruff check src/inventory_lab/discovery/constants.py tests/regression/test_discovery_ideas_selector.py tests/regression/test_discovery_task_packets.py tests/regression/test_discovery_deep_agents_config.py
```

**Acceptance checks:**

- A candidate-local surface with allowed `owner`/`surface_key` passes even when
  its description contains ordinary English words such as "baseline" or "cost".
- Forbidden owners, forbidden surface keys, and omitted `mdp_semantic_change:
  false` still hard-fail at idea, combination, and task-packet boundaries.
- No simulator graph, demand, transition, reward, cost, KPI, rollout, seed, or
  evaluator semantics change.

## Phase 1 - Contract Diagnostic Routing Defaults

**Goal:** Make contract-check blocking and repair routing explicit so
source/config/docs drift is agent-repairable while governance-critical leaks and
environment blockers remain fail-closed.

**Status:** complete

**Scope:**

- Change the default `classification_impact` for unspecified `error`/`fatal`
  diagnostics to `none` instead of implicitly promoting every error to
  `blocked_artifact_contract`.
- Require governance-critical checks (seed leak, credential leak,
  candidate-visible exposure, simulator-semantic mutation, GPU hot-path sync,
  candidate isolation, TS2/promotion seed separation) to pass
  `impact="blocked_artifact_contract"` explicitly.
- Consolidate `_default_repair_action` into one owner in `models.py` and default
  unclassified hard diagnostics to `delegate_repair` instead of `manual_review`.
- Remove the duplicate `_default_repair_action` from `contract_check.py`.
- Add regressions proving doc/source-shape drift no longer blocks artifact trust
  while seed/credential leaks still do.

**Phase-specific reads:**

- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/contract_check.py`
- `src/inventory_lab/discovery/workflow.py`
- `code-review.md`
- `code-review-2.md`
- `loop-review.md`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_workflow.py`

**Expected write surfaces:**

- `PLAN.md`
- `implementation-notes.html`
- `src/inventory_lab/discovery/models.py`
- `src/inventory_lab/discovery/contract_check.py`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_workflow.py`

**Implementation order:**

1. Flip the `_diagnostic` default impact for unspecified `error`/`fatal`
   diagnostics to `none` and audit every existing builder for explicit
   `impact="blocked_artifact_contract"` on governance-critical checks.
2. Reconcile `_default_repair_action` in `models.py` to return
   `delegate_repair` for agent-repairable hard diagnostics; delete the duplicate
   helper from `contract_check.py` and import the shared owner.
3. Update any builders that genuinely require human-only handling to pass
   `repair_action="manual_review"` explicitly.
4. Add regressions for doc/source-shape drift reporting `impact="none"` and
   `repair_action="delegate_repair"` while seed/credential leaks still report
   `blocked_artifact_contract` and fail the workflow preflight.
5. Add implementation notes for the explicit blocking/repair-routing contract.

**Validation commands:**

```bash
uv run inventory-lab discover-contract-check configs/discovery/baseline.yaml --format json
uv run python -m pytest tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_workflow.py -q
uv run python -m ruff check src/inventory_lab/discovery/models.py src/inventory_lab/discovery/contract_check.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_workflow.py
```

**Acceptance checks:**

- Unspecified source/config/docs drift diagnostics no longer default to
  `blocked_artifact_contract`.
- Seed-id, credential, candidate-isolation, simulator-semantic, GPU hot-path,
  and promotion-seed checks still fail closed with explicit
  `blocked_artifact_contract`.
- Config and CLI drift diagnostics report `repair_action="delegate_repair"` and
  aggregate to `next_action="delegate_repair"` unless explicitly overridden.
- Environment blockers still report `repair_action="blocked_environment"`.
- Only one `_default_repair_action` implementation remains in the repo.

## Phase 2 - Remove README Contract Surfaces And Fix Maintainer Metadata

**Goal:** Remove every README path from discovery contract preflight, doc-check
parsing, skills, and tests; strengthen API/config probes for workflow semantics
previously enforced through README; and route maintainer-only planning metadata
drift to repair without hard-blocking the workflow.

**Status:** complete

**Scope:**

- Delete README workflow parsing from `discover-contract-check`: remove
  `_check_readme_workflow`, all `README_*` diagnostic codes/helpers, and the
  `readme_path` parameter from `run_discovery_contract_check` and any CLI wiring.
- Remove README parsing, prose-token scans, and runnable-workflow block checks
  from `scripts/check_discovery_docs.py` for all README paths (`README.md`,
  `docs/README.md`, `configs/networks/*/README.md`, and any other README
  referenced as a contract surface).
- Keep root `README.md` discovery content as informal human documentation only;
  remove language that claims contract-check or skills parse or gate on README.
- Add or strengthen API/config probes for semantics previously README-gated:
  - `workflow.target_nn_candidates` and related `DiscoveryConfig` fields via
    config load/validation (not README prose).
  - `NNStudyProgress` completed-NN target fields via a public runner probe.
  - Workflow success/blocker semantics via a public workflow probe or shared
    constants (artifact-backed NN target satisfaction, non-blocked final-report
    classification).
  - Canonical contract-preflight output path via shared constants in
    `workflow.py` / `cli.py` (not README text presence).
  - Required discovery CLI commands via the existing Typer API probe (retain and
    verify after README removal).
  - TS2 pass-through and final-report artifact contracts via existing public
    probes (retain and verify after README removal).
- Set `_MAINTAINER_METADATA_SURFACE.source_shape_is_hard_error=False` so
  maintainer-only marker drift routes to repair without `blocked_artifact_contract`.
- Keep candidate-visible prompt, agent-visible context, and task-packet surfaces
  hard fail-closed.
- Remove README-as-contract references from docs, skills, and tests; replace with
  API/config/workflow ownership language where needed.

**Phase-specific reads:**

- `src/inventory_lab/discovery/contract_check.py`
- `src/inventory_lab/discovery/workflow.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/config/discovery.py`
- `src/inventory_lab/cli.py`
- `scripts/check_discovery_docs.py`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/discovery_operations.md`
- `README.md`
- `.cursor/skills/discovery-evidence-curator/SKILL.md`
- `code-review.md`
- `code-review-2.md`
- `loop-review.md`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_workflow.py`
- `tests/regression/test_agent_governance_docs.py`

**Expected write surfaces:**

- `PLAN.md`
- `implementation-notes.html`
- `src/inventory_lab/discovery/contract_check.py`
- `src/inventory_lab/discovery/workflow.py`
- `src/inventory_lab/discovery/runner.py`
- `src/inventory_lab/config/discovery.py`
- `src/inventory_lab/cli.py`
- `scripts/check_discovery_docs.py`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/discovery_operations.md`
- `README.md`
- `.cursor/skills/discovery-evidence-curator/SKILL.md`
- `tests/regression/test_discovery_contract_check.py`
- `tests/regression/test_discovery_workflow.py`
- `tests/regression/test_agent_governance_docs.py`

**Implementation order:**

1. Inventory README contract touchpoints across contract-check, doc-check,
   docs, skills, tests, and CLI; delete README parsing helpers and `README_*`
   diagnostics rather than downgrading them.
2. Drop `readme_path` from the contract-check public API and remove any CLI flag
   or test fixture that passes a custom README into preflight.
3. Add or strengthen public API/config probes for NN target config,
   `NNStudyProgress`, workflow success blockers, and canonical preflight output
   paths; wire them into `_check_static_source_contracts` or adjacent preflight
   builders.
4. Set `_MAINTAINER_METADATA_SURFACE.source_shape_is_hard_error=False` and
   verify candidate-visible, agent-visible, and task-packet surfaces remain hard
   fail-closed.
5. Remove README workflow parsing and prose-token requirements from
   `check_discovery_docs.py`; update the contract ownership map and operator
   docs to drop README rows and "README workflow parsing" language.
6. Update skills (including `discovery-evidence-curator`) and root `README.md`
   so nothing claims skills or preflight execute against README; keep informal
   workflow examples if useful for humans.
7. Replace README contract regressions with API-probe regressions: allowed cases
   for valid config/CLI/workflow contracts; forbidden cases for missing CLI
   commands, seed leaks, and candidate-visible marker exposure.
8. Add implementation notes for the README decoupling and new probe owners.

**Validation commands:**

```bash
uv run inventory-lab discover-contract-check configs/discovery/baseline.yaml --format json
uv run python -m pytest tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_workflow.py tests/regression/test_agent_governance_docs.py -q
uv run python scripts/check_discovery_docs.py
uv run python -m ruff check src/inventory_lab/discovery/contract_check.py src/inventory_lab/discovery/workflow.py src/inventory_lab/discovery/runner.py src/inventory_lab/cli.py scripts/check_discovery_docs.py tests/regression/test_discovery_contract_check.py tests/regression/test_discovery_workflow.py tests/regression/test_agent_governance_docs.py
```

**Acceptance checks:**

- No `discover-contract-check`, skill, or doc-check path reads or parses any
  README file as a contract surface.
- `readme_path` and all `README_*` diagnostic codes are removed from the
  contract-check API and regressions.
- `check_discovery_docs.py` passes without parsing README runnable-workflow
  blocks or scanning README prose tokens.
- New or strengthened API/config probes fail closed for missing CLI commands,
  invalid `workflow.target_nn_candidates`, and broken workflow/NN-progress
  contracts without consulting README text.
- Maintainer-only metadata drift receives precise repair routing without
  `blocked_artifact_contract`.
- Candidate-visible prompt leaks and missing CLI command probes still hard-fail.
- Root `README.md` may retain informal discovery examples but must not describe
  itself as a parsed contract input.

## Phase 3 - Format Validation Parity

**Goal:** Align the repair loop with review/closeout formatting gates so format
drift is detected and self-healed in-loop instead of blocking later validation.

**Status:** complete

**Scope:**

- Fix the committed `ruff format` drift in `contract_check.py`.
- Add `ruff format --check` to the repair worker repo gates in
  `terminal-error-fix`.
- Optionally mirror the format gate in the `run-single-loop` parent review audit
  when formatting is in scope for the failure class.
- Do not silence formatting with `# fmt: off` or exclude files from the check.

**Phase-specific reads:**

- `src/inventory_lab/discovery/contract_check.py`
- `.cursor/skills/terminal-error-fix/SKILL.md`
- `.cursor/skills/run-single-loop/SKILL.md`
- `code-review.md`
- `code-review-2.md`
- `tests/regression/test_agent_governance_docs.py`

**Expected write surfaces:**

- `PLAN.md`
- `implementation-notes.html`
- `src/inventory_lab/discovery/contract_check.py`
- `.cursor/skills/terminal-error-fix/SKILL.md`
- `.cursor/skills/run-single-loop/SKILL.md`
- `tests/regression/test_agent_governance_docs.py`

**Implementation order:**

1. Run `ruff format` on the drifted condition in `contract_check.py`.
2. Add `uv run python -m ruff format --check src/ tests/` to the repair worker
   targeted gates in `terminal-error-fix`.
3. Update `run-single-loop` parent review guidance to treat format-check failures
   as in-loop repairable when repo gates are red.
4. Update governance doc tests or skill-doc checks if they assert the old gate
   list.
5. Add implementation notes for the format-gate parity change.

**Validation commands:**

```bash
uv run python -m ruff format --check src/ tests/
uv run python -m ruff check src/inventory_lab/discovery/contract_check.py
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_agent_governance_docs.py -q
```

**Acceptance checks:**

- `uv run python -m ruff format --check src/ tests/` passes on the branch.
- The repair worker skill lists `ruff format --check` alongside `ruff check` and
  `pytest --collect-only`.
- Skill docs and governance doc tests agree with the updated gate list.

## Phase 4 - Repair Report JSON-First Contract

**Goal:** Stop aborting the 10-pass repair loop on brittle free-text report
formatting by making the durable JSON repair report authoritative and resolving
the `RERUN_RESULT` scope contradiction.

**Status:** pending

**Scope:**

- Treat `artifacts/run_single_loop/repair_attempt_<n>.json` as the authoritative
  machine-parseable repair report for `ROOT_CAUSE`, `FILES_CHANGED`,
  `VALIDATION_COMMANDS`, and targeted reproduction outcome.
- Update Parent Review Gate step 6 in `run-single-loop` to parse the durable JSON
  report first; treat the chat-text machine-readable block as advisory only.
- Allow one bounded re-emit or JSON parse recovery before escalating to
  `blockers.md` when an advisory chat-text field is missing or misnamed.
- Rename `RERUN_RESULT` to `TARGETED_REPRODUCTION_RESULT` (or equivalent) in
  `run-single-loop`, `terminal-error-fix` Step 8, and operator docs; state
  explicitly that the parent owns the full `discover-workflow-once` rerun.
- Keep worker targeted-reproduction and pre-validation heartbeat behavior aligned
  with the parent-owned full rerun (no scope contradiction).
- Keep protected-file reconciliation, git-action restrictions, and bandaid
  rejection rules unchanged.

**Phase-specific reads:**

- `.cursor/skills/run-single-loop/SKILL.md`
- `.cursor/skills/terminal-error-fix/SKILL.md`
- `docs/discovery_operations.md`
- `code-review-2.md`
- `loop-review.md`
- `tests/regression/test_agent_governance_docs.py`
- `scripts/check_discovery_docs.py`

**Expected write surfaces:**

- `PLAN.md`
- `implementation-notes.html`
- `.cursor/skills/run-single-loop/SKILL.md`
- `.cursor/skills/terminal-error-fix/SKILL.md`
- `docs/discovery_operations.md`
- `tests/regression/test_agent_governance_docs.py`
- `scripts/check_discovery_docs.py`

**Implementation order:**

1. Document the durable JSON repair report as the authoritative parse source in
   both skills; demote the chat-text machine-readable block to advisory output.
2. Rewrite Parent Review Gate step 6 to parse
   `artifacts/run_single_loop/repair_attempt_<n>.json` first and allow one
   bounded re-emit/recovery attempt before writing `blockers.md`.
3. Rename `RERUN_RESULT` to `TARGETED_REPRODUCTION_RESULT` in the parent template,
   worker Step 8 schema, and operator docs; state explicitly that the parent owns
   the full `discover-workflow-once` rerun.
4. Add or extend governance/doc-check regressions proving JSON-first authority and
   targeted-reproduction scope (no full parent rerun required from the worker).
5. Update operator docs and discovery doc checks for the JSON-first review flow.
6. Add implementation notes for the repair-report contract change.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_agent_governance_docs.py -q
uv run python -m ruff check scripts/check_discovery_docs.py tests/regression/test_agent_governance_docs.py
```

**Acceptance checks:**

- Parent Review Gate step 6 parses the durable JSON repair report before requiring
  exact chat-text field labels.
- A single missing/malformed advisory field triggers one bounded recovery attempt
  instead of immediate loop termination.
- Worker scope no longer requires a full parent rerun in
  `TARGETED_REPRODUCTION_RESULT`.
- Governance doc tests and `check_discovery_docs.py` assert JSON-first repair
  report authority and targeted-reproduction scope.
- Protected-file, git-action, and bandaid rejection rules remain unchanged in the
  parent review gate.

## Phase 5 - Agent Governance Repair Gate Parity

**Goal:** Align top-level agent governance with the run-single-loop validator
precision exception so repair workers do not self-block on allowed
contract-precision fixes.

**Status:** pending

**Scope:**

- Extend `docs/agent_governance.md` rule 9 with the same narrow validator
  precision exception already present in `run-single-loop`, `terminal-error-fix`,
  `README.md`, `docs/discovery_operations.md`, and
  `docs/algorithmic-discovery/discovery-subsystem.md`.
- Extend `test_agent_governance_docs.py` so the validator-precision gate includes
  `docs/agent_governance.md`.
- Update `scripts/check_discovery_docs.py` token requirements for
  `docs/agent_governance.md` when needed.
- Do not weaken simulator, seed, redaction, GPU, or candidate-isolation
  boundaries.

**Phase-specific reads:**

- `docs/agent_governance.md`
- `contract-review.md`
- `loop-review.md`
- `.cursor/skills/run-single-loop/SKILL.md`
- `.cursor/skills/terminal-error-fix/SKILL.md`
- `tests/regression/test_agent_governance_docs.py`
- `scripts/check_discovery_docs.py`

**Expected write surfaces:**

- `PLAN.md`
- `implementation-notes.html`
- `docs/agent_governance.md`
- `tests/regression/test_agent_governance_docs.py`
- `scripts/check_discovery_docs.py`

**Implementation order:**

1. Add narrow validator precision exception language to `docs/agent_governance.md`
   rule 9, mirroring Parent Review Gate step 4 in `run-single-loop`.
2. Extend `test_phase6_validator_precision_fix_gate_is_narrow` (or equivalent) to
   include `docs/agent_governance.md`.
3. Update `scripts/check_discovery_docs.py` required tokens for
   `docs/agent_governance.md` if the doc-check script gates on that surface.
4. Add implementation notes for the governance/repair-gate parity change.

**Validation commands:**

```bash
uv run python scripts/check_discovery_docs.py
uv run python -m pytest tests/regression/test_agent_governance_docs.py -q
uv run python -m ruff check docs/agent_governance.md tests/regression/test_agent_governance_docs.py scripts/check_discovery_docs.py
```

**Acceptance checks:**

- `docs/agent_governance.md` documents narrow validator precision fixes with
  owning contract, simulator/seed/redaction/GPU/candidate-isolation boundary
  preservation, and both allowed-case and nearby forbidden-case regressions.
- `test_agent_governance_docs.py` includes `docs/agent_governance.md` in the
  validator-precision gate and passes.
- Broad validator weakening, allowlist widening, and generated-artifact patching
  remain forbidden in top-level governance language.
