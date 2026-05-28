# Code Review - 2026-05-28

## Reproducibility
- Git SHA: 2f114c2
- Branch: main
- Diff base: none; full default-scope review. `git diff --stat origin/main...HEAD` was empty.
- Roadmap context: `PLAN.md` says `Current Phase: None - all phases complete`; TS1 remains the first serious ranking target and the 10-NN discovery contract is review context, not an execution gate.
- Scope: default full review scope: `src/`, `tests/`, `configs/`, `docs/`, `scripts/`, `.cursor/skills/`, and `.claude/commands/`.
- Files reviewed: 330
- Review lanes: P0 governance, P1 discovery, P2 simulator/GPU, P3 config/seeds, P4 tests, P5 bloat
- Tooling: ruff 0.15.12, pytest 9.0.3

## Roadmap Context
`PLAN.md` has no active phase, so this review treated the completed roadmap and TS1 discovery contract as context rather than an implementation gate. The review focused on whether current source, prompt/task-packet contracts, runner artifacts, evaluator gates, seed boundaries, and docs still agree with the simulator-first governance and completed runtime hot-path contract.

## Top 3 to fix first
1. Static scan accepts static tensor factories inside neural `act()` - this weakens the completed runtime hot-path contract and lets the targeted generated-candidate gate pass a noncompliant pattern.
2. Candidate metadata device and budget selection disagrees between task packets and runner templates - candidate-visible artifacts and runner-produced candidates can record different execution budgets.
3. `ruff check` fails on `scripts/check_discovery_docs.py` - the next code-fix closeout gate is currently red.

## Tooling output
- `git status -sb`: `## main...origin/main`
- `uv run python -m ruff check src/ tests/ scripts/`: failed with `E501 Line too long (275 > 100)` at `scripts/check_discovery_docs.py:27`.
- `uv run python -m ruff format --check src/ tests/ scripts/`: passed, `192 files already formatted`.
- `uv run python -m pytest --collect-only -q`: passed, `2001 tests collected in 7.85s`.
- GPU context: `configs/runtime/compute.yaml` resolved to `cuda`; `nvidia-smi -L` saw 8 NVIDIA H100 PCIe GPUs; `torch.cuda.is_available()` was `True` and device count was `8`.
- Targeted verification: `uv run python -m pytest tests/regression/test_discovery_implement_candidate.py::test_fixture_opencode_neural_candidate_reaches_runtime_hot_path_gate -q` passed, `1 passed in 8.14s`, confirming the current targeted gate accepts the `torch.arange(...)` pattern cited below.
- Candidate metadata check: `candidate_metadata_template(configs/discovery/baseline.yaml, [])` produced `prompt_metadata cpu {'timeout_sec': 30, 'memory_bytes': -1, 'device': 'cpu'}` while the runner helper selected `runner_budget_gate tiny_invariant_rollout cuda 120`.

## Findings

### HIGH - Static scan accepts static tensor factories inside neural `act()`
- **Files:** `PLAN.md`, `src/inventory_lab/discovery/prompts.py`, `src/inventory_lab/discovery/static_scan.py`, `tests/regression/test_discovery_implement_candidate.py`
- **Governance/spec trace:** `PLAN.md` plan-wide runtime hot-path contract; `docs/agent_governance.md` GPU-first hot-path rule.
- **Evidence:**
  - `PLAN.md:153` - `- Generated TS1 neural policies must use `context.action_dim` as the action`
  - `PLAN.md:155` - `  evaluator-owned action decoding, and keep module construction, static tensor`
  - `PLAN.md:156` - `  creation, masks, and shape/device setup out of rollout-facing `act()`.`
  - `src/inventory_lab/discovery/prompts.py:402` - `"- Keep setup outside rollout-facing act: instantiate modules, "`
  - `src/inventory_lab/discovery/prompts.py:403` - `"static masks, and reusable buffers in `__init__` or `reset`; "`
  - `src/inventory_lab/discovery/static_scan.py:831` - `if factory_name.endswith("_like"):`
  - `src/inventory_lab/discovery/static_scan.py:834` - `device_arg = _factory_device_arg(node)`
  - `src/inventory_lab/discovery/static_scan.py:859` - `elif not _is_device_native_expression(device_arg, tensor_context):`
  - `tests/regression/test_discovery_implement_candidate.py:720` - `"        offsets = torch.arange(\n"`
  - `tests/regression/test_discovery_implement_candidate.py:725` - `"        return base_score.expand(-1, context.action_dim) + offsets * 0.0\n"`
- **Risk:** Generated TS1 neural candidates can allocate static action-width tensors on every rollout-facing `act()` call and still pass pre-handoff static validation plus the targeted runtime gate.
- **Root cause:** The prompt contract says static tensors and reusable buffers belong in `__init__` or `reset`, but the static scanner only checks whether tensor factories are device-native; the regression fixture then enshrines a device-native `torch.arange` allocation inside `act()`.
- **Suggested fix:**
```diff
-    if factory_name.endswith("_like"):
-        return
+    if factory_name.endswith("_like"):
+        return
+    if _candidate_metadata_is_neural(metadata):
+        findings.append(
+            StaticFinding(
+                category="static_check_failed",
+                message=(
+                    "static tensor factory inside act() violates the runtime_gpu_hot_path "
+                    "contract; create reusable masks, offsets, and shape buffers in reset()"
+                ),
+                line=getattr(node, "lineno", None),
+            )
+        )
+        return
```
Also update the targeted neural fixture to create `offsets` in `reset()` or remove it entirely, and add a regression that a neural candidate using `torch.arange`, `torch.zeros`, or `torch.full` inside `act()` fails static scan. Do not paper over this by relaxing the prompt wording or relying on the runtime ratio gate alone.
- **Status:** FIXED - Neural candidate metadata now makes static scan reject non-`*_like` tensor factories inside rollout-facing `act()`. The passing neural fixtures no longer allocate `torch.arange(...)` in `act()`, and regression coverage now checks `torch.arange`, `torch.zeros`, and `torch.full` failures.

### MEDIUM - Candidate metadata budget selection disagrees across producers
- **Files:** `src/inventory_lab/discovery/prompts.py`, `src/inventory_lab/discovery/runner.py`, `configs/discovery/baseline.yaml`
- **Governance/spec trace:** `docs/agent_governance.md` rule 9, cross-artifact contracts have one owner; `PLAN.md` lines 146-149 require prompt, task packet, NAT schema, OpenCode preflight, contract-check, review, evaluator, and docs to agree on runtime budget source and evidence semantics.
- **Evidence:**
  - `docs/agent_governance.md:68` - `9. **Cross-artifact contracts have one owner.** When a producer artifact,`
  - `docs/agent_governance.md:70` - `disagree about paths, fields, permissions, hashes, or output semantics, fix`
  - `src/inventory_lab/discovery/prompts.py:668` - `"device": _candidate_expected_device(discovery_config),`
  - `src/inventory_lab/discovery/prompts.py:669` - `"budgets": _candidate_budget_declaration(discovery_config),`
  - `src/inventory_lab/discovery/prompts.py:1181` - `def _candidate_expected_device(discovery_config: DiscoveryConfig) -> str:`
  - `src/inventory_lab/discovery/prompts.py:1183` - `if gate.seed_split in discovery_config.seeds.candidate_visible_splits:`
  - `configs/discovery/baseline.yaml:201` - `- name: static_scan`
  - `configs/discovery/baseline.yaml:207` - `device: cpu`
  - `configs/discovery/baseline.yaml:226` - `- name: runtime_gpu_hot_path`
  - `configs/discovery/baseline.yaml:232` - `device_source: experiment_compute`
  - `src/inventory_lab/discovery/runner.py:4581` - `def _candidate_budget_gate(discovery_config: DiscoveryConfig) -> Any:`
  - `src/inventory_lab/discovery/runner.py:4583` - `if (gate.kind or gate.name) != "static_scan":`
- **Risk:** OpenCode task packets can tell candidates and metadata reviewers that the source-of-truth device/budget is the CPU static-scan gate, while runner-rendered template candidates record the first non-static execution gate, weakening reproducibility and artifact comparison.
- **Root cause:** Budget/device selection is duplicated and untyped: prompts pick the first candidate-visible seed split, which is `static_scan`, while runner skips `static_scan`; neither emits an explicit preflight-vs-execution budget contract.
- **Suggested fix:**
```diff
-        "device": _candidate_expected_device(discovery_config),
-        "budgets": _candidate_budget_declaration(discovery_config),
+        "preflight_budget": candidate_preflight_budget(discovery_config).model_dump(mode="json"),
+        "execution_budget": candidate_execution_budget(discovery_config).model_dump(mode="json"),
```
Create one owned helper/model for candidate preflight and execution budgets, include `gate_name`, `gate_kind`, `device`, and `device_source`, and use it from prompts, task packets, runner-generated candidates, NAT schemas, and tests. If backward compatibility requires the existing `device` and `budgets` fields, derive them from that shared model rather than from separate local heuristics.
- **Status:** FIXED - Added a typed candidate gate-budget contract with shared preflight/execution helpers. Prompt/task-packet metadata and runner-rendered candidates now carry `preflight_budget` and `execution_budget`, while legacy `device` and `budgets` are derived from the execution budget.

### MEDIUM - `ruff check` fails on a duplicated long command comment
- **Files:** `scripts/check_discovery_docs.py`
- **Governance/spec trace:** `.cursor/skills/code-review/SKILL.md` tooling pass auto-promotes non-syntax `ruff check` failures to MEDIUM; `docs/agent_governance.md` validation expectations require lint gates to be reliable.
- **Evidence:**
  - `scripts/check_discovery_docs.py:19` - `TARGETED_WORKFLOW_VALIDATION_COMMAND = (`
  - `scripts/check_discovery_docs.py:26` - `# Expanded command kept for docs drift tests:`
  - `scripts/check_discovery_docs.py:27` - `# uv run python -m pytest tests/regression/test_discovery_implement_candidate.py::test_fixture_opencode_neural_candidate_reaches_runtime_hot_path_gate tests/regression/test_discovery_implement_candidate.py::test_fixture_opencode_runtime_ratio_failure_writes_repair_context -q`
- **Risk:** The repository cannot pass the required lint gate, so a later code-fix closeout would fail before behavioral validation starts.
- **Root cause:** The docs hygiene script duplicates a long executable command in a raw comment instead of making the already wrapped `TARGETED_WORKFLOW_VALIDATION_COMMAND` constant the only source checked by docs drift tests.
- **Suggested fix:**
```diff
-# Expanded command kept for docs drift tests:
-# uv run python -m pytest tests/regression/test_discovery_implement_candidate.py::test_fixture_opencode_neural_candidate_reaches_runtime_hot_path_gate tests/regression/test_discovery_implement_candidate.py::test_fixture_opencode_runtime_ratio_failure_writes_repair_context -q
+# Docs drift checks should use TARGETED_WORKFLOW_VALIDATION_COMMAND above as
+# the single source for the expanded targeted workflow command.
```
If any drift test currently depends on scanning that comment as raw text, update the test to import or otherwise read the constant instead of preserving an unlintable duplicate.
- **Status:** FIXED - Replaced the unwrapped duplicated command comment with a short source-of-truth note and updated the docs drift token for the renamed TS1 budget heading.

### NIT - Stale roadmap phase labels remain in current contract docs and skill text
- **Files:** `src/inventory_lab/discovery/static_scan.py`, `src/inventory_lab/discovery/runner.py`, `docs/algorithmic-discovery/discovery-subsystem.md`, `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
- **Governance/spec trace:** `.cursor/skills/code-review/SKILL.md` P0 lane flags old phase-number naming drift; `PLAN.md` says there is no active phase.
- **Evidence:**
  - `src/inventory_lab/discovery/static_scan.py:3` - `Phase 1 scans are intentionally conservative. They reject candidate code before`
  - `src/inventory_lab/discovery/runner.py:3734` - `"""Classify persisted artifacts against the Phase 1 ten-NN TS1 contract."""`
  - `docs/algorithmic-discovery/discovery-subsystem.md:895` - `Phase 1 default evaluator budgets:`
  - `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md:65` - `The current workflow depends on the Phase 1 artifact-backed 10-NN count, the`
  - `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md:66` - `Phase 2 `discover-ts2-pass-through` resolver, and the Phase 3`
- **Risk:** Low-level docs and skill guidance can lead agents to reason in obsolete roadmap phase numbers even though `PLAN.md` has no active phase.
- **Root cause:** Comments and workflow prose kept historical phase labels after the contracts were promoted to named discovery artifacts and commands.
- **Suggested fix:**
```diff
-Phase 1 scans are intentionally conservative.
+Candidate static scans are intentionally conservative.

-"""Classify persisted artifacts against the Phase 1 ten-NN TS1 contract."""
+"""Classify persisted artifacts against the artifact-backed 10-NN TS1 contract."""

-Phase 1 default evaluator budgets:
+Default TS1 evaluator budgets:

-Phase 1 artifact-backed 10-NN count, the Phase 2 `discover-ts2-pass-through`
-resolver, and the Phase 3 `discover-final-report` command/schema.
+artifact-backed 10-NN count, the `discover-ts2-pass-through` resolver, and
+the `discover-final-report` command/schema.
```
Persisted artifact compatibility is not required for these examples because the cited surfaces are comments, headings, and workflow prose.
- **Status:** FIXED - Renamed the cited stale phase labels in static-scan comments, runner progress comments, discovery subsystem docs, and workflow skill prose to named contract wording.

## Open Questions
- None.

## Strengths
- Root `AGENTS.md` and `CLAUDE.md` are short compatibility stubs that point to `docs/agent_governance.md`.
- Runtime hot-path budget fields are present in `evaluation_plan.runtime_hot_path_contract` and validated as config-sourced data.
- Seed visibility code exposes candidate-visible split counts while withholding promotion seed IDs, and review did not require inspecting hidden promotion seed contents.

## Clean areas
- P0 governance entrypoints: no blocker-level contradiction found in `AGENTS.md`, `CLAUDE.md`, or command-wrapper delegation.
- P1 discovery/evaluator boundary: evaluator-owned metric names, baseline comparisons, score schema fields, and candidate record checks are broadly represented in source and regression tests.
- P2 simulator/GPU: simulator CPU transfers found by search were setup, test, dashboard, or rollout-boundary artifact export paths; no simulator transition-order or KPI ownership finding was verified.
- P3 config/topology/seeds: TS1/TS2 dimensions, action shape, hidden promotion seed withholding, and gate declarations are config-backed; the only verified issue is the candidate metadata budget-selection drift above.
- P4 tests/gates: collection succeeds and the targeted generated-candidate fixture runs; lint is the blocking tooling issue.
- P5 maintainability/bloat: no dead code or broad refactor finding rose above the stale phase-label NIT.
