# Discovery Subsystem Spec

Phase 0 canonical contract for the offline algorithmic-discovery subsystem.
This spec turns the distillations in `alphaevolve.md`,
`ai-research-automation.md`, and `barbarians-gate.md` into implementation
boundaries for `inventory-lab`.

Discovery proposes, evaluates, retains, and promotes inventory-control
algorithms. The simulator remains the authority for state transitions,
stochastic processes, feasibility, costs, rewards, and KPIs.

## Scope

The implementation namespace is **discovery**:

- `configs/discovery/` for discovery configs, budgets, seed splits, and search
  spaces.
- `src/inventory_lab/discovery/` for candidate interfaces, loading, evaluator,
  runner, artifact store, selector, and reports.
- `tests/regression/test_discovery_*.py` for discovery-focused tests.
- `artifacts/discovery/` for node records, manifests, candidate snapshots,
  journals, logs, and score artifacts.
- CLI entry points: `inventory-lab discover-evaluate`,
  `inventory-lab discover-run`, `inventory-lab discover-analyze`,
  `inventory-lab discover-human-decision`, `inventory-lab discover-promote`,
  and `inventory-lab discover-final-report`.

AlphaEvolve and ADRS are conceptual references. Historical pre-discovery
namespace names are not new implementation paths unless a human explicitly
reintroduces them.

## Contract Diagnostic Preflight

`inventory-lab discover-contract-check <discovery-yaml>` is the lightweight
preflight for discovery contract drift. The preflight is a diagnostic aid for
operators and repair agents before long discovery runs. It does not replace
evaluator evidence, TS2 pass-through artifacts, final findings report
generation, promotion review, or any existing fail-closed validator.

Required invocation:

```bash
uv run inventory-lab discover-contract-check \
  configs/discovery/baseline.yaml \
  --output artifacts/discovery/contract_checks/ts1_contract_preflight.json
```

Optional arguments:

- `--run-dir <path>` inspects an existing or planned discovery run directory
  for artifact-contract parity. When omitted, the command performs only static
  offline checks against repository files, registered CLI workflow commands,
  validated discovery config, shared prompt/task-packet/candidate-workspace constants, and
  dry-run artifact contracts.
- `--output <path>` writes the machine-readable JSON report. Human-readable
  summary output still goes to stdout. The command must not rewrite discovery
  artifacts, generate candidates, invoke agent runtimes or candidate harnesses, run evaluators, execute
  TS1/TS2 workloads, select candidates, or generate the final report.

The workflow default writes the preflight report to
`artifacts/discovery/contract_checks/ts1_contract_preflight.json` before any
candidate generation or evaluator work. Unattended repair automation records
`preflight_report_path`, diagnostic count, hard-error status, and the next action
field (`next_action`) in its durable journal. Hard `error` or `fatal`
diagnostics stop long discovery
work. Diagnostic `repair_action` is separate from `classification_impact`:
source/config/docs drift can be delegated as a concrete code or contract
defect, stale generated run-directory artifacts route to clean regeneration,
true environment blockers remain fail-closed, and ambiguous or sensitive cases
route to manual review. `classification_impact` remains final-report semantics:
it says how the unresolved issue affects report classification, not what a
repair worker should do. Diagnostics explain contract blockers and do not
replace final report evidence.

Default behavior is offline and cheap. It may load `DiscoveryConfig`, inspect
Typer command registrations, call small public workflow, runner, TS2, and
final-report artifact-contract probes, compare shared contract constants, render
dry-run prompt and task-packet contracts, and inspect repository files or the
optional run directory. CLI command availability is checked through the
registered Typer app, not decorator-source text. TS2 pass-through and
final-report artifact paths are checked through shared constants and public
contract probes, not internal token-string scans. It must not perform live
network calls, require credentials, reveal hidden seed IDs, reveal hidden stress
details, print `.env` values, or expose credential-bearing output.

Exit-code semantics:

| Exit code | Meaning |
| --- | --- |
| `0` | Command ran and found no `error` or `fatal` contract diagnostics. `info` or `warning` diagnostics may be present. |
| `1` | Command ran and found one or more contract diagnostics with `error` or `fatal` severity, usually impacting `blocked_artifact_contract` or `blocked_environment`. |
| `2` | Invalid invocation or unreadable required input, such as a missing `<discovery-yaml>`. |
| `3` | The preflight itself failed unexpectedly before producing a valid diagnostic report. Treat this as a checker defect, not as simulator evidence. |

Human stdout must use this shape:

```text
discover-contract-check: passed|failed|invalid|error
Config: <discovery-yaml>
Run dir: <run-dir or not provided>
Offline: true
Diagnostics: <error_count> errors, <warning_count> warnings, <info_count> info
Highest severity: info|warning|error|fatal|none
Next action: continue|delegate_repair|clean_regenerate|blocked_environment|manual_review
- <CODE> [<severity>] field=<field-or-n/a> repair_action=<repair_action> producer=<producer> consumer=<consumer> owner=<owner> contract=<owning_contract> path=<path_or_command>: <redacted remediation hint>
```

JSON output must use this shape:

```json
{
  "schema_version": 1,
  "command": "discover-contract-check",
  "status": "passed",
  "next_action": "continue",
  "discovery_config_path": "configs/discovery/baseline.yaml",
  "run_dir": null,
  "offline": true,
  "summary": {
    "diagnostic_count": 0,
    "error_count": 0,
    "warning_count": 0,
    "info_count": 0,
    "highest_severity": "none"
  },
  "diagnostics": [],
  "redaction": {
    "hidden_seed_ids_absent": true,
    "hidden_stress_details_absent": true,
    "credentials_absent": true
  }
}
```

Every diagnostic entry must include these shared fields:

| Field | Contract |
| --- | --- |
| `code` | Stable machine-readable diagnostic code, for example `WORKFLOW_SUCCESS_CONTRACT_DRIFT`. |
| `severity` | One of `info`, `warning`, `error`, or `fatal`. |
| `classification_impact` | One of `none`, `blocked_artifact_contract`, or `blocked_environment`; this names how the unresolved issue would affect final-report classification. |
| `repair_action` | One of `continue`, `delegate_repair`, `clean_regenerate`, `blocked_environment`, or `manual_review`; this names the repair route and is separate from `classification_impact`. |
| `missing_or_invalid_field` | Exact missing or invalid field when applicable, such as `workflow.target_nn_candidates`, `expected_outputs.candidate_file`, or `redaction_audit.credentials_absent`; otherwise `null`. |
| `producer` | File, command, helper, or artifact expected to produce the contract value. |
| `consumer` | File, command, helper, or artifact expected to consume the contract value. |
| `owning_contract` | Single owning file, model, helper, or documented section that must be fixed first. |
| `path_or_command` | Relevant relative path or command, redacted when it would expose hidden seeds, hidden stress details, or credentials. |
| `redacted_remediation_hint` | Operator-safe hint that names the contract to fix without printing hidden seed IDs, hidden stress details, credentials, or unredacted generated telemetry. |

The report-level `next_action` aggregates hard diagnostic `repair_action`
values. `continue` means the preflight found no hard blocker; warnings may
still include diagnostic-level repair routing for operator triage.
`delegate_repair` means a source, config, or docs contract owner should be
repaired before retrying.
`clean_regenerate` means stale generated artifacts under the inspected run
directory should be removed and regenerated through the owning producer.
`blocked_environment` means an external runtime, credential, package, hardware,
or environment contract is unavailable and must not be routed to source repair.
`manual_review` means the checker found an ambiguous operator/input or
sensitive contract state that should not be repaired automatically.

Run-directory planning-artifact scans are visibility-aware. Candidate-visible
prompt markdown, agent-visible context/selector artifacts, maintainer-only
metadata, and task-packet contracts receive distinct marker diagnostics and
owner/consumer routing. Candidate-visible prompt path leaks remain hard
artifact-contract errors. Maintainer-only metadata drift is still routed to the
owning producer precisely instead of being reported as a generic prompt or task
packet leak. Hidden promotion seed IDs, hidden stress details, `.env` paths,
and credential-like values remain hard fail-closed diagnostics on every
visibility surface.

### Contract Ownership Map

The preflight must report drift against the owner map below. Fixes should start
at the owning contract and then update producers and consumers together; do not
widen allowlists, weaken validators, patch generated artifacts in place, or add
one-off translation paths.

| Contract surface | Producer | Consumer | Owning contract | Validation surface |
| --- | --- | --- | --- | --- |
| Discovery config target and configured NN count | `configs/discovery/baseline.yaml` `target`, `candidate.action_shape`, and `workflow.target_nn_candidates` | `load_discovery_config`, evaluator gates, `build_nn_study_progress`, `nn_study_progress_artifact_contract()`, runner manifests, and final report summaries | `src/inventory_lab/config/discovery.py` `DiscoveryConfig` and `DiscoveryWorkflowConfig`, plus `src/inventory_lab/discovery/runner.py` `NNStudyProgress` | discovery config validators, runner regressions, and docs drift checks |
| Workflow success and preflight output path | `src/inventory_lab/discovery/workflow.py` `workflow_success_contract()` and shared workflow constants | `inventory-lab discover-workflow-once`, `inventory-lab discover-until-winner`, repair journals, and CLI exit semantics | `src/inventory_lab/discovery/workflow.py` `DEFAULT_CONTRACT_CHECK_OUTPUT`, `WorkflowTargetCountSummary`, and `workflow_result_success_blocker()` | `tests/regression/test_discovery_contract_check.py`, `tests/regression/test_discovery_workflow.py`, and docs drift checks |
| Prompt and task-packet expected outputs | `src/inventory_lab/discovery/prompts.py` and `src/inventory_lab/discovery/task_packets.py` | configured agent workflow, candidate workspace, review, and evaluator handoff | `src/inventory_lab/discovery/candidate_workspace_contract.py` `task_packet_expected_outputs()` and prompt contract token helpers | `tests/regression/test_discovery_task_packets.py`, `tests/regression/test_discovery_candidate_harness.py`, and docs drift checks |
| TS1 neural implementation contract | `src/inventory_lab/discovery/prompts.py` `ts1_neural_implementation_contract()` rendered inside `candidate_api_contract` when a neural policy-search representation is configured | Deep Agents candidate-harness prompt/task-packet inputs, runtime-neutral preflight, static scan, and candidate metadata validation | `src/inventory_lab/discovery/models.py` `Ts1NeuralImplementationContract` plus `src/inventory_lab/discovery/constants.py` TS1 neural prompt tokens | `tests/regression/test_discovery_task_packets.py`, `tests/regression/test_discovery_candidate_harness.py`, `tests/regression/test_discovery_contract_check.py`, and `tests/regression/test_discovery_implement_candidate.py` |
| Runtime-neutral candidate workspace outputs | candidate-harness manifest preparation, prompt artifacts, and controlled workspace setup | Deep Agents candidate harness prelaunch, boundary, output, metadata, redaction, and source-tree validators | `src/inventory_lab/discovery/candidate_workspace_contract.py` required/allowed output helpers and `CANDIDATE_WORKSPACE_PROMPT_REQUIRED_TOKENS` | `tests/regression/test_discovery_candidate_harness.py`, candidate-harness regressions, and prompt-contract checks |
| Targeted generated-candidate workflow slice | fixture-backed Deep Agents candidate harness plus one generated TS1 neural candidate | pre-handoff static validation, deterministic review, `runtime_gpu_hot_path`, and contract-check diagnostics | implementation handoff contract, `candidate_harness_manifest`, `candidate_harness_run_record`, `candidate_workspace_summary`, `ts1_neural_implementation_contract`, and evaluator `repair_context` schema | `tests/regression/test_discovery_candidate_harness.py`, `tests/regression/test_discovery_evaluator.py`, `tests/regression/test_discovery_contract_check.py`, and docs drift checks |
| TS2 pass-through artifacts | `src/inventory_lab/discovery/selector.py` candidate resolver and `src/inventory_lab/discovery/runner.py` `run_ts2_pass_through()` | final report generation, promotion package status, repair workflow closeout, and operator runbook | `src/inventory_lab/discovery/models.py` `TS2PassThroughResolution`, `TS2PassThroughCandidateResult`, and `TS2PassThroughManifest` | TS2 runner/selector regressions, final-report regressions, and docs drift checks |
| Final report blocked inputs | `candidate_store.json`, NN study progress, TS2 pass-through manifest/results, candidate score/record artifacts, analysis refs, promotion refs, and redaction audit | `inventory-lab discover-final-report`, unattended repair closeout, and operator interpretation | `src/inventory_lab/discovery/analysis.py` `generate_final_findings_report()` and `src/inventory_lab/discovery/models.py` `FinalFindingsReport` | `tests/regression/test_discovery_analysis.py`, `tests/regression/test_agent_governance_docs.py`, and docs drift checks |
| Blocked classification diagnostics | final report blockers today plus `discover-contract-check` diagnostics | repair workflow, operators, and future contract-check JSON consumers | `src/inventory_lab/discovery/contract_check.py` diagnostic builders and shared artifact models | `scripts/check_discovery_docs.py`, `tests/regression/test_agent_governance_docs.py`, and contract-check regressions |

### Targeted Workflow Validation Slice

Phase-level validation for the repaired producer path uses the smallest
fixture-backed workflow that can reproduce the former blockers:

```bash
uv run python -m pytest tests/regression/test_discovery_candidate_harness.py::test_deep_agents_neural_candidate_reaches_runtime_hot_path_gate -q
```

The slice does not launch live agent-runtime generation, TS2 stress, champion
bakeoff, promotion review, or long discovery. It loads one TS1 neural candidate
through the Deep Agents candidate harness, preserves
`ts1_neural_implementation_contract` and `candidate_metadata_template`
metadata, validates `candidate_harness_run_record` and
`candidate_workspace_summary`,
runs producer pre-handoff static validation, then exercises only the targeted
`runtime_gpu_hot_path` evaluator gate. Artifact-backed pass evidence includes
the implementation handoff, score JSON, candidate record,
`runtime_hot_path_gate.json`, and `evaluation_diagnosis.json`.

The controlled rejection path must fail with exactly one repair-ready
`repair_context` before any TS2 or promotion surface is involved. The context
names `candidate_to_baseline_ratio`, `max_act_time_ratio`, `device`,
`timing_source`, `gpu_synchronization_evidence`, `candidate_source_path`, and
`owning_contract`, and it keeps hidden seeds, hidden stress details,
credentials, repo-local skill bodies, and generated artifact dumps absent.
The no-direct-skill-access boundary applies to the validation slice: the
production Deep Agents harness consumes only owned prompt, task-packet, schema,
and evidence-pack artifacts. Forbidden non-fixes are widening allowlists, weakening validators,
hard-coding runtime budgets, patching generated artifacts in place, changing
simulator or seed semantics, adding CPU rollout fallbacks, or treating CPU
timing diagnostics as CUDA synchronization evidence. Narrow validator precision
fixes are allowed only for owning-contract false positives that preserve
simulator, seed, redaction, GPU, and candidate-isolation boundaries; the repair
must add both an allowed-case regression and a nearby forbidden-case regression
so the boundary remains fail-closed.

## Candidate Families

Supported design targets:

- `direct_policy`: callable policy that emits simulator-compatible actions.
- `trainable_policy`: policy plus training recipe and checkpoint artifacts.
- `policy_representation`: centralized MLP, decentralized MLP, GNN, or another
  representation that decodes to SKU-level actions.
- `reward_shaper`: training-only shaping; final ranking still uses original
  simulator total cost.
- `curriculum`: training scenario schedule that cannot define target
  evaluation.
- `analyzer`: post-hoc artifact reader that cannot mutate simulator outputs.
- `bounded_optimizer`: greedy, lookahead, flow-inspired, or hybrid policy with
  explicit runtime and fallback budgets.

Every candidate must declare its family, representation,
policy-search representation, action format, implementation mechanism,
hypothesis, expected device, mutation surface, allowed imports, budget, and MDP
effects before evaluation. These fields are separate contracts: a representation
name is not proof that the mechanism exists.

Trainable candidates additionally must snapshot their training config under the
candidate artifact directory and write checkpoints under
`artifacts/discovery/<run_id>/<candidate_id>/checkpoints/`. Training failures map
to existing hard rejection categories: NaN/Inf loss or metrics to `nan_or_inf`,
budget exhaustion to `timeout`, and allocator or configured-memory failures to
`memory_budget_exceeded`. Candidate training remains single-rank unless
multi-node candidate training is explicitly approved and governed by
`docs/multi_node.md`. The path inherits
`docs/training_rules.md`; training recipes may not redefine simulator
transition, reward, demand, lead-time, or KPI semantics.

## MDP Declaration Template

Candidate metadata must include:

```yaml
mdp_declaration:
  state_variables:
    reads: []
    changes: []
  decision_variables:
    emits: "(B, |F|) nonnegative shipment quantities over eligible edge-SKU pairs"
    changes: []
  exogenous_information:
    reads: []
    changes: []
  transition_function:
    reads: "simulator outputs only"
    changes: []
  objective_function:
    training_proxy: null
    final_metric: mean_total_cost
    changes: []
```

Any non-empty `changes` entry is a modeling proposal, not an evaluator
candidate. It requires explicit human approval in a simulator-modeling phase.

## Mutation And Import Boundaries

Allowed mutation surfaces:

- Candidate-local policy code and config under the discovery artifact
  directory.
- Discovery search-space config.
- Training recipes for candidate training, provided they do not redefine target
  evaluation or simulator semantics.
- Reward shaping and curricula only for training, never for final ranking.
- Analyzer/report code that reads immutable artifacts.

Forbidden candidate behavior:

- Editing simulator, graph/config schema, demand, lead-time, supplier,
  rationing, cost, reward, KPI, rollout, or transition semantics.
- Reading held-out seed IDs, hidden stress configs, evaluator internals, or
  artifacts outside candidate-visible paths.
- Network calls, subprocess launch, or filesystem writes outside the candidate
  artifact directory.
- Hidden host-device transfers, `.cpu()`, `.numpy()`, or `.item()` in rollout
  generation.
- Per-environment Python loops in rollout hot paths.
- Dependence on unreproducible local state, wall-clock randomness, or ambient
  credentials.

Phase 1 must implement static scans for forbidden imports and API usage. The
initial whitelist should be small: Python standard-library modules needed for
data structures and math, `torch`, and approved `inventory_lab` policy or type
interfaces. Broader scientific imports require explicit config.

## Execution Isolation

Candidate isolation has two layers: the candidate-harness workspace boundary
before handoff and the evaluator import/runtime boundary after handoff. Both
layers are runtime-neutral contracts. Deep Agents is the production agent
runtime for producing candidate files, but it does not get simulator authority.

The production candidate-harness posture is:

- The configured agent runtime receives only a redacted task packet, prompt
  artifact, candidate metadata template, approved config snapshots, and bounded
  evidence/context packs.
- The Deep Agents candidate harness runs with a controlled virtual workspace
  rooted under `/task/` and `/workspace/`, built-in filesystem tools only, and
  no shell, MCP, web, network, custom tool, or ambient-credential access.
- The harness exports only allowlisted candidate-local outputs after validating
  path boundaries, required files, metadata, source-tree side effects, and
  hidden seed/stress/credential redaction.
- The harness records `agent_runtime`, `candidate_harness_runtime`,
  `candidate_harness_manifest`, `candidate_harness_run_record`,
  `candidate_workspace_summary`, task-packet hashes, prompt hashes, and local
  `AgentTraceRecord` references so downstream artifacts can prove provenance
  without chat history.

The evaluator posture is unchanged by the agent runtime:

- Load candidate code in-process only after an AST import allow-list and
  forbidden-symbol scan passes.
- Deny `socket`, `subprocess`, multiprocessing launch helpers, network-capable
  libraries, filesystem writes outside the candidate artifact directory, and
  filesystem reads outside candidate-visible paths.
- Monkey-patch runtime guards around socket creation, subprocess launch, and
  filesystem read/write APIs while candidate import, construction, `reset()`,
  and `act()` execute.
- Run each candidate behind a wall-clock timeout. CPU-only tests may use
  `signal.alarm`; CUDA evaluation should use a worker thread or process wrapper
  that can fail closed without leaving a live candidate in the rollout loop.
- Keep candidate-visible paths to the candidate snapshot, approved config
  snapshot, and search/validation summaries. Promotion seed IDs, hidden stress
  configs, evaluator internals, and unrelated artifacts stay outside the context.

Subprocess or OS-level sandboxing can strengthen the evaluator posture only
when it preserves GPU rollout semantics and artifact reproducibility.

## Runtime-Neutral Candidate Workspace And Handoff

The candidate workspace contract is owned by
`src/inventory_lab/discovery/candidate_workspace_contract.py`. It replaces
runtime-specific wording with a stable handoff between discovery planning,
candidate implementation, review, and evaluator gates. The production harness is
`DeepAgentsCandidateHarness`.

The configured agent runtime is an artifact producer. It may consume bounded
planning context, prepare a `CodingTaskPacket`, write a candidate-harness
manifest, and emit candidate-local files through the repo-owned harness. It must
not execute arbitrary shell commands, run rollouts, assign seeds, compare
baselines, score candidates, approve promotion, or redefine simulator,
evaluator, graph/config, demand, lead-time, reward, cost, KPI, rollout, or
action semantics.

Deep Agents model routing is declared in `configs/discovery/deep_agents/`.
Candidate coding uses the runtime-neutral coding profile
`candidate_implementation_agent`; current configs route that profile through
`openai/openai/gpt-5.5`. Review and analysis roles use their corresponding
Deep Agents profile names from the same config family. The profile names and
backend route hashes are recorded in manifests, run records, and
`AgentTraceRecord` entries.

The repo-owned harness creates a controlled candidate workspace from explicit
artifacts only:

- a redacted task packet and prompt artifact
- candidate metadata template with the MDP declaration
- candidate scaffold or allowed candidate-local files when explicitly
  allowlisted
- approved config snapshots and bounded search/validation summaries
- no hidden promotion seed IDs, hidden stress configs, evaluator internals,
  ambient credentials, repo-local skill bodies, or candidate-invisible artifact
  paths

TS1 neural implementation guidance is not copied from repo-local skills and is
not exposed as a workspace guide file. When the discovery config includes
`centralized_mlp`, `decentralized_mlp`, or `gnn_policy`, the producer renders
`ts1_neural_implementation_contract` inside the prompt/task-packet
`candidate_api_contract`. That field names `CandidatePolicy`, metadata
preservation through `candidate_metadata_template` and
`expected_outputs.required_metadata_fields`, observation value use,
`context.action_dim`, output shape `(B, |F|)`, evaluator-owned action decoding,
module-backed neural implementations, vectorized device-native `act()`, and
setup outside rollout-facing `act()`. The contract is hashed by
`contract_refs.candidate_api_contract`; the candidate harness validates the
model before evaluator handoff. Because no workspace guide/scaffold artifact is
generated, the output allowlist is unchanged and no new artifact path is visible
to the agent runtime.

The agent may edit only allowlisted candidate-local outputs in the controlled
workspace. The initial output contract is:

- `candidate.py` or the configured candidate module path
- candidate metadata matching the required MDP declaration
- optional candidate-local config or notes allowed by the harness manifest
- run/session output captured by the harness
- file-hash manifest for every accepted output

The harness must reject path traversal, symlinks, forbidden imports, invalid
metadata, hidden seed leaks, missing required outputs, non-allowlisted file
edits, and source-tree side effects. Accepted outputs are hashed and copied
into `artifacts/discovery/<run_id>/<candidate_id>/` before existing
`discover-review` and `discover-evaluate` paths see them.

The evaluator remains the only owner of simulator construction, reset, rollout,
baseline comparison, seed assignment, score JSON, candidate records, KPI
decomposition, and promotion evidence. An agent-authored candidate is merely an
attempted candidate artifact until review and evaluator gates pass.
Agent-authored review material may surface static/API risks, but local review
checks and evaluator gates remain authoritative and cannot be waived by the
review agent.

## Candidate API Boundary

The first evaluator supports a direct policy API:

```python
class CandidatePolicy:
    family: str

    def reset(self, *, batch_size: int, device: str) -> None: ...

    def act(self, observation, context) -> "torch.Tensor":
        """Return a nonnegative action tensor with shape (B, |F|)."""
```

The evaluator owns simulator construction, reset, rollout, cost aggregation,
seed assignment, and artifact writing. Candidate code receives observations and
validated read-only context; it does not own simulator state transitions or
feasibility projection.

## Evaluator Contract

`discover-evaluate` takes a discovery config, one candidate path or candidate
record, and an output directory. It must:

- Resolve and snapshot all referenced configs before candidate execution.
- Run static checks before importing candidate code.
- Evaluate against configured baselines with common random numbers where the
  gate allows direct comparison.
- Keep search, validation, and promotion seed splits separate.
- Fail closed on invalid interfaces, shape/device mismatches, NaNs/Infs,
  invariant failures, semantic drift, hidden CPU sync, timeouts, memory budget
  failures, or unreproducible artifacts.
- Produce a score JSON and candidate record for every attempted candidate,
  including failures.

Primary metric: `mean_total_cost`. KPI guardrails include fill rate, service
level, lost sales, inventory turns, working capital, VaR, CVaR, runtime, and
memory. Guardrails may reject a candidate; final champion ranking still uses
original simulator total cost and configured KPIs on held-out scenarios.

## Deterministic Search Controller

`discover-run` wraps the evaluator with a deterministic search controller for
Discovery Mode orchestration. The controller owns budget accounting, batch
planning, acquisition scoring, repair routing, stop decisions, and optional gate
requests. It does not construct simulators, reset environments, run rollouts,
score candidates, assign seeds, write evaluator artifacts, or change simulator
transition, feasibility, cost, reward, KPI, graph, demand, or lead-time
semantics.

Controller state is written to `search_controller.json` in the run directory and
mirrored into `run_summary.json` and `throughput_summary.json`. The artifact
records automation policy, planned batches, candidate acquisition decisions,
gate decisions, stop decisions, and promotion blocking state. It must redact
hidden promotion seed IDs and hidden stress details.

If `discover-run --gate` is omitted, the evaluator remains responsible for the
configured cascade and expensive-gate eligibility. If a gate is requested
explicitly, the controller records the request and blocks hidden promotion or
champion gates while Phase automation permissions remain fail-closed. Candidate
level evaluator exceptions are stored as failed runner nodes and journaled as
candidate outcomes, unless configured stop conditions terminate the run.

Determinism has two levels:

- **Bitwise-deterministic evaluator tests** run on small toy scenarios with
  `strict_determinism: true`, seeded `torch.Generator` streams, and deterministic
  algorithms enabled. These tests prove loader, scoring, artifact, and CRN
  mechanics.
- **Reproducible-within-tolerance production evaluations** run at TS1/TS2 scale
  with named seed bundles and a configured tolerance band on `mean_total_cost`
  and KPI guardrails. The `unreproducible_artifact` rejection category fires when
  reruns disagree beyond that band, not merely because production configs use
  non-bitwise deterministic kernels.

## Score JSON

Minimum evaluator result:

```json
{
  "schema_version": 1,
  "candidate_id": "candidate_sha_or_slug",
  "status": "passed",
  "primary_metric": "mean_total_cost",
  "metrics": {
    "mean_total_cost": 0.0,
    "std_total_cost": 0.0,
    "fill_rate": 0.0,
    "service_level": 0.0,
    "var_95": 0.0,
    "cvar_95": 0.0
  },
  "baseline_comparisons": [
    {
      "baseline_id": "ss_policy_ts1",
      "delta_mean_total_cost": 0.0,
      "percent_delta_mean_total_cost": 0.0,
      "common_random_numbers": true
    }
  ],
  "seed_split": "search",
  "scenario": "test_structure_1",
  "failure_category": null,
  "failure_reason": null,
  "runtime_sec": 0.0,
  "peak_memory_bytes": 0,
  "gates": [
    {
      "name": "tiny_invariant_rollout",
      "runtime_sec": 0.0,
      "peak_memory_bytes": 0,
      "status": "passed"
    }
  ],
  "hardware": {},
  "artifacts": {}
}
```

Hard rejection categories:

- `static_check_failed`
- `import_failed`
- `invalid_interface`
- `shape_or_device_mismatch`
- `forbidden_side_effect`
- `hidden_seed_access`
- `future_randomness_leakage`
- `semantic_drift`
- `simulator_invariant_failed`
- `nan_or_inf`
- `hidden_cpu_sync`
- `timeout`
- `memory_budget_exceeded`
- `unreproducible_artifact`

Detection layers:

| Category | Required Phase 1 detection layer |
|----------|----------------------------------|
| `static_check_failed` | AST import allow-list, forbidden-symbol scan, metadata/schema validation |
| `import_failed` | candidate import smoke after static scan |
| `invalid_interface` | `CandidatePolicy` protocol check |
| `shape_or_device_mismatch` | post-`act()` tensor shape, dtype, device, and finite-value checks |
| `forbidden_side_effect` | runtime guards plus post-run artifact-root diff |
| `hidden_seed_access` | candidate-visible context audit and path guards |
| `future_randomness_leakage` | seed-split audit and prompt/artifact visibility checks |
| `semantic_drift` | resolved-config diff and simulator-owned transition/cost/KPI assertions |
| `simulator_invariant_failed` | tiny deterministic rollout and simulator invariant tests |
| `nan_or_inf` | tensor and metric finite-value checks |
| `static_check_failed` | AST denylist for forbidden imports, side-effect APIs, and host-synchronization-risk patterns such as `.cpu()`, `.numpy()`, `.item()`, `tolist()`, tensor truthiness, and tensor-to-Python conversions |
| `hidden_cpu_sync` | CUDA-visible runtime timing/profiler evidence from `runtime_gpu_hot_path`; this category is emitted only when the runtime gate has GPU synchronization evidence |
| `timeout` | wall-clock timeout around candidate load, reset, act, and gate execution |
| `memory_budget_exceeded` | configured memory budget and device peak-memory checks |
| `unreproducible_artifact` | bitwise toy rerun or production tolerance-band rerun check |

GPU hot-path detection starts with an always-available AST scan for `.cpu()`,
`.numpy()`, `.item()`, `tolist()`, tensor truthiness, tensor-index-to-Python
helpers, and per-env loop patterns in candidate `act()` code. These static
findings are pre-runtime host-synchronization risks and are classified as
`static_check_failed`, including on CPU-only hosts. The `hidden_cpu_sync`
category is reserved for CUDA-visible runtime evidence from
`runtime_gpu_hot_path`: the gate must run on a CUDA device, use CUDA-event
timing, and record `gpu_synchronization_evidence=true`. CPU-only timing runs are
`cpu_runtime_diagnostic` evidence and may support smoke/ranking diagnostics, but
they do not satisfy GPU-sensitive promotion claims. TS2 pass-through candidates
may require `torch.profiler` or Nsight profile diffs before promotion.

## Candidate Record

Minimum retained record:

```json
{
  "schema_version": 1,
  "candidate_id": "candidate_sha_or_slug",
  "family": "direct_policy",
  "representation": "centralized_mlp",
  "policy_search_representation": "centralized_mlp",
  "action_format": "raw_representation",
  "implementation_mechanism": "trainable_module",
  "hypothesis": "short human-readable claim",
  "lineage": {
    "parent_ids": [],
    "mutation_kind": "seed|llm_edit|param_mutation|template_mutation|repair"
  },
  "hashes": {
    "candidate_code": "sha256",
    "candidate_config": "sha256",
    "resolved_config": "sha256"
  },
  "mdp_declaration": {},
  "allowed_imports": [],
  "mutation_scope": [],
  "budgets": {
    "timeout_sec": 0,
    "memory_bytes": -1
  },
  "prompt_summary": "candidate-visible summary, with no held-out seed IDs",
  "artifact_paths": {}
}
```

The record must be sufficient to rerun evaluation without chat history.
Gate budget memory semantics are shared by config, records, and artifacts:
`memory_bytes > 0` is the hard peak-memory cap that can trigger
`memory_budget_exceeded`; `memory_bytes <= 0` means no enforced peak-memory cap
for that gate. Default config examples use `-1` for uncapped gates so `0` is not
mistaken for a measured zero-byte allocation.

## Archive, Index, And Working Context Contract

Append-only archives are provenance, not agent prompt input. Full
`ideas/<idea_id>.json`, raw candidate score artifacts, candidate records,
selector decisions, task packets, prompts, `AgentTraceRecord` artifacts,
journals, reports, and solution database rows remain durable audit records for
rerun and review. Agent suggestion, planning, resume, and analysis contexts must not glob those
archives or pass unbounded historical files directly to prompts. Later phases
must build bounded, hash-addressed, seed-redacted working-context artifacts from
reviewed indexes and evidence summaries.

The run-local live idea index is the authoritative planning catalog. The index
may point to full append-only idea records, but only compact index entries whose
hash/path checks pass may enter default agent-runtime working context. An idea's
lifecycle `status` and catalog `visibility` are separate:

- Lifecycle `status` describes the idea record state, such as `proposed`,
  `selected`, `rejected`, `combined`, `implemented`, or `archived`.
- Catalog `visibility` controls default planning eligibility. `active` ideas
  may enter default planning context. `inactive` ideas remain archived and are
  excluded unless a reviewed operator flow explicitly allows them.
- Legacy/default mapping is: `proposed`, `selected`, `combined`, and
  `implemented` default to `active`; `rejected` and `archived` default to
  `inactive`. A future `superseded` state must default to `inactive` unless the
  index explicitly reactivates a replacement.
- Explicit `--idea-id` requests must fail closed for missing IDs, inactive IDs,
  malformed index entries, path traversal, full-record hash mismatches,
  compact-summary hash mismatches, and path/hash disagreement between the index
  and the full record.

Phase 1 implements this with an `IdeaCatalog` reader over `ideas/index.jsonl`.
Planning does not glob `ideas/idea_*.json`; stale archive records are ignored
unless the live index has an active, hash-verified entry for them. Full
`IdeaRecord` JSON files remain immutable archive records. Live index entries
carry the current lifecycle status, catalog visibility, replacement or
supersession metadata, full-record path, full-record persisted-byte hash,
compact-summary hash, and inclusion reason consumed by planning.

Bounded context budgets are measured in explicit units, never only item counts.
Every bounded section must report:

- configured `max_items`, `max_chars_per_item`, `max_total_chars`, and optional
  `max_bytes`;
- raw source count, included count, omitted count, emitted chars, emitted bytes,
  truncation reason, and inclusion reason.

Inclusion reasons are part of the artifact contract. Examples include
`active_idea_from_live_index`, `recent_high_score`, `near_miss_kpi_tradeoff`,
`interesting_failure_for_repair`, `diversity_slot`, and
`analysis_finding_selected`.

Hash-addressed context artifacts must hash the exact payload consumed
downstream. If the artifact is persisted as bytes, the hash basis is the exact
persisted bytes. If the artifact is materialized from canonical JSON, the hash
basis is the canonical JSON payload with deterministic key order and separators.
Source references must record artifact ID, path, kind, hash, candidate-visible
flag, and the consumed hash basis (`persisted_bytes` or `canonical_json`).

Every prompt-facing context artifact must include a redaction audit proving that
hidden promotion seed IDs, hidden stress paths, and per-seed promotion traces
are absent. The audit must record scanned artifact paths and fail closed when a
scan is missing, failed, or incomplete.

Every downstream artifact that consumes a context artifact must cite the
context artifact ID and hash. Agent traces, selector decisions, prompts, task
packets, analysis reports, and manifests must not silently rebuild equivalent
context from raw archives.

### `DiscoveryEvidencePack`

`DiscoveryEvidencePack` is the shared evidence summary schema for both planning
and analysis contexts. It is versioned, hash-addressed, budgeted by section,
and seed-redacted.

- Required: `schema_version`, `evidence_pack_id`, `evidence_pack_hash`,
  `created_at`, `hash_basis`, `source_artifact_refs`, `sections`,
  `budget_report`, `redaction_audit`, and `consumer_contract`.
- `source_artifact_refs`: artifact ID, path, kind, hash, candidate-visible
  flag, and consumed hash basis.
- `sections`: typed summaries such as `elites`, `diverse_alternatives`,
  `near_misses`, `failures`, `recent_attempts`, and `analysis_findings`.
- `budget_report`: one explicit budget report per section using the units
  above.
- `redaction_audit`: hidden seed IDs absent, hidden stress paths absent,
  per-seed promotion traces absent, and scanned artifact paths.
- `consumer_contract`: allowed consumers, fail-closed requirements, and required
  downstream citation fields including `evidence_pack_hash`.

Evidence packs may summarize search and validation evidence only through
candidate-visible aggregate fields. Promotion seed IDs, hidden stress config
paths, and per-seed promotion traces must never appear in evidence packs used
by planning or analysis agents.

Phase 2 implements candidate planning evidence with `CandidateEvidenceMemory`.
It deterministically builds one run-local
`candidate_evidence/candidate_evidence_pack.json` artifact instead of passing
every evaluated candidate score or record path to planning agents. The pack
summarizes elites, diverse alternatives, near misses, failures, and recent
attempts under the configured `candidate_evidence` context budget. Each section
records inclusion reason, omitted counts, emitted chars/bytes, and compact
score/record hash references for included candidates. Full evaluator score,
gate, review, manifest, candidate snapshot, and candidate-record artifacts
remain in the archive for audit and rerun; planning receives only the bounded
evidence-pack artifact ID. Promotion-split scores are excluded from planning
packs, and hidden promotion seed IDs or hidden stress paths fail redaction.

The analysis-evidence workflow writes
`analysis_evidence/analysis_evidence_pack.json`. `discover-analyze` builds this
bounded pack before invoking the configured analysis agent and passes it as the only analysis input
artifact. The pack summarizes selected candidate attempts and existing solution
database findings under the `analysis_findings` and `recent_attempts` context
budgets, records inclusion reasons and omitted-count summaries, redacts hidden
promotion seed IDs and hidden stress paths, and cites full source artifacts by
hash/path for audit. Analysis agent configs must consume this pack rather than raw
full-history `score.json`, review, candidate-record, candidate run directory, or
solution-database artifacts. Analysis agent traces must cite the pack artifact ID
and `evidence_pack_hash`.

### `DiscoveryContextPack`

`DiscoveryContextPack` is the typed boundary between append-only archives and
agent-runtime working context. It is a compact, versioned, hash-addressed,
seed-redacted artifact. Later planning phases must pass this pack, not raw
archive fan-in, to configured planning and resume workflows.

- Required: `schema_version`, `context_pack_id`, `context_pack_hash`,
  `created_at`, `hash_basis`, `source_artifact_refs`, `idea_catalog`,
  `candidate_evidence`, `budget_report`, `redaction_audit`, and
  `consumer_contract`.
- `source_artifact_refs`: artifact ID, path, kind, hash, candidate-visible flag,
  and consumed hash basis.
- `idea_catalog`: compact entries selected from the live index with `idea_id`,
  lifecycle status, catalog visibility, inclusion reason, omitted count,
  full-record path/hash, and compact-summary hash.
- `candidate_evidence`: references to canonical evidence-pack sections with
  evidence pack ID/hash, section ID/type, inclusion reason, omitted-count
  summary, source score hashes, and source record hashes.
- `budget_report`: one explicit budget report per context section using the
  units above.
- `redaction_audit`: hidden seed IDs absent, hidden stress paths absent,
  per-seed promotion traces absent, and scanned artifact paths.
- `consumer_contract`: allowed consumers, required fail-closed behavior, and
  downstream artifact fields that must cite `context_pack_hash`.

Consumers must fail closed for missing packs, hash mismatches, malformed source
refs, failed redaction audits, budget-report gaps, unknown consumers, and
missing downstream `context_pack_hash` citations.

Candidate-planning writes `context/context_pack.json` before agent candidate
planning. Standalone `discover-plan-candidates` and the `discover-run --resume`
planning path pass that pack as the agent input artifact and require traces,
workflow input metadata, run summaries, and manifests to cite its
`context_pack_id` and `context_pack_hash`. Full idea records remain archive
artifacts; planning hydrates their bodies only after the selector returns idea
IDs and the live index revalidates path, full-record hash, and compact-summary
hash against the context pack.

## Seed Policy

Seed splits are named and owned by evaluator config:

- `search`: visible to candidate selection and prompt summaries.
- `validation`: used to confirm promising candidates before expensive gates.
- `promotion`: hidden held-out seeds and stress scenarios for champion review.

Search and validation results may be summarized for future prompts. Promotion
seed IDs, hidden stress-config paths, and per-seed promotion traces must not be
included in candidate prompt context. Common random numbers are required for
baseline comparisons within a gate unless the gate explicitly documents why not.

### Common Random Numbers

Default CRN means the candidate and baseline within a gate share:

- Per-env demand streams.
- Per-edge per-SKU lead-time streams.
- Initial-inventory realization.
- Reset masks and episode-horizon schedule.

CRN gates must run with a deterministic replay mode for the compared stochastic
streams: deterministic kernels where available, named seed bundles, and seeded
`torch.Generator` instances per stream on the target device. A required Phase 1
test runs two seeded rollouts with identical actions on the same device and
asserts identical trajectories for the CRN-covered state and exogenous streams.

Gates that intentionally resample demand parameters, lead-time parameters, or
stress scenarios are non-CRN gates. Their score JSON must set
`common_random_numbers: false` for the affected baseline comparison and record
the reason in the gate artifact. The contract follows `docs/data_contract.md`
for per-SKU broadcasting, the `seed_strategy` fields in demand and lead-time
configs, and the deterministic regression categories in `docs/simulator_tests.md`.

## Gate Cascade

Default gates:

1. Static scan and metadata validation.
2. Import/API smoke with no simulator side effects.
3. Tiny deterministic invariant rollout.
4. `baseline_structure` smoke diagnostic.
5. TS1 search ranking against configured `(s, S)` and trivial baselines.
6. TS1 validation ranking on validation seeds.
7. Explicit TS2 scaled stress gate for every TS1-passing NN candidate, or a
   typed artifact-backed exclusion.
8. Held-out promotion on hidden seeds/scenarios.
9. Champion bakeoff with KPI decomposition, artifacts, and human review.

At least three tiers must exist before promotion-review acceptance. Early
smoke validation only needs a deterministic subset, but its score and artifact
schema must be compatible with this cascade.

When a TS1 discovery config includes a TS2 gate, the TS2 gate must declare its
own gate-level target so `test_structure_2` resolves through TS2 configs instead
of reusing the TS1 experiment. Omitting `--gate` defaults to TS1 search ranking;
operators request TS2 explicitly for pass-through stress evidence.

## Revised Configured-NN Study Contract

The operator-facing unattended discovery workflow targets the completed
TS1 neural-network candidate count configured by
`workflow.target_nn_candidates`; the code default and baseline discovery config
are both 5. A completed NN candidate has artifact-backed
lineage, a neural policy-search representation (`centralized_mlp`,
`decentralized_mlp`, or `gnn_policy`), an actual NN implementation mechanism
such as `agent_candidate`, `trainable_module`, or `trained_checkpoint`, TS1
training metadata when applicable, evaluator scores, and configured-baseline
plus trivial-policy comparisons. Smoke probes, built-ins, failed
candidate-harness runs, failed manifest preparations, and untrained
placeholders do not satisfy the configured-NN count.

TS1 workflow completion is independent of `(s,S)` outperformance. The final
findings report must state whether each candidate beat the configured `(s, S)`
baseline and trivial baselines, but absence of a winner is a valid completed
research outcome when the evidence is complete.

TS2 pass-through applies to every TS1-passing NN candidate. Each such candidate
must have a TS2 evaluation artifact for `ts2_scaled_stress` or a typed exclusion
record citing the artifact-backed eligibility rule that excluded it.
`discover-ts2-pass-through` resolves that set from `candidate_store.json`, TS1
score artifacts, and candidate records, then invokes evaluator-owned
`ts2_scaled_stress` in single-gate mode for each selected candidate. A
one-candidate selector can be a compatibility probe, but it is not the
pass-through contract.

The required final findings report is a first-class artifact. It must be
regenerable from persisted artifacts without chat history; cite TS1/TS2 scores
or exclusion records, baseline and trivial-policy comparisons, KPI movement,
hardware/runtime evidence, redaction checks, artifact paths, and hashes where
available; and classify the outcome as `winner_found`,
`completed_no_winner`, `completed_no_ts1_passers`,
`completed_no_ts2_passers`, `blocked_environment`, or
`blocked_artifact_contract`. No-winner and no-passer classifications are not
terminal errors when the report proves the workflow completed honestly.
Parent repair workflows must make that distinction from artifacts, not stdout:
they journal NN candidate count, TS1 completion, TS2 pass-through completion,
final report path, result classification, redaction status, and git provenance
before declaring success. The parent success audit must parse
`final_report/final_findings_report.json` and persisted `NNStudyProgress`
target evidence from `run_summary.json`; a CLI exit code or printed final
report path is not sufficient. Repair workers may run targeted reproductions,
public contract probes, and regressions for the failing producer/validator, but
the parent owns the full clean `discover-workflow-once` rerun after accepting a
repair. One-candidate selector failures on optional promotion review paths may
be valid no-winner/no-passer evidence only after the parent runs
`discover-final-report` and validates a completed report classification.

### Operator Runbook Expectations

Live configured-NN operation requires the same artifact contract plus the actual
external execution contracts: visible CUDA hardware when
`configs/runtime/compute.yaml` requests `cuda` or `cuda:N`, working Deep Agents
model profiles and backend credentials, the repo-owned Deep Agents candidate
harness, and a runtime budget large enough for multi-hour TS1 candidate
training/evaluation. Missing GPU visibility, missing Deep Agents backend
credentials, failed model probes, failed candidate-harness initialization, or
unavailable runtime budget are `blocked_environment` evidence. Missing or
malformed candidate-store entries, score artifacts, TS2 result/exclusion
records, hashes, citations, redaction audits, or final report artifacts are
`blocked_artifact_contract` evidence.

Operators should preserve and cite the run directory, `candidate_store.json`,
`run_summary.json`, `throughput_summary.json`, per-candidate score and
candidate-record artifacts, `ts2_stress/ts2_pass_through_manifest.json`, and
`final_report/final_findings_report.json`. `winner_found` reports positive
baseline outperformance. `completed_no_winner`, `completed_no_ts1_passers`, and
`completed_no_ts2_passers` are complete negative research outcomes when the
report proves TS1/TS2 status, configured-baseline and trivial-policy
comparisons, KPI movement, hardware/runtime evidence, artifact citations, and
redaction checks. Long unattended repair loops also preserve
`artifacts/run_single_loop/journal.json` and
`artifacts/run_single_loop/repair_attempt_<n>.json`; each repair attempt report
is written before long validation starts and carries root-cause evidence,
targeted validation, heartbeat/deadline status, boundary-preservation notes, and
the final probe result so parent review does not depend on a transient agent
transcript.

## First Target: TS1

TS1 is the first serious ranking scenario. `baseline_structure` is only a cheap
smoke diagnostic.

Default TS1 paths:

- Experiment: `configs/experiments/ts1_experiment.yaml`
- Network: `configs/networks/test_structure_1`
- Demand: `configs/demand/normal_iid_ts1.yaml`
- Lead time: `configs/lead_times/stochastic_ts1.yaml`
- Cost: `configs/costs/ts1_costs.yaml`
- Baseline policy: `configs/policies/ss_policy_ts1.yaml`
- Simulator: `configs/simulator/gpu_batched_ts1.yaml`
- Training: `configs/training/ppo_small_ts1.yaml`
- Evaluation: `configs/evaluation/monte_carlo.yaml`

Pinned TS1 dimensions from current configs:

- `N=18`, `E=25`, `K=40`, `N_ret=12`, `L_max=5`
- `|F|=375`
- `obs_dim=3361` for the default observation config without action mask
- candidate action shape `(B, 375)`

Default TS1 evaluator budgets:

| Gate split | Seed bundle | Default budget | Determinism |
|------------|-------------|----------------|-------------|
| `search` | `configs/discovery/seeds/search_v1.yaml` | 4 seeds x 1024 envs x 90 steps, target wall-clock under 60 s on H100 | CRN, deterministic stream replay |
| `validation` | `configs/discovery/seeds/validation_v1.yaml` | 8 seeds x 4096 envs x 90 steps | CRN, deterministic stream replay |
| `promotion` | `configs/discovery/seeds/hidden_promotion_v1.yaml` | 16 hidden seeds x 8192 envs x 90 steps plus TS2 stress when relevant | held-out, not candidate-visible |

These are evaluator defaults, not simulator config replacements. Larger Monte
Carlo and TS2 budgets may be selected by config after the deterministic subset
is passing and throughput is measured.

Required TS1 policy families:

- `centralized_mlp`: global observation, one policy emits `(B, |F|)`.
- `decentralized_mlp`: local or role-scoped observations assembled into one
  simulator action tensor.
- `gnn_policy`: graph-aware features, message passing, edge-SKU action decoding.

Constant raw-action templates are smoke diagnostics only. They must use an
explicit smoke-only representation such as `smoke_template` or
`action_scale_probe`, an explicit smoke implementation mechanism, and
`action_format: raw_representation`. They may not be recorded as
`centralized_mlp`, `decentralized_mlp`, or `gnn_policy` candidates.

Non-smoke candidates labeled `centralized_mlp`, `decentralized_mlp`, or
`gnn_policy` must prove the mechanism through both metadata and source:
observation data use, evaluator-owned raw-action decoding, a trainable module
or checkpoint-backed loader, and the representation-specific global, local, or
graph feature contract. Their rollout-facing `act()` must derive width from
`context.action_dim`, return raw output shape `(B, |F|)`, stay vectorized and
device-native, and keep module/layer setup, static graph tensors, masks, and
reusable buffers outside `act()`. Static review fails closed when those labels
and the source mechanism disagree.

TS1 comparison artifacts must include resolved config, baseline result, candidate
score JSON, candidate record, seed split name, common-random-number flag, KPI
decomposition, runtime/memory, and validation commands.

## TS1 Readiness Preconditions

TS1 ranking supports representation claims after these readiness items are
recorded and accepted:

- The TS1 `(s, S)` baseline calibration status must be recorded. The current
  `docs/future-work.md` note says warehouse/DC parameters are simplified and should
  be refined from downstream demand aggregation.
- The candidate-visible observation schema must be explicit. The current
  pipeline observation aggregates away lead-time bucket and inbound-edge
  information, which is a known partial-observability limitation.
- If either item is neither resolved nor human accepted, evaluator output and
  prompt context must label it as a limitation, and Phase 1 tests must prove the
  chosen observation/action schema is the intended one.

Current posture: the baseline-calibration and candidate-visible observation
readiness items are human accepted for TS1 representation-ranking claims. The
downstream-demand baseline refinement and richer pipeline-observation work stay
tracked in `docs/future-work.md`, but they are not active blockers for TS1
representation-ranking evidence.

The evaluator artifact must include a TS1 readiness checklist with baseline
calibration status, observation feature choice, candidate-visible state policy,
and the test result that proves the selected observation/action schema.
Representation-ranking analysis reports must cite this readiness artifact with
`representation_ranking_claim_allowed=true`; otherwise they must carry an
explicit limitation label and promotion packages for TS1 neural/trainable
candidates remain blocked.

## TS2 Stress Target

TS2 is a pass-through stress gate for TS1-passing NN candidates, not the first
ranking target.

Default TS2 paths:

- Single-GPU smoke/production metadata: `configs/experiments/ts2_experiment.yaml`
- 8-GPU fast gate: `configs/experiments/ts2_multigpu_fast_experiment.yaml`
- 8-GPU scaleout gate: `configs/experiments/ts2_multigpu_scaleout_experiment.yaml`
- Network: `configs/networks/test_structure_2`
- Simulator: `configs/simulator/gpu_batched_ts2_multigpu.yaml`
- Training: `configs/training/ppo_small_ts2_multigpu_fast.yaml` or
  `configs/training/ppo_small_ts2_multigpu_scaleout.yaml`

Pinned TS2 dimensions:

- `N=82`, `E=150`, `K=400`, `N_ret=60`, `L_max=7`
- `|F|=7740`
- `obs_dim=89601` for the default observation config without action mask
- candidate action shape `(B, 7740)`

TS2 discovery gates must cite memory-budget expectations and the
`docs/overhead-analysis.md` minibatch-generator diagnostic when configuring DDP
budgets.

The default TS1 discovery config wires this as `ts2_scaled_stress`, with
`target.scenario: test_structure_2` and a single-GPU TS2 smoke experiment. Larger
multi-GPU TS2 gates should use the documented fast or scaleout experiment files
and remain governed by `docs/multi_node.md`.

## Promotion Rules

`inventory-lab discover-analyze <run-dir>` writes candidate analysis artifacts
from existing evaluator, review, experiment-tree, and runner records.
It creates `analysis/<candidate_id>/analysis_report.json`,
`analysis/<candidate_id>/report.md`, `analysis_summary.json`, append-only
`solution_database.jsonl`, and `solution_database_index.json`. Before
configured agent analysis, the command writes
`analysis_evidence/analysis_evidence_pack.json` as the bounded working context;
full score, review, candidate-record, experiment-tree, and solution-memory
archives remain provenance. The command may distinguish a better score from
credible scientific improvement, but it cannot promote, approve, or redefine
simulator semantics. Hidden promotion seed IDs and hidden stress details remain
redacted.

`inventory-lab discover-human-decision <run-dir> <candidate-node-id>` records an
explicit human accept/reject decision after artifact review. It writes
`human_decisions/<decision_id>.json` and appends a `human_accepted` or
`human_rejected` solution database record. The decision is provenance only: it
does not approve simulator-modeling changes or bypass held-out evidence,
baseline, KPI guardrail, reproducibility, ablation, or promotion-review
requirements. Accepted decisions additionally require deterministic
promotion-review eligibility, a promotion-review artifact reference, and an
explicit human action; unattended automation must omit acceptance or record a
rejection for unresolved findings.

A champion can be proposed for a normal PR only when it has:

- Held-out `mean_total_cost` improvement over configured `(s, S)` baseline.
- KPI guardrail preservation or explicitly reviewed trade-offs.
- Reproducible code, configs, seeds, records, journals, manifests, logs, and
  hardware/runtime metadata.
- Baseline and trivial-policy comparisons.
- Ablation and replication evidence supporting the claimed mechanism.
- Validation commands and known failure modes.
- Human review. No generated candidate merges on search-seed performance alone.

`inventory-lab discover-promote <run-dir> <candidate-node-id>` builds a
human-gated promotion review package from existing candidate-store and
experiment-tree artifacts. It writes `champion_review.json` and `champion_pr.md` under
`artifacts/discovery/<run_id>/<candidate_id>/`, blocks packages without held-out
promotion evidence, and redacts hidden promotion seed IDs. The command does not
approve, merge, or redefine simulator semantics.

`inventory-lab discover-final-report <discovery.yaml> <run-dir>` writes
`final_report/final_findings_report.json` and a matching markdown summary from
persisted artifacts only. The report classifies winner, no-winner, no-passer,
environment-blocked, and artifact-contract-blocked outcomes; cites TS1/TS2
scores, candidate records, baseline comparisons, runtime/hardware evidence, and
hashes where files are available; audits hidden seed IDs, hidden stress paths,
and credential material; and reports promotion package status without requiring
configured `(s,S)` outperformance.

## Phase 0 Exit Checklist

Phase 0 is complete only when:

- `PLAN.md` names this spec and Phase 0 acceptance traces to its sections.
- `PLAN.md` records the candidate-harness roadmap, current-phase source, and
  current Deep Agents production boundary.
- `docs/agent_roles_and_routing.md` describes the Deep Agents candidate harness
  as an artifact producer, not a simulator or evaluator authority.
- This spec documents the candidate workspace and artifact handoff contract.
- Operator docs and `docs/config_schema.md` mention the discovery subsystem
  paths, CLI, artifact root, and config expectations.
- References to deleted or retired docs are either restored as compatibility
  pointers or removed.
- Retired namespace strings such as `configs/evolution/`,
  `src/inventory_lab/evolution/`, `evolve-evaluate`, and
  `artifacts/evolution/` are documented only as historical names.
- TS1 readiness questions are resolved or recorded as explicit limitations.
- Documentation validation checks for missing references, namespace consistency,
  and acceptance traceability have been run. The discovery docs guardrail is
  `uv run python scripts/check_discovery_docs.py`.
