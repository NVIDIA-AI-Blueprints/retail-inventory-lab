# Contract Skills Review

Date: 2026-05-28

## Scope

This review covers the unattended discovery repair workflow, the agent roles
that generate or repair discovery artifacts, and the producer/consumer
contracts that are currently blocking runs when candidates violate discovery
or GPU hot-path rules.

I reviewed:

- `docs/agent_governance.md`
- `PLAN.md`
- `README.md` discovery workflow
- `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md`
- `.cursor/skills/terminal-error-fix/SKILL.md`
- `.cursor/skills/ts1-neural-candidate-implementer/SKILL.md`
- `.cursor/skills/gpu-hot-path-review/SKILL.md`
- `.cursor/skills/candidate-mechanism-reviewer/SKILL.md`
- `.cursor/skills/discovery-evidence-curator/SKILL.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/algorithmic-discovery/inventory-mdp-policy-discovery.md`
- `docs/agent_roles_and_routing.md`
- `docs/multi-agent-architecture.md`
- `configs/discovery/baseline.yaml`
- `configs/runtime/compute.yaml`
- the prompt, task-packet, OpenCode, NAT, review, static-scan, evaluator, and
  contract-check code under `src/inventory_lab/discovery/`

No local failed discovery run artifacts were present under `artifacts/discovery`
at review time, so the findings below are based on source contracts and
workflow surfaces rather than a specific failed `score.json` or
`runtime_hot_path_gate.json`.

## Summary

Providing agents more specific skills will help, but only if "skills" are
converted into candidate-visible contracts, workspace-local guidance,
templates, schemas, and deterministic validators. Giving OpenCode or NAT agents
direct access to repo-local `.cursor/skills` is not aligned with the current
candidate isolation contract and would weaken the boundary that prevents
candidate-invisible docs, configs, seed material, and internal implementation
paths from entering generated candidate context.

The highest-value skill content is already present in repo-local form:

- `ts1-neural-candidate-implementer` for preserving neural representation,
  `context.action_dim`, observation use, evaluator-owned decoding, and
  candidate-local outputs.
- `gpu-hot-path-review` for hidden synchronization and hot-path shape/setup
  issues.
- `candidate-mechanism-reviewer` for idea -> task packet -> metadata -> source
  -> review/evaluator equivalence.
- `discovery-evidence-curator` for making repeated failure modes visible to
  future NAT planning.

The current implementation partially distills that guidance into prompts,
task packets, Pydantic schemas, static scan, OpenCode harness checks, review,
and evaluator gates. The key gap is that the guidance is not yet complete
enough to make generated TS1 neural candidates GPU-native by construction
before they reach the runtime hot-path gate.

## Findings

### HIGH: Directly exposing repo-local skills to OpenCode would violate the candidate workspace contract

Evidence:

- The workflow says the repair sub-agent's only top-level skill is
  `terminal-error-fix`; it may use referenced safeguards but must not switch to
  broad workflow skills (`run-discovery-workflow-and-repair-errors`, lines
  121-128 and 674-680).
- The OpenCode harness denies the `skill` permission and denies repo reads for
  `.cursor/**`, docs, configs, source, tests, and other candidate-invisible
  paths (`opencode_harness.py`, lines 79-92 and read-permission code).
- OpenCode is instructed to implement from only workspace-local `prompt.md`,
  `task_packet.json`, and `candidate_metadata_template.json`
  (`opencode_harness.py`, lines 60-64).

Assessment:

Specific skills should not be handed to OpenCode as readable `.cursor/skills`
files. That would either fail under the current harness or require widening
permissions in a way that conflicts with the isolation/redaction contract.

Recommendation:

Distill skill content into the existing candidate-visible surfaces:

- `candidate_api_contract`
- `candidate_metadata_template`
- `expected_outputs`
- `governance_constraints`
- prompt markdown
- workspace-local scaffold or implementation guide, if added as a first-class
  contract with allowlist and preflight support

Do not add `.cursor/skills` to the OpenCode read allowlist.

### HIGH: The runtime hot-path budget is contractually producer-visible, but it is not rendered into candidate-visible prompt/task-packet artifacts

Evidence:

- `PLAN.md` says the `runtime_gpu_hot_path` budget is a producer-visible
  contract and that `candidate_act_ms / baseline_no_order_act_ms` must stay
  within configured `max_act_time_ratio` when CUDA synchronization evidence is
  available (`PLAN.md`, lines 91-95).
- `configs/discovery/baseline.yaml` configures `runtime_gpu_hot_path` with
  `act_timing_warmup: 3`, `act_timing_repeats: 10`,
  `max_act_time_ratio: 25.0`, and `runtime_sync_policy: cpu_diagnostic`
  (`baseline.yaml`, lines 226-238).
- `prompts.py` includes visible gate names, device, num envs, horizon, target,
  and action shape, but not `max_act_time_ratio`, `act_timing_warmup`,
  `act_timing_repeats`, or `runtime_sync_policy` (`prompts.py`, lines
  530-535).
- `OPENCODE_PROMPT_REQUIRED_TOKENS` requires sync-related words but does not
  require the configured runtime budget or budget source (`constants.py`, lines
  60-82).

Assessment:

Agents can follow the visible API and still produce candidates that are far too
slow for the CUDA timing ratio gate. A skill can help explain the rule, but the
durable fix is to render the runtime budget from validated config into the
prompt/task packet and validate that it is present.

Recommendation:

Make `runtime_gpu_hot_path` a structured candidate-visible contract sourced
from `DiscoveryConfig`, not a prose-only skill reminder. Add it to:

- `candidate_api_contract` or `evaluation_plan`
- prompt markdown
- task packet JSON
- prompt required-token or structured contract validation
- `discover-contract-check` diagnostics
- regression tests that fail if the budget disappears or is hard-coded outside
  config

### HIGH: The TS1 neural implementation skill is aligned with the failure mode, but it is not an executable contract for the OpenCode agent

Evidence:

- `ts1-neural-candidate-implementer` states exactly the contract OpenCode needs:
  preserve task-packet-owned metadata, use `CandidatePolicy`, emit `(B, |F|)`,
  use observation values, use evaluator-owned action decoding, use
  `context.action_dim`, and avoid `.cpu()`, `.numpy()`, `.item()`, `tolist()`,
  tensor truthiness, per-environment loops, filesystem, network, subprocess, or
  agent calls in `act()` (skill lines 26-110).
- The generated prompt currently includes much of this as prose
  (`prompts.py`, lines 260-357).
- The OpenCode harness validates prompt tokens and candidate metadata/source
  before accepting outputs (`opencode_harness.py`, lines 584-604 and
  1235-1293).

Assessment:

The skill is useful, but only as source material. It does not currently reach
the candidate implementation agent as a named skill because OpenCode is only
allowed to read workspace-local artifacts. The repo is relying on prose and
static scan to approximate skill behavior.

Recommendation:

Create a first-class "TS1 neural implementation guide" contract from this
skill and render it into the workspace in a controlled way. Two safe options:

- Keep it inside prompt/task-packet structured fields and add stronger
  validators.
- Add a workspace-local read-only `implementation_guide.md` or scaffold file
  only after updating OpenCode required/allowed output/input contracts,
  preflight, prompt-token checks, and tests.

The guide should be generated from repo constants/config, not copied manually
from `.cursor/skills`.

### HIGH: Skills alone will not catch several GPU hot-path violations that the current static scan does not enforce

Evidence:

- The prompt forbids per-environment Python loops and tensor-to-Python
  conversion (`prompts.py`, lines 332-336).
- Static scan enforces forbidden imports, `.cpu()`, `.numpy()`, `.item()`,
  `tolist()`, selected tensor-to-Python conversions, tensor truthiness, flat
  observation access, representation metadata, observation use, and
  `context.action_dim` (`static_scan.py`, lines 180-244 and 488-575).
- I did not find static checks for all loop/setup patterns that cause slow
  CUDA hot paths, such as loops over batch rows, loops over action dimension,
  module construction inside `act()`, repeated shape/device tensor allocation
  inside `act()`, or repeatedly constructing CPU tensors before moving them.
- The evaluator catches runtime ratio violations only later in
  `runtime_gpu_hot_path` (`evaluator.py`, lines 2122-2240).

Assessment:

Providing a GPU hot-path skill to the implementation agent should reduce bad
generations, but it cannot guarantee compliance unless producer-side static
or pre-handoff validation is extended. Otherwise the workflow still pays the
cost of generating and running candidates that fail later.

Recommendation:

Use `gpu-hot-path-review` content to define additional producer-side checks:

- reject module/layer construction inside `act()`
- reject obvious per-batch and per-action loops in `act()`
- flag tensor factories inside `act()` when they are not shape-static and
  device-native
- require setup, static tensors, and masks to be initialized in `__init__` or
  `reset()`
- add a cheap pre-handoff hot-path validation using the same evaluator/static
  scan logic rather than a separate rule system

### MEDIUM: `terminal-error-fix` should remain the only repair sub-agent top-level skill, but it needs failure-specific reference guidance

Evidence:

- The parent workflow correctly limits repair delegation to one foreground
  sub-agent and one top-level skill, `terminal-error-fix`, to preserve workflow
  state ownership (`run-discovery-workflow-and-repair-errors`, lines 99-134
  and 667-691).
- `terminal-error-fix` already contains a generated artifact and contract-drift
  audit that requires naming the producer, candidate-visible instruction
  surface, persisted artifact/schema, consumers, owning contract, and
  regression boundary.

Assessment:

The parent should not hand the repair worker a new broad workflow skill.
However, `terminal-error-fix` can safely reference domain-specific skills as
checklists based on `failure_category` or failed command surface.

Recommendation:

Extend `terminal-error-fix` guidance, not the parent workflow boundary:

- for `hidden_cpu_sync` or `runtime_gpu_hot_path`, read `gpu-hot-path-review`
  and `ts1-neural-candidate-implementer` as reference checklists
- for representation/mechanism drift, read `candidate-mechanism-reviewer`
- for missing/stale context/evidence packs, read `discovery-evidence-curator`

Keep `terminal-error-fix` as the only top-level repair skill and keep the
structured return schema unchanged.

### MEDIUM: `candidate-mechanism-reviewer` is useful for mechanism drift, but not sufficient for hot-path contract compliance

Evidence:

- `candidate-mechanism-reviewer` is designed to compare idea, selector, task
  packet, prompt, metadata, source, review, and score artifacts and reject
  candidates that "run" but implement the wrong mechanism (skill lines 10-71).
- Static scan already enforces several neural mechanism requirements:
  `uses_observation`, observation value use, action decoder metadata,
  `context.action_dim`, trainable module source, and representation-specific
  feature contracts (`static_scan.py`, lines 488-575).

Assessment:

This skill will help with blockers caused by `centralized_mlp`,
`decentralized_mlp`, or `gnn_policy` candidates drifting into
`action_scale_probe`, constant-zero behavior, or shape-only implementations.
It does not directly solve CUDA timing ratio failures.

Recommendation:

Use its checklist in deterministic review and repair triage, but keep it
separate from the runtime hot-path contract. If promoted into automation,
encode it as review-record checks and static-scan failures rather than as an
LLM-only review opinion.

### MEDIUM: NAT schemas already function like role-specific skills, but current role configs do not attach repo-local skill bodies

Evidence:

- NAT configs define roles, functions, model profiles, input/output artifact
  kinds, telemetry, and fail-closed behavior. The implement-candidate workflow
  only prepares an OpenCode job manifest from a coding task packet and prompt
  (`implement_candidate.yaml`, lines 1-56).
- `NatPromptArtifactInput` and `NatCodingTaskPacketProposal` include strong
  schema descriptions and validators for OpenCode candidate outputs, prompt
  tokens, task-packet metadata, expected outputs, and candidate contract parity
  (`nat_tools.py`, lines 559-624 and 640-895).

Assessment:

NAT agents already receive contract shape through Pydantic schemas. Adding
free-form repo-local skill files to NAT would be a new mechanism and is not
the current architecture. The safer approach is to strengthen schema
descriptions and validators using distilled skill content.

Recommendation:

Treat role-specific "skills" for NAT as schema-backed contract sections:

- selector: MDP idea proposal and mutation-surface skill content
- prompt/task-packet agents: TS1 neural implementation guide and workspace
  output contract
- code-review agent: candidate mechanism reviewer content
- analysis agent: evidence curator content

Every added skill-derived instruction should have a matching schema field,
preflight diagnostic, or regression test.

### MEDIUM: The workflow preflight owner map is strong, but it does not yet name a candidate implementation guide/scaffold as a contract surface

Evidence:

- The discovery subsystem owner map names README parsing, config target/count,
  prompt/task-packet expected outputs, OpenCode prompt/workspace outputs, TS2
  pass-through artifacts, final report inputs, and blocked diagnostics
  (`discovery-subsystem.md`, lines 138-153).
- `PLAN.md` Phase 1 calls for a GPU-native candidate template contract and
  explicit prompt/task-packet/harness checks, but this is not yet represented
  as its own artifact surface in the owner map.

Assessment:

If skill content becomes a workspace guide or scaffold, it needs a named owner.
Otherwise the repo will have another prose artifact that can drift from
prompt/task-packet/harness/evaluator behavior.

Recommendation:

If a skill-derived guide/scaffold is added, extend the owner map and
`discover-contract-check` to include:

- guide/scaffold producer
- OpenCode workspace consumer
- prompt/task-packet references
- harness allowlist and hash checks
- static/evaluator validation owner

### LOW: `gate-runtime-calibrator` is a reviewer/calibration skill, not a candidate-generation fix

Evidence:

- `gate-runtime-calibrator` explains CPU diagnostic versus CUDA evidence and
  says not to fail a candidate solely for exceeding the ratio when
  `runtime_sync_policy: cpu_diagnostic`.
- `PLAN.md` explicitly says not to relax `runtime_gpu_hot_path`,
  `max_act_time_ratio`, static scan, runtime guards, import allowlists,
  prompt-token checks, or evaluator rejection categories (`PLAN.md`, lines
  69-80).

Assessment:

This skill is useful when interpreting timing artifacts or deciding whether a
failure is environment-blocked versus source-blocked. It should not be used to
make candidates pass by weakening the gate.

Recommendation:

Use `gate-runtime-calibrator` only for report classification and contract
diagnosis. Do not route candidate implementation or repair agents through it
as a way to change thresholds.

### LOW: No local failed artifacts were available for failure-specific diagnosis

Evidence:

- No `score.json`, `runtime_hot_path_gate.json`, candidate source, prompt, task
  packet, or OpenCode run records were present under `artifacts/discovery` at
  review time.

Assessment:

The findings identify contract and workflow gaps, but they do not classify a
specific failed run as static-sync, runtime-ratio, mechanism drift, or artifact
contract drift.

Recommendation:

For the next failed workflow attempt, preserve the parent workflow journal,
the failing command log, the candidate source, `candidate_metadata.json`,
task packet, prompt, review record, `score.json`, and
`runtime_hot_path_gate.json`. Then run this review again against the concrete
failure artifacts.

## Agent-Specific Recommendation Matrix

| Agent or workflow surface | Should receive a specific skill? | Recommended delivery | Why |
| --- | --- | --- | --- |
| Parent `run-discovery-workflow-and-repair-errors` | No new top-level skills | Keep current workflow skill; improve journaling/preflight only if needed | Parent owns state and sequencing, not root-cause implementation. |
| Repair sub-agent | Yes, as referenced checklists inside `terminal-error-fix` | Add failure-category references to `terminal-error-fix`; do not change the top-level skill boundary | Helps root-cause repair without blurring parent/sub-agent ownership. |
| NAT selector and hypothesis agents | Yes, schema-backed | Strengthen `NatIdeaProposal` and selector schema descriptions/validators | Keeps ideas MDP-grounded and candidate-local. |
| NAT prompt/task-packet agents | Yes, schema-backed | Distill `ts1-neural-candidate-implementer` into prompt/task-packet structured contracts | These agents write the artifacts that OpenCode actually sees. |
| OpenCode candidate implementation agent | Yes, but not via `.cursor/skills` file reads | Workspace-local prompt/task packet/scaffold/guide generated from repo contracts | Direct skill reads violate the OpenCode workspace boundary. |
| Deterministic review/code-review agent | Yes | Encode `candidate-mechanism-reviewer` as review checks and static-scan predicates | Catches runnable wrong mechanisms before evaluator handoff. |
| Evaluator/runtime gate | No LLM skill | Keep deterministic static/runtime gates strict | Evaluator is the acceptance authority and should not depend on agent judgment. |
| Analysis/evidence agent | Yes | Use `discovery-evidence-curator` content in evidence-pack validation and analysis context | Prevents repeated failures from being invisible to future planning. |

## Prioritized Actions

1. Render `runtime_gpu_hot_path` budget details from validated discovery config
   into prompt/task-packet candidate-visible contracts and add regressions.
2. Convert `ts1-neural-candidate-implementer` into a structured
   prompt/task-packet/scaffold contract rather than relying on repo-local skill
   availability.
3. Add producer-side static or cheap pre-handoff validation for module setup in
   `act()`, per-batch/action loops, and non-device-native tensor factories.
4. Extend `terminal-error-fix` to reference `gpu-hot-path-review`,
   `ts1-neural-candidate-implementer`, `candidate-mechanism-reviewer`, and
   `discovery-evidence-curator` based on failure category, while preserving
   `terminal-error-fix` as the only top-level repair skill.
5. Extend `discover-contract-check` owner-map diagnostics if a new
   implementation guide/scaffold artifact is introduced.

## Bottom Line

Specific skills will help agents honor the contracts only when they are
contract-owned and validator-backed. The most useful change is not to let
OpenCode read `.cursor/skills`; it is to promote the relevant skill content
into the artifacts OpenCode already receives, source the hot-path budget from
config, and enforce the same rules before evaluator handoff.
