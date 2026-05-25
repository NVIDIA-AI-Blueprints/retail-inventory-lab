# TS1 Discovery Debug Findings

Date: 2026-05-25

Scope reviewed:

- `artifacts/discovery/ts1_run`
- `README.md` discovery loop
- `docs/agent_governance.md`
- `docs/discovery_operations.md`
- `docs/algorithmic-discovery/discovery-subsystem.md`
- `docs/algorithmic-discovery/inventory-mdp-policy-discovery.md`
- supporting discovery, runner, prompt, static-scan, and evaluator code

## Executive Summary

The current `ts1_run` did not meaningfully search for policies that could beat the configured `(s, S)` baseline. It mostly swept constant raw-action scalars under the smoke-only `action_scale_probe` representation. The best evaluated candidate cost was `17,846,531.76`, while the configured baseline cost was `6,567,312.33`, so the best candidate was about `171.7%` worse than baseline.

This is not evidence that the baseline is hard to beat. It is evidence that the current discovery workflow is not producing or training neural policies.

Resolution update, 2026-05-25:

- `configs/discovery/baseline.yaml` now exposes the TS1 neural search surface:
  `centralized_mlp`, `decentralized_mlp`, `gnn_policy`, and the smoke-only
  `action_scale_probe`. `opencode_candidate` is allowed for direct neural
  candidates while runner-generated constant candidates remain limited to
  `action_scale_probe`.
- Task-packet generation now fails closed when a selected idea declares a known
  policy representation that the active discovery config does not allow. A GNN
  idea can no longer be silently rewritten into an action-scale smoke probe.
- Neural task-packet metadata now preserves raw-action semantics:
  `action_format=raw_representation`, evaluator-owned nonnegativity decoding,
  `uses_observation=true`, representation-specific `feature_contract`, and
  MDP state reads from the selected idea grounding.
- OpenCode output validation now rejects candidate metadata that changes
  task-packet-owned fields such as representation, policy-search
  representation, implementation mechanism, action format, imports, mutation
  scope, device, budgets, task packet ID, idea IDs, selector decision, or
  artifact output directory.
- CPU runtime hot-path ratio excess is now diagnostic evidence only. It is
  recorded in the gate artifact and no longer rejects useful policies unless
  CUDA-visible synchronization evidence exists.
- Trainable/checkpoint ranking is now a first-class workflow:
  `discover-trainable-checkpoint` derives a trainable-only discovery config,
  runs `trainable.ts1_ranking_training` once in single-gate mode, evaluates the
  selected checkpoint, writes a reusable `checkpoint_candidate.py`, and refreshes
  candidate-store, experiment-tree, automated-review, and candidate-evidence
  artifacts for the next planning turn.
- Repo-local specialized skills were added under `.cursor/skills/`:
  `ts1-neural-candidate-implementer`, `candidate-mechanism-reviewer`,
  `discovery-evidence-curator`, `gate-runtime-calibrator`, and
  `trainable-policy-orchestrator`.

## Root Cause Assessment

The original root cause was a contract mismatch across config, workflow, and
agent handoff:

- The governing docs define TS1 discovery as neural representation search over
  `centralized_mlp`, `decentralized_mlp`, and `gnn_policy`, but the executable
  README sequence used `configs/discovery/baseline.yaml`, whose candidate search
  surface was only `action_scale_probe`. This is now fixed for direct
  OpenCode-backed neural candidates.
- The automated repair workflow is designed to make the README command block
  execute successfully. Ranking-quality trainable/checkpoint orchestration is
  now separated into `discover-trainable-checkpoint` so smoke repair runs do not
  accidentally launch multi-hour checkpoint training.
- The planning/task-packet layer silently mapped incompatible ideas back to the
  first allowed representation. That is now a fail-closed config mismatch.
- The candidate implementation prompt and review layer validated interface
  conformance but did not enforce semantic equivalence between the selected
  hypothesis and the executable mechanism. The task-packet template and
  OpenCode output metadata are now compared before acceptance.
- The runtime gate was calibrated against `NoOrderCandidate`, so it filtered out
  real control policies before ranking. CPU ratio excess is now diagnostic
  instead of a hard failure.
- The feedback loop was not closed: candidate evidence was empty when planning happened, and the run lacks the expected summary/analysis artifacts that should steer the next batch away from repeated failed probes.
- The documented experiment-tree practices are not operationalized in the loop. There are no viability, tuning, ablation, replication, or aggregation nodes that would promote promising neural seeds and stop unproductive constant-action sweeps.

These are system-level issues. Better model selection alone will not fix them unless the executable workflow gives agents a neural candidate surface, training evidence path, artifact feedback, and hard semantic checks.

## High Priority Findings

### H1 - The default TS1 discovery config could not generate neural policy candidates

Evidence:

- Before repair, `configs/discovery/baseline.yaml` only enabled
  `policy_search_representations: [action_scale_probe]` and implementation
  mechanisms `builtin_policy` plus `action_scale_probe`.
- The docs say TS1's required policy families are `centralized_mlp`, `decentralized_mlp`, and `gnn_policy`, and that `action_scale_probe` is smoke-only.
- `candidate_store.json` contains 68 records. Aside from built-in seeds, every generated/evaluated candidate is `action_scale_probe`. There are zero evaluated `centralized_mlp`, `decentralized_mlp`, `gnn_policy`, `trainable_module`, or `trained_checkpoint` candidates.
- The runner explicitly refuses to render non-smoke TS1 candidates unless an accepted OpenCode/trained artifact already exists.

Why this hurts performance:

The discovery loop is spending candidate budget on constant raw-action probes, not on neural policies, checkpoint-backed MLPs, graph policies, or residual policies. Those probes cannot use state, topology, demand, lead-time, or inventory-position information, so they should not be expected to beat a configured `(s, S)` controller.

Relevant references:

- `configs/discovery/baseline.yaml:10-22`
- `docs/algorithmic-discovery/discovery-subsystem.md:667-684`
- `src/inventory_lab/discovery/representations.py:27-31`
- `src/inventory_lab/discovery/runner.py:890-1006`

Resolution:

- `configs/discovery/baseline.yaml` now allows
  `centralized_mlp`, `decentralized_mlp`, `gnn_policy`, and
  `action_scale_probe` as policy-search representations.
- `opencode_candidate` is now an allowed implementation mechanism for direct
  neural candidates in the default README workflow config.
- The deterministic runner is still prevented from rendering non-smoke MLP/GNN
  templates. That is intentional: real neural candidates must come from
  accepted OpenCode or trained/checkpoint artifacts.
- `tests/smoke/test_cli.py` asserts that the default discovery config exposes
  the neural search surface while keeping the smoke probe explicit.

Trainable/checkpoint resolution:

The direct OpenCode neural path is now wired into the default search surface.
The trainable/checkpoint path now has a first-class ranking workflow that
produces evaluator-managed checkpoint evidence from
`trainable.ts1_ranking_training`, writes a concrete `checkpoint_candidate.py`
reference, and feeds the scored candidate back into planning memory. Smoke
checkpoint wiring remains non-ranking evidence.

### H2 - The selected GNN idea was reclassified into a smoke-only action probe before implementation

Evidence:

- NAT selected `idea_gnn_policy_ac0663589aff`.
- The task packet metadata template for that idea declares:
  - `family: direct_policy`
  - `representation: action_scale_probe`
  - `policy_search_representation: action_scale_probe`
  - `implementation_mechanism: action_scale_probe`
  - `state_variables.reads: []`
- OpenCode then generated a candidate whose `act()` returns all zeros, while preserving a GNN hypothesis string in metadata.
- The review accepted the candidate because `action_scale_probe` bypasses the neural representation checks.

Why this hurts performance:

The pipeline preserves the natural-language GNN hypothesis but strips the machine-checkable GNN representation. That converts a selected graph-policy idea into a constant action tensor. Future analysis and lineage then misleadingly say the run explored the GNN idea, while the evaluated mechanism was not a GNN and did not use observations.

Relevant artifacts:

- `artifacts/discovery/ts1_run/selector/selector_91ec4530b373.json`
- `artifacts/discovery/ts1_run/task_packets/task_e65662e18bac.json`
- `artifacts/discovery/ts1_run/candidates/task_e65662e18bac/candidate.py`
- `artifacts/discovery/ts1_run/reviews/review_7c9e2968448ef1d8.json`

Relevant source:

- `src/inventory_lab/discovery/prompts.py:369-405`
- `src/inventory_lab/discovery/prompts.py:785-818`
- `src/inventory_lab/discovery/static_scan.py:318-361`
- `src/inventory_lab/discovery/static_scan.py:373-418`

Resolution:

- `src/inventory_lab/discovery/prompts.py` now rejects selected ideas whose
  known representation tag is not present in
  `candidate.policy_search_representations`.
- Neural task packets preserve `policy_search_representation`, require
  `raw_representation`, choose a neural implementation mechanism, set
  `uses_observation=true`, declare evaluator-owned action decoding, and include
  representation-specific feature contracts.
- `src/inventory_lab/discovery/opencode_harness.py` now validates OpenCode
  `candidate_metadata.json` against the task-packet template before static
  scan. Metadata drift is a `semantic_drift` rejection.
- Regression coverage:
  `tests/regression/test_discovery_task_packets.py::test_task_packet_rejects_selected_neural_idea_when_config_only_allows_smoke`,
  `tests/regression/test_discovery_task_packets.py::test_task_packet_preserves_neural_representation_contract`,
  and
  `tests/unit/test_opencode_harness.py::test_opencode_harness_rejects_candidate_metadata_representation_drift`.

### H3 - The runtime hot-path gate rejects real policies by comparing them to a no-op policy

Evidence:

- `builtin:base_stock`, `builtin:dynamic_threshold`, and `builtin:ss_policy` all failed before TS1 ranking.
- Failure reason for all three was `cpu_runtime_budget_exceeded`.
- The ratios were `31.194`, `65.453`, and `41.251`, above the configured `max_act_time_ratio: 25`.
- The gate measures candidate `act()` latency against `NoOrderCandidate`, a zero tensor return, not against the configured `(s, S)` baseline or a realistic neural forward pass.
- The configured `(s, S)` adapter itself failed this gate, so the gate would block policies with any meaningful computation.

Why this hurts performance:

Promising heuristic, residual, or neural policies are more expensive than a no-op. Rejecting them for being more than 25x slower than zero-order action generation prevents evaluation of exactly the policies that could improve control. This is especially harmful because the failure category is `unreproducible_artifact`, which routes triage away from the real issue.

Relevant artifacts:

- `artifacts/discovery/ts1_run/evaluations/cand_0001_base_stock_seed_3f4755fb/score.json`
- `artifacts/discovery/ts1_run/evaluations/cand_0002_dynamic_threshold_seed_dd800db4/score.json`
- `artifacts/discovery/ts1_run/evaluations/cand_0003_ss_policy_adapter_seed_a9197da1/score.json`

Relevant source:

- `configs/discovery/baseline.yaml:175-185`
- `src/inventory_lab/discovery/evaluator.py:1920-1986`

Resolution:

- `src/inventory_lab/discovery/evaluator.py` now separates CPU diagnostic
  timing from CUDA synchronization evidence. A CPU timing ratio above
  `max_act_time_ratio` writes `act_time_ratio_budget_exceeded=true` and an
  explanatory diagnostic note, but does not fail the gate.
- The `hidden_cpu_sync` failure category remains reserved for CUDA-visible
  runtime evidence from `runtime_gpu_hot_path`.
- Timeout and memory limits remain hard gates.
- Regression coverage:
  `tests/regression/test_discovery_evaluator.py::test_runtime_hot_path_cpu_ratio_excess_is_diagnostic_not_rejection`.

Follow-up:

For CUDA-required promotion evidence, calibrate hard thresholds against a
realistic reference such as configured `(s, S)`, a small MLP forward, or a prior
accepted neural candidate. The new `gate-runtime-calibrator` skill records that
procedure.

### H4 - The trainable/checkpoint path is documented but not integrated into the automated discovery loop

Evidence:

- README and `docs/discovery_operations.md` describe trainable/checkpoint search as a separate tier.
- The automated repair workflow in README runs
  `discover-run configs/discovery/baseline.yaml`. After repair this config can
  carry direct OpenCode neural candidates, but it still does not schedule a
  ranking-quality trainable/checkpoint run by itself.
- `trainable.enabled` is true, but the default trainable stage is `trainable_smoke`, with `min_total_steps: 1`, and ranking-quality training requires an explicit `ts1_ranking_training` stage.
- There is no evaluated checkpoint-backed candidate in `ts1_run`.

Why this hurts performance:

The repo already has an MLP/PPO path designed to beat the simplified `(s, S)` baseline, but the main discovery loop is not scheduling it. Even if a neural candidate were produced, omitting `training_evidence_tier: ts1_ranking_training` would default it to smoke evidence, not a ranking-quality training run.

Relevant references:

- `README.md:312-317`
- `README.md:383-388`
- `docs/discovery_operations.md:248-267`
- `configs/discovery/baseline.yaml:120-141`
- `src/inventory_lab/discovery/evaluator.py` trainable candidate path

Resolution:

- Added `inventory-lab discover-trainable-checkpoint`.
- The workflow derives a trainable-only discovery config from the source
  discovery config instead of weakening the default `direct_policy` evaluator
  contract.
- It generates a centralized-MLP `trainable_policy` candidate with
  `training_evidence_tier: ts1_ranking_training`, uses the existing evaluator
  trainable path so training runs under the evaluator-managed candidate artifact
  directory, and pins `gate_execution_mode=single_gate` so cascade evaluation
  does not retrain the same candidate once per gate.
- It writes `trainable_checkpoints/<candidate_id>/workflow.json`, a reusable
  `checkpoint_candidate.py`, `candidate_store.json`, `experiment_tree.json`,
  `automated_review.json`, and
  `candidate_evidence/candidate_evidence_pack.json`.
- `CandidateEvidenceMemory` now skips directory-valued artifact refs such as
  `checkpoint_dir` and relies on hash-addressed files such as `checkpoint_path`,
  `training_stage.json`, `training_curve.json`, score, and candidate record.
- Regression coverage:
  `tests/regression/test_discovery_trainable.py::test_trainable_checkpoint_workflow_records_ranking_stage_evidence`.

### H5 - The automated README repair workflow can succeed without exercising performance discovery

Evidence:

- The authoritative README repair sequence runs smoke checks, baseline evidence, NAT suggest/plan/implement, `discover-run`, analysis, a `builtin:no_order` TS2 stress check, and promotion-package plumbing.
- The README now separates smoke repair from the expensive
  `discover-trainable-checkpoint` ranking workflow; earlier docs left
  trainable/checkpoint search operator-specific.
- Before repair, the workflow skill had a centralized-MLP-first idea-selection
  rule, but it could not overcome a config that only allowed
  `action_scale_probe` or a task-packet builder that downgraded neural ideas.
  The config and task-packet downgrade are now fixed for direct OpenCode neural
  candidates.
- The sequence's success criterion is command completion, not "at least one
  neural candidate evaluated against TS1 and compared to `(s, S)`."

Why this hurts performance:

The repair loop can converge to a green operational run that still never evaluates the policy families expected to beat the baseline. That creates false confidence: the workflow is healthy as a CLI integration test, but it is not a reliable algorithm-discovery harness.

Relevant references:

- `README.md:312-326`
- `README.md:524-541`
- `.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md:252-299`
- `docs/discovery_operations.md:22-36`

Status:

Partially resolved. Representation preservation is now enforced, but workflow
success criteria still need to be split explicitly:

- Keep the current README sequence as a smoke and integration repair sequence.
- Add a separate `ts1_neural_discovery` sequence whose pass criteria include at
  least one `centralized_mlp`, `decentralized_mlp`, or `gnn_policy` candidate
  reaching `ts1_search_ranking`.
- Make that sequence fail if no OpenCode-backed, checkpoint-backed, or
  trainable neural candidate is produced, even when every command exits zero.
- Add a workflow-level assertion that selected neural ideas preserve their
  representation through task packet, OpenCode output, review, candidate
  record, and evaluator handoff.

## Medium Priority Findings

### M1 - Candidate evidence was empty when planning selected the GNN idea

Evidence:

- `context/context_pack.json` reports `candidate_evidence.included_count: 0`.
- `candidate_evidence/candidate_evidence_sources.json` says `candidate_store_exists: false`.
- The resulting task packet had no prior candidate outcomes, near misses, or failures to guide implementation.

Why this hurts performance:

The AlphaEvolve-style loop depends on evaluated candidates feeding future prompts. In this run, the candidate evidence pack was created before the search controller had useful evaluated candidates, and it was not refreshed after the runner produced 60+ action probes. NAT had no metric evidence that constant probes were far worse than `(s, S)`.

Relevant artifacts:

- `artifacts/discovery/ts1_run/context/context_pack.json`
- `artifacts/discovery/ts1_run/candidate_evidence/candidate_evidence_pack.json`
- `artifacts/discovery/ts1_run/candidate_evidence/candidate_evidence_sources.json`

Relevant source:

- `src/inventory_lab/discovery/planning.py:88-99`
- `src/inventory_lab/discovery/planning.py:201-225`

Recommended fix:

Refresh candidate evidence after every discovery-run batch or before each NAT planning interval. If `--resume` is running with an existing `candidate_store.json`, the context pack should include elites, near misses, failures, and diverse alternatives from that store.

### M2 - The OpenCode prompt over-constrained raw-representation candidates to nonnegative outputs

Evidence:

- The prompt tells OpenCode the returned tensor must be "nonnegative finite" even when `action_format` is `raw_representation`.
- `raw_representation` candidates are supposed to emit logits/raw values that the evaluator decodes with the configured nonnegativity transform.
- The OpenCode session first produced an observation-dependent centered raw action and then patched it to all zeros to satisfy the nonnegative reading.

Why this hurts performance:

For neural/raw-action candidates, requiring pre-decoder nonnegative outputs collapses useful logits and makes a zero tensor look safer than a state-dependent controller. It also conflicts with the evaluator-owned decoder contract.

Relevant references:

- `src/inventory_lab/discovery/prompts.py:343-356`
- `src/inventory_lab/discovery/representations.py:34-66`
- `artifacts/discovery/ts1_run/opencode/task_e65662e18bac/run/opencode_session.jsonl`

Resolution:

- `candidate_api_contract()` now distinguishes `simulator_action` from
  `raw_representation`. Raw representation outputs are finite raw
  logits/features and may be negative before evaluator-owned decoding.
- Prompt artifacts now tell OpenCode to read `task_packet.json` and
  `candidate_metadata_template.json` as source-of-truth artifacts before
  writing candidate outputs.
- The OpenCode prompt contract validator requires task-packet/template
  references, the exact `act(observation, context)` API, and hot-path
  constraints before launching OpenCode.

### M3 - Current TS1 readiness remains interface-only, so representation ranking claims are blocked

Evidence:

- `baseline/baseline_evidence_pack.json` says `representation_ranking_claim_allowed: false`.
- `ts1_readiness` reports baseline calibration and observation feature readiness as false.
- The docs explicitly say neural/trainable promotion remains blocked while the checklist is interface-only.

Why this hurts performance:

Even after enabling neural candidates, the workflow cannot make representation-ranking or promotion claims until the readiness limitations are accepted or resolved. This does not prevent local experimentation, but it does prevent treating a neural win as a clean discovery result.

Relevant references:

- `docs/algorithmic-discovery/discovery-subsystem.md:691-719`
- `artifacts/discovery/ts1_run/baseline/baseline_evidence_pack.json`

Recommended fix:

Resolve or explicitly waive the two readiness blockers:

- Recalibrate or document acceptance of warehouse/DC `(s, S)` parameters.
- Decide whether the aggregated pipeline observation is sufficient for TS1 ranking, or expose lead-time bucket and inbound-edge information to candidate-visible observations.

### M4 - The run appears incomplete and lacks runner summary artifacts

Evidence:

- `candidate_store.json` has 64 passed candidates, 3 failed candidates, and one generated but unevaluated `cand_0067`.
- The README expects `discover-run` to write `run_summary.json`, `throughput_summary.json`, and `search_controller.json`, but none are present in `artifacts/discovery/ts1_run`.
- There is no `analysis/`, `analysis_evidence/`, or solution-memory artifact under the run.

Why this hurts performance:

Without summary and analysis artifacts, the loop cannot reliably learn from stop conditions, no-improvement streaks, throughput, or failure modes. It also makes it harder for NAT and operators to route the next candidate toward neural/checkpoint search instead of more action-scale probes.

Recommended fix:

Ensure interrupted or budget-limited runs persist controller summaries incrementally. Treat missing run-summary artifacts as an operational warning before continuing `--resume`.

### M5 - Agent roles were defined, but the workflow lacked specialized operational skills for neural policy discovery

Evidence:

- `docs/agent_roles_and_routing.md` defines broad roles such as Candidate Surface Curator, Evaluator/Gate Designer, Discovery Runner Coordinator, Experiment Tree Analyst, and Throughput Analyst.
- Before repair, the repo had useful operational skills for workflow repair,
  terminal errors, validation, and GPU hot-path review, but no repo-local skill
  for implementing TS1 neural candidates, reviewing candidate-mechanism
  equivalence, curating candidate evidence after a discovery batch, or
  calibrating runtime diagnostics.
- The observed GNN-to-zero-action candidate is exactly the kind of failure a representation-specific implementer/reviewer skill should catch before evaluation.

Why this hurts performance:

General coding agents are likely to satisfy the visible Python/API contract instead of the inventory-control and representation contract. Neural policy discovery needs specialized procedural memory: observation features, raw-action decoding, graph/topology features, checkpoint handoff, training budgets, and artifact feedback rules.

Resolution:

Added repo-local skills:

- `ts1-neural-candidate-implementer`: representation-specific templates for centralized MLP, decentralized MLP, and GNN policies; raw-logit output rules; `uses_observation`; `action_decoder`; and `feature_contract` metadata.
- `candidate-mechanism-reviewer`: rejects semantic mismatches such as "GNN hypothesis, action_scale_probe metadata, zero tensor code."
- `discovery-evidence-curator`: refreshes candidate evidence with elites, near misses, failures, KPI decomposition, and diversity summaries after each batch.
- `gate-runtime-calibrator`: reviews hot-path thresholds against realistic policies and separates hidden synchronization from acceptable algorithmic latency.
- `trainable-policy-orchestrator`: runs
  `discover-trainable-checkpoint`, verifies `trainable.ts1_ranking_training`
  artifacts, and ensures checkpoint hashes and candidate evidence are present
  before the next planning step.

Still useful follow-up skills:

- `inventory-mdp-policy-designer`: translates ideas into state variables,
  decision variables, exogenous information, action mapping, objective/KPI
  hypothesis, and allowed mutation scope.

### M6 - The search loop is missing staged experiment-tree pressure toward viable neural algorithms

Evidence:

- `docs/algorithmic-discovery/ai-research-automation.md` recommends viability, tuning, main execution, ablation, replication, and aggregation nodes.
- `docs/algorithmic-discovery/barbarians-gate.md` recommends localized mutation, clean baselines, prompt hints after repeated failures, model ensembles, and diversity-preserving selection.
- `ts1_run` contains repeated `action_scale_probe` evaluations but no visible experiment tree that branches into neural training, hyperparameter tuning, ablation, or replication after failure.

Why this hurts performance:

Open-ended agentic search needs pressure toward mechanisms that can plausibly improve control. Without staged nodes, the loop spends budget on near-duplicate cheap candidates and does not allocate GPU budget to training, checkpoint selection, residual policies, or graph/decentralized alternatives.

Recommended fix:

Introduce explicit experiment nodes for:

- Viability: short TS1 training smoke for a centralized MLP and a residual `(s, S)` policy.
- Tuning: learning rate, rollout length, reward normalization, action decoder, and safety-stock/residual scales.
- Main execution: full `ts1_ranking_training` and `ts1_search_ranking`.
- Ablation: remove topology features, demand features, lead-time/pipeline features, or residual baseline terms.
- Replication/aggregation: multiple search seeds and validation seeds before any promotion claim.

## Specialized Agent Skills

Specialized skills improve generation quality and training reliability only
when they are bound to artifacts and fail-closed checks. The following
repo-local skills now exist under `.cursor/skills/`:

1. `ts1-neural-candidate-implementer`
   - Inputs: task packet, config, baseline pack, candidate API contract.
   - Output: candidate code and metadata that preserve `centralized_mlp`, `decentralized_mlp`, or `gnn_policy` through source and metadata.
   - Required checks: uses observation, emits finite raw representation when configured, declares action decoder and feature contract, avoids CPU sync and simulator semantic changes.

2. `candidate-mechanism-reviewer`
   - Inputs: idea record, selector decision, task packet, candidate code, metadata, review output.
   - Output: pass/fail plus findings on semantic equivalence.
   - Required checks: hypothesis tag matches implementation mechanism, code structure matches representation, no constant/zero policy unless intentionally tagged smoke, raw/simulator action semantics are correct.

3. `discovery-evidence-curator`
   - Inputs: candidate store, score files, reviews, gate artifacts, analysis, solution memory.
   - Output: refreshed candidate evidence pack and prompt context.
   - Required checks: includes elites, near misses, interesting failures, duplicate/constant-policy counts, omitted-count summaries, and redaction audit.

4. `gate-runtime-calibrator`
   - Inputs: runtime hot-path artifacts, gate config, candidate policy classes.
   - Output: calibrated thresholds and failure-class recommendations.
   - Required checks: compare against realistic baseline/MLP latency, detect hidden CPU sync separately, avoid rejecting useful policies solely for being slower than no-op.

5. `trainable-policy-orchestrator`
   - Inputs: discovery config, run directory, training experiment config, and trainable stage.
   - Output: workflow record, checkpoint-backed candidate reference, score, candidate record, and refreshed candidate evidence.
   - Required checks: `training_evidence_tier=ts1_ranking_training`, ranking eligibility, checkpoint/training config hashes, single-gate training to avoid cascade retraining, and no hidden promotion evidence.

Still recommended follow-up skills:

- `experiment-tree-planner`: inputs evidence pack, budget, candidate families,
  and stop conditions; outputs viability/tuning/main/ablation/replication plan
  nodes with explicit next action.

## Agentic Discovery Best Practices

- Keep smoke and neural evidence boundaries explicit. The default
  `baseline.yaml` now exposes direct OpenCode neural representations while
  keeping runner-generated smoke candidates labeled `action_scale_probe`;
  trainable/checkpoint ranking uses the first-class
  `discover-trainable-checkpoint` tier.
- Start neural search from strong seeds: a checkpoint-backed centralized MLP, a learned residual on top of `(s, S)`, and a graph/decentralized template that uses demand, inventory, pipeline, lead-time, and topology features.
- Treat constant, zero, and observation-independent policies as smoke candidates unless their metadata says they are deliberate ablations.
- Add typed assertions that representation is preserved from idea -> selector -> task packet -> prompt -> candidate metadata -> static scan -> candidate record -> score.
- Use common random numbers for candidate-vs-baseline search comparisons, but reserve separate validation and held-out seeds for claims.
- Use a cascade: cheap static/interface checks, tiny rollout, short training viability, TS1 ranking training, TS1 validation, TS2 stress, then held-out promotion.
- Preserve diversity in the selector. Keep separate slots for residual inventory policies, centralized MLPs, decentralized/local policies, graph policies, and training-recipe mutations.
- Feed artifacts back after every batch. Candidate evidence should include not just winners, but also repeated failure modes and near misses.
- Penalize evaluator loopholes and semantic drift as hard failures. Do not let agents change simulator semantics, cost accounting, feasibility projection, seed policy, or baseline definitions to improve scores.
- Calibrate gates against realistic algorithms, not no-op actions. Runtime gates should protect evaluator validity without suppressing all meaningful computation.
- Require ablations before believing a mechanism. For example, if a GNN wins, evaluate without graph edges/messages and without lead-time/pipeline features.
- Keep human review for promotion. Agents can draft candidate explanations and failure triage, but simulator evidence and human review remain the authority.

## Suggested Next Sequence

1. Run the README workflow from a fresh run directory and select a
   `centralized_mlp`, `decentralized_mlp`, or `gnn_policy` idea; task-packet
   generation should preserve that representation or fail with a config
   mismatch.
2. Use `ts1-neural-candidate-implementer` for OpenCode/human implementation and
   `candidate-mechanism-reviewer` before evaluation.
3. Evaluate at least one direct OpenCode neural candidate through
   `ts1_search_ranking`.
4. Refresh candidate evidence with `discovery-evidence-curator` before the next
   NAT planning turn.
5. Run `discover-trainable-checkpoint` for
   `trainable.ts1_ranking_training`.
6. Run one checkpoint-backed centralized MLP and one residual `(s, S)` neural
   policy through `ts1_search_ranking`.
