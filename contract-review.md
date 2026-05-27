# Contract Review

## Summary

Overall strictness grade: **9/10**.

Overall necessity assessment: **high, about 8.5/10**. The discovery contracts are intentionally fail-closed. They are strict enough that a command can exit zero and the workflow can still be blocked if artifact evidence, candidate counts, TS2 status, citations, hashes, or redaction checks are incomplete. That strictness is mostly justified because this repo lets agents generate candidate code and orchestration artifacts around a simulator-owned business objective. Without hard boundaries, the loop could "win" by changing simulator semantics, leaking hidden seeds, counting placeholders, or exploiting evaluator/accounting gaps.

The main issue is not that the contracts are unnecessary. The main issue is that ownership is spread across docs, skills, config validators, prompt/task-packet builders, OpenCode manifests, harness checks, evaluator records, runner resolvers, selector logic, and final-report schemas. Small producer/consumer drift can therefore fail repeatedly until every boundary is repaired together.

## Grading Scale

- `1-3`: advisory wording, few validators, easy to bypass.
- `4-6`: some typed schemas and checks, but many soft paths.
- `7-8`: fail-closed in key paths, with some compatibility escape hatches.
- `9-10`: hard schemas, exact artifact/field/path/hash parity, strict redaction, and success blocked by missing evidence.

## Contract Findings

### 1. Governance and Simulator Boundary

Strictness: **10/10**.

Necessity: **10/10**.

Evidence:

- Governance says wrappers, trainers, policies, discovery runners, dashboards, and agents consume simulator outputs and must not define transition, feasibility, cost, reward, or KPI semantics (`docs/agent_governance.md:40`).
- Candidate-facing changes require explicit MDP mapping and must stop if unclear (`docs/agent_governance.md:44`).
- Cross-artifact contract drift must be fixed at the owning contract and all producer/consumer boundaries; widening allowlists or patching generated artifacts is forbidden (`docs/agent_governance.md:68`).
- Discovery hard rejection gates include semantic drift, invariant failures, hidden CPU sync, unreproducible artifacts, timeouts, and memory-budget failures (`docs/agent_governance.md:152`).
- Simulator invariants remain canonical: GPU state, per-edge per-SKU actions, 10-step transition order, 5 cost components, and inventory nonnegativity (`docs/agent_governance.md:199`).

Assessment:

This is the most necessary strictness in the repo. The simulator is the source of truth for research claims. Relaxing these rules would make discovery results scientifically ambiguous.

### 2. README and Repair-Skill Workflow Outcome

Strictness: **9/10**.

Necessity: **8/10**.

Evidence:

- README defines the end-to-end workflow as 10 completed TS1 NN candidates, TS2 pass-through or typed exclusions for every TS1-passing NN candidate, and a final artifact-backed findings report (`README.md:338`).
- `--max-candidates 10` is explicitly not proof of completion; the count must be artifact-resolved by lineage, mechanism, training evidence, evaluator score, and baseline/trivial comparisons (`README.md:395`).
- Final report absence is a blocked artifact contract, not success (`README.md:427`).
- The repair skill repeats this: success is not "all README commands exited zero"; command-green is only an execution prerequisite (`.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md:42`).
- The skill stops as `blocked_artifact_contract` if the 10-NN count, TS2 resolver, or final-report command/schema is missing or malformed (`.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md:65`).
- The skill parses every executable README statement and rejects unapproved shell constructs so each step has a single failure envelope (`.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md:271`).

Assessment:

This is necessary for unattended repair because it prevents false success from stdout or partial command completion. It is also operationally brittle: README formatting and parser expectations become part of the executable contract.

### 3. Discovery Config and Gate Schema

Strictness: **9/10**.

Necessity: **9/10**.

Evidence:

- Candidate config is `extra="forbid"` and validates non-empty lists, explicit representations, action shape, imports, implementation mechanisms, and action formats (`src/inventory_lab/config/discovery.py:215`).
- Forbidden candidate imports include network/process surfaces such as `socket`, `subprocess`, `requests`, `urllib`, and `multiprocessing` (`src/inventory_lab/config/discovery.py:265`).
- Neural representations require neural implementation mechanisms and `raw_representation` so evaluator-owned decoding is explicit (`src/inventory_lab/config/discovery.py:285`).
- Seed bundle validation enforces non-empty unique seeds and promotion seeds cannot be candidate-visible (`src/inventory_lab/config/discovery.py:340`).
- Gate budgets require exactly one of literal `device` or `device_source` (`src/inventory_lab/config/discovery.py:447`).
- Automation promotion permissions fail closed if any hidden-promotion authority is enabled (`src/inventory_lab/config/discovery.py:812`).
- The workflow target is literally `target_nn_candidates: Literal[10]` (`src/inventory_lab/config/discovery.py:825`).
- Cross-field validation enforces artifact roots under `artifacts/discovery`, concrete action dimensions, gate seed splits, TS2 target scenario, baseline evidence role, and non-overlapping scoring metric direction (`src/inventory_lab/config/discovery.py:1019`).
- The baseline config declares TS1 neural representations, OpenCode/trainable/checkpoint mechanisms, raw action format, action shape `(B, 375)`, and target 10 NN candidates (`configs/discovery/baseline.yaml:10`, `configs/discovery/baseline.yaml:168`).

Assessment:

These checks are necessary because config defines reproducible runs and prevents hidden semantic overrides. The hardcoded `Literal[10]` is appropriate for the current bounded study, but it is intentionally not a general discovery-count setting.

### 4. Prompt and Task-Packet Contract

Strictness: **10/10**.

Necessity: **9/10**.

Evidence:

- Task packets are explicitly candidate-local orchestration artifacts and do not define simulator, evaluator, rollout, reward, cost, KPI, graph, demand, lead-time, or ranking semantics (`src/inventory_lab/discovery/task_packets.py:1`).
- Prompt artifacts include schema version, allowed imports, mutation surface, API contract, governance constraints, evaluation plan, context-pack refs, and input artifact hashes (`src/inventory_lab/discovery/prompts.py:68`).
- Rendered prompts require `CandidatePolicy`, `act(observation, context)`, output paths, metadata preservation, no CPU sync, no filesystem/network/subprocess/agent calls in `act`, and no hidden seed access (`src/inventory_lab/discovery/prompts.py:244`).
- Candidate API contract requires finite tensors with configured action shape, evaluator-owned decoding for raw representations, expected device, and no tensor-to-Python conversions or per-env loops (`src/inventory_lab/discovery/prompts.py:368`).
- Governance constraints forbid simulator transition, feasibility, reward, cost, KPI, demand, lead-time, graph, rollout, and evaluator-scoring mutation surfaces (`src/inventory_lab/discovery/prompts.py:454`).
- Task-packet boundary validation rejects config or ideas that include simulator-semantic mutation surfaces (`src/inventory_lab/discovery/task_packets.py:269`).
- Task packets validate context-pack hash/redaction and selected idea presence before writing handoff artifacts (`src/inventory_lab/discovery/task_packets.py:328`).
- Regression tests assert reproducible task packets, exact output paths, required metadata fields, prompt content, no hidden seed text, neural representation preservation, context-pack hash citation, hidden-seed rejection, and simulator-semantic mutation rejection (`tests/regression/test_discovery_task_packets.py:35`, `tests/regression/test_discovery_task_packets.py:135`, `tests/regression/test_discovery_task_packets.py:174`, `tests/regression/test_discovery_task_packets.py:247`, `tests/regression/test_discovery_task_packets.py:269`).

Assessment:

This strictness is necessary because prompts are candidate-visible and can otherwise become an unowned contract surface. The likely recurring failure mode is small drift between prompt wording, task-packet `expected_outputs`, metadata templates, and harness validators.

### 5. OpenCode Harness and Workspace Boundary

Strictness: **10/10**.

Necessity: **9/10**.

Evidence:

- OpenCode contract defines required prompt tokens, required workspace outputs, allowed output paths, accepted artifact output directories, and required metadata fields (`src/inventory_lab/discovery/opencode_contract.py:17`, `src/inventory_lab/discovery/opencode_contract.py:135`, `src/inventory_lab/discovery/opencode_contract.py:155`).
- The harness validates runtime config, manifest/task-packet parity, prompt text, source-tree unchanged status, workspace boundary, candidate outputs, redaction, output hashes, copied artifacts, and run records (`src/inventory_lab/discovery/opencode_harness.py:280`).
- Prompt text missing required contract tokens is rejected before OpenCode launch (`src/inventory_lab/discovery/opencode_harness.py:563`).
- Runtime config rejects unsupported profiles, missing `--pure`, duplicate/malformed/dangerous flags, and non-positive output limits (`src/inventory_lab/discovery/opencode_harness.py:575`).
- Manifest/task-packet validation checks `task_packet_id`, `prompt_hash`, context-pack hash citation, budget reports, contract hashes, output path parity, and workspace path `<run_dir>/opencode/<task_packet_id>` (`src/inventory_lab/discovery/opencode_harness.py:633`).
- Workspace boundary rejects non-allowlisted files and modified immutable inputs (`src/inventory_lab/discovery/opencode_harness.py:1147`).
- Candidate metadata cannot drift from task-packet-owned representation, mechanism, lineage, imports, mutation scope, device, budgets, or artifact output dir (`src/inventory_lab/discovery/opencode_harness.py:1253`).
- Regression tests cover prelaunch prompt rejection, unsafe prompt rejection, representation drift, hidden seed and credential redaction, manifest/output mismatch, nonallowlisted files, source-tree side effects, command-template mismatch, unsafe flags, and OpenCode config modification (`tests/unit/test_opencode_harness.py:342`, `tests/unit/test_opencode_harness.py:501`, `tests/unit/test_opencode_harness.py:681`, `tests/unit/test_opencode_harness.py:730`, `tests/unit/test_opencode_harness.py:808`).

Assessment:

This is heavy but warranted. OpenCode is an external code-generating process, so exact allowlists, hashes, redaction, and source-tree checks prevent the agent from modifying repo code, exposing credentials, or creating artifacts outside the evaluator-owned handoff.

### 6. Evaluator, Candidate Records, and Baseline Comparisons

Strictness: **9/10**.

Necessity: **10/10**.

Evidence:

- Evaluator resolves config, seed bundle, experiment config, device, graph, baseline policy, candidate context, candidate metadata, review provenance, hidden-seed checks, trainable materialization, and interface smoke before rollout (`src/inventory_lab/discovery/evaluator.py:189`, `src/inventory_lab/discovery/evaluator.py:258`).
- Successful rollout scores include configured baseline and trivial-policy comparisons before writing `DiscoveryScore` (`src/inventory_lab/discovery/evaluator.py:404`).
- `DiscoveryScore` is a typed, extra-forbid score JSON with status, primary metric, metrics, baseline comparisons, seed split, scenario, failure category, runtime, memory, gates, hardware, and artifacts (`src/inventory_lab/discovery/models.py:282`).
- Candidate metadata rejects any non-empty MDP changes as modeling proposals rather than evaluator candidates (`src/inventory_lab/discovery/models.py:394`).

Assessment:

This strictness is essential. It prevents discovery from producing wins by bypassing the baseline, hiding failures, changing MDP semantics, or losing reproducibility metadata.

### 7. Ten-NN Artifact Count Resolver

Strictness: **10/10**.

Necessity: **8/10**.

Evidence:

- `NNStudyProgress` persists target count, completed count, attempted failed count, remaining count, completed node IDs, failed node IDs, non-counting node IDs, and per-candidate evidence (`src/inventory_lab/discovery/runner.py:426`).
- Search stops when artifact-resolved target NN candidates are satisfied, not when budget alone is consumed (`src/inventory_lab/discovery/runner.py:493`).
- Counted candidates must be passed, real NN handoff sources, neural policy-search representations, neural mechanisms, metadata-matched, terminal TS1 ranking scores, configured and trivial baseline comparisons, complete training artifacts, and accepted OpenCode provenance when applicable (`src/inventory_lab/discovery/runner.py:3601`, `src/inventory_lab/discovery/runner.py:3704`).
- Non-counting reasons explicitly identify smoke/builtin/template candidates, non-neural handoffs, missing baselines, missing training artifacts, missing OpenCode provenance, and other contract misses (`src/inventory_lab/discovery/runner.py:3921`).
- Regression coverage asserts smoke, built-in, and failed training attempts do not count toward the 10 completed NN target (`tests/regression/test_discovery_runner.py:1266`).

Assessment:

This is strict enough to explain many "contract" failures: a candidate that looks useful can be excluded for missing training evidence, missing trivial baseline comparison, nonterminal TS1 score, or missing implementation provenance. The strictness is necessary for the specific 10-NN study, but it is less generally necessary than the simulator and redaction contracts.

### 8. TS2 Pass-Through Resolver

Strictness: **9/10**.

Necessity: **9/10**.

Evidence:

- TS2 resolver is artifact-bound: candidate-store entries provide the candidate set, while score and candidate-record artifacts prove TS1 NN eligibility. Candidates missing enough evidence become typed exclusions rather than being silently dropped (`src/inventory_lab/discovery/selector.py:534`).
- TS2 candidate resolution validates score artifact, candidate record artifact, passing TS1 status, terminal TS1 ranking gate, trivial and configured baseline comparisons, metadata parity, neural representation/mechanism, OpenCode provenance, and artifact-backed candidate refs (`src/inventory_lab/discovery/selector.py:846`, `src/inventory_lab/discovery/selector.py:1064`).
- `run_ts2_pass_through` evaluates every artifact-resolved TS1-passing NN candidate with `ts2_scaled_stress` single-gate behavior or records exclusions, writes per-candidate results, aggregate manifest, redaction audit, experiment tree, automated review, and run summary (`src/inventory_lab/discovery/runner.py:1681`).
- Typed models require exclusions to include exclusion reasons and evaluated TS2 results to include score paths (`src/inventory_lab/discovery/models.py:509`, `src/inventory_lab/discovery/models.py:560`).
- Regression tests assert selected candidates call the evaluator with `ts2_scaled_stress`, produce TS2 result artifacts, update experiment tree/run summary, and record typed exclusions without evaluator calls when the TS2 gate is missing (`tests/regression/test_discovery_runner.py:1535`).

Assessment:

This is necessary because TS2 is a scaled stress gate and the one-candidate selector is not enough. Typed exclusions are the right compromise: fail closed on missing evidence without pretending every TS1 candidate was evaluated.

### 9. Final Findings Report and Redaction Contract

Strictness: **10/10**.

Necessity: **9/10**.

Evidence:

- Final report generation is a reader over persisted artifacts. It does not run evaluators, select candidates, invoke NAT, or change simulator semantics. Missing evidence becomes a typed blocked classification (`src/inventory_lab/discovery/analysis.py:258`).
- It loads candidate store, NN progress, TS2 manifest, candidate inputs, analysis/solution refs, promotion status, source refs, and redaction audit before classification (`src/inventory_lab/discovery/analysis.py:296`).
- Missing TS2 pass-through manifest for TS1 passers is an artifact-contract blocker (`src/inventory_lab/discovery/analysis.py:323`).
- Redaction audit failure creates a blocked artifact contract (`src/inventory_lab/discovery/analysis.py:361`).
- Report payload is redacted, hash-addressed, Pydantic-validated, and then checked again for hidden details and credentials before JSON/Markdown are written (`src/inventory_lab/discovery/analysis.py:398`).
- Classification logic returns blocked environment, blocked artifact contract, completed no TS1 passers, completed no TS2 passers, winner found, or completed no winner (`src/inventory_lab/discovery/analysis.py:842`).
- Study contract explicitly records target 10, TS2 pass-through requirement, baseline outperformance reported-not-required, and no simulator semantic change (`src/inventory_lab/discovery/analysis.py:914`).
- Final report schemas require SHA citations, artifact paths, baseline comparison source paths, candidate finding artifact refs, promotion package citations when attempted, and redaction status matching flags (`src/inventory_lab/discovery/models.py:619`, `src/inventory_lab/discovery/models.py:643`, `src/inventory_lab/discovery/models.py:668`, `src/inventory_lab/discovery/models.py:732`, `src/inventory_lab/discovery/models.py:758`).
- Regression tests cover completed no winner, external source ref fail-closed behavior, completed no TS2 passers, completed no TS1 passers, and blocked artifact contracts (`tests/regression/test_discovery_analysis.py:467`).

Assessment:

This is necessary because final report is the durable research artifact. The report can classify negative outcomes without invoking repair, which is a useful relief valve, but it still blocks on missing citations, hashes, TS2 status, or redaction.

### 10. Long-Running Repair Loop, Clean Restart, and Git Provenance

Strictness: **8/10**.

Necessity: **7/10**.

Evidence:

- The parent repair skill must create a durable journal outside the wiped run directory and persist command events, counts, TS2 status, final report location, classification, failures, repair reports, and parent gates (`.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md:109`).
- It must not paste full logs, NAT traces, or repair transcripts into context, and it must avoid `tee`, pipes, `&&`, or shell groups for logging because those change the failure envelope (`.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md:154`).
- It stops on dirty worktree unless the user approves protected initial dirty files (`.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md:215`).
- Every attempt wipes the resolved run directory, with path guards against deleting outside `artifacts/discovery` or the repair journal (`.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md:407`).
- Optional promotion selector failures can be skipped only after TS2 pass-through and only when final report generation can classify the run; redaction, malformed artifacts, final-report failure, and environment defects remain real failures (`.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md:484`).
- Parent review gate rejects repairs that widen permissions, relax downstream guards, rewrite stale artifacts, or change prompt wording without schema/harness validation (`.cursor/skills/run-discovery-workflow-and-repair-errors/SKILL.md:625`).

Assessment:

This is useful for unattended runs, but it is operationally expensive. Clean restart after every repair is valuable because stale artifacts can poison the loop, but it magnifies the cost of every contract mismatch. For developer triage, a separate contract-diagnostic command would reduce pain without weakening production contracts.

## Likely Sources of Repeated Contract Failures

1. **Producer/consumer drift across many owners.** A path or field often appears in README, skill logic, prompt text, task packet JSON, OpenCode manifest, harness validators, candidate metadata, selector logic, and tests. Governance explicitly forbids fixing only the downstream validator.

2. **Exact output-path and metadata parity.** OpenCode candidates must write workspace-root `candidate.py` and `candidate_metadata.json`; the harness copies accepted outputs later. Writing nested `candidates/<task>/candidate.py` from inside OpenCode is rejected.

3. **Prompt token checks are intentionally literal.** The harness rejects prompts before launch if required tokens or forbidden-construct warnings are missing. Semantically equivalent prose can still fail if it does not satisfy the token/pattern contract.

4. **Representation drift is fatal.** If a selected idea is `centralized_mlp`, `decentralized_mlp`, or `gnn_policy`, metadata and implementation must remain neural and torch module backed. Constant templates, smoke probes, or action-scale probes cannot be relabeled as NN candidates.

5. **The 10-candidate target is artifact-counted, not command-counted.** `discover-run --max-candidates 10` can complete without satisfying the study target if candidates lack terminal TS1 ranking evidence, training artifacts, configured and trivial baseline comparisons, or accepted OpenCode provenance.

6. **TS2 is a batch pass-through contract.** Selecting one finalist does not satisfy TS2. Every TS1-passing NN candidate needs TS2 evidence or a typed exclusion.

7. **Final report success is stricter than command success.** The report needs citations, hashes, baseline/trivial comparisons, TS1/TS2 statuses, redaction checks, hardware/runtime evidence, and a classification. Missing evidence becomes `blocked_artifact_contract`.

8. **Environment failures are expected but must be named.** GPU visibility, `inf_key`, NAT, OpenCode, and runtime budget are external contracts. The correct result is `blocked_environment`, not fallback artifacts.

## Necessity Assessment

Essential and should stay strict:

- Simulator source-of-truth and MDP-change rejection.
- Seed split and hidden-promotion redaction.
- Evaluator-owned score, baseline, trivial-policy, KPI, and final-ranking evidence.
- Candidate sandbox, import, side-effect, and output allowlists.
- Artifact citations and hashes in the final report.
- TS2 pass-through or typed exclusion for TS1-passing NN candidates.

Strict but partly convenience/operation driven:

- README-as-executable-source and shell parser exactness.
- Full clean restart after every repair.
- Literal prompt-token matching.
- Hardcoded `target_nn_candidates: Literal[10]`.
- Optional promotion-path selection inside the same runnable sequence.

These should not be weakened by relaxing validators. The better fix is to reduce drift and improve diagnostics.

## Recommendations

1. Add a lightweight `discover-contract-check` or similar preflight that parses the README workflow, loads `configs/discovery/baseline.yaml`, validates OpenCode/task-packet constants, checks expected outputs, and reports missing contract parity before any long run.

2. Keep shared contract constants centralized. Where duplicates remain, such as forbidden mutation surfaces in task-packet boundary stubs and prompt governance constraints, prefer a single exported owner.

3. Keep the final report and TS2 contracts strict, but make blocked classifications more actionable by listing the exact missing field, producer, consumer, and owning contract in CLI output.

4. Consider replacing some prompt text token checks with structured prompt metadata checks where possible. Keep the generated prompt strict, but avoid requiring fragile prose tokens when the same contract can be validated from JSON metadata and hashes.

5. Preserve the 10-NN literal for this current study. If future runs need different counts, introduce an explicit new workflow version rather than silently making the current contract configurable.

6. Do not treat no-winner, no-TS1-passer, or no-TS2-passer reports as bugs when artifacts are valid. The repo already documents this correctly; operators should use it to avoid unnecessary `terminal-error-fix` cycles.

## Bottom Line

The contracts are very strict by design. I would grade them **9/10** on strictness. They are also mostly necessary for this repo's risk profile: agent-generated policy code, evaluator-owned business metrics, hidden promotion evidence, GPU-sensitive rollouts, and artifact-backed research claims. The repeated failures are likely a symptom of high contract surface area and drift, not a sign that the core contracts should be relaxed.
