# Plan Review Findings

## HIGH

### 1. Phase 0 is not concrete enough to be a reliable gate.

Evidence: `PLAN.md` makes Phase 0 the active phase and says to create a canonical subsystem spec, but the acceptance criteria only require that the spec cite the three distillations, state simulator-first boundaries, and keep the phase marker current. `PLAN.md` also references "Phase 0 subsystem spec under `docs/algorithmic-discovery/` once created" without naming the file or required outline. `docs/agents.md` lists much more specific Phase 0 responsibilities: candidate families, forbidden semantic changes, MDP declarations, artifact schema, staged evaluation, promotion rules, and default paths.

Risk: Agents can mark Phase 0 complete before the implementation-critical contracts exist. Phase 1 would then invent evaluator interfaces, artifact schemas, seed handling, and mutation boundaries during code work, increasing the chance of incompatible components or silent scope creep.

Recommended change: In `PLAN.md`, name the Phase 0 deliverable explicitly, for example `docs/algorithmic-discovery/discovery-subsystem.md`, and make its required sections part of Phase 0 acceptance: scope, candidate families, MDP declaration template, allowed mutation surfaces, allowed imports, evaluator contract, score JSON, artifact schema, seed policy, gate cascade, TS1/TS2 target configs, promotion rules, default paths, and phase-exit checklist.

### 2. The first TS1 vertical slice lacks a scenario and evaluator contract.

Evidence: `PLAN.md` identifies TS1 as the first ranking target and TS2 as a finalist or stress gate, but the root and docs-level contracts still mostly document the baseline structure. `docs/data_contract.md` is explicitly the "Baseline-Structure Scenario" authority and lists baseline dimensions only. `README.md` documents existing simulator, RL, evaluation, tuning, and dashboard paths, but not the new discovery subsystem or TS1 discovery evaluation surface.

Risk: The first implementation phase may accidentally build against baseline dimensions, unclear TS1 configs, or policy-family assumptions that do not hold for `centralized_mlp`, `decentralized_mlp`, and `gnn_policy`. This would make the first search target hard to reproduce and easy to mis-rank.

Recommended change: Add a TS1/TS2 discovery-target section to the Phase 0 spec or `PLAN.md`: exact experiment/config paths, network dimensions, `|F|`, observation dimensions or schemas, action decoding requirements, baseline policy config, supported candidate families, default budgets, required validation commands, and which artifacts prove a TS1 comparison is valid.

### 3. The seed, metric, and artifact contract is still underspecified.

Evidence: `PLAN.md` and `docs/agent_governance.md` correctly require search, validation, and held-out promotion seeds to remain separate. The distillation docs also emphasize common random numbers, node records, journals, replication, ablations, and held-out promotion. However, the current plan does not define the concrete seed split ownership, evaluator-visible versus prompt-visible fields, score schema, failure categories, retention schema, or rerun contract.

Risk: Candidate comparisons can become non-comparable across runs, held-out seeds can leak into prompt context, and later agents may be unable to reproduce or audit why a candidate survived. This is especially risky because discovery quality depends on evaluator consistency more than model creativity.

Recommended change: Make the Phase 0 spec define an evaluator result and candidate record schema before coding starts. Include `primary_metric`, configured KPI guardrails, baseline comparisons, search/validation/promotion seed split names, common-random-number policy, hidden-held-out handling, hard rejection categories, candidate code/config hashes, resolved configs, hardware, runtime, failure reason, lineage, prompt summary, and artifact paths.

### 4. Generated candidate execution boundaries are not explicit enough.

Evidence: The plan says Phase 2 should add metadata for allowed imports and mutation scope, and the governance docs forbid simulator semantic changes. The docs do not yet define how generated candidate code is loaded, isolated, prevented from using network or filesystem side effects, prevented from reading held-out artifacts, or constrained by time, memory, and device budgets.

Risk: LLM-generated policies or analyzers could win by exploiting evaluator loopholes, reading hidden data, mutating simulator-facing files, writing outside the artifact directory, using CPU-heavy loops, making network calls, or depending on unreproducible local state. Governance says these are invalid outcomes, but the plan does not yet say how the subsystem will enforce them.

Recommended change: Add a candidate execution policy to Phase 0. Define the candidate API boundary, read-only simulator/package assumptions, allowed import whitelist or denylist, no-network/no-subprocess policy, permitted artifact directory, hidden-seed access rules, timeout and memory limits, device-placement checks, static scan requirements, runtime failure behavior, and how violations appear in the score artifact.

### 5. Known TS1 readiness issues are not connected to the discovery roadmap.

Evidence: `PLAN.md` makes TS1 policy-representation search the first serious ranking target. `future-work.md` notes that TS1 `(s, S)` parameters are simplified and should be refined for a more realistic baseline, and that the current pipeline observation aggregates away lead-time bucket and edge information, creating a real partial-observability hole.

Risk: A TS1 representation comparison can become uninterpretable if the baseline is weak for known reasons or the observation contract hides information needed by all candidate families. The search may reward workarounds for observation or baseline defects rather than genuine policy improvements.

Recommended change: Add TS1 readiness preconditions to Phase 0 or Phase 1. Either resolve the TS1 baseline and observation-contract issues before ranking candidates, or explicitly document them as evaluator limitations with mitigation: baseline calibration status, observation feature choice, candidate-visible state policy, and acceptance tests proving the chosen observation/action schema is what the first search intends to compare.

## MEDIUM

### 6. Deleting tracked docs leaves stale references and weakens navigation.

Evidence: The working tree deletes `algorithmic_discovery_phased_plan.md` and `docs/overhead-analysis.md`. Current `docs/agent_governance.md` still lists `algorithmic_discovery_phased_plan.md` as a reference doc, and `docs/README.md` still lists `docs/overhead-analysis.md`. `AGENTS.md` also says Codex GPU sandbox caveats live in `docs/agent_governance.md` under "Codex GPU Access Rules", but the current governance doc no longer contains that section.

Risk: Agents following the documented entrypoints will chase missing files or assume guidance was intentionally removed. This increases setup friction and makes it more likely that important GPU or compatibility caveats are skipped.

Recommended change: Before finishing Phase 0, either restore compatibility pointer docs or remove/update all references to deleted files and sections. If deleted content remains important, move the durable pieces into `PLAN.md`, `future-work.md`, `docs/agent_governance.md`, or the relevant `docs/algorithmic-discovery/` spec before deleting the originals.

### 7. Vocabulary and path choices drift between "discovery", "evolution", and "AlphaEvolve".

Evidence: The current `PLAN.md` standardizes on `configs/discovery/`, `src/inventory_lab/discovery/`, `discover-evaluate`, and `artifacts/discovery/`. The deleted `algorithmic_discovery_phased_plan.md` used `configs/evolution/`, `src/inventory_lab/evolution/`, `evolve-evaluate`, and `artifacts/evolution/`. The distillation docs still use AlphaEvolve and ADRS terminology as conceptual sources.

Risk: Future agents may create parallel package trees, CLI names, config directories, or artifact roots. That would make the subsystem harder to test, harder to document, and harder to keep reproducible.

Recommended change: Add a short naming decision to `PLAN.md` or the Phase 0 spec: "discovery" is the implementation namespace; AlphaEvolve/ADRS are conceptual references; historical `evolution` names are not new paths unless explicitly reintroduced. Update compatibility docs if old names remain discoverable.

### 8. Root documentation has not been updated to include the planned subsystem.

Evidence: `README.md` documents the source tree, CLI commands, config directories, capabilities, and documentation index without `src/inventory_lab/discovery/`, `configs/discovery/`, `artifacts/discovery/`, or `discover-evaluate`. `docs/config_schema.md` similarly lists the recommended config layout and top-level experiment schema without discovery configs or search-space configs. `docs/README.md` lists the three algorithmic-discovery distillations but not the planned canonical subsystem spec.

Risk: Agents and humans who start from the normal documentation path will not see the new subsystem shape, even though `PLAN.md` depends on it. This can lead to inconsistent implementation locations and missing config validation work.

Recommended change: Once the Phase 0 spec name is chosen, update `README.md`, `docs/README.md`, and `docs/config_schema.md` to include the discovery subsystem, config directory, CLI entry point, artifact root, and schema expectations.

### 9. Scaled-run memory lessons may be lost with `docs/overhead-analysis.md`.

Evidence: The deleted `docs/overhead-analysis.md` preserved a TS2 8-GPU memory investigation, including the resolved minibatch-list materialization bug, expected per-rank peak memory, and current TS2 production sizing. `PLAN.md` Phase 6 calls for throughput scaling and memory measurement, and TS2 is a planned stress/finalist gate.

Risk: Future TS2 discovery or throughput work may repeat the same investigation, mis-size candidate evaluation budgets, or miss why generator-style minibatching matters at large observation dimensions.

Recommended change: If `docs/overhead-analysis.md` stays deleted, preserve its durable conclusions in `future-work.md`, `docs/multi_node.md`, or the relevant TS2 network/config README: the bug resolution, current production sizing, measurement method, and remaining memory-budget open questions.

### 10. Phase transitions need a lightweight documentation-validation checklist.

Evidence: `docs/agent_governance.md` allows skipping environment verification for docs-only and review-only work, and `PLAN.md` says humans must approve phase advancement. There is no docs-specific closeout checklist for broken links, stale deleted-file references, namespace consistency, or acceptance-criteria traceability.

Risk: A documentation-focused Phase 0 can appear complete while still containing broken references or contradictory instructions. Those defects will surface later as implementation ambiguity rather than cheap documentation fixes.

Recommended change: Add a Phase 0 closeout checklist: verify all referenced docs exist, grep for retired names like `evolution/` or deleted file paths, update root/docs indexes, confirm Phase 0 acceptance bullets are traceable to the new subsystem spec, and record any intentionally deferred questions in `future-work.md`.
