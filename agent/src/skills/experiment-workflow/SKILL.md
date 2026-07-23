---
name: experiment-workflow
description: Design, execute, monitor, analyze, and report reproducible proof-of-concept matched policy and lead-time-information treatments through an agent-owned workflow. Use when an agent must compare runtime policy variants or lead-time forecast/provider variants, preserve paired evaluation context, validate treatment artifacts, resume treatment-level work, or turn simulator evidence into a decision report. Do not use for arbitrary simulator configuration sweeps, production deployment, scheduler hardening, changing simulator semantics, or standalone policy implementation.
---

# Experiment Workflow

Run matched runtime policy and lead-time-information treatments without moving
treatment semantics into the simulator. Treat this as a POC workflow: produce
credible evidence and durable run contracts, but do not build a production
scheduler, plugin marketplace, or distributed control plane.

## Establish Ownership

- Inventory Lab owns topology, physical state, transitions, stochastic actuals,
  constraints, costs, rewards, and KPIs.
- A base experiment config owns the simulated world, device, seeds, horizon,
  warmup, measurement window, and episode count.
- A treatment driver owns the runtime policy, optional information provider,
  metric action scope, and treatment metadata.
- The manager agent owns hypotheses, treatment enumeration, execution order,
  monitoring, integrity checks, comparisons, and reporting.
- Use the experiment service for durable lifecycle state when its tools are
  available. Do not edit experiment registries directly.

## Design the Experiment

1. Inspect existing experiments before creating a new record or artifact tree.
2. State one falsifiable question and name the decision the evidence will
   inform.
3. Define one baseline and the smallest treatment set that can answer the
   question.
4. Separate fixed context from varied factors. Hold topology, costs, actual
   stochastic processes, seeds, episode assignment, horizon, and KPI definitions
   fixed unless one is the declared factor.
5. Define treatment identifiers before execution. Do not rename, remove, or
   retune treatments after observing results.
6. State the information boundary for every policy or provider. Never expose a
   current or future simulator realization. Oracle treatments are outside the
   version-1 worker contract and require a separate plan and execution contract.
7. Define completion, failure, integrity, and resource stop conditions before
   launching work.
8. For a wiring POC, declare one treatment-sensitive policy or ordering metric
   that must differ when the varied runtime parameter is connected correctly.
   Do not require every scientific treatment to improve a business KPI.

## Build a Treatment Driver

Keep driver code outside simulator semantics. Use public Inventory Lab APIs and
return the generic runtime values required by the worker:

- `policy`: a callable from simulator state to dense actions;
- `lead_time_forecaster`: an optional provider implementing the public forecast
  protocol;
- `action_metric_mask`: an optional Boolean action mask used only for ordering
  metrics; and
- `metadata`: a JSON-serializable description of the resolved treatment.

Read `references/worker-contract.md` before implementing or invoking a driver.
Use `inventory-policy-development` as a companion when the treatment changes
policy implementation rather than only runtime parameters.

## Run One Treatment

Invoke the repository-local worker from the repository root. The driver path
must name reviewed, trusted local Python:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --package inventory-lab python \
  agent/src/skills/experiment-workflow/scripts/run_treatment.py \
  --experiment path/to/base-experiment.yaml \
  --driver /absolute/path/to/driver.py:build_treatment \
  --treatment-id candidate-a \
  --parameters-json '{"factor":0.25}' \
  --output-dir path/to/absent-output-root
```

Pass `--base-dir PATH` only when the experiment's component references need an
explicit config root. For structural validation, replace `--output-dir` with
`--validate-only`; the two flags are mutually exclusive. The command prints
exactly one newline-terminated JSON success object to stdout. Treat stderr and a
nonzero exit code as failure, preserve any claimed partial output root, and let
the manager agent choose a new directory for a retry.

## Validate Before Execution

1. Read repository instructions and the base experiment plus every referenced
   component config.
2. Record branch, commit, dirty status, compute device, and intended output
   paths.
3. Validate every treatment through the generic worker's `--validate-only`
   mode. This mode structurally validates the resolved policy, optional
   forecaster, action mask, and JSON metadata without simulation or
   worker-owned writes. The driver is trusted local code; inspect it for
   import-time and factory side effects.
4. Require unique treatment IDs and output directories.
5. Confirm every matched treatment resolves the same fixed evaluation context.
6. Run focused driver and config tests, then one tiny CPU treatment smoke.
7. Stop on config, topology, device, information-boundary, or artifact-contract
   failures.

Validation proves wiring, not the research claim.

## Execute and Monitor

Run one treatment per worker process. This gives the agent a stable unit for
parallelism, retries, cancellation, and resumption without placing orchestration
state in the simulator.

- Launch the baseline first.
- Preserve the base config's seeds and runtime context across matched treatments.
- Use distinct output directories and never overwrite or merge a previous run.
- When the experiment service has already created the experiment run root, give
  each worker an absent child such as
  `<run-root>/<treatment-id>/<attempt-id>` rather than the existing run root.
- Monitor bounded recent output, process state, artifact growth, and device
  utilization. Silence alone is not failure.
- Retry only failed treatment processes. Preserve any failed artifacts or logs
  and record why the replacement run was created.
- Keep version-1 POC execution repository-local. Remote, Slurm, and distributed
  orchestration require a separate plan and are not implied by this skill.

## Verify and Analyze

Before comparing treatments:

1. Require a completed manifest and simulator-native result artifacts for every
   treatment.
2. Verify treatment identity, resolved parameters, code revision, config
   snapshot, seeds, episode IDs, device, horizon, and measured window.
3. Apply the pairing evidence available for the treatment type:
   - when a lead-time forecaster is active, require identical episode IDs and
     named demand and actual-lead-time stream provenance;
   - for policy-only treatments without a forecaster, require identical config
     snapshots, episode IDs, master and rollout seeds, device class, horizon,
     and measured window, and do not claim named-stream evidence.
4. Reject duplicate identities, missing rows, nonfinite metrics, or mixed
   evaluation contexts.
5. For a wiring POC, confirm the treatment parameters resolve differently and
   the declared treatment-sensitive policy or ordering metric differs. Treat an
   unexpected equality as a wiring failure, not as evidence that the treatments
   were equivalent.
6. Compare against the declared baseline using simulator-owned KPIs. Report
   both central tendency and dispersion when available.
7. Separate measured facts, interpretation, limitations, and the recommended
   next decision. Do not claim causality or production value from a POC
   simulation.

## Report and Preserve

A completion report must include:

- question, baseline, treatments, and fixed context;
- exact commands and resolved treatment parameters;
- source commit and dirty status;
- validation and integrity evidence;
- treatment-level runtime and artifact paths;
- baseline-relative KPI comparisons and tradeoffs;
- failures, retries, and excluded evidence;
- POC limitations and the next decision.

Keep the generated run contract with the artifacts. Promote only reusable,
validated lessons into a skill; do not preserve one-off treatment results or raw
logs as durable guidance.

## POC Boundary

Do not add authentication, arbitrary untrusted-code sandboxing, a scheduler,
distributed coordination, automatic retry policy, schema migration, remote
artifact storage, or a general plugin registry. The driver is trusted local code
reviewed with the experiment. Expand those boundaries only through a separate
production-hardening plan.

Worker contract version 1 is generic over treatment identity, opaque parameters,
and agent orchestration within matched runtime policy and lead-time-information
treatments. Its runtime extension points are deliberately limited to a policy,
the existing lead-time forecast protocol, and an action-metric mask. It does not
support arbitrary configuration-backed factor changes and is not a general
simulator plugin interface.

The bundled worker is repository-local for this POC and assumes a checkout with
the `agent/` and `inventory-lab/` workspace projects. Installed-skill path
discovery and standalone consumer packaging are outside this workflow.
