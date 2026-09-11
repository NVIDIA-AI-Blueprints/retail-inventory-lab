---
name: experiment-workflow
description: Design, claim, execute, analyze, and report reproducible assistant-managed policy experiments through immutable RunSpecs and minimal receipts. Use when an assistant experiment needs a trusted-local execution snapshot, digest-bound decision-context treatment, or receipt-gated successful finalization.
---

# Experiment Workflow

Use Inventory Lab for simulator truth and the experiment service for managed
run identity. This is a local proof-of-concept workflow, not a scheduler or
remote execution system.

## Design

1. Create or inspect the experiment through the experiment tools.
2. Keep the repository plan as the approved human-readable source.
3. Write one complete schema-version-1 RunSpec draft through
   `write_experiment_run_spec`.
4. Keep topology, actual demand, actual lead times, constraints, charged costs,
   rewards, and KPIs in the selected Inventory Lab scenario.
5. Put policy, runtime, protocols, tracking, treatment, and artifact routing in
   the RunSpec.
6. For managed trusted-local evaluation, bind the one `.py` source and every
   named asset as workspace-relative `runs/` file references with exact
   SHA-256 digests. Keep local policies out of training RunSpecs.
7. Use `treatment.kind: none` when no decision-context treatment is needed.
   Otherwise bind the reviewed local driver and every consumed treatment file
   by SHA-256 in the RunSpec.

## Claim

Call `claim_experiment_run` with a new run ID. The service revalidates every
bound input and exclusively writes canonical
`runs/<run-id>/run-spec.json`. Later draft edits do not affect that claim.

## Execute

Read `references/worker-contract.md`, then invoke the repository-local worker:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python \
  src/skills/experiment-workflow/scripts/run_treatment.py \
  --experiment-id <experiment-id> \
  --run-id <claimed-run-id>
```

The worker accepts only those two identities. It loads the frozen snapshot
through `ExperimentService` and revalidates the scenario plus every bound
source, asset, bundle, checkpoint, and treatment driver before simulator
allocation. Dynamic evaluation uses the execution graph. Trusted-local
evaluation loads a distinct policy-side component set, converts the verified
references to the fixed `LocalPythonPolicyConfig` contract, and resolves them
from the experiment workspace. A decision-context treatment receives another
distinct component set from the same frozen scenario reference and resolved
device. Thus execution, local-policy, and treatment objects are pairwise
separate when all are present. The worker validates any treatment metric mask
against the execution graph and device, executes evaluation, validates the
completed execution identity, returns on nonzero ranks, and only then activates
rank-zero tracking, persists output, enumerates artifacts, and exclusively
registers schema-1 `receipt.json`.

Preserve failed outputs and use a new run ID for another attempt. Do not edit a
claimed snapshot or receipt.

## Analyze And Finalize

Analyze simulator-native results using their recorded episode identities and
named demand and actual-lead-time streams. Separate measured results from
interpretation and limitations.

`finalize_experiment` may record `FAIL` without a receipt. `SUCCESS` requires
all configured promoted metrics in the flat `metrics` mapping, the claimed run ID,
and a matching registered receipt
whose claim and artifact digests still validate. Use the metric definitions in
manager guidance for keys, inclusive bounds, and formats. Provide finite JSON
numbers (percentage points for percentages); omitted or empty mappings preserve
recorded values. FAIL permits partial metrics. An empty catalog still requires
the SUCCESS receipt. Terminal finalization cannot be repeated.

## Boundary

The worker trusts reviewed local policy and treatment code plus assistant-owned
local state. Policy construction is fixed to
`build_policy(context, parameters, assets)`: parameters are detached canonical
JSON, assets are an immutable exact-name mapping, and the source is loaded
without dependency installation or entrypoint discovery. Local policy code is
evaluation-only and returns requested actions through Inventory Lab's strict
validated action boundary; simulator feasibility, costs, rewards, and KPIs
remain simulator-owned. Separate component loads prevent local policy or
treatment construction from mutating execution objects, but do not constrain
other side effects by trusted code. The worker provides no authentication,
untrusted-code sandbox, remote provider, plugin registry, scheduler, automatic
retry, filesystem/registry transaction, distributed control plane, or GPU
qualification.
