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
6. Use `treatment.kind: none` when no decision-context treatment is needed.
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
through `ExperimentService`, revalidates bound inputs before simulator
allocation, executes the selected dynamic-policy evaluation, validates the
produced files, and exclusively creates and registers `receipt.json`.

Preserve failed outputs and use a new run ID for another attempt. Do not edit a
claimed snapshot or receipt.

## Analyze And Finalize

Analyze simulator-native results using their recorded episode identities and
named demand and actual-lead-time streams. Separate measured results from
interpretation and limitations.

`finalize_experiment` may record `FAIL` without a receipt. `SUCCESS` requires
all five promoted KPIs, the claimed run ID, and a matching registered receipt
whose claim and artifact digests still validate.

## Boundary

The worker trusts reviewed local code and assistant-owned local state. It
rejects invalid paths and symlinks at validation boundaries, but provides no
authentication, untrusted-code sandbox, remote provider, plugin registry,
scheduler, automatic retry, filesystem/registry transaction, distributed
control plane, or GPU qualification.
