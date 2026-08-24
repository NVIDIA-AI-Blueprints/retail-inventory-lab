# Immutable Claim Worker Contract

The repository-local trusted worker executes one already-claimed assistant run.
It does not accept a mutable draft, legacy experiment YAML, driver argument,
treatment parameter, output override, runtime override, or scenario override.

## Command

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --directory agent python \
  src/skills/experiment-workflow/scripts/run_treatment.py \
  --experiment-id <experiment-id> \
  --run-id <claimed-run-id>
```

Both arguments are required. They identify an experiment record and one
immutable `runs/<run-id>/run-spec.json` snapshot created by
`claim_experiment_run`.

## Validation And Execution

The worker:

1. loads the claimed snapshot through `ExperimentService` and verifies its
   canonical digest, experiment ID, scenario digest, and registered claim;
2. revalidates the scenario and every bound input before simulator allocation;
3. resolves runtime from the frozen RunSpec;
4. supports the maintained dynamic-policy evaluation path and fails closed for
   other policy or mode selections;
5. retains the first scenario component load exclusively for policy,
   simulation, charged costs, metadata, and receipts; for decision-context
   treatment only, loads a second distinct component set from the same frozen
   scenario reference, workspace root, and resolved device, passes only that
   set and frozen parameters to the digest-bound driver, and validates any
   returned metric mask against the execution graph and device;
6. writes results only below the frozen output route;
7. revalidates inputs and produced files before exclusive receipt creation; and
8. emits one completion object only after receipt registration.

Failed or partial output remains for inspection. A retry uses a new run ID.

## Receipt

The strict schema-version-1 receipt contains only experiment and run IDs,
RunSpec, scenario, and approved-plan digests copied from the claim, Inventory
Lab version, and safe produced-file paths with SHA-256 digests.

Receipt creation never overwrites. Successful finalization reloads the
registered receipt, matches it to the claim and file, and revalidates every
artifact digest. Failure finalization does not require a receipt.

## Local Boundary

The workspace and driver are trusted local state. Separate component loads
isolate simulator objects from driver mutation; they do not sandbox or prevent
arbitrary side effects by trusted local Python code. This contract adds no
authentication, sandboxing, build or source attestation, per-rank evidence,
remote providers, plugins, schedulers, retries, distributed or GPU
qualification, deletion, or cross-process transaction.
