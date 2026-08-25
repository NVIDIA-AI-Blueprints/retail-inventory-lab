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
2. revalidates the scenario and every digest-bound source, asset, bundle,
   checkpoint, and treatment driver before simulator allocation;
3. resolves runtime from the frozen RunSpec;
4. supports maintained dynamic-policy evaluation and digest-bound trusted-local
   Python evaluation, while failing closed for every other policy or mode;
5. retains the first scenario component load exclusively for simulation,
   charged costs, metadata, and receipts; dynamic evaluation also uses its
   graph, while local evaluation loads a distinct policy-side component set and
   constructs through the fixed `build_policy(context, parameters, assets)`
   contract only after service verification;
6. passes a detached canonical-JSON parameter snapshot and immutable exact-name
   asset mapping to local policy code, which returns strictly validated
   requested actions and cannot replace simulator feasibility or cost logic;
7. for decision-context treatment only, loads another distinct component set
   from the same frozen scenario reference, workspace root, and resolved
   device, passes only that set and detached parameters to the digest-bound
   driver, and validates any returned metric mask against the execution graph
   and device;
8. executes evaluation, validates the completed execution identity, returns
   from nonzero ranks, then activates rank-zero tracking and writes results only
   below the frozen output route;
9. revalidates inputs and produced files before exclusive schema-1 receipt
   creation; and
10. emits one completion object only after receipt registration.

Failed or partial output remains for inspection. A retry uses a new run ID.

## Receipt

The strict schema-version-1 receipt contains only experiment and run IDs,
RunSpec, scenario, and approved-plan digests copied from the claim, Inventory
Lab version, and safe produced-file paths with SHA-256 digests.

Receipt creation never overwrites. Successful finalization reloads the
registered receipt, matches it to the claim and file, and revalidates every
artifact digest. Failure finalization does not require a receipt.

## Local Boundary

The workspace, local policy source, and treatment driver are trusted local
state. Source and asset paths are non-symlink regular files below `runs/` and
are SHA-256 revalidated at draft write, claim, claimed-snapshot load, and worker
load. Local policies are evaluation-only; the worker never copies source,
installs dependencies, discovers entrypoints, or classifies policy algorithms.
Separate component loads isolate simulator objects from policy and treatment
construction mutations; they do not sandbox or prevent other side effects by
trusted Python code. This contract adds no authentication, sandboxing, build
attestation, per-rank evidence, remote providers, plugins, schedulers, retries,
distributed or GPU qualification, deletion, or cross-process transaction.
