# Remote Execution

## Preserve Paths During Sync

If the source and compute nodes already share storage, skip rsync and use a
dedicated run directory with stable inputs. Otherwise use a full-tree sync from
the repository root for the normal loop. For partial syncs, preserve relative paths:

```bash
rsync -aR configs/foo.yaml src/example/train.py host:/remote/project/
```

Do not use a multi-file command that flattens files into the remote root. Always
dry-run destructive or broad sync changes first.

## Shell and Container Quoting

Prefer helper-script arguments or streaming a script to `bash -s` over deeply
nested SSH quoting. Some clusters use `csh` or `tcsh` login shells, which can
interpret `$()` before an inner `bash -lc` runs.

For multi-command diagnostics:

```bash
ssh host 'bash -s' <<'EOF'
set -euo pipefail
cd /remote/project
pwd
squeue --me --noheader
EOF
```

If submission behaves unexpectedly, inspect the generated script under the
remote project's `.agent-slurm/` directory before retrying. Do not blindly
resubmit a rejected directive.

## Failure Order

Diagnose from the outside inward:

1. SSH and remote path;
2. scheduler submission and allocation;
3. modules/container/mounts/working directory;
4. GPU and device visibility;
5. dependency environment and imports;
6. project smoke behavior;
7. full training or evaluation behavior.

Fix the first broken boundary and rerun the smallest applicable check.

## Monitoring

Capture the job ID from `sbatch` and check once immediately for initial state.
Use `squeue` for queued/running state and `sacct` for terminal state and exit
codes. Wait roughly 60–120 seconds between short-job checks, 2–5 minutes for
normal jobs, and longer for full-scale jobs. Prefer bounded reads such as
`tail -n 200`; avoid `watch`, tight loops, and persistent `tail -f`. Stop after
terminal state and one final log read.

Honor existing authorization for job cancellation, remote deletion, and run
budgets. Ask before actions outside that scope, including a larger resource
ceiling or a materially costlier run. Authorization does not guarantee scheduler
availability or permit disrupting other workloads.

The queue guard in the helper is a conservative pre-submit check, not an atomic
site quota. Concurrent submitters can race. Use site reservations, workflow
tools, or an approved external lock when strict global enforcement is required.
