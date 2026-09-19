# Site and Container Requirements

## New-Site Probe

Confirm the SSH transfer host, submit host, remote filesystem, scheduler flags,
and approved resource ceiling before mutation. Show the first sync and submit
commands to the user. Do not run project code until a scheduler allocation can
see the expected directory and resources.

Use login nodes only for lightweight file inspection, script creation, `sbatch`,
`squeue`, `sacct`, and bounded log reads. Run `uv sync`, `uv run` environment
creation, `pip install`, source builds, downloads, tests, training, and
evaluation inside a compute allocation.

## Containers

Discover the site's supported route instead of assuming one:

- Pyxis/SPANK flags on `srun` or `sbatch`;
- an institutional wrapper;
- direct Enroot;
- Apptainer/Singularity;
- modules plus a host environment.

For Pyxis, confirm support and placement for:

- `--container-image`;
- `--container-mounts`;
- `--container-workdir`;
- environment propagation;
- writable, remap-root, mount-home, or save behavior.

Container support does not request scheduler resources. Confirm GPU, account,
partition, QoS, reservation, constraint, CPU, memory, and wall-time flags
separately.

If `sbatch` rejects `--container-*` directives, do not repeat them unchanged.
Move them to an `srun` step or use the site wrapper. In `#SBATCH` directives,
escape `#` in registry references such as `nvcr.io\#nvidia/pytorch:tag`.

Mount the synced repository at the path expected by the command and set the
container working directory explicitly. Verify `pwd`, directory contents, and
`nvidia-smi` inside the container before project imports.

## Private Dependencies

Never copy credentials into the repository or job script. If a compute job
needs a private Git dependency, verify host trust and credential forwarding in
the exact container/home context used by that job. Do not disable SSH host-key
checking. Ask the user to provision missing credentials through the site's
approved mechanism.
