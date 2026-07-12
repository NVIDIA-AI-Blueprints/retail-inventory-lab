# Running Code

Use this reference to choose the execution target for an inventory policy
experiment. Keep detailed platform mechanics in the dedicated references or
execution skills:

- use `references/local-smoke.md` for MacBook, Apple Silicon, or laptop-local
  dependency probes, import checks, config loading, tiny CPU smoke tests, and
  small end-to-end validation;
- use `run-slurm-cluster` for SSH/rsync synchronization, Slurm site profiles,
  scheduler flags, queue limits, containers, remote quoting, GPU probes, and
  full-scale remote runs.

## Execution Ladder

Scale execution to the question being answered:

1. Static and import checks.
2. Config loading.
3. Tiny environment construction and reset/step.
4. Tiny smoke training or evaluation.
5. Local single-GPU run when an NVIDIA/CUDA GPU exists.
6. Local multi-GPU `torchrun` when multiple local NVIDIA/CUDA GPUs exist.
7. Slurm scale-out with `sbatch` and `torchrun` inside the allocation when local
   NVIDIA compute is absent or too small.

Do not skip the compute discovery gate. A successful CPU smoke proves code
wiring, not policy quality or GPU readiness.

## Compute Discovery Gate

Before running a new policy beyond static checks, determine the execution target
and say what evidence led to the choice.

Useful local probes:

```bash
uname -a
which python
python -V
which uv
uv --version
uv python list
uv run --python 3.11 --extra torchrl python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
which nvidia-smi || true
nvidia-smi -L || true
nvidia-smi || true
```

Routing:

- If `nvidia-smi` is missing and `torch.cuda.is_available()` is false, run only
  local CPU smoke tests, then use `run-slurm-cluster` for GPU smoke and serious
  training or evaluation.
- If the machine is a MacBook or Apple Silicon host, read
  `references/local-smoke.md` for the local smoke path.
- If local CUDA exists, start with the smoke config on one GPU before serious
  TS1 training.
- If more than one local CUDA GPU exists, use single-GPU first, then `torchrun`
  only after the single-GPU path is clean.
- If `sinfo`/`squeue` are missing locally, the machine is not a Slurm submit
  node. Use `run-slurm-cluster` to synchronize to a remote login or submit node.

## Minimal Local Checks

For a new or changed experiment, run the cheapest checks first:

```bash
python3 -m compileall -q src/<experiment_name>
```

```bash
uv run --python 3.11 --extra torchrl python -c "from inventory_lab.config.experiment import load_experiment; load_experiment('configs/experiments/<smoke>.yaml')"
```

```bash
uv run --python 3.11 --extra torchrl python src/<experiment_name>/train.py \
  --experiment configs/experiments/<smoke>.yaml \
  --output-dir runs/<experiment_name>/smoke
```

```bash
uv run --python 3.11 --extra torchrl python src/<experiment_name>/evaluate.py \
  --experiment configs/experiments/<smoke>.yaml \
  --checkpoint runs/<experiment_name>/smoke/<policy_bundle>.pt \
  --output-dir artifacts/<experiment_name>_smoke_eval \
  --deterministic \
  --num-envs 4
```

## Run Directories And Artifacts

Every run should have a directory:

```text
runs/<experiment_name>/<run_id>/
```

Store the exact launch script there, such as `run_local.sh`,
`run_torchrun.sh`, or `run_slurm.sh`. Keep `runs/`, checkpoints, logs,
TensorBoard/MLflow output, and evaluation artifacts ignored by Git unless the
user explicitly promotes a reusable script or summary.

Use TorchRL Trainer checkpoints, not policy bundles, when resuming training.
Policy bundles are inference/evaluation artifacts. For DDP or `torchrun`, prefer
a rank-aware resume interface such as `--checkpoint-dir` or a checkpoint pattern
so each rank loads its matching rank-local trainer checkpoint.

## Slurm Escalation

Use Slurm for jobs that exceed local resources or need serious evaluation scale.
Read `run-slurm-cluster` before constructing site-specific commands.

Inventory-specific rules:

- Do not run training or evaluation on Slurm login nodes.
- Before the first project smoke job on a new cluster, run the Slurm skill's
  directory and GPU-visibility probe through the same modules, container path,
  mounts, working directory, and GPU flags intended for real jobs.
- Prefer tiny one-GPU Slurm smoke jobs before expensive jobs, even if local CPU
  smoke already passed.
- For policies whose memory behavior changes at full TS1 shape, run a
  full-shape launch check before a long allocation: same simulator size, GPU
  count, rollout length, minibatch size, and update epochs as the serious run,
  but only one rollout/update.
- Capture the submitted script and key environment details in the run directory.

Job sizing is empirical. Propose a conservative first size, observe memory,
utilization, and wall time, then scale.

## Proof Of Life

Do not call proof of life complete after only local CPU smoke, one-GPU smoke, or
a short full-shape launch check. Those prove wiring and launch readiness.

Proof of life requires at least one full-scale run at the intended serious
scenario size, followed by comparison to the `(s, S)` baseline under the same
scenario/evaluation setup.
