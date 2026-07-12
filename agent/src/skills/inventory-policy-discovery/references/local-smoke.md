# Local Smoke Checks

Use this reference for local laptop execution in `inventory-specialist`,
especially on MacBook or Apple Silicon machines. Local execution is useful for
editing code, resolving dependencies, static checks, config loading, tiny
environment construction, and small CPU smoke runs.

Full-scale policy training and serious evaluation should usually run elsewhere,
normally on Slurm-managed NVIDIA GPUs. Treat laptop results as wiring checks,
not scientific performance evidence.

## Compute Assumptions

- Apple Silicon GPUs are not CUDA devices. If `torch.cuda.is_available()` is
  false, do not attempt serious `inventory-lab` PPO training locally.
- `nvidia-smi` is normally absent on a MacBook. If it is absent and CUDA is
  false, classify the machine as CPU-only for this repo.
- Use `uv --python 3.11` when the system Python is outside the
  `inventory-lab` supported range.
- Keep local runs small enough that they finish quickly and do not heat, swap,
  or monopolize the laptop.

## Standard Probe

Run these before choosing a local run shape:

```bash
uname -a
system_profiler SPDisplaysDataType | sed -n '1,120p'
which python
python -V
which uv
uv --version
uv python list
uv run --python 3.11 --extra torchrl python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
which nvidia-smi || true
nvidia-smi -L || true
```

Decision:

- CUDA false and no `nvidia-smi`: local CPU smoke only, then use remote compute.
- CUDA true with NVIDIA GPU: use the normal GPU ladder from `running-code.md`.
- Python mismatch but `uv` has Python 3.11: run through `uv --python 3.11`.

## Local Validation Ladder

Use the cheapest checks first:

```bash
python3 -m compileall -q src/<experiment_name>
```

```bash
uv run --python 3.11 --extra torchrl python -c "from inventory_lab.config.experiment import load_experiment; load_experiment('configs/experiments/<smoke>.yaml')"
```

```bash
uv run --python 3.11 --extra torchrl python - <<'PY'
from inventory_lab.config.experiment import load_experiment
from inventory_lab.envs import make_vec_env

exp = load_experiment("configs/experiments/<smoke>.yaml")
env = make_vec_env(experiment=exp, num_envs=2, device="cpu")
try:
    obs, _info = env.reset(seed=exp.metadata.seed)
    action = obs.new_zeros((env.num_envs, env.num_actions))
    step = env.step(action)
    print("obs", tuple(obs.shape), obs.device)
    print("step_tuple_len", len(step))
finally:
    env.close()
PY
```

Then run the tiny train/evaluate smoke path:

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

## Keep Local Runs Tiny

For smoke configs, prefer:

- `device: cpu`
- `num_envs`: 2-8
- short episode horizon when the scenario allows it
- tiny `total_steps`
- one or two PPO updates
- evaluation episodes in the single digits
- output under ignored `runs/` and `artifacts/`

Do not use laptop smoke metrics to judge policy quality. A smoke run should
prove that imports, configs, env construction, training, checkpoint export,
policy loading, and evaluation execute without crashing.

## Escalate After Smoke

After local CPU smoke passes:

1. Use `running-code.md` to choose the next experiment size.
2. Use `run-slurm-cluster` when local NVIDIA compute is absent or insufficient.
3. Submit a one-GPU Slurm smoke job before full TS1 or larger runs.
4. Treat full-size cost, fill rate, GPU memory, utilization, and wall time as
   remote-run evidence, not laptop evidence.

Do not run long training, full TS1 PPO, multi-GPU simulations, or large Monte
Carlo evaluation on a laptop unless the user explicitly asks and accepts the
tradeoff.
