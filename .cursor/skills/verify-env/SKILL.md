---
name: verify-env
description: Run the inventory-lab environment verification checklist. Use when the user asks to verify the environment, check setup, run the Claude /verify-env equivalent, or diagnose missing CUDA/GPU visibility.
---

# Verify Env

Run the environment verification checklist from `docs/agent_governance.md`.
Report pass/fail for each step.

This workflow satisfies the bootstrap validation tier. In a paired
`start-phase` / `finish-phase` or `code-review` / `code-fix` run, cite the
collection and lint results instead of rerunning them unless the environment or
source tree changed after verification.

## Checklist

1. Verify the conda environment.

```
conda info --envs
```

Confirm `inventory-lab` is listed and active.

2. Install package in dev mode.

```
pip install -e ".[dev]"
```

3. Verify the package is importable.

```
python -c "import inventory_lab; print(inventory_lab.__version__)"
```

4. Verify test collection.

```
python -m pytest --collect-only
```

Expect zero collection failures.

5. Verify linting.

```
python -m ruff check src/ tests/
```

Expect no errors.

6. Verify the repo hooks path.

```
git config core.hooksPath .githooks
```

Confirm the command succeeds.

7. Verify GPU visibility when GPU work is relevant.

```
nvidia-smi -L
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"
```

If these fail or report zero GPUs in a sandbox, rerun with escalated GPU access
before concluding CUDA is unavailable. The expected host target is 8 H100 GPUs;
distinguish host visibility from sandbox visibility in the report.

## Report

Print a summary table:

- Step 1 (conda env): PASS/FAIL
- Step 2 (pip install): PASS/FAIL
- Step 3 (import): PASS/FAIL
- Step 4 (pytest collect): PASS/FAIL
- Step 5 (ruff check): PASS/FAIL
- Step 6 (git hooks path): PASS/FAIL
- Step 7 (GPU visibility, if run): PASS/FAIL and whether sandboxed or escalated

If any step fails, diagnose the issue and suggest or apply the smallest safe fix
when the user asked for remediation.
