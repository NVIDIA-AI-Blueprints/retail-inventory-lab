#!/usr/bin/env bash
# Compute-aware launcher for `inventory-lab train`.
#
# Reads `configs/runtime/compute.yaml` and dispatches the right launcher:
#
#   device: cpu        -> single-process CPU run
#   device: cuda:N     -> single-process run pinned to GPU N
#   device: cuda       -> if torch sees >1 GPU, run torchrun --nproc_per_node=$G;
#                         otherwise single-process on the one visible GPU
#
# Multi-GPU dispatch additionally requires the experiment's simulator config
# basename to contain `multigpu`, because single-GPU experiments size
# `num_envs` for one rank and would silently shard the per-rank workload to
# 1/G under DDP. This guard preserves the config-as-contract rule in
# docs/agent_governance.md (rules 5 and 9). The launcher refuses to fall back
# to a single-GPU experiment under multi-GPU detection; pass a
# `*_multigpu_*_experiment.yaml` or pin a single GPU via `device: cuda:N`.
#
# Usage:
#   scripts/train.sh <experiment.yaml> [extra args forwarded to inventory-lab train]
#   scripts/train.sh --dry-run <experiment.yaml> [...]
#
# Examples:
#   scripts/train.sh configs/experiments/baseline_experiment.yaml
#   scripts/train.sh configs/experiments/ts1_multigpu_fast_experiment.yaml
#   scripts/train.sh configs/experiments/ts1_experiment.yaml --resume-from runs/my_run

set -euo pipefail

DRY_RUN=0
if [[ "${1-}" == "--dry-run" ]]; then
    DRY_RUN=1
    shift
fi

if [[ $# -lt 1 ]]; then
    echo "Usage: $(basename "$0") [--dry-run] <experiment.yaml> [extra args ...]" >&2
    exit 2
fi

EXPERIMENT_YAML="$1"
shift
EXTRA_ARGS=("$@")

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
COMPUTE_YAML="${REPO_ROOT}/configs/runtime/compute.yaml"

if [[ ! -f "${COMPUTE_YAML}" ]]; then
    echo "ERROR: compute config not found: ${COMPUTE_YAML}" >&2
    exit 1
fi

if [[ ! -f "${EXPERIMENT_YAML}" ]]; then
    echo "ERROR: experiment YAML not found: ${EXPERIMENT_YAML}" >&2
    exit 1
fi

# Read compute.device. Validation of the value happens in ComputeConfig at
# experiment-load time; we only need the raw string for dispatch.
DEVICE="$(uv run python -c "
import sys, yaml
with open('${COMPUTE_YAML}') as f:
    data = yaml.safe_load(f)
device = data.get('device') if isinstance(data, dict) else None
if not device:
    sys.exit('ERROR: compute.yaml has no device field')
print(device)
")"

# Resolve the simulator config path declared by the experiment YAML so we can
# enforce the multi-GPU sizing contract before dispatching to torchrun.
SIM_YAML="$(uv run python -c "
import sys, yaml
with open('${EXPERIMENT_YAML}') as f:
    exp = yaml.safe_load(f)
sim = exp.get('simulator') if isinstance(exp, dict) else None
if not sim:
    sys.exit('ERROR: experiment YAML has no top-level simulator field')
print(sim)
")"
SIM_BASENAME="$(basename "${SIM_YAML}")"

announce() {
    echo "[scripts/train.sh] $*"
}

run_or_print() {
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[scripts/train.sh] DRY RUN: would exec: $*"
        exit 0
    fi
    exec "$@"
}

run_single_process() {
    run_or_print uv run inventory-lab train "${EXPERIMENT_YAML}" "${EXTRA_ARGS[@]}"
}

run_torchrun() {
    local nproc="$1"
    run_or_print uv run torchrun --standalone --nproc_per_node="${nproc}" \
        -m inventory_lab.cli train "${EXPERIMENT_YAML}" "${EXTRA_ARGS[@]}"
}

case "${DEVICE}" in
    cpu)
        announce "compute.device=cpu -> single-process CPU run."
        run_single_process
        ;;
    cuda:*)
        GPU_INDEX="${DEVICE#cuda:}"
        announce "compute.device=${DEVICE} -> single-process pinned to GPU ${GPU_INDEX}."
        run_single_process
        ;;
    cuda)
        GPU_COUNT="$(uv run python -c "import torch; print(torch.cuda.device_count())")"
        if ! [[ "${GPU_COUNT}" =~ ^[0-9]+$ ]]; then
            echo "ERROR: failed to read torch.cuda.device_count() (got: '${GPU_COUNT}')" >&2
            exit 1
        fi
        if [[ "${GPU_COUNT}" -lt 1 ]]; then
            echo "ERROR: compute.device=cuda but torch.cuda.device_count()==0." >&2
            echo "       Verify GPU visibility (nvidia-smi -L) and CUDA_VISIBLE_DEVICES," >&2
            echo "       or set device: cpu in ${COMPUTE_YAML}." >&2
            exit 1
        fi
        if [[ "${GPU_COUNT}" -eq 1 ]]; then
            announce "compute.device=cuda, 1 GPU visible -> single-process GPU run."
            run_single_process
        else
            if [[ "${SIM_BASENAME}" != *multigpu* ]]; then
                echo "ERROR: compute.device=cuda with ${GPU_COUNT} GPUs visible, but the" >&2
                echo "       experiment's simulator config" >&2
                echo "         ${SIM_YAML}" >&2
                echo "       is not sized for multi-rank execution (basename does not" >&2
                echo "       contain 'multigpu')." >&2
                echo "" >&2
                echo "       Single-GPU simulator configs set num_envs for one rank;" >&2
                echo "       running them under torchrun --nproc_per_node=${GPU_COUNT} would" >&2
                echo "       silently shard the per-rank workload to 1/${GPU_COUNT} of the" >&2
                echo "       documented value (see configs/simulator/gpu_batched_ts1_multigpu.yaml" >&2
                echo "       for the multi-rank num_envs contract)." >&2
                echo "" >&2
                echo "       Pass a *_multigpu_*_experiment.yaml" >&2
                echo "       (e.g. configs/experiments/ts1_multigpu_fast_experiment.yaml)" >&2
                echo "       or pin to one GPU via 'device: cuda:N' in ${COMPUTE_YAML}." >&2
                exit 1
            fi
            announce "compute.device=cuda, ${GPU_COUNT} GPUs visible -> torchrun DDP across all ${GPU_COUNT}."
            run_torchrun "${GPU_COUNT}"
        fi
        ;;
    *)
        echo "ERROR: unrecognized compute.device='${DEVICE}'." >&2
        echo "       Expected 'cpu', 'cuda', or 'cuda:N' (validated by ComputeConfig)." >&2
        exit 1
        ;;
esac
