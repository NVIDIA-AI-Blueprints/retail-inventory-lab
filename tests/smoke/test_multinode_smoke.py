"""Externally launched multi-node DDP smoke test for Milestone 8.

This file intentionally skips by default. Run it under ``torchrun`` with
``INVENTORY_LAB_MULTINODE=1`` and a shared ``INVENTORY_LAB_MULTINODE_OUTPUT_DIR``
when real multi-node hardware is available.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

SMOKE_EXPERIMENT = (
    Path(__file__).resolve().parents[2]
    / "configs"
    / "experiments"
    / "multinode_smoke_experiment.yaml"
)


@pytest.mark.gpu
@pytest.mark.multi_node
def test_multinode_ddp_smoke_checkpoint_and_loss_sync() -> None:
    """Run a 5-update baseline-structure PPO smoke under multi-node torchrun."""
    if os.environ.get("INVENTORY_LAB_MULTINODE") != "1":
        pytest.skip("set INVENTORY_LAB_MULTINODE=1 to run the multi-node smoke")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for NCCL DDP")

    world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
    if world_size < 2:
        pytest.skip("run under torchrun with WORLD_SIZE>=2")

    output_dir_raw = os.environ.get("INVENTORY_LAB_MULTINODE_OUTPUT_DIR")
    if not output_dir_raw:
        pytest.skip("set INVENTORY_LAB_MULTINODE_OUTPUT_DIR to a shared directory")
    output_dir = Path(output_dir_raw)

    os.environ.setdefault("MLFLOW_TRACKING_URI", str(output_dir / "mlruns"))
    os.environ.setdefault("MLFLOW_ARTIFACT_URI", str(output_dir / "mlflow-artifacts"))

    from inventory_lab.distributed import (
        all_gather_object,
        barrier,
        cleanup,
        get_dist_info,
    )
    from inventory_lab.run import run_train, run_validate_multinode

    try:
        run_validate_multinode(SMOKE_EXPERIMENT, output_dir=output_dir)
        metrics = run_train(SMOKE_EXPERIMENT, output_dir=output_dir)
        dist_info = get_dist_info()
        final_metrics = metrics.update_metrics[-1]
        gathered = all_gather_object(
            {
                "rank": dist_info.rank,
                "policy_loss": final_metrics["policy_loss"],
                "total_updates": metrics.total_updates,
            }
        )
        barrier()

        if dist_info.rank == 0:
            assert (output_dir / "checkpoint_000005.pt").exists()
            assert (output_dir / "manifest.json").exists()
            assert len(gathered) == world_size
            first_loss = gathered[0]["policy_loss"]
            for item in gathered:
                assert item["total_updates"] == 5
                assert item["policy_loss"] == pytest.approx(first_loss, abs=1e-6)
    finally:
        cleanup()
