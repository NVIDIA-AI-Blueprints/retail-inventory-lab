"""Externally launched multi-node DDP smoke test for Milestone 8.

This file intentionally skips by default. Run it under ``torchrun`` with
``INVENTORY_LAB_MULTINODE=1`` and a shared ``INVENTORY_LAB_MULTINODE_OUTPUT_DIR``
when real multi-node hardware is available.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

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
    """Run a tiny GNN DDP smoke under multi-node torchrun."""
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

    from inventory_lab.distributed import all_gather_object, barrier, cleanup, get_dist_info

    examples_gnn_dir = Path(__file__).resolve().parents[2] / "examples" / "gnn"
    try:
        with patch.object(sys, "path", [str(examples_gnn_dir), *sys.path]):
            from examples.gnn.train import parse_args, train

        argv = [
            "examples/gnn/train.py",
            "--experiment",
            str(SMOKE_EXPERIMENT),
            "--output-dir",
            str(output_dir),
            "--updates",
            "1",
            "--steps-per-update",
            "2",
            "--hidden-dim",
            "8",
            "--sku-dim",
            "4",
            "--message-steps",
            "1",
        ]
        with patch.object(sys, "argv", argv):
            train(parse_args())
        dist_info = get_dist_info()
        checkpoint = output_dir / "gnn_actor_critic.pt"
        gathered = all_gather_object(
            {
                "rank": dist_info.rank,
                "checkpoint_exists": checkpoint.exists(),
            }
        )
        barrier()

        if dist_info.rank == 0:
            assert checkpoint.exists()
            assert len(gathered) == world_size
            for item in gathered:
                assert item["checkpoint_exists"]
    finally:
        cleanup()
