# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused configuration, threshold-ordering and export checks."""

import itertools
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from inventory_lab.config import load_scenario_components
from inventory_lab.policies import BaselineSSPolicy
from policy import ScaledSSPolicy, ThresholdConfig, load_policy
from pydantic import ValidationError


def main() -> None:
    """Check all declared bounds, zero demand, exact unit behavior and rejection."""
    graph = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    ).graph
    reorder = torch.tensor([[0.0, 10.0, 21.0], [0.0, 11.0, 20.0]])
    gap = torch.tensor([[0.0, 3.0, 5.0], [0.0, 4.0, 6.0]])
    native = (gap, gap, gap, reorder, reorder + gap)
    with patch.object(BaselineSSPolicy, "compute_reorder_levels", return_value=native):
        for s, q in itertools.product([1.0, 1.5, 2.0, 3.0], [0.5, 1.0, 2.0]):
            config = ThresholdConfig(reorder_scale=s, gap_scale=q)
            policy = ScaledSSPolicy(graph, config)
            levels = policy.compute_reorder_levels(None)
            assert torch.isfinite(levels[3]).all()
            assert (levels[4] >= levels[3]).all()
            assert (levels[3][:, 0] == 0).all()
            assert (levels[4][:, 0] == 0).all()
            if s == q == 1:
                assert all(
                    torch.equal(a, b) for a, b in zip(native, levels, strict=True)
                )
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "policy.yaml"
                path.write_text(yaml.safe_dump(config.model_dump()))
                reloaded = load_policy(path, graph)
                assert all(
                    torch.equal(a, b)
                    for a, b in zip(
                        levels, reloaded.compute_reorder_levels(None), strict=True
                    )
                )
    for invalid in [
        dict(reorder_scale=0.9, gap_scale=1),
        dict(reorder_scale=1, gap_scale=0),
        dict(reorder_scale=float("nan"), gap_scale=1),
        dict(reorder_scale=1, gap_scale=1, unknown=1),
    ]:
        try:
            ThresholdConfig.model_validate(invalid)
        except ValidationError:
            continue
        raise AssertionError(f"Invalid config was accepted: {invalid}")
    print(
        "PASS: 12 settings, ordered thresholds, zero demand, exact unit behavior, YAML reload, four invalid configurations rejected"
    )


if __name__ == "__main__":
    main()
