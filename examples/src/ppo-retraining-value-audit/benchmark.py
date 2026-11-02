# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded CPU inference profile; never changes models or exogenous group shapes."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from audit_io import load_policy, modules, write_json
from inventory_lab.config import load_scenario_components


@torch.no_grad()
def main() -> None:
    """Compare full versus row-chunked inference on the same native initial state."""
    torch.set_num_threads(1)
    root = Path("runs/ppo-retraining-value-audit")
    loaded = modules("gnn", root / "frozen/gnn/source")
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    )
    p, d, critic = load_policy("gnn", root, "selected", c, loaded)
    state = loaded["features"].state_for(c, 32)
    x = p(state)
    expected = d.parameters_at(x)
    rows = []
    flat = x.flatten(0, 1)
    for threads, chunk in ((1, 64000), (1, 2048), (1, 8192), (2, 8192), (4, 8192)):
        torch.set_num_threads(threads)
        started = time.perf_counter()
        parts = []
        for start in range(0, len(flat), chunk):
            sku = torch.arange(start, min(start + chunk, len(flat))) % 2000
            parts.append(d.parameters_at(flat[start : start + chunk], sku))
        result = [
            torch.cat([part[index] for part in parts]).reshape_as(expected[index])
            for index in range(3)
        ]
        error = max(float((result[i] - expected[i]).abs().max()) for i in range(3))
        for left, right in zip(result, expected):
            torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-5)
        gate_difference = int(
            ((result[0] >= result[1]) != (expected[0] >= expected[1])).sum()
        )
        row = {
            "threads": threads,
            "chunk": chunk,
            "seconds": time.perf_counter() - started,
            "max_absolute_parameter_difference": error,
            "gate_differences": gate_difference,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    write_json(root / "inference-profile.json", rows)


if __name__ == "__main__":
    main()
