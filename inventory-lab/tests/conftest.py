# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared test fixtures for inventory-lab.

Provides small-graph fixtures, deterministic seeds, and CPU fallback
for tests that don't require GPU.
"""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "tests" / "fixtures" / "configs"
BASELINE_NETWORK_DIR = REPO_ROOT / "tests" / "fixtures" / "scenarios" / "baseline" / "graph"
RETAIL_NETWORK_DIR = REPO_ROOT / "tests" / "fixtures" / "scenarios" / "retail_18n_100sku_v1" / "graph"


@pytest.fixture(scope="session")
def economic_scenarios(tmp_path_factory) -> Path:
    output = tmp_path_factory.mktemp("economic-scenarios")
    prepare = runpy.run_path(str(REPO_ROOT / "scripts/prepare_economic_scenarios.py"))["prepare"]
    prepare(REPO_ROOT / "scripts/scenario_inputs/economic_variants.yaml", output)
    return output






@pytest.fixture
def configs_dir() -> Path:
    return CONFIGS_DIR


@pytest.fixture
def baseline_network_dir() -> Path:
    return BASELINE_NETWORK_DIR




@pytest.fixture(scope="module", params=["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def device(request) -> str:
    """Always collect CPU and explicitly GPU-marked CUDA parameter cases."""
    return request.param


@pytest.fixture
def gpu_device() -> str:
    """Return 'cuda:0' or skip if CUDA is unavailable."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except ImportError:
        pass
    pytest.skip("CUDA not available")


@pytest.fixture
def small_batch_size() -> int:
    return 4


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Auto-skip tests marked @pytest.mark.gpu when CUDA is unavailable."""
    cuda_devices = 0
    try:
        import torch

        if torch.cuda.is_available():
            cuda_devices = torch.cuda.device_count()
    except ImportError:
        cuda_devices = 0
    skip_gpu = pytest.mark.skip(reason="CUDA not available")
    skip_multi_gpu = pytest.mark.skip(reason="at least two CUDA GPUs required")
    for item in items:
        if cuda_devices == 0 and "gpu" in item.keywords:
            item.add_marker(skip_gpu)
        if cuda_devices < 2 and "multi_gpu" in item.keywords:
            item.add_marker(skip_multi_gpu)


@pytest.fixture
def baseline_scenario_dims() -> dict[str, int]:
    """Expected dimensions for the baseline-structure scenario."""
    return {
        "N": 5,
        "E": 7,
        "K": 10,
        "F": 37,
        "N_ret": 2,
        "L_max": 5,
    }


@pytest.fixture
def retail_network_dir() -> Path:
    return RETAIL_NETWORK_DIR


@pytest.fixture
def retail_scenario_dims() -> dict[str, int]:
    """Expected dimensions for the retail scenario."""
    return {
        "N": 18,
        "E": 32,
        "K": 100,
        "F": 2800,
        "N_ret": 8,
        "L_max": 14,
    }
