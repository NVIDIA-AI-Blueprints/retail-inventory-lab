"""Shared test fixtures for inventory-lab.

Provides small-graph fixtures, deterministic seeds, and CPU fallback
for tests that don't require GPU.
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"
BASELINE_NETWORK_DIR = CONFIGS_DIR / "networks" / "baseline_structure"
TS1_NETWORK_DIR = CONFIGS_DIR / "networks" / "test_structure_1"
TS2_SCENARIO_DIR = REPO_ROOT / "tests" / "fixtures" / "scenarios" / "ts2"
TS2_NETWORK_DIR = TS2_SCENARIO_DIR / "graph"


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def configs_dir() -> Path:
    return CONFIGS_DIR


@pytest.fixture
def baseline_network_dir() -> Path:
    return BASELINE_NETWORK_DIR


@pytest.fixture
def deterministic_seed() -> int:
    return 42


@pytest.fixture
def device() -> str:
    """Return 'cuda:0' if available, else 'cpu'."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except ImportError:
        pass
    return "cpu"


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
def ts1_network_dir() -> Path:
    return TS1_NETWORK_DIR


@pytest.fixture
def ts1_scenario_dims() -> dict[str, int]:
    """Expected dimensions for the test_structure_1 scenario."""
    return {
        "N": 18,
        "E": 25,
        "K": 40,
        "F": 375,
        "N_ret": 12,
        "L_max": 5,
    }


@pytest.fixture
def ts2_network_dir() -> Path:
    return TS2_NETWORK_DIR


@pytest.fixture
def ts2_scenario_dims() -> dict[str, int]:
    """Expected dimensions for the test_structure_2 scaled scenario.

    See ``configs/networks/test_structure_2/README.md`` for the memory
    budget and topology rationale.
    """
    return {
        "N": 82,
        "E": 150,
        "K": 400,
        "F": 7740,
        "N_ret": 60,
        "L_max": 7,
    }
