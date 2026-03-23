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
def small_batch_size() -> int:
    return 4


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
