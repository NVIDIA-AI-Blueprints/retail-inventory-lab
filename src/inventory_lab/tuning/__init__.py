"""Hyperparameter tuning via Ray Tune.

``ray[tune]`` is an optional dependency. Config models are always importable;
the sweep orchestrator and trainable require Ray at runtime.
"""

from .search_space import apply_overrides, build_search_space
from .sweep import SweepResult, load_tuning_config, run_sweep
from .trainable import ppo_trainable

__all__ = [
    "SweepResult",
    "apply_overrides",
    "build_search_space",
    "load_tuning_config",
    "ppo_trainable",
    "run_sweep",
]
