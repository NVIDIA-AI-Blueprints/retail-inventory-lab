"""YAML-to-Ray Tune search space builder.

Converts ``TuningConfig.search_space`` (a dict of ``SearchDimension``
objects) into a Ray Tune search space dictionary suitable for passing
to ``tune.run()`` or ``tune.Tuner()``.

Ray Tune is imported lazily so the module can be imported without
``ray[tune]`` installed (validation-only use cases).
"""

from __future__ import annotations

from typing import Any

from inventory_lab.config.tuning import SearchDimension


def build_search_space(dimensions: dict[str, SearchDimension]) -> dict[str, Any]:
    """Convert validated search dimensions to Ray Tune sampling objects.

    Parameters
    ----------
    dimensions:
        Mapping of dotted config paths to ``SearchDimension`` objects.

    Returns
    -------
    Dictionary with the same keys, values replaced by Ray Tune samplers
    (e.g. ``tune.loguniform(1e-5, 1e-2)``).

    Raises
    ------
    ImportError
        If ``ray.tune`` is not installed.
    ValueError
        If an unknown dimension type is encountered.
    """
    from ray import tune

    space: dict[str, Any] = {}
    for key, dim in dimensions.items():
        space[key] = _dimension_to_sampler(dim, tune)
    return space


def _dimension_to_sampler(dim: SearchDimension, tune: Any) -> Any:
    """Map a single SearchDimension to a Ray Tune sampler."""
    if dim.type == "uniform":
        return tune.uniform(dim.low, dim.high)
    elif dim.type == "loguniform":
        return tune.loguniform(dim.low, dim.high)
    elif dim.type == "choice":
        return tune.choice(dim.values)
    elif dim.type == "grid":
        return tune.grid_search(dim.values)
    elif dim.type == "quniform":
        return tune.quniform(dim.low, dim.high, dim.q)
    elif dim.type == "randint":
        return tune.randint(int(dim.low), int(dim.high))  # type: ignore[arg-type]
    else:
        raise ValueError(f"Unknown search dimension type: {dim.type}")


def apply_overrides(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Apply dotted-path overrides to a nested config dict.

    For example, ``{"training.training.gamma": 0.99}`` sets
    ``base["training"]["training"]["gamma"] = 0.99``.

    Parameters
    ----------
    base:
        Nested config dict (will be deep-copied before modification).
    overrides:
        Flat dict with dotted keys and scalar values.

    Returns
    -------
    Modified copy of ``base``.
    """
    import copy

    result = copy.deepcopy(base)
    for dotted_key, value in overrides.items():
        parts = dotted_key.split(".")
        target = result
        for part in parts[:-1]:
            if not isinstance(target, dict) or part not in target or target[part] is None:
                if isinstance(target, dict):
                    target[part] = {}
                else:
                    raise KeyError(
                        f"Cannot traverse override path '{dotted_key}': "
                        f"intermediate value at '{part}' is not a dict"
                    )
            target = target[part]
        target[parts[-1]] = value
    return result


__all__ = ["apply_overrides", "build_search_space"]
