"""Compose store action-value calibration with exported supply/store policies."""

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, TypedDict

import torch
from inventory_lab.evaluation import PolicyObservation
from inventory_lab.graph.types import CompiledGraph
from torch import Tensor

from .calibration_parent import load_policy as load_parent


class CalibrationSettings(TypedDict):
    """Frozen fast/medium cohort corrections, ordered by speed then economics."""

    price: list[float]
    setup: list[float]
    model_scale: float


class _StoreOwner(Protocol):
    """Table attributes required by the calibrated pair-allocation wrapper."""

    graph: CompiledGraph
    model_speed: Tensor
    model_holding: Tensor
    model_index: Tensor | None
    model_mean: Tensor
    step_days: float
    settings: Mapping[str, object]


class _PairAllocator(Protocol):
    """Allocate table choices while preserving the parent's request dimensions."""

    def __call__(
        self,
        base: Tensor,
        valid: Tensor,
        quantities: Tensor,
        values: Tensor,
        source_offer: Tensor,
        day: int,
    ) -> Tensor:
        """Return feasible flat requests from batch/item/action choice tensors."""
        ...


def _coefficients(value: object, name: str) -> list[float]:
    """Validate and normalize one JSON vector of six finite coefficients."""
    if not isinstance(value, list) or len(value) != 6:
        raise ValueError(f"Expected six finite frozen {name} coefficients")
    coefficients = []
    for item in value:
        if (
            not isinstance(item, (int, float))
            or abs(item) > torch.finfo(torch.float32).max
            or not math.isfinite(item)
        ):
            raise ValueError(f"Expected six finite frozen {name} coefficients")
        coefficients.append(float(item))
    return coefficients


def _read_settings(path: Path) -> CalibrationSettings:
    """Read a frozen calibration mapping and reject invalid numerical inputs."""
    settings = json.loads(path.read_text())
    if not isinstance(settings, dict):
        raise ValueError("Calibration settings must be a JSON object")
    scale = settings.get("model_scale")
    if not isinstance(scale, (int, float)) or not math.isfinite(scale):
        raise ValueError("Model scaling exponent must be finite")
    return {
        "price": _coefficients(settings.get("price"), "price"),
        "setup": _coefficients(settings.get("setup"), "setup"),
        "model_scale": float(scale),
    }


class CalibratedAllocator:
    """Adjust approximate action values while preserving resource feasibility."""

    def __init__(
        self,
        owner: _StoreOwner,
        allocator: _PairAllocator,
        settings: CalibrationSettings,
    ) -> None:
        """Keep the table owner and allocator; reject unsupported quantity scaling.

        Model scaling recovers the public mean from the first positive order
        choice. A nonunit quantity scale would change that recovered mean and
        would differ from the original resource-calibration policy.
        """
        self.owner = owner
        self.allocator = allocator
        device = owner.graph.device
        self.price = torch.as_tensor(settings["price"], device=device)[None]
        self.setup = torch.as_tensor(settings["setup"], device=device)[None]
        self.scale = float(settings["model_scale"])
        quantity_scale = owner.settings.get("quantity_scale", 1.0)
        if self.scale != 0.0 and quantity_scale != 1.0:
            raise ValueError(
                "Model calibration requires quantity_scale=1 when model_scale is nonzero"
            )

    def __call__(
        self,
        base: Tensor,
        valid: Tensor,
        quantities: Tensor,
        values: Tensor,
        source_offer: Tensor,
        day: int,
    ) -> Tensor:
        """Calibrate batch/item/choice values without mutating the input tensor.

        Quantities are physical units; price is CU/unit and setup is CU per
        positive order. Slow-item values pass through unchanged. The wrapped
        allocator retains ownership of resource feasibility.
        """
        owner = self.owner
        model_index = owner.model_index
        if model_index is None:
            raise RuntimeError("Store models must be initialized before allocation")
        speed = owner.model_speed[model_index]
        holding = owner.model_holding[model_index]
        economic = torch.where(holding < 0.06, 0, torch.where(holding < 0.1, 1, 2))
        group = (speed * 3 + economic).clamp(0, 5).long()
        batch = values.shape[0]
        price = self.price.expand(batch, -1).gather(1, group) * (speed < 2)
        setup = self.setup.expand(batch, -1).gather(1, group) * (speed < 2)
        mean = quantities[..., 1] / owner.step_days
        factor = (mean / owner.model_mean[model_index]).pow(self.scale)
        factor = torch.where(speed < 2, factor, 1.0)
        calibrated = values * factor[..., None]
        calibrated += price[..., None] * quantities
        calibrated += setup[..., None] * (quantities > 0)
        return self.allocator(base, valid, quantities, calibrated, source_offer, day)


class CalibratedPolicy:
    """Wrap any exported table-based store stack with fixed economic corrections."""

    def __init__(self, directory: Path) -> None:
        """Validate frozen six-cohort values and load all parent inference assets."""
        self.parent = load_parent(directory)
        self.settings = _read_settings(directory / "resource.json")

    def reset(self, context: Mapping[str, object]) -> None:
        """Reset physical history and wrap each independent store allocator once."""
        self.parent.reset(context)
        child = self.parent
        count = 0
        while child is not None:
            allocator = getattr(child, "allocator", None)
            if allocator is not None:
                child.allocator = CalibratedAllocator(child, allocator, self.settings)
                count += 1
            child = getattr(child, "parent", None)
        if not count:
            raise ValueError("Calibration requires a store policy with pair allocation")

    def act(self, observation: PolicyObservation) -> Tensor:
        """Return the parent mapping with calibrated, native-feasible allocations."""
        return self.parent.act(observation)


def load_policy(directory: Path) -> CalibratedPolicy:
    """Reconstruct the complete, batch-independent calibrated policy."""
    return CalibratedPolicy(directory)
