# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Running normalization utilities for training rollouts."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import Tensor, nn

from inventory_lab.distributed import allreduce_sum

try:
    from torchrl.envs.transforms import ClipTransform, Compose, Transform
except ImportError as exc:  # pragma: no cover - exercised only without optional extra.
    raise ImportError(
        "TorchRL normalization transforms require the optional dependency extra: "
        "`uv run --directory inventory-lab --extra torchrl ...` or `pip install inventory-lab[torchrl]`."
    ) from exc

RUNNING_MEAN_STD_EPS = 1e-8


class RunningMeanStd(nn.Module):
    """Cumulative Welford running mean and variance statistics.

    ``feature_ndim=1`` tracks one statistic per feature over leading batch
    dimensions. ``feature_ndim=0`` flattens the whole input and tracks one
    scalar statistic.
    """

    def __init__(
        self,
        *,
        feature_ndim: int,
        eps: float = RUNNING_MEAN_STD_EPS,
    ) -> None:
        super().__init__()
        if feature_ndim < 0:
            raise ValueError(f"feature_ndim must be non-negative, got {feature_ndim}.")
        self.feature_ndim = int(feature_ndim)
        self.eps = float(eps)
        self.mean: Tensor
        self.var: Tensor
        self.count: Tensor
        self.initialized: Tensor
        self.register_buffer("mean", torch.empty(0, dtype=torch.float32))
        self.register_buffer("var", torch.empty(0, dtype=torch.float32))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))
        self.register_buffer("initialized", torch.zeros((), dtype=torch.bool))
        # Serialized truth remains the tensor; lifecycle boundaries reconstruct
        # this host flag so warmed calls never read a device scalar.
        self._ready = False

    def _load_from_state_dict(
        self,
        state_dict: Mapping[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # Statistic shape is lazy. Direct module loads must work without a
        # dummy update (and without discarding loaded values on the next call).
        for name in ("mean", "var"):
            value = state_dict.get(prefix + name)
            if isinstance(value, Tensor):
                current = getattr(self, name)
                setattr(self, name, torch.empty(value.shape, dtype=current.dtype, device=current.device))
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._ready = bool(self.initialized.item())

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> RunningMeanStd:
        # PyTorch leaves this tensor-conversion lifecycle method untyped.
        apply = cast(Callable[[Callable[[Tensor], Tensor], bool], nn.Module], super()._apply)
        apply(fn, recurse)
        # Module moves preserve values, including the serialized readiness flag.
        # Reconstruct only at this setup boundary, never in a warmed call.
        self._ready = bool(self.initialized.item())
        return self

    def ensure_initialized(self, value: Tensor) -> None:
        """Allocate statistic tensors on the same device as ``value``."""
        shape = self.stat_shape(value)
        if self._ready and tuple(self.mean.shape) == shape:
            if self.mean.device != value.device:
                self.to(device=value.device)
            return
        self.mean = torch.zeros(shape, dtype=torch.float32, device=value.device)
        self.var = torch.ones(shape, dtype=torch.float32, device=value.device)
        self.count = torch.zeros((), dtype=torch.float64, device=value.device)
        self.initialized = torch.ones((), dtype=torch.bool, device=value.device)
        self._ready = True

    def update(self, value: Tensor) -> None:
        """Merge one batch into the cumulative statistics."""
        self.ensure_initialized(value)
        batch_mean, batch_var, batch_count = self.batch_stats(value)
        old_count = self.count.to(dtype=batch_mean.dtype)
        total_count = self.count + batch_count
        total_count_f = total_count.clamp_min(1.0).to(dtype=batch_mean.dtype)
        batch_count_f = batch_count.to(dtype=batch_mean.dtype)

        delta = batch_mean - self.mean
        new_mean = self.mean + delta * batch_count_f / total_count_f
        old_m2 = self.var * old_count
        batch_m2 = batch_var * batch_count_f
        cross_m2 = delta.pow(2) * old_count * batch_count_f / total_count_f
        new_var = (old_m2 + batch_m2 + cross_m2) / total_count_f

        # Empty global contributions preserve even the initial unit variance.
        # Safe denominators keep the unused branch finite on an empty first call.
        has_samples = batch_count > 0
        self.mean.copy_(torch.where(has_samples, new_mean, self.mean))
        self.var.copy_(torch.where(has_samples, new_var.clamp_min(0.0), self.var))
        self.count.copy_(total_count)

    def normalize(self, value: Tensor) -> Tensor:
        """Return ``value`` normalized by the current statistics."""
        self.ensure_initialized(value)
        mean = self.mean.to(device=value.device, dtype=value.dtype)
        var = self.var.to(device=value.device, dtype=value.dtype)
        return (value - mean) / (var.sqrt() + self.eps)

    def stat_shape(self, value: Tensor) -> tuple[int, ...]:
        if self.feature_ndim == 0:
            return ()
        if value.ndim < self.feature_ndim:
            raise ValueError(
                f"{self}: value shape {tuple(value.shape)} has fewer dims than "
                f"feature_ndim={self.feature_ndim}."
            )
        return tuple(value.shape[-self.feature_ndim :])

    def batch_stats(self, value: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return DDP-combined mean, variance, and count for one batch."""
        data = value.detach().float()
        samples = data.reshape(-1) if self.feature_ndim == 0 else data.reshape(-1, *self.stat_shape(data))
        local_sum = samples.sum(dim=0)
        local_count = torch.full(
            (), samples.shape[0],
            dtype=torch.float64,
            device=data.device,
        )

        global_sum = allreduce_sum(local_sum)
        global_count = allreduce_sum(local_count)
        # Only the divisor is clamped: callers need the actual count so an
        # empty global batch cannot change cumulative statistics.
        count = global_count.clamp_min(1.0).to(dtype=global_sum.dtype)
        mean = global_sum / count
        # Center around the count-weighted global mean before squaring.
        # E[x²] - E[x]² loses small variances at large float32 offsets.
        local_m2 = (samples - mean).square().sum(dim=0)
        global_m2 = allreduce_sum(local_m2)
        var = global_m2 / count
        return mean.to(dtype=self.mean.dtype), var.to(dtype=self.var.dtype), global_count


class RunningMeanStdTransform(Transform):  # type: ignore[misc]
    """Normalize TensorDict entries with cumulative Welford statistics."""

    def __init__(
        self,
        *,
        in_keys: list[str],
        out_keys: list[str] | None = None,
        feature_ndim: int,
        eps: float = RUNNING_MEAN_STD_EPS,
    ) -> None:
        super().__init__(in_keys=in_keys, out_keys=out_keys or in_keys)
        if len(self.in_keys) != len(self.out_keys):
            raise ValueError("in_keys and out_keys must have the same length.")
        self.stats = RunningMeanStd(feature_ndim=feature_ndim, eps=eps)
        self.frozen = False

    @property
    def feature_ndim(self) -> int:
        return self.stats.feature_ndim

    @feature_ndim.setter
    def feature_ndim(self, value: int) -> None:
        self.stats.feature_ndim = int(value)

    @property
    def eps(self) -> float:
        return self.stats.eps

    @eps.setter
    def eps(self, value: float) -> None:
        self.stats.eps = float(value)

    @property
    def mean(self) -> Tensor:
        return self.stats.mean

    @mean.setter
    def mean(self, value: Tensor) -> None:
        self.stats.mean = value

    @property
    def var(self) -> Tensor:
        return self.stats.var

    @var.setter
    def var(self, value: Tensor) -> None:
        self.stats.var = value

    @property
    def count(self) -> Tensor:
        return self.stats.count

    @count.setter
    def count(self, value: Tensor) -> None:
        self.stats.count = value

    @property
    def initialized(self) -> Tensor:
        return self.stats.initialized

    @initialized.setter
    def initialized(self, value: Tensor) -> None:
        self.stats.initialized = value
        self.stats._ready = bool(value.item())

    def _call(self, next_tensordict: TensorDictBase) -> TensorDictBase:
        return self._normalize_tensordict(next_tensordict)

    def _step(
        self,
        tensordict: TensorDictBase,
        next_tensordict: TensorDictBase,
    ) -> TensorDictBase:
        return self._normalize_tensordict(next_tensordict)

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        return self._normalize_tensordict(tensordict)

    def freeze(self) -> RunningMeanStdTransform:
        self.frozen = True
        return self

    def unfreeze(self) -> RunningMeanStdTransform:
        self.frozen = False
        return self

    def _normalize_tensordict(self, tensordict: TensorDictBase) -> TensorDictBase:
        for in_key, out_key in zip(self.in_keys, self.out_keys, strict=True):
            value = tensordict.get(in_key, default=None)
            if value is None:
                if self.missing_tolerance:
                    continue
                raise KeyError(f"{self}: '{in_key}' not found in tensordict {tensordict}")
            if not isinstance(value, Tensor):
                raise TypeError(
                    f"{self}: expected tensor for {in_key!r}, "
                    f"got {type(value).__name__}."
                )
            self.stats.ensure_initialized(value)
            if not self.frozen:
                self.stats.update(value)
            tensordict.set(out_key, self.stats.normalize(value))
        return tensordict

    def get_extra_state(self) -> dict[str, Any]:
        return {
            "normalization": "running_mean_std",
            "in_keys": tuple(str(key) for key in self.in_keys),
            "out_keys": tuple(str(key) for key in self.out_keys),
            "feature_ndim": self.feature_ndim,
            "eps": self.eps,
            "frozen": self.frozen,
            "initialized": self.initialized.detach(),
            "mean": self.mean.detach(),
            "var": self.var.detach(),
            "count": self.count.detach(),
        }

    def set_extra_state(self, state: Mapping[str, Any]) -> None:
        self.feature_ndim = int(state.get("feature_ndim", self.feature_ndim))
        self.eps = float(state.get("eps", self.eps))
        self.frozen = bool(state.get("frozen", self.frozen))
        initialized = state.get("initialized", torch.tensor(False))
        self.initialized = torch.as_tensor(initialized, dtype=torch.bool).reshape(())
        mean = state.get("mean")
        var = state.get("var")
        count = state.get("count")
        if mean is not None:
            self.mean = torch.as_tensor(mean, dtype=torch.float32)
        if var is not None:
            self.var = torch.as_tensor(var, dtype=torch.float32)
        if count is not None:
            self.count = torch.as_tensor(count, dtype=torch.float64).reshape(())


def normalize_and_clip_transform_from_state(
    state: Mapping[str, Any] | None,
    *,
    in_key: str,
    feature_ndim: int,
    device: torch.device,
) -> nn.Module | None:
    """Build a frozen normalization/clip transform stack from saved state."""
    if not isinstance(state, Mapping):
        return None
    transforms: list[nn.Module] = []
    normalizer = _running_mean_std_transform_from_state(
        state.get("running_mean_std"),
        in_key=in_key,
        feature_ndim=feature_ndim,
        device=device,
    )
    if normalizer is not None:
        transforms.append(normalizer)
    clip = _clip_transform_from_state(state.get("clip"), in_key=in_key, device=device)
    if clip is not None:
        transforms.append(clip)
    if not transforms:
        return None
    if len(transforms) == 1:
        return transforms[0]
    return cast(nn.Module, Compose(*transforms))


def _running_mean_std_transform_from_state(
    state: Any,
    *,
    in_key: str,
    feature_ndim: int,
    device: torch.device,
) -> RunningMeanStdTransform | None:
    if not isinstance(state, Mapping):
        return None
    mean = _optional_tensor(state.get("mean"), device=device, dtype=torch.float32)
    var = _optional_tensor(state.get("var"), device=device, dtype=torch.float32)
    if mean is None or var is None:
        return None
    count = _optional_tensor(state.get("count"), device=device, dtype=torch.float64)
    if count is None:
        count = torch.zeros((), dtype=torch.float64, device=device)
    transform = RunningMeanStdTransform(
        in_keys=[in_key],
        feature_ndim=feature_ndim,
        eps=float(state.get("eps", RUNNING_MEAN_STD_EPS)),
    )
    transform.mean = mean
    transform.var = var
    transform.count = count.reshape(())
    transform.initialized = torch.ones((), dtype=torch.bool, device=device)
    transform.freeze()
    return transform


def _clip_transform_from_state(
    state: Any,
    *,
    in_key: str,
    device: torch.device,
) -> ClipTransform | None:
    if not isinstance(state, Mapping):
        return None
    low = _optional_tensor(state.get("low"), device=device, dtype=torch.float32)
    high = _optional_tensor(state.get("high"), device=device, dtype=torch.float32)
    if low is None and high is None:
        return None
    return ClipTransform(in_keys=[in_key], low=low, high=high)


def _optional_tensor(
    value: Any,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype)
    return torch.as_tensor(value, dtype=dtype, device=device)


__all__ = [
    "RUNNING_MEAN_STD_EPS",
    "RunningMeanStd",
    "RunningMeanStdTransform",
    "normalize_and_clip_transform_from_state",
]
