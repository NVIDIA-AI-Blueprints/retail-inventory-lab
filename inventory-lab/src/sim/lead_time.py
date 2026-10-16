# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lead-time module.

Device-side module that resolves scenario-owned lead-time parameters
and optionally samples stochastic lead times per period.

Implements equation (L) from docs/lab/math_appendix.md A.4:

    L_{e,k,t} = clamp(project(Normal(mu, sigma)), clamp_min, clamp_max)
    L_{e,k,t} = clamp(project(mu), clamp_min, clamp_max)       [fixed]

Categorical lead times directly sample configured integer days, shared by SKU.

Resolution order for each edge e:
    1. Edge-group default, keyed by lane_type string from compiled_edges.csv.
    2. Edge-level override from edge_overrides (partial: only provided fields
       override; the rest inherit from the group default). Categorical
       overrides replace the complete probability mapping.

An explicit ``clamp_max`` is the pipeline depth ``L_max``. Stochastic models
must author that support. Fixed models may leave it null, in which case the
maximum projected resolved float32 edge mean determines the depth, bounded below by the
effective ``clamp_min``.

MDP element: exogenous information (W) -- pipeline delay process.
"""

from __future__ import annotations

import torch
from torch import Tensor

from inventory_lab.config.lead_time import ActualLeadTimeConfig
from inventory_lab.graph.types import (
    LANE_TYPE_MAP,
    CompiledGraph,
)


def _project(values: Tensor, projection: str) -> Tensor:
    """Apply the configured integer projection without changing dtype."""
    if projection == "floor":
        return values.floor()
    if projection == "ceil":
        return values.ceil()
    return values.round()


def _compute_lmax(config: ActualLeadTimeConfig, resolved_means: Tensor) -> int:
    """Resolve support from actual float32 edge means once at construction.

    Explicit support is authoritative, including for every stochastic model.
    Implicit fixed support uses the same projection as fixed sampling after
    group defaults and per-edge overrides have been resolved.
    """
    if config.clamp_max is not None:
        return config.clamp_max
    if config.mode != "fixed":
        raise ValueError("stochastic lead-time support requires an explicit clamp_max")

    base = int(_project(resolved_means, config.integer_projection).max().item())
    effective_clamp_min = config.clamp_min if config.clamp_min is not None else 1
    return max(base, effective_clamp_min)


class LeadTimeModule:
    """Lead-time module: resolves config into (E, K) tensors and samples.

    Supports two modes:
    - ``fixed``: precomputed deterministic (E, K) int64 tensor; ``sample``
      returns the same precomputed tensor for every call.
    - ``stochastic`` with ``edge_sku_day`` scope: samples independent
      ``Normal(mu, sigma)`` draws with shape ``(B, E, K)``.
    - ``stochastic`` with ``edge_day`` scope: samples once with shape
      ``(B, E)`` and expands the projected integers across SKUs while retaining
      the existing ``(B, E, K)`` public return contract.

    Parameters
    ----------
    config:
        Validated scenario-owned actual lead-time configuration.
    graph:
        Compiled graph.  Provides ``lane_types`` (E,) and ``edge_id_to_idx``
        to resolve edge-group keys and edge-override IDs.
    device:
        PyTorch device for all tensors.
    """

    def __init__(
        self,
        config: ActualLeadTimeConfig,
        graph: CompiledGraph,
        device: torch.device | str,
    ) -> None:
        self._device = torch.device(device)
        self._config = config

        E = graph.num_edges
        K = graph.num_skus

        # Inverse maps for resolution
        _lane_int_to_str: dict[int, str] = {v: k for k, v in LANE_TYPE_MAP.items()}
        _idx_to_edge_id: dict[int, str] = {v: k for k, v in graph.edge_id_to_idx.items()}

        # Host conversions happen once at construction; sampling remains
        # tensorized and device-local.
        lane_types_list: list[int] = graph.lane_types.cpu().tolist()

        mu_list: list[float] = []
        sigma_list: list[float] = []
        pmfs: list[dict[int, float]] = []
        self._categorical_days: Tensor | None = None
        self._categorical_probabilities: Tensor | None = None
        self._categorical_cdf: Tensor | None = None

        for e_idx in range(E):
            lane_str = _lane_int_to_str[lane_types_list[e_idx]]
            group = config.edge_groups[lane_str]

            if config.family == "categorical":
                override = config.edge_overrides.get(_idx_to_edge_id[e_idx])
                pmf = group.probabilities if override is None else override.probabilities
                assert pmf is not None
                pmfs.append({day: probability for day, probability in pmf.items() if probability > 0})
                continue

            # Base values from group
            assert group.mean is not None
            mu_e: float = group.mean
            sigma_e: float = group.std if group.std is not None else 0.0

            # Apply per-edge override (only provided fields are overridden)
            edge_id = _idx_to_edge_id[e_idx]
            if edge_id in config.edge_overrides:
                override = config.edge_overrides[edge_id]
                if override.mean is not None:
                    mu_e = override.mean
                if override.std is not None:
                    sigma_e = override.std

            mu_list.append(mu_e)
            sigma_list.append(sigma_e)

        self._mu_e = torch.tensor(mu_list, dtype=torch.float32, device=self._device)
        self._sigma_e = torch.tensor(sigma_list, dtype=torch.float32, device=self._device)

        if config.family == "categorical":
            width = max(len(pmf) for pmf in pmfs)
            days = torch.ones((E, width), dtype=torch.int64, device=self._device)
            probabilities = torch.zeros((E, width), dtype=torch.float32, device=self._device)
            for index, pmf in enumerate(pmfs):
                entries = sorted(pmf.items())
                days[index, :len(entries)] = torch.tensor(
                    [day for day, _ in entries], dtype=torch.int64, device=self._device,
                )
                probabilities[index, :len(entries)] = torch.tensor(
                    [probability for _, probability in entries], dtype=torch.float32, device=self._device,
                )
            probabilities /= probabilities.sum(dim=1, keepdim=True)
            cdf = probabilities.cumsum(dim=1).clamp(max=1.0)
            for index, pmf in enumerate(pmfs):
                cdf[index, len(pmf) - 1:] = 1.0
            # Resolve the probabilities represented by the sampling thresholds;
            # moments and execution identity describe these same float32 values.
            probabilities = torch.diff(cdf, prepend=torch.zeros_like(cdf[:, :1]), dim=1)
            self._categorical_days = days
            self._categorical_probabilities = probabilities
            self._categorical_cdf = cdf.contiguous()
            days_float = days.float()
            self._mu_e = (days_float * probabilities).sum(dim=1)
            variance = ((days_float - self._mu_e.unsqueeze(1)).square() * probabilities).sum(dim=1)
            self._sigma_e = variance.sqrt()
            if not bool(torch.isfinite(self._mu_e).all() & torch.isfinite(variance).all()):
                raise ValueError("categorical moments must be finite float32")

        self._mu_ek: Tensor = self._mu_e.unsqueeze(1).expand(E, K).clone()
        self._sigma_ek: Tensor = self._sigma_e.unsqueeze(1).expand(E, K).clone()

        # Resolve support after overrides and float32 narrowing, only at setup.
        self._L_max: int = _compute_lmax(config, self._mu_e)

        self._clamp_min = config.clamp_min if config.clamp_min is not None else 1
        self._clamp_max = config.clamp_max if config.clamp_max is not None else self._L_max

        # Precompute fixed lead times for fixed mode (or rounded mean for stochastic).
        lt = (
            _project(self._mu_ek, config.integer_projection)
            if config.mode == "fixed"
            else self._mu_ek.round()
        )

        self._lead_times_ek = lt.clamp(min=self._clamp_min, max=self._clamp_max).long()

    @property
    def L_max(self) -> int:
        """Maximum lead time in periods, derived from the lead-time config."""
        return self._L_max

    @property
    def lead_times_ek(self) -> Tensor:
        """Precomputed (E, K) int64 lead-time tensor.

        For fixed mode: the deterministic lead time for every (edge, SKU) pair.
        For stochastic mode: the rounded mean (reference / fallback value).
        """
        return self._lead_times_ek

    @property
    def mu_ek(self) -> Tensor:
        """Mean lead-time parameters, shape (E, K) float32."""
        return self._mu_ek

    @property
    def sigma_ek(self) -> Tensor:
        """Std-dev lead-time parameters, shape (E, K) float32."""
        return self._sigma_ek

    @property
    def mu_e(self) -> Tensor:
        """Resolved edge-level means, shape ``(E,)`` float32."""
        return self._mu_e

    @property
    def sigma_e(self) -> Tensor:
        """Resolved edge-level standard deviations, shape ``(E,)`` float32."""
        return self._sigma_e

    @property
    def clamp_min(self) -> int:
        """Inclusive minimum realizable lead time."""
        return self._clamp_min

    @property
    def clamp_max(self) -> int:
        """Inclusive maximum realizable lead time and pipeline depth."""
        return self._clamp_max

    def sample_edge_day(
        self,
        batch_size: int,
        generator: torch.Generator | None = None,
        out: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Sample one actual lead time per environment and edge.

        Projection precedes support enforcement. The Boolean result identifies
        projected values outside the configured inclusive support before they
        are clipped. Categorical samples need no projection and return all-false
        clipping flags.
        """
        if self._config.mode != "stochastic" or self._config.sampling_scope != "edge_day":
            raise ValueError("sample_edge_day requires stochastic edge_day sampling scope")

        E = self._mu_e.shape[0]
        expected_shape = (batch_size, E)
        if out is not None:
            assert out.shape == expected_shape and out.dtype == torch.float32, (
                f"out buffer shape/dtype mismatch: got {tuple(out.shape)}/{out.dtype},"
                f" expected {expected_shape}/float32"
            )
            raw = out
        else:
            raw = torch.empty(expected_shape, dtype=torch.float32, device=self._device)

        if self._config.family == "categorical":
            assert self._categorical_days is not None and self._categorical_cdf is not None
            raw.uniform_(generator=generator)
            indices = torch.searchsorted(
                self._categorical_cdf, raw.transpose(0, 1).contiguous(), right=True,
            )
            actual = self._categorical_days.gather(1, indices).transpose(0, 1)
            return actual, torch.zeros_like(actual, dtype=torch.bool)

        raw.normal_(mean=0.0, std=1.0, generator=generator)
        raw.mul_(self._sigma_e.unsqueeze(0)).add_(self._mu_e.unsqueeze(0))
        projected = _project(raw, self._config.integer_projection)
        clipped = (projected < self._clamp_min) | (projected > self._clamp_max)
        actual = projected.clamp(min=self._clamp_min, max=self._clamp_max).long()
        return actual, clipped

    def sample(
        self,
        batch_size: int,
        generator: torch.Generator | None = None,
        out: Tensor | None = None,
    ) -> Tensor:
        """Return lead times for one period.

        For fixed mode:
            Returns the precomputed ``lead_times_ek`` tensor, shape (E, K),
            ignoring *batch_size* and *generator*.  Callers should broadcast
            to (B, E, K) as needed.

        For stochastic mode:
            Samples the selected actual family per environment. Normal draws
            are projected and clipped; categorical days are sampled directly.
            Returns shape (B, E, K) int64.

        Parameters
        ----------
        batch_size:
            Number of parallel environments (B).  Ignored in fixed mode.
        generator:
            Optional RNG generator for reproducible sampling.

        Returns
        -------
        Tensor
            Shape (E, K) int64 for fixed mode, (B, E, K) int64 for stochastic.
        """
        if self._config.mode == "fixed":
            return self._lead_times_ek  # (E, K) int64

        if self._config.sampling_scope == "edge_day":
            E, K = self._mu_ek.shape
            edge_out: Tensor | None = None
            if out is not None:
                if out.shape == (batch_size, E):
                    assert out.dtype == torch.float32, (
                        f"out buffer dtype mismatch: got {out.dtype}, expected float32"
                    )
                    edge_out = out
                else:
                    assert out.shape == (batch_size, E, K) and out.dtype == torch.float32, (
                        f"out buffer shape/dtype mismatch: got {tuple(out.shape)}/{out.dtype},"
                        f" expected {(batch_size, E)}/float32 or "
                        f"{(batch_size, E, K)}/float32"
                    )
                    assert out.is_contiguous(), "legacy edge-day out buffer must be contiguous"
                    edge_out = out.view(-1)[: batch_size * E].view(batch_size, E)
            actual_e, _ = self.sample_edge_day(batch_size, generator=generator, out=edge_out)
            return actual_e.unsqueeze(-1).expand(batch_size, E, K)

        # Legacy stochastic path: independent Normal draws for every (e, k).
        E, K = self._mu_ek.shape
        if out is not None:
            assert out.shape == (batch_size, E, K) and out.dtype == torch.float32, (
                f"out buffer shape/dtype mismatch: got {tuple(out.shape)}/{out.dtype},"
                f" expected {(batch_size, E, K)}/float32"
            )
            raw = out
        else:
            raw = torch.empty(
                batch_size,
                E,
                K,
                dtype=torch.float32,
                device=self._device,
            )
        raw.normal_(mean=0.0, std=1.0, generator=generator)
        raw.mul_(self._sigma_ek.unsqueeze(0)).add_(self._mu_ek.unsqueeze(0))

        projected = _project(raw, self._config.integer_projection)
        return projected.clamp(min=self._clamp_min, max=self._clamp_max).long()


__all__ = [
    "LeadTimeModule",
    "_compute_lmax",
]
