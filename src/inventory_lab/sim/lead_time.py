"""Lead-time module.

GPU-side module that constructs (E, K) lead-time tensors from lead_times/*.yaml
config and optionally samples stochastic lead times per period.

Implements equation (L) from docs/math_appendix.md A.4:

    L_{e,k,t} = clamp(round(Normal(mu, sigma)), 1, L_max)   [stochastic]
    L_{e,k,t} = floor(mu)                                    [fixed]

Resolution order for each edge e:
    1. Edge-group default, keyed by lane_type string from compiled_edges.csv.
    2. Edge-level override from edge_overrides (partial: only provided fields
       override; the rest inherit from the group default).

L_max is computed from the lead-time config as the maximum resolved mean
across all edge-groups and edge-overrides (see docs/data_contract.md).

MDP element: exogenous information (W) -- pipeline delay process.
"""

from __future__ import annotations

import torch
from torch import Tensor

from inventory_lab.config.lead_time import LeadTimeConfig
from inventory_lab.graph.types import LANE_TYPE_MAP, CompiledGraph


def _compute_lmax(config: LeadTimeConfig) -> int:
    """Compute L_max as the maximum mean lead time across all edge-groups and overrides.

    Per docs/data_contract.md: L_max = max mean across all edge-groups and
    edge-overrides in lead_times/*.yaml.

    The configured ``integer_projection`` is applied to the maximum mean
    so that L_max is consistent with the projected lead-time values.
    For example, ``ceil`` with ``mean=2.1`` yields ``L_max=3``, not ``2``.
    """
    import math

    all_means: list[float] = [g.mean for g in config.edge_groups.values()]
    all_means += [o.mean for o in config.edge_overrides.values() if o.mean is not None]
    max_mean = max(all_means)

    proj = config.integer_projection
    if proj == "floor":
        base = math.floor(max_mean)
    elif proj == "ceil":
        base = math.ceil(max_mean)
    else:  # "round"
        base = round(max_mean)

    return max(base, 1)


class LeadTimeModule:
    """Lead-time module: resolves config into (E, K) tensors and samples.

    Supports two modes:
    - ``fixed``: precomputed deterministic (E, K) int64 tensor; ``sample``
      returns the same precomputed tensor for every call.
    - ``stochastic``: samples Normal(mu, sigma), clamps to {1, ..., L_max},
      rounds to int; ``sample`` returns a fresh (B, E, K) int64 tensor.

    Parameters
    ----------
    config:
        Validated LeadTimeConfig loaded from lead_times/*.yaml.
    graph:
        Compiled graph.  Provides ``lane_types`` (E,) and ``edge_id_to_idx``
        to resolve edge-group keys and edge-override IDs.
    device:
        PyTorch device for all tensors.
    """

    def __init__(
        self,
        config: LeadTimeConfig,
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

        lane_types_list: list[int] = graph.lane_types.cpu().tolist()

        mu_list: list[float] = []
        sigma_list: list[float] = []

        for e_idx in range(E):
            lane_str = _lane_int_to_str[lane_types_list[e_idx]]
            group = config.edge_groups[lane_str]

            # Base values from group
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

        # Build (E,) float32 tensors, then broadcast to (E, K)
        mu_vec = torch.tensor(mu_list, dtype=torch.float32, device=self._device)
        sigma_vec = torch.tensor(sigma_list, dtype=torch.float32, device=self._device)

        self._mu_ek: Tensor = mu_vec.unsqueeze(1).expand(E, K).clone()  # (E, K) float32
        self._sigma_ek: Tensor = sigma_vec.unsqueeze(1).expand(E, K).clone()  # (E, K) float32

        # Compute L_max from config (not from the compiled graph).
        self._L_max: int = _compute_lmax(config)

        # Precompute fixed lead times for fixed mode (or rounded mean for stochastic).
        if config.mode == "fixed":
            if config.integer_projection == "floor":
                lt = self._mu_ek.floor().long()
            elif config.integer_projection == "ceil":
                lt = self._mu_ek.ceil().long()
            else:  # "round"
                lt = self._mu_ek.round().long()
        else:
            lt = self._mu_ek.round().long()

        self._lead_times_ek: Tensor = lt.clamp(min=1, max=self._L_max)  # (E, K) int64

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
            Samples Normal(mu, sigma) for each environment independently,
            clamps to {1, ..., L_max}, rounds to integer.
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

        # Stochastic: sample Normal(mu, sigma), project to integer in [1, L_max].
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

        proj = self._config.integer_projection
        if proj == "floor":
            projected = raw.floor()
        elif proj == "ceil":
            projected = raw.ceil()
        else:  # "round"
            projected = raw.round()

        return projected.long().clamp(min=1, max=self._L_max)  # (B, E, K) int64


__all__ = ["LeadTimeModule", "_compute_lmax"]
