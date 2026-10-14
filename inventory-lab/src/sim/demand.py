# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Demand sampler module.

GPU-side stochastic sampler for exogenous retail demand.

Normal sampling implements equation (D) from docs/math_appendix.md A.4:

    D_{n,k,t} = max(0, round(Normal(mu, sigma)))

Negative-binomial sampling uses the Gamma-Poisson mixture in A.4.
Output tensor shape: (B, N_ret, K) float32, non-negative integer values.

MDP element: exogenous information (W) -- demand process.
"""

from __future__ import annotations

import logging

import torch
from torch import Tensor

from inventory_lab.config.demand import ActualDemandConfig
from inventory_lab.graph.types import CompiledGraph

logger = logging.getLogger(__name__)


class DemandSampler:
    """Device-side Normal or negative-binomial demand sampler.

    Normal demand uses projected/clipped draws from equation (D) in A.4.
    Negative-binomial demand uses its unprojected Gamma-Poisson count mixture.

    Parameters
    ----------
    config:
        Validated scenario-owned actual demand configuration.
    graph:
        Compiled graph. Used to resolve retailer node names to tensor indices
        and to determine N_ret.
    device:
        PyTorch device for all tensors.
    """

    def __init__(
        self,
        config: ActualDemandConfig,
        graph: CompiledGraph,
        device: torch.device | str,
    ) -> None:
        self._device = torch.device(device)
        self._config = config

        # Build name -> retailer_idx mapping from graph.
        # Retailer indices are 0..N_ret-1 in ascending node-index order.
        retailer_node_indices: list[int] = torch.where(graph.retailer_mask)[0].tolist()
        name_to_ret_idx: dict[str, int] = {
            graph.node_idx_to_name[node_idx]: ret_idx
            for ret_idx, node_idx in enumerate(retailer_node_indices)
        }

        N_ret = len(retailer_node_indices)
        K = graph.num_skus

        # Build mu and sigma tensors of shape (N_ret, K).
        # Scalar node parameters apply to every SKU at that node.
        mu = torch.zeros(N_ret, K, dtype=torch.float32, device=self._device)
        sigma = torch.zeros(N_ret, K, dtype=torch.float32, device=self._device)

        for node_name, params in config.target_nodes.items():
            if node_name not in name_to_ret_idx:
                raise ValueError(
                    f"Demand config target node '{node_name}' not found in "
                    f"graph retailer nodes: {list(name_to_ret_idx)}"
                )
            ret_idx = name_to_ret_idx[node_name]
            if params.per_sku is not None:
                for sku_id, sku_params in params.per_sku.items():
                    sku_idx = graph.sku_id_to_idx.get(int(sku_id))
                    if sku_idx is None:
                        raise ValueError(
                            f"Demand config target node '{node_name}' has unknown "
                            f"sku_id '{sku_id}'. Valid sku_ids: {sorted(graph.sku_id_to_idx)}"
                        )
                    mu[ret_idx, sku_idx] = sku_params.mean
                    sigma[ret_idx, sku_idx] = sku_params.std
            else:
                if params.mean is None or params.std is None:
                    raise ValueError(
                        f"Demand config target node '{node_name}' must define "
                        "scalar mean/std or per_sku parameters."
                    )
                mu[ret_idx, :] = params.mean
                sigma[ret_idx, :] = params.std

        if not bool(torch.isfinite(mu).all()) or not bool(torch.isfinite(sigma).all()):
            raise ValueError("configured demand moments must contain only finite float32 values")
        if not bool((mu >= 0).all()) or not bool((sigma >= 0).all()):
            raise ValueError("configured demand moments must contain only nonnegative values")
        if not bool((sigma[mu == 0] == 0).all()):
            raise ValueError("configured demand sigma must be zero wherever mu is zero")

        self._gamma_shape: Tensor | None = None
        self._gamma_scale: Tensor | None = None
        if config.family == "negative_binomial":
            active = mu > 0
            variance = sigma.square()
            excess = variance - mu
            shape = mu.square() / excess
            scale = excess / mu
            for name, values in (("variance", variance), ("shape", shape), ("scale", scale)):
                if not bool((torch.isfinite(values[active]) & (values[active] > 0)).all()):
                    raise ValueError(f"negative_binomial {name} must be finite positive float32")
            # Omitted pairs retain zero demand. Valid dummy shapes avoid invalid
            # Gamma inputs; their scale zero makes the Poisson draw exactly zero.
            self._gamma_shape = torch.where(active, shape, 1.0)
            self._gamma_scale = torch.where(active, scale, 0.0)

        self._mu = mu  # (N_ret, K)
        self._sigma = sigma  # (N_ret, K)
        self._N_ret = N_ret
        self._K = K

        # Warn if integer projection deviates from the canonical contract
        # (math_appendix.md equation D specifies nearest-integer rounding).
        if config.integer_projection != "round":
            logger.warning(
                "Demand integer_projection='%s' deviates from the canonical "
                "contract (math_appendix.md eq. D specifies 'round'). "
                "Baseline/regression comparisons may not be valid.",
                config.integer_projection,
            )

    @property
    def mu(self) -> Tensor:
        """Normal mean parameters or actual count means, shape (N_ret, K)."""
        return self._mu

    @property
    def sigma(self) -> Tensor:
        """Normal std parameters or actual count std, shape (N_ret, K)."""
        return self._sigma

    def sample(
        self,
        batch_size: int,
        generator: torch.Generator | None = None,
        out: Tensor | None = None,
    ) -> Tensor:
        """Sample demand for one period across *batch_size* environments.

        Sample the configured actual family with its explicit RNG stream.

        Parameters
        ----------
        batch_size:
            Number of parallel environments (B).
        generator:
            Optional RNG generator for reproducible sampling.  Passing the
            same seeded generator on successive calls reproduces the same
            trajectory.

        Returns
        -------
        Tensor, shape (B, N_ret, K), dtype float32
            Non-negative integer demand values stored as float32 for direct
            use in arithmetic with inventory tensors.
        """
        # Allocate (B, N_ret, K) and fill with standard normal samples
        # (or reuse a caller-supplied scratch buffer).
        expected_shape = (batch_size, self._N_ret, self._K)
        if out is not None:
            assert out.shape == expected_shape and out.dtype == torch.float32, (
                f"out buffer shape/dtype mismatch: got {tuple(out.shape)}/{out.dtype},"
                f" expected {expected_shape}/float32"
            )
            raw = out
        else:
            raw = torch.empty(
                *expected_shape,
                dtype=torch.float32,
                device=self._device,
            )
        if self._config.family == "negative_binomial":
            assert self._gamma_shape is not None and self._gamma_scale is not None
            # Torch's Gamma distribution has no generator argument. Keep its
            # generator-aware primitive local to this actual-process module.
            rates = torch._standard_gamma(
                self._gamma_shape.expand(expected_shape), generator=generator,
            )
            raw.copy_(rates).mul_(self._gamma_scale.unsqueeze(0))
            # Return separate storage, as in the Normal scratch-buffer contract.
            return torch.poisson(raw, generator=generator)

        raw.normal_(mean=0.0, std=1.0, generator=generator)

        # Scale and shift: raw = mu + sigma * z
        raw.mul_(self._sigma.unsqueeze(0)).add_(self._mu.unsqueeze(0))

        # Project to non-negative integers per equation (D).
        raw.clamp_(min=0.0)
        proj = self._config.integer_projection
        if proj == "round":
            return raw.round()
        elif proj == "floor":
            return raw.floor()
        else:  # ceil
            return raw.ceil()


__all__ = ["DemandSampler"]
