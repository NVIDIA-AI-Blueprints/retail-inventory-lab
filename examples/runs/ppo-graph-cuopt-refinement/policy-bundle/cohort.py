# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Past-shipment belief filter; no native arrival buckets or future draws.

The configured edge/day delay is shared by a lane's SKUs. A completed receipt
vector may identify which of at most four eligible historical cohorts arrived.
Ambiguous observations fall back to a stationary residual-lead prior. This is
an information estimator, not a simulator or a source-availability override.
"""

import itertools
import json
from pathlib import Path

import torch

from .information import business_view


def setup(p):
    """Build the recorded edge-day lead-time prior and cohort support masks."""
    asset = json.loads(
        (Path(__file__).parent / "assets" / "lead-support.json").read_text()
    )
    assert asset["scope"] == "edge_day"
    g = p.graph
    H = asset["max_lead"]
    pmf = torch.zeros(g.num_edges, H, device=g.device)
    for key, index in g.edge_id_to_idx.items():
        for day, prob in asset["probabilities"][key].items():
            pmf[index, int(day) - 1] = prob
    assert bool(torch.allclose(pmf.sum(1), torch.ones(g.num_edges, device=g.device)))
    supports = [torch.nonzero(row).flatten().tolist() for row in pmf]
    width = max(map(len, supports))
    assert width <= 4
    p.cohort_age_index = torch.tensor(
        [row + [0] * (width - len(row)) for row in supports], device=g.device
    )
    p.cohort_support_valid = torch.tensor(
        [[True] * len(row) + [False] * (width - len(row)) for row in supports],
        device=g.device,
    )
    p.cohort_bits = torch.tensor(
        list(itertools.product([0, 1], repeat=width)),
        device=g.device,
        dtype=torch.int64,
    )
    hazard = torch.zeros(g.num_edges, H, 3, device=g.device)
    for age in range(H):
        denominator = pmf[:, age:].sum(1).clamp_min(1e-12)
        for j, days in enumerate([1, 3, 7]):
            hazard[:, age, j] = pmf[:, age : min(H, age + days)].sum(1) / denominator
    lengths = torch.arange(1, H + 1, device=g.device)
    mean = (pmf * lengths).sum(1)
    prior = torch.stack(
        [(pmf * lengths.clamp_max(days)).sum(1) / mean for days in [1, 3, 7]], -1
    )
    p.cohort_hazard = hazard
    p.cohort_prior = prior
    p.cohort_H = H
    p.cohort_sku_weights = torch.arange(
        1, g.num_skus + 1, device=g.device, dtype=torch.int64
    )


def pending(p, state):
    """Infer pending shipment cohorts from observed receipts, with prior fallback."""
    st = business_view(state)
    pipeline = st.pipeline[..., 0]
    accepted = st.realized_shipments
    B, E, K = pipeline.shape
    H = p.cohort_H
    if p.cohort_shipments is None:
        shipments = torch.zeros(B, E, H, K, device=pipeline.device)
        known = (pipeline == 0).all(-1)
    else:
        receipts = p.cohort_pipeline + accepted - pipeline
        candidates = p.cohort_shipments.gather(
            2, p.cohort_age_index[None, :, :, None].expand(B, -1, -1, K)
        )
        integral = (receipts == receipts.round()).all(-1) & (receipts >= 0).all(-1)
        integer = candidates.to(torch.int64)
        received = receipts.round().to(torch.int64)
        mass = integer.sum(-1)
        moment = (integer * p.cohort_sku_weights).sum(-1)
        active = (mass > 0) & p.cohort_support_valid[None]
        mass_options = (mass[:, :, None, :] * p.cohort_bits[None, None]).sum(-1)
        moment_options = (moment[:, :, None, :] * p.cohort_bits[None, None]).sum(-1)
        admissible = ~(p.cohort_bits[None, None].bool() & ~active[:, :, None, :]).any(
            -1
        )
        matches = (
            (mass_options == received.sum(-1)[..., None])
            & (moment_options == (received * p.cohort_sku_weights).sum(-1)[..., None])
            & admissible
        )
        index = matches.to(torch.int64).argmax(-1)
        bits = p.cohort_bits[index]
        matched = (candidates * bits[..., None]).sum(2)
        unique = (
            (matches.sum(-1) == 1)
            & (matched == receipts).all(-1)
            & integral
            & p.cohort_known
        )
        removal = torch.zeros(B, E, H, device=pipeline.device, dtype=torch.int64)
        removal.scatter_add_(2, p.cohort_age_index[None].expand(B, -1, -1), bits)
        remaining = p.cohort_shipments * (removal == 0)[..., None]
        unique &= (remaining[:, :, -1] == 0).all(-1)
        shipments = torch.zeros_like(remaining)
        shipments[:, :, 1:] = remaining[:, :, :-1]
        shipments *= unique[:, :, None, None]
        shipments[:, :, 0] = accepted
        known = unique | (pipeline == accepted).all(-1)
        shipments *= known[:, :, None, None]
    forecasts = torch.einsum("behk,ehd->bekd", shipments, p.cohort_hazard)
    fallback = pipeline[..., None] * p.cohort_prior[None, :, None, :]
    forecasts = torch.where(known[:, :, None, None], forecasts, fallback)
    return (shipments, known, forecasts)


def features(p, state):
    """Build causal cohort observations from inventory and observed shipment history."""
    st = business_view(state)
    _, _, forecast = pending(p, st)
    _, _, Q, _, _ = p.parent.compute_reorder_levels(st)
    result = []
    for j in range(3):
        by_destination = p.grouped_sum(forecast[:, p.e, p.k, j], p.destination_groups)
        result.append(
            torch.einsum(
                "bd,dg->bg", by_destination / Q.clamp_min(1.0), p.speed_weights
            )
        )
    return torch.stack(result, -1).clamp(-10, 10).flatten(1)


def commit(p, state):
    """Retain the current observed pipeline and inferred cohorts for the next decision."""
    st = business_view(state)
    shipments, known, _ = pending(p, st)
    p.cohort_shipments = shipments
    p.cohort_known = known
    p.cohort_pipeline = st.pipeline[..., 0].clone()
