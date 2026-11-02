# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent native planning samplers with stable scenario-prefix identities."""

import hashlib
from dataclasses import dataclass

import numpy as np
import torch
from inventory_lab.config.scenario import ScenarioComponents
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.state import SimState


def planning_key(
    master: int, episode: int, day: int, scenario: int, stream: str
) -> int:
    """Hash policy-owned counters; never consume an evaluator seed or RNG."""
    payload = f"stochastic-lp-v1:{master}:{episode}:{day}:{scenario}:{stream}"
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "little") & (
        (1 << 63) - 1
    )


@dataclass(frozen=True)
class ScenarioBank:
    """Joint paths: demand [S,H,R,K], integer edge delays [S,H,E]."""

    demand: np.ndarray
    delays: np.ndarray
    probabilities: np.ndarray
    identity: str


class PlanningSampler:
    """Construct separate public samplers from public known scenario laws."""

    def __init__(self, components: ScenarioComponents) -> None:
        """Freeze the supported target distribution and its correlation scope."""
        scenario = components.scenario
        if scenario.demand.family != "negative_binomial":
            raise ValueError("This experiment requires native negative-binomial demand")
        if (
            scenario.lead_time.family != "categorical"
            or scenario.lead_time.sampling_scope != "edge_day"
        ):
            raise ValueError("This experiment requires categorical edge/day lead times")
        self.demand = DemandSampler(scenario.demand, components.graph, "cpu")
        self.lead = LeadTimeModule(scenario.lead_time, components.graph, "cpu")
        self.distribution = {
            "scenario_digest": scenario.digest,
            "demand": scenario.demand.model_dump(mode="json"),
            "lead_time": scenario.lead_time.model_dump(mode="json"),
        }

    def validate_forecasts(self, state: SimState, environment: int) -> None:
        """Reject stale known-distribution sampling under changed forecasts."""
        if state.policy_inputs is None:
            raise ValueError("Missing policy inputs")
        inputs = state.policy_inputs
        for actual, expected in (
            (inputs.demand_forecast.mu[environment], self.demand.mu),
            (inputs.demand_forecast.sigma[environment], self.demand.sigma),
            (inputs.lead_time_forecast.mu[environment], self.lead.mu_e),
            (inputs.lead_time_forecast.sigma[environment], self.lead.sigma_e),
        ):
            if not torch.equal(actual.cpu(), expected):
                raise ValueError(
                    "Forecast moments differ from frozen native planning law"
                )

    def sample(
        self, master: int, episode: int, day: int, count: int, horizon: int
    ) -> ScenarioBank:
        """Sample complete paths; prefixes are unchanged by N, H or worker sharding."""
        demands, delays = [], []
        for scenario in range(count):
            demand_generator = torch.Generator().manual_seed(
                planning_key(master, episode, day, scenario, "demand")
            )
            lead_generator = torch.Generator().manual_seed(
                planning_key(master, episode, day, scenario, "lead")
            )
            demands.append(
                torch.stack(
                    [
                        self.demand.sample(1, generator=demand_generator)[0]
                        for _ in range(horizon)
                    ]
                ).numpy()
            )
            delays.append(
                torch.stack(
                    [
                        self.lead.sample_edge_day(1, generator=lead_generator)[0][0]
                        for _ in range(horizon)
                    ]
                ).numpy()
            )
        demand_array = np.stack(demands).astype(np.float64)
        delay_array = np.stack(delays)
        probabilities = np.full(count, 1 / count, dtype=np.float64)
        digest = hashlib.sha256()
        for array in (demand_array, delay_array, probabilities):
            digest.update(str(array.shape).encode())
            digest.update(array.tobytes())
        return ScenarioBank(
            demand_array, delay_array, probabilities, digest.hexdigest()
        )
