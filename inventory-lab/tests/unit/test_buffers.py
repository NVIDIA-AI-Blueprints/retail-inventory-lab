"""Tests for StepBuffers: pre-allocated scratch tensors.

Validates that StepBuffers.create() produces tensors with correct shapes,
dtypes, and device placement, and that step() with buffers produces
numerically identical results to step() without buffers.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config.demand import ActualDemandConfig
from inventory_lab.config.lead_time import ActualLeadTimeConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.sim.buffers import StepBuffers
from inventory_lab.sim.costs import CostParameters
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.forecast import ForecastMoments
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.policy_inputs import PolicyInputs
from inventory_lab.sim.state import SimState
from inventory_lab.sim.transition import step

BASELINE_CSV_DIR = (
    Path(__file__).resolve().parents[2] / "src" / "scenarios" / "baseline" / "graph"
)
CONFIGS_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"


def _available_devices():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda:0")
    return devices


def _publish_zero_policy_inputs(state: SimState, graph) -> None:
    """Publish an explicit zero-cost snapshot for buffer parity tests."""
    batch_size = state.inventory.shape[0]
    num_retailers = int(graph.retailer_mask.sum().item())
    device = state.inventory.device
    state.policy_inputs = PolicyInputs(
        ForecastMoments(
            torch.zeros(batch_size, num_retailers, graph.num_skus, device=device),
            torch.zeros(batch_size, num_retailers, graph.num_skus, device=device),
        ),
        ForecastMoments(
            torch.ones(batch_size, graph.num_edges, device=device),
            torch.zeros(batch_size, graph.num_edges, device=device),
        ),
        CostParameters(
            torch.zeros(graph.num_nodes, graph.num_skus, device=device),
            torch.zeros(num_retailers, graph.num_skus, device=device),
            torch.zeros(graph.num_edges, device=device),
            torch.zeros(graph.num_edges, graph.num_skus, device=device),
            torch.zeros(graph.num_edges, graph.num_skus, device=device),
        ),
    )


@pytest.fixture(params=_available_devices(), scope="module")
def graph(request):
    return compile_graph(BASELINE_CSV_DIR, device=request.param)


@pytest.fixture(scope="module")
def lead_time_module(graph):
    path = CONFIGS_DIR / "lead_times" / "fixed.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ActualLeadTimeConfig.model_validate(raw)
    device = graph.node_types.device
    return LeadTimeModule(config, graph, device=str(device))


@pytest.fixture(scope="module")
def real_demand_sampler(graph):
    path = CONFIGS_DIR / "demand" / "normal_iid.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = ActualDemandConfig.model_validate(raw)
    device = graph.node_types.device
    return DemandSampler(config, graph, device=str(device))


# ---------------------------------------------------------------------------
# Shape and device tests
# ---------------------------------------------------------------------------


class TestStepBuffersCreate:
    @pytest.mark.parametrize("B", [1, 4, 16])
    def test_shapes(self, graph, lead_time_module, B):
        """All buffer tensors have the expected shapes."""
        L_max = lead_time_module.L_max
        dev = graph.node_types.device
        bufs = StepBuffers.create(B, graph, L_max, dev)

        N = graph.num_nodes
        E = graph.num_edges
        K = graph.num_skus
        num_pools = graph.capacity_pools.pool_daily_cap.shape[0]

        assert bufs.arrivals.shape == (B, N, K)
        assert bufs.deductions.shape == (B, N, K)
        assert bufs.new_pipeline.shape == (B, E, K, L_max)
        assert bufs.a_ek.shape == (B, E, K)
        assert bufs.total_out.shape == (B, N, K)
        assert bufs.pool_consumption.shape == (B, num_pools)

    def test_dtypes(self, graph, lead_time_module):
        """All buffer tensors are float32."""
        B = 4
        L_max = lead_time_module.L_max
        dev = graph.node_types.device
        bufs = StepBuffers.create(B, graph, L_max, dev)

        for name in (
            "arrivals",
            "deductions",
            "new_pipeline",
            "a_ek",
            "total_out",
            "pool_consumption",
        ):
            t = getattr(bufs, name)
            assert t.dtype == torch.float32, f"{name} has dtype {t.dtype}"

    def test_device_placement(self, graph, lead_time_module):
        """All buffer tensors are on the same device as the graph."""
        B = 4
        L_max = lead_time_module.L_max
        dev = graph.node_types.device
        bufs = StepBuffers.create(B, graph, L_max, dev)

        for name in (
            "arrivals",
            "deductions",
            "new_pipeline",
            "a_ek",
            "total_out",
            "pool_consumption",
        ):
            t = getattr(bufs, name)
            assert t.device == dev, f"{name} on {t.device}, expected {dev}"

    def test_initial_values_zero(self, graph, lead_time_module):
        """All buffer tensors are initialised to zero."""
        B = 4
        L_max = lead_time_module.L_max
        dev = graph.node_types.device
        bufs = StepBuffers.create(B, graph, L_max, dev)

        for name in (
            "arrivals",
            "deductions",
            "new_pipeline",
            "a_ek",
            "total_out",
            "pool_consumption",
        ):
            t = getattr(bufs, name)
            assert t.sum().item() == 0.0, f"{name} is not zero"


# ---------------------------------------------------------------------------
# Numerical equivalence: step with buffers vs without
# ---------------------------------------------------------------------------


class TestBufferEquivalence:
    """step() with pre-allocated buffers must produce identical results."""

    def _run_trajectory(
        self, graph, lead_time_module, demand_sampler, seed, num_steps, use_buffers
    ):
        B = 8
        dev = graph.node_types.device
        L_max = lead_time_module.L_max
        st = SimState.zeros(B, graph, L_max, device=str(dev))
        _publish_zero_policy_inputs(st, graph)
        st.inventory[:] = 50.0

        bufs = None
        if use_buffers:
            bufs = StepBuffers.create(B, graph, L_max, dev)

        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)

        snapshots = []
        for _ in range(num_steps):
            actions = torch.zeros(B, graph.num_actions, device=dev)
            reward = step(
                st,
                actions,
                graph,
                demand_sampler,
                lead_time_module,
                episode_length=num_steps + 5,
                generator=gen,
                buffers=bufs,
            )
            snapshots.append(
                {
                    "inventory": st.inventory.clone(),
                    "pipeline": st.pipeline.clone(),
                    "lost_sales": st.lost_sales.clone(),
                    "demand": st.demand.clone(),
                    "costs": st.costs.clone(),
                    "reward": reward.clone() if isinstance(reward, torch.Tensor) else reward,
                }
            )
        return snapshots

    def test_identical_trajectories(self, graph, lead_time_module, real_demand_sampler):
        """Trajectories with and without buffers are bit-identical under same seed."""
        seed = 42
        num_steps = 10
        traj_no_buf = self._run_trajectory(
            graph,
            lead_time_module,
            real_demand_sampler,
            seed,
            num_steps,
            use_buffers=False,
        )
        traj_buf = self._run_trajectory(
            graph,
            lead_time_module,
            real_demand_sampler,
            seed,
            num_steps,
            use_buffers=True,
        )
        for t, (s1, s2) in enumerate(zip(traj_no_buf, traj_buf, strict=True)):
            for key in s1:
                torch.testing.assert_close(
                    s1[key],
                    s2[key],
                    msg=f"Mismatch at step {t}, key '{key}'",
                )

    def test_with_nonzero_actions(self, graph, lead_time_module, real_demand_sampler):
        """Equivalence holds when non-trivial actions are taken."""
        B = 4
        dev = graph.node_types.device
        L_max = lead_time_module.L_max
        seed = 123

        results = {}
        for label, use_bufs in [("no_buf", False), ("buf", True)]:
            st = SimState.zeros(B, graph, L_max, device=str(dev))
            _publish_zero_policy_inputs(st, graph)
            st.inventory[:] = 100.0
            bufs = StepBuffers.create(B, graph, L_max, dev) if use_bufs else None

            gen = torch.Generator(device=dev)
            gen.manual_seed(seed)

            actions = torch.ones(B, graph.num_actions, device=dev) * 5.0
            for _ in range(5):
                step(
                    st,
                    actions,
                    graph,
                    real_demand_sampler,
                    lead_time_module,
                    episode_length=20,
                    generator=gen,
                    buffers=bufs,
                )
            results[label] = {
                "inventory": st.inventory.clone(),
                "pipeline": st.pipeline.clone(),
                "cumulative_cost": st.cumulative_cost.clone(),
            }

        for key in results["no_buf"]:
            torch.testing.assert_close(
                results["no_buf"][key],
                results["buf"][key],
                msg=f"Mismatch in '{key}' between buffered and unbuffered",
            )
