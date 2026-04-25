"""Tests for LeadTimeModule (src/inventory_lab/sim/lead_time.py).

Covers:
- L_max computation from config (not compiled graph)
- mu_ek / sigma_ek shape (E, K)
- Resolution order: edge-groups -> edge-overrides
- Fixed mode: sample returns (E, K) int64
- Fixed mode: per-edge values match YAML spec
- Stochastic mode: sample returns (B, E, K) int64
- Values clamped to [1, L_max]
- Reproducibility under fixed seed (stochastic mode)
- Both configs/lead_times/fixed.yaml and stochastic.yaml work end-to-end
"""

from __future__ import annotations

import pytest
import torch

from inventory_lab.config.lead_time import LeadTimeConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.sim.lead_time import LeadTimeModule, _compute_lmax

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def baseline_graph(baseline_network_dir, device):
    return compile_graph(baseline_network_dir, device=device)


@pytest.fixture
def fixed_config(configs_dir):
    import yaml

    path = configs_dir / "lead_times" / "fixed.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    return LeadTimeConfig.model_validate(raw)


@pytest.fixture
def stochastic_config(configs_dir):
    import yaml

    path = configs_dir / "lead_times" / "stochastic.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    return LeadTimeConfig.model_validate(raw)


@pytest.fixture
def fixed_module(fixed_config, baseline_graph, device):
    return LeadTimeModule(fixed_config, baseline_graph, device=device)


@pytest.fixture
def stochastic_module(stochastic_config, baseline_graph, device):
    return LeadTimeModule(stochastic_config, baseline_graph, device=device)


@pytest.fixture
def ts1_graph(ts1_network_dir, device):
    return compile_graph(ts1_network_dir, device=device)


@pytest.fixture
def ts1_fixed_config(configs_dir):
    import yaml

    path = configs_dir / "lead_times" / "fixed_ts1.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    return LeadTimeConfig.model_validate(raw)


@pytest.fixture
def ts1_stochastic_config(configs_dir):
    import yaml

    path = configs_dir / "lead_times" / "stochastic_ts1.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    return LeadTimeConfig.model_validate(raw)


@pytest.fixture
def ts1_fixed_module(ts1_fixed_config, ts1_graph, device):
    return LeadTimeModule(ts1_fixed_config, ts1_graph, device=device)


@pytest.fixture
def ts1_stochastic_module(ts1_stochastic_config, ts1_graph, device):
    return LeadTimeModule(ts1_stochastic_config, ts1_graph, device=device)


# ---------------------------------------------------------------------------
# L_max tests
# ---------------------------------------------------------------------------


class TestLMax:
    def test_fixed_lmax(self, fixed_module):
        """L_max for fixed config: max mean = 5 (E-2 override)."""
        assert fixed_module.L_max == 5

    def test_stochastic_lmax(self, stochastic_module):
        """L_max for stochastic config: max mean = 5 (E-2 override)."""
        assert stochastic_module.L_max == 5

    def test_compute_lmax_helper(self, fixed_config):
        """_compute_lmax helper returns correct value."""
        assert _compute_lmax(fixed_config) == 5

    def test_lmax_from_config_not_graph(self, fixed_config, baseline_graph, device):
        """L_max is derived from config, so it is independent of compiled graph."""
        module = LeadTimeModule(fixed_config, baseline_graph, device=device)
        # The compiled graph spec also says L_max=5, but the source is the config.
        assert module.L_max == 5


class TestLMaxTS1:
    """L_max coverage for the scaled test_structure_1 lead-time YAMLs.

    Pinned per docs/data_contract.md and tests/conftest.py ts1_scenario_dims;
    a future edit to fixed_ts1.yaml or stochastic_ts1.yaml that changes
    pipeline depth must surface here.
    """

    def test_fixed_ts1_lmax(self, ts1_fixed_module, ts1_scenario_dims):
        assert ts1_fixed_module.L_max == ts1_scenario_dims["L_max"]

    def test_stochastic_ts1_lmax(self, ts1_stochastic_module, ts1_scenario_dims):
        assert ts1_stochastic_module.L_max == ts1_scenario_dims["L_max"]

    def test_compute_lmax_helper_ts1_fixed(self, ts1_fixed_config, ts1_scenario_dims):
        assert _compute_lmax(ts1_fixed_config) == ts1_scenario_dims["L_max"]

    def test_compute_lmax_helper_ts1_stochastic(self, ts1_stochastic_config, ts1_scenario_dims):
        assert _compute_lmax(ts1_stochastic_config) == ts1_scenario_dims["L_max"]


# ---------------------------------------------------------------------------
# Shape tests
# ---------------------------------------------------------------------------


class TestShapes:
    def test_mu_ek_shape(self, fixed_module, baseline_scenario_dims):
        E = baseline_scenario_dims["E"]
        K = baseline_scenario_dims["K"]
        assert fixed_module.mu_ek.shape == (E, K)

    def test_sigma_ek_shape(self, fixed_module, baseline_scenario_dims):
        E = baseline_scenario_dims["E"]
        K = baseline_scenario_dims["K"]
        assert fixed_module.sigma_ek.shape == (E, K)

    def test_lead_times_ek_shape(self, fixed_module, baseline_scenario_dims):
        E = baseline_scenario_dims["E"]
        K = baseline_scenario_dims["K"]
        assert fixed_module.lead_times_ek.shape == (E, K)

    def test_fixed_sample_shape(self, fixed_module, baseline_scenario_dims, small_batch_size):
        """Fixed mode returns (E, K), not (B, E, K)."""
        E = baseline_scenario_dims["E"]
        K = baseline_scenario_dims["K"]
        out = fixed_module.sample(small_batch_size)
        assert out.shape == (E, K)

    def test_stochastic_sample_shape(
        self, stochastic_module, baseline_scenario_dims, small_batch_size
    ):
        """Stochastic mode returns (B, E, K)."""
        B = small_batch_size
        E = baseline_scenario_dims["E"]
        K = baseline_scenario_dims["K"]
        out = stochastic_module.sample(B)
        assert out.shape == (B, E, K)


# ---------------------------------------------------------------------------
# Device tests
# ---------------------------------------------------------------------------


class TestDevice:
    def test_mu_on_device(self, fixed_module, device):
        assert fixed_module.mu_ek.device == torch.device(device)

    def test_sigma_on_device(self, fixed_module, device):
        assert fixed_module.sigma_ek.device == torch.device(device)

    def test_lead_times_on_device(self, fixed_module, device):
        assert fixed_module.lead_times_ek.device == torch.device(device)

    def test_sample_on_device_fixed(self, fixed_module, device, small_batch_size):
        out = fixed_module.sample(small_batch_size)
        assert out.device == torch.device(device)

    def test_sample_on_device_stochastic(self, stochastic_module, device, small_batch_size):
        out = stochastic_module.sample(small_batch_size)
        assert out.device == torch.device(device)


# ---------------------------------------------------------------------------
# Fixed mode: per-edge value correctness
# ---------------------------------------------------------------------------
#
# Expected lead times (from fixed.yaml + compiled_edges.csv lane_types):
#
# Edge tensor order: sorted by edge_id → E-1=0, E-2=1, E-3=2, E-4=3, E-5=4, E-6=5, E-7=6
#
# E-1 (INBOUND group, no override): mean=3 → lead_time=3
# E-2 (INBOUND group, override mean=5): lead_time=5
# E-3 (DELIVERY group, no override): mean=2 → lead_time=2
# E-4 (DELIVERY group, override mean=4): lead_time=4
# E-5 (DELIVERY group, override mean=1): lead_time=1
# E-6 (TRANSFER group, no override): mean=2 → lead_time=2
# E-7 (DELIVERY group, override mean=3): lead_time=3


EXPECTED_FIXED_LEAD_TIMES_PER_EDGE = [3, 5, 2, 4, 1, 2, 3]  # indexed E-1..E-7


class TestFixedValues:
    def test_per_edge_lead_times(self, fixed_module, baseline_graph):
        """Each edge should have the expected deterministic lead time from fixed.yaml."""
        lt = fixed_module.lead_times_ek  # (E, K)
        for edge_id, expected in zip(
            ["E-1", "E-2", "E-3", "E-4", "E-5", "E-6", "E-7"],
            EXPECTED_FIXED_LEAD_TIMES_PER_EDGE,
            strict=True,
        ):
            e_idx = baseline_graph.edge_id_to_idx[edge_id]
            actual = lt[e_idx, 0].item()
            assert actual == expected, (
                f"Edge {edge_id} (idx {e_idx}): expected lead_time={expected}, got {actual}"
            )

    def test_sku_broadcast_uniform(self, fixed_module, baseline_scenario_dims):
        """All SKUs on an edge share the same lead time (uniform broadcast)."""
        lt = fixed_module.lead_times_ek  # (E, K)
        for e in range(baseline_scenario_dims["E"]):
            unique_vals = lt[e].unique()
            assert unique_vals.numel() == 1, (
                f"Edge {e} has non-uniform lead times across SKUs: {lt[e].tolist()}"
            )

    def test_int64_dtype(self, fixed_module):
        assert fixed_module.lead_times_ek.dtype == torch.int64

    def test_fixed_mu_values(self, fixed_module, baseline_graph):
        """mu_ek should reflect the resolved means before floor/round."""
        mu = fixed_module.mu_ek  # (E, K) float32
        for edge_id, expected_mean in zip(
            ["E-1", "E-2", "E-3", "E-4", "E-5", "E-6", "E-7"],
            [3.0, 5.0, 2.0, 4.0, 1.0, 2.0, 3.0],
            strict=True,
        ):
            e_idx = baseline_graph.edge_id_to_idx[edge_id]
            actual = mu[e_idx, 0].item()
            assert abs(actual - expected_mean) < 1e-5, (
                f"Edge {edge_id}: expected mu={expected_mean}, got {actual}"
            )

    def test_fixed_sigma_zero(self, fixed_module):
        """Fixed mode has no std in config -> sigma_ek should be zero."""
        assert (fixed_module.sigma_ek == 0.0).all()


# ---------------------------------------------------------------------------
# Stochastic mode: value correctness
# ---------------------------------------------------------------------------
#
# Expected stochastic means (from stochastic.yaml):
# E-1: INBOUND group, mean=3, std=1.0
# E-2: override, mean=5, std=1.5
# E-3: DELIVERY group, mean=2, std=0.5
# E-4: override mean=4, std=0.5 (DELIVERY group std)
# E-5: override mean=1, std=0.3
# E-6: TRANSFER group, mean=2, std=0.5
# E-7: override mean=3, std=0.5 (DELIVERY group std)


EXPECTED_STOCHASTIC_MEANS = [3.0, 5.0, 2.0, 4.0, 1.0, 2.0, 3.0]
EXPECTED_STOCHASTIC_STDS = [1.0, 1.5, 0.5, 0.5, 0.3, 0.5, 0.5]


class TestStochasticValues:
    def test_mu_values(self, stochastic_module, baseline_graph):
        mu = stochastic_module.mu_ek  # (E, K)
        for edge_id, expected_mean in zip(
            ["E-1", "E-2", "E-3", "E-4", "E-5", "E-6", "E-7"],
            EXPECTED_STOCHASTIC_MEANS,
            strict=True,
        ):
            e_idx = baseline_graph.edge_id_to_idx[edge_id]
            actual = mu[e_idx, 0].item()
            assert abs(actual - expected_mean) < 1e-5, (
                f"Edge {edge_id}: expected mu={expected_mean}, got {actual}"
            )

    def test_sigma_values(self, stochastic_module, baseline_graph):
        sigma = stochastic_module.sigma_ek  # (E, K)
        for edge_id, expected_std in zip(
            ["E-1", "E-2", "E-3", "E-4", "E-5", "E-6", "E-7"],
            EXPECTED_STOCHASTIC_STDS,
            strict=True,
        ):
            e_idx = baseline_graph.edge_id_to_idx[edge_id]
            actual = sigma[e_idx, 0].item()
            assert abs(actual - expected_std) < 1e-5, (
                f"Edge {edge_id}: expected sigma={expected_std}, got {actual}"
            )

    def test_sku_broadcast_uniform_mu(self, stochastic_module, baseline_scenario_dims):
        """All SKUs on an edge share the same mu (uniform broadcast)."""
        mu = stochastic_module.mu_ek
        for e in range(baseline_scenario_dims["E"]):
            assert mu[e].unique().numel() == 1, f"Edge {e} mu not uniform"

    def test_sku_broadcast_uniform_sigma(self, stochastic_module, baseline_scenario_dims):
        """All SKUs on an edge share the same sigma (uniform broadcast)."""
        sigma = stochastic_module.sigma_ek
        for e in range(baseline_scenario_dims["E"]):
            assert sigma[e].unique().numel() == 1, f"Edge {e} sigma not uniform"


# ---------------------------------------------------------------------------
# Invariant tests
# ---------------------------------------------------------------------------


class TestInvariants:
    def test_fixed_values_in_range(self, fixed_module):
        """Fixed lead times must be in [1, L_max]."""
        lt = fixed_module.lead_times_ek
        assert (lt >= 1).all()
        assert (lt <= fixed_module.L_max).all()

    def test_stochastic_values_in_range(self, stochastic_module, small_batch_size):
        """Stochastic samples must be in [1, L_max]."""
        out = stochastic_module.sample(small_batch_size)
        assert (out >= 1).all()
        assert (out <= stochastic_module.L_max).all()

    def test_stochastic_values_in_range_large_batch(self, stochastic_module):
        """Property holds over a large batch."""
        out = stochastic_module.sample(4096)
        assert (out >= 1).all()
        assert (out <= stochastic_module.L_max).all()

    def test_stochastic_int64_dtype(self, stochastic_module, small_batch_size):
        out = stochastic_module.sample(small_batch_size)
        assert out.dtype == torch.int64

    def test_stochastic_integer_valued(self, stochastic_module, small_batch_size):
        out = stochastic_module.sample(small_batch_size).float()
        assert torch.allclose(out, out.round())


# ---------------------------------------------------------------------------
# Reproducibility tests
# ---------------------------------------------------------------------------


class TestReproducibility:
    def test_stochastic_fixed_seed(self, stochastic_module, device, small_batch_size):
        """Same seed must produce identical stochastic samples."""
        gen1 = torch.Generator(device=device)
        gen1.manual_seed(7)
        out1 = stochastic_module.sample(small_batch_size, generator=gen1)

        gen2 = torch.Generator(device=device)
        gen2.manual_seed(7)
        out2 = stochastic_module.sample(small_batch_size, generator=gen2)

        assert torch.allclose(out1.float(), out2.float())

    def test_stochastic_different_seeds_differ(self, stochastic_module, device, small_batch_size):
        gen1 = torch.Generator(device=device)
        gen1.manual_seed(1)
        out1 = stochastic_module.sample(small_batch_size, generator=gen1)

        gen2 = torch.Generator(device=device)
        gen2.manual_seed(2)
        out2 = stochastic_module.sample(small_batch_size, generator=gen2)

        assert not torch.allclose(out1.float(), out2.float())

    def test_fixed_sample_deterministic(self, fixed_module, small_batch_size):
        """Fixed mode must return identical tensors on every call."""
        out1 = fixed_module.sample(small_batch_size)
        out2 = fixed_module.sample(small_batch_size)
        assert torch.allclose(out1.float(), out2.float())


# ---------------------------------------------------------------------------
# Integer projection consistency tests
# ---------------------------------------------------------------------------


class TestIntegerProjection:
    """Verify integer_projection is applied consistently in both modes."""

    def test_lmax_ceil_non_integer_mean(self, baseline_graph, device):
        """ceil projection with non-integer mean should ceil L_max."""
        config = LeadTimeConfig(
            name="test_ceil",
            mode="fixed",
            family="deterministic",
            bucket_semantics="discrete_arrival_buckets",
            integer_projection="ceil",
            edge_groups={
                "INBOUND": {"mean": 2.1},
                "DELIVERY": {"mean": 1.5},
                "TRANSFER": {"mean": 1.0},
            },
        )
        module = LeadTimeModule(config, baseline_graph, device=device)
        # ceil(2.1) = 3, not int(2.1) = 2
        assert module.L_max == 3

    def test_lmax_floor_non_integer_mean(self, baseline_graph, device):
        """floor projection with non-integer mean should floor L_max."""
        config = LeadTimeConfig(
            name="test_floor",
            mode="fixed",
            family="deterministic",
            bucket_semantics="discrete_arrival_buckets",
            integer_projection="floor",
            edge_groups={
                "INBOUND": {"mean": 2.9},
                "DELIVERY": {"mean": 1.5},
                "TRANSFER": {"mean": 1.0},
            },
        )
        module = LeadTimeModule(config, baseline_graph, device=device)
        assert module.L_max == 2

    def test_fixed_ceil_samples_match_projection(self, baseline_graph, device):
        """Fixed mode with ceil should ceil the mean, not floor it."""
        config = LeadTimeConfig(
            name="test_fixed_ceil",
            mode="fixed",
            family="deterministic",
            bucket_semantics="discrete_arrival_buckets",
            integer_projection="ceil",
            edge_groups={
                "INBOUND": {"mean": 2.1},
                "DELIVERY": {"mean": 1.5},
                "TRANSFER": {"mean": 1.0},
            },
        )
        module = LeadTimeModule(config, baseline_graph, device=device)
        lt = module.lead_times_ek  # (E, K)
        # INBOUND edges should have lead_time = ceil(2.1) = 3
        e1_idx = baseline_graph.edge_id_to_idx["E-1"]
        assert lt[e1_idx, 0].item() == 3

    def test_stochastic_floor_projection(self, baseline_graph, device):
        """Stochastic mode with floor should floor samples, not round."""
        config = LeadTimeConfig(
            name="test_stochastic_floor",
            mode="stochastic",
            family="normal",
            bucket_semantics="discrete_arrival_buckets",
            integer_projection="floor",
            on_device_sampling=True,
            seed_strategy="global",
            edge_groups={
                "INBOUND": {"mean": 2.6, "std": 0.01},
                "DELIVERY": {"mean": 2.6, "std": 0.01},
                "TRANSFER": {"mean": 2.6, "std": 0.01},
            },
        )
        module = LeadTimeModule(config, baseline_graph, device=device)
        gen = torch.Generator(device=device)
        gen.manual_seed(42)
        out = module.sample(64, generator=gen)  # (B, E, K)
        # With mean=2.6 and very small std, floor should give 2 for most samples
        # (all samples will be close to 2.6, floor → 2)
        assert (out == 2).float().mean().item() > 0.9

    def test_stochastic_ceil_projection(self, baseline_graph, device):
        """Stochastic mode with ceil should ceil samples, not round."""
        config = LeadTimeConfig(
            name="test_stochastic_ceil",
            mode="stochastic",
            family="normal",
            bucket_semantics="discrete_arrival_buckets",
            integer_projection="ceil",
            on_device_sampling=True,
            seed_strategy="global",
            edge_groups={
                "INBOUND": {"mean": 2.1, "std": 0.01},
                "DELIVERY": {"mean": 2.1, "std": 0.01},
                "TRANSFER": {"mean": 2.1, "std": 0.01},
            },
        )
        module = LeadTimeModule(config, baseline_graph, device=device)
        gen = torch.Generator(device=device)
        gen.manual_seed(42)
        out = module.sample(64, generator=gen)  # (B, E, K)
        # With mean=2.1 and very small std, ceil should give 3 for most samples
        assert (out == 3).float().mean().item() > 0.9
