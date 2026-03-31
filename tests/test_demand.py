"""Tests for DemandSampler (src/inventory_lab/sim/demand.py).

Covers:
- mu/sigma tensor shapes
- output shape (B, N_ret, K)
- non-negativity invariant
- integer-valued output
- reproducibility under fixed seed
- statistical mean/std consistency
- validation: unknown target node raises ValueError
"""

from __future__ import annotations

import pytest
import torch

from inventory_lab.config.demand import DemandConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.sim.demand import DemandSampler

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def baseline_graph(baseline_network_dir, device):
    return compile_graph(baseline_network_dir, device=device)


@pytest.fixture
def demand_config(configs_dir):
    import yaml

    path = configs_dir / "demand" / "normal_iid.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    return DemandConfig.model_validate(raw)


@pytest.fixture
def sampler(demand_config, baseline_graph, device):
    return DemandSampler(demand_config, baseline_graph, device=device)


# ---------------------------------------------------------------------------
# Shape tests
# ---------------------------------------------------------------------------


class TestShapes:
    def test_mu_shape(self, sampler, baseline_scenario_dims):
        N_ret = baseline_scenario_dims["N_ret"]
        K = baseline_scenario_dims["K"]
        assert sampler.mu.shape == (N_ret, K)

    def test_sigma_shape(self, sampler, baseline_scenario_dims):
        N_ret = baseline_scenario_dims["N_ret"]
        K = baseline_scenario_dims["K"]
        assert sampler.sigma.shape == (N_ret, K)

    def test_sample_shape(self, sampler, baseline_scenario_dims, small_batch_size):
        N_ret = baseline_scenario_dims["N_ret"]
        K = baseline_scenario_dims["K"]
        B = small_batch_size
        out = sampler.sample(B)
        assert out.shape == (B, N_ret, K)

    def test_sample_batch_1(self, sampler, baseline_scenario_dims):
        N_ret = baseline_scenario_dims["N_ret"]
        K = baseline_scenario_dims["K"]
        out = sampler.sample(1)
        assert out.shape == (1, N_ret, K)

    def test_sample_large_batch(self, sampler, baseline_scenario_dims):
        N_ret = baseline_scenario_dims["N_ret"]
        K = baseline_scenario_dims["K"]
        out = sampler.sample(256)
        assert out.shape == (256, N_ret, K)


# ---------------------------------------------------------------------------
# Device tests
# ---------------------------------------------------------------------------


class TestDevice:
    def test_mu_on_device(self, sampler, device):
        assert sampler.mu.device == torch.device(device)

    def test_sigma_on_device(self, sampler, device):
        assert sampler.sigma.device == torch.device(device)

    def test_sample_on_device(self, sampler, device, small_batch_size):
        out = sampler.sample(small_batch_size)
        assert out.device == torch.device(device)


# ---------------------------------------------------------------------------
# Invariant tests
# ---------------------------------------------------------------------------


class TestInvariants:
    def test_nonnegative(self, sampler, small_batch_size):
        """All demand values must be >= 0."""
        out = sampler.sample(small_batch_size)
        assert (out >= 0).all()

    def test_integer_valued(self, sampler, small_batch_size):
        """Demand values must be integer (x == round(x))."""
        out = sampler.sample(small_batch_size)
        assert torch.allclose(out, out.round())

    def test_dtype_float32(self, sampler, small_batch_size):
        out = sampler.sample(small_batch_size)
        assert out.dtype == torch.float32

    def test_nonnegative_large_batch(self, sampler):
        """Property holds over a large batch to stress-test tail clamping."""
        out = sampler.sample(2048)
        assert (out >= 0).all()


# ---------------------------------------------------------------------------
# Reproducibility tests
# ---------------------------------------------------------------------------


class TestReproducibility:
    def test_fixed_seed_reproducible(self, sampler, device, small_batch_size):
        """Same seed must produce identical samples."""
        gen1 = torch.Generator(device=device)
        gen1.manual_seed(42)
        out1 = sampler.sample(small_batch_size, generator=gen1)

        gen2 = torch.Generator(device=device)
        gen2.manual_seed(42)
        out2 = sampler.sample(small_batch_size, generator=gen2)

        assert torch.allclose(out1, out2)

    def test_different_seeds_differ(self, sampler, device, small_batch_size):
        """Different seeds should (almost certainly) produce different samples."""
        gen1 = torch.Generator(device=device)
        gen1.manual_seed(1)
        out1 = sampler.sample(small_batch_size, generator=gen1)

        gen2 = torch.Generator(device=device)
        gen2.manual_seed(2)
        out2 = sampler.sample(small_batch_size, generator=gen2)

        assert not torch.allclose(out1, out2)

    def test_sequential_calls_differ(self, sampler, device, small_batch_size):
        """Two calls with the same generator advance its state (different outputs)."""
        gen = torch.Generator(device=device)
        gen.manual_seed(42)
        out1 = sampler.sample(small_batch_size, generator=gen)
        out2 = sampler.sample(small_batch_size, generator=gen)
        assert not torch.allclose(out1, out2)


# ---------------------------------------------------------------------------
# Statistical tests (large-sample approximation)
# ---------------------------------------------------------------------------


class TestStatistics:
    def test_retailer0_mean(self, sampler, demand_config, baseline_graph):
        """Sample mean across all K SKU slots for retailer_0 should match
        the average of configured per-SKU means (zero for unconfigured)."""
        B = 8192
        K = baseline_graph.num_skus
        out = sampler.sample(B)
        mean_val = out[:, 0, :].mean().item()
        node_cfg = demand_config.target_nodes["retailer_0"]
        if node_cfg.per_sku is not None:
            total_mean = sum(p.mean for p in node_cfg.per_sku.values())
            expected = total_mean / K
        else:
            expected = node_cfg.mean
        assert abs(mean_val - expected) < expected * 0.05, (
            f"Expected mean ~{expected:.2f}, got {mean_val:.2f}"
        )

    def test_retailer1_mean(self, sampler, demand_config, baseline_graph):
        """Sample mean across all K SKU slots for retailer_1 should match
        the average of configured per-SKU means (zero for unconfigured)."""
        B = 8192
        K = baseline_graph.num_skus
        out = sampler.sample(B)
        mean_val = out[:, 1, :].mean().item()
        node_cfg = demand_config.target_nodes["retailer_1"]
        if node_cfg.per_sku is not None:
            total_mean = sum(p.mean for p in node_cfg.per_sku.values())
            expected = total_mean / K
        else:
            expected = node_cfg.mean
        assert abs(mean_val - expected) < expected * 0.05, (
            f"Expected mean ~{expected:.2f}, got {mean_val:.2f}"
        )

    def test_per_sku_means_can_differ(self, baseline_graph, device):
        """Distinct per-SKU means produce distinct sampled averages."""
        from inventory_lab.config.demand import DemandConfig

        cfg = DemandConfig(
            name="per_sku_diff",
            family="normal",
            on_device_sampling=True,
            nonnegative_projection="clamp_zero",
            integer_projection="round",
            seed_strategy="per_env_stream",
            target_nodes={
                "retailer_0": {
                    "per_sku": {
                        1001: {"mean": 40.0, "std": 1.0},
                        1002: {"mean": 5.0, "std": 1.0},
                    }
                },
                "retailer_1": {
                    "per_sku": {
                        1001: {"mean": 25.0, "std": 1.0},
                        1002: {"mean": 25.0, "std": 1.0},
                    }
                },
            },
        )
        sam = DemandSampler(cfg, baseline_graph, device=device)
        out = sam.sample(4096)
        # Retailer_0 local index is 0; sku_id 1001 and 1002 map to first two sku indices.
        m_hi = out[:, 0, baseline_graph.sku_id_to_idx[1001]].mean().item()
        m_lo = out[:, 0, baseline_graph.sku_id_to_idx[1002]].mean().item()
        assert m_hi > m_lo + 20.0


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------


class TestValidation:
    def test_unknown_node_raises(self, demand_config, baseline_graph, device):
        """DemandConfig referencing a non-existent node name should raise ValueError."""
        from inventory_lab.config.demand import DemandConfig, TargetNodeDemandParams

        bad_config = DemandConfig(
            name="bad",
            family="normal",
            on_device_sampling=True,
            nonnegative_projection="clamp_zero",
            integer_projection="round",
            seed_strategy="per_env_stream",
            target_nodes={
                "nonexistent_node": TargetNodeDemandParams(mean=10.0, std=2.0),
            },
        )
        with pytest.raises(ValueError, match="not found in graph retailer nodes"):
            DemandSampler(bad_config, baseline_graph, device=device)

    def test_unknown_sku_raises(self, baseline_graph, device):
        """DemandConfig with unknown sku_id should raise ValueError."""
        from inventory_lab.config.demand import DemandConfig

        bad_config = DemandConfig(
            name="bad_sku",
            family="normal",
            on_device_sampling=True,
            nonnegative_projection="clamp_zero",
            integer_projection="round",
            seed_strategy="per_env_stream",
            target_nodes={
                "retailer_0": {
                    "per_sku": {
                        999999: {"mean": 10.0, "std": 2.0},
                    }
                },
            },
        )
        with pytest.raises(ValueError, match="unknown sku_id"):
            DemandSampler(bad_config, baseline_graph, device=device)
