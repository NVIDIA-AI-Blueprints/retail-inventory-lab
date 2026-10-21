# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for LeadTimeModule (inventory_lab/sim/lead_time.py).

Covers:
- L_max computation from resolved float32 edge means
- mu_ek / sigma_ek shape (E, K)
- Resolution order: edge-groups -> edge-overrides
- Fixed mode: sample returns (E, K) int64
- Fixed mode: per-edge values match YAML spec
- Stochastic mode: sample returns (B, E, K) int64
- Values clamped to [1, L_max]
- Reproducibility under fixed seed (stochastic mode)
- Both strict scenario-style fixed and stochastic fixtures work end-to-end
"""

from __future__ import annotations

import pytest
import torch

from inventory_lab.config.lead_time import ActualLeadTimeConfig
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
    return ActualLeadTimeConfig.model_validate(raw)


@pytest.fixture
def stochastic_config(configs_dir):
    import yaml

    path = configs_dir / "lead_times" / "stochastic.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    return ActualLeadTimeConfig.model_validate(raw)


@pytest.fixture
def fixed_module(fixed_config, baseline_graph, device):
    return LeadTimeModule(fixed_config, baseline_graph, device=device)


@pytest.fixture
def stochastic_module(stochastic_config, baseline_graph, device):
    return LeadTimeModule(stochastic_config, baseline_graph, device=device)


@pytest.fixture
def retail_graph(retail_network_dir, device):
    return compile_graph(retail_network_dir, device=device)


@pytest.fixture
def retail_fixed_config():
    return ActualLeadTimeConfig.model_validate({
        "mode": "fixed", "family": "deterministic",
        "bucket_semantics": "discrete_arrival_buckets", "integer_projection": "round",
        "edge_groups": {"INBOUND": {"mean": 3}, "DELIVERY": {"mean": 2}},
        "edge_overrides": {"E-2": {"mean": 5}, "E-7": {"mean": 4}, "E-17": {"mean": 1}},
    })


@pytest.fixture
def retail_stochastic_config():
    return ActualLeadTimeConfig.model_validate({
        "mode": "stochastic", "family": "normal", "clamp_min": 1, "clamp_max": 5,
        "bucket_semantics": "discrete_arrival_buckets", "integer_projection": "round",
        "edge_groups": {"INBOUND": {"mean": 3, "std": 1}, "DELIVERY": {"mean": 2, "std": .5}},
        "edge_overrides": {"E-2": {"mean": 5, "std": 1.5},
                           "E-7": {"mean": 4, "std": 1}, "E-17": {"mean": 1, "std": .25}},
    })


@pytest.fixture
def retail_edge_day_config(retail_stochastic_config):
    raw = retail_stochastic_config.model_dump()
    raw["sampling_scope"] = "edge_day"
    raw["clamp_max"] = 8
    return ActualLeadTimeConfig.model_validate(raw)


@pytest.fixture
def retail_fixed_module(retail_fixed_config, retail_graph, device):
    return LeadTimeModule(retail_fixed_config, retail_graph, device=device)


@pytest.fixture
def retail_stochastic_module(retail_stochastic_config, retail_graph, device):
    return LeadTimeModule(retail_stochastic_config, retail_graph, device=device)


@pytest.fixture
def retail_edge_day_module(retail_edge_day_config, retail_graph, device):
    return LeadTimeModule(retail_edge_day_config, retail_graph, device=device)


# ---------------------------------------------------------------------------
# L_max tests
# ---------------------------------------------------------------------------


class TestLMax:
    def test_lmax_from_resolved_config(self, fixed_config, baseline_graph, device):
        """An override of an actual edge contributes to implicit support."""
        raw = fixed_config.model_dump()
        raw["edge_overrides"]["E-2"]["mean"] = 9.0
        changed = ActualLeadTimeConfig.model_validate(raw)
        module = LeadTimeModule(changed, baseline_graph, device=device)
        assert LeadTimeModule(fixed_config, baseline_graph, device=device).L_max == 5
        assert module.L_max == 9
        assert (module.sample(2)[baseline_graph.edge_id_to_idx["E-2"], :] == 9).all()

    def test_explicit_support_sets_pipeline_depth(self, retail_edge_day_module):
        assert retail_edge_day_module.clamp_min == 1
        assert retail_edge_day_module.clamp_max == 8
        assert retail_edge_day_module.L_max == 8

    def test_minimum_only_support_expands_pipeline_depth(self, baseline_graph, device):
        config = ActualLeadTimeConfig(
            mode="fixed",
            family="deterministic",
            bucket_semantics="discrete_arrival_buckets",
            integer_projection="round",
            clamp_min=6,
            edge_groups={
                "INBOUND": {"mean": 3.0},
                "DELIVERY": {"mean": 2.0},
                "TRANSFER": {"mean": 2.0},
            },
        )
        module = LeadTimeModule(config, baseline_graph, device=device)

        assert module.L_max == 6
        assert module.clamp_max == 6
        assert (module.lead_times_ek == 6).all()


# ---------------------------------------------------------------------------
# Shape tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["fixed", "stochastic"])
@pytest.mark.parametrize("batch", [1, 4, 64])
def test_lead_time_tensor_contract(request, mode, batch, baseline_scenario_dims, device):
    module = request.getfixturevalue(mode + "_module")
    shape = (baseline_scenario_dims["E"], baseline_scenario_dims["K"])
    for tensor in (module.mu_ek, module.sigma_ek, module.lead_times_ek):
        assert tensor.shape == shape
        assert tensor.device == torch.device(device)
    assert module.lead_times_ek.dtype == torch.int64
    sample = module.sample(batch)
    assert sample.shape == (shape if mode == "fixed" else (batch, *shape))
    assert sample.dtype == torch.int64
    assert sample.device == torch.device(device)


def test_edge_level_metadata_shapes(retail_edge_day_module, retail_scenario_dims):
    assert retail_edge_day_module.mu_e.shape == (retail_scenario_dims["E"],)
    assert retail_edge_day_module.sigma_e.shape == (retail_scenario_dims["E"],)


# ---------------------------------------------------------------------------
# Device tests
# ---------------------------------------------------------------------------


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
            assert actual == expected, f"Edge {edge_id} (idx {e_idx}): expected lead_time={expected}, got {actual}"

    def test_sku_broadcast_uniform(self, fixed_module, baseline_scenario_dims):
        """All SKUs on an edge share the same lead time (uniform broadcast)."""
        lt = fixed_module.lead_times_ek  # (E, K)
        for e in range(baseline_scenario_dims["E"]):
            unique_vals = lt[e].unique()
            assert unique_vals.numel() == 1, f"Edge {e} has non-uniform lead times across SKUs: {lt[e].tolist()}"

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
            assert abs(actual - expected_mean) < 1e-5, f"Edge {edge_id}: expected mu={expected_mean}, got {actual}"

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
            assert abs(actual - expected_mean) < 1e-5, f"Edge {edge_id}: expected mu={expected_mean}, got {actual}"

    def test_sigma_values(self, stochastic_module, baseline_graph):
        sigma = stochastic_module.sigma_ek  # (E, K)
        for edge_id, expected_std in zip(
            ["E-1", "E-2", "E-3", "E-4", "E-5", "E-6", "E-7"],
            EXPECTED_STOCHASTIC_STDS,
            strict=True,
        ):
            e_idx = baseline_graph.edge_id_to_idx[edge_id]
            actual = sigma[e_idx, 0].item()
            assert abs(actual - expected_std) < 1e-5, f"Edge {edge_id}: expected sigma={expected_std}, got {actual}"

    def test_baseline_authored_support_allows_e2_samples_above_five(
        self,
        stochastic_config,
        baseline_network_dir,
    ):
        baseline_graph = compile_graph(baseline_network_dir, device="cpu")
        stochastic_module = LeadTimeModule(
            stochastic_config,
            baseline_graph,
            device="cpu",
        )
        generator = torch.Generator(device="cpu").manual_seed(42)
        actual = stochastic_module.sample(4096, generator=generator)
        e2_idx = baseline_graph.edge_id_to_idx["E-2"]

        assert stochastic_module.clamp_min == 1
        assert stochastic_module.clamp_max == stochastic_module.L_max == 11
        assert (actual[:, e2_idx, :] > 5).any()
        assert actual.min() >= 1
        assert actual.max() <= 11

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


class TestEdgeDaySampling:
    def test_resolved_edge_moments_and_support(
        self,
        retail_edge_day_module,
        retail_graph,
    ):
        expected = {
            "E-1": (3.0, 1.0),
            "E-2": (5.0, 1.5),
            "E-9": (2.0, 0.5),
            "E-7": (4.0, 1.0),
            "E-17": (1.0, 0.25),
        }
        for edge_id, (mean, std) in expected.items():
            edge_idx = retail_graph.edge_id_to_idx[edge_id]
            assert retail_edge_day_module.mu_e[edge_idx].item() == pytest.approx(mean)
            assert retail_edge_day_module.sigma_e[edge_idx].item() == pytest.approx(std)

        assert (retail_edge_day_module.clamp_min, retail_edge_day_module.clamp_max) == (1, 8)

    def test_one_edge_day_draw_is_shared_across_skus_but_not_edges_or_environments(
        self,
        retail_edge_day_module,
        retail_graph,
        device,
    ):
        generator = torch.Generator(device=device)
        generator.manual_seed(13)
        actual = retail_edge_day_module.sample(256, generator=generator)

        assert actual.shape == (256, retail_graph.num_edges, retail_graph.num_skus)
        assert actual.dtype == torch.int64
        assert actual.device == torch.device(device)
        assert torch.equal(actual, actual[:, :, :1].expand_as(actual))
        assert actual[:, :, 0].unique(dim=0).shape[0] > 1
        assert actual[:, :, 0].unique(dim=1).shape[1] > 1

    def test_round_then_clip_and_clip_mask(self, retail_graph, device):
        config = ActualLeadTimeConfig(
            mode="stochastic",
            family="normal",
            bucket_semantics="discrete_arrival_buckets",
            integer_projection="round",
            clamp_min=2,
            clamp_max=4,
            sampling_scope="edge_day",
            edge_groups={
                "INBOUND": {"mean": 1.49, "std": 0.0},
                "DELIVERY": {"mean": 4.51, "std": 0.0},
            },
        )
        module = LeadTimeModule(config, retail_graph, device=device)
        actual, clipped = module.sample_edge_day(3)

        inbound = retail_graph.edge_id_to_idx["E-1"]
        delivery = retail_graph.edge_id_to_idx["E-9"]
        assert (actual[:, inbound] == 2).all()
        assert (actual[:, delivery] == 4).all()
        assert clipped[:, inbound].all()
        assert clipped[:, delivery].all()
        assert actual.min() >= module.clamp_min
        assert actual.max() <= module.clamp_max == module.L_max

    def test_legacy_scratch_shape_reuses_only_edge_draw_count(
        self,
        retail_edge_day_module,
        retail_graph,
        device,
    ):
        batch_size = 4
        edge_out = torch.empty(
            batch_size,
            retail_graph.num_edges,
            dtype=torch.float32,
            device=device,
        )
        legacy_out = torch.empty(
            batch_size,
            retail_graph.num_edges,
            retail_graph.num_skus,
            dtype=torch.float32,
            device=device,
        )
        edge_generator = torch.Generator(device=device).manual_seed(901)
        legacy_generator = torch.Generator(device=device).manual_seed(901)

        edge_actual = retail_edge_day_module.sample(
            batch_size,
            generator=edge_generator,
            out=edge_out,
        )
        legacy_actual = retail_edge_day_module.sample(
            batch_size,
            generator=legacy_generator,
            out=legacy_out,
        )

        assert torch.equal(edge_actual, legacy_actual)
        assert torch.equal(edge_generator.get_state(), legacy_generator.get_state())

    def test_edge_day_supports_graph_paths_outside_forecast_groupings(
        self,
        stochastic_config,
        baseline_graph,
        device,
    ):
        raw = stochastic_config.model_dump()
        raw["sampling_scope"] = "edge_day"
        raw["clamp_max"] = 8
        config = ActualLeadTimeConfig.model_validate(raw)

        module = LeadTimeModule(config, baseline_graph, device=device)
        first_generator = torch.Generator(device=device).manual_seed(73)
        second_generator = torch.Generator(device=device).manual_seed(73)

        first = module.sample(256, generator=first_generator)
        second = module.sample(256, generator=second_generator)

        assert first.shape == (
            256,
            baseline_graph.num_edges,
            baseline_graph.num_skus,
        )
        assert first.dtype == torch.int64
        assert first.device == torch.device(device)
        assert torch.equal(first, second)
        assert torch.equal(first, first[:, :, :1].expand_as(first))
        assert first.min() >= module.clamp_min
        assert first.max() <= module.clamp_max

    @pytest.mark.parametrize("sampling_scope", ["edge_sku_day", "edge_day"])
    def test_finite_float32_extremes_remain_within_explicit_support(
        self,
        sampling_scope,
        retail_graph,
        device,
    ):
        float32_max = float.fromhex("0x1.fffffep127")
        config = ActualLeadTimeConfig(
            mode="stochastic",
            family="normal",
            bucket_semantics="discrete_arrival_buckets",
            integer_projection="round",
            clamp_min=2,
            clamp_max=4,
            sampling_scope=sampling_scope,
            edge_groups={
                "INBOUND": {"mean": float32_max, "std": float32_max},
                "DELIVERY": {"mean": float32_max, "std": float32_max},
            },
        )
        generator = torch.Generator(device=device).manual_seed(77)

        actual = LeadTimeModule(config, retail_graph, device=device).sample(
            64,
            generator=generator,
        )

        assert actual.dtype == torch.int64
        assert actual.min() >= 2
        assert actual.max() <= 4

    def test_smallest_positive_float32_moments_survive_module_construction(
        self,
        retail_graph,
        device,
    ):
        smallest_positive_float32 = float.fromhex("0x1p-149")
        config = ActualLeadTimeConfig(
            mode="stochastic",
            family="normal",
            bucket_semantics="discrete_arrival_buckets",
            integer_projection="round",
            clamp_min=1,
            clamp_max=4,
            sampling_scope="edge_day",
            edge_groups={
                "INBOUND": {"mean": 3.0, "std": 1.0},
                "TRANSFER": {"mean": 2.0, "std": 0.0},
                "DELIVERY": {
                    "mean": smallest_positive_float32,
                    "std": smallest_positive_float32,
                },
            },
            edge_overrides={
                "E-1": {
                    "mean": smallest_positive_float32,
                    "std": smallest_positive_float32,
                }
            },
        )

        module = LeadTimeModule(config, retail_graph, device=device)
        group_edge = retail_graph.edge_id_to_idx["E-17"]
        override_edge = retail_graph.edge_id_to_idx["E-1"]
        for edge_idx in (group_edge, override_edge):
            assert module.mu_e[edge_idx] > 0
            assert module.sigma_e[edge_idx] > 0
            assert module.mu_e[edge_idx].item() == smallest_positive_float32
            assert module.sigma_e[edge_idx].item() == smallest_positive_float32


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

    def test_default_scope_has_exact_seeded_output_with_authored_support(
        self,
        stochastic_config,
        baseline_graph,
    ):
        assert stochastic_config.sampling_scope == "edge_sku_day"
        module = LeadTimeModule(stochastic_config, baseline_graph, device="cpu")
        generator = torch.Generator(device="cpu").manual_seed(7)

        actual = module.sample(1, generator=generator)
        expected = torch.tensor(
            [
                [2, 3, 4, 2, 3, 3, 2, 2, 4, 2],
                [3, 4, 6, 7, 5, 7, 3, 5, 8, 5],
                [2, 2, 3, 2, 2, 2, 1, 2, 1, 2],
                [3, 3, 4, 4, 4, 5, 4, 4, 4, 4],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                [2, 2, 1, 1, 2, 2, 3, 2, 2, 1],
                [3, 3, 2, 3, 3, 3, 3, 4, 4, 3],
            ],
            dtype=torch.int64,
        )

        assert torch.equal(actual, expected.unsqueeze(0))

    def test_default_scope_preserves_legacy_precision_and_draw_schedule(
        self,
        baseline_graph,
    ):
        precise_mean = 2.50000001
        config = ActualLeadTimeConfig(
            mode="stochastic",
            family="normal",
            bucket_semantics="discrete_arrival_buckets",
            integer_projection="round",
            clamp_max=3,
            edge_groups={
                "INBOUND": {"mean": precise_mean, "std": 1.0},
                "DELIVERY": {"mean": 1.5, "std": 1.0},
                "TRANSFER": {"mean": 1.0, "std": 1.0},
            },
        )
        assert {"sampling_scope", "clamp_min"}.isdisjoint(config.model_fields_set)
        assert "clamp_max" in config.model_fields_set
        assert config.edge_groups["INBOUND"].mean == precise_mean

        module = LeadTimeModule(config, baseline_graph, device="cpu")
        assert module.L_max == 3

        batch_size = 4
        expected_generator = torch.Generator(device="cpu").manual_seed(0)
        raw = torch.empty(
            batch_size,
            *module.mu_ek.shape,
            dtype=torch.float32,
            device="cpu",
        )
        raw.normal_(mean=0.0, std=1.0, generator=expected_generator)
        raw.mul_(module.sigma_ek.unsqueeze(0)).add_(module.mu_ek.unsqueeze(0))
        expected = raw.round().long().clamp(min=1, max=module.L_max)

        actual_generator = torch.Generator(device="cpu").manual_seed(0)
        actual = module.sample(batch_size, generator=actual_generator)

        assert expected.max() == module.L_max
        assert torch.equal(actual, expected)
        assert torch.equal(actual_generator.get_state(), expected_generator.get_state())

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
        config = ActualLeadTimeConfig(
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
        config = ActualLeadTimeConfig(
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
        config = ActualLeadTimeConfig(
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
        config = ActualLeadTimeConfig(
            mode="stochastic",
            family="normal",
            bucket_semantics="discrete_arrival_buckets",
            integer_projection="floor",
            clamp_max=4,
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
        config = ActualLeadTimeConfig(
            mode="stochastic",
            family="normal",
            bucket_semantics="discrete_arrival_buckets",
            integer_projection="ceil",
            clamp_max=4,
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


@pytest.mark.parametrize(
    ("config_fixture", "graph_fixture", "expected"),
    [
        ("fixed_config", "baseline_graph", 5),
        ("stochastic_config", "baseline_graph", 11),
        ("retail_fixed_config", "retail_graph", 5),
        ("retail_stochastic_config", "retail_graph", 5),
    ],
)
def test_configured_pipeline_depth(request, config_fixture, graph_fixture, expected, device):
    config = request.getfixturevalue(config_fixture)
    graph = request.getfixturevalue(graph_fixture)
    module = LeadTimeModule(config, graph, device=device)
    assert _compute_lmax(config, module.mu_e) == expected
    assert module.L_max == expected


@pytest.mark.parametrize("case", ["all_overridden", "float32_round_boundary"])
def test_implicit_fixed_support_reproductions(case, baseline_graph, device):
    raw = dict(
        mode="fixed", family="deterministic",
        bucket_semantics="discrete_arrival_buckets", integer_projection="round",
        edge_groups={name: {"mean": 1000.0 if case == "all_overridden" else 1.49999999}
                     for name in ("INBOUND", "DELIVERY", "TRANSFER")},
    )
    if case == "all_overridden":
        raw["edge_overrides"] = {edge: {"mean": 1.0} for edge in baseline_graph.edge_id_to_idx}
    module = LeadTimeModule(ActualLeadTimeConfig.model_validate(raw), baseline_graph, device)
    expected = 1 if case == "all_overridden" else 2
    assert module.L_max == expected
    assert torch.equal(module.sample(2), torch.full_like(module.lead_times_ek, expected))


@pytest.mark.parametrize(
    "projection,mean,expected",
    [
        ("floor", 1.99999999, 2), ("floor", 1.9999998, 1),
        ("ceil", 2.00000001, 2), ("ceil", 2.0000003, 3),
        ("round", 1.5, 2), ("round", 2.5, 2),
        ("round", 2.50000001, 2), ("round", 2.5000003, 3),
        ("round", 1.4999998, 1), ("floor", 0.5, 1),
    ],
)
def test_implicit_fixed_float32_projection_boundaries(projection, mean, expected, baseline_graph, device):
    config = ActualLeadTimeConfig.model_validate(dict(
        mode="fixed", family="deterministic", bucket_semantics="discrete_arrival_buckets",
        integer_projection=projection,
        edge_groups={name: {"mean": mean} for name in ("INBOUND", "DELIVERY", "TRANSFER")},
    ))
    module = LeadTimeModule(config, baseline_graph, device)
    assert config.edge_groups["INBOUND"].mean == mean
    assert module.L_max == expected
    torch.testing.assert_close(module.sample(2), torch.full_like(module.lead_times_ek, expected))


def test_implicit_fixed_support_ignores_unused_group_and_respects_partial_overrides(retail_graph, device):
    config = ActualLeadTimeConfig.model_validate(dict(
        mode="fixed", family="deterministic", bucket_semantics="discrete_arrival_buckets",
        integer_projection="round",
        edge_groups={"INBOUND": {"mean": 4.0}, "DELIVERY": {"mean": 2.0},
                     "TRANSFER": {"mean": 1000.0}},
        edge_overrides={"E-1": {"mean": 1.0}, "E-9": {"std": 0.0}},
    ))
    module = LeadTimeModule(config, retail_graph, device)
    assert module.L_max == 4
    expected = torch.full_like(module.lead_times_ek, 2)
    expected[retail_graph.edge_id_to_idx["E-1"]] = 1
    expected[retail_graph.lane_types == 0] = 4
    expected[retail_graph.edge_id_to_idx["E-1"]] = 1
    torch.testing.assert_close(module.sample(2), expected)


@pytest.mark.parametrize("clamp_max,expected", [(1, 1), (7, 2)])
def test_explicit_fixed_support_remains_authoritative(clamp_max, expected, baseline_graph, device):
    config = ActualLeadTimeConfig.model_validate(dict(
        mode="fixed", family="deterministic", bucket_semantics="discrete_arrival_buckets",
        integer_projection="round", clamp_max=clamp_max,
        edge_groups={name: {"mean": 1.49999999} for name in ("INBOUND", "DELIVERY", "TRANSFER")},
    ))
    module = LeadTimeModule(config, baseline_graph, device)
    generator = torch.Generator(device=device).manual_seed(7)
    before = generator.get_state().clone()
    assert module.L_max == clamp_max
    torch.testing.assert_close(module.sample(2, generator=generator), torch.full_like(module.lead_times_ek, expected))
    assert torch.equal(generator.get_state(), before)
