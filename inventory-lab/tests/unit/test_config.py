"""Unit tests for config schema and Pydantic models.

Coverage:
- All existing YAML files parse and validate successfully.
- Invalid configs (missing nodes, s >= S, bad device strings, etc.) raise
  clear ValidationError with field-level messages.
- Experiment config loader resolves sub-config path references correctly.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from inventory_lab.config import (
    ComputeConfig,
    CostConfig,
    DemandConfig,
    EvaluationConfig,
    LeadTimeConfig,
    NetworkConfig,
    SimulatorConfig,
    SSNodeParams,
    SSPolicyConfig,
    SSSkuParams,
    TrainingConfig,
    load_compute_config,
    load_experiment,
)
from inventory_lab.config.compute import (
    DEFAULT_COMPUTE_CONFIG_PATH,
    DEVICE_SOURCE_SENTINEL,
    resolve_device_sentinel,
)
from inventory_lab.config.experiment import validate_experiment_consistency
from inventory_lab.config.simulator import resolve_device
from inventory_lab.envs import load_experiment_components
from inventory_lab.graph.compiler import compile_graph

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_yaml(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Existing YAML round-trip tests
# ---------------------------------------------------------------------------


@pytest.mark.regression
class TestExistingYAMLs:
    """All YAML files in configs/ must parse without error.

    These tests validate structural correctness (parses, required keys
    present, types sound, invariants hold). They deliberately avoid
    asserting specific numeric values so they don't break when someone
    tunes a config parameter.
    """

    def test_demand_normal_iid(self) -> None:
        raw = _load_yaml(CONFIGS_DIR / "demand" / "normal_iid.yaml")
        cfg = DemandConfig(**raw)
        assert isinstance(cfg.name, str) and len(cfg.name) > 0
        assert cfg.family == "normal"
        assert cfg.on_device_sampling is True
        assert len(cfg.target_nodes) > 0
        for node_name, params in cfg.target_nodes.items():
            if params.per_sku is not None:
                for sku_id, sku_params in params.per_sku.items():
                    assert sku_params.mean > 0, f"{node_name}/{sku_id}: mean must be positive"
                    assert sku_params.std >= 0, f"{node_name}/{sku_id}: std must be non-negative"

    def test_lead_times_fixed(self) -> None:
        raw = _load_yaml(CONFIGS_DIR / "lead_times" / "fixed.yaml")
        cfg = LeadTimeConfig(**raw)
        assert isinstance(cfg.name, str) and len(cfg.name) > 0
        assert cfg.mode == "fixed"
        assert cfg.family == "deterministic"
        assert len(cfg.edge_groups) > 0
        for group_name, group_params in cfg.edge_groups.items():
            assert group_params.mean >= 1, f"{group_name}: mean lead time must be >= 1"
        for edge_id, override in (cfg.edge_overrides or {}).items():
            assert override.mean is None or override.mean >= 1, (
                f"{edge_id}: override mean must be >= 1"
            )

    def test_lead_times_stochastic(self) -> None:
        raw = _load_yaml(CONFIGS_DIR / "lead_times" / "stochastic.yaml")
        cfg = LeadTimeConfig(**raw)
        assert isinstance(cfg.name, str) and len(cfg.name) > 0
        assert cfg.mode == "stochastic"
        assert cfg.on_device_sampling is True
        for group_name, group_params in cfg.edge_groups.items():
            assert group_params.mean >= 1, f"{group_name}: mean lead time must be >= 1"
            assert group_params.std is not None and group_params.std > 0, (
                f"{group_name}: stochastic mode requires positive std"
            )

    def test_costs_baseline(self) -> None:
        raw = _load_yaml(CONFIGS_DIR / "costs" / "baseline_costs.yaml")
        cfg = CostConfig(**raw)
        assert isinstance(cfg.name, str) and len(cfg.name) > 0
        assert cfg.reward_mode in ("negative_total_cost",)
        for node, val in cfg.holding_cost.items():
            assert val >= 0, f"holding_cost[{node}] must be non-negative"
        for node, val in cfg.lost_sales_penalty.items():
            assert val >= 0, f"lost_sales_penalty[{node}] must be non-negative"
        assert cfg.variable_order_cost.default_per_unit >= 0

    def test_policy_ss(self) -> None:
        raw = _load_yaml(CONFIGS_DIR / "policies" / "ss_policy.yaml")
        cfg = SSPolicyConfig(**raw)
        assert cfg.family == "sS"
        assert len(cfg.parameters) > 0
        for node_id, params in cfg.parameters.items():
            if params.per_sku is not None:
                for sku_id, sku_params in params.per_sku.items():
                    assert sku_params.s < sku_params.S, (
                        f"s >= S for node '{node_id}' sku '{sku_id}'"
                    )
            else:
                assert params.s is not None and params.S is not None
                assert params.s < params.S, f"s >= S for node '{node_id}'"

    def test_simulator_gpu_batched(self) -> None:
        raw = _load_yaml(CONFIGS_DIR / "simulator" / "gpu_batched.yaml")
        cfg = SimulatorConfig(**raw)
        # gpu_batched.yaml inherits its device from configs/runtime/compute.yaml
        # via the device_source sentinel; load_experiment() resolves it.
        assert cfg.device is None
        assert cfg.device_source == "experiment_compute"
        assert cfg.dtype in ("float32", "float64")
        assert cfg.num_envs > 0
        assert cfg.episode_horizon > 0

    def test_training_ppo_small(self) -> None:
        raw = _load_yaml(CONFIGS_DIR / "training" / "ppo_small.yaml")
        cfg = TrainingConfig(**raw)
        assert cfg.algorithm == "ppo"
        assert cfg.policy.family == "mlp"
        assert len(cfg.policy.hidden_sizes) > 0
        assert cfg.optimizer.lr > 0

    def test_evaluation_monte_carlo(self) -> None:
        raw = _load_yaml(CONFIGS_DIR / "evaluation" / "monte_carlo.yaml")
        cfg = EvaluationConfig(**raw)
        assert cfg.num_episodes > 0
        assert isinstance(cfg.seed_mode, str)
        assert len(cfg.metrics) > 0

    def test_experiment_baseline(self) -> None:
        exp = load_experiment(
            CONFIGS_DIR / "experiments" / "baseline_experiment.yaml",
            base_dir=REPO_ROOT,
        )
        assert isinstance(exp.metadata.name, str) and len(exp.metadata.name) > 0
        assert isinstance(exp.metadata.seed, int)
        assert exp.demand.family in ("normal", "poisson")
        assert exp.lead_time.mode in ("fixed", "stochastic")
        assert isinstance(exp.simulator.device, str) and len(exp.simulator.device) > 0
        assert exp.policy.family == "sS"
        assert exp.network.exists()
        assert exp.execution is not None


class TestEvaluationWindowConfig:
    def _evaluation_data(self) -> dict:
        return {
            "name": "window_test",
            "num_episodes": 2,
            "seed_mode": "explicit_list",
            "seeds": [0],
            "metrics": ["total_cost"],
        }

    def test_local_window_validation(self) -> None:
        data = self._evaluation_data()
        data.update({"warmup_steps": 2, "measurement_steps": 3})
        cfg = EvaluationConfig(**data)
        assert cfg.warmup_steps == 2
        assert cfg.measurement_steps == 3

    def test_negative_warmup_is_rejected(self) -> None:
        data = self._evaluation_data()
        data["warmup_steps"] = -1
        with pytest.raises(ValidationError, match="warmup_steps"):
            EvaluationConfig(**data)

    def test_nonpositive_measurement_is_rejected(self) -> None:
        data = self._evaluation_data()
        data["measurement_steps"] = 0
        with pytest.raises(ValidationError, match="measurement_steps"):
            EvaluationConfig(**data)

    def test_legacy_experiment_resolves_full_horizon_measurement(self) -> None:
        exp = load_experiment(
            CONFIGS_DIR / "experiments" / "baseline_experiment.yaml",
            base_dir=REPO_ROOT,
        )
        assert exp.evaluation.warmup_steps == 0
        assert exp.evaluation.measurement_steps == exp.simulator.episode_horizon == 90

    def test_window_sum_must_equal_simulator_horizon(self, tmp_path: Path) -> None:
        evaluation = _load_yaml(CONFIGS_DIR / "evaluation" / "monte_carlo.yaml")
        evaluation["warmup_steps"] = 1
        evaluation["measurement_steps"] = 2
        evaluation_path = tmp_path / "invalid_window.yaml"
        evaluation_path.write_text(yaml.safe_dump(evaluation), encoding="utf-8")

        experiment = _load_yaml(CONFIGS_DIR / "experiments" / "baseline_experiment.yaml")
        experiment["evaluation"] = str(evaluation_path)
        experiment_path = tmp_path / "invalid_window_experiment.yaml"
        experiment_path.write_text(yaml.safe_dump(experiment), encoding="utf-8")

        with pytest.raises(ValidationError, match="must equal simulator episode_horizon"):
            load_experiment(experiment_path, base_dir=REPO_ROOT)

# ---------------------------------------------------------------------------
# NetworkConfig validators
# ---------------------------------------------------------------------------


class TestNetworkConfig:
    """Structural validators for NetworkConfig."""

    def _minimal_network(self) -> dict:
        return {
            "name": "test_net",
            "nodes": [
                {"id": "S", "type": "supplier"},
                {"id": "W", "type": "warehouse"},
                {"id": "R", "type": "retailer"},
            ],
            "edges": [
                {"id": "E1", "source": "S", "target": "W"},
                {"id": "E2", "source": "W", "target": "R"},
            ],
        }

    def test_valid_network(self) -> None:
        cfg = NetworkConfig(**self._minimal_network())
        assert len(cfg.nodes) == 3
        assert len(cfg.edges) == 2

    def test_duplicate_node_ids_rejected(self) -> None:
        data = self._minimal_network()
        data["nodes"].append({"id": "W", "type": "warehouse"})  # duplicate
        with pytest.raises(ValidationError, match=r"[Nn]ode ID"):
            NetworkConfig(**data)

    def test_duplicate_edge_ids_rejected(self) -> None:
        data = self._minimal_network()
        data["edges"].append({"id": "E1", "source": "S", "target": "W"})
        with pytest.raises(ValidationError, match=r"[Ee]dge ID"):
            NetworkConfig(**data)

    def test_unknown_edge_source_rejected(self) -> None:
        data = self._minimal_network()
        data["edges"].append({"id": "E3", "source": "GHOST", "target": "W"})
        with pytest.raises(ValidationError, match=r"[Ss]ource"):
            NetworkConfig(**data)

    def test_unknown_edge_target_rejected(self) -> None:
        data = self._minimal_network()
        data["edges"].append({"id": "E3", "source": "S", "target": "GHOST"})
        with pytest.raises(ValidationError, match=r"[Tt]arget"):
            NetworkConfig(**data)

    def test_lost_sales_and_backorders_both_true_rejected(self) -> None:
        data = self._minimal_network()
        data["lost_sales"] = True
        data["backorders"] = True
        with pytest.raises(ValidationError, match="backorder"):
            NetworkConfig(**data)

    def test_initial_inventory_exceeds_storage_rejected(self) -> None:
        data = self._minimal_network()
        data["nodes"][1]["storage_capacity"] = 100
        data["nodes"][1]["initial_inventory"] = 200
        with pytest.raises(ValidationError, match=r"[Ss]torage"):
            NetworkConfig(**data)

    def test_initial_inventory_equal_to_capacity_ok(self) -> None:
        data = self._minimal_network()
        data["nodes"][1]["storage_capacity"] = 100
        data["nodes"][1]["initial_inventory"] = 100
        cfg = NetworkConfig(**data)
        assert cfg.nodes[1].initial_inventory == 100


# ---------------------------------------------------------------------------
# SSNodeParams: s < S validator
# ---------------------------------------------------------------------------


class TestSSNodeParams:
    def test_valid_ss(self) -> None:
        p = SSNodeParams(s=50, S=150)
        assert p.s < p.S

    def test_s_equal_S_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"[Ss]"):
            SSNodeParams(s=100, S=100)

    def test_s_greater_than_S_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"[Ss]"):
            SSNodeParams(s=200, S=100)

    def test_s_negative_valid(self) -> None:
        # Negative s is allowed (IP can go below zero in some models)
        p = SSNodeParams(s=-10, S=100)
        assert p.s < p.S

    def test_valid_per_sku_thresholds(self) -> None:
        p = SSNodeParams(
            per_sku={
                1001: SSSkuParams(s=10, S=20),
                1002: SSSkuParams(s=15, S=30),
            }
        )
        assert p.per_sku is not None
        assert p.per_sku[1001].s < p.per_sku[1001].S

    def test_scalar_and_per_sku_together_rejected(self) -> None:
        with pytest.raises(ValidationError, match="either scalar s/S or per_sku"):
            SSNodeParams(
                s=10,
                S=20,
                per_sku={1001: SSSkuParams(s=10, S=20)},
            )


# ---------------------------------------------------------------------------
# SimulatorConfig: device and dtype validators
# ---------------------------------------------------------------------------


class TestSimulatorConfig:
    def _base_data(self) -> dict:
        return {
            "name": "test_sim",
            "device": "cuda:0",
            "dtype": "float32",
            "num_envs": 8,
            "episode_horizon": 10,
            "reset_mode": "masked_batched_reset",
            "on_device_metrics": True,
            "profile_step_timing": False,
            "strict_determinism": False,
        }

    def test_valid_device_cpu(self) -> None:
        data = self._base_data()
        data["device"] = "cpu"
        cfg = SimulatorConfig(**data)
        assert cfg.device == "cpu"

    def test_valid_device_cuda(self) -> None:
        data = self._base_data()
        data["device"] = "cuda"
        cfg = SimulatorConfig(**data)
        assert cfg.device == "cuda"

    def test_valid_device_cuda_n(self) -> None:
        data = self._base_data()
        data["device"] = "cuda:3"
        cfg = SimulatorConfig(**data)
        assert cfg.device == "cuda:3"

    def test_invalid_device_string(self) -> None:
        data = self._base_data()
        data["device"] = "gpu:0"
        with pytest.raises(ValidationError, match="device"):
            SimulatorConfig(**data)

    def test_invalid_device_empty(self) -> None:
        data = self._base_data()
        data["device"] = ""
        with pytest.raises(ValidationError, match="device"):
            SimulatorConfig(**data)

    def test_invalid_dtype(self) -> None:
        data = self._base_data()
        data["dtype"] = "int32"
        with pytest.raises(ValidationError, match="dtype"):
            SimulatorConfig(**data)

    def test_zero_num_envs_rejected(self) -> None:
        data = self._base_data()
        data["num_envs"] = 0
        with pytest.raises(ValidationError, match="num_envs"):
            SimulatorConfig(**data)

    def test_zero_horizon_rejected(self) -> None:
        data = self._base_data()
        data["episode_horizon"] = 0
        with pytest.raises(ValidationError, match="episode_horizon"):
            SimulatorConfig(**data)


class TestResolveDevice:
    """Tests for runtime device ordinal validation."""

    def test_cpu_passthrough(self) -> None:
        assert resolve_device("cpu") == "cpu"

    @pytest.mark.gpu
    def test_cuda_0_valid(self) -> None:
        assert resolve_device("cuda:0") == "cuda:0"

    def test_cuda_alias_canonicalizes_to_current_device(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import torch

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)

        assert resolve_device("cuda") == "cuda:2"

    def test_invalid_ordinal_raises(self) -> None:
        import torch

        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        count = torch.cuda.device_count()
        with pytest.raises(RuntimeError, match=r"only.*CUDA device"):
            resolve_device(f"cuda:{count + 99}")

    def test_cuda_no_gpu_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import torch

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            resolve_device("cuda:0")


# ---------------------------------------------------------------------------
# ComputeConfig and device_source sentinel resolution
# ---------------------------------------------------------------------------


def _sim_data_with_source() -> dict:
    """Simulator dict using the experiment_compute sentinel."""
    return {
        "name": "test_sim",
        "device_source": DEVICE_SOURCE_SENTINEL,
        "dtype": "float32",
        "num_envs": 8,
        "episode_horizon": 10,
        "reset_mode": "masked_batched_reset",
        "on_device_metrics": False,
        "profile_step_timing": False,
        "strict_determinism": False,
    }


class TestComputeConfig:
    """Compute config loads and validates the device string."""

    def test_default_compute_yaml_loads(self) -> None:
        cfg = load_compute_config(REPO_ROOT / DEFAULT_COMPUTE_CONFIG_PATH)
        assert cfg.name
        assert cfg.device in ("cpu", "cuda") or cfg.device.startswith("cuda:")

    def test_rejects_invalid_device(self) -> None:
        with pytest.raises(ValidationError, match="Invalid device string"):
            ComputeConfig(name="bad", device="gpu:0")

    def test_rejects_extra_fields(self) -> None:
        with pytest.raises(ValidationError):
            ComputeConfig(name="x", device="cpu", extra="nope")  # type: ignore[call-arg]


class TestSimulatorDeviceSource:
    """SimulatorConfig must require exactly one of device or device_source."""

    def test_device_source_only_allows_none_device(self) -> None:
        cfg = SimulatorConfig(**_sim_data_with_source())
        assert cfg.device is None
        assert cfg.device_source == "experiment_compute"

    def test_literal_device_only_allows_none_source(self) -> None:
        data = _sim_data_with_source()
        data.pop("device_source")
        data["device"] = "cpu"
        cfg = SimulatorConfig(**data)
        assert cfg.device == "cpu"
        assert cfg.device_source is None

    def test_rejects_both_device_and_device_source(self) -> None:
        data = _sim_data_with_source()
        data["device"] = "cpu"
        with pytest.raises(ValidationError, match="must not set both"):
            SimulatorConfig(**data)

    def test_rejects_neither_device_nor_device_source(self) -> None:
        data = _sim_data_with_source()
        data.pop("device_source")
        with pytest.raises(ValidationError, match="exactly one of"):
            SimulatorConfig(**data)

    def test_rejects_unknown_device_source(self) -> None:
        data = _sim_data_with_source()
        data["device_source"] = "system_env"
        with pytest.raises(ValidationError):
            SimulatorConfig(**data)


class TestResolveDeviceSentinel:
    """resolve_device_sentinel substitutes the compute device in raw dicts."""

    def _compute(self, device: str = "cuda:0") -> ComputeConfig:
        return ComputeConfig(name="t", device=device)

    def test_substitutes_compute_device_when_sentinel_present(self) -> None:
        raw = {"device_source": DEVICE_SOURCE_SENTINEL, "timeout_sec": 10}
        out = resolve_device_sentinel(raw, self._compute("cuda:3"), context="t")
        assert out["device"] == "cuda:3"
        assert "device_source" not in out

    def test_leaves_explicit_literal_device_untouched(self) -> None:
        raw = {"device": "cpu", "timeout_sec": 10}
        out = resolve_device_sentinel(raw, self._compute("cuda:0"), context="t")
        assert out["device"] == "cpu"

    def test_rejects_both_device_and_device_source(self) -> None:
        raw = {"device": "cpu", "device_source": DEVICE_SOURCE_SENTINEL}
        with pytest.raises(ValueError, match="both 'device' and 'device_source'"):
            resolve_device_sentinel(raw, self._compute(), context="t")

    def test_rejects_unknown_source(self) -> None:
        raw = {"device_source": "random"}
        with pytest.raises(ValueError, match="unknown device_source"):
            resolve_device_sentinel(raw, self._compute(), context="t")


class TestExperimentLoaderResolvesDevice:
    """load_experiment must hand downstream code a literal simulator device."""

    def test_baseline_experiment_resolves_simulator_device(self) -> None:
        exp = load_experiment(
            CONFIGS_DIR / "experiments" / "baseline_experiment.yaml",
            base_dir=REPO_ROOT,
        )
        assert exp.simulator.device == exp.compute.device
        assert exp.simulator.device_source is None
        assert isinstance(exp.simulator.device, str)

    def test_explicit_compute_path_overrides_default(self, tmp_path: Path) -> None:
        compute_path = tmp_path / "cpu_compute.yaml"
        compute_path.write_text("name: cpu_only\ndevice: cpu\n", encoding="utf-8")
        baseline_raw = _load_yaml(CONFIGS_DIR / "experiments" / "baseline_experiment.yaml")
        # Reference the override compute file with an absolute path so it
        # resolves regardless of base_dir (Path("/abs") / "x" == Path("/abs")).
        baseline_raw["compute"] = str(compute_path)
        exp_path = tmp_path / "exp.yaml"
        exp_path.write_text(yaml.safe_dump(baseline_raw), encoding="utf-8")
        exp = load_experiment(exp_path, base_dir=REPO_ROOT)
        assert exp.compute.device == "cpu"
        assert exp.simulator.device == "cpu"


def test_agent_orchestrated_ts1_lead_time_base_config() -> None:
    experiment_path = (
        CONFIGS_DIR / "experiments" / "ts1_lead_time_evaluation_base.yaml"
    )
    exp = load_experiment(experiment_path, base_dir=REPO_ROOT)

    assert exp.metadata.name == "ts1_lead_time_evaluation"
    assert exp.evaluation.num_episodes == 1000
    assert exp.evaluation.seeds == [0, 1, 2, 3, 4]
    assert exp.evaluation.warmup_steps == 365
    assert exp.evaluation.measurement_steps == 730
    assert exp.evaluation.gamma == 1.0
    assert exp.evaluation.aggregation.compute_quantiles == [0.05, 0.5, 0.95]
    assert exp.simulator.num_envs == 16384
    assert exp.simulator.episode_horizon == 1095
    assert exp.evaluation.warmup_steps + exp.evaluation.measurement_steps == 1095
    assert exp.simulator.dtype == "float32"
    assert exp.simulator.reset_mode == "masked_batched_reset"
    assert exp.simulator.on_device_metrics is True
    assert exp.simulator.profile_step_timing is True
    assert exp.simulator.strict_determinism is False

    simulator_raw = _load_yaml(CONFIGS_DIR / "simulator" / "ts1_lead_time_evaluation.yaml")
    assert simulator_raw["device_source"] == DEVICE_SOURCE_SENTINEL
    assert "device" not in simulator_raw
    assert exp.compute.device == "cpu"
    assert exp.simulator.device == exp.compute.device
    assert exp.simulator.device_source is None

    components = load_experiment_components(exp)

    assert components.device == "cpu"
    assert components.graph.num_nodes == 18
    assert components.graph.num_edges == 25
    assert components.graph.num_skus == 40
    assert exp.lead_time.mode == "stochastic"
    assert exp.lead_time.family == "normal"
    assert exp.lead_time.bucket_semantics == "discrete_arrival_buckets"
    assert exp.lead_time.sampling_scope == "edge_day"
    assert exp.lead_time.on_device_sampling is True
    assert exp.lead_time.seed_strategy == "per_env_stream"
    assert len(exp.lead_time.edge_overrides) == 5
    assert components.cost_module is not None
    assert components.demand_sampler is not None
    assert components.lead_time_module.clamp_min == 1
    assert components.lead_time_module.clamp_max == 95
    assert components.lead_time_module.mu_ek.shape == (25, 40)
    assert set(components.lead_time_module.mu_e.tolist()) == {7.0, 21.0, 45.0}
    assert set(components.lead_time_module.sigma_e.tolist()) == {2.0, 6.0, 10.0}
    assert callable(components.initial_inventory_fn)


class TestRuntimeConfigDeviceFieldRemoved:
    """training.runtime no longer carries a device field."""

    def test_runtime_config_rejects_legacy_device_field(self) -> None:
        raw = _load_yaml(CONFIGS_DIR / "training" / "ppo_small_ts1.yaml")
        raw["runtime"]["device"] = "cuda:0"  # simulate a legacy override
        with pytest.raises(ValidationError, match="Extra inputs"):
            TrainingConfig(**raw)


# ---------------------------------------------------------------------------
# LeadTimeConfig: stochastic mode validators
# ---------------------------------------------------------------------------


class TestLeadTimeConfig:
    def _fixed_data(self) -> dict:
        return {
            "name": "test_fixed",
            "mode": "fixed",
            "family": "deterministic",
            "bucket_semantics": "discrete_arrival_buckets",
            "integer_projection": "floor",
            "edge_groups": {"INBOUND": {"mean": 3}},
        }

    def _stochastic_data(self) -> dict:
        return {
            "name": "test_stoch",
            "mode": "stochastic",
            "family": "normal",
            "bucket_semantics": "discrete_arrival_buckets",
            "integer_projection": "round",
            "clamp_min": 1,
            "on_device_sampling": True,
            "seed_strategy": "per_env_stream",
            "edge_groups": {"INBOUND": {"mean": 3, "std": 1.0}},
        }

    def test_valid_fixed(self) -> None:
        cfg = LeadTimeConfig(**self._fixed_data())
        assert cfg.mode == "fixed"

    def test_valid_stochastic(self) -> None:
        cfg = LeadTimeConfig(**self._stochastic_data())
        assert cfg.mode == "stochastic"
        assert cfg.edge_groups["INBOUND"].std == 1.0

    def test_sampling_scope_defaults_to_edge_sku_day(self) -> None:
        cfg = LeadTimeConfig(**self._stochastic_data())
        assert cfg.sampling_scope == "edge_sku_day"

    def test_edge_day_sampling_scope_is_accepted(self) -> None:
        data = self._stochastic_data()
        data["sampling_scope"] = "edge_day"
        cfg = LeadTimeConfig(**data)
        assert cfg.sampling_scope == "edge_day"

    def test_unknown_sampling_scope_is_rejected(self) -> None:
        data = self._stochastic_data()
        data["sampling_scope"] = "edge_week"
        with pytest.raises(ValidationError, match="sampling_scope"):
            LeadTimeConfig(**data)

    def test_stochastic_missing_std_in_group(self) -> None:
        data = self._stochastic_data()
        data["edge_groups"]["INBOUND"].pop("std")
        with pytest.raises(ValidationError, match=r"[Ss]td"):
            LeadTimeConfig(**data)

    def test_stochastic_missing_on_device_sampling(self) -> None:
        data = self._stochastic_data()
        data.pop("on_device_sampling")
        with pytest.raises(ValidationError, match="on_device_sampling"):
            LeadTimeConfig(**data)

    def test_stochastic_missing_seed_strategy(self) -> None:
        data = self._stochastic_data()
        data.pop("seed_strategy")
        with pytest.raises(ValidationError, match="seed_strategy"):
            LeadTimeConfig(**data)

    def test_clamp_min_zero_rejected(self) -> None:
        data = self._fixed_data()
        data["clamp_min"] = 0
        with pytest.raises(ValidationError, match="clamp_min"):
            LeadTimeConfig(**data)

    def test_clamp_max_below_clamp_min_rejected(self) -> None:
        data = self._stochastic_data()
        data["clamp_min"] = 5
        data["clamp_max"] = 4
        with pytest.raises(ValidationError, match="clamp_max"):
            LeadTimeConfig(**data)

    def test_clamp_max_below_implicit_minimum_rejected(self) -> None:
        data = self._stochastic_data()
        data.pop("clamp_min")
        data["clamp_max"] = 0
        with pytest.raises(ValidationError, match="clamp_max"):
            LeadTimeConfig(**data)

    def test_edge_group_mean_zero_rejected(self) -> None:
        data = self._fixed_data()
        data["edge_groups"]["INBOUND"]["mean"] = 0
        with pytest.raises(ValidationError, match="mean"):
            LeadTimeConfig(**data)

    def test_edge_group_mean_negative_rejected(self) -> None:
        data = self._fixed_data()
        data["edge_groups"]["INBOUND"]["mean"] = -1
        with pytest.raises(ValidationError, match="mean"):
            LeadTimeConfig(**data)

    @pytest.mark.parametrize(
        ("location", "field_name"),
        [
            pytest.param("group", "mean", id="group-mean"),
            pytest.param("group", "std", id="group-std"),
            pytest.param("override", "mean", id="override-mean"),
            pytest.param("override", "std", id="override-std"),
        ],
    )
    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(float("nan"), id="nan"),
            pytest.param(float("inf"), id="positive-infinity"),
            pytest.param(float("-inf"), id="negative-infinity"),
            pytest.param(float.fromhex("0x1p128"), id="float32-overflow"),
            pytest.param(1e-50, id="float32-underflow"),
        ],
    )
    def test_edge_moments_must_be_finite_and_fit_float32(
        self,
        location: str,
        field_name: str,
        value: float,
    ) -> None:
        data = self._stochastic_data()
        if location == "group":
            data["edge_groups"]["INBOUND"][field_name] = value
        else:
            data["edge_overrides"] = {"E-1": {field_name: value}}

        with pytest.raises(ValidationError, match="finite float32"):
            LeadTimeConfig(**data)


# ---------------------------------------------------------------------------
# DemandConfig validators
# ---------------------------------------------------------------------------


class TestDemandConfig:
    def _base_data(self) -> dict:
        return {
            "name": "test_demand",
            "family": "normal",
            "on_device_sampling": True,
            "nonnegative_projection": "clamp_zero",
            "integer_projection": "round",
            "seed_strategy": "per_env_stream",
            "target_nodes": {
                "retailer_0": {"mean": 30.0, "std": 8.0},
            },
        }

    def _per_sku_data(self) -> dict:
        return {
            "name": "test_demand_per_sku",
            "family": "normal",
            "on_device_sampling": True,
            "nonnegative_projection": "clamp_zero",
            "integer_projection": "round",
            "seed_strategy": "per_env_stream",
            "target_nodes": {
                "retailer_0": {
                    "per_sku": {
                        1001: {"mean": 30.0, "std": 8.0},
                        1002: {"mean": 20.0, "std": 4.0},
                    }
                },
            },
        }

    def test_valid_demand(self) -> None:
        cfg = DemandConfig(**self._base_data())
        assert cfg.target_nodes["retailer_0"].mean == 30.0

    def test_mean_zero_rejected(self) -> None:
        data = self._base_data()
        data["target_nodes"]["retailer_0"]["mean"] = 0.0
        with pytest.raises(ValidationError, match="mean"):
            DemandConfig(**data)

    def test_mean_negative_rejected(self) -> None:
        data = self._base_data()
        data["target_nodes"]["retailer_0"]["mean"] = -5.0
        with pytest.raises(ValidationError, match="mean"):
            DemandConfig(**data)

    def test_std_negative_rejected(self) -> None:
        data = self._base_data()
        data["target_nodes"]["retailer_0"]["std"] = -1.0
        with pytest.raises(ValidationError, match="std"):
            DemandConfig(**data)

    def test_valid_per_sku_demand(self) -> None:
        cfg = DemandConfig(**self._per_sku_data())
        assert cfg.target_nodes["retailer_0"].per_sku is not None
        assert cfg.target_nodes["retailer_0"].per_sku[1002].mean == 20.0

    def test_scalar_and_per_sku_demand_rejected(self) -> None:
        data = self._per_sku_data()
        data["target_nodes"]["retailer_0"]["mean"] = 30.0
        data["target_nodes"]["retailer_0"]["std"] = 8.0
        with pytest.raises(ValidationError, match="either scalar mean/std or per_sku"):
            DemandConfig(**data)


# ---------------------------------------------------------------------------
# CostConfig validators
# ---------------------------------------------------------------------------


class TestCostConfig:
    def _base_data(self) -> dict:
        return {
            "name": "test_costs",
            "reward_mode": "negative_total_cost",
            "holding_cost": {"warehouse_0": 0.5},
            "lost_sales_penalty": {"retailer_0": 10.0},
            "fixed_order_cost": {"warehouse_0": 100.0},
            "variable_order_cost": {"default_per_unit": 1.0},
            "shipping_cost": {"default_per_unit": 0.5},
        }

    def test_valid_cost(self) -> None:
        cfg = CostConfig(**self._base_data())
        assert cfg.holding_cost["warehouse_0"] == 0.5

    def test_negative_holding_cost_rejected(self) -> None:
        data = self._base_data()
        data["holding_cost"]["warehouse_0"] = -1.0
        with pytest.raises(ValidationError, match="holding_cost"):
            CostConfig(**data)

    def test_negative_lost_sales_penalty_rejected(self) -> None:
        data = self._base_data()
        data["lost_sales_penalty"]["retailer_0"] = -5.0
        with pytest.raises(ValidationError, match="lost_sales_penalty"):
            CostConfig(**data)

    def test_negative_variable_order_cost_rejected(self) -> None:
        data = self._base_data()
        data["variable_order_cost"]["default_per_unit"] = -1.0
        with pytest.raises(ValidationError):
            CostConfig(**data)


# ---------------------------------------------------------------------------
# TrainingConfig validators
# ---------------------------------------------------------------------------


class TestTrainingConfig:
    def _base_data(self) -> dict:
        return {
            "name": "test_ppo",
            "algorithm": "ppo",
            "policy": {
                "family": "mlp",
                "hidden_sizes": [256, 256],
                "activation": "relu",
            },
            "optimizer": {"name": "adam", "lr": 3e-4},
            "training": {
                "total_steps": 1000000,
                "rollout_length": 256,
                "minibatch_size": 8192,
                "update_epochs": 4,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "clip_ratio": 0.2,
                "value_loss_coef": 0.5,
                "entropy_coef": 0.0,
            },
        }

    def test_valid_training(self) -> None:
        cfg = TrainingConfig(**self._base_data())
        assert cfg.algorithm == "ppo"
        assert cfg.policy.hidden_sizes == [256, 256]

    def test_observation_clip_positive(self) -> None:
        data = self._base_data()
        data["training"]["observation_clip"] = 10.0

        cfg = TrainingConfig(**data)

        assert cfg.training.observation_clip == pytest.approx(10.0)

    def test_observation_clip_nonpositive_rejected(self) -> None:
        data = self._base_data()
        data["training"]["observation_clip"] = 0.0

        with pytest.raises(ValidationError, match="observation_clip"):
            TrainingConfig(**data)

    def test_reward_clip_positive(self) -> None:
        data = self._base_data()
        data["training"]["normalize_rewards"] = True
        data["training"]["reward_clip"] = 10.0

        cfg = TrainingConfig(**data)

        assert cfg.training.reward_clip == pytest.approx(10.0)

    def test_reward_clip_nonpositive_rejected(self) -> None:
        data = self._base_data()
        data["training"]["reward_clip"] = 0.0

        with pytest.raises(ValidationError, match="reward_clip"):
            TrainingConfig(**data)

    def test_reward_clip_requires_normalize_rewards(self) -> None:
        data = self._base_data()
        data["training"]["normalize_rewards"] = False
        data["training"]["reward_clip"] = 10.0

        with pytest.raises(ValidationError, match="normalize_rewards"):
            TrainingConfig(**data)

    def test_negative_lr_rejected(self) -> None:
        data = self._base_data()
        data["optimizer"]["lr"] = -1e-4
        with pytest.raises(ValidationError, match="lr"):
            TrainingConfig(**data)

    def test_empty_hidden_sizes_rejected(self) -> None:
        data = self._base_data()
        data["policy"]["hidden_sizes"] = []
        with pytest.raises(ValidationError, match="hidden_sizes"):
            TrainingConfig(**data)

    def test_gamma_out_of_range_rejected(self) -> None:
        data = self._base_data()
        data["training"]["gamma"] = 1.5
        with pytest.raises(ValidationError):
            TrainingConfig(**data)


# ---------------------------------------------------------------------------
# load_experiment: path resolution and validation
# ---------------------------------------------------------------------------


class TestLoadExperiment:
    def test_loads_baseline_experiment(self, repo_root: Path) -> None:
        exp = load_experiment(
            repo_root / "configs" / "experiments" / "baseline_experiment.yaml",
            base_dir=repo_root,
        )
        assert isinstance(exp.metadata.name, str) and len(exp.metadata.name) > 0
        assert exp.demand is not None
        assert exp.lead_time is not None
        assert exp.cost is not None
        assert exp.policy is not None
        assert exp.simulator is not None
        assert exp.training is not None
        assert exp.evaluation is not None

    def test_network_path_exists(self, repo_root: Path) -> None:
        exp = load_experiment(
            repo_root / "configs" / "experiments" / "baseline_experiment.yaml",
            base_dir=repo_root,
        )
        assert exp.network.exists()
        assert exp.network.is_dir()

    def test_all_ss_params_valid(self, repo_root: Path) -> None:
        exp = load_experiment(
            repo_root / "configs" / "experiments" / "baseline_experiment.yaml",
            base_dir=repo_root,
        )
        for node_id, params in exp.policy.parameters.items():
            if params.per_sku is not None:
                for sku_id, sku_params in params.per_sku.items():
                    assert sku_params.s < sku_params.S, (
                        f"s >= S for node '{node_id}' sku '{sku_id}'"
                    )
            else:
                assert params.s is not None and params.S is not None
                assert params.s < params.S, f"s >= S for node '{node_id}'"

    def test_missing_experiment_file_raises(self, repo_root: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_experiment(repo_root / "configs" / "experiments" / "nonexistent.yaml")

    def test_experiment_metadata_seed(self, repo_root: Path) -> None:
        exp = load_experiment(
            repo_root / "configs" / "experiments" / "baseline_experiment.yaml",
            base_dir=repo_root,
        )
        assert isinstance(exp.metadata.seed, int)

    def test_execution_mode(self, repo_root: Path) -> None:
        exp = load_experiment(
            repo_root / "configs" / "experiments" / "baseline_experiment.yaml",
            base_dir=repo_root,
        )
        assert exp.execution is not None
        assert isinstance(exp.execution.mode, str)


class TestExperimentConsistency:
    pytestmark = pytest.mark.regression

    def test_baseline_experiment_consistent_with_graph(self, repo_root: Path) -> None:
        exp = load_experiment(
            repo_root / "configs" / "experiments" / "baseline_experiment.yaml",
            base_dir=repo_root,
        )
        graph = compile_graph(exp.network, device="cpu")
        errors = validate_experiment_consistency(exp, graph)
        assert errors == []

    def test_unserviceable_demand_sku_is_rejected(self, repo_root: Path) -> None:
        exp = load_experiment(
            repo_root / "configs" / "experiments" / "baseline_experiment.yaml",
            base_dir=repo_root,
        )
        graph = compile_graph(exp.network, device="cpu")

        demand_dict = exp.demand.model_dump()
        # retailer_0 cannot be supplied with SKU 1004 in baseline_structure.
        demand_dict["target_nodes"]["retailer_0"]["per_sku"][1004] = {
            "mean": 24.0,
            "std": 6.0,
        }
        bad_exp = exp.model_copy(update={"demand": DemandConfig(**demand_dict)})

        errors = validate_experiment_consistency(bad_exp, graph)
        assert any("retailer_0" in msg and "no inbound supply path" in msg for msg in errors)

    def test_unserviceable_policy_sku_is_rejected(self, repo_root: Path) -> None:
        exp = load_experiment(
            repo_root / "configs" / "experiments" / "baseline_experiment.yaml",
            base_dir=repo_root,
        )
        graph = compile_graph(exp.network, device="cpu")

        policy_dict = exp.policy.model_dump()
        # retailer_0 cannot be supplied with SKU 1004 in baseline_structure.
        policy_dict["parameters"]["retailer_0"]["per_sku"][1004] = {"s": 50, "S": 100}
        bad_exp = exp.model_copy(update={"policy": SSPolicyConfig(**policy_dict)})

        errors = validate_experiment_consistency(bad_exp, graph)
        assert any(
            "retailer_0" in msg and "1004" in msg and "no inbound supply path" in msg
            for msg in errors
        )

    def test_scalar_initial_inventory_rejected_for_subset_node(self, repo_root: Path) -> None:
        exp = load_experiment(
            repo_root / "configs" / "experiments" / "baseline_experiment.yaml",
            base_dir=repo_root,
        )
        graph = compile_graph(exp.network, device="cpu")

        sim_dict = exp.simulator.model_dump()
        if sim_dict.get("initial_inventory") is None:
            sim_dict["initial_inventory"] = {}
        sim_dict["initial_inventory"]["retailer_0"] = 130
        bad_exp = exp.model_copy(update={"simulator": SimulatorConfig(**sim_dict)})

        errors = validate_experiment_consistency(bad_exp, graph)
        assert any("retailer_0" in msg and "scalar value" in msg for msg in errors)

    def test_ineligible_initial_inventory_sku_is_rejected(self, repo_root: Path) -> None:
        exp = load_experiment(
            repo_root / "configs" / "experiments" / "baseline_experiment.yaml",
            base_dir=repo_root,
        )
        graph = compile_graph(exp.network, device="cpu")

        sim_dict = exp.simulator.model_dump()
        if sim_dict.get("initial_inventory") is None:
            sim_dict["initial_inventory"] = {}
        sim_dict["initial_inventory"]["retailer_0"] = {1001: 130, 1004: 100}
        bad_exp = exp.model_copy(update={"simulator": SimulatorConfig(**sim_dict)})

        errors = validate_experiment_consistency(bad_exp, graph)
        assert any(
            "retailer_0" in msg and "1004" in msg and "no inbound supply path" in msg
            for msg in errors
        )

    def test_unknown_initial_inventory_node_is_rejected(self, repo_root: Path) -> None:
        """Regression: typos in initial_inventory node names must raise errors."""
        exp = load_experiment(
            repo_root / "configs" / "experiments" / "baseline_experiment.yaml",
            base_dir=repo_root,
        )
        graph = compile_graph(exp.network, device="cpu")

        sim_dict = exp.simulator.model_dump()
        if sim_dict.get("initial_inventory") is None:
            sim_dict["initial_inventory"] = {}
        sim_dict["initial_inventory"]["warehous_0"] = 100  # typo
        bad_exp = exp.model_copy(update={"simulator": SimulatorConfig(**sim_dict)})

        errors = validate_experiment_consistency(bad_exp, graph)
        assert any("warehous_0" in msg and "not in graph nodes" in msg for msg in errors)

    @pytest.mark.parametrize(
        ("experiment_file", "expected_name"),
        [
            ("ts1_experiment.yaml", "test_structure_1_single_gpu"),
            ("ts1_multigpu_fast_experiment.yaml", "test_structure_1_multigpu_fast"),
            ("ts1_multigpu_scaleout_experiment.yaml", "test_structure_1_multigpu_scaleout"),
        ],
    )
    def test_ts1_experiment_consistent_with_graph(
        self,
        repo_root: Path,
        experiment_file: str,
        expected_name: str,
    ) -> None:
        """Regression: test_structure_1 experiments must load and pass consistency."""
        exp = load_experiment(
            repo_root / "configs" / "experiments" / experiment_file,
            base_dir=repo_root,
        )
        assert exp.metadata.name == expected_name
        assert exp.network.exists()
        assert exp.network.is_dir()

        graph = compile_graph(exp.network, device="cpu")
        assert graph.num_nodes == 18
        assert graph.num_edges == 25

        errors = validate_experiment_consistency(exp, graph)
        assert errors == [], f"Consistency errors: {errors}"


class TestMissingNetworkKey:
    """Regression: missing or empty 'network' key must fail fast."""

    def test_missing_network_key_raises(self, tmp_path: Path) -> None:
        exp_yaml = tmp_path / "no_network.yaml"
        exp_yaml.write_text(
            yaml.dump(
                {
                    "metadata": {"name": "test", "seed": 1},
                    "demand": "configs/demand/normal_iid.yaml",
                    "lead_time": "configs/lead_times/fixed_deterministic.yaml",
                    "cost": "configs/cost/baseline.yaml",
                    "policy": "configs/policy/ss_baseline.yaml",
                    "simulator": "configs/simulator/gpu_batched.yaml",
                    "training": "configs/training/ppo_small.yaml",
                    "evaluation": "configs/evaluation/mc_1024.yaml",
                }
            )
        )
        with pytest.raises(ValueError, match="missing a required non-empty 'network'"):
            load_experiment(exp_yaml, base_dir=REPO_ROOT)

    def test_empty_network_key_raises(self, tmp_path: Path) -> None:
        exp_yaml = tmp_path / "empty_network.yaml"
        exp_yaml.write_text(
            yaml.dump(
                {
                    "metadata": {"name": "test", "seed": 1},
                    "network": "",
                    "demand": "configs/demand/normal_iid.yaml",
                    "lead_time": "configs/lead_times/fixed_deterministic.yaml",
                    "cost": "configs/cost/baseline.yaml",
                    "policy": "configs/policy/ss_baseline.yaml",
                    "simulator": "configs/simulator/gpu_batched.yaml",
                    "training": "configs/training/ppo_small.yaml",
                    "evaluation": "configs/evaluation/mc_1024.yaml",
                }
            )
        )
        with pytest.raises(ValueError, match="missing a required non-empty 'network'"):
            load_experiment(exp_yaml, base_dir=REPO_ROOT)


class TestExtraFieldsRejected:
    """Regression: unknown fields in config models must raise ValidationError."""

    def test_demand_config_rejects_extra(self) -> None:
        with pytest.raises(ValidationError, match="extra_forbidden"):
            DemandConfig(
                name="test",
                family="normal",
                on_device_sampling=True,
                nonnegative_projection="clamp_zero",
                integer_projection="floor",
                seed_strategy="global",
                target_nodes={},
                unknown_field="bad",
            )

    def test_cost_config_rejects_extra(self) -> None:
        with pytest.raises(ValidationError, match="extra_forbidden"):
            CostConfig(
                name="test",
                reward_mode="negative_total_cost",
                holding_cost={},
                lost_sales_penalty={},
                fixed_order_cost={},
                variable_order_cost={"default_per_unit": 0.1},
                shipping_cost={"default_per_unit": 0.05},
                bogus_key=42,
            )

    def test_simulator_config_rejects_extra(self) -> None:
        with pytest.raises(ValidationError, match="extra_forbidden"):
            SimulatorConfig(
                name="test",
                device="cpu",
                dtype="float32",
                num_envs=4,
                episode_horizon=10,
                reset_mode="masked_batched_reset",
                on_device_metrics=True,
                profile_step_timing=False,
                strict_determinism=False,
                oops=True,
            )

    def test_training_config_rejects_extra(self) -> None:
        with pytest.raises(ValidationError, match="extra_forbidden"):
            TrainingConfig(
                name="test",
                algorithm="ppo",
                policy={"family": "mlp", "hidden_sizes": [64], "activation": "relu"},
                optimizer={"name": "adam", "lr": 0.001},
                training={
                    "total_steps": 100,
                    "rollout_length": 10,
                    "minibatch_size": 4,
                    "update_epochs": 2,
                    "gamma": 0.99,
                    "gae_lambda": 0.95,
                    "clip_ratio": 0.2,
                    "value_loss_coef": 0.5,
                    "entropy_coef": 0.01,
                },
                extra_bad="nope",
            )


# ---------------------------------------------------------------------------
# Code review fixes: seed_mode and strict_determinism constraints
# ---------------------------------------------------------------------------


class TestSeedModeConstraint:
    """seed_mode='sequential' is no longer accepted."""

    def test_sequential_seed_mode_rejected(self) -> None:
        with pytest.raises(ValidationError):
            EvaluationConfig(
                name="test",
                num_episodes=10,
                seed_mode="sequential",
                seeds=[0],
                metrics=["total_cost"],
            )

    def test_explicit_list_accepted(self) -> None:
        cfg = EvaluationConfig(
            name="test",
            num_episodes=10,
            seed_mode="explicit_list",
            seeds=[0],
            metrics=["total_cost"],
        )
        assert cfg.seed_mode == "explicit_list"


class TestStrictDeterminismConstraint:
    """strict_determinism=true must be rejected until implemented."""

    def test_strict_determinism_true_rejected(self) -> None:
        with pytest.raises(ValidationError, match="not yet implemented"):
            SimulatorConfig(
                name="test",
                device="cpu",
                dtype="float32",
                num_envs=4,
                episode_horizon=10,
                reset_mode="masked_batched_reset",
                on_device_metrics=True,
                profile_step_timing=False,
                strict_determinism=True,
            )

    def test_strict_determinism_false_accepted(self) -> None:
        cfg = SimulatorConfig(
            name="test",
            device="cpu",
            dtype="float32",
            num_envs=4,
            episode_horizon=10,
            reset_mode="masked_batched_reset",
            on_device_metrics=True,
            profile_step_timing=False,
            strict_determinism=False,
        )
        assert cfg.strict_determinism is False


class TestDefaultAggregation:
    """EvaluationConfig.aggregation defaults to AggregationConfig() (non-None)."""

    def test_aggregation_default_is_not_none(self) -> None:
        cfg = EvaluationConfig(
            name="test",
            num_episodes=10,
            seed_mode="explicit_list",
            seeds=[0],
            metrics=["total_cost"],
        )
        assert cfg.aggregation is not None
        assert cfg.aggregation.compute_mean is True
        assert cfg.aggregation.compute_std is True
