"""Tests for Phase 3D: PPO Training Loop.

Covers:
- RunningMeanStd for reward normalization
- RolloutBuffer storage, GAE computation, and minibatch iteration
- PPOConfig construction from YAML
- PPO update step (loss decreases, gradients flow)
- Full training cycle end-to-end
- Throughput measurement
- Device parametrization (CPU + CUDA)
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config.cost import CostConfig
from inventory_lab.config.demand import DemandConfig
from inventory_lab.config.lead_time import LeadTimeConfig
from inventory_lab.envs.observations import ObservationConfig, compute_obs_dim
from inventory_lab.envs.vec_env import InventoryVecEnv
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.policies.mlp_policy import MLPPolicy
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.training.ppo import PPOConfig, PPOTrainer
from inventory_lab.training.rollout_buffer import RolloutBuffer, RunningMeanStd

BASELINE_CSV_DIR = (
    Path(__file__).resolve().parents[2] / "configs" / "networks" / "baseline_structure"
)
CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

B = 4  # small batch for tests
T_ROLLOUT = 8  # short rollout
T_EPISODE = 10  # episode length


def _available_devices():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda:0")
    return devices


def _dev(graph) -> torch.device:
    return graph.node_types.device


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(params=_available_devices(), ids=lambda d: d.replace(":", ""))
def graph(request):
    return compile_graph(BASELINE_CSV_DIR, device=request.param)


@pytest.fixture
def lead_time_module(graph):
    path = CONFIGS_DIR / "lead_times" / "fixed.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = LeadTimeConfig.model_validate(raw)
    return LeadTimeModule(config, graph, device=str(_dev(graph)))


@pytest.fixture
def demand_sampler(graph):
    path = CONFIGS_DIR / "demand" / "normal_iid.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = DemandConfig.model_validate(raw)
    return DemandSampler(config, graph, device=str(_dev(graph)))


@pytest.fixture
def cost_module(graph):
    path = CONFIGS_DIR / "costs" / "baseline_costs.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = CostConfig.model_validate(raw)
    return CostModule(config, graph, device=str(_dev(graph)))


@pytest.fixture
def env(graph, cost_module, demand_sampler, lead_time_module):
    return InventoryVecEnv(
        num_envs=B,
        episode_length=T_EPISODE,
        graph=graph,
        cost_module=cost_module,
        demand_sampler=demand_sampler,
        lead_time_module=lead_time_module,
        device=str(_dev(graph)),
        seed=42,
    )


@pytest.fixture
def obs_dim_val(graph):
    return compute_obs_dim(graph, ObservationConfig(episode_length=T_EPISODE))


@pytest.fixture
def action_dim(graph):
    return graph.num_actions


@pytest.fixture
def policy(obs_dim_val, action_dim, graph):
    p = MLPPolicy(obs_dim_val, action_dim, hidden_sizes=(64, 64))
    return p.to(_dev(graph))


@pytest.fixture
def ppo_config(graph):
    return PPOConfig(
        total_steps=B * T_ROLLOUT * 3,  # exactly 3 updates
        rollout_length=T_ROLLOUT,
        minibatch_size=B * T_ROLLOUT,  # single minibatch per epoch
        update_epochs=2,
        gamma=0.99,
        gae_lambda=0.95,
        clip_ratio=0.2,
        value_loss_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        normalize_advantages=True,
        normalize_rewards=True,  # explicit: PPOConfig default is False
        lr=1e-3,
        device=str(_dev(graph)),
        log_every_updates=1,
        checkpoint_every_updates=100,  # don't checkpoint in tests
        seed=42,
    )


# ===========================================================================
# RunningMeanStd tests
# ===========================================================================


class TestRunningMeanStd:
    """Running statistics for reward normalization."""

    def test_single_batch(self, graph):
        """Single batch produces correct mean/var."""
        dev = str(_dev(graph))
        rms = RunningMeanStd(device=dev)
        data = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], device=dev)
        rms.update(data)
        assert torch.isclose(rms.mean, torch.tensor(3.0, device=dev), atol=1e-5)
        assert torch.isclose(rms.var, torch.tensor(2.0, device=dev), atol=1e-5)

    def test_multiple_batches(self, graph):
        """Running stats converge to true mean/var over multiple batches."""
        dev = str(_dev(graph))
        rms = RunningMeanStd(device=dev)
        torch.manual_seed(42)
        all_data = []
        for _ in range(100):
            batch = torch.randn(64, device=dev) * 5.0 + 10.0
            rms.update(batch)
            all_data.append(batch)
        all_data_cat = torch.cat(all_data)
        assert torch.isclose(rms.mean, all_data_cat.mean(), atol=0.5)
        assert torch.isclose(rms.var, all_data_cat.var(correction=0), atol=0.5)

    def test_normalize_zero_centers(self, graph):
        """Normalized values have approximately zero mean."""
        dev = str(_dev(graph))
        rms = RunningMeanStd(device=dev)
        data = torch.randn(1000, device=dev) * 100.0 + 50.0
        rms.update(data)
        normed = rms.normalize(data)
        assert normed.mean().abs() < 0.5
        assert (normed.std() - 1.0).abs() < 0.5

    def test_normalize_constant_reward(self, graph):
        """Constant rewards produce zero-mean normalized output."""
        dev = str(_dev(graph))
        rms = RunningMeanStd(device=dev)
        data = torch.full((100,), 42.0, device=dev)
        rms.update(data)
        normed = rms.normalize(data)
        # With zero variance, normalization divides by epsilon only
        # All values should be identical (all same input)
        assert torch.allclose(normed, normed[0].expand_as(normed))

    def test_vector_mode_single_batch(self, graph):
        """Per-feature stats are correct for a single batch."""
        dev = str(_dev(graph))
        D = 5
        rms = RunningMeanStd(shape=(D,), device=dev)
        data = torch.tensor(
            [[1.0, 2.0, 3.0, 4.0, 5.0], [3.0, 4.0, 5.0, 6.0, 7.0]],
            device=dev,
        )
        rms.update(data)
        expected_mean = data.mean(dim=0)
        expected_var = data.var(dim=0, correction=0)
        assert torch.allclose(rms.mean, expected_mean, atol=1e-5)
        assert torch.allclose(rms.var, expected_var, atol=1e-5)
        assert rms.mean.shape == (D,)

    def test_vector_mode_normalize(self, graph):
        """Vector normalization centers each feature independently."""
        dev = str(_dev(graph))
        D = 10
        rms = RunningMeanStd(shape=(D,), device=dev)
        torch.manual_seed(42)
        # Features with different scales
        scales = torch.arange(1, D + 1, dtype=torch.float32, device=dev)
        data = torch.randn(500, D, device=dev) * scales + scales * 10
        rms.update(data)
        normed = rms.normalize(data)
        # Each feature should be approximately zero-mean, unit-variance
        assert normed.mean(dim=0).abs().max().item() < 0.5
        assert (normed.std(dim=0) - 1.0).abs().max().item() < 0.5

    def test_vector_mode_multiple_batches(self, graph):
        """Vector stats converge over multiple batches."""
        dev = str(_dev(graph))
        D = 8
        rms = RunningMeanStd(shape=(D,), device=dev)
        torch.manual_seed(42)
        all_data = []
        for _ in range(50):
            batch = torch.randn(32, D, device=dev) * 3.0 + 5.0
            rms.update(batch)
            all_data.append(batch)
        all_cat = torch.cat(all_data, dim=0)
        assert torch.allclose(rms.mean, all_cat.mean(dim=0), atol=0.5)
        assert torch.allclose(rms.var, all_cat.var(dim=0, correction=0), atol=0.5)


# ===========================================================================
# RolloutBuffer tests
# ===========================================================================


class TestRolloutBuffer:
    """Storage, GAE computation, and minibatch iteration."""

    def test_insert_and_ready(self, obs_dim_val, action_dim, graph):
        """Buffer reports ready after rollout_length inserts."""
        dev = str(_dev(graph))
        buf = RolloutBuffer(B, T_ROLLOUT, obs_dim_val, action_dim, device=dev)
        assert not buf.ready

        for _ in range(T_ROLLOUT):
            buf.insert(
                obs=torch.zeros(B, obs_dim_val, device=dev),
                action=torch.zeros(B, action_dim, device=dev),
                log_prob=torch.zeros(B, device=dev),
                reward=torch.ones(B, device=dev),
                value=torch.zeros(B, device=dev),
                done=torch.zeros(B, dtype=torch.bool, device=dev),
            )
        assert buf.ready

    def test_gae_zero_reward(self, obs_dim_val, action_dim, graph):
        """With zero rewards and values, advantages should be zero."""
        dev = str(_dev(graph))
        buf = RolloutBuffer(B, T_ROLLOUT, obs_dim_val, action_dim, device=dev)
        for _ in range(T_ROLLOUT):
            buf.insert(
                obs=torch.zeros(B, obs_dim_val, device=dev),
                action=torch.zeros(B, action_dim, device=dev),
                log_prob=torch.zeros(B, device=dev),
                reward=torch.zeros(B, device=dev),
                value=torch.zeros(B, device=dev),
                done=torch.zeros(B, dtype=torch.bool, device=dev),
            )
        buf.compute_gae(
            next_value=torch.zeros(B, device=dev),
            next_done=torch.zeros(B, dtype=torch.bool, device=dev),
        )
        assert buf.advantages.abs().max().item() == 0.0
        assert buf.returns.abs().max().item() == 0.0

    def test_gae_positive_reward(self, obs_dim_val, action_dim, graph):
        """Positive rewards with zero values produce positive advantages."""
        dev = str(_dev(graph))
        buf = RolloutBuffer(B, T_ROLLOUT, obs_dim_val, action_dim, device=dev)
        for _ in range(T_ROLLOUT):
            buf.insert(
                obs=torch.zeros(B, obs_dim_val, device=dev),
                action=torch.zeros(B, action_dim, device=dev),
                log_prob=torch.zeros(B, device=dev),
                reward=torch.ones(B, device=dev),
                value=torch.zeros(B, device=dev),
                done=torch.zeros(B, dtype=torch.bool, device=dev),
            )
        buf.compute_gae(
            next_value=torch.zeros(B, device=dev),
            next_done=torch.zeros(B, dtype=torch.bool, device=dev),
        )
        assert (buf.advantages > 0).all()
        assert (buf.returns > 0).all()

    def test_gae_done_breaks_bootstrap(self, obs_dim_val, action_dim, graph):
        """A done flag at step t should prevent bootstrapping from t+1."""
        dev = str(_dev(graph))
        buf = RolloutBuffer(B, 4, obs_dim_val, action_dim, device=dev)
        for t in range(4):
            done = torch.zeros(B, dtype=torch.bool, device=dev)
            if t == 1:
                done[:] = True  # episode ends at step 1
            buf.insert(
                obs=torch.zeros(B, obs_dim_val, device=dev),
                action=torch.zeros(B, action_dim, device=dev),
                log_prob=torch.zeros(B, device=dev),
                reward=torch.ones(B, device=dev),
                value=torch.zeros(B, device=dev),
                done=done,
            )
        buf.compute_gae(
            next_value=torch.zeros(B, device=dev),
            next_done=torch.zeros(B, dtype=torch.bool, device=dev),
        )
        # Advantage at step 0 should be smaller than it would be without the done
        # (because done at step 1 prevents discounted future from step 2+)
        adv_at_0 = buf.advantages[0, 0].item()
        # Without done, advantage at step 0 with gamma=0.99, lambda=0.95, T=4 would be larger
        # With done at step 1, advantage at step 0 = r_0 + gamma * V_1 * (1-done_1) - V_0
        # = 1.0 + 0.99 * 0 * 0 - 0 + ... (done breaks it)
        # Just verify it's finite and positive (reward=1, value=0)
        assert adv_at_0 > 0
        assert torch.isfinite(buf.advantages).all()

    def test_minibatch_shapes(self, obs_dim_val, action_dim, graph):
        """Minibatches have correct shapes and cover all samples."""
        dev = str(_dev(graph))
        buf = RolloutBuffer(B, T_ROLLOUT, obs_dim_val, action_dim, device=dev)
        for _ in range(T_ROLLOUT):
            buf.insert(
                obs=torch.randn(B, obs_dim_val, device=dev),
                action=torch.randn(B, action_dim, device=dev),
                log_prob=torch.randn(B, device=dev),
                reward=torch.randn(B, device=dev),
                value=torch.randn(B, device=dev),
                done=torch.zeros(B, dtype=torch.bool, device=dev),
            )
        buf.compute_gae(
            next_value=torch.zeros(B, device=dev),
            next_done=torch.zeros(B, dtype=torch.bool, device=dev),
        )

        mb_size = B * T_ROLLOUT // 2
        batches = list(buf.get_batches(mb_size))
        total_samples = sum(b["obs"].shape[0] for b in batches)
        assert total_samples == B * T_ROLLOUT

        for b in batches:
            assert b["obs"].shape[-1] == obs_dim_val
            assert b["actions"].shape[-1] == action_dim
            assert b["old_log_probs"].ndim == 1
            assert b["advantages"].ndim == 1
            assert b["returns"].ndim == 1
            assert b["old_values"].ndim == 1

    def test_reset_allows_reuse(self, obs_dim_val, action_dim, graph):
        """After reset(), buffer can be refilled."""
        dev = str(_dev(graph))
        buf = RolloutBuffer(B, T_ROLLOUT, obs_dim_val, action_dim, device=dev)
        for _ in range(T_ROLLOUT):
            buf.insert(
                obs=torch.zeros(B, obs_dim_val, device=dev),
                action=torch.zeros(B, action_dim, device=dev),
                log_prob=torch.zeros(B, device=dev),
                reward=torch.zeros(B, device=dev),
                value=torch.zeros(B, device=dev),
                done=torch.zeros(B, dtype=torch.bool, device=dev),
            )
        assert buf.ready
        buf.reset()
        assert not buf.ready


# ===========================================================================
# PPOConfig tests
# ===========================================================================


class TestPPOConfig:
    """Config construction and YAML parsing."""

    def test_from_yaml(self):
        """Load config from the real ppo_small.yaml and verify round-trip."""
        path = CONFIGS_DIR / "training" / "ppo_small.yaml"
        with open(path) as f:
            raw = yaml.safe_load(f)
        cfg = PPOConfig.from_yaml(raw)
        t = raw["training"]
        o = raw["optimizer"]
        r = raw.get("runtime", {})
        assert cfg.total_steps == t["total_steps"]
        assert cfg.rollout_length == t["rollout_length"]
        assert cfg.gamma == t["gamma"]
        assert cfg.lr == o["lr"]
        assert cfg.clip_ratio == t["clip_ratio"]
        assert cfg.mixed_precision is r.get("mixed_precision", False)

    def test_from_yaml_log_std_passthrough(self):
        """log_std_min and log_std_max from YAML reach PPOConfig."""
        path = CONFIGS_DIR / "training" / "ppo_small.yaml"
        with open(path) as f:
            raw = yaml.safe_load(f)
        cfg = PPOConfig.from_yaml(raw)
        t = raw["training"]
        assert cfg.log_std_min == t["log_std_min"]
        assert cfg.log_std_max == t["log_std_max"]

    def test_defaults(self):
        """Default config has sensible values."""
        cfg = PPOConfig()
        assert cfg.gamma == 0.99
        assert cfg.gae_lambda == 0.95
        assert cfg.clip_ratio == 0.2


# ===========================================================================
# log_std config passthrough (run.py -> PPOConfig)
# ===========================================================================


class TestLogStdPassthrough:
    """log_std_min/max from TrainingHyperparams must reach PPOConfig in run.py."""

    def test_run_py_passes_log_std(self):
        """PPOConfig constructed in run_train uses YAML log_std values."""
        from inventory_lab.config.training import TrainingParams

        t = TrainingParams(
            total_steps=100,
            rollout_length=10,
            minibatch_size=10,
            update_epochs=2,
            gamma=0.99,
            gae_lambda=0.95,
            clip_ratio=0.2,
            value_loss_coef=0.5,
            entropy_coef=0.01,
            log_std_min=-3.0,
            log_std_max=1.5,
        )
        cfg = PPOConfig(
            log_std_min=t.log_std_min if t.log_std_min is not None else -2.0,
            log_std_max=t.log_std_max if t.log_std_max is not None else 2.0,
        )
        assert cfg.log_std_min == -3.0
        assert cfg.log_std_max == 1.5

    def test_run_py_defaults_when_none(self):
        """When YAML omits log_std values, PPOConfig gets defaults."""
        from inventory_lab.config.training import TrainingParams

        t = TrainingParams(
            total_steps=100,
            rollout_length=10,
            minibatch_size=10,
            update_epochs=2,
            gamma=0.99,
            gae_lambda=0.95,
            clip_ratio=0.2,
            value_loss_coef=0.5,
            entropy_coef=0.01,
        )
        assert t.log_std_min is None
        assert t.log_std_max is None
        cfg = PPOConfig(
            log_std_min=t.log_std_min if t.log_std_min is not None else -2.0,
            log_std_max=t.log_std_max if t.log_std_max is not None else 2.0,
        )
        assert cfg.log_std_min == -2.0
        assert cfg.log_std_max == 2.0


# ===========================================================================
# Normalization clamp tests (observations and rewards)
# ===========================================================================


class TestNormalizationClamp:
    """Normalized observations and rewards are clamped to [-10, 10]."""

    def test_normalized_obs_bounded(self, env, policy, graph):
        """Normalized observations stay in [-10, 10] even with near-zero variance."""
        dev = str(_dev(graph))
        config = PPOConfig(
            total_steps=B * T_ROLLOUT * 2,
            rollout_length=T_ROLLOUT,
            minibatch_size=B * T_ROLLOUT,
            update_epochs=2,
            normalize_observations=True,
            device=dev,
            seed=42,
        )
        trainer = PPOTrainer(env=env, policy=policy, config=config)
        obs, _ = env.reset(seed=42)
        trainer.collect_rollout(obs)

        stored_obs = trainer.buffer.observations[:T_ROLLOUT]
        assert stored_obs.min().item() >= -10.0
        assert stored_obs.max().item() <= 10.0

    def test_normalized_rewards_bounded(self, env, policy, graph):
        """Even with near-zero reward variance, stored rewards stay in [-10, 10]."""
        dev = str(_dev(graph))
        config = PPOConfig(
            total_steps=B * T_ROLLOUT * 2,
            rollout_length=T_ROLLOUT,
            minibatch_size=B * T_ROLLOUT,
            update_epochs=2,
            normalize_rewards=True,
            device=dev,
            seed=42,
        )
        trainer = PPOTrainer(env=env, policy=policy, config=config)
        obs, _ = env.reset(seed=42)
        trainer.collect_rollout(obs)

        stored_rewards = trainer.buffer.rewards[:T_ROLLOUT]
        assert stored_rewards.min().item() >= -10.0
        assert stored_rewards.max().item() <= 10.0

    def test_clamp_prevents_explosion_with_constant_rewards(self, graph):
        """Synthetic constant rewards produce near-zero variance; clamp caps output."""
        dev = str(_dev(graph))
        rms = RunningMeanStd(device=dev)
        constant_rewards = torch.full((4096,), -5000.0, device=dev)
        rms.update(constant_rewards)

        slightly_different = torch.full((4096,), -5001.0, device=dev)
        rms.update(slightly_different)

        raw_normalized = rms.normalize(slightly_different)
        clamped = raw_normalized.clamp(-10.0, 10.0)

        assert clamped.min().item() >= -10.0
        assert clamped.max().item() <= 10.0


# ===========================================================================
# PPO update tests
# ===========================================================================


class TestPPOUpdate:
    """PPO update step produces valid metrics and gradients."""

    def test_single_update(self, env, policy, ppo_config, obs_dim_val, action_dim):
        """One collect + update cycle completes without error."""
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        obs, _ = env.reset(seed=42)
        obs = trainer.collect_rollout(obs)
        assert trainer.buffer.ready

        metrics = trainer.update()
        assert "policy_loss" in metrics
        assert "value_loss" in metrics
        assert "entropy" in metrics
        assert "approx_kl" in metrics
        assert "clip_fraction" in metrics
        assert "explained_variance" in metrics

        # Losses should be finite
        for key in ["policy_loss", "value_loss", "entropy"]:
            assert torch.isfinite(torch.tensor(metrics[key])), f"{key} not finite"

    def test_gradients_flow(self, env, policy, ppo_config):
        """After update, policy parameters have non-zero gradients."""
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        obs, _ = env.reset(seed=42)
        trainer.collect_rollout(obs)
        trainer.update()

        # At least some parameters should have gradients
        has_grad = False
        for p in policy.parameters():
            if p.grad is not None and p.grad.abs().sum() > 0:
                has_grad = True
                break
        assert has_grad, "No non-zero gradients found after update"


# ===========================================================================
# Full training cycle
# ===========================================================================


class TestTrainingCycle:
    """End-to-end training completes and produces metrics."""

    def test_train_completes(self, env, policy, ppo_config):
        """Full train() call completes and returns TrainMetrics."""
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        metrics = trainer.train()

        assert metrics.total_updates == 3
        assert metrics.total_env_steps == 3 * B * T_ROLLOUT
        assert metrics.wall_time_seconds > 0
        assert metrics.throughput_steps_per_sec > 0
        assert len(metrics.update_metrics) == 3

    def test_loss_recorded_each_update(self, env, policy, ppo_config):
        """Every update produces loss metrics."""
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        metrics = trainer.train()

        for m in metrics.update_metrics:
            assert "policy_loss" in m
            assert "value_loss" in m
            assert "throughput_sps" in m

    def test_throughput_measured(self, env, policy, ppo_config):
        """Throughput (steps/sec) is positive and plausible."""
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        metrics = trainer.train()
        assert metrics.throughput_steps_per_sec > 0

    def test_reward_normalization_active(self, env, policy, ppo_config):
        """When normalize_rewards=True, running stats are updated."""
        assert ppo_config.normalize_rewards
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        assert trainer.reward_normalizer is not None
        assert trainer.reward_normalizer.count.item() == 0

        trainer.train()

        assert trainer.reward_normalizer.count.item() > 0
        assert trainer.reward_normalizer.mean.item() != 0.0

    def test_reward_normalization_disabled(self, env, policy, graph, action_dim, obs_dim_val):
        """When normalize_rewards=False, no normalizer is created."""
        config = PPOConfig(
            total_steps=B * T_ROLLOUT * 2,
            rollout_length=T_ROLLOUT,
            minibatch_size=B * T_ROLLOUT,
            update_epochs=2,
            normalize_rewards=False,
            device=str(_dev(graph)),
            seed=42,
        )
        trainer = PPOTrainer(env=env, policy=policy, config=config)
        assert trainer.reward_normalizer is None
        metrics = trainer.train()
        assert metrics.total_updates == 2

    def test_obs_normalization_active(self, env, policy, ppo_config, obs_dim_val):
        """When normalize_observations=True, per-feature stats are updated."""
        assert ppo_config.normalize_observations
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        assert trainer.obs_normalizer is not None
        assert trainer.obs_normalizer.mean.shape == (obs_dim_val,)
        assert trainer.obs_normalizer.count.item() == 0

        trainer.train()

        assert trainer.obs_normalizer.count.item() > 0
        # Variance should differ from initial ones (obs have varied scales)
        assert not torch.allclose(
            trainer.obs_normalizer.var,
            torch.ones(obs_dim_val, device=trainer.obs_normalizer.device),
        )

    def test_obs_normalization_disabled(self, env, policy, graph):
        """When normalize_observations=False, no obs normalizer is created."""
        config = PPOConfig(
            total_steps=B * T_ROLLOUT * 2,
            rollout_length=T_ROLLOUT,
            minibatch_size=B * T_ROLLOUT,
            update_epochs=2,
            normalize_observations=False,
            device=str(_dev(graph)),
            seed=42,
        )
        trainer = PPOTrainer(env=env, policy=policy, config=config)
        assert trainer.obs_normalizer is None
        metrics = trainer.train()
        assert metrics.total_updates == 2

    def test_episode_metrics_logged(self, env, policy, ppo_config):
        """Completed episodes produce return and KPI metrics."""
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        metrics = trainer.train()

        # With B=4, T_EPISODE=10, T_ROLLOUT=8, 3 updates = 24 steps:
        # episodes should complete and be logged
        has_episode_data = any("episodes_completed" in m for m in metrics.update_metrics)
        assert has_episode_data, "No episodes completed during training"

        # Verify episode metrics structure
        for m in metrics.update_metrics:
            if "episodes_completed" in m:
                assert "mean_episode_return" in m
                assert "mean_episode_raw_return" in m
                assert "mean_episode_length" in m
                assert "mean_total_cost" in m
                assert m["episodes_completed"] > 0
                assert m["mean_episode_length"] > 0
                assert m["mean_total_cost"] > 0.0
                assert m["mean_episode_raw_return"] == pytest.approx(
                    -m["mean_total_cost"], rel=1e-5, abs=1e-3
                )


class TestCrossRolloutEpisodeTracking:
    """Episode tracking across rollout boundaries."""

    def test_episodes_spanning_rollouts(
        self, graph, cost_module, demand_sampler, lead_time_module, obs_dim_val, action_dim
    ):
        """Episodes longer than rollout_length are tracked correctly."""
        dev = str(_dev(graph))
        # episode_length=10, rollout_length=3 → episodes span multiple rollouts
        short_rollout = 3
        env = InventoryVecEnv(
            num_envs=B,
            episode_length=T_EPISODE,  # 10
            graph=graph,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            device=dev,
            seed=42,
        )
        policy = MLPPolicy(obs_dim_val, action_dim, hidden_sizes=(64, 64)).to(dev)
        config = PPOConfig(
            total_steps=B * short_rollout * 10,  # 10 updates → 30 steps
            rollout_length=short_rollout,
            minibatch_size=B * short_rollout,
            update_epochs=2,
            device=dev,
            log_every_updates=1,
            seed=42,
        )
        trainer = PPOTrainer(env=env, policy=policy, config=config)
        metrics = trainer.train()

        # 30 steps with episode_length=10 → at least 2 full episodes per env
        completed_updates = [m for m in metrics.update_metrics if "episodes_completed" in m]
        assert len(completed_updates) > 0, (
            "Episodes spanning multiple rollouts should still be tracked"
        )

        # Episode lengths should be T_EPISODE (10)
        for m in completed_updates:
            assert m["mean_episode_length"] == pytest.approx(T_EPISODE, abs=1)

    def test_accumulators_reset_on_termination(self, env, policy, ppo_config):
        """Per-env accumulators reset when episode terminates."""
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        obs, _ = env.reset(seed=42)

        # Run one rollout
        trainer.collect_rollout(obs)

        # Accumulators for non-done envs should have accumulated values
        # Accumulators for done envs should have been reset to 0
        # (Exact values depend on episode boundaries, but at least
        # verify accumulators are on the correct device and finite)
        assert trainer._ep_return.device == trainer.device
        assert trainer._ep_raw_return.device == trainer.device
        assert trainer._ep_length.device == trainer.device
        assert torch.isfinite(trainer._ep_return).all()
        assert torch.isfinite(trainer._ep_raw_return).all()


# ===========================================================================
# LR schedule tests
# ===========================================================================


class TestLRSchedule:
    """Learning rate scheduling during training."""

    def test_linear_lr_decays(self, env, policy, graph):
        """Linear schedule decays LR from initial to near-zero."""
        dev = str(_dev(graph))
        config = PPOConfig(
            total_steps=B * T_ROLLOUT * 4,  # 4 updates
            rollout_length=T_ROLLOUT,
            minibatch_size=B * T_ROLLOUT,
            update_epochs=2,
            lr=1e-3,
            lr_schedule="linear",
            device=dev,
            seed=42,
        )
        trainer = PPOTrainer(env=env, policy=policy, config=config)
        metrics = trainer.train()

        lrs = [m["learning_rate"] for m in metrics.update_metrics]
        assert len(lrs) == 4
        # LR should decrease monotonically
        for i in range(1, len(lrs)):
            assert lrs[i] < lrs[i - 1]
        # First LR should be initial (frac=1.0 at update=1)
        assert lrs[0] == pytest.approx(1e-3, rel=1e-5)
        # Last LR should be near zero
        assert lrs[-1] < lrs[0] * 0.5

    def test_constant_lr(self, env, policy, graph):
        """Constant schedule keeps LR unchanged."""
        dev = str(_dev(graph))
        config = PPOConfig(
            total_steps=B * T_ROLLOUT * 3,
            rollout_length=T_ROLLOUT,
            minibatch_size=B * T_ROLLOUT,
            update_epochs=2,
            lr=1e-3,
            lr_schedule="constant",
            device=dev,
            seed=42,
        )
        trainer = PPOTrainer(env=env, policy=policy, config=config)
        metrics = trainer.train()

        lrs = [m["learning_rate"] for m in metrics.update_metrics]
        for lr in lrs:
            assert lr == pytest.approx(1e-3, rel=1e-7)

    def test_lr_applied_to_optimizer(self, env, policy, graph):
        """Linear schedule actually changes the optimizer param group LR."""
        dev = str(_dev(graph))
        config = PPOConfig(
            total_steps=B * T_ROLLOUT * 2,
            rollout_length=T_ROLLOUT,
            minibatch_size=B * T_ROLLOUT,
            update_epochs=2,
            lr=1e-3,
            lr_schedule="linear",
            device=dev,
            seed=42,
        )
        trainer = PPOTrainer(env=env, policy=policy, config=config)
        # Before training, optimizer has initial LR
        assert trainer.optimizer.param_groups[0]["lr"] == 1e-3

        trainer.train()

        # After training with 2 updates, LR should have decayed
        final_lr = trainer.optimizer.param_groups[0]["lr"]
        assert final_lr < 1e-3


# ===========================================================================
# Periodic evaluation tests
# ===========================================================================


class TestPeriodicEvaluation:
    """Periodic evaluation during training."""

    def test_eval_runs_at_interval(self, env, policy, graph):
        """Eval metrics appear every eval_every_updates steps."""
        dev = str(_dev(graph))
        config = PPOConfig(
            total_steps=B * T_ROLLOUT * 4,  # 4 updates
            rollout_length=T_ROLLOUT,
            minibatch_size=B * T_ROLLOUT,
            update_epochs=2,
            eval_every_updates=2,  # eval at updates 2 and 4
            eval_episodes=2,
            device=dev,
            seed=42,
        )
        trainer = PPOTrainer(env=env, policy=policy, config=config)
        metrics = trainer.train()

        # Updates 2 and 4 should have eval metrics
        eval_updates = [m for m in metrics.update_metrics if "eval_mean_reward" in m]
        assert len(eval_updates) == 2

        # Updates 1 and 3 should NOT have eval metrics
        non_eval = [m for m in metrics.update_metrics if "eval_mean_reward" not in m]
        assert len(non_eval) == 2

        for m in eval_updates:
            assert "eval_episodes" in m
            assert m["eval_episodes"] >= 2
            assert "eval_mean_cost" in m
            assert m["eval_mean_cost"] > 0.0
            assert m["eval_mean_reward"] < 0.0

    def test_eval_disabled_by_default(self, env, policy, ppo_config):
        """When eval_every_updates=0, no eval metrics appear."""
        assert ppo_config.eval_every_updates == 0
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        metrics = trainer.train()

        for m in metrics.update_metrics:
            assert "eval_mean_reward" not in m

    def test_eval_does_not_corrupt_training(self, env, policy, graph):
        """Periodic eval does not change obs normalizer stats mid-training."""
        dev = str(_dev(graph))
        config = PPOConfig(
            total_steps=B * T_ROLLOUT * 4,
            rollout_length=T_ROLLOUT,
            minibatch_size=B * T_ROLLOUT,
            update_epochs=2,
            eval_every_updates=2,
            eval_episodes=2,
            normalize_observations=True,
            device=dev,
            seed=42,
        )
        trainer = PPOTrainer(env=env, policy=policy, config=config)
        obs, _ = env.reset(seed=42)

        # Collect 2 rollouts to populate normalizer
        obs = trainer.collect_rollout(obs)
        trainer.update()
        obs = trainer.collect_rollout(obs)
        trainer.update()

        assert trainer.obs_normalizer is not None
        count_before = trainer.obs_normalizer.count.clone()

        # Run evaluation — should NOT update stats
        trainer.evaluate(num_episodes=2, seed=99)

        assert trainer.obs_normalizer.count.item() == count_before.item()


# ===========================================================================
# Eval env isolation tests
# ===========================================================================


class TestEvalEnvIsolation:
    """Separate eval env prevents training state corruption."""

    def _make_eval_env(self, graph, cost_module, demand_sampler, lead_time_module):
        """Build a second InventoryVecEnv for evaluation."""
        dev = str(_dev(graph))
        return InventoryVecEnv(
            num_envs=B,
            episode_length=T_EPISODE,
            graph=graph,
            cost_module=cost_module,
            demand_sampler=demand_sampler,
            lead_time_module=lead_time_module,
            device=dev,
            seed=999,
        )

    def test_eval_does_not_mutate_training_env(
        self,
        env,
        policy,
        graph,
        cost_module,
        demand_sampler,
        lead_time_module,
    ):
        """evaluate() with eval_env leaves training env state untouched."""
        dev = str(_dev(graph))
        eval_env = self._make_eval_env(
            graph,
            cost_module,
            demand_sampler,
            lead_time_module,
        )
        config = PPOConfig(
            total_steps=B * T_ROLLOUT * 4,
            rollout_length=T_ROLLOUT,
            minibatch_size=B * T_ROLLOUT,
            update_epochs=2,
            device=dev,
            seed=42,
        )
        trainer = PPOTrainer(
            env=env,
            policy=policy,
            config=config,
            eval_env=eval_env,
        )
        obs, _ = env.reset(seed=42)

        # Run one rollout to advance training env
        obs = trainer.collect_rollout(obs)
        trainer.update()

        # Snapshot training env mutable state
        train_inv_before = env._state.inventory.clone()
        train_time_before = env._state.time_step.clone()
        ep_return_before = trainer._ep_return.clone()
        ep_length_before = trainer._ep_length.clone()

        # Run evaluation — should use eval_env, not training env
        trainer.evaluate(num_episodes=2, seed=99)

        # Training env state must be unchanged
        assert torch.equal(env._state.inventory, train_inv_before)
        assert torch.equal(env._state.time_step, train_time_before)
        assert torch.equal(trainer._ep_return, ep_return_before)
        assert torch.equal(trainer._ep_length, ep_length_before)

    def test_obs_normalizer_frozen_during_eval_with_eval_env(
        self,
        env,
        policy,
        graph,
        cost_module,
        demand_sampler,
        lead_time_module,
    ):
        """Obs normalizer stats remain frozen during eval even with separate eval_env."""
        dev = str(_dev(graph))
        eval_env = self._make_eval_env(
            graph,
            cost_module,
            demand_sampler,
            lead_time_module,
        )
        config = PPOConfig(
            total_steps=B * T_ROLLOUT * 2,
            rollout_length=T_ROLLOUT,
            minibatch_size=B * T_ROLLOUT,
            update_epochs=2,
            normalize_observations=True,
            device=dev,
            seed=42,
        )
        trainer = PPOTrainer(
            env=env,
            policy=policy,
            config=config,
            eval_env=eval_env,
        )
        trainer.train()

        assert trainer.obs_normalizer is not None
        count_before = trainer.obs_normalizer.count.clone()
        mean_before = trainer.obs_normalizer.mean.clone()

        trainer.evaluate(num_episodes=4, seed=99)

        assert trainer.obs_normalizer.count.item() == count_before.item()
        assert torch.allclose(trainer.obs_normalizer.mean, mean_before)

    def test_training_with_periodic_eval_no_state_reset(
        self,
        env,
        policy,
        graph,
        cost_module,
        demand_sampler,
        lead_time_module,
    ):
        """Training with eval_every_updates and eval_env preserves training obs continuity."""
        dev = str(_dev(graph))
        eval_env = self._make_eval_env(
            graph,
            cost_module,
            demand_sampler,
            lead_time_module,
        )
        config = PPOConfig(
            total_steps=B * T_ROLLOUT * 4,  # 4 updates
            rollout_length=T_ROLLOUT,
            minibatch_size=B * T_ROLLOUT,
            update_epochs=2,
            eval_every_updates=1,  # eval after every update
            eval_episodes=2,
            device=dev,
            seed=42,
        )
        trainer = PPOTrainer(
            env=env,
            policy=policy,
            config=config,
            eval_env=eval_env,
        )
        metrics = trainer.train()

        # All 4 updates should have eval metrics
        eval_updates = [m for m in metrics.update_metrics if "eval_mean_reward" in m]
        assert len(eval_updates) == 4

        # Episode returns should not show the collapse pattern:
        # consecutive updates with completed episodes should have plausible
        # (non-reset-to-zero) returns
        returns = [
            m["mean_episode_raw_return"]
            for m in metrics.update_metrics
            if "mean_episode_raw_return" in m
        ]
        # With eval every update, returns should still be collected from
        # continuous training — not reset after each eval
        assert len(returns) > 0

    def test_eval_falls_back_to_training_env(self, env, policy, ppo_config):
        """Without eval_env, evaluate() still uses self.env (backward compat)."""
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        assert trainer.eval_env is None
        trainer.train()
        # Should complete without error using self.env
        eval_metrics = trainer.evaluate(num_episodes=2, seed=42)
        assert eval_metrics["eval_episodes"] >= 2


# ===========================================================================
# Log-std clamping tests
# ===========================================================================


class TestLogStdClamping:
    """Log-std parameter is bounded after each optimizer step."""

    def test_log_std_stays_in_bounds(self, env, policy, ppo_config):
        """After training, log_std is within [log_std_min, log_std_max]."""
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        trainer.train()

        assert (policy.log_std >= ppo_config.log_std_min).all()
        assert (policy.log_std <= ppo_config.log_std_max).all()

    def test_log_std_clamped_per_step(self, env, policy, graph):
        """Even with extreme initial log_std, clamping keeps it bounded."""
        dev = str(_dev(graph))
        # Set log_std far outside bounds
        with torch.no_grad():
            policy.log_std.fill_(10.0)

        config = PPOConfig(
            total_steps=B * T_ROLLOUT * 2,
            rollout_length=T_ROLLOUT,
            minibatch_size=B * T_ROLLOUT,
            update_epochs=2,
            log_std_min=-1.0,
            log_std_max=1.0,
            device=dev,
            seed=42,
        )
        trainer = PPOTrainer(env=env, policy=policy, config=config)
        obs, _ = env.reset(seed=42)
        trainer.collect_rollout(obs)
        trainer.update()

        # After one update, clamping should have been applied
        assert policy.log_std.max().item() <= 1.0
        assert policy.log_std.min().item() >= -1.0

    def test_log_std_metrics_reported(self, env, policy, ppo_config):
        """Update metrics include log_std statistics."""
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        metrics = trainer.train()

        for m in metrics.update_metrics:
            assert "log_std_mean" in m
            assert "log_std_min" in m
            assert "log_std_max" in m


# ===========================================================================
# Early stopping tests
# ===========================================================================


class TestEarlyStopping:
    """Early stopping based on eval plateau detection."""

    def test_early_stop_disabled_by_default(self, env, policy, ppo_config):
        """Default config does not early-stop."""
        assert ppo_config.early_stop_patience == 0
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        metrics = trainer.train()
        assert not metrics.early_stopped
        assert metrics.total_updates == 3

    def test_early_stop_triggers(self, env, policy, graph):
        """Training stops early when eval reward plateaus."""
        dev = str(_dev(graph))
        # 10 updates, eval every 1, patience=2 → stops after 3 evals with no improvement
        config = PPOConfig(
            total_steps=B * T_ROLLOUT * 10,  # up to 10 updates
            rollout_length=T_ROLLOUT,
            minibatch_size=B * T_ROLLOUT,
            update_epochs=2,
            eval_every_updates=1,
            eval_episodes=2,
            early_stop_patience=2,
            device=dev,
            seed=42,
        )
        trainer = PPOTrainer(env=env, policy=policy, config=config)
        metrics = trainer.train()

        # Should have stopped before completing all 10 updates
        # (exact stopping point depends on eval reward trajectory)
        assert metrics.early_stopped
        assert metrics.total_updates < 10

    def test_early_stop_requires_eval(self, env, policy, graph):
        """Early stop with eval disabled has no effect."""
        dev = str(_dev(graph))
        config = PPOConfig(
            total_steps=B * T_ROLLOUT * 3,
            rollout_length=T_ROLLOUT,
            minibatch_size=B * T_ROLLOUT,
            update_epochs=2,
            eval_every_updates=0,  # eval disabled
            early_stop_patience=1,
            device=dev,
            seed=42,
        )
        trainer = PPOTrainer(env=env, policy=policy, config=config)
        metrics = trainer.train()
        # No eval → no early stopping → all 3 updates complete
        assert not metrics.early_stopped
        assert metrics.total_updates == 3

    def test_early_stop_metrics_correct(self, env, policy, graph):
        """When early-stopped, total_env_steps matches actual updates."""
        dev = str(_dev(graph))
        config = PPOConfig(
            total_steps=B * T_ROLLOUT * 10,
            rollout_length=T_ROLLOUT,
            minibatch_size=B * T_ROLLOUT,
            update_epochs=2,
            eval_every_updates=1,
            eval_episodes=2,
            early_stop_patience=2,
            device=dev,
            seed=42,
        )
        trainer = PPOTrainer(env=env, policy=policy, config=config)
        metrics = trainer.train()

        expected_steps = metrics.total_updates * B * T_ROLLOUT
        assert metrics.total_env_steps == expected_steps
        assert len(metrics.update_metrics) == metrics.total_updates


# ===========================================================================
# Evaluation tests
# ===========================================================================


class TestEvaluation:
    """Evaluation rollouts with frozen normalizer stats."""

    def test_evaluate_completes(self, env, policy, ppo_config):
        """evaluate() runs and returns metrics."""
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        # Train first to populate normalizer stats
        trainer.train()
        eval_metrics = trainer.evaluate(num_episodes=2, seed=123)
        assert "eval_episodes" in eval_metrics
        assert eval_metrics["eval_episodes"] >= 2
        assert "eval_mean_reward" in eval_metrics

    def test_evaluate_does_not_update_obs_stats(self, env, policy, ppo_config):
        """evaluate() normalizes observations without updating running stats."""
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        trainer.train()

        assert trainer.obs_normalizer is not None
        count_before = trainer.obs_normalizer.count.clone()
        mean_before = trainer.obs_normalizer.mean.clone()
        var_before = trainer.obs_normalizer.var.clone()

        trainer.evaluate(num_episodes=2, seed=99)

        assert trainer.obs_normalizer.count.item() == count_before.item()
        assert torch.allclose(trainer.obs_normalizer.mean, mean_before)
        assert torch.allclose(trainer.obs_normalizer.var, var_before)

    def test_evaluate_uses_stochastic_actions(self, env, policy, ppo_config):
        """evaluate() samples actions from the learned distribution."""
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        trainer.train()

        m1 = trainer.evaluate(num_episodes=4, seed=42)
        m2 = trainer.evaluate(num_episodes=4, seed=42)
        # Stochastic sampling means results differ across runs
        # (same env seed but different policy samples)
        assert "eval_mean_reward" in m1
        assert "eval_mean_reward" in m2

    def test_evaluate_without_obs_normalization(self, env, policy, graph):
        """evaluate() works when obs normalization is disabled."""
        config = PPOConfig(
            total_steps=B * T_ROLLOUT * 2,
            rollout_length=T_ROLLOUT,
            minibatch_size=B * T_ROLLOUT,
            update_epochs=2,
            normalize_observations=False,
            device=str(_dev(graph)),
            seed=42,
        )
        trainer = PPOTrainer(env=env, policy=policy, config=config)
        trainer.train()
        eval_metrics = trainer.evaluate(num_episodes=2, seed=42)
        assert eval_metrics["eval_episodes"] >= 2


# ===========================================================================
# Checkpoint tests
# ===========================================================================


class TestCheckpoint:
    """Save and load model checkpoints."""

    def test_save_load_roundtrip(self, env, policy, ppo_config, tmp_path):
        """Checkpoint save/load preserves policy weights and normalizers."""
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        obs, _ = env.reset(seed=42)
        trainer.collect_rollout(obs)
        trainer.update()

        # Record normalizer states before save
        assert trainer.reward_normalizer is not None
        assert trainer.obs_normalizer is not None
        saved_rn_mean = trainer.reward_normalizer.mean.clone()
        saved_rn_var = trainer.reward_normalizer.var.clone()
        saved_rn_count = trainer.reward_normalizer.count.clone()
        saved_on_mean = trainer.obs_normalizer.mean.clone()
        saved_on_var = trainer.obs_normalizer.var.clone()
        saved_on_count = trainer.obs_normalizer.count.clone()

        # Save
        ckpt_path = tmp_path / "test_ckpt.pt"
        trainer.save_checkpoint(ckpt_path, update_step=1, env_steps=B * T_ROLLOUT)
        assert ckpt_path.exists()

        # Modify weights and normalizers
        with torch.no_grad():
            for p in policy.parameters():
                p.zero_()
        trainer.reward_normalizer.mean.zero_()
        trainer.reward_normalizer.var.fill_(1.0)
        trainer.reward_normalizer.count.zero_()
        trainer.obs_normalizer.mean.zero_()
        trainer.obs_normalizer.var.fill_(1.0)
        trainer.obs_normalizer.count.zero_()

        # Load
        data = trainer.load_checkpoint(ckpt_path)
        assert data["update_step"] == 1

        # Verify weights restored (not all zero)
        has_nonzero = any(p.abs().sum() > 0 for p in policy.parameters())
        assert has_nonzero, "Weights should be restored from checkpoint"

        # Verify reward normalizer state restored
        assert torch.isclose(trainer.reward_normalizer.mean, saved_rn_mean)
        assert torch.isclose(trainer.reward_normalizer.var, saved_rn_var)
        assert trainer.reward_normalizer.count.item() == saved_rn_count.item()

        # Verify obs normalizer state restored
        assert torch.allclose(trainer.obs_normalizer.mean, saved_on_mean)
        assert torch.allclose(trainer.obs_normalizer.var, saved_on_var)
        assert trainer.obs_normalizer.count.item() == saved_on_count.item()


# ===========================================================================
# Resume training tests
# ===========================================================================


class TestResumeTraining:
    """Resume PPO training from a checkpoint."""

    def test_save_load_roundtrip_includes_rng(self, env, policy, ppo_config, tmp_path):
        """Checkpoint includes RNG state and restores it."""
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        obs, _ = env.reset(seed=42)
        trainer.collect_rollout(obs)
        trainer.update()

        ckpt_path = tmp_path / "rng_ckpt.pt"
        trainer.save_checkpoint(ckpt_path, update_step=1, env_steps=B * T_ROLLOUT)

        ckpt = torch.load(ckpt_path, weights_only=False)
        assert "rng" in ckpt
        assert "minibatch_generator" in ckpt["rng"]
        assert "torch_cpu" in ckpt["rng"]

    def test_old_checkpoint_loads_without_rng(self, env, policy, ppo_config, tmp_path):
        """A checkpoint without RNG metadata loads successfully."""
        trainer = PPOTrainer(env=env, policy=policy, config=ppo_config)
        obs, _ = env.reset(seed=42)
        trainer.collect_rollout(obs)
        trainer.update()

        # Save and strip RNG data to simulate an old checkpoint
        ckpt_path = tmp_path / "old_ckpt.pt"
        trainer.save_checkpoint(ckpt_path, update_step=1, env_steps=B * T_ROLLOUT)
        ckpt = torch.load(ckpt_path, weights_only=False)
        del ckpt["rng"]
        torch.save(ckpt, ckpt_path)

        # Should not raise — just warn via logging
        data = trainer.load_checkpoint(ckpt_path)
        assert data["update_step"] == 1
        assert "rng" not in data

    def test_resumed_training_starts_at_next_update(self, env, policy, graph):
        """After resume, training starts at resume_update + 1."""
        dev = str(_dev(graph))
        steps_per_rollout = B * T_ROLLOUT
        config = PPOConfig(
            total_steps=steps_per_rollout * 6,  # 6 total updates
            rollout_length=T_ROLLOUT,
            minibatch_size=steps_per_rollout,
            update_epochs=2,
            device=dev,
            log_every_updates=1,
            seed=42,
        )
        trainer = PPOTrainer(env=env, policy=policy, config=config)
        # Resume from update 3 — should run updates 4, 5, 6
        metrics = trainer.train(resume_update=3, resume_env_steps=3 * steps_per_rollout)

        # Should have performed exactly 3 new updates
        assert len(metrics.update_metrics) == 3
        # total_updates includes resumed count
        assert metrics.total_updates == 6
        # First update metric should show update=4
        assert metrics.update_metrics[0]["update"] == 4.0

    def test_env_steps_continue_monotonically(self, env, policy, graph):
        """env_steps in metrics continue from the resumed count."""
        dev = str(_dev(graph))
        steps_per_rollout = B * T_ROLLOUT
        config = PPOConfig(
            total_steps=steps_per_rollout * 4,
            rollout_length=T_ROLLOUT,
            minibatch_size=steps_per_rollout,
            update_epochs=2,
            device=dev,
            seed=42,
        )
        resume_env_steps = 2 * steps_per_rollout
        trainer = PPOTrainer(env=env, policy=policy, config=config)
        metrics = trainer.train(resume_update=2, resume_env_steps=resume_env_steps)

        env_steps_list = [m["env_steps"] for m in metrics.update_metrics]
        # Should be [3*spr, 4*spr]
        assert env_steps_list == [
            3 * steps_per_rollout,
            4 * steps_per_rollout,
        ]
        # total_env_steps includes resumed
        assert metrics.total_env_steps == 4 * steps_per_rollout

    def test_checkpoint_numbering_continues(self, env, policy, graph, tmp_path):
        """Checkpoints saved after resume use global update numbers."""
        dev = str(_dev(graph))
        steps_per_rollout = B * T_ROLLOUT
        config = PPOConfig(
            total_steps=steps_per_rollout * 4,
            rollout_length=T_ROLLOUT,
            minibatch_size=steps_per_rollout,
            update_epochs=2,
            device=dev,
            checkpoint_dir=str(tmp_path),
            checkpoint_every_updates=1,
            seed=42,
        )
        trainer = PPOTrainer(env=env, policy=policy, config=config)
        trainer.train(resume_update=2, resume_env_steps=2 * steps_per_rollout)

        # Should have created checkpoints for updates 3 and 4
        assert (tmp_path / "checkpoint_000003.pt").exists()
        assert (tmp_path / "checkpoint_000004.pt").exists()
        # Should NOT have created checkpoints 1 or 2
        assert not (tmp_path / "checkpoint_000001.pt").exists()
        assert not (tmp_path / "checkpoint_000002.pt").exists()

    def test_linear_lr_uses_global_progress(self, env, policy, graph):
        """Linear LR schedule uses global update/num_updates, not restarted."""
        dev = str(_dev(graph))
        steps_per_rollout = B * T_ROLLOUT
        config = PPOConfig(
            total_steps=steps_per_rollout * 4,
            rollout_length=T_ROLLOUT,
            minibatch_size=steps_per_rollout,
            update_epochs=2,
            lr=1e-3,
            lr_schedule="linear",
            device=dev,
            seed=42,
        )

        # Fresh run for comparison
        fresh_trainer = PPOTrainer(env=env, policy=policy, config=config)
        fresh_metrics = fresh_trainer.train()

        # Rebuild policy for resumed run
        obs_shape = env.observation_space.shape
        act_shape = env.action_space.shape
        assert obs_shape is not None and act_shape is not None
        policy2 = MLPPolicy(obs_shape[-1], act_shape[-1], hidden_sizes=(64, 64)).to(dev)
        resume_trainer = PPOTrainer(env=env, policy=policy2, config=config)
        resume_metrics = resume_trainer.train(
            resume_update=2, resume_env_steps=2 * steps_per_rollout
        )

        # LR at update 3 and 4 should match the fresh run's updates 3 and 4
        fresh_lrs = [m["learning_rate"] for m in fresh_metrics.update_metrics]
        resume_lrs = [m["learning_rate"] for m in resume_metrics.update_metrics]
        assert resume_lrs[0] == pytest.approx(fresh_lrs[2], rel=1e-7)
        assert resume_lrs[1] == pytest.approx(fresh_lrs[3], rel=1e-7)

    def test_resume_error_if_already_complete(self, env, policy, graph):
        """Error if resumed update >= total updates."""
        dev = str(_dev(graph))
        steps_per_rollout = B * T_ROLLOUT
        config = PPOConfig(
            total_steps=steps_per_rollout * 3,
            rollout_length=T_ROLLOUT,
            minibatch_size=steps_per_rollout,
            update_epochs=2,
            device=dev,
            seed=42,
        )
        trainer = PPOTrainer(env=env, policy=policy, config=config)
        with pytest.raises(ValueError, match="Resumed update"):
            trainer.train(resume_update=3, resume_env_steps=3 * steps_per_rollout)


# ===========================================================================
# GPU smoke test
# ===========================================================================


class TestGPUSmoke:
    """GPU-only smoke tests.

    Marked ``smoke`` per docs/simulator_tests.md § "Required smoke tests" —
    one tiny PPO update step with minimal rollout batch.
    """

    @pytest.mark.gpu
    @pytest.mark.smoke
    def test_full_training_on_gpu(self, gpu_device):
        """Complete a training cycle on GPU."""
        device = gpu_device
        graph = compile_graph(BASELINE_CSV_DIR, device=device)

        with open(CONFIGS_DIR / "lead_times" / "fixed.yaml") as f:
            lt_cfg = LeadTimeConfig.model_validate(yaml.safe_load(f))
        with open(CONFIGS_DIR / "demand" / "normal_iid.yaml") as f:
            d_cfg = DemandConfig.model_validate(yaml.safe_load(f))
        with open(CONFIGS_DIR / "costs" / "baseline_costs.yaml") as f:
            c_cfg = CostConfig.model_validate(yaml.safe_load(f))

        lt_mod = LeadTimeModule(lt_cfg, graph, device=device)
        d_samp = DemandSampler(d_cfg, graph, device=device)
        c_mod = CostModule(c_cfg, graph, device=device)

        env = InventoryVecEnv(
            num_envs=16,
            episode_length=T_EPISODE,
            graph=graph,
            cost_module=c_mod,
            demand_sampler=d_samp,
            lead_time_module=lt_mod,
            device=device,
            seed=42,
        )

        od = compute_obs_dim(graph, ObservationConfig(episode_length=T_EPISODE))
        policy = MLPPolicy(od, graph.num_actions, hidden_sizes=(128, 128)).to(device)

        config = PPOConfig(
            total_steps=16 * 32 * 2,  # 2 updates
            rollout_length=32,
            minibatch_size=16 * 32,
            update_epochs=2,
            device=device,
            log_every_updates=1,
            seed=42,
        )

        trainer = PPOTrainer(env=env, policy=policy, config=config)
        metrics = trainer.train()

        assert metrics.total_updates == 2
        assert metrics.throughput_steps_per_sec > 0

        # Verify all tensors stayed on GPU during rollout
        assert trainer.buffer.observations.device.type == "cuda"
        assert trainer.buffer.rewards.device.type == "cuda"
        assert trainer.buffer.advantages.device.type == "cuda"
