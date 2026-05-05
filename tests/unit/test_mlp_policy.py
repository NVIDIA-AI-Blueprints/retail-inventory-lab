"""Tests for the centralized MLP policy network.

Acceptance criteria (Phase 3C):
- Forward pass produces correct output shapes.
- Gradient flows through both policy and value heads.
- Unit tests pass on both CPU and CUDA.
"""

from __future__ import annotations

import pytest
import torch

from inventory_lab.policies.mlp_policy import MLPPolicy

# ---------------------------------------------------------------------------
# Dimensions matching the baseline scenario
# ---------------------------------------------------------------------------
OBS_DIM = 121  # N*K + N*K + N_ret*K + 1 (without action mask)
ACTION_DIM = 37  # |F| eligible (edge, SKU) pairs


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(params=["cpu", "cuda:0"], ids=["cpu", "cuda"])
def dev(request: pytest.FixtureRequest) -> str:
    if request.param == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return request.param


@pytest.fixture
def policy(dev: str) -> MLPPolicy:
    """Default policy matching ppo_small.yaml."""
    return MLPPolicy(
        obs_dim=OBS_DIM,
        action_dim=ACTION_DIM,
        hidden_sizes=(256, 256),
        activation="relu",
    ).to(dev)


@pytest.fixture
def obs_batch(dev: str) -> torch.Tensor:
    return torch.randn(8, OBS_DIM, device=dev)


# ---------------------------------------------------------------------------
# Forward pass shape tests
# ---------------------------------------------------------------------------
class TestForwardShapes:
    def test_action_mean_shape(self, policy: MLPPolicy, obs_batch: torch.Tensor) -> None:
        action_mean, _ = policy(obs_batch)
        assert action_mean.shape == (8, ACTION_DIM)

    def test_value_shape(self, policy: MLPPolicy, obs_batch: torch.Tensor) -> None:
        _, value = policy(obs_batch)
        assert value.shape == (8, 1)

    def test_output_dtype(self, policy: MLPPolicy, obs_batch: torch.Tensor) -> None:
        action_mean, value = policy(obs_batch)
        assert action_mean.dtype == torch.float32
        assert value.dtype == torch.float32

    def test_output_device(self, policy: MLPPolicy, obs_batch: torch.Tensor, dev: str) -> None:
        action_mean, value = policy(obs_batch)
        assert str(action_mean.device) == dev
        assert str(value.device) == dev

    def test_single_env(self, policy: MLPPolicy, dev: str) -> None:
        obs = torch.randn(1, OBS_DIM, device=dev)
        action_mean, value = policy(obs)
        assert action_mean.shape == (1, ACTION_DIM)
        assert value.shape == (1, 1)

    def test_large_batch(self, policy: MLPPolicy, dev: str) -> None:
        obs = torch.randn(1024, OBS_DIM, device=dev)
        action_mean, value = policy(obs)
        assert action_mean.shape == (1024, ACTION_DIM)
        assert value.shape == (1024, 1)


# ---------------------------------------------------------------------------
# Gradient flow tests
# ---------------------------------------------------------------------------
class TestGradientFlow:
    def test_policy_head_gradients(self, policy: MLPPolicy, obs_batch: torch.Tensor) -> None:
        action_mean, _ = policy(obs_batch)
        loss = action_mean.sum()
        loss.backward()
        # Policy head should have gradients
        assert policy.policy_head.weight.grad is not None
        assert policy.policy_head.weight.grad.abs().sum() > 0
        # Backbone should have gradients from policy head
        first_linear = policy.backbone[0]
        assert first_linear.weight.grad is not None
        assert first_linear.weight.grad.abs().sum() > 0

    def test_value_head_gradients(self, policy: MLPPolicy, obs_batch: torch.Tensor) -> None:
        _, value = policy(obs_batch)
        loss = value.sum()
        loss.backward()
        # Value head should have gradients
        assert policy.value_head.weight.grad is not None
        assert policy.value_head.weight.grad.abs().sum() > 0
        # Backbone should have gradients from value head
        first_linear = policy.backbone[0]
        assert first_linear.weight.grad is not None
        assert first_linear.weight.grad.abs().sum() > 0

    def test_log_std_gradients(self, policy: MLPPolicy, obs_batch: torch.Tensor) -> None:
        dist, _ = policy.get_action_distribution(obs_batch)
        # Sample and compute log_prob to get gradients through log_std
        actions = dist.rsample()
        log_prob = dist.log_prob(actions).sum()
        log_prob.backward()
        assert policy.log_std.grad is not None
        assert policy.log_std.grad.abs().sum() > 0

    def test_combined_loss_gradients(self, policy: MLPPolicy, obs_batch: torch.Tensor) -> None:
        """Both heads receive gradients from a combined loss."""
        action_mean, value = policy(obs_batch)
        loss = action_mean.sum() + value.sum()
        loss.backward()
        assert policy.policy_head.weight.grad is not None
        assert policy.value_head.weight.grad is not None


# ---------------------------------------------------------------------------
# Action distribution tests
# ---------------------------------------------------------------------------
class TestActionDistribution:
    def test_distribution_type(self, policy: MLPPolicy, obs_batch: torch.Tensor) -> None:
        dist, _ = policy.get_action_distribution(obs_batch)
        assert isinstance(dist, torch.distributions.Normal)

    def test_sample_shape(self, policy: MLPPolicy, obs_batch: torch.Tensor) -> None:
        dist, _ = policy.get_action_distribution(obs_batch)
        sample = dist.sample()
        assert sample.shape == (8, ACTION_DIM)

    def test_log_prob_shape(self, policy: MLPPolicy, obs_batch: torch.Tensor) -> None:
        dist, _ = policy.get_action_distribution(obs_batch)
        sample = dist.sample()
        log_prob = dist.log_prob(sample)
        assert log_prob.shape == (8, ACTION_DIM)

    def test_rsample_differentiable(self, policy: MLPPolicy, obs_batch: torch.Tensor) -> None:
        dist, _ = policy.get_action_distribution(obs_batch)
        sample = dist.rsample()
        loss = sample.sum()
        loss.backward()
        assert policy.policy_head.weight.grad is not None

    def test_std_positive(self, policy: MLPPolicy, obs_batch: torch.Tensor) -> None:
        dist, _ = policy.get_action_distribution(obs_batch)
        assert (dist.stddev > 0).all()


# ---------------------------------------------------------------------------
# Configuration variation tests
# ---------------------------------------------------------------------------
class TestConfigVariations:
    @pytest.mark.parametrize("activation", ["relu", "tanh", "elu", "leaky_relu"])
    def test_activations(self, activation: str) -> None:
        policy = MLPPolicy(
            obs_dim=OBS_DIM,
            action_dim=ACTION_DIM,
            hidden_sizes=(64,),
            activation=activation,
        )
        obs = torch.randn(4, OBS_DIM)
        action_mean, value = policy(obs)
        assert action_mean.shape == (4, ACTION_DIM)
        assert value.shape == (4, 1)

    def test_single_hidden_layer(self) -> None:
        policy = MLPPolicy(
            obs_dim=OBS_DIM,
            action_dim=ACTION_DIM,
            hidden_sizes=(128,),
            activation="relu",
        )
        obs = torch.randn(4, OBS_DIM)
        action_mean, _value = policy(obs)
        assert action_mean.shape == (4, ACTION_DIM)

    def test_deep_network(self) -> None:
        policy = MLPPolicy(
            obs_dim=OBS_DIM,
            action_dim=ACTION_DIM,
            hidden_sizes=(128, 128, 64, 32),
            activation="relu",
        )
        obs = torch.randn(4, OBS_DIM)
        action_mean, _value = policy(obs)
        assert action_mean.shape == (4, ACTION_DIM)

    def test_custom_log_std_init(self) -> None:
        policy = MLPPolicy(
            obs_dim=OBS_DIM,
            action_dim=ACTION_DIM,
            hidden_sizes=(64,),
            activation="relu",
            log_std_init=-1.0,
        )
        expected_std = torch.exp(torch.tensor(-1.0))
        assert torch.allclose(policy.log_std.exp(), expected_std.expand(ACTION_DIM))

    def test_obs_with_action_mask(self) -> None:
        """Policy works with the larger obs dim when action mask is included."""
        obs_dim_with_mask = 158  # 121 + 37
        policy = MLPPolicy(
            obs_dim=obs_dim_with_mask,
            action_dim=ACTION_DIM,
            hidden_sizes=(256, 256),
            activation="relu",
        )
        obs = torch.randn(4, obs_dim_with_mask)
        action_mean, value = policy(obs)
        assert action_mean.shape == (4, ACTION_DIM)
        assert value.shape == (4, 1)


# ---------------------------------------------------------------------------
# Validation / error tests
# ---------------------------------------------------------------------------
class TestValidation:
    def test_invalid_activation(self) -> None:
        with pytest.raises(ValueError, match="Unknown activation"):
            MLPPolicy(obs_dim=10, action_dim=5, hidden_sizes=(32,), activation="gelu")

    def test_zero_obs_dim(self) -> None:
        with pytest.raises(ValueError, match="obs_dim must be positive"):
            MLPPolicy(obs_dim=0, action_dim=5, hidden_sizes=(32,))

    def test_zero_action_dim(self) -> None:
        with pytest.raises(ValueError, match="action_dim must be positive"):
            MLPPolicy(obs_dim=10, action_dim=0, hidden_sizes=(32,))

    def test_empty_hidden_sizes(self) -> None:
        with pytest.raises(ValueError, match="hidden_sizes must be non-empty"):
            MLPPolicy(obs_dim=10, action_dim=5, hidden_sizes=())


# ---------------------------------------------------------------------------
# Parameter count sanity test
# ---------------------------------------------------------------------------
class TestParameterCount:
    def test_parameter_count_default(self) -> None:
        """Verify parameter count for the default ppo_small config."""
        policy = MLPPolicy(
            obs_dim=OBS_DIM,
            action_dim=ACTION_DIM,
            hidden_sizes=(256, 256),
            activation="relu",
        )
        total = sum(p.numel() for p in policy.parameters())
        # backbone: (121*256 + 256) + (256*256 + 256) = 31232 + 65792 = 97024
        # policy_head: 256*37 + 37 = 9509
        # value_head: 256*1 + 1 = 257
        # log_std: 37
        expected = (121 * 256 + 256) + (256 * 256 + 256) + (256 * 37 + 37) + (256 * 1 + 1) + 37
        assert total == expected


# ---------------------------------------------------------------------------
# GPU smoke test
# ---------------------------------------------------------------------------
@pytest.mark.gpu
@pytest.mark.smoke
class TestGPUSmoke:
    """MLP forward/grad smoke per docs/simulator_tests.md § Required smoke tests."""

    def test_forward_on_gpu(self, gpu_device: str) -> None:
        policy = MLPPolicy(
            obs_dim=OBS_DIM,
            action_dim=ACTION_DIM,
            hidden_sizes=(256, 256),
            activation="relu",
        ).to(gpu_device)
        obs = torch.randn(64, OBS_DIM, device=gpu_device)
        action_mean, value = policy(obs)
        assert str(action_mean.device).startswith("cuda")
        assert str(value.device).startswith("cuda")

    def test_gradient_flow_on_gpu(self, gpu_device: str) -> None:
        policy = MLPPolicy(
            obs_dim=OBS_DIM,
            action_dim=ACTION_DIM,
            hidden_sizes=(256, 256),
            activation="relu",
        ).to(gpu_device)
        obs = torch.randn(64, OBS_DIM, device=gpu_device)
        dist, value = policy.get_action_distribution(obs)
        actions = dist.rsample()
        loss = dist.log_prob(actions).sum() + value.sum()
        loss.backward()
        assert policy.policy_head.weight.grad is not None
        assert policy.value_head.weight.grad is not None
        assert policy.log_std.grad is not None
