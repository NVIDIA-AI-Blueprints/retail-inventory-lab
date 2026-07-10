"""Tests for the TorchRL-native MLP model factory."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

EXAMPLE_MODEL = (
    Path(__file__).resolve().parents[2] / "examples" / "mlp" / "policy" / "model.py"
)


def _load_model_module() -> object:
    pytest.importorskip("torchrl")
    spec = importlib.util.spec_from_file_location(
        "torchrl_native_mlp_model_under_test",
        EXAMPLE_MODEL,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {EXAMPLE_MODEL}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module


def test_shared_actor_critic_uses_one_bounded_global_log_std_vector() -> None:
    model = _load_model_module()
    shared = model.SharedActorCriticNetwork(  # pyright: ignore[reportAttributeAccessIssue]
        obs_dim=3,
        action_dim=2,
        hidden_sizes=(4,),
        activation="relu",
        log_std_min=-2.0,
        log_std_max=1.5,
    )
    with torch.no_grad():
        shared.log_std.copy_(torch.tensor([-100.0, 100.0]))

    loc, scale, value = shared(torch.randn(4, 3))

    assert loc.shape == (4, 2)
    assert scale.shape == (4, 2)
    assert value.shape == (4, 1)
    assert scale[:, 0].tolist() == pytest.approx([math.exp(-2.0)] * 4)
    assert scale[:, 1].tolist() == pytest.approx([math.exp(1.5)] * 4)


def test_shared_actor_critic_rejects_inverted_log_std_bounds() -> None:
    model = _load_model_module()

    with pytest.raises(ValueError, match="log_std_min"):
        model.SharedActorCriticNetwork(  # pyright: ignore[reportAttributeAccessIssue]
            obs_dim=3,
            action_dim=2,
            hidden_sizes=(4,),
            activation="relu",
            log_std_min=1.0,
            log_std_max=0.0,
        )


def test_actor_policy_state_includes_value_head_like_known_good() -> None:
    model = _load_model_module()
    actor_critic = model.make_actor_critic(  # pyright: ignore[reportAttributeAccessIssue]
        obs_dim=3,
        action_dim=2,
        hidden_sizes=(4,),
        activation="relu",
        device="cpu",
        log_std_min=-2.0,
        log_std_max=1.5,
    )

    state_keys = set(actor_critic.get_policy_operator().state_dict())

    assert any(key.endswith("shared.log_std") for key in state_keys)
    assert any(key.endswith("shared.loc_head.weight") for key in state_keys)
    assert any(key.endswith("shared.value_head.weight") for key in state_keys)
