"""Tests for public environment factory API shape."""

from __future__ import annotations

from inspect import signature

from inventory_lab.envs.factory import (
    _COMMON_ENV_FACTORY_ARG_NAMES,
    _TORCHRL_ENV_FACTORY_ARG_NAMES,
    make_torchrl_env,
    make_vec_env,
)


def test_env_factory_common_args_stay_identical() -> None:
    """TorchRL appends adapter args after the shared simulator factory args."""
    vec_arg_names = tuple(signature(make_vec_env).parameters)
    torchrl_arg_names = tuple(signature(make_torchrl_env).parameters)

    assert vec_arg_names == _COMMON_ENV_FACTORY_ARG_NAMES
    assert torchrl_arg_names[: len(vec_arg_names)] == vec_arg_names
    assert torchrl_arg_names == _TORCHRL_ENV_FACTORY_ARG_NAMES
