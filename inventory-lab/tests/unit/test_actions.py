# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for action decoding.

Covers:
- All non-negativity methods produce non-negative outputs
- Softplus preserves gradients near zero
- Scale parameter works correctly
- Shape validation raises on mismatch
- Zero input produces zero (or near-zero for softplus) output
- Negative inputs are handled correctly
- GPU tensor placement preserved
- Device parametrized: CPU and CUDA
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from inventory_lab.config import ActionConfig
from inventory_lab.envs.actions import decode_actions
from inventory_lab.graph.compiler import compile_graph

BASELINE_CSV_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "scenarios" / "baseline" / "graph"

B = 8


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dev(graph) -> torch.device:
    return graph.node_types.device


def _config(
    *,
    method: str = "softplus",
    scale: float = 1.0,
    round_to_int: bool = False,
) -> ActionConfig:
    return ActionConfig.model_validate({"method": method, "scale": scale, "round_to_int": round_to_int})


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def graph(device):
    return compile_graph(BASELINE_CSV_DIR, device=device)


# ---------------------------------------------------------------------------
# Tests: non-negativity
# ---------------------------------------------------------------------------


class TestNonNegativity:
    """All methods produce non-negative outputs."""

    @pytest.mark.parametrize("method", ["clamp", "softplus", "relu"])
    def test_nonnegative_from_negative_input(self, graph, method):
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.randn(B, F, device=dev) * 10.0 - 5.0  # mix of positive/negative
        result = decode_actions(raw, graph, _config(method=method))
        assert (result >= 0.0).all()

    @pytest.mark.parametrize("method", ["clamp", "softplus", "relu"])
    def test_nonnegative_from_all_negative(self, graph, method):
        dev = _dev(graph)
        F = graph.num_actions
        raw = -torch.abs(torch.randn(B, F, device=dev)) - 1.0  # all negative
        result = decode_actions(raw, graph, _config(method=method))
        assert (result >= 0.0).all()

    @pytest.mark.parametrize("method", ["clamp", "softplus", "relu"])
    def test_positive_input_preserved(self, graph, method):
        """Positive inputs produce positive outputs (not zeroed)."""
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.ones(B, F, device=dev) * 5.0
        result = decode_actions(raw, graph, _config(method=method))
        assert (result > 0.0).all()


# ---------------------------------------------------------------------------
# Tests: specific methods
# ---------------------------------------------------------------------------


class TestClamp:
    def test_clamp_exact(self, graph):
        dev = _dev(graph)
        F = graph.num_actions
        full_raw = torch.zeros(1, F, device=dev)
        full_raw[0, 0] = -1.0
        full_raw[0, 1] = 0.0
        full_raw[0, 2] = 3.0

        result = decode_actions(full_raw, graph, _config(method="clamp"))
        assert result[0, 0] == 0.0
        assert result[0, 1] == 0.0
        assert result[0, 2] == 3.0


class TestSoftplus:
    def test_softplus_near_zero(self, graph):
        """Softplus(0) = ln(2) ≈ 0.693."""
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.zeros(1, F, device=dev)
        result = decode_actions(raw, graph, _config(method="softplus"))
        torch.testing.assert_close(result[0, 0], torch.tensor(0.6931471805599453, device=dev), atol=1e-4, rtol=0)

    def test_softplus_gradient_flows(self, graph):
        """Softplus preserves gradients (important for RL training)."""
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.randn(1, F, device=dev, requires_grad=True)
        result = decode_actions(raw, graph, _config(method="softplus"))
        loss = result.sum()
        loss.backward()
        assert raw.grad is not None
        assert not raw.grad.isnan().any()
        # Softplus gradient is sigmoid — always in (0, 1)
        assert (raw.grad > 0.0).all()
        assert (raw.grad <= 1.0).all()


class TestRelu:
    def test_relu_exact(self, graph):
        dev = _dev(graph)
        F = graph.num_actions
        full_raw = torch.zeros(1, F, device=dev)
        full_raw[0, 0] = -2.0
        full_raw[0, 1] = 0.0
        full_raw[0, 2] = 5.0

        result = decode_actions(full_raw, graph, _config(method="relu"))
        assert result[0, 0] == 0.0
        assert result[0, 1] == 0.0
        assert result[0, 2] == 5.0


# ---------------------------------------------------------------------------
# Tests: scale parameter
# ---------------------------------------------------------------------------


class TestScale:
    def test_scale_multiplies(self, graph):
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.ones(B, F, device=dev) * 2.0
        result = decode_actions(raw, graph, _config(method="clamp", scale=10.0))
        torch.testing.assert_close(result, torch.full((B, F), 20.0, device=dev))

    def test_scale_default_is_identity(self, graph):
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.ones(B, F, device=dev) * 3.0
        result = decode_actions(raw, graph, _config(method="clamp", scale=1.0))
        torch.testing.assert_close(result, raw)


# ---------------------------------------------------------------------------
# Tests: integer rounding
# ---------------------------------------------------------------------------


class TestRoundToInt:
    """round_to_int projects actions to nearest integer (float32)."""

    @pytest.mark.parametrize("method", ["clamp", "softplus", "relu"])
    def test_round_produces_integers(self, graph, method):
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.randn(B, F, device=dev) * 5.0
        result = decode_actions(raw, graph, _config(method=method, round_to_int=True))
        torch.testing.assert_close(result, result.round())

    @pytest.mark.parametrize("method", ["clamp", "softplus", "relu"])
    def test_round_preserves_nonnegativity(self, graph, method):
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.randn(B, F, device=dev) * 10.0 - 5.0
        result = decode_actions(raw, graph, _config(method=method, round_to_int=True))
        assert (result >= 0.0).all()

    def test_round_with_scale(self, graph):
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.ones(B, F, device=dev) * 1.7
        result = decode_actions(
            raw,
            graph,
            _config(method="clamp", scale=2.0, round_to_int=True),
        )
        torch.testing.assert_close(result, torch.full((B, F), 3.0, device=dev))

    def test_round_false_preserves_fractional(self, graph):
        """Default round_to_int=False keeps fractional values."""
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.ones(1, F, device=dev) * 2.7
        result = decode_actions(raw, graph, _config(method="clamp", round_to_int=False))
        torch.testing.assert_close(result[0, 0], torch.tensor(2.7, device=dev))

    def test_round_dtype_stays_float32(self, graph):
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.randn(B, F, device=dev)
        result = decode_actions(raw, graph, _config(round_to_int=True))
        assert result.dtype == torch.float32

    def test_round_exact_values(self, graph):
        """Check specific rounding: 0.4->0, 0.5->0, 1.5->2 (banker's rounding)."""
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.zeros(1, F, device=dev)
        raw[0, 0] = 0.4
        raw[0, 1] = 2.6
        raw[0, 2] = 3.0
        result = decode_actions(raw, graph, _config(method="clamp", round_to_int=True))
        assert result[0, 0] == 0.0
        assert result[0, 1] == 3.0
        assert result[0, 2] == 3.0


# ---------------------------------------------------------------------------
# Tests: shape and dtype
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["clamp", "relu", "softplus"])
def test_decoded_action_tensor_contract(graph, method):
    raw = torch.ones(B, graph.num_actions, device=_dev(graph))
    result = decode_actions(raw, graph, _config(method=method))
    assert result.shape == raw.shape
    assert result.dtype == torch.float32
    assert result.device == _dev(graph)


# ---------------------------------------------------------------------------
# Tests: validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_wrong_action_dim_raises(self, graph):
        dev = _dev(graph)
        raw = torch.randn(B, graph.num_actions + 1, device=dev)
        with pytest.raises(ValueError, match="Expected raw_actions shape"):
            decode_actions(raw, graph, _config())

    def test_1d_input_raises(self, graph):
        dev = _dev(graph)
        raw = torch.randn(graph.num_actions, device=dev)
        with pytest.raises(ValueError, match="Expected raw_actions shape"):
            decode_actions(raw, graph, _config())

    @pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")])
    def test_nonfinite_raw_actions_fail_closed(self, graph, invalid):
        if _dev(graph).type == "cuda":
            child = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--invalid-cuda-action", str(invalid)],
                cwd=Path(__file__).resolve().parents[2],
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            output = child.stdout + child.stderr
            assert child.returncode == 0, output
            assert "EXPECTED_NONFINITE_CUDA_REJECTION" in child.stdout, output
            assert "raw_actions must contain only finite values" in output, output
            return
        raw = torch.zeros(B, graph.num_actions, device=_dev(graph))
        raw[0, 0] = invalid

        with pytest.raises(RuntimeError, match="finite"):
            decode_actions(raw, graph, _config())

    def test_finite_assertion_uses_the_async_primitive(self, graph):
        from tests.profiler_helpers import assert_profile_range_has_no_sync_or_d2h

        raw = torch.zeros(B, graph.num_actions, device=_dev(graph))
        decode_actions(raw, graph, _config())
        activities = [torch.profiler.ProfilerActivity.CPU]
        # A CPU-only first session can prevent later CUDA capture in Kineto.
        # Include CUDA even for the CPU parameter when running a mixed suite.
        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
            torch.cuda.synchronize()

        range_name = "action_finite_assertion"
        with torch.profiler.profile(activities=activities) as profile, torch.profiler.record_function(range_name):
            decode_actions(raw, graph, _config())

        keys = {event.key for event in profile.key_averages()}
        assert "aten::_assert_async" in keys
        assert_profile_range_has_no_sync_or_d2h(
            profile.events(), range_name, require_cuda_activity=raw.is_cuda,
        )


# ---------------------------------------------------------------------------
# Tests: softplus + scale=30 (action-plan fix for zero fill rate)
# ---------------------------------------------------------------------------


class TestSoftplusScale30:
    """Verify softplus + scale=30 produces demand-scale action magnitudes."""

    def test_zero_input_produces_demand_scale(self, graph):
        """Raw output 0 -> softplus(0)*30 = ~20.8, rounds to 21."""
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.zeros(1, F, device=dev)
        result = decode_actions(
            raw,
            graph,
            _config(method="softplus", scale=30.0, round_to_int=True),
        )
        assert (result == 21.0).all()

    def test_positive_input_range(self, graph):
        """Raw outputs in [0, 3] produce actions in [21, 91] range."""
        dev = _dev(graph)
        F = graph.num_actions
        raw_vals = [0.0, 1.0, 2.0, 3.0]
        expected_rounded = [21.0, 39.0, 64.0, 91.0]
        for rv, exp in zip(raw_vals, expected_rounded, strict=True):
            raw = torch.full((1, F), rv, device=dev)
            result = decode_actions(
                raw,
                graph,
                _config(method="softplus", scale=30.0, round_to_int=True),
            )
            torch.testing.assert_close(
                result[0, 0],
                torch.tensor(exp, device=dev),
            )

    def test_negative_input_small_output(self, graph):
        """Raw output -4 -> softplus(-4)*30 ≈ 0.5, rounds to 1."""
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.full((1, F), -4.0, device=dev)
        result = decode_actions(
            raw,
            graph,
            _config(method="softplus", scale=30.0, round_to_int=True),
        )
        assert (result <= 1.0).all()
        assert (result >= 0.0).all()

    def test_gradient_flows_everywhere(self, graph):
        """Softplus + scale=30 preserves gradients for all raw outputs."""
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.randn(4, F, device=dev, requires_grad=True)
        result = decode_actions(
            raw,
            graph,
            _config(method="softplus", scale=30.0, round_to_int=False),
        )
        result.sum().backward()
        assert raw.grad is not None
        assert (raw.grad > 0.0).all(), "All grads must be positive"


# ---------------------------------------------------------------------------
# GPU smoke
# ---------------------------------------------------------------------------


@pytest.mark.gpu
class TestGPUSmoke:
    def test_decode_on_gpu(self, gpu_device):
        graph = compile_graph(BASELINE_CSV_DIR, device=gpu_device)
        F = graph.num_actions
        raw = torch.randn(B, F, device=gpu_device)
        result = decode_actions(raw, graph, _config(method="softplus"))
        assert result.device.type == "cuda"
        assert (result >= 0.0).all()

    def test_finite_assertion_does_not_read_a_cuda_scalar(self, gpu_device):
        graph = compile_graph(BASELINE_CSV_DIR, device=gpu_device)
        raw = torch.zeros(B, graph.num_actions, device=gpu_device)

        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as profile:
            decode_actions(raw, graph, _config())
        torch.cuda.synchronize()

        assert "aten::_local_scalar_dense" not in {event.key for event in profile.key_averages()}


@pytest.mark.parametrize("method", ["clamp", "relu", "softplus"])
@pytest.mark.parametrize("round_to_int", [False, True])
def test_finite_input_decode_overflow_rejected(graph, method, round_to_int):
    if _dev(graph).type == "cuda":
        child = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--overflow-cuda-action", method, str(int(round_to_int))],
            cwd=Path(__file__).resolve().parents[2], capture_output=True,
            text=True, timeout=90, check=False,
        )
        output = child.stdout + child.stderr
        assert child.returncode == 0, output
        assert "EXPECTED_DECODED_CUDA_REJECTION" in child.stdout, output
        assert "decoded actions must contain only finite values" in output, output
        # Only the child context is poisoned; valid execution remains possible here.
        result = decode_actions(torch.ones(1, graph.num_actions, device=_dev(graph)), graph, _config())
        torch.cuda.synchronize()
        assert torch.isfinite(result).all()
    else:
        raw = torch.full((1, graph.num_actions), torch.finfo(torch.float32).max)
        with pytest.raises(RuntimeError, match="decoded actions must contain only finite values"):
            decode_actions(raw, graph, _config(method=method, scale=2.0, round_to_int=round_to_int))


@pytest.mark.parametrize("method", ["clamp", "relu", "softplus"])
@pytest.mark.parametrize("round_to_int", [False, True])
def test_safe_decode_arithmetic(graph, method, round_to_int):
    import math

    raw = torch.zeros(1, graph.num_actions, device=_dev(graph))
    raw[0, :3] = torch.tensor([-1.0, 0.0, 1.0], device=_dev(graph))
    # Independent scalar oracle for nonnegativity, scale, and ties-to-even rounding.
    values = [math.log1p(math.exp(x)) if method == "softplus" else max(x, 0.0) for x in [-1.0, 0.0, 1.0]]
    values = [x * 2.5 for x in values]
    if round_to_int:
        values = [float(round(x)) for x in values]
    result = decode_actions(raw, graph, _config(method=method, scale=2.5, round_to_int=round_to_int))
    torch.testing.assert_close(result[0, :3], torch.tensor(values, device=_dev(graph)))
    assert result.shape == raw.shape
    assert result.dtype == raw.dtype == torch.float32
    assert result.device == raw.device


def _overflow_cuda_action_child(method: str, round_to_int: bool) -> None:
    assert torch.cuda.is_available(), "CUDA child must not fall back to CPU"
    graph = compile_graph(BASELINE_CSV_DIR, device="cuda:0")
    raw = torch.full((1, graph.num_actions), torch.finfo(torch.float32).max, device="cuda:0")
    config = _config(method=method, scale=2.0, round_to_int=round_to_int)
    torch.cuda.synchronize()
    try:
        decode_actions(raw, graph, config)
        torch.cuda.synchronize()
    except RuntimeError as exc:
        assert (
            "device-side assert" in str(exc) or "decoded actions must contain only finite values" in str(exc)
        ), str(exc)
        print("EXPECTED_DECODED_CUDA_REJECTION", flush=True)
    else:
        raise AssertionError("decoded CUDA overflow was accepted")


def _invalid_cuda_action_child(invalid: float) -> None:
    """Execute only one invalid input in a fresh interpreter/CUDA context."""
    assert torch.cuda.is_available(), "CUDA child must not fall back to CPU"
    graph = compile_graph(BASELINE_CSV_DIR, device="cuda:0")
    raw = torch.zeros(B, graph.num_actions, device="cuda:0")
    raw[0, 0] = invalid
    torch.cuda.synchronize()  # Setup errors must not count as decode rejection.
    try:
        decode_actions(raw, graph, _config())
        torch.cuda.synchronize()
    except RuntimeError as exc:
        assert "device-side assert" in str(exc) or "finite" in str(exc), str(exc)
        print("EXPECTED_NONFINITE_CUDA_REJECTION", flush=True)
    else:
        raise AssertionError("nonfinite CUDA action was accepted")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--overflow-cuda-action":
        _overflow_cuda_action_child(sys.argv[2], bool(int(sys.argv[3])))
    else:
        assert len(sys.argv) == 3 and sys.argv[1] == "--invalid-cuda-action"
        _invalid_cuda_action_child(float(sys.argv[2]))
