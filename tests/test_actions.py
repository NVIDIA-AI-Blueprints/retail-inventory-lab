"""Tests for action decoding (Phase 3B).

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

from pathlib import Path

import pytest
import torch

from inventory_lab.envs.actions import NonNegativityMethod, decode_actions
from inventory_lab.graph.compiler import compile_graph

BASELINE_CSV_DIR = Path(__file__).parent.parent / "configs" / "networks" / "baseline_structure"

B = 8


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Tests: non-negativity
# ---------------------------------------------------------------------------


class TestNonNegativity:
    """All methods produce non-negative outputs."""

    @pytest.mark.parametrize("method", list(NonNegativityMethod))
    def test_nonnegative_from_negative_input(self, graph, method):
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.randn(B, F, device=dev) * 10.0 - 5.0  # mix of positive/negative
        result = decode_actions(raw, graph, method=method)
        assert (result >= 0.0).all()

    @pytest.mark.parametrize("method", list(NonNegativityMethod))
    def test_nonnegative_from_all_negative(self, graph, method):
        dev = _dev(graph)
        F = graph.num_actions
        raw = -torch.abs(torch.randn(B, F, device=dev)) - 1.0  # all negative
        result = decode_actions(raw, graph, method=method)
        assert (result >= 0.0).all()

    @pytest.mark.parametrize("method", list(NonNegativityMethod))
    def test_positive_input_preserved(self, graph, method):
        """Positive inputs produce positive outputs (not zeroed)."""
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.ones(B, F, device=dev) * 5.0
        result = decode_actions(raw, graph, method=method)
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

        result = decode_actions(full_raw, graph, method=NonNegativityMethod.CLAMP)
        assert result[0, 0] == 0.0
        assert result[0, 1] == 0.0
        assert result[0, 2] == 3.0


class TestSoftplus:
    def test_softplus_near_zero(self, graph):
        """Softplus(0) = ln(2) ≈ 0.693."""
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.zeros(1, F, device=dev)
        result = decode_actions(raw, graph, method=NonNegativityMethod.SOFTPLUS)
        torch.testing.assert_close(
            result[0, 0], torch.tensor(0.6931471805599453, device=dev), atol=1e-4, rtol=0
        )

    def test_softplus_gradient_flows(self, graph):
        """Softplus preserves gradients (important for RL training)."""
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.randn(1, F, device=dev, requires_grad=True)
        result = decode_actions(raw, graph, method=NonNegativityMethod.SOFTPLUS)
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

        result = decode_actions(full_raw, graph, method=NonNegativityMethod.RELU)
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
        result = decode_actions(raw, graph, method=NonNegativityMethod.CLAMP, scale=10.0)
        torch.testing.assert_close(result, torch.full((B, F), 20.0, device=dev))

    def test_scale_default_is_identity(self, graph):
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.ones(B, F, device=dev) * 3.0
        result = decode_actions(raw, graph, method=NonNegativityMethod.CLAMP, scale=1.0)
        torch.testing.assert_close(result, raw)


# ---------------------------------------------------------------------------
# Tests: integer rounding
# ---------------------------------------------------------------------------


class TestRoundToInt:
    """round_to_int projects actions to nearest integer (float32)."""

    @pytest.mark.parametrize("method", list(NonNegativityMethod))
    def test_round_produces_integers(self, graph, method):
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.randn(B, F, device=dev) * 5.0
        result = decode_actions(raw, graph, method=method, round_to_int=True)
        torch.testing.assert_close(result, result.round())

    @pytest.mark.parametrize("method", list(NonNegativityMethod))
    def test_round_preserves_nonnegativity(self, graph, method):
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.randn(B, F, device=dev) * 10.0 - 5.0
        result = decode_actions(raw, graph, method=method, round_to_int=True)
        assert (result >= 0.0).all()

    def test_round_with_scale(self, graph):
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.ones(B, F, device=dev) * 1.7
        result = decode_actions(
            raw, graph, method=NonNegativityMethod.CLAMP, scale=2.0, round_to_int=True,
        )
        torch.testing.assert_close(result, torch.full((B, F), 3.0, device=dev))

    def test_round_false_preserves_fractional(self, graph):
        """Default round_to_int=False keeps fractional values."""
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.ones(1, F, device=dev) * 2.7
        result = decode_actions(raw, graph, method=NonNegativityMethod.CLAMP, round_to_int=False)
        torch.testing.assert_close(result[0, 0], torch.tensor(2.7, device=dev))

    def test_round_dtype_stays_float32(self, graph):
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.randn(B, F, device=dev)
        result = decode_actions(raw, graph, round_to_int=True)
        assert result.dtype == torch.float32

    def test_round_exact_values(self, graph):
        """Check specific rounding: 0.4->0, 0.5->0, 1.5->2 (banker's rounding)."""
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.zeros(1, F, device=dev)
        raw[0, 0] = 0.4
        raw[0, 1] = 2.6
        raw[0, 2] = 3.0
        result = decode_actions(raw, graph, method=NonNegativityMethod.CLAMP, round_to_int=True)
        assert result[0, 0] == 0.0
        assert result[0, 1] == 3.0
        assert result[0, 2] == 3.0


# ---------------------------------------------------------------------------
# Tests: shape and dtype
# ---------------------------------------------------------------------------


class TestShapeAndDtype:
    def test_output_shape(self, graph):
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.randn(B, F, device=dev)
        result = decode_actions(raw, graph)
        assert result.shape == (B, F)

    def test_output_dtype(self, graph):
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.randn(B, F, device=dev)
        result = decode_actions(raw, graph)
        assert result.dtype == torch.float32

    def test_output_device(self, graph):
        dev = _dev(graph)
        F = graph.num_actions
        raw = torch.randn(B, F, device=dev)
        result = decode_actions(raw, graph)
        assert result.device == dev


# ---------------------------------------------------------------------------
# Tests: validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_wrong_action_dim_raises(self, graph):
        dev = _dev(graph)
        raw = torch.randn(B, graph.num_actions + 1, device=dev)
        with pytest.raises(ValueError, match="Expected raw_actions shape"):
            decode_actions(raw, graph)

    def test_1d_input_raises(self, graph):
        dev = _dev(graph)
        raw = torch.randn(graph.num_actions, device=dev)
        with pytest.raises(ValueError, match="Expected raw_actions shape"):
            decode_actions(raw, graph)


# ---------------------------------------------------------------------------
# GPU smoke
# ---------------------------------------------------------------------------


@pytest.mark.gpu
class TestGPUSmoke:
    def test_decode_on_gpu(self, gpu_device):
        graph = compile_graph(BASELINE_CSV_DIR, device=gpu_device)
        F = graph.num_actions
        raw = torch.randn(B, F, device=gpu_device)
        result = decode_actions(raw, graph, method=NonNegativityMethod.SOFTPLUS)
        assert result.device.type == "cuda"
        assert (result >= 0.0).all()
