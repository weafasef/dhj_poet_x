import torch
import pytest
from dhj_poet_x import (
    quantize_symmetric,
    dequantize,
    PoetLayer,
    PoetLinear,
    poet_x_forward_fast,
    poet_x_forward_mem,
)


# ---------------------------------------------------------------------------
# quantize_symmetric
# ---------------------------------------------------------------------------

def test_quantize_symmetric_round_trip_error():
    w = torch.randn(64, 64)
    w_q, scale = quantize_symmetric(w)
    w_hat = dequantize(w_q, scale)
    assert w_hat.shape == w.shape
    max_err = (w - w_hat).abs().max()
    assert max_err < scale * 0.6  # within half a quantization step


def test_quantize_symmetric_int8_range():
    w = torch.randn(128, 128)
    w_q, scale = quantize_symmetric(w)
    assert w_q.dtype == torch.int8
    assert w_q.min() >= -127
    assert w_q.max() <= 127


def test_quantize_symmetric_scale_positive():
    w = torch.randn(32, 32)
    _, scale = quantize_symmetric(w)
    assert scale.item() > 0


def test_quantize_symmetric_int8_dtype():
    w = torch.randn(16, 16)
    w_q, _ = quantize_symmetric(w)
    assert w_q.dtype == torch.int8


def test_quantize_symmetric_scale_formula():
    w = torch.tensor([[-1.27, 0.0], [0.0, 1.27]])
    _, scale = quantize_symmetric(w)
    assert torch.allclose(scale, torch.tensor(0.01), atol=1e-6)


def test_quantize_symmetric_zero_guard():
    w = torch.zeros(10, 10)
    w_q, scale = quantize_symmetric(w)
    assert scale.item() > 0  # didn't divide by zero


def test_dequantize_round_trip():
    w = torch.randn(32, 32)
    w_q, scale = quantize_symmetric(w)
    w_hat = dequantize(w_q, scale)
    # shape and dtype correct
    assert w_hat.shape == w.shape
    assert w_hat.dtype == torch.float32


# ---------------------------------------------------------------------------
# PoetLayer: quantization
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8)])
def test_quantize_w0_replaces_W0(k, b):
    layer = PoetLayer(k, b, seed=42)
    layer.quantize_w0()
    assert hasattr(layer, "W0_q")
    assert hasattr(layer, "W0_scale")
    assert not hasattr(layer, "W0")


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_is_quantized_property(k, b):
    layer = PoetLayer(k, b, seed=42)
    assert not layer.is_quantized
    layer.quantize_w0()
    assert layer.is_quantized


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_quantize_w0_double_call_raises(k, b):
    layer = PoetLayer(k, b, seed=42)
    layer.quantize_w0()
    with pytest.raises(RuntimeError, match="already quantized"):
        layer.quantize_w0()


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_get_w0_returns_dequantized(k, b):
    layer = PoetLayer(k, b, seed=42)
    w0_orig = layer.W0.clone()
    layer.quantize_w0()
    w0_restored = layer.get_w0()
    # INT8 quantization error ~ scale/2
    assert torch.allclose(w0_restored, w0_orig, atol=5e-3)


@pytest.mark.parametrize("k,b,atol", [(4, 8, 1e-5), (8, 64, 1e-2)])
def test_forward_quantized_invariant(k, b, atol):
    """forward(x) ≈ x @ merge_weights() — invariant preserved after quantize.

    Both forward() and merge_weights() call get_w0(), so the only error
    source is CNP truncation (same as unquantized Step 5).
    """
    n = k * b
    x = torch.randn(3, n)
    layer = PoetLayer(k, b, seed=42)
    layer.quantize_w0()
    y = layer(x)
    expected = x @ layer.merge_weights()
    assert torch.allclose(y, expected, atol=atol)


@pytest.mark.parametrize("k,b,atol", [(4, 8, 1e-5)])
def test_forward_quantized_with_bias(k, b, atol):
    """PoetLinear forward(x) ≈ x @ merge_weights() + bias after quantize."""
    n = k * b
    pl = PoetLinear(n, n, k, b, bias=True, seed=42)
    pl.quantize_w0()
    x = torch.randn(3, n)
    y = pl(x)
    expected = x @ pl.merge_weights() + pl.bias
    assert torch.allclose(y, expected, atol=atol)


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_gradient_flows_quantized_w0(k, b):
    layer = PoetLayer(k, b, seed=42)
    layer.quantize_w0()
    x = torch.randn(3, k * b)
    y = layer(x)
    y.sum().backward()
    assert layer.R_G.params.grad is not None
    assert layer.P_G.params.grad is not None


# ---------------------------------------------------------------------------
# checkpoint + quantized
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8)])
def test_checkpoint_fast_quantized(k, b):
    """Functional compatibility — no memory savings (matmul not in checkpoint)."""
    layer = PoetLayer(k, b, seed=42)
    layer.quantize_w0()
    x = torch.randn(3, k * b)
    y_q_fast = poet_x_forward_fast(layer, x)
    y_q_direct = layer(x)
    assert torch.allclose(y_q_fast, y_q_direct, atol=1e-6)


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_checkpoint_mem_quantized(k, b):
    """Memory benefit confirmed — full forward recomputed during backward."""
    layer = PoetLayer(k, b, seed=42)
    layer.quantize_w0()
    x = torch.randn(3, k * b)
    y_q_mem = poet_x_forward_mem(layer, x)
    y_q_direct = layer(x)
    assert torch.allclose(y_q_mem, y_q_direct, atol=1e-6)


# ---------------------------------------------------------------------------
# PoetLinear integration
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8)])
def test_poet_linear_quantize_w0_delegates(k, b):
    n = k * b
    pl = PoetLinear(n, n, k, b, seed=42)
    pl.quantize_w0()
    assert pl.layer.is_quantized


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_poet_linear_is_quantized_delegates(k, b):
    n = k * b
    pl = PoetLinear(n, n, k, b, seed=42)
    assert not pl.is_quantized
    pl.quantize_w0()
    assert pl.is_quantized


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_poet_linear_merge_weights_after_quantize(k, b):
    n = k * b
    pl = PoetLinear(n, n, k, b, seed=42)
    W_before = pl.merge_weights().clone()
    pl.quantize_w0()
    W_after = pl.merge_weights()
    # R @ ΔW0 @ P: Frobenius norm preserved by orthogonal R, P.
    # per-element max ≈ 4 × scale/√12 ≈ 0.004, atol=5e-3 gives ~1.2× margin.
    assert torch.allclose(W_before, W_after, atol=5e-3)
    assert W_after.shape == (n, n)


# ---------------------------------------------------------------------------
# state_dict
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8)])
def test_state_dict_after_quantize(k, b):
    layer = PoetLayer(k, b, seed=42)
    layer.quantize_w0()
    sd = layer.state_dict()
    assert "W0_q" in sd
    assert "W0_scale" in sd
    assert "W0" not in sd
    assert sd["W0_q"].dtype == torch.int8


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_state_dict_round_trip_quantized(k, b):
    n = k * b
    layer1 = PoetLayer(k, b, seed=42)
    layer1.quantize_w0()

    layer2 = PoetLayer(k, b, seed=42)
    layer2.quantize_w0()

    # Transfer state from layer1 to layer2
    layer2.load_state_dict(layer1.state_dict())

    x = torch.randn(3, n)
    assert torch.equal(layer1(x), layer2(x))
