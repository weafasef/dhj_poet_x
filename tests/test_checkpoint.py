import torch
import pytest
from dhj_poet_x import PoetLayer, poet_x_forward_fast, poet_x_forward_mem


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _grad_norm(params) -> float:
    """Sum of L2 norms of gradients for a list of parameters."""
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    return total ** 0.5


# ---------------------------------------------------------------------------
# output correctness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8), (8, 16)])
def test_fast_output_matches_forward(k, b):
    layer = PoetLayer(k, b, seed=42)
    n = k * b
    x = torch.randn(3, n)
    expected = layer(x)
    actual = poet_x_forward_fast(layer, x)
    assert torch.allclose(actual, expected, atol=1e-6)


@pytest.mark.parametrize("k,b", [(4, 8), (8, 16)])
def test_mem_output_matches_forward(k, b):
    layer = PoetLayer(k, b, seed=42)
    n = k * b
    x = torch.randn(3, n)
    expected = layer(x)
    actual = poet_x_forward_mem(layer, x)
    assert torch.allclose(actual, expected, atol=1e-6)


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_fast_and_mem_agree(k, b):
    layer = PoetLayer(k, b, seed=42)
    n = k * b
    x = torch.randn(3, n)
    out_fast = poet_x_forward_fast(layer, x)
    out_mem = poet_x_forward_mem(layer, x)
    assert torch.allclose(out_fast, out_mem, atol=1e-6)


# ---------------------------------------------------------------------------
# gradient to params
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8)])
def test_fast_gradient_flows_to_R_G(k, b):
    layer = PoetLayer(k, b, seed=42)
    x = torch.randn(3, k * b)
    y = poet_x_forward_fast(layer, x)
    y.sum().backward()
    assert layer.R_G.params.grad is not None
    assert layer.R_G.params.grad.shape == layer.R_G.params.shape


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_fast_gradient_flows_to_P_G(k, b):
    layer = PoetLayer(k, b, seed=42)
    x = torch.randn(3, k * b)
    y = poet_x_forward_fast(layer, x)
    y.sum().backward()
    assert layer.P_G.params.grad is not None
    assert layer.P_G.params.grad.shape == layer.P_G.params.shape


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_mem_gradient_flows_to_R_G(k, b):
    layer = PoetLayer(k, b, seed=42)
    x = torch.randn(3, k * b)
    y = poet_x_forward_mem(layer, x)
    y.sum().backward()
    assert layer.R_G.params.grad is not None
    assert layer.R_G.params.grad.shape == layer.R_G.params.shape


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_mem_gradient_flows_to_P_G(k, b):
    layer = PoetLayer(k, b, seed=42)
    x = torch.randn(3, k * b)
    y = poet_x_forward_mem(layer, x)
    y.sum().backward()
    assert layer.P_G.params.grad is not None
    assert layer.P_G.params.grad.shape == layer.P_G.params.shape


# ---------------------------------------------------------------------------
# gradient to input x
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8)])
def test_fast_gradient_flows_to_x(k, b):
    layer = PoetLayer(k, b, seed=42)
    x = torch.randn(3, k * b, requires_grad=True)
    y = poet_x_forward_fast(layer, x)
    y.sum().backward()
    assert x.grad is not None
    assert not torch.allclose(x.grad, torch.zeros_like(x))


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_mem_gradient_flows_to_x(k, b):
    layer = PoetLayer(k, b, seed=42)
    x = torch.randn(3, k * b, requires_grad=True)
    y = poet_x_forward_mem(layer, x)
    y.sum().backward()
    assert x.grad is not None
    assert not torch.allclose(x.grad, torch.zeros_like(x))


# ---------------------------------------------------------------------------
# gradient equivalence: checkpointed grads == uncheckpointed grads
# ---------------------------------------------------------------------------

def _compare_grads(layer, forward_fn, k, b):
    """Run forward_fn and compare its param grads against layer.forward."""
    n = k * b
    x_data = torch.randn(3, n)

    # Checkpointed forward
    x1 = x_data.clone().requires_grad_(True)
    y1 = forward_fn(layer, x1)
    y1.sum().backward()
    grad_R = layer.R_G.params.grad.clone()
    grad_P = layer.P_G.params.grad.clone()
    grad_x = x1.grad.clone()

    # Uncheckpointed forward — same input data
    layer.zero_grad()
    x2 = x_data.clone().requires_grad_(True)
    y2 = layer(x2)
    y2.sum().backward()
    grad_R_ref = layer.R_G.params.grad.clone()
    grad_P_ref = layer.P_G.params.grad.clone()
    grad_x_ref = x2.grad.clone()

    assert torch.allclose(grad_R, grad_R_ref, atol=1e-6), \
        f"R_G grads differ: max diff={(grad_R - grad_R_ref).abs().max()}"
    assert torch.allclose(grad_P, grad_P_ref, atol=1e-6), \
        f"P_G grads differ: max diff={(grad_P - grad_P_ref).abs().max()}"
    assert torch.allclose(grad_x, grad_x_ref, atol=1e-6), \
        f"x grads differ: max diff={(grad_x - grad_x_ref).abs().max()}"


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_fast_grads_match_uncheckpointed(k, b):
    layer = PoetLayer(k, b, seed=42)
    _compare_grads(layer, poet_x_forward_fast, k, b)


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_mem_grads_match_uncheckpointed(k, b):
    layer = PoetLayer(k, b, seed=42)
    _compare_grads(layer, poet_x_forward_mem, k, b)


# ---------------------------------------------------------------------------
# gradcheck (double precision)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(2, 4)])
def test_gradcheck_fast(k, b):
    layer = PoetLayer(k, b, seed=42).double()
    x = torch.randn(1, k * b, dtype=torch.float64, requires_grad=True)

    def fn(inp):
        return poet_x_forward_fast(layer, inp)

    torch.autograd.gradcheck(fn, x)


@pytest.mark.parametrize("k,b", [(2, 4)])
def test_gradcheck_mem(k, b):
    layer = PoetLayer(k, b, seed=42).double()
    x = torch.randn(1, k * b, dtype=torch.float64, requires_grad=True)

    def fn(inp):
        return poet_x_forward_mem(layer, inp)

    torch.autograd.gradcheck(fn, x)


# ---------------------------------------------------------------------------
# batched / 3D input
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8)])
def test_fast_2d_input(k, b):
    layer = PoetLayer(k, b, seed=42)
    x = torch.randn(5, k * b)
    out = poet_x_forward_fast(layer, x)
    assert out.shape == x.shape


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_mem_2d_input(k, b):
    layer = PoetLayer(k, b, seed=42)
    x = torch.randn(5, k * b)
    out = poet_x_forward_mem(layer, x)
    assert out.shape == x.shape


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_fast_3d_input(k, b):
    layer = PoetLayer(k, b, seed=42)
    x = torch.randn(2, 5, k * b)
    out = poet_x_forward_fast(layer, x)
    assert out.shape == x.shape


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_mem_3d_input(k, b):
    layer = PoetLayer(k, b, seed=42)
    x = torch.randn(2, 5, k * b)
    out = poet_x_forward_mem(layer, x)
    assert out.shape == x.shape


# ---------------------------------------------------------------------------
# peak memory (CUDA only)
# ---------------------------------------------------------------------------

def _measure_peak(fn, *args) -> int:
    """Peak allocated memory in bytes during fn(*args)."""
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    y = fn(*args)
    peak = torch.cuda.max_memory_allocated()
    del y
    return peak


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("k,b", [(8, 64)])
def test_fast_uses_less_memory_than_uncheckpointed(k, b):
    layer = PoetLayer(k, b, seed=42).cuda()
    n = k * b
    x = torch.randn(32, n, device="cuda")

    peak_base = _measure_peak(layer, x)
    layer.zero_grad()

    peak_fast = _measure_peak(poet_x_forward_fast, layer, x)
    assert peak_fast < peak_base, \
        f"fast peak={peak_fast // 1024}K >= base peak={peak_base // 1024}K"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("k,b", [(8, 64)])
def test_mem_uses_less_memory_than_uncheckpointed(k, b):
    layer = PoetLayer(k, b, seed=42).cuda()
    n = k * b
    x = torch.randn(32, n, device="cuda")

    peak_base = _measure_peak(layer, x)
    layer.zero_grad()

    peak_mem = _measure_peak(poet_x_forward_mem, layer, x)
    assert peak_mem < peak_base, \
        f"mem peak={peak_mem // 1024}K >= base peak={peak_base // 1024}K"
