import torch
import pytest
from dhj_poet_x import PoetLinear


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _grad_norm(params) -> float:
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    return total ** 0.5


# ---------------------------------------------------------------------------
# forward shape
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8), (8, 64)])
def test_forward_shape_2d(k, b):
    n = k * b
    layer = PoetLinear(n, n, k, b, bias=False, seed=42)
    x = torch.randn(3, n)
    assert layer(x).shape == (3, n)


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_forward_shape_3d(k, b):
    n = k * b
    layer = PoetLinear(n, n, k, b, bias=False, seed=42)
    x = torch.randn(2, 5, n)
    assert layer(x).shape == (2, 5, n)


# ---------------------------------------------------------------------------
# bias
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8)])
def test_forward_with_bias(k, b):
    n = k * b
    layer = PoetLinear(n, n, k, b, bias=True, seed=42)
    x = torch.randn(3, n)
    y = layer(x)

    layer_no_bias = PoetLinear(n, n, k, b, bias=False, seed=42)
    y_no_bias = layer_no_bias(x)

    assert torch.allclose(y, y_no_bias + layer.bias)


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_forward_without_bias(k, b):
    n = k * b
    layer = PoetLinear(n, n, k, b, bias=False, seed=42)
    x = torch.randn(3, n)
    y = layer(x)

    layer_no_bias = PoetLinear(n, n, k, b, bias=False, seed=42)
    assert torch.allclose(y, layer_no_bias(x))


# ---------------------------------------------------------------------------
# forward vs dense
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b,atol", [(4, 8, 1e-5), (8, 64, 1e-2)])
def test_forward_vs_dense(k, b, atol):
    n = k * b
    layer = PoetLinear(n, n, k, b, bias=True, seed=42)
    x = torch.randn(3, n)
    fwd = layer(x)

    W = layer.merge_weights()
    expected = x @ W + layer.bias
    assert torch.allclose(fwd, expected, atol=atol)


# ---------------------------------------------------------------------------
# checkpoint
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8)])
def test_checkpoint_fast_output(k, b):
    n = k * b
    x = torch.randn(3, n)
    layer_ckpt = PoetLinear(n, n, k, b, bias=True, seed=42, checkpoint="fast")
    layer_base = PoetLinear(n, n, k, b, bias=True, seed=42)
    y_ckpt = layer_ckpt(x)
    y_base = layer_base(x)
    assert torch.allclose(y_ckpt, y_base, atol=1e-6)


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_checkpoint_mem_output(k, b):
    n = k * b
    x = torch.randn(3, n)
    layer_ckpt = PoetLinear(n, n, k, b, bias=True, seed=42, checkpoint="mem")
    layer_base = PoetLinear(n, n, k, b, bias=True, seed=42)
    y_ckpt = layer_ckpt(x)
    y_base = layer_base(x)
    assert torch.allclose(y_ckpt, y_base, atol=1e-6)


# ---------------------------------------------------------------------------
# gradient
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8)])
def test_gradient_to_bias(k, b):
    n = k * b
    layer = PoetLinear(n, n, k, b, bias=True, seed=42)
    x = torch.randn(3, n)
    y = layer(x)
    y.sum().backward()
    assert layer.bias.grad is not None
    assert layer.bias.grad.shape == layer.bias.shape


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_gradient_to_R_G(k, b):
    n = k * b
    layer = PoetLinear(n, n, k, b, seed=42)
    x = torch.randn(3, n)
    y = layer(x)
    y.sum().backward()
    assert layer.layer.R_G.params.grad is not None


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_gradient_to_P_G(k, b):
    n = k * b
    layer = PoetLinear(n, n, k, b, seed=42)
    x = torch.randn(3, n)
    y = layer(x)
    y.sum().backward()
    assert layer.layer.P_G.params.grad is not None


# ---------------------------------------------------------------------------
# gradient equivalence: checkpointed vs uncheckpointed
# ---------------------------------------------------------------------------

def _compare_grads(checkpoint_mode, k, b):
    n = k * b
    x_data = torch.randn(3, n)

    # Checkpointed
    layer1 = PoetLinear(n, n, k, b, bias=True, seed=42, checkpoint=checkpoint_mode)
    x1 = x_data.clone().requires_grad_(True)
    y1 = layer1(x1)
    y1.sum().backward()
    grad_R = layer1.layer.R_G.params.grad.clone()
    grad_P = layer1.layer.P_G.params.grad.clone()
    grad_bias = layer1.bias.grad.clone()
    grad_x = x1.grad.clone()

    # Uncheckpointed
    layer2 = PoetLinear(n, n, k, b, bias=True, seed=42, checkpoint=None)
    x2 = x_data.clone().requires_grad_(True)
    y2 = layer2(x2)
    y2.sum().backward()
    grad_R_ref = layer2.layer.R_G.params.grad.clone()
    grad_P_ref = layer2.layer.P_G.params.grad.clone()
    grad_bias_ref = layer2.bias.grad.clone()
    grad_x_ref = x2.grad.clone()

    assert torch.allclose(grad_R, grad_R_ref, atol=1e-6)
    assert torch.allclose(grad_P, grad_P_ref, atol=1e-6)
    assert torch.allclose(grad_bias, grad_bias_ref, atol=1e-6)
    assert torch.allclose(grad_x, grad_x_ref, atol=1e-6)


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_checkpoint_fast_grads_match(k, b):
    _compare_grads("fast", k, b)


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_checkpoint_mem_grads_match(k, b):
    _compare_grads("mem", k, b)


# ---------------------------------------------------------------------------
# merge_weights
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8)])
def test_merge_weights_shape(k, b):
    n = k * b
    layer = PoetLinear(n, n, k, b, seed=42)
    W = layer.merge_weights()
    assert W.shape == (n, n)


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_merge_weights_matches_layer(k, b):
    n = k * b
    layer = PoetLinear(n, n, k, b, seed=42)
    assert torch.equal(layer.merge_weights(), layer.layer.merge_weights())


# ---------------------------------------------------------------------------
# resample
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8)])
def test_resample_R_changes_output(k, b):
    n = k * b
    layer = PoetLinear(n, n, k, b, seed=42)
    x = torch.randn(3, n)
    before = layer(x).clone()
    layer.resample_R(seed=99)
    after = layer(x)
    assert not torch.equal(before, after)


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_resample_P_changes_output(k, b):
    n = k * b
    layer = PoetLinear(n, n, k, b, seed=42)
    x = torch.randn(3, n)
    before = layer(x).clone()
    layer.resample_P(seed=99)
    after = layer(x)
    assert not torch.equal(before, after)


# ---------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8)])
def test_same_seed_deterministic(k, b):
    n = k * b
    layer1 = PoetLinear(n, n, k, b, bias=True, seed=42)
    layer2 = PoetLinear(n, n, k, b, bias=True, seed=42)
    x = torch.randn(3, n)
    assert torch.equal(layer1(x), layer2(x))
    assert torch.equal(layer1.bias, layer2.bias)


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_different_seeds_differ(k, b):
    n = k * b
    layer1 = PoetLinear(n, n, k, b, seed=1)
    layer2 = PoetLinear(n, n, k, b, seed=2)
    x = torch.randn(3, n)
    assert not torch.equal(layer1(x), layer2(x))


# ---------------------------------------------------------------------------
# extra_repr
# ---------------------------------------------------------------------------

def test_extra_repr():
    layer = PoetLinear(32, 32, 4, 8, bias=True, seed=42, checkpoint="fast")
    r = layer.extra_repr()
    assert "in_features=32" in r
    assert "out_features=32" in r
    assert "bias=True" in r
    assert "checkpoint='fast'" in r


# ---------------------------------------------------------------------------
# input validation
# ---------------------------------------------------------------------------

def test_unequal_in_out_raises():
    with pytest.raises(ValueError, match="in_features == out_features"):
        PoetLinear(32, 64, 4, 8)


def test_wrong_n_raises():
    with pytest.raises(ValueError, match="in_features == out_features"):
        PoetLinear(32, 32, 4, 16)


def test_invalid_checkpoint_raises():
    with pytest.raises(ValueError, match="checkpoint must be"):
        PoetLinear(32, 32, 4, 8, checkpoint="invalid")
