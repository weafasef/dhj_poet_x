import torch
import pytest
from dhj_poet_x import PoetLayer


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _dense_r(layer: PoetLayer) -> torch.Tensor:
    """Build dense R = Psi_Rᵀ · G_R · Psi_R for validation."""
    G = layer.R_G.to_dense()
    return layer.R_psi.conjugate_inverse(G)


def _dense_p(layer: PoetLayer) -> torch.Tensor:
    """Build dense P = Psi_Pᵀ · G_P · Psi_P for validation."""
    G = layer.P_G.to_dense()
    return layer.P_psi.conjugate_inverse(G)


# ---------------------------------------------------------------------------
# forward shape
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8), (8, 64)])
def test_forward_shape_1d(k, b):
    layer = PoetLayer(k, b)
    n = k * b
    x = torch.randn(n)
    assert layer(x).shape == (n,)


@pytest.mark.parametrize("k,b", [(4, 8), (8, 64)])
def test_forward_shape_2d(k, b):
    layer = PoetLayer(k, b)
    n = k * b
    x = torch.randn(3, n)
    assert layer(x).shape == (3, n)


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_forward_shape_3d(k, b):
    layer = PoetLayer(k, b)
    n = k * b
    x = torch.randn(2, 5, n)
    assert layer(x).shape == (2, 5, n)


# ---------------------------------------------------------------------------
# W0 buffer
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8)])
def test_w0_shape(k, b):
    layer = PoetLayer(k, b)
    n = k * b
    assert layer.W0.shape == (n, n)


def test_w0_not_parameter():
    layer = PoetLayer(4, 8)
    params = set(id(p) for p in layer.parameters())
    assert id(layer.W0) not in params


# ---------------------------------------------------------------------------
# merge_weights shape
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8), (8, 64)])
def test_merge_weights_shape(k, b):
    layer = PoetLayer(k, b)
    n = k * b
    assert layer.merge_weights().shape == (n, n)


# ---------------------------------------------------------------------------
# Rᵀ @ x  vs  x @ R_dense  (intermediate: validates R-side decomposition)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b,atol", [(4, 8, 1e-5), (8, 16, 1e-4)])
def test_R_transpose_vs_dense(k, b, atol):
    layer = PoetLayer(k, b, seed=42)
    n = k * b
    R_dense = _dense_r(layer)
    x = torch.randn(3, n)

    actual = layer.R_psi.inverse(
        layer.R_G.apply_transpose_to_vector(layer.R_psi(x))
    )
    expected = x @ R_dense  # Rᵀ @ x = x @ R (since R is orthogonal ≈ Rᵀ = R⁻¹)
    assert torch.allclose(actual, expected, atol=atol)


# ---------------------------------------------------------------------------
# merge_weights correctness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8), (8, 16)])
def test_merge_weights_correctness(k, b):
    layer = PoetLayer(k, b, seed=42)
    W = layer.merge_weights()
    expected = _dense_r(layer) @ layer.W0 @ _dense_p(layer)
    assert torch.allclose(W, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# forward vs merge_weights
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b,atol", [
    (4, 8, 1e-5),
    (8, 64, 1e-2),
])
def test_forward_vs_merge_weights(k, b, atol):
    layer = PoetLayer(k, b, seed=42)
    n = k * b
    x = torch.randn(3, n)
    fwd = layer(x)
    expected = x @ layer.merge_weights()
    assert torch.allclose(fwd, expected, atol=atol)


# ---------------------------------------------------------------------------
# gradient
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8)])
def test_gradient_flows_to_R_G(k, b):
    layer = PoetLayer(k, b, seed=42)
    x = torch.randn(k * b)
    y = layer(x)
    y.sum().backward()
    assert layer.R_G.params.grad is not None
    assert layer.R_G.params.grad.shape == layer.R_G.params.shape


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_gradient_flows_to_P_G(k, b):
    layer = PoetLayer(k, b, seed=42)
    x = torch.randn(k * b)
    y = layer(x)
    y.sum().backward()
    assert layer.P_G.params.grad is not None
    assert layer.P_G.params.grad.shape == layer.P_G.params.shape


# ---------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8), (8, 16)])
def test_same_seed_deterministic(k, b):
    n = k * b
    layer1 = PoetLayer(k, b, seed=42)
    layer2 = PoetLayer(k, b, seed=42)

    x = torch.randn(3, n)
    assert torch.equal(layer1(x), layer2(x))
    assert torch.equal(layer1.merge_weights(), layer2.merge_weights())


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_different_seeds_differ(k, b):
    n = k * b
    layer1 = PoetLayer(k, b, seed=1)
    layer2 = PoetLayer(k, b, seed=2)

    x = torch.randn(3, n)
    assert not torch.equal(layer1(x), layer2(x))


# ---------------------------------------------------------------------------
# resample_R / resample_P
# ---------------------------------------------------------------------------

def test_resample_R_changes_output():
    layer = PoetLayer(8, 64, seed=42)
    x = torch.randn(8 * 64)
    out_before = layer(x).clone()
    layer.resample_R(seed=99)
    out_after = layer(x)
    assert not torch.equal(out_before, out_after)


def test_resample_P_changes_output():
    layer = PoetLayer(8, 64, seed=42)
    x = torch.randn(8 * 64)
    out_before = layer(x).clone()
    layer.resample_P(seed=99)
    out_after = layer(x)
    assert not torch.equal(out_before, out_after)


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_resample_preserves_W0(k, b):
    layer = PoetLayer(k, b, seed=42)
    w0_before = layer.W0.clone()
    layer.resample_R(seed=99)
    layer.resample_P(seed=99)
    assert torch.equal(layer.W0, w0_before)


# ---------------------------------------------------------------------------
# resample + merge_weights interaction (outer loop sanity)
# ---------------------------------------------------------------------------

def test_resample_merge_outer_loop():
    """merge before → resample → merge after → differ."""
    layer = PoetLayer(4, 8, seed=42)
    W_before = layer.merge_weights().clone()
    layer.resample_R(seed=99)
    layer.resample_P(seed=99)
    W_after = layer.merge_weights()
    assert not torch.equal(W_before, W_after)


# ---------------------------------------------------------------------------
# resample determinism
# ---------------------------------------------------------------------------

def test_resample_R_with_seed_deterministic():
    layer1 = PoetLayer(4, 8, seed=42)
    layer2 = PoetLayer(4, 8, seed=42)
    layer1.resample_R(seed=77)
    layer2.resample_R(seed=77)
    x = torch.randn(3, 32)
    assert torch.equal(layer1(x), layer2(x))


def test_resample_P_with_seed_deterministic():
    layer1 = PoetLayer(4, 8, seed=42)
    layer2 = PoetLayer(4, 8, seed=42)
    layer1.resample_P(seed=77)
    layer2.resample_P(seed=77)
    x = torch.randn(3, 32)
    assert torch.equal(layer1(x), layer2(x))


# ---------------------------------------------------------------------------
# 3D input
# ---------------------------------------------------------------------------

def test_forward_3d_input():
    layer = PoetLayer(4, 8, seed=42)
    x = torch.randn(2, 5, 32)
    fwd = layer(x)
    expected = x @ layer.merge_weights()
    assert torch.allclose(fwd, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# large b=256
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b,atol", [(4, 256, 5e-2)])
def test_large_block_forward_vs_merge(k, b, atol):
    layer = PoetLayer(k, b, seed=42)
    n = k * b
    x = torch.randn(2, n)
    fwd = layer(x)
    expected = x @ layer.merge_weights()
    assert torch.allclose(fwd, expected, atol=atol)


# ---------------------------------------------------------------------------
# extra_repr
# ---------------------------------------------------------------------------

def test_extra_repr():
    layer = PoetLayer(8, 64)
    r = layer.extra_repr()
    assert "n=512" in r
    assert "k=8" in r
    assert "b=64" in r
