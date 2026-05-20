import torch
import pytest
from dhj_poet_x import BlockDiagOrthogonal


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _ortho_error(G: torch.Tensor) -> torch.Tensor:
    """Frobenius norm of GᵀG - I (per-matrix). G: (k, b, b)."""
    k, b, _ = G.shape
    I = torch.eye(b, device=G.device, dtype=G.dtype)
    err = torch.bmm(G.transpose(-1, -2), G) - I
    return err.reshape(k, -1).norm(dim=-1)


# ---------------------------------------------------------------------------
# forward shape
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8), (8, 64), (64, 64)])
def test_forward_shape(k, b):
    bdo = BlockDiagOrthogonal(k, b)
    G = bdo()
    assert G.shape == (k, b, b)


@pytest.mark.parametrize("k,b", [(4, 8), (8, 64)])
def test_params_shape(k, b):
    bdo = BlockDiagOrthogonal(k, b)
    num_triu = b * (b - 1) // 2
    assert bdo.params.shape == (k, num_triu)


@pytest.mark.parametrize("k,b", [(4, 8), (8, 64)])
def test_to_dense_shape(k, b):
    bdo = BlockDiagOrthogonal(k, b)
    D = bdo.to_dense()
    assert D.shape == (k * b, k * b)


# ---------------------------------------------------------------------------
# apply_to_vector / apply_transpose_to_vector shape
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8), (8, 64)])
def test_apply_shapes(k, b):
    bdo = BlockDiagOrthogonal(k, b)
    n = k * b

    x1d = torch.randn(n)
    assert bdo.apply_to_vector(x1d).shape == (n,)
    assert bdo.apply_transpose_to_vector(x1d).shape == (n,)

    x2d = torch.randn(3, n)
    assert bdo.apply_to_vector(x2d).shape == (3, n)
    assert bdo.apply_transpose_to_vector(x2d).shape == (3, n)

    x3d = torch.randn(2, 5, n)
    assert bdo.apply_to_vector(x3d).shape == (2, 5, n)
    assert bdo.apply_transpose_to_vector(x3d).shape == (2, 5, n)


# ---------------------------------------------------------------------------
# apply_to_vector vs dense matmul
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8), (8, 16)])
def test_apply_to_vector_vs_dense(k, b):
    bdo = BlockDiagOrthogonal(k, b)
    n = k * b
    D = bdo.to_dense()  # (n, n)

    x = torch.randn(3, n)
    actual = bdo.apply_to_vector(x)
    expected = x @ D.T
    assert torch.allclose(actual, expected, atol=1e-6)


@pytest.mark.parametrize("k,b", [(4, 8), (8, 16)])
def test_apply_transpose_to_vector_vs_dense(k, b):
    bdo = BlockDiagOrthogonal(k, b)
    n = k * b
    D = bdo.to_dense()

    x = torch.randn(3, n)
    actual = bdo.apply_transpose_to_vector(x)
    expected = x @ D  # D is orthogonal, so Gᵀ@x = x@G = x@D (where D=G)
    assert torch.allclose(actual, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# approximate orthogonality of each block
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b,tol", [
    (4, 8, 5e-5),
    (8, 16, 2e-4),
    (8, 64, 5e-3),
])
def test_blocks_approx_orthogonal(k, b, tol):
    bdo = BlockDiagOrthogonal(k, b)
    G = bdo()
    err = _ortho_error(G)
    assert (err < tol).all(), f"ortho errors: {err}"


# ---------------------------------------------------------------------------
# GᵀG ≈ I  →  apply_transpose(apply(x)) ≈ x
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b,tol", [
    (4, 8, 1e-5),
    (8, 16, 1e-4),
    (8, 64, 1e-2),
])
def test_transpose_undoes_apply(k, b, tol):
    bdo = BlockDiagOrthogonal(k, b)
    x = torch.randn(3, k * b)
    result = bdo.apply_transpose_to_vector(bdo.apply_to_vector(x))
    assert torch.allclose(result, x, atol=tol)


# ---------------------------------------------------------------------------
# gradient
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8), (8, 16)])
def test_gradient_flows(k, b):
    bdo = BlockDiagOrthogonal(k, b)
    x = torch.randn(2, k * b)
    y = bdo.apply_transpose_to_vector(x)
    y.sum().backward()
    assert bdo.params.grad is not None


@pytest.mark.parametrize("k,b", [(2, 4)])
def test_gradcheck_apply_transpose(k, b):
    bdo = BlockDiagOrthogonal(k, b).double()
    x = torch.randn(1, k * b, dtype=torch.float64, requires_grad=True)

    def fn(inp):
        return bdo.apply_transpose_to_vector(inp)

    torch.autograd.gradcheck(fn, x)


# ---------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8)])
def test_determinism(k, b):
    torch.manual_seed(42)
    bdo1 = BlockDiagOrthogonal(k, b)
    G1 = bdo1()

    torch.manual_seed(42)
    bdo2 = BlockDiagOrthogonal(k, b)
    G2 = bdo2()

    assert torch.equal(G1, G2)


# ---------------------------------------------------------------------------
# forward_exact (validation)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8)])
def test_forward_exact_shape(k, b):
    bdo = BlockDiagOrthogonal(k, b)
    G = bdo.forward_exact()
    assert G.shape == (k, b, b)


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_forward_exact_strictly_orthogonal(k, b):
    bdo = BlockDiagOrthogonal(k, b)
    G = bdo.forward_exact()
    err = _ortho_error(G)
    assert (err < 1e-4).all()


# ---------------------------------------------------------------------------
# seed init
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8), (8, 16)])
def test_seed_init_deterministic(k, b):
    bdo1 = BlockDiagOrthogonal(k, b, seed=42)
    bdo2 = BlockDiagOrthogonal(k, b, seed=42)
    assert torch.equal(bdo1.params, bdo2.params)
    assert torch.equal(bdo1(), bdo2())


def test_seed_init_different_seeds_differ():
    bdo1 = BlockDiagOrthogonal(4, 8, seed=1)
    bdo2 = BlockDiagOrthogonal(4, 8, seed=2)
    assert not torch.equal(bdo1.params, bdo2.params)


# ---------------------------------------------------------------------------
# resample
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k,b", [(4, 8), (8, 16)])
def test_resample_changes_blocks(k, b):
    bdo = BlockDiagOrthogonal(k, b, seed=42)
    G_before = bdo().clone()
    bdo.resample(seed=99)
    G_after = bdo()
    assert not torch.equal(G_before, G_after)


@pytest.mark.parametrize("k,b", [(4, 8)])
def test_resample_with_seed_deterministic(k, b):
    bdo1 = BlockDiagOrthogonal(k, b, seed=42)
    bdo2 = BlockDiagOrthogonal(k, b, seed=42)
    bdo1.resample(seed=77)
    bdo2.resample(seed=77)
    assert torch.equal(bdo1.params, bdo2.params)
    assert torch.equal(bdo1(), bdo2())


def test_resample_without_seed_changes_params():
    bdo = BlockDiagOrthogonal(4, 8, seed=42)
    old_params = bdo.params.clone()
    bdo.resample()
    assert not torch.equal(bdo.params, old_params)


# ---------------------------------------------------------------------------
# extra_repr
# ---------------------------------------------------------------------------

def test_extra_repr():
    bdo = BlockDiagOrthogonal(8, 64)
    r = bdo.extra_repr()
    assert "num_blocks=8" in r
    assert "block_size=64" in r
    assert "total_size=512" in r
