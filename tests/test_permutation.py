import torch
import pytest
from dhj_poet_x import Permutation


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _dense_perm_mat(perm_idx: torch.Tensor) -> torch.Tensor:
    """Convert permutation indices to dense n×n matrix (for validation)."""
    n = perm_idx.shape[0]
    P = torch.zeros(n, n)
    for i, p in enumerate(perm_idx):
        P[i, p] = 1.0
    return P


# ---------------------------------------------------------------------------
# shape
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [64, 256, 1024, 4096])
def test_buffers_shape(n):
    p = Permutation(n)
    assert p.perm.shape == (n,)
    assert p.inv_perm.shape == (n,)


@pytest.mark.parametrize("n", [64, 256])
def test_forward_shape(n):
    p = Permutation(n)
    x = torch.randn(n)
    assert p(x).shape == x.shape

    x2d = torch.randn(4, n)
    assert p(x2d).shape == x2d.shape

    x3d = torch.randn(2, 3, n)
    assert p(x3d).shape == x3d.shape


# ---------------------------------------------------------------------------
# bijectivity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [64, 256, 1024])
def test_inverse_undoes_forward(n):
    p = Permutation(n)
    x = torch.randn(8, n)
    assert torch.equal(p.inverse(p(x)), x)


@pytest.mark.parametrize("n", [64, 256])
def test_forward_undoes_inverse(n):
    p = Permutation(n)
    x = torch.randn(8, n)
    assert torch.equal(p(p.inverse(x)), x)


# ---------------------------------------------------------------------------
# bijection implies permutation (each index appears exactly once)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [64, 256, 1024])
def test_perm_is_valid(n):
    p = Permutation(n)
    assert p.perm.unique().shape[0] == n
    assert p.inv_perm.unique().shape[0] == n


# ---------------------------------------------------------------------------
# gradient = ones (bijection → Jacobian is a permutation matrix)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [64, 256])
def test_gradient_is_ones(n):
    p = Permutation(n)
    x = torch.randn(n, requires_grad=True)
    y = p(x)
    y.sum().backward()
    assert x.grad is not None
    assert torch.allclose(x.grad, torch.ones_like(x))

    # Also for 2D
    x2d = torch.randn(4, n, requires_grad=True)
    x2d.grad = None
    y2d = p(x2d)
    y2d.sum().backward()
    assert x2d.grad is not None
    assert torch.allclose(x2d.grad, torch.ones_like(x2d))


# ---------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [64, 256])
def test_same_seed_deterministic(n):
    p1 = Permutation(n, seed=42)
    p2 = Permutation(n, seed=42)
    assert torch.equal(p1.perm, p2.perm)
    assert torch.equal(p1.inv_perm, p2.inv_perm)


def test_different_seeds_differ():
    n = 1024
    p1 = Permutation(n, seed=1)
    p2 = Permutation(n, seed=2)
    assert not torch.equal(p1.perm, p2.perm)


# ---------------------------------------------------------------------------
# resample
# ---------------------------------------------------------------------------

def test_resample_changes_perm():
    n = 1024
    torch.manual_seed(0)
    p = Permutation(n, seed=1)
    old_perm = p.perm.clone()
    p.resample(seed=2)
    assert not torch.equal(p.perm, old_perm)


def test_resample_keeps_inverse_valid():
    n = 256
    p = Permutation(n)
    p.resample()
    x = torch.randn(8, n)
    assert torch.equal(p.inverse(p(x)), x)


# ---------------------------------------------------------------------------
# conjugate
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [8, 16])
def test_conjugate_vs_dense(n):
    """Validate conjugate() against dense matrix multiplication."""
    p = Permutation(n, seed=42)
    P = _dense_perm_mat(p.perm)
    W = torch.randn(n, n)

    result_index = p.conjugate(W)
    result_dense = P @ W @ P.T
    assert torch.allclose(result_index, result_dense, atol=1e-6)


def test_conjugate_rejects_3d():
    p = Permutation(8)
    with pytest.raises(AssertionError):
        p.conjugate(torch.randn(2, 8, 8))


# ---------------------------------------------------------------------------
# conjugate_inverse
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [8, 16])
def test_conjugate_inverse_is_inverse(n):
    p = Permutation(n, seed=42)
    W = torch.randn(n, n)
    assert torch.allclose(p.conjugate_inverse(p.conjugate(W)), W, atol=1e-6)
    assert torch.allclose(p.conjugate(p.conjugate_inverse(W)), W, atol=1e-6)


# ---------------------------------------------------------------------------
# compose
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [64, 256])
def test_compose_matches_sequential_apply(n):
    p1 = Permutation(n, seed=1)
    p2 = Permutation(n, seed=2)
    p_composed = p1.compose(p2)

    x = torch.randn(4, n)
    expected = p2(p1(x))
    actual = p_composed(x)
    assert torch.equal(actual, expected)


def test_compose_inverse_undoes():
    n = 64
    p1 = Permutation(n, seed=1)
    p2 = Permutation(n, seed=2)
    p_c = p1.compose(p2)

    x = torch.randn(8, n)
    assert torch.equal(p_c.inverse(p_c(x)), x)


# ---------------------------------------------------------------------------
# device
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("n", [64, 256])
def test_buffers_move_to_cuda(n):
    p = Permutation(n)
    p = p.to("cuda")
    assert p.perm.device.type == "cuda"
    assert p.inv_perm.device.type == "cuda"


# ---------------------------------------------------------------------------
# compose with different seeds
# ---------------------------------------------------------------------------

def test_compose_identity_twice():
    """p.compose(p_inv) where p_inv uses inv_perm as its forward perm."""
    n = 128
    p = Permutation(n, seed=42)
    # Build inverse permutation manually from inv_perm
    p_inv = Permutation.__new__(Permutation)
    torch.nn.Module.__init__(p_inv)
    p_inv.size = n
    p_inv.register_buffer("perm", p.inv_perm.clone())
    p_inv.register_buffer("inv_perm", p.perm.clone())

    p_comp = p.compose(p_inv)
    x = torch.randn(4, n)
    assert torch.equal(p_comp(x), x)
