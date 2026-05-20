import torch
import pytest
from dhj_poet_x import cnp_forward, cnp_exact, CNP, SkewSymmetricMatrix


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _make_Q(b: int, seed: int = 42) -> torch.Tensor:
    torch.manual_seed(seed)
    return SkewSymmetricMatrix(b)()


def _ortho_error(G: torch.Tensor) -> torch.Tensor:
    """Frobenius norm of GᵀG - I."""
    b = G.shape[-1]
    I = torch.eye(b, device=G.device, dtype=G.dtype)
    return (G.T @ G - I).norm()


# ---------------------------------------------------------------------------
# cnp_forward
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("b", [4, 8, 64, 256])
def test_cnp_forward_shape(b):
    Q = _make_Q(b)
    G = cnp_forward(Q)
    assert G.shape == (b, b)
    assert G.dtype == Q.dtype


@pytest.mark.parametrize("b,atol", [
    (4, 1e-6),     # ||Q|| tiny, Q⁴ negligible
    (8, 5e-5),     # ||Q⁴||_F ~ 2e-5
    (64, 5e-3),    # ||Q⁴||_F ~ 2e-3
    (256, 0.15),   # ||Q⁴||_F ~ 0.08, Frobenius norm grows with √N
])
def test_cnp_forward_approx_orthogonal(b, atol):
    Q = _make_Q(b)
    G = cnp_forward(Q)
    err = _ortho_error(G)
    assert err < atol, f"ortho error {err:.2e} >= {atol}"


@pytest.mark.parametrize("b", [4, 64])
def test_cnp_forward_determinism(b):
    Q1 = _make_Q(b)
    Q2 = _make_Q(b)
    assert torch.equal(cnp_forward(Q1), cnp_forward(Q2))


@pytest.mark.parametrize("b", [4, 8])
def test_cnp_forward_gradcheck(b):
    """gradcheck is O(b⁴) — only test small block sizes."""
    Q = _make_Q(b).double().requires_grad_(True)
    torch.autograd.gradcheck(cnp_forward, Q)


# ---------------------------------------------------------------------------
# cnp_exact
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("b", [4, 8, 64, 256])
def test_cnp_exact_shape(b):
    Q = _make_Q(b)
    G = cnp_exact(Q)
    assert G.shape == (b, b)


@pytest.mark.parametrize("b", [4, 8, 64, 256])
def test_cnp_exact_strictly_orthogonal(b):
    Q = _make_Q(b)
    G = cnp_exact(Q)
    err = _ortho_error(G)
    assert err < 1e-4, f"exact ortho error {err:.2e} >= 1e-4"


# ---------------------------------------------------------------------------
# series vs exact agreement
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("b,atol", [
    (4, 1e-4),
    (8, 1e-4),
    (64, 1e-3),
    (256, 0.02),    # truncation error ≈ ||Q⁵||_F
])
def test_series_vs_exact(b, atol):
    Q = _make_Q(b)
    G_series = cnp_forward(Q)
    G_exact = cnp_exact(Q)
    max_diff = (G_series - G_exact).abs().max()
    assert max_diff < atol, f"series vs exact max diff {max_diff:.2e} >= {atol}"


# ---------------------------------------------------------------------------
# CNP module
# ---------------------------------------------------------------------------

def test_cnp_module_wraps_skew():
    cnp = CNP(8)
    assert isinstance(cnp.skew, SkewSymmetricMatrix)
    assert cnp.block_size == 8
    G = cnp()
    assert G.shape == (8, 8)


@pytest.mark.parametrize("b", [4, 64])
def test_cnp_module_gradient_flows(b):
    cnp = CNP(b)
    G = cnp()
    loss = G.sum()
    loss.backward()
    assert cnp.skew.params.grad is not None
    assert cnp.skew.params.grad.shape == cnp.skew.params.shape


def test_cnp_exact_no_grad():
    cnp = CNP(8)
    G = cnp.forward_exact()
    assert G.shape == (8, 8)
    # forward_exact uses @torch.no_grad, so params should have no .grad
    assert cnp.skew.params.grad is None
