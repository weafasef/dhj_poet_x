import torch
import pytest
from dhj_poet_x import SkewSymmetricMatrix


@pytest.mark.parametrize("b", [4, 8, 64, 512])
def test_shape(b):
    mod = SkewSymmetricMatrix(b)
    num_params = b * (b - 1) // 2
    assert mod._params.shape == (num_params,)
    Q = mod()
    assert Q.shape == (b, b)
    assert Q.dtype == torch.float32


@pytest.mark.parametrize("b", [4, 8, 64, 512])
def test_skew_symmetry(b):
    mod = SkewSymmetricMatrix(b)
    Q = mod()
    assert torch.allclose(Q, -Q.T, atol=1e-6)


@pytest.mark.parametrize("b", [4, 8, 64, 512])
def test_zero_diagonal(b):
    mod = SkewSymmetricMatrix(b)
    Q = mod()
    assert torch.allclose(Q.diag(), torch.zeros(b), atol=1e-6)


@pytest.mark.parametrize("b", [4, 8, 64])
def test_gradcheck(b):
    # Validates correctness of the scatter+subtract math, not the module itself.
    # If mod.forward() is changed, this function must be updated to match.
    mod = SkewSymmetricMatrix(b).double()

    def make_Q(p):
        b_val = mod.block_size
        Q = torch.zeros(b_val, b_val, device=p.device, dtype=p.dtype)
        Q[mod.row_idx, mod.col_idx] = p
        Q = Q - Q.T
        return Q

    torch.autograd.gradcheck(make_Q, mod._params.double().clone().requires_grad_(True))


@pytest.mark.parametrize("b", [4, 8, 64])
def test_gradient_flows(b):
    """Verify params.grad is non-null and correctly shaped after backward."""
    mod = SkewSymmetricMatrix(b)
    Q = mod()
    loss = Q.sum()
    loss.backward()
    assert mod._params.grad is not None
    assert mod._params.grad.shape == mod._params.shape


@pytest.mark.parametrize("b", [4, 8, 64, 512])
def test_determinism(b):
    torch.manual_seed(42)
    mod1 = SkewSymmetricMatrix(b)
    Q1 = mod1()

    torch.manual_seed(42)
    mod2 = SkewSymmetricMatrix(b)
    Q2 = mod2()

    assert torch.equal(Q1, Q2)


@pytest.mark.parametrize("b", [4, 8, 64, 512])
def test_buffers_move_with_module(b):
    mod = SkewSymmetricMatrix(b)
    if torch.cuda.is_available():
        mod = mod.to("cuda")
        assert mod.row_idx.device.type == "cuda"
        assert mod.col_idx.device.type == "cuda"


@pytest.mark.parametrize("b", [4, 8, 64, 512])
def test_params_property(b):
    mod = SkewSymmetricMatrix(b)
    assert mod.params is mod._params
