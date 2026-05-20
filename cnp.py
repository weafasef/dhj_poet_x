import torch
import torch.nn as nn

from .skew_symmetric import SkewSymmetricMatrix


def cnp_forward(Q: torch.Tensor) -> torch.Tensor:
    """Compute G = I + 2Q + 2Q² + 2Q³ + Q⁴ (4th-order Neumann series).

    Equivalent refactored form (fewer matmuls, for Triton kernel fusion):
        G = 2*(Q + Q² + Q²@Q) + Q²@Q² + I

    Orthogonality: GᵀG = I - 2Q⁴ + Q⁸ (all lower-order terms cancel).
    The residual ‖GᵀG - I‖_F ≈ 2‖Q⁴‖_F grows with block_size b, so large
    blocks have larger absolute Frobenius error even when per-element error
    is small.
    """
    Q2 = Q @ Q
    Q3 = Q2 @ Q
    Q4 = Q2 @ Q2
    b = Q.shape[-1]
    I = torch.eye(b, device=Q.device, dtype=Q.dtype)
    return I + 2 * Q + 2 * Q2 + 2 * Q3 + Q4


def cnp_exact(Q: torch.Tensor) -> torch.Tensor:
    """Exact orthogonal G = (I+Q)(I-Q)⁻¹ via linalg.solve.

    This is the closed-form of which cnp_forward() is the 4th-order
    Neumann series truncation. Both (I-Q) and (I+Q) are invertible:
    Q skew-symmetric → eigenvalues are pure imaginary iaᵢ → both
    I±Q have eigenvalues 1±iaᵢ ≠ 0.

    For validation only — not used in training (solve has high memory cost).
    """
    b = Q.shape[-1]
    I = torch.eye(b, device=Q.device, dtype=Q.dtype)
    return (I + Q) @ torch.linalg.solve(I - Q, I)


class CNP(nn.Module):
    """Cayley-Neumann Parameterization: maps skew-symmetric Q → orthogonal G.

    Wraps a SkewSymmetricMatrix and applies the 4th-order Neumann series
    on forward(). Also provides an exact Cayley solve for validation.
    """

    def __init__(self, block_size: int):
        super().__init__()
        self.skew = SkewSymmetricMatrix(block_size)

    @property
    def block_size(self) -> int:
        return self.skew.block_size

    def forward(self) -> torch.Tensor:
        """Return G ≈ I + 2Q + 2Q² + 2Q³ + Q⁴ (Neumann series, differentiable)."""
        Q = self.skew()
        return cnp_forward(Q)

    @torch.no_grad()
    def forward_exact(self) -> torch.Tensor:
        """Return exact Cayley orthogonal G. Validation only, no gradients."""
        Q = self.skew()
        return cnp_exact(Q)
