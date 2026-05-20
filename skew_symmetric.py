import torch
import torch.nn as nn


class SkewSymmetricMatrix(nn.Module):
    """Stores b(b-1)/2 upper-triangular parameters and constructs a b×b
    skew-symmetric matrix Q (Q = -Qᵀ, diag(Q) = 0).

    The raw params are accessible via the .params property so downstream
    modules (CNP) can operate on them directly without materializing the
    full Q in global memory.
    """

    def __init__(self, block_size: int):
        super().__init__()
        assert block_size >= 2, f"block_size must be >= 2, got {block_size}"

        self.block_size = block_size
        num_params = block_size * (block_size - 1) // 2

        self._params = nn.Parameter(torch.randn(num_params) * 0.01)

        triu = torch.triu_indices(block_size, block_size, offset=1)
        self.register_buffer("row_idx", triu[0])
        self.register_buffer("col_idx", triu[1])

    @property
    def params(self) -> nn.Parameter:
        """Direct access to upper-triangular raw parameters (1D tensor)."""
        return self._params

    def forward(self) -> torch.Tensor:
        """Return the full b×b skew-symmetric matrix Q."""
        return SkewSymmetricMatrix.build(
            self._params, self.row_idx, self.col_idx, self.block_size
        )

    @staticmethod
    def build(
        params: torch.Tensor,
        row_idx: torch.Tensor,
        col_idx: torch.Tensor,
        block_size: int,
    ) -> torch.Tensor:
        """Construct skew-symmetric Q from upper-triangular params.

        Args:
            params:  (..., num_triu) upper-triangular entries.
            row_idx: (num_triu,) row indices for the upper triangle.
            col_idx: (num_triu,) col indices for the upper triangle.
            block_size: b, the square matrix dimension.

        Returns:
            (..., b, b) skew-symmetric matrix Q.
        """
        *batch, _ = params.shape
        Q = torch.zeros(
            *batch, block_size, block_size,
            device=params.device, dtype=params.dtype,
        )
        Q[..., row_idx, col_idx] = params
        Q = Q - Q.transpose(-1, -2)  # Creates new tensor (not in-place). Do NOT change — breaks autograd.
        return Q
