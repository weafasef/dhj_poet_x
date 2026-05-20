import torch
import torch.nn as nn

from .skew_symmetric import SkewSymmetricMatrix
from .cnp import cnp_forward, cnp_exact


class BlockDiagOrthogonal(nn.Module):
    """Block-diagonal orthogonal matrix G = diag(G₁, G₂, ..., G_k).

    Each G_i is a b×b orthogonal block produced by CNP from a
    skew-symmetric Q_i. All k blocks' params are stored as a single
    batched tensor and processed in parallel via bmm.

    Uses reshape + einsum for block-diagonal matmul — the full n×n
    matrix is never materialized (the paper's 批并行块对角矩阵乘法).
    """

    def __init__(self, num_blocks: int, block_size: int, seed: int | None = None):
        super().__init__()
        assert num_blocks >= 1
        assert block_size >= 2
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.total_size = num_blocks * block_size

        num_triu = block_size * (block_size - 1) // 2
        if seed is not None:
            g = torch.Generator()
            g.manual_seed(seed)
            self.params = nn.Parameter(
                torch.randn(num_blocks, num_triu, generator=g) * 0.01
            )
        else:
            self.params = nn.Parameter(torch.randn(num_blocks, num_triu) * 0.01)

        triu = torch.triu_indices(block_size, block_size, offset=1)
        self.register_buffer("row_idx", triu[0])
        self.register_buffer("col_idx", triu[1])

    def forward(self) -> torch.Tensor:
        """Return batched orthogonal blocks G of shape (k, b, b)."""
        Q = SkewSymmetricMatrix.build(
            self.params, self.row_idx, self.col_idx, self.block_size
        )
        return cnp_forward(Q)

    def resample(self, seed: int | None = None) -> None:
        """Re-initialize block params randomly (for outer loop reinit)."""
        if seed is not None:
            g = torch.Generator(device=self.params.device)
            g.manual_seed(seed)
            new = torch.randn(
                self.num_blocks,
                self.block_size * (self.block_size - 1) // 2,
                generator=g,
                device=self.params.device,
                dtype=self.params.dtype,
            ) * 0.01
        else:
            new = torch.randn_like(self.params) * 0.01
        self.params.data.copy_(new)

    def apply_to_vector(self, x: torch.Tensor) -> torch.Tensor:
        """G @ x: block-diagonal matmul via reshape + einsum.

        x shape: (..., n), result shape: (..., n).
        """
        *batch_dims, n = x.shape
        assert n == self.total_size
        x_r = x.reshape(*batch_dims, self.num_blocks, self.block_size)
        blocks = self()
        result = torch.einsum("...kb,kcb->...kc", x_r, blocks)
        return result.reshape(*batch_dims, n)

    def apply_transpose_to_vector(self, x: torch.Tensor) -> torch.Tensor:
        """Gᵀ @ x: transpose block-diagonal matmul via reshape + einsum.

        x shape: (..., n), result shape: (..., n).
        This is the primary method for the input-centric forward pass.
        """
        *batch_dims, n = x.shape
        assert n == self.total_size
        x_r = x.reshape(*batch_dims, self.num_blocks, self.block_size)
        blocks = self()
        result = torch.einsum("...kb,kbc->...kc", x_r, blocks)
        return result.reshape(*batch_dims, n)

    @torch.no_grad()
    def to_dense(self) -> torch.Tensor:
        """Return full n×n block-diagonal matrix (for testing only)."""
        blocks = self()
        return torch.block_diag(*torch.unbind(blocks, dim=0))

    @torch.no_grad()
    def forward_exact(self) -> torch.Tensor:
        """Batched exact Cayley orthogonal blocks (validation only)."""
        Q = SkewSymmetricMatrix.build(
            self.params, self.row_idx, self.col_idx, self.block_size
        )
        return cnp_exact(Q)

    def extra_repr(self) -> str:
        return (
            f"num_blocks={self.num_blocks}, block_size={self.block_size}, "
            f"total_size={self.total_size}"
        )
