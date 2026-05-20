import math
import torch
import torch.nn as nn

from .permutation import Permutation
from .block_diag import BlockDiagOrthogonal
from .quant import quantize_symmetric, dequantize


class PoetLayer(nn.Module):
    """POET-X Layer: W_RP = R·W₀·P with input-centric forward pass.

    R = Ψ_Rᵀ · G_R · Ψ_R     (permuted block-diag orthogonal)
    P = Ψ_Pᵀ · G_P · Ψ_P     (permuted block-diag orthogonal)
    W₀ = fixed random matrix

    Training forward:  z = Pᵀ · W₀ᵀ · Rᵀ · x   (matrix-free)
    Merge:  W = R · W₀ · P   (dense, for outer-loop evaluation)
    """

    def __init__(self, num_blocks: int, block_size: int, seed: int | None = None):
        super().__init__()
        self.num_blocks = num_blocks
        self.block_size = block_size
        n = num_blocks * block_size

        if seed is not None:
            seeds = [seed + i for i in range(5)]
        else:
            seeds = [None] * 5

        self.R_psi = Permutation(n, seed=seeds[0])
        self.R_G = BlockDiagOrthogonal(num_blocks, block_size, seed=seeds[1])
        self.P_psi = Permutation(n, seed=seeds[2])
        self.P_G = BlockDiagOrthogonal(num_blocks, block_size, seed=seeds[3])

        if seeds[4] is not None:
            g = torch.Generator()
            g.manual_seed(seeds[4])
            w0 = torch.randn(n, n, generator=g) * (1.0 / math.sqrt(n))
        else:
            w0 = torch.randn(n, n) * (1.0 / math.sqrt(n))
        self.register_buffer("W0", w0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """z = Pᵀ·W₀ᵀ·Rᵀ·x,  x: (..., n) → (..., n)."""
        # Rᵀ @ x  =  Ψ_Rᵀ · G_Rᵀ · Ψ_R @ x
        x = self.R_G.apply_transpose_to_vector(self.R_psi(x))
        x = self.R_psi.inverse(x)

        # W₀ᵀ @ (Rᵀ @ x)  =  (Rᵀ @ x) @ W₀
        x = x @ self.get_w0()

        # Pᵀ @ (W₀ᵀ @ (Rᵀ @ x))  =  Ψ_Pᵀ · G_Pᵀ · Ψ_P @ x
        x = self.P_G.apply_transpose_to_vector(self.P_psi(x))
        x = self.P_psi.inverse(x)

        return x

    def merge_weights(self) -> torch.Tensor:
        """Return W = R·W₀·P as dense (n,n) matrix.

        Materializes two dense n×n intermediates; for n=4096 this is
        ~64 MB each (float32). Used in the outer loop, not the training
        forward pass.
        """
        G_R_dense = self.R_G.to_dense()
        R_dense = self.R_psi.conjugate_inverse(G_R_dense)

        G_P_dense = self.P_G.to_dense()
        P_dense = self.P_psi.conjugate_inverse(G_P_dense)

        return R_dense @ self.get_w0() @ P_dense

    @property
    def is_quantized(self) -> bool:
        """True if W0 has been quantized to int8."""
        return hasattr(self, "W0_q")

    def quantize_w0(self) -> None:
        """Replace self.W0 with quantized int8 + scale buffers.

        Only INT8 is supported (aligned with POET-XQ). Raises RuntimeError
        if already quantized.

        .. note::
           After calling this, state_dict changes from ``{W0: ...}`` to
           ``{W0_q: ..., W0_scale: ...}``. A quantized checkpoint will
           not load into an unquantized model, and vice versa.
        """
        if self.is_quantized:
            raise RuntimeError("W0 is already quantized")
        w0_q, scale = quantize_symmetric(self.W0)
        self._buffers.pop("W0", None)
        self.register_buffer("W0_q", w0_q)
        self.register_buffer("W0_scale", scale)

    def get_w0(self) -> torch.Tensor:
        """Return W0, dequantizing on the fly if stored quantized."""
        if self.is_quantized:
            return dequantize(self.W0_q, self.W0_scale)
        return self.W0

    def resample_R(self, seed: int | None = None) -> None:
        """Re-randomize Ψ_R and G_R for outer-loop reinit.

        When seed is given, R_psi uses seed and R_G uses seed + n
        (n = num_blocks * block_size) to guarantee distinct seeds.
        """
        self.R_psi.resample(seed)
        g_seed = None if seed is None else seed + self.num_blocks * self.block_size
        self.R_G.resample(g_seed)

    def resample_P(self, seed: int | None = None) -> None:
        """Re-randomize Ψ_P and G_P for outer-loop reinit.

        When seed is given, P_psi uses seed and P_G uses seed + 2*n
        (n = num_blocks * block_size) to guarantee distinct seeds.
        """
        self.P_psi.resample(seed)
        g_seed = None if seed is None else seed + 2 * self.num_blocks * self.block_size
        self.P_G.resample(g_seed)

    def extra_repr(self) -> str:
        n = self.num_blocks * self.block_size
        return f"n={n}, k={self.num_blocks}, b={self.block_size}"
