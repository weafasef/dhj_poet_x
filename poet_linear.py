import torch
import torch.nn as nn

from .poet_layer import PoetLayer
from .checkpoint import poet_x_forward_fast, poet_x_forward_mem


class PoetLinear(nn.Module):
    """POET-X Linear layer (nn.Linear replacement for square weight matrices).

    W = R·W₀·P where R = Ψ_Rᵀ·G_R·Ψ_R, P = Ψ_Pᵀ·G_P·Ψ_P, and W₀ is a
    fixed random matrix.  The forward pass uses the input-centric form:
    y = Pᵀ·W₀ᵀ·Rᵀ·x + bias, computed matrix-free via indexing + einsum.

    Requires ``in_features == out_features == num_blocks * block_size``.
    For dimension-changing layers, compose with regular ``nn.Linear``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_blocks: int,
        block_size: int,
        bias: bool = True,
        seed: int | None = None,
        checkpoint: str | None = None,
    ):
        super().__init__()
        n = num_blocks * block_size
        if in_features != n or out_features != n:
            raise ValueError(
                f"PoetLinear requires in_features == out_features == "
                f"num_blocks * block_size ({n}), "
                f"got in_features={in_features}, out_features={out_features}"
            )
        if checkpoint not in (None, "fast", "mem"):
            raise ValueError(
                f"checkpoint must be None, 'fast', or 'mem', got {checkpoint!r}"
            )

        self.in_features = in_features
        self.out_features = out_features
        self.checkpoint = checkpoint

        self.layer = PoetLayer(num_blocks, block_size, seed=seed)

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """y = Pᵀ·W₀ᵀ·Rᵀ·x + bias,  x: (..., in_features) → (..., out_features)."""
        if self.checkpoint == "fast":
            y = poet_x_forward_fast(self.layer, x)
        elif self.checkpoint == "mem":
            y = poet_x_forward_mem(self.layer, x)
        else:
            y = self.layer(x)

        if self.bias is not None:
            y = y + self.bias
        return y

    def merge_weights(self) -> torch.Tensor:
        """Return dense weight matrix W = R·W₀·P of shape (out_features, in_features)."""
        return self.layer.merge_weights()

    @property
    def is_quantized(self) -> bool:
        """True if underlying layer's W0 has been quantized to int8."""
        return self.layer.is_quantized

    def quantize_w0(self) -> None:
        """Quantize W0 to int8 (delegates to layer)."""
        self.layer.quantize_w0()

    def resample_R(self, seed: int | None = None) -> None:
        """Re-randomize Ψ_R and G_R for outer-loop reinit."""
        self.layer.resample_R(seed)

    def resample_P(self, seed: int | None = None) -> None:
        """Re-randomize Ψ_P and G_P for outer-loop reinit."""
        self.layer.resample_P(seed)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, checkpoint={self.checkpoint!r}"
        )
