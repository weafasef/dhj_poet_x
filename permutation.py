import torch
import torch.nn as nn


class Permutation(nn.Module):
    """Random permutation Ψ stored as index vectors (not dense matrices).

    Convention: perm[i] = source index that maps to destination i,
    so Ψ @ v = v[..., perm] (gather by perm).

    The inverse inv_perm satisfies inv_perm[perm[i]] = i.
    Ψᵀ @ v = v[..., inv_perm].
    """

    def __init__(self, size: int, seed: int | None = None):
        super().__init__()
        assert size >= 2, f"size must be >= 2, got {size}"
        self.size = size
        perm, inv_perm = self._generate(size, seed)
        self.register_buffer("perm", perm)
        self.register_buffer("inv_perm", inv_perm)

    @staticmethod
    def _generate(size: int, seed: int | None = None):
        g = torch.Generator()
        if seed is not None:
            g.manual_seed(seed)
        perm = torch.randperm(size, generator=g)
        inv_perm = torch.empty(size, dtype=torch.long)
        inv_perm[perm] = torch.arange(size)
        return perm, inv_perm

    def resample(self, seed: int | None = None) -> None:
        """Re-generate random permutation. Used in outer loop reinit."""
        perm, inv_perm = self._generate(self.size, seed)
        self.perm.copy_(perm)
        self.inv_perm.copy_(inv_perm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Ψ · x: forward-permute the last dimension."""
        return x[..., self.perm]

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """Ψᵀ · x: inverse-permute the last dimension."""
        return x[..., self.inv_perm]

    def conjugate(self, W: torch.Tensor) -> torch.Tensor:
        """Ψ · W · Ψᵀ: forward conjugation on a 2D matrix.

        Index form: W[self.perm][:, self.perm].
        Used for weight merging in the outer loop.
        Only supports 2D tensors.
        """
        assert W.dim() == 2, f"conjugate only supports 2D, got {W.dim()}D"
        return W[self.perm][:, self.perm]

    def conjugate_inverse(self, W: torch.Tensor) -> torch.Tensor:
        """Ψᵀ · W · Ψ: inverse conjugation on a 2D matrix.

        Index form: W[self.inv_perm][:, self.inv_perm].
        Only supports 2D tensors.
        """
        assert W.dim() == 2, f"conjugate_inverse only supports 2D, got {W.dim()}D"
        return W[self.inv_perm][:, self.inv_perm]

    def compose(self, other: "Permutation") -> "Permutation":
        """Return a new Permutation representing other ∘ self.

        perm_C = self.perm[other.perm]
        inv_C  = other.inv_perm[self.inv_perm]

        This enables the permutation merging optimization (4→2 perms).
        """
        result = Permutation.__new__(Permutation)
        nn.Module.__init__(result)
        result.size = self.size
        result.register_buffer("perm", self.perm[other.perm])
        result.register_buffer("inv_perm", other.inv_perm[self.inv_perm])
        return result
