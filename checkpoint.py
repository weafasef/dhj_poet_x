import torch
from torch.utils.checkpoint import checkpoint


def _r_transpose(layer, x: torch.Tensor) -> torch.Tensor:
    """Rᵀ @ x — standalone helper for checkpoint."""
    x = layer.R_G.apply_transpose_to_vector(layer.R_psi(x))
    return layer.R_psi.inverse(x)


def _p_transpose(layer, x: torch.Tensor) -> torch.Tensor:
    """Pᵀ @ x — standalone helper for checkpoint."""
    x = layer.P_G.apply_transpose_to_vector(layer.P_psi(x))
    return layer.P_psi.inverse(x)


def poet_x_forward_fast(layer, x: torch.Tensor) -> torch.Tensor:
    """POET-X-fast: checkpoint R/P transforms, keep W0 matmul output.

    Checkpoints the R and P transforms (segments 1 and 3 of the forward
    pass) while storing the output of the W0 matmul.  This saves memory
    for the einsum inputs (x_r) and G-block intermediates inside
    ``apply_transpose_to_vector``, at the cost of recomputing CNP twice
    during backward (~2 extra bmm chains).

    The layer forward must be deterministic — no dropout or stochastic
    operations.  ``preserve_rng_state=False`` reflects this guarantee.
    """
    h = checkpoint(
        _r_transpose, layer, x,
        use_reentrant=False, preserve_rng_state=False,
    )
    h = h @ layer.get_w0()
    return checkpoint(
        _p_transpose, layer, h,
        use_reentrant=False, preserve_rng_state=False,
    )


def poet_x_forward_mem(layer, x: torch.Tensor) -> torch.Tensor:
    """POET-X-mem: checkpoint the entire forward pass.

    Checkpoints the full ``layer.forward`` call.  Uses ``layer.forward``
    directly (not ``layer.__call__``) to avoid re-firing registered
    forward hooks during backward recomputation.

    Saves all activations at the cost of recomputing the full forward
    once during backward.  The layer forward must be deterministic.
    """
    return checkpoint(
        layer.forward, x,
        use_reentrant=False, preserve_rng_state=False,
    )
