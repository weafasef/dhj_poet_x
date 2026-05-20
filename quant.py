import torch


def quantize_symmetric(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-tensor INT8 quantization.

    Aligned with POET-XQ: W0 uses INT8 exclusively. No other bit width
    is supported because the storage dtype is always torch.int8.

    qmax = 127
    scale = max(|w|) / qmax
    scale = max(scale, eps)   # guard against all-zero input
    w_q = clamp(round(w / scale), -qmax, qmax).to(torch.int8)

    Returns (w_q, scale) where w_q is int8 and scale is a 0-d float32 tensor.
    """
    qmax = 127
    w_abs_max = w.abs().max()
    scale = w_abs_max / qmax
    eps = torch.finfo(w.dtype).eps
    scale = torch.where(scale < eps, torch.tensor(eps, device=w.device, dtype=w.dtype), scale)
    w_q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)
    return w_q, scale


def dequantize(w_q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize: w ≈ w_q.float() * scale."""
    return w_q.float() * scale
