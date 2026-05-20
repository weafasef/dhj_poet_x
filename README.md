# dhj_poet_x — POET-X: Parameter-Efficient Orthogonal Training for Neural Networks

A PyTorch library implementing the POET-X algorithm: training large neural networks
with **structured orthogonal weight reparameterization**.

Instead of storing a dense n×n weight matrix W, POET-X stores only *fixed random W₀*
and two learnable structured orthogonal transforms:

```
W = R · W₀ · P
    R = Ψ_Rᵀ · G_R · Ψ_R     (permuted block-diagonal orthogonal)
    P = Ψ_Pᵀ · G_P · Ψ_P     (permuted block-diagonal orthogonal)
    W₀ = fixed random matrix
```

The forward pass uses the **input-centric form** which requires zero dense n×n matmuls:

```
z = Pᵀ · W₀ᵀ · Rᵀ · x     (computed via indexing + einsum only)
```

## Architecture

```
x  →  Ψ_R  →  G_Rᵀ  →  Ψ_Rᵀ  →  ·W₀ᵀ  →  Ψ_P  →  G_Pᵀ  →  Ψ_Pᵀ  →  z
     perm    block    perm       matmul    perm    block    perm
              diag                           diag
```

## Installation

Copy the `dhj_poet_x/` directory into your project. Requires PyTorch ≥ 1.11.

## Quick Start

```python
from dhj_poet_x import PoetLinear

# Replace nn.Linear(n, n) with PoetLinear (square weight matrices only)
model = PoetLinear(
    in_features=1024,   # must equal out_features
    out_features=1024,
    num_blocks=16,      # k
    block_size=64,      # b   (n = k × b = 1024)
    bias=True,          # same semantics as nn.Linear
    seed=42,            # reproducible initialization
    checkpoint="mem",   # None | "fast" | "mem"
)

# Use exactly like nn.Linear
x = torch.randn(32, 1024)        # (batch, n)
y = model(x)                      # (batch, n)
```

## POET-XQ: W₀ Quantization

Quantize the fixed W₀ buffer to INT8 for ~75% memory savings (requires
`checkpoint="mem"`):

```python
model.quantize_w0()               # replace FP32 W0 with INT8 + scale

# Everything still works — dequantization happens on-the-fly
y = model(x)

# state_dict now contains W0_q (int8) + W0_scale (scalar)
torch.save(model.state_dict(), "quantized_poet.pt")
```

Only W₀ is quantized — CNP params need precise gradients and activations are
handled by checkpointing. Quantization only saves memory with the `"mem"`
checkpoint variant (see [Checkpointing](#checkpointing) below).

---

## API Reference

### PoetLinear

`nn.Linear` replacement for square weight matrices.

```python
PoetLinear(in_features, out_features, num_blocks, block_size,
           bias=True, seed=None, checkpoint=None)
```

| Parameter | Description |
|-----------|-------------|
| `in_features` | Input dimension, must equal `num_blocks * block_size` |
| `out_features` | Output dimension, must equal `in_features` |
| `num_blocks` | Number of diagonal blocks in G_R and G_P |
| `block_size` | Size of each block |
| `bias` | Add bias term (same as `nn.Linear`) |
| `seed` | Master seed for deterministic initialization (derives 5 sub-seeds) |
| `checkpoint` | `None`, `"fast"`, or `"mem"` |

**Methods:**

| Method | Description |
|--------|-------------|
| `forward(x)` | `y = Pᵀ·W₀ᵀ·Rᵀ·x + bias`, `x: (..., n) → (..., n)` |
| `merge_weights()` | Return dense `W = R·W₀·P` of shape `(n, n)` |
| `quantize_w0()` | Quantize W₀ to INT8 |
| `resample_R(seed)` | Re-randomize R-side permutation and blocks |
| `resample_P(seed)` | Re-randomize P-side permutation and blocks |

**Properties:** `is_quantized`

### PoetLayer

Core POET-X layer (used internally by `PoetLinear`).

```python
PoetLayer(num_blocks, block_size, seed=None)
```

Same API as `PoetLinear` minus bias and checkpoint dispatch:
`forward(x)`, `merge_weights()`, `quantize_w0()`, `get_w0()`,
`resample_R(seed)`, `resample_P(seed)`, `is_quantized`.

### Checkpointing

Gradient checkpointing trades compute for memory:

```python
from dhj_poet_x import poet_x_forward_fast, poet_x_forward_mem
```

| Variant | What's checkpointed | Saved activations | Recompute cost |
|---------|--------------------|--------------------|----------------|
| `"fast"` | R/P transforms | Two `(..., n)` tensors | ~2 CNP recomputations |
| `"mem"` | Full `layer.forward` | Only input `x` | ~1 full forward |

Use `"fast"` for moderate memory savings with minimal overhead, or `"mem"` for
maximum memory savings. **W₀ quantization only saves memory with `"mem"`** —
the fast variant's matmul sits outside the checkpoint region, so autograd saves
the dequantized FP32 tensor.

### Quantization (quant.py)

```python
from dhj_poet_x import quantize_symmetric, dequantize
```

- `quantize_symmetric(w)` — symmetric per-tensor INT8 quantization.
  Returns `(w_q: int8, scale: float32 scalar)`.
- `dequantize(w_q, scale)` — `w ≈ w_q.float() * scale`.

INT8 only (aligned with POET-XQ). `qmax = 127`, `scale = max(|w|) / 127`.

### Building Blocks (for composition)

**BlockDiagOrthogonal** — batched block-diagonal orthogonal matrix:

```python
BlockDiagOrthogonal(num_blocks, block_size, seed=None)
# forward() → (k, b, b) batched blocks
# apply_to_vector(x) → G @ x   (..., n) → (..., n)
# apply_transpose_to_vector(x) → Gᵀ @ x   (..., n) → (..., n)
# to_dense() → full n×n block-diagonal (testing only)
```

**CNP** — Cayley-Neumann Parameterization (single block):

```python
CNP(block_size)
# forward() → b×b orthogonal G (4th-order Neumann series)
# forward_exact() → exact Cayley solve (validation only)

cnp_forward(Q)      # functional form, batched
cnp_exact(Q)        # functional form, exact
```

**Permutation** — random permutation via index vectors:

```python
Permutation(size, seed=None)
# forward(x) → Ψ @ x        (gather by perm)
# inverse(x) → Ψᵀ @ x       (gather by inv_perm)
# conjugate(W) → Ψ·W·Ψᵀ     (2D only)
# conjugate_inverse(W) → Ψᵀ·W·Ψ  (2D only)
# resample(seed)            (re-randomize)
# compose(other) → Permutation  (merging optimization)
```

**SkewSymmetricMatrix** — upper-triangular params → skew-symmetric Q:

```python
SkewSymmetricMatrix(block_size)
# forward() → b×b skew-symmetric Q
# params → nn.Parameter (raw upper-tri entries)
```

---

## Training Workflow

POET-X uses a double-loop structure:

```python
import torch
from dhj_poet_x import PoetLinear

layer = PoetLinear(1024, 1024, num_blocks=16, block_size=64, seed=42)
optimizer = torch.optim.Adam(layer.parameters(), lr=1e-3)

num_outer = 10      # outer loop iterations
num_inner = 100     # inner training steps per outer iteration

for outer_step in range(num_outer):
    # Inner loop: train the learnable CNP params (Ψ and G are frozen)
    for step in range(num_inner):
        x_batch = torch.randn(32, 1024)
        z = layer(x_batch)              # matrix-free forward
        loss = criterion(z, target)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    # Outer loop: evaluate merged weights, then re-randomize
    W = layer.merge_weights()           # dense R·W₀·P
    # ... evaluate W, prune, or save checkpoint ...

    layer.resample_R(seed=100 + outer_step)
    layer.resample_P(seed=200 + outer_step)
```

**Why the outer loop?**  POET-X doesn't train W directly — it trains the
structured transforms R and P that parameterize W. After training, the
trained W = R·W₀·P is extracted via `merge_weights()`, R and P are
re-randomized, and training restarts. Over many outer iterations, this
outperforms training a dense W directly.

## Invariant

For any `PoetLayer` or `PoetLinear`:

```python
forward(x) == x @ merge_weights()   # no transpose
```

This holds for both unquantized and quantized layers (same-layer comparison).

### Tolerance by block size

CNP truncation error `‖Q⁴‖_F` grows with block size `b`. The forward vs
merge_weights check uses:

| b | atol | Note |
|---|------|------|
| 8 | 1e-5 | Tight |
| 64 | 1e-2 | `‖Q⁴‖` accumulates through 3 transforms |
| 256 | 5e-2 | Large scale, finite precision dominates |

W₀ quantization adds per-element error `≤ scale/2` (half a quantization step).
After orthogonal transforms, `‖R·ΔW0·P‖_F = ‖ΔW0‖_F` (Frobenius norm preserved),
so `merge_weights()` tolerance is `atol ≈ 5e-3`.

---

## Tests

```bash
# All tests
python -m pytest dhj_poet_x/tests/ -v

# Individual modules
python -m pytest dhj_poet_x/tests/test_skew_symmetric.py -v
python -m pytest dhj_poet_x/tests/test_cnp.py -v
python -m pytest dhj_poet_x/tests/test_permutation.py -v
python -m pytest dhj_poet_x/tests/test_block_diag.py -v
python -m pytest dhj_poet_x/tests/test_poet_layer.py -v
python -m pytest dhj_poet_x/tests/test_checkpoint.py -v
python -m pytest dhj_poet_x/tests/test_poet_linear.py -v
python -m pytest dhj_poet_x/tests/test_quant.py -v
```

---

## Project Structure

```
dhj_poet_x/
├── __init__.py           # Public API exports
├── skew_symmetric.py     # SkewSymmetricMatrix (single-block Q)
├── cnp.py                # Cayley-Neumann: Q → orthogonal G
├── permutation.py        # Permutation Ψ (index-based)
├── block_diag.py         # BlockDiagOrthogonal (batched k blocks)
├── poet_layer.py         # PoetLayer (R·W₀·P composition)
├── checkpoint.py         # Gradient checkpointing (fast + mem variants)
├── poet_linear.py        # PoetLinear (nn.Linear replacement)
├── quant.py              # INT8 quantization (quantize_symmetric, dequantize)
└── tests/
    ├── test_skew_symmetric.py
    ├── test_cnp.py
    ├── test_permutation.py
    ├── test_block_diag.py
    ├── test_poet_layer.py
    ├── test_checkpoint.py
    ├── test_poet_linear.py
    └── test_quant.py
```
