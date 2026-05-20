# dhj_poet_x — POET-X：神经网络参数高效正交训练

本项目是对下面论文的复刻，由于等不及开源就自己用Claude Code写了一下，测试均通过：
https://arxiv.org/abs/2603.05500

一个实现 POET-X 算法的 PyTorch 库：用**结构化正交权重重参数化**来训练大型神经网络。

与存储一个稠密的 n×n 权重矩阵 W 不同，POET-X 仅存储一个*固定的随机 W₀* 和两个可学习的结构化正交变换：

```
W = R · W₀ · P
    R = Ψ_Rᵀ · G_R · Ψ_R     （置换块对角正交）
    P = Ψ_Pᵀ · G_P · Ψ_P     （置换块对角正交）
    W₀ = 固定的随机矩阵
```

前向传播采用**以输入为中心的形式**，无需任何稠密的 n×n 矩阵乘法：

```
z = Pᵀ · W₀ᵀ · Rᵀ · x     （仅通过索引 + einsum 计算）
```

## 架构

```
x  →  Ψ_R  →  G_Rᵀ  →  Ψ_Rᵀ  →  ·W₀ᵀ  →  Ψ_P  →  G_Pᵀ  →  Ψ_Pᵀ  →  z
     置换    块对角    置换      矩阵乘法    置换    块对角    置换
```

## 安装

将 `dhj_poet_x/` 目录复制到你的项目中即可。依赖 PyTorch ≥ 1.11。

## 快速开始

```python
from dhj_poet_x import PoetLinear

# 用 PoetLinear 替换 nn.Linear(n, n)（仅限方阵权重）
model = PoetLinear(
    in_features=1024,   # 必须等于 out_features
    out_features=1024,
    num_blocks=16,      # k
    block_size=64,      # b   (n = k × b = 1024)
    bias=True,          # 语义与 nn.Linear 一致
    seed=42,            # 可复现的初始化
    checkpoint="mem",   # None | "fast" | "mem"
)

# 使用方式与 nn.Linear 完全一致
x = torch.randn(32, 1024)        # (batch, n)
y = model(x)                      # (batch, n)
```

## POET-XQ：W₀ 量化

将固定的 W₀ 缓冲区量化为 INT8，节省约 75% 内存（需要 `checkpoint="mem"`）：

```python
model.quantize_w0()               # 将 FP32 的 W₀ 替换为 INT8 + scale

# 一切照常工作——反量化在运行中即时完成
y = model(x)

# state_dict 现在包含 W0_q（int8）+ W0_scale（标量）
torch.save(model.state_dict(), "quantized_poet.pt")
```

仅 W₀ 被量化——CNP 参数需要精确的梯度，而激活值由检查点机制处理。量化仅在 `"mem"` 检查点变体下才能节省内存（参见下方[检查点](#检查点)）。

---

## API 参考

### PoetLinear

用于方阵权重的 `nn.Linear` 替代品。

```python
PoetLinear(in_features, out_features, num_blocks, block_size,
           bias=True, seed=None, checkpoint=None)
```

| 参数 | 描述 |
|-----------|-------------|
| `in_features` | 输入维度，必须等于 `num_blocks * block_size` |
| `out_features` | 输出维度，必须等于 `in_features` |
| `num_blocks` | G_R 和 G_P 中对角块的数量 |
| `block_size` | 每个块的大小 |
| `bias` | 添加偏置项（与 `nn.Linear` 相同） |
| `seed` | 确定性初始化的主种子（派生 5 个子种子） |
| `checkpoint` | `None`、`"fast"` 或 `"mem"` |

**方法：**

| 方法 | 描述 |
|--------|-------------|
| `forward(x)` | `y = Pᵀ·W₀ᵀ·Rᵀ·x + bias`，`x: (..., n) → (..., n)` |
| `merge_weights()` | 返回形状为 `(n, n)` 的稠密矩阵 `W = R·W₀·P` |
| `quantize_w0()` | 将 W₀ 量化为 INT8 |
| `resample_R(seed)` | 重新随机化 R 侧的置换和块 |
| `resample_P(seed)` | 重新随机化 P 侧的置换和块 |

**属性：** `is_quantized`

### PoetLayer

核心 POET-X 层（由 `PoetLinear` 内部使用）。

```python
PoetLayer(num_blocks, block_size, seed=None)
```

API 与 `PoetLinear` 相同，但没有 bias 和 checkpoint 分发：
`forward(x)`、`merge_weights()`、`quantize_w0()`、`get_w0()`、
`resample_R(seed)`、`resample_P(seed)`、`is_quantized`。

### 检查点

梯度检查点以计算换内存：

```python
from dhj_poet_x import poet_x_forward_fast, poet_x_forward_mem
```

| 变体 | 检查点内容 | 保存的激活值 | 重计算代价 |
|---------|--------------------|--------------------|----------------|
| `"fast"` | R/P 变换 | 两个 `(..., n)` 张量 | ~2 次 CNP 重计算 |
| `"mem"` | 完整的 `layer.forward` | 仅输入 `x` | ~1 次完整前向传播 |

使用 `"fast"` 以最小的开销获得适度的内存节省，或使用 `"mem"` 获得最大的内存节省。**W₀ 量化仅在 `"mem"` 下才能节省内存**——fast 变体的矩阵乘法位于检查点区域之外，因此 autograd 会保存反量化后的 FP32 张量。

### 量化（quant.py）

```python
from dhj_poet_x import quantize_symmetric, dequantize
```

- `quantize_symmetric(w)`——对称逐张量 INT8 量化。返回 `(w_q: int8, scale: float32 标量)`。
- `dequantize(w_q, scale)`——`w ≈ w_q.float() * scale`。

仅支持 INT8（与 POET-XQ 对齐）。`qmax = 127`，`scale = max(|w|) / 127`。

### 构建块（用于组合）

**BlockDiagOrthogonal**——批处理块对角正交矩阵：

```python
BlockDiagOrthogonal(num_blocks, block_size, seed=None)
# forward() → (k, b, b) 批处理块
# apply_to_vector(x) → G @ x   (..., n) → (..., n)
# apply_transpose_to_vector(x) → Gᵀ @ x   (..., n) → (..., n)
# to_dense() → 完整的 n×n 块对角矩阵（仅用于测试）
```

**CNP**——Cayley-Neumann 参数化（单个块）：

```python
CNP(block_size)
# forward() → b×b 正交矩阵 G（4 阶 Neumann 级数）
# forward_exact() → 精确 Cayley 求解（仅用于验证）

cnp_forward(Q)      # 函数形式，支持批处理
cnp_exact(Q)        # 函数形式，精确解
```

**Permutation**——通过索引向量实现的随机置换：

```python
Permutation(size, seed=None)
# forward(x) → Ψ @ x        （按 perm 索引 gather）
# inverse(x) → Ψᵀ @ x       （按 inv_perm 索引 gather）
# conjugate(W) → Ψ·W·Ψᵀ     （仅 2D）
# conjugate_inverse(W) → Ψᵀ·W·Ψ  （仅 2D）
# resample(seed)            （重新随机化）
# compose(other) → Permutation  （合并优化）
```

**SkewSymmetricMatrix**——上三角参数 → 反对称矩阵 Q：

```python
SkewSymmetricMatrix(block_size)
# forward() → b×b 反对称矩阵 Q
# params → nn.Parameter（原始上三角元素）
```

---

## 训练流程

POET-X 采用双层循环结构：

```python
import torch
from dhj_poet_x import PoetLinear

layer = PoetLinear(1024, 1024, num_blocks=16, block_size=64, seed=42)
optimizer = torch.optim.Adam(layer.parameters(), lr=1e-3)

num_outer = 10      # 外层循环迭代次数
num_inner = 100     # 每次外层迭代的内层训练步数

for outer_step in range(num_outer):
    # 内层循环：训练可学习的 CNP 参数（Ψ 和 G 冻结）
    for step in range(num_inner):
        x_batch = torch.randn(32, 1024)
        z = layer(x_batch)              # 无矩阵前向传播
        loss = criterion(z, target)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    # 外层循环：评估合并后的权重，然后重新随机化
    W = layer.merge_weights()           # 稠密的 R·W₀·P
    # ... 评估 W、剪枝或保存检查点 ...

    layer.resample_R(seed=100 + outer_step)
    layer.resample_P(seed=200 + outer_step)
```

**为什么需要外层循环？** POET-X 不直接训练 W——它训练的是参数化 W 的结构化变换 R 和 P。训练完毕后，通过 `merge_weights()` 提取已训练的 W = R·W₀·P，重新随机化 R 和 P，然后重新开始训练。经过多次外层迭代后，其性能优于直接训练稠密矩阵 W。

## 不变量

对于任何 `PoetLayer` 或 `PoetLinear`：

```python
forward(x) == x @ merge_weights()   # 注意不需要转置
```

这对未量化和量化后的层都成立（同一层的比较）。

### 不同块大小的容差

CNP 截断误差 `‖Q⁴‖_F` 随块大小 `b` 增长。前向传播与 merge_weights 的校验使用：

| b | atol | 备注 |
|---|------|------|
| 8 | 1e-5 | 严格 |
| 64 | 1e-2 | `‖Q⁴‖` 经过 3 次变换累积 |
| 256 | 5e-2 | 大规模下有限精度占主导 |

W₀ 量化会引入逐元素误差 `≤ scale/2`（半个量化步长）。经过正交变换后，`‖R·ΔW0·P‖_F = ‖ΔW0‖_F`（Frobenius 范数得以保持），因此 `merge_weights()` 的容差约为 `atol ≈ 5e-3`。

---

## 测试

```bash
# 运行所有测试
python -m pytest dhj_poet_x/tests/ -v

# 运行单个模块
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

## 项目结构

```
dhj_poet_x/
├── __init__.py           # 公共 API 导出
├── skew_symmetric.py     # SkewSymmetricMatrix（单个块的 Q）
├── cnp.py                # Cayley-Neumann：Q → 正交矩阵 G
├── permutation.py        # Permutation Ψ（基于索引）
├── block_diag.py         # BlockDiagOrthogonal（批处理 k 个块）
├── poet_layer.py         # PoetLayer（R·W₀·P 组合）
├── checkpoint.py         # 梯度检查点（fast + mem 变体）
├── poet_linear.py        # PoetLinear（nn.Linear 替代品）
├── quant.py              # INT8 量化（quantize_symmetric、dequantize）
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
