# Triton FX Symbolic Shape 分析

本目录包含对 Triton 算子在 PyTorch FX graph 中 symbolic shape 推导机制的深入分析。

## 核心结论

> Triton 算子通过 `HigherOrderOperator` + `KernelSideTable` 间接进入 FX graph，
> symbolic shape 通过 `UserDefinedTritonKernel.get_free_symbol_uses()` 合并 grid 符号与 kwargs 符号实现跨边界追踪。

## 文档结构

```
triton-fx-symbolic-shape/
├── README.md                    ← 本文件
├── report.md                    ← 核心分析报告（含实际案例）
└── scripts/
    ├── verify_symbolic_flow.py   ← 验证关键函数和注释
    └── trace_symbolic_flow.py    ← 追踪 Triton symbolic shape 完整流程
```

## 核心发现

### 1. Triton 不能直接进入 FX graph

FX graph 节点只支持 ATen 算子和 `HigherOrderOperator`，不能是任意的 Python 函数对象。
Triton 通过 `triton_kernel_wrapper_mutation` HOP + `KernelSideTable` 间接进入。

关键源码（`torch/_higher_order_ops/triton_kernel_wrap.py:142-145`）：
```python
# We cannot put Triton Kernels into the FX graph as the graph nodes
# do not support arbitrary functions.
# Use a side table.
```

### 2. 四阶段数据流

```
Stage 1: @triton.jit → TritonKernelVariable (Dynamo 拦截)
Stage 2: TritonKernelVariable → HOP 调用 (DynamoTritonHOPifier)
Stage 3: HOP → FX graph 节点 (ProxyTorchDispatchMode)
Stage 4: FX graph → Inductor IR (UserDefinedTritonKernel.get_free_symbol_uses)
```

### 3. Grid 符号与 Kwargs 符号合并

关键代码（`torch/_inductor/ir.py:7089-7097`）：
```python
def get_free_symbol_uses(self, unbacked_only=False):
    # 合并 kwargs 符号和 grid 符号
    return super().get_free_symbol_uses(unbacked_only) | get_free_symbols(
        self.grid, unbacked_only
    )
```

## 验证脚本

```bash
conda activate pt2.10

# 脚本 1：验证关键函数和注释
python docs/triton-fx-symbolic-shape/scripts/verify_symbolic_flow.py

# 脚本 2：追踪 Triton symbolic shape 完整流程
python docs/triton-fx-symbolic-shape/scripts/trace_symbolic_flow.py
```

## 参考

- 完整分析报告：`report.md`
- PyTorch 源码位置：`/home/sn/anaconda3/envs/pt2.10`
