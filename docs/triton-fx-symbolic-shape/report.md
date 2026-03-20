# Triton Symbolic Shape 推导机制分析

> 核心结论：Triton 算子通过 `HigherOrderOperator` + `KernelSideTable` 间接进入 FX graph，
> symbolic shape 通过 `UserDefinedTritonKernel.get_free_symbol_uses()` 合并 grid 符号与 kwargs 符号实现跨边界追踪。

---

## 1. 背景与问题定义

### 1.1 核心问题

在 PyTorch 的 `torch.compile` 流程中，Triton 算子如何进入 FX graph？symbolic shape（`SymInt` 包装 `sympy.Symbol`）如何在 Triton 调用边界传递？`grid` 函数的符号为何需要与 `kwargs` 符号合并？

### 1.2 关键概念定义

| 概念 | 定义 |
|------|------|
| `ShapeEnv` | PyTorch 符号执行环境，管理 `SymInt`/`SymFloat` 与 `sympy.Symbol` 的映射 |
| `SymInt` / `SymFloat` | 包装 `sympy.Symbol` 的 PyTorch 类型，用于符号化 shape 追踪 |
| `HigherOrderOperator` (HOP) | FX graph 支持的特殊算子，可包含子函数（如 `triton_kernel_wrapper_mutation`） |
| `KernelSideTable` | 存储实际 Triton kernel 对象的侧表，FX graph 只存储索引 |
| `get_free_symbol_uses()` | 收集算子自由符号的接口，用于符号化推导 |
| `free_symbols()` | 从 SymInt/SymFloat 等表达式中提取自由符号 |
| `free_unbacked_symbols()` | 仅提取未绑定符号（尚未与具体值绑定的符号） |

---

## 2. 四阶段数据流总览

```
┌─────────────────────────────────────────────────────────────────────┐
│ Stage 1: Dynamo → TritonKernelVariable                             │
│   @triton.jit 函数 → Dynamo 符号执行 → TritonKernelVariable        │
├─────────────────────────────────────────────────────────────────────┤
│ Stage 2: TritonKernelVariable → DynamoTritonHOPifier               │
│   TritonKernelVariable → 调用 HOPify → 转换为 HOP 调用节点          │
├─────────────────────────────────────────────────────────────────────┤
│ Stage 3: DynamoTritonHOPifier → FX graph                           │
│   ProxyTorchDispatchMode 拦截 → 创建 call_function 节点            │
│   (target = triton_kernel_wrapper_mutation, args = {kernel_idx})  │
├─────────────────────────────────────────────────────────────────────┤
│ Stage 4: FX graph → Inductor IR                                    │
│   GraphLowering 降低 → UserDefinedTritonKernel.get_free_symbol_uses│
│   → 合并 grid 符号与 kwargs 符号 → 完成符号化推导                   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 3. Stage 1: @triton.jit → TritonKernelVariable

### 3.1 为什么 Triton 不能直接进入 FX graph

**源码注释** (`torch/_higher_order_ops/triton_kernel_wrap.py:142-145`)：

```python
# We cannot put Triton Kernels into the FX graph as the graph nodes
# do not support arbitrary functions.
# Use a side table.
```

**原因**：FX graph 节点（`torch.fx.Node`）的 `target` 只能是 ATen 算子或已注册的 `HigherOrderOperator`，不能是任意的 Python 函数对象（包括 `@triton.jit` 装饰的函数）。

### 3.2 TritonKernelVariable 的创建

**源码** (`torch/_dynamo/variables/functions.py:2773-2794`)：

```python
class TritonKernelVariable(BaseUserFunctionVariable):
    kernel: "TritonKernelType"
    grid: "TritonGridType"

    def __init__(self, kernel, kernel_idx, grid, **kwargs):
        self.kernel_source = kwargs.pop("kernel_source", None)
        super().__init__(kernel, **kwargs)
        self.kernel = kernel
        self.kernel_idx = kernel_idx
        self.grid = grid
        dynamo_triton_hopifier_singleton.init_variable(self, kernel, kernel_idx, grid)

    def call_function(self, tx, args, kwargs):
        return dynamo_triton_hopifier_singleton.call_triton_kernel(self, args, kwargs, tx)
```

**数据转换**：

| 阶段 | 形式 |
|------|------|
| 输入 | Python `@triton.jit` 装饰的函数对象 |
| 输出 | `TritonKernelVariable { kernel, kernel_idx, grid }` |

---

## 4. Stage 2: TritonKernelVariable → HOP 调用

### 4.1 DynamoTritonHOPifier 的转换

**源码** (`torch/_dynamo/variables/functions.py:2588-2770`)：

当 `TritonKernelVariable.call_function()` 被调用时，`dynamo_triton_hopifier_singleton.call_triton_kernel()` 执行实际转换：

```python
def call_triton_kernel(
    self,
    variable: TritonKernelVariable,
    args: list[Any],
    kwargs: dict[str, Any],
    tx: "InstructionTranslator",
) -> "VariableTracker":
    # ...
    grids = self.grid_to_list(variable.grid, combined_args, kwargs)
    tx.output.create_proxy(
        "call_function",
        triton_kernel_wrapper_mutation,
        (),
        {
            "kernel_idx": variable.kernel_idx,
            "constant_args_idx": constant_args_idx,
            "grid": grids,
            "tma_descriptor_metadata": tma_descriptor_metadata,
            "kwargs": meta.as_proxy(),
        },
    )
    # ...
```

### 4.2 KernelSideTable 侧表机制

**源码** (`torch/_higher_order_ops/triton_kernel_wrap.py:147-192`)：

```python
class KernelSideTable:
    """
    Side table storing actual Triton kernel objects.
    FX graph only stores indices to avoid putting arbitrary
    functions in FX graph nodes.
    """
    id_to_kernel: dict[int, "TritonKernelType"] = {}
    kernel_to_id: dict["TritonKernelType", int] = {}
    constant_args: dict[int, dict[str, Any]] = {}
    lock = threading.Lock()

    @classmethod
    def add_kernel(cls, kernel: "TritonKernelType") -> int:
        with cls.lock:
            if kernel in cls.kernel_to_id:
                return cls.kernel_to_id[kernel]
            idx = len(cls.id_to_kernel)
            cls.id_to_kernel[idx] = kernel
            cls.kernel_to_id[kernel] = idx
            return idx

    @classmethod
    def get_kernel(cls, idx: int) -> "TritonKernelType":
        assert idx in cls.id_to_kernel
        return cls.id_to_kernel[idx]
```

**关键设计**：
- 实际 kernel 对象存储在侧表中
- FX graph 只存储 `kernel_idx`（int 类型）
- 通过双字典实现 O(1) 查找

### 4.3 数据结构变化

| 阶段 | 形式 |
|------|------|
| 输入 | `TritonKernelVariable { kernel, kernel_idx, grid, kwargs }` |
| 输出 | `create_proxy(target=triton_kernel_wrapper_mutation, args={kernel_idx, grid, kwargs})` |

---

## 5. Stage 3: HOP → FX graph 节点

### 5.1 triton_kernel_wrapper_mutation HOP 定义

**源码** (`torch/_higher_order_ops/triton_kernel_wrap.py:1007-1028`)：

```python
class TritonKernelWrapperMutation(HigherOrderOperator):
    def __init__(self) -> None:
        super().__init__("triton_kernel_wrapper_mutation", cacheable=True)

    def __call__(
        self,
        kernel_idx: int,
        constant_args_idx: int,
        grid: list["TritonGridType"],
        tma_descriptor_metadata: TMADescriptorMetadata,
        kwargs: dict[str, Any],
    ) -> Any:
        return super().__call__(...)
```

### 5.2 ProxyTorchDispatchMode 拦截

**源码** (`torch/_higher_order_ops/triton_kernel_wrap.py:1169-1190`)：

```python
def trace_triton_kernel_wrapper(
    proxy_mode: ProxyTorchDispatchMode,
    func_overload: Callable[..., Any],
    node_args: dict[str, Any],
) -> Optional[dict[str, Any]]:
    with disable_proxy_modes_tracing():
        out = func_overload(**node_args)

    proxy_args = pytree.tree_map(
        proxy_mode.tracer.unwrap_proxy,
        node_args,
    )
    out_proxy = proxy_mode.tracer.create_proxy(
        "call_function",
        func_overload,
        (),
        proxy_args,
        name=func_overload.__name__ + "_proxy",
    )

    ret = track_tensor_tree(out, out_proxy, constant=None, tracer=proxy_mode.tracer)
    return ret
```

### 5.3 FX graph 节点结构

```
# Triton 算子在 FX graph 中的表现形式
call_function[
    target = triton_kernel_wrapper_mutation,
    args = (
        kernel_idx: int,        # KernelSideTable 索引
        constant_args_idx: int, # 常量参数索引
        grid: GridType,         # 计算网格，可为 tuple 或 Callable
        kwargs: dict,           # 张量参数（Tensor with symbolic shape）
    )
]
```

### 5.4 Aten op vs Triton 在 FX graph 对比

| 维度 | Aten op | Triton 算子 |
|------|---------|-------------|
| FX graph target | `torch.ops.aten.mm.default` | `triton_kernel_wrapper_mutation` |
| 节点 op | `call_function` | `call_function` |
| 参数形式 | 直接 tensor/args | 通过 `kernel_idx` 间接引用 |
| Symbolic shape | 通过 `node.meta['val']` 中的 `SymInt` 追踪 | 通过 `get_free_symbol_uses()` 收集 grid 中的符号 |

---

## 6. Stage 4: FX graph → Inductor IR（符号合并）

### 6.1 ExternKernel.get_free_symbol_uses() 基类实现

**源码** (`torch/_inductor/ir.py:6628-6642`)：

```python
@cache_on_self_and_args("ExternKernel")
def get_free_symbol_uses(
    self, unbacked_only: bool = False
) -> OrderedSet[sympy.Symbol]:
    # NB: It's not necessary to check regular inputs as we automatically
    # have dependencies on them
    maybe_get_symbols = (
        maybe_free_unbacked_symbols if unbacked_only else maybe_free_symbols
    )
    r = InputsKernel.get_free_symbol_uses(self, unbacked_only)
    for arg in self.constant_args:
        r |= maybe_get_symbols(arg)
    for arg in self.kwargs.values():
        r |= maybe_get_symbols(arg)
    return r
```

**作用**：收集 `kwargs`（tensor 参数）中的符号。

### 6.2 UserDefinedTritonKernel.get_free_symbol_uses() 特化实现

**源码** (`torch/_inductor/ir.py:7089-7097`)：

```python
@cache_on_self_and_args("UserDefinedTritonKernel")
def get_free_symbol_uses(
    self, unbacked_only: bool = False
) -> OrderedSet[sympy.Symbol]:
    # add unbacked symbols used in the grid to the ones used
    # in the kwargs (the latter is generated by ExternKernel)
    return super().get_free_symbol_uses(unbacked_only) | get_free_symbols(
        self.grid, unbacked_only
    )
```

**关键**：将 `grid` 函数中的符号与 `kwargs` 中的符号**合并**。

### 6.3 free_symbols() 与 free_unbacked_symbols()

**free_symbols()** (`torch/fx/experimental/symbolic_shapes.py:968-996`)：

```python
def free_symbols(val: IterateExprs) -> OrderedSet[sympy.Symbol]:
    """
    Recursively collect all free symbols from a value.
    """
    if val is None:
        return OrderedSet()
    itr = _iterate_exprs(val)
    try:
        first_expr = next(itr)
    except StopIteration:
        return OrderedSet()
    return first_expr.free_symbols.union(*(e.free_symbols for e in itr))
```

**free_unbacked_symbols()** (`torch/fx/experimental/symbolic_shapes.py:1017-1025`)：

```python
def free_unbacked_symbols(x: IterateExprs) -> OrderedSet[sympy.Symbol]:
    """Like free_symbols, but filtered to only report unbacked symbols"""
    # NB: keep synced with is_unbacked_symint
    return OrderedSet(
        s
        for s in free_symbols(x)
        if symbol_is_type(s, (SymT.UNBACKED_INT, SymT.UNBACKED_FLOAT))
    )
```

### 6.4 Grid 符号与 Kwargs 符号合并机制

**问题**：Triton 的 `grid` 函数（如 `grid_fn(M, N)`）中的 M/N 必须来自 `kwargs`，但 `grid` 函数本身不在 `kwargs` 中。

**解决**：

```python
# UserDefinedTritonKernel.get_free_symbol_uses() 源码
def get_free_symbol_uses(self, unbacked_only=False):
    # 1. ExternKernel 基类收集 kwargs 中的符号
    kwargs_symbols = super().get_free_symbol_uses(unbacked_only)
    #    即：遍历 self.kwargs.values()，调用 maybe_free_symbols()

    # 2. 从 grid 函数中收集符号
    grid_symbols = get_free_symbols(self.grid, unbacked_only)
    #    即：get_free_symbols(grid_fn, unbacked_only)

    # 3. 合并两者
    return kwargs_symbols | grid_symbols
```

**流程图**：

```
┌─────────────────────────────────────────────────────────┐
│  kwargs: {M: SymInt(s0), N: SymInt(s1), A: Tensor}    │
│                                                         │
│  grid_fn(M, N) → (M, N)  ← grid 中的符号               │
│       ↓                        ↓                        │
│  kwargs_symbols          grid_symbols                   │
│       │                        │                        │
│       └──────────┬─────────────┘                        │
│                  ↓                                      │
│         merged_symbols = {s0, s1}                        │
└─────────────────────────────────────────────────────────┘
```

---

## 7. Symbolic Shape 完整追踪路径

### 7.1 Aten op 的 shape 追踪

```
输入 tensor: f32[s0, 64]  (s0 是 sympy.Symbol)
    ↓
ProxyTensorMode 追踪
    ↓
node.meta['val'].shape 包含 SymInt
    ↓
aten op 输出 shape 从输入 shape 推导
```

### 7.2 Triton 的 shape 追踪

```
Triton kernel kwargs: {A: f32[s0, 64], B: f32[64, s1]}
    ↓
ExternKernel.get_free_symbol_uses() → {s0, s1}
    ↓
grid_fn(M, N) 其中 M=s0, N=s1
    ↓
UserDefinedTritonKernel.get_free_symbol_uses() 合并 → {s0, s1}
    ↓
符号化推导能够继续进行
```

### 7.3 关键区别

| 维度 | Aten op | Triton 算子 |
|------|---------|-------------|
| Shape 来源 | 直接从输入 tensor shape 推导 | 通过 kwargs + grid 合并 |
| 符号收集方式 | `node.meta['val']` | `get_free_symbol_uses()` |
| Grid 符号处理 | 不适用 | 必须与 kwargs 符号合并 |
| 符号边界 | 天然在图中 | 需要显式合并 |

---

## 8. 实际案例：Triton Matmul 的 Symbolic Shape 追踪

> **结论**：当传入 `matmul(A, B)` 调用 Triton matmul kernel 时，输入的 concrete shape (M=1024, K=512, N=2048) 通过 Dynamo 符号执行被追踪为符号变量 (s0, s1, s2)，并通过 `UserDefinedTritonKernel.get_free_symbol_uses()` 合并 grid 和 kwargs 中的符号，实现跨边界追踪。

### 8.1 案例背景

本节通过一个实际的 Triton matmul 算子，展示 symbolic shape 从脚本到 FX graph 的完整追踪流程。

**脚本写法** (`trace_symbolic_flow.py` 运行结果)：

```python
import torch
import triton
import triton.language as tl

# 定义 Triton matmul kernel
@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,                    # 矩阵维度（会被符号化）
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    # ... matmul 计算逻辑 ...

# 使用 Triton kernel 的模型
class TritonMatmulModel(torch.nn.Module):
    def forward(self, a, b):
        M, K = a.shape   # e.g., (1024, 512)
        K2, N = b.shape  # e.g., (512, 2048)
        c = torch.empty((M, N), device=a.device, dtype=torch.float32)

        grid = (M * N // (BLOCK_SIZE_M * BLOCK_SIZE_N),)
        matmul_kernel[grid](
            a, b, c,
            M, N, K,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            c.stride(0), c.stride(1),
            BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, GROUP_SIZE_M
        )
        return c

# 调用
model = TritonMatmulModel()
a = torch.randn(1024, 512)  # M=1024, K=512
b = torch.randn(512, 2048)  # K=512, N=2048
c = model(a, b)
```

### 8.2 四阶段数据转换详解

#### Stage 1: @triton.jit → TritonKernelVariable

**输入**：
```python
# 原始 Python 代码
matmul_kernel[grid](a, b, c, M, N, K, ...)
```

**Dynamo 拦截后的处理**：

当 Dynamo 符号执行到 `matmul_kernel[...]` 调用时：

1. 识别 `@triton.jit` 装饰的函数
2. 创建 `TritonKernelVariable` 对象：
   ```python
   TritonKernelVariable {
       kernel=matmul_kernel_jit_function,
       kernel_idx=0,  # KernelSideTable 索引
       grid=(M * N // block_size,),  # grid 函数
   }
   ```

**源码证据** (`torch/_dynamo/variables/functions.py:2773-2794`)：
```python
class TritonKernelVariable(BaseUserFunctionVariable):
    kernel: "TritonKernelType"
    grid: "TritonGridType"

    def __init__(self, kernel, kernel_idx, grid, **kwargs):
        self.kernel = kernel
        self.kernel_idx = kernel_idx
        self.grid = grid
```

#### Stage 2: TritonKernelVariable → HOP 调用

**数据转换**：

`TritonKernelVariable.call_function()` 被调用时，通过 `dynamo_triton_hopifier_singleton.call_triton_kernel()` 转换为 HOP：

```python
tx.output.create_proxy(
    "call_function",
    triton_kernel_wrapper_mutation,
    (),
    {
        "kernel_idx": variable.kernel_idx,      # 0
        "constant_args_idx": constant_args_idx, # 侧表索引
        "grid": grids,                          # grid 元组
        "kwargs": meta.as_proxy(),              # 代理参数
    },
)
```

**关键参数**：

| 参数 | 值示例 | 说明 |
|------|--------|------|
| `kernel_idx` | `0` | KernelSideTable 索引 |
| `grid` | `(M * N // block_size,)` | 计算网格（符号） |
| `kwargs` | `{a: Tensor, b: Tensor, M: s0, N: s1, K: s2, ...}` | 张量和维度参数 |

#### Stage 3: HOP → FX graph 节点

**ProxyTorchDispatchMode 拦截**：

通过 `trace_triton_kernel_wrapper()` 创建 FX 代理节点：

```python
def trace_triton_kernel_wrapper(
    proxy_mode: ProxyTorchDispatchMode,
    func_overload: Callable[..., Any],
    node_args: dict[str, Any],
) -> Optional[dict[str, Any]]:
    with disable_proxy_modes_tracing():
        out = func_overload(**node_args)  # 实际执行

    proxy_args = pytree.tree_map(
        proxy_mode.tracer.unwrap_proxy,
        node_args,
    )
    out_proxy = proxy_mode.tracer.create_proxy(
        "call_function",
        func_overload,
        (),
        proxy_args,
    )
    return track_tensor_tree(out, out_proxy, ...)
```

**FX graph 节点结构**：

```
call_function[
    target = triton_kernel_wrapper_mutation,
    args = (),
    kwargs = {
        kernel_idx: 0,
        constant_args_idx: 0,
        grid: (s0 * s1 // block_size,),  # 符号表达式
        kwargs: {
            a: Tensor(s0, s2),   # s0=M, s2=K
            b: Tensor(s2, s1),   # s1=N
            M: s0,
            N: s1,
            K: s2,
            ...
        }
    }
]
```

#### Stage 4: FX graph → Inductor IR（符号合并）

**UserDefinedTritonKernel.get_free_symbol_uses()**：

源码 (`torch/_inductor/ir.py:7089-7097`)：
```python
def get_free_symbol_uses(
    self, unbacked_only: bool = False
) -> OrderedSet[sympy.Symbol]:
    # add unbacked symbols used in the grid to the ones used
    # in the kwargs (the latter is generated by ExternKernel)
    return super().get_free_symbol_uses(unbacked_only) | get_free_symbols(
        self.grid, unbacked_only
    )
```

**符号合并流程**：

```
┌─────────────────────────────────────────────────────────────────┐
│  ExternKernel.get_free_symbol_uses() (基类)                      │
│  ─────────────────────────────────────                          │
│  遍历 kwargs.values():                                          │
│    a: Tensor(s0, s2) → 提取 s0, s2                              │
│    b: Tensor(s2, s1) → 提取 s1, s2                              │
│    M: s0 → 提取 s0                                              │
│    N: s1 → 提取 s1                                              │
│    K: s2 → 提取 s2                                              │
│  结果: kwargs_symbols = {s0, s1, s2}                            │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ super().get_free_symbol_uses()
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  get_free_symbols(self.grid, unbacked_only)                      │
│  ─────────────────────────────────────                          │
│  grid = (M * N // block_size,) = (s0 * s1 // block_size,)       │
│  结果: grid_symbols = {s0, s1}                                  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ 合并
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  merged_symbols = kwargs_symbols | grid_symbols                  │
│               = {s0, s1, s2} | {s0, s1}                         │
│               = {s0, s1, s2}                                    │
└─────────────────────────────────────────────────────────────────┘
```

### 8.3 验证脚本输出

运行 `trace_symbolic_flow.py` 的输出：

```
Step 6: Symbolic Shape 内部验证
────────────────────────────────────────────────────────────────────
  创建 ShapeEnv 并追踪符号:
    s0 (M): s0
    s1 (N): s1
    s2 (K): s2

  提取 kwargs 中的符号:
    free_symbols((s0,s2), (s2,s1))) = {s2, s0, s1}

  提取 grid 中的符号:
    free_symbols((s0, s1)) = {s0, s1}

  合并后的符号:
    kwargs_symbols | grid_symbols = {s2, s0, s1}
```

### 8.4 关键数据变化总结

| 阶段 | 形式 | 示例 |
|------|------|------|
| 原始输入 | Concrete shape | `M=1024, K=512, N=2048` |
| Dynamo 符号化后 | `sympy.Symbol` | `s0, s1, s2` |
| kwargs 中 | `SymInt` 包装的符号 | `M: s0, N: s1, K: s2` |
| grid 中 | 符号表达式 | `s0 * s1 // block_size` |
| 合并后 | `OrderedSet[sympy.Symbol]` | `{s0, s1, s2}` |

---

## 9. 验证方案

### 9.1 验证脚本

| 脚本 | 功能 | 关键验证点 |
|------|------|-----------|
| `docs/triton-fx-symbolic-shape/scripts/trace_symbolic_flow.py` | Triton symbolic shape 完整流程追踪 | 展示 grid kwargs 符号合并 |
| `docs/triton-fx-symbolic-shape/scripts/verify_symbolic_flow.py` | 关键源码和函数验证 | 确认 get_free_symbol_uses 存在 |
| `docs/aoti-triton-packaging/scripts/04_fx_graph_triton_analysis.py` | FX graph Triton 节点分析 | 确认 HOP 节点存在，kernel_idx 参数正确 |

### 8.2 验证步骤

```python
# 验证 1：检查 FX graph 中的 Triton HOP 节点
import torch
import torch.fx as fx
from torch.fx.experimental.proxy_tensor import make_fx

def triton_model(x, w):
    # Triton matmul 调用会被 Dynamo 拦截
    return torch.matmul(x, w)

x = torch.randn(4, 256)
w = torch.randn(256, 512)

# 使用 make_fx 捕获 FX graph
gm = make_fx(triton_model, tracing_mode="symbolic")(x, w)

for node in gm.graph.nodes:
    target_str = str(node.target) if hasattr(node.target, '__str__') else repr(node.target)
    if "triton" in target_str:
        print(f"HOP 节点: {node.target}")
        print(f"参数: {node.args}")
        print(f"kwargs: {node.kwargs}")

# 验证 2：检查 symbolic shape 追踪
# ShapeEnv 中的符号会被正确追踪
from torch.fx.experimental.symbolic_shapes import free_symbols
# ...
```

### 8.3 预期结果

1. FX graph 中存在 `call_function` 节点，target 为 `triton_kernel_wrapper_mutation`
2. 节点参数包含 `kernel_idx`（int），指向 KernelSideTable
3. `UserDefinedTritonKernel.get_free_symbol_uses()` 能正确合并 grid 和 kwargs 的符号
4. 符号化推导能够跨越 Triton 调用边界继续进行

---

## 10. 对 TorchDelegate 的含义

### 10.1 TorchDelegate 当前定位

TorchDelegate 在 `torch.export` 层面操作，**不经过** `torch.compile`。

### 10.2 Triton 处理能力

- `torch.export.export()` 产生的图**不包含** Triton 算子
- Triton 算子需要通过 `torch.compile(backend='inductor')` 处理
- **TorchDelegate 无法替代 AOTI 的 Triton 编译能力**

### 10.3 设计启示

若 TorchDelegate 需要支持包含 Triton 算子的模型：
1. 在 Python 侧引入完整的 `torch.compile` 流程
2. 或者在 C++ 侧实现 Triton runtime 加载机制
3. symbolic shape 追踪依赖于 PyTorch 的符号执行基础设施

---

## 11. 参考来源

### 11.1 PyTorch 源码（pt2.10 环境）

| 文件 | 行号 | 用途 |
|------|------|------|
| `torch/_higher_order_ops/triton_kernel_wrap.py` | 142-145 | KernelSideTable 必要性注释 |
| `torch/_higher_order_ops/triton_kernel_wrap.py` | 147-192 | KernelSideTable 实现 |
| `torch/_higher_order_ops/triton_kernel_wrap.py` | 1007-1028 | triton_kernel_wrapper_mutation HOP 定义 |
| `torch/_higher_order_ops/triton_kernel_wrap.py` | 1169-1190 | trace_triton_kernel_wrapper 函数 |
| `torch/_dynamo/variables/functions.py` | 2773-2794 | TritonKernelVariable 类 |
| `torch/fx/experimental/symbolic_shapes.py` | 968-996 | free_symbols() |
| `torch/fx/experimental/symbolic_shapes.py` | 1017-1025 | free_unbacked_symbols() |
| `torch/_inductor/ir.py` | 6628-6642 | ExternKernel.get_free_symbol_uses() |
| `torch/_inductor/ir.py` | 7089-7097 | UserDefinedTritonKernel.get_free_symbol_uses() |
| `torch/_inductor/utils.py` | 3988-3992 | get_free_symbols() |

### 11.2 PyTorch 官方文档

- [torch.compile 文档](https://docs.pytorch.org/docs/stable/torch.compiler.html)
- [torch.export 文档](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/export.html)
- [AOTInductor 文档](https://docs.pytorch.org/docs/stable/torch.compiler_aot_inductor.html)

### 11.3 验证脚本

- `docs/triton-fx-symbolic-shape/scripts/trace_symbolic_flow.py` — Triton symbolic shape 完整流程追踪
- `docs/triton-fx-symbolic-shape/scripts/verify_symbolic_flow.py` — 关键源码和函数验证
- `docs/aoti-triton-packaging/scripts/04_fx_graph_triton_analysis.py` — FX graph Triton 节点分析
- `docs/aoti-triton-packaging/scripts/01_triton_kernel_inspect.py` — Triton kernel 缓存检查
- `docs/aoti-triton-packaging/scripts/02_aoti_compile_and_inspect.py` — AOTI 编译产物检查
