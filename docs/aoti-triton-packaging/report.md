# AOTI Triton Kernel 打包机制分析

> 分析日期：2026-03-20
> PyTorch：2.10（pt2.10 conda 环境）
> 目标：分析 AOTInductor 如何处理 Triton 开发算子（Python-only）的编译和打包机制

---

## 1. 背景与问题定义

在使用 AOTInductor（AOTI）打包包含 Triton 算子的模型时，核心问题是：

1. **Triton 内核何时被编译？以何种形式存在？**
2. **编译后的二进制（CUDA 为 CUBIN）如何被打包进最终的 .so 文件？**
3. **运行时如何加载和调用这些 Triton 内核？**

---

## 2. 核心概念：Two-Pass 编译机制

### 2.1 为什么需要两趟编译？

Triton kernel 的最优 tile size / block size 需要在**真实输入上运行**才能确定，而 AOTI 需要在**编译期冻结**这些参数。两趟编译的设计优雅地解决了这个矛盾：

```
Pass 1（cpp_wrapper=False）:
    运行 Python 版本 → Triton autotune → CUBIN 缓存

Pass 2（cpp_wrapper=True）:
    清空 IR 状态 → 重新 codegen → C++ 代码引用已 autotune 的 CUBIN
```

### 2.2 Pass 1：Autotune 阶段

- Triton kernel 以 Python 代码形式执行
- 对不同配置（tile size, num_warps 等）进行实际运行测试
- 最优配置写入 `CudaKernelParamCache`

关键代码路径：
```
GraphLowering.run() [graph.py]
  → TritonKernel.codegen() [triton.py]
  → CachingAutotuner.precompile() [triton_heuristics.py]
    → Triton JIT 编译 → 产出 CUBIN
    → CudaKernelParamCache.set(kernel_name, params, cubin) [codecache.py]
```

### 2.3 Pass 2：Codegen 阶段

- 清空中间状态，保留已缓存的 CUBIN
- 生成 C++ wrapper 代码，引用缓存的 CUBIN
- 最终编译为 .so

---

## 3. Triton Kernel 打包机制

### 3.1 两种打包模式

AOTI 支持两种 Triton CUBIN 打包策略，由 `config.aot_inductor.embed_kernel_binary` 控制：

| 模式 | embed_kernel_binary | 打包形式 | 运行时加载 |
|------|---------------------|----------|-----------|
| **嵌入式** | `True` | CUBIN 作为 `.rodata` 段嵌入 .so | `cuModuleLoadData()` 从内存加载 |
| **文件式** | `False` | CUBIN 作为独立文件打包 | `cuModuleLoad()` 从文件加载 |

### 3.2 嵌入式打包（embed_kernel_binary=True）

**这是 AOTI standalone 的默认模式。**

流程：

1. **CUBIN → Object 文件转换**（`convert_cubin_to_obj`，`cpp_builder.py:413`）：
   ```bash
   # Step 1: 将 CUBIN 转换为 object 文件（LD binary 格式）
   ld -r -b binary -z noexecstack -o kernel.cubin.o kernel.cubin

   # Step 2: 将 .data 段重命名为 .rodata（只读）
   objcopy --rename-section .data=.rodata,alloc,load,readonly,data,contents kernel.cubin.o

   # Step 3: 重命名符号为内核名（避免路径冲突）
   objcopy --redefine-sym _binary_kernel_cubin_start=__kernel_name_start \
           --redefine-sym _binary_kernel_cubin_size=__kernel_name_size \
           --redefine-sym _binary_kernel_cubin_end=__kernel_name_end \
           kernel.cubin.o
   ```

2. **链接到 .so**（`codecache.py:2464`）：
   ```python
   obj_srcs = [wrapper_o, kernel_o, consts_o, *gpu_kernels_o, *cubins_o]
   so_builder = CppBuilder(name=output_name, sources=obj_srcs, ...)
   ```

3. **生成的 C++ wrapper 引用嵌入的 CUBIN**（`cpp_wrapper_gpu.py:189`）：
   ```cpp
   // 当 embed_kernel_binary=True 时
   kernel = loadKernel(
       __kernel_name_start,        // 嵌入 CUBIN 的起始地址
       "mangled_kernel_name",
       shared_mem
   );
   ```

### 3.3 文件式打包（embed_kernel_binary=False）

CUBIN 文件作为独立文件打包到输出目录：

```python
# cpp_wrapper_gpu.py:149-151
if not config.aot_inductor.embed_kernel_binary:
    V.graph.wrapper_code.additional_files.append(
        params["cubin_path"]  # 添加到额外文件列表
    )
```

生成的 C++ wrapper 通过文件路径加载：
```cpp
kernel = loadKernel(
    "/path/to/kernel.cubin",  // 文件路径
    "mangled_kernel_name",
    shared_mem,
    cubin_dir_
);
```

---

## 4. CUBIN 缓存机制

### 4.1 CudaKernelParamCache

```python
# codecache.py:1620
class CudaKernelParamCache:
    cache: dict[str, dict[str, Any]] = {}

    @classmethod
    def set(cls, key, params, cubin, bin_type, asm=None, asm_type=None):
        _, bin_path = write(cubin, bin_type, hash_type=bin_type, ...)
        params["cubin_path"] = bin_path  # 存储 CUBIN 文件路径
        params["asm"] = asm_path         # 存储汇编文件路径（用于多架构）
        cls.cache[key] = params
```

### 4.2 TritonBundler：FXGraphCache 集成

`TritonBundler` (`triton_bundler.py`) 负责将 Triton kernel artifacts 打包进 FXGraphCache：

```python
# triton_bundler.py:22-44
@dataclass
class TritonKernelArtifact:
    """Artifact for an individual kernel converted to bytes.
    Bytes could be a cubin, json, ttir, or ttgir."""
    filename: str
    payload: bytes

# 生命周期
begin_compile() → put(kernel_hash) [每编译一个 Triton kernel] → collect() → end_compile()
```

收集的内容：
- `.cubin` / `.hsaco` / `.spv`：编译后的二进制内核
- `.json`：内核元数据
- `.ttir` / `.ttgir`：Triton IR（用于多架构重编译）

---

## 5. 运行时内核加载

### 5.1 嵌入式 CUBIN 加载

```cpp
// device_op_overrides.cpp 或 cpp_wrapper_gpu 生成的代码
static inline CUfunction loadKernel(
        const void* start,  // __kernel_name_start 地址（.so 内嵌）
        const std::string &funcName,
        uint32_t sharedMemBytes) {
    CUmodule mod;
    CUDA_DRIVER_CHECK(cuModuleLoadData(&mod, start));  // 从内存加载
    CUDA_DRIVER_CHECK(cuModuleGetFunction(&func, mod, funcName.c_str()));
    ...
}
```

### 5.2 文件式 CUBIN 加载

```cpp
static inline CUfunction loadKernel(
        const char* filePath,
        const std::string &funcName,
        uint32_t sharedMemBytes,
        const char* cubin_dir) {
    // 从文件系统加载
    CUDA_DRIVER_CHECK(cuModuleLoad(&mod, filePath));
    ...
}
```

---

## 6. Triton Kernel 编译详细流程

```
torch.compile(model, backend='inductor')
    │
    ├─ GraphLowering.run(aot_mode=False)  [第一趟]
    │   └─ 识别 Triton kernel，触发 Python 执行
    │       └─ CachingAutotuner.precompile()
    │           └─ Triton JIT 编译 → CUBIN
    │               └─ CudaKernelParamCache.set(kernel_name, cubin)
    │
    └─ GraphLowering.run(aot_mode=True)  [第二趟]
        └─ 生成 C++ wrapper 代码
            └─ AotCodeCompiler.compile()
                ├─ 转换 CUBIN → .o（若 embed_kernel_binary=True）
                ├─ 链接 .so
                └─ 输出 model.so（含内嵌 CUBIN）
```

---

## 7. 关键配置项

| 配置 | 文件 | 默认值 | 说明 |
|------|------|--------|------|
| `embed_kernel_binary` | `config.py:1811` | `None`（AOTI standalone 时 `True`） | 是否将 CUBIN 嵌入 .so |
| `emit_multi_arch_kernel` | `config.py:1814` | `False` | 是否生成多架构 CUBIN（fatbin） |
| `use_static_cuda_launcher` | `config.py` | `False` | 是否使用静态 CUDA launcher |
| `bundle_triton_into_fx_graph_cache` | `config.py` | `None`（FBcode 默认 True） | 是否将 Triton bundler 集成到 FXGraphCache |

---

## 8. 验证脚本说明

| 脚本 | 功能 |
|------|------|
| `01_triton_kernel_inspect.py` | 检查模型中 Triton kernel 的使用情况 |
| `02_aoti_compile_and_inspect.py` | 执行 AOTI 编译，检查输出产物（CUBIN 嵌入情况） |
| `03_cubin_embed_verify.py` | 验证 CUBIN 是否被正确嵌入 .so |

---

## 9. Triton 算子在 FX graph 中的表现形式

### 9.1 核心发现：Triton 不直接出现在 FX graph

**结论先行：Triton 算子不能以 `triton.jit` 函数形式直接出现在 FX graph 中。**

源码证据（`torch/_higher_order_ops/triton_kernel_wrap.py:143-145`）：
```python
# We cannot put Triton Kernels into the FX graph as the graph nodes
# do not support arbitrary functions.
# Use a side table.
```

**原因**：FX graph 节点（`torch.fx.Node`）只支持 ATen 算子和已注册的 HigherOrderOperator，不支持任意的 Python 函数（包括 `triton.jit` 装饰的函数）。

### 9.2 Triton 如何进入 FX graph：HigherOrderOperator 机制

Triton 通过 `triton_kernel_wrapper_mutation` / `triton_kernel_wrapper_functional` 两个 HigherOrderOperator 进入 FX graph：

```
模型代码中的 triton.kernel[...] 调用
            ↓
    Dynamo 符号执行
            ↓
triton_kernel_wrapper_mutation HOP 被调用
            ↓
ProxyTorchDispatchMode 创建 FX 代理节点
            ↓
FX graph 中的 call_function 节点：
  op = "call_function"
  target = triton_kernel_wrapper_mutation
  args = {
    kernel_idx: int,           # KernelSideTable 索引
    grid: list[GridType],      # 计算网格
    kwargs: dict,              # 张量参数
    ...
  }
```

### 9.3 节点参数详解

| 参数 | 类型 | 说明 |
|------|------|------|
| `kernel_idx` | `int` | 指向 `KernelSideTable` 的索引，存储实际的 Triton kernel 对象 |
| `constant_args_idx` | `int` | 指向 `KernelSideTable` 中常量参数的索引 |
| `grid` | `list[GridType]` | 计算网格，可以是 `tuple[int, ...]` 或 `Callable[[dict], tuple]` |
| `kwargs` | `dict` | 张量和其他参数 |
| `tma_descriptor_metadata` | `dict` | TMA 描述符元数据（用于 Tensor Memory Access） |

### 9.4 Aten op vs Triton 在 FX graph 中的对比

| 维度 | Aten op | Triton 算子 |
|------|---------|-------------|
| **FX graph target** | `torch.ops.aten.mm.default` 等 | `triton_kernel_wrapper_mutation` |
| **节点 op** | `call_function` | `call_function` |
| **参数形式** | 直接的 tensor/args | 通过 `kernel_idx` 间接引用 |
| **Symbolic shape** | 通过 `node.meta['val']` 中的 `SymInt` 追踪 | 通过 `get_free_symbol_uses()` 收集 grid 中的符号 |

### 9.5 Symbolic shape 推导机制

#### Aten op 的 shape 推导
```
输入 tensor: f32[s0, 64]  (s0 是 sympy.Symbol)
    ↓
ProxyTensorMode 追踪
    ↓
node.meta['val'].shape 包含 SymInt
    ↓
输出 shape 从输入 shape 推导
```

#### Triton 的 shape 推导
关键代码（`torch/_inductor/ir.py:7089-7097`）：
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

**机制**：
1. `ExternKernel.get_free_symbol_uses()` 收集 kwargs 中的符号
2. `get_free_symbols(self.grid, unbacked_only)` 从 grid 函数中收集符号
3. 两者合并，确保 grid 中使用的符号都能被正确追踪

**关键点**：
- Grid 函数中的符号必须通过 kwargs 传入（如 `grid_fn(M, N)` 其中 M/N 来自 kwargs）
- 如果 grid 直接使用 SymInt，可以被追踪
- Triton codegen 在 Inductor IR 层面处理，不在 FX graph 层面

### 9.6 验证脚本说明

| 脚本 | 功能 |
|------|------|
| `01_triton_kernel_inspect.py` | 检查模型中 Triton kernel 的使用情况 |
| `02_aoti_compile_and_inspect.py` | 执行 AOTI 编译，检查输出产物（CUBIN 嵌入情况） |
| `03_cubin_embed_verify.py` | 验证 CUBIN 是否被正确嵌入 .so |
| `04_fx_graph_triton_analysis.py` | 分析 Triton 算子在 FX graph 中的表现形式（新增） |

---

## 10. 对 TorchDelegate 的含义

TorchDelegate 当前的定位是**不经过 `torch.compile`**，仅在 `torch.export` 层面操作。这意味着：

1. **Triton 算子不在 TorchDelegate 的处理范围内**：`torch.export.export()` 产生的图只包含 ATen 算子，不包含 Triton 内核。
2. **Triton 编译需要显式调用 `torch.compile`**：如果要支持 Triton 算子，用户需要先执行 `torch.compile(exported_program, backend='inductor')` 生成包含 Triton CUBIN 的 .so，再进行后续处理。
3. **TorchDelegate 无法替代 AOTI 的 Triton 编译**：两者在 `torch.compile` 阶段已经分叉。

如果 TorchDelegate 需要支持包含 Triton 算子的模型，设计上需要考虑：
- 在 Python 侧引入完整的 `torch.compile` 流程
- 或者在 C++ 侧实现 Triton runtime 加载机制

---

## 11. 参考来源

1. **PyTorch 源码**（pt2.10 环境）：
   - `torch/_inductor/codecache.py` — `AotCodeCompiler`, `CudaKernelParamCache`, `convert_cubin_to_obj`
   - `torch/_inductor/codegen/cpp_wrapper_gpu.py` — `CppWrapperGpu`, `loadKernel` 生成
   - `torch/_inductor/triton_bundler.py` — `TritonBundler` FXGraphCache 集成
   - `torch/_inductor/graph.py` — `GraphLowering` 两趟编译控制
   - `torch/_inductor/runtime/triton_heuristics.py` — `CachingAutotuner`
   - `torch/_inductor/config.py` — `embed_kernel_binary` 等配置

2. **PyTorch 官方文档**：
   - [AOTInductor 文档](https://docs.pytorch.org/docs/stable/torch.compiler_aot_inductor.html)
   - [torch.compile 文档](https://docs.pytorch.org/docs/stable/torch.compiler.html)

3. **GitHub**：
   - [PyTorch AOTInductor Triton 嵌入机制讨论](https://github.com/pytorch/pytorch/issues)
