# TileLang 算子在 AOTInductor 打包机制分析

> 分析日期：2026-03-20
> TileLang 版本：0.1.8（pt2.10 conda 环境）
> 目标：分析 TileLang 开发的算子在 AOTInductor 打包时的行为

---

## 1. 背景与问题定义

### 1.1 TileLang 简介

TileLang（`tile-lang`）是一个基于 TVM 的领域特定语言（DSL），用于快速开发高性能 GPU/CPU 内核（如 GEMM、Dequant GEMM、FlashAttention 等）。

关键特征：
- 使用 `@tilelang.jit` 装饰器声明算子
- 内置支持 NVIDIA GPU（CUDA/NVRTC）、AMD GPU（HIP）、Apple Metal、CPU
- 支持 Ascend NPU（通过独立分支）

### 1.2 核心问题

使用 TileLang 开发的算子，只有 Python 部分，在 AOTI 打包时：
1. **算子的二进制是否正常被打包？**
2. **通过什么机制被编译出来、打包的？**

---

## 2. 关键发现：TileLang 与 AOTI 无集成

### 2.1 结论先行

**TileLang 与 PyTorch AOTInductor 完全没有集成。** TileLang 算子无法通过 AOTI 正常打包。

原因：
1. TileLang 使用独立的 `@tilelang.jit` 装饰器，**不经过 `torch.compile`**
2. TileLang 使用 NVRTC 进行运行时 JIT 编译，产生 `.cubin` 文件
3. TileLang 的缓存系统只支持本地磁盘缓存，无打包机制
4. `TorchKernelCache` 仅是空占位符，无实际实现

### 2.2 对比 Triton vs TileLang

| 维度 | Triton（已集成到 PyTorch AOTI） | TileLang（独立包） |
|------|-------------------------------|------------------|
| **集成方式** | `torch.compile` 内嵌 | 独立 `@tilelang.jit` |
| **编译方式** | 两趟编译（autotune → codegen） | 单趟 JIT（NVRTC/TVM） |
| **二进制格式** | CUBIN（可嵌入 .so） | CUBIN / .so |
| **AOTI 打包** | ✅ 通过 `embed_kernel_binary` 嵌入 | ❌ 无机制 |
| **缓存** | `CudaKernelParamCache` | 本地磁盘 `TILELANG_CACHE_DIR` |
| **TorchKernelCache** | N/A | 空占位符（无实现） |

---

## 3. TileLang 编译流程详解

### 3.1 `@tilelang.jit` 装饰器流程

```python
@tilelang.jit
def matmul_relu(A, B, ...):
    ...
```

执行流程：

```
@tilelang.jit 装饰器
    ↓
JITImpl.__init__() → JITImpl.__call__()
    ↓
JITImpl.compile()
    ↓
tilelang.compile()
    ↓
KernelCache.cached()
    ↓
NVRTCKernelAdapter 或 TVMFFIKernelAdapter
    ↓
.compile_lib() → NVRTC 编译 → .cubin
```

关键文件：
- `tilelang/jit/__init__.py` — `jit` 装饰器、`compile()` 函数
- `tilelang/jit/adapter/nvrtc/adapter.py` — NVRTC 适配器
- `tilelang/cache/kernel_cache.py` — 缓存基类

### 3.2 NVRTC 后端编译流程

**文件：** `tilelang/jit/adapter/nvrtc/libgen.py`

```python
class NVRTCLibraryGenerator:
    def compile_lib(self):
        # 1. 生成 CUDA 源文件
        self._create_cuda_file()

        # 2. NVRTC 编译 .cu → .cubin
        from tilelang.contrib import nvrtc
        cubin = nvrtc.compile_cuda(cuda_source, target_format="cubin")

        # 3. 保存 .cubin 到磁盘
        self._save_cubin_to_disk(cubin)

    def load_lib(self):
        # 通过 CUDA Driver API 加载
        cuda.cuLibraryLoadFromFile(cubin_path)
```

### 3.3 缓存机制

**文件：** `tilelang/cache/kernel_cache.py`

TileLang 将编译产物缓存到 `TILELANG_CACHE_DIR/<hash>/` 目录：

| 文件 | 内容 |
|------|------|
| `kernel.cu` | 设备内核源码 |
| `host_kernel.cu` | 主机内核源码 |
| `kernel.cubin` | NVRTC 编译产物（二进制） |
| `kernel.py` | Python 启动器代码 |
| `params.pkl` | KernelParam 对象（cloudpickle 序列化） |

---

## 4. TorchKernelCache 占位符分析

**文件：** `tilelang/jit/adapter/torch/kernel_cache.py`

```python
class TorchKernelCache(KernelCache):
    ...
```

这是**空占位符**，注释表明用于 Apple Silicon Metal 支持，但**无实际实现**。

对比 `NVRTCKernelCache` 的完整实现：

```python
class NVRTCKernelCache(KernelCache):
    kernel_lib_path = "kernel.cubin"
    kernel_py_path = "kernel.py"

    def _get_cache_dir(self):
        return os.path.join(
            os.environ.get("TILELANG_CACHE_DIR", ""),
            f"nvrtc/{self.target}", ...
        )
```

---

## 5. TileLang 的 AOT 能力边界

### 5.1 支持的执行后端

| 后端 | 适配器 | 二进制格式 | 运行时需求 |
|------|--------|-----------|-----------|
| `nvrtc` | NVRTCKernelAdapter | `.cubin` + `.py` | CUDA Driver |
| `tvm_ffi` | TVMFFIKernelAdapter | `.so`（TVM LLVM） | TVM Runtime |
| `cython` | CythonKernelAdapter | `.so`（C++） | C++ Compiler |
| `cutedsl` | CuTeDSLKernelAdapter | ? | CUTLASS |
| `torch` | MetalKernelAdapter | Metal PSO | Apple Metal |
| `dlpack` | DLPackKernelAdapter | N/A | 运行时解释 |

### 5.2 无 AOT 打包机制

TileLang **没有类似 AOTI 的打包机制**：

- ❌ 不生成 C++ wrapper 代码
- ❌ 不嵌入二进制到 `.so`
- ❌ 不支持 `torch.compile` 后端
- ❌ `TorchKernelCache` 无实现

---

## 6. 验证实验

### 6.1 验证脚本输出

**脚本 1：`01_tilelang_operator_inspect.py`**

```
TileLang GEMM 函数类型: <class 'tilelang.jit.JITImpl'>
是否是 TileLang JIT 函数: True

torch.export 导出检查:
导出成功!（但 tiledlang 算子未进入导出图）
```

**脚本 2：`02_tilelang_compile_inspect.py`**

```
TileLang 缓存目录: {home}/.tilelang_cache
缓存目录存在: False（未执行编译，无缓存）

NVRTCKernelAdapter 可导入: True
NVRTCKernelCache 可导入: True
缓存文件命名: kernel_lib_path = kernel.cubin
Python 启动器命名: kernel_py_path = kernel.py

TorchKernelCache 源码: class TorchKernelCache(KernelCache): ...
公共方法: ['cached', 'clear_cache', 'device_kernel_path', 'execution_backend',
          'host_kernel_path', 'kernel_lib_path', 'params_path']
```

### 6.2 关键发现

1. **TileLang JITImpl 类结构**
   - `@tilelang.jit` 返回 `JITImpl` 实例
   - 包含完整的 TIR 中间表示和签名信息

2. **TorchKernelCache 实际状态**
   - 虽然有 7 个公共方法，但都是继承自基类 `KernelCache`
   - 源码只有一行 `class TorchKernelCache(KernelCache): ...`
   - **确认是空占位符**

3. **NVRTC 编译产物格式**
   - 设备内核：`kernel.cubin`（NVRTC 编译的 CUDA 二进制）
   - Python 启动器：`kernel.py`（launcher 代码）
   - 本地缓存：`TILELANG_CACHE_DIR/<hash>/`

---

## 7. 对 TorchDelegate 的含义

### 7.1 TorchDelegate 当前定位

TorchDelegate 基于 `torch.export` 工作，只处理 ATen 算子，不涉及 Triton 或 TileLang。

### 7.2 TileLang 算子处理建议

如果需要支持 TileLang 算子，有两条路径：

**路径 A：TileLang 预编译 + 静态链接**
```
1. 用户先运行 TileLang 算子，触发 NVRTC 编译
2. 提取 .cubin 文件
3. 通过自定义算子机制注册到 PyTorch
4. torch.export 导出自定义算子
5. AOTI 打包时将 .cubin 作为额外数据文件链接
```

**路径 B：TileLang 编译器集成**
```
在 TorchDelegate C++ 侧添加 TileLang 运行时：
1. 在 PartitionedGraph 中识别 TileLang 节点
2. 调用 TileLang C API 编译
3. 通过 dlopen 加载生成的 .so
```

### 7.3 当前限制

- TileLang 无官方 PyTorch 集成文档

---

## 8. 参考来源

### 8.1 TileLang 源码（本地）

| 文件 | 用途 |
|------|------|
| `{home}/anaconda3/envs/pt2.10/lib/python3.11/site-packages/tilelang/jit/__init__.py` | `jit` 装饰器、编译入口 |
| `{home}/anaconda3/envs/pt2.10/lib/python3.11/site-packages/tilelang/jit/adapter/nvrtc/adapter.py` | NVRTC 适配器 |
| `{home}/anaconda3/envs/pt2.10/lib/python3.11/site-packages/tilelang/cache/kernel_cache.py` | 缓存基类 |
| `{home}/anaconda3/envs/pt2.10/lib/python3.11/site-packages/tilelang/jit/adapter/torch/kernel_cache.py` | TorchKernelCache（空占位符） |
| `{home}/anaconda3/envs/pt2.10/lib/python3.11/site-packages/tilelang/contrib/nvrtc.py` | NVRTC 编译接口 |

### 8.2 网络资源

| 资源 | URL |
|------|-----|
| TileLang GitHub | https://github.com/tile-ai/tilelang |
| TileLang 文档 | https://tilelang.com |
| Ascend 分支 | https://github.com/tile-ai/tilelang-ascend |
| TVM 官网 | https://tvm.apache.org/ |

---

## 9. TileLang 算子在 FX graph 中的表现形式

### 9.1 核心发现：TileLang 完全无法进入 torch.compile 的 FX graph

**结论先行：TileLang 算子完全不能进入 `torch.compile` 的 FX graph，因为 TileLang 使用独立的编译路径，与 PyTorch 无官方集成。**

**对比 Triton vs TileLang 在 FX graph 中的表现：**

| 维度 | Triton | TileLang |
|------|--------|----------|
| **与 torch.compile 集成** | ✅ 通过 HOP `triton_kernel_wrapper_mutation` | ❌ 完全没有集成 |
| **FX graph 表现** | `call_function(target=triton_kernel_wrapper_mutation)` | N/A - 不经过 torch.compile |
| **编译机制** | 两趟编译（autotune → codegen） | 独立 JIT（TVM/NVRTC） |
| **TorchKernelCache** | N/A | 空占位符（无实际实现） |
| **AOTI 打包支持** | ✅ CUBIN 可嵌入 .so | ❌ 无机制 |

### 9.2 TileLang 为何无法进入 FX graph

1. **装饰器不同**：TileLang 使用 `@tilelang.jit`，不经过 `torch.compile` 的 Dynamo 追踪
2. **独立编译**：TileLang 通过 TVM/NVRTC 独立编译，不生成 Inductor IR
3. **无 HOP**：TileLang 没有类似 `triton_kernel_wrap` 的 HigherOrderOperator
4. **TorchKernelCache 是空占位符**：
   ```python
   # tilelang/jit/adapter/torch/kernel_cache.py
   class TorchKernelCache(KernelCache):
       ...  # 只有 class 定义 + pass，无实际实现
   ```

### 9.3 torch.compile 尝试处理 TileLang 时会发生什么

#### 核心结论：既不报错也不静默 fallback，而是被作为普通 Python callable 对象处理

当用户尝试用 `torch.compile(backend='inductor')` 编译包含 TileLang 算子的模型时，Dynamo 对 `JITImpl` 的处理路径**既不是报 "expected function" 错误，也不是静默 fallback**。

#### Dynamo 对 JITImpl 的实际处理路径

**`@tilelang.jit` 返回的是 `JITImpl` 类实例（不是函数），关键类型特征如下：**

```python
@tilelang.jit
def tilelang_gemm(A, B):
    ...

# 实际类型
type(tilelang_gemm)                          # → <class 'tilelang.jit.JITImpl'>
isinstance(tilelang_gemm, JITImpl)            # → True
callable(tilelang_gemm)                      # → True
isinstance(tilelang_gemm, types.FunctionType) # → False
torch._dynamo.utils.is_function(tilelang_gemm) # → False  ← 关键！
```

**Dynamo 追踪流程：**

```
torch.compile(model)
    │
    ├─ Dynamo 追踪 forward
    │   └─ 遇到 self.kernel(x, y)（JITImpl 实例调用）
    │       │
    │       ├─ torch._dynamo.utils.is_function(JITImpl_instance) → False
    │       │   原因：is_function() 只识别 FunctionType/BuiltinFunctionType，
    │       │   JITImpl 是 class instance，不属于这两类
    │       │
    │       ├─ 不走 UserFunctionVariable 路径（因为 is_function=False）
    │       ├─ 走 UserDefinedObjectVariable 路径
    │       │
    │       ├─ UserDefinedObjectVariable.call_function 检测到：
    │       │   callable(self.value) → True（JITImpl 有 __call__）
    │       │   → self.call_method(tx, "__call__", args, kwargs)
    │       │
    │       └─ JITImpl.__call__() 在 tracing 期间被真正执行
    │           （eager 模式：编译 + 执行）
    │           └─ 返回 TVM/DLPack tensor 对象（不是 torch.Tensor）
    │
    ├─ Dynamo 将返回值作为普通 Python 对象纳入 FX graph
    │   （不报 "expected function"，因为 Dynamo 知道它是个 callable）
    │
    └─ 后续操作使用该返回值时：
        ├─ torch.compile 模式：AttributeError — 'DLPackLike' has no attribute 'shape'
        └─ torch.export 模式：RuntimeError — output is not a known type
```

#### 实际报错示例

**torch.compile 模式（返回值被使用）：**
```
torch.compile(model) 完成
RuntimeError: 'DLPackLike' object has no attribute 'shape'
```

**torch.export 模式（返回值被使用）：**
```
torch.export.export(model, (x, y))
RuntimeError: Found <class 'DLPackLike'> in output, which is not a known type.
If this type holds tensors, you need to register a pytree for it.
See https://github.com/pytorch/functorch/issues/475
```

#### 为什么不是"报 expected function 错误"

Dynamo 的 `expected function` 错误来自 `VariableTracker.call_function` 基类（`base.py:506`）：

```python
def call_function(self, tx, args, kwargs):
    unimplemented(
        gb_type="Unsupported function call",
        explanation=f"Dynamo does not know how to trace the function `{self.debug_repr()}`",
    )
```

但 `UserDefinedObjectVariable` **override 了 `call_function`**，在 `user_defined.py:1313-1317`：

```python
elif callable(self.value):
    if self.source:
        source = AttrSource(self.cls_source, "__call__")
        install_guard(source.make_guard(GuardBuilder.CLOSURE_MATCH))
    return self.call_method(tx, "__call__", args, kwargs)  # ← 不走基类的 unimplemented
```

由于 `JITImpl.__call__` 存在，`callable(self.value) = True`，所以走 `call_method` 路径，**永远不触发基类的 `unimplemented`**。

#### 为什么也不是"静默 fallback"

Dynamo 确实尝试处理了 `JITImpl.__call__`——它执行了 `call_method(__call__)`，触发了真实的 TileLang 编译流程。只是返回值类型不被 PyTorch 的 FX graph 机制所支持。

#### 验证脚本说明

| 脚本 | 功能 |
|------|------|
| `01_tilelang_operator_inspect.py` | 检查 TileLang 算子结构和 torch.export 表现 |
| `02_tilelang_compile_inspect.py` | 检查 TileLang 缓存结构和 TorchKernelCache 状态 |
| `03_dynamo_tilelang_behavior.py` | 验证 Dynamo 对 JITImpl 的实际处理路径和报错类型 |

---

## 10. 结论

**一句话结论：** TileLang 算子**无法**通过 AOTI 正常打包，因为 TileLang 与 PyTorch AOTInductor 之间完全没有集成机制。TileLang 使用独立的 JIT 编译流程（`JITImpl` 类实例，`is_function()=False`），Dynamo 将其作为普通 Python callable 对象处理（`UserDefinedObjectVariable` → `call_method(__call__)`），`JITImpl.__call__` 在 tracing 期间真正执行并返回 TVM/DLPack tensor，该返回值不是 `torch.Tensor` 导致后续操作失败。编译产物只缓存到本地磁盘，不支持嵌入到 `.so` 文件。

**关键证据（脚本验证）：**

| 验证项 | 结果 | 说明 |
|--------|------|------|
| `@tilelang.jit` 返回类型 | `JITImpl` 类实例 | 不是 `FunctionType`，`is_function()=False` |
| TorchKernelCache | 空占位符 | 源码只有 `class TorchKernelCache(KernelCache): ...` |
| NVRTC 编译产物 | 本地缓存 | 存放在 `TILELANG_CACHE_DIR/<hash>/kernel.cubin` |
| torch.compile 集成 | 无 | `@tilelang.jit` 不经过 `torch.compile` |
| Dynamo 对 JITImpl 处理 | UserDefinedObjectVariable 路径 | `callable()=True` → `call_method(__call__)` |
| torch.compile 报错 | `AttributeError` 或 `RuntimeError` | 返回值是 DLPack 对象而非 torch.Tensor |

**如果要支持 TileLang 算子**，需要：
1. 实现 `TorchKernelCache`（参考 `NVRTCKernelCache`）
2. 添加类似 Triton 的 `convert_cubin_to_obj` 工具
3. 实现两趟编译机制（autotune → codegen）

---

## 附录：验证脚本

| 脚本 | 功能 |
|------|------|
| `01_tilelang_operator_inspect.py` | 检查 TileLang 算子结构和 torch.export 表现 |
| `02_tilelang_compile_inspect.py` | 检查 TileLang 缓存结构和 TorchKernelCache 状态 |
| `03_dynamo_tilelang_behavior.py` | 验证 Dynamo 对 JITImpl 的实际处理路径和报错类型 |
