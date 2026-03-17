# AOTI 编译内部机制分析

> 基于 PyTorch 2.9 源码（`torch/_inductor/`）分析

---

## 概述

AOTInductor（AOTI）是 PyTorch Inductor 的离线编译模式：将动态 FX 图降低为静态 C++ 代码，编译成 `.so` 文件，实现在无 Python 环境下部署推理。

核心过程分三阶段：

```
FX GraphModule
    ↓ GraphLowering（图降低）
Inductor IR（Buffer / Operation 树）
    ↓ Scheduler（调度 + 融合）
SchedulerNode 列表
    ↓ WrapperCodegen + 设备特定 Codegen
C++ / Python 源码
    ↓ AotCodeCompiler
.so 动态库
```

---

## 一、CPU / GPU 分离机制

### 1.1 设备检测：图级别，非节点级别

AOTI 的设备分离是**图级别（graph-level）**的，而非逐节点。`GraphLowering.run()` 执行过程中，每处理一个带设备属性的 node，就将其设备类型记录到 `self.device_types` 集合中。

图降低完成后，在 `GraphLowering.init_wrapper_code()` 中进行最终判定：

```python
# torch/_inductor/graph.py
def init_wrapper_code(self, ...):
    device_types = self.device_types.copy()
    device_types.discard("cpu")
    device_types.discard("meta")

    # 约束：CPU 之外最多只能有一种其他设备
    assert len(device_types) <= 1

    only_cpu = len(device_types) == 0
    self.device_type = "cpu" if only_cpu else device_types.pop()
```

**设计含义**：整张图只能有一个"主设备"（CPU 或 CUDA/XPU/MPS 等）。混合设备图需在上游（如 `torch.compile` 的分区 pass）先拆分。

### 1.2 Backend 注册：基于设备的三层分发

`torch/_inductor/codegen/common.py` 中定义了设备 → codegen 的映射表：

```python
@dataclass
class DeviceCodegen:
    scheduling: SchedulingConstructor       # 内核调度器
    wrapper_codegen: WrapperConstructor     # Python 包装器
    cpp_wrapper_codegen: WrapperConstructor # C++ 包装器（AOTI 用）
    fx_wrapper_codegen: WrapperConstructor  # FX 包装器
```

注册时按设备绑定三种包装器：

| 设备 | scheduling | cpp_wrapper_codegen |
|------|-----------|---------------------|
| `cpu` | `CppScheduling` / `HalideScheduling` | `CppWrapperCpu` |
| `cuda` | `CUDACombinedScheduling` | `CppWrapperGpu` |
| `xpu` | `XPUScheduling` | `CppWrapperGpu` |
| `mps` | `MPSScheduling` | `CppWrapperMps` |

`get_wrapper_codegen_for_device()` 根据 `device_type` 和 `cpp_wrapper` 标志选取正确的类：

```python
def get_wrapper_codegen_for_device(device, cpp_wrapper=False, fx_wrapper=False):
    wrapper_codegen_obj = device_codegens[device]
    if cpp_wrapper:
        return wrapper_codegen_obj.cpp_wrapper_codegen
    ...
```

**设计含义**：设备与 codegen 解耦，新设备只需调用一次 `register_backend_for_device()` 即可接入，不需要修改主流程。

### 1.3 CUDA 两趟编译

GPU 上，Triton kernel 需先运行一次 Python 版本完成 autotune，才能生成最终 C++ wrapper：

```
Pass 1（cpp_wrapper=False）:
    运行 Python 版本 → Triton autotune → CUBIN 缓存

Pass 2（cpp_wrapper=True）:
    清空 IR 状态 → 重新 codegen → C++ 代码引用已 autotune 的 CUBIN
```

CPU 只需一趟。

---

## 二、ATen Fallback 机制

### 2.1 Lowering 注册中心

所有支持的 ATen op 通过 `@register_lowering` 装饰器注册到全局字典 `lowerings`：

```python
# torch/_inductor/lowering.py
@register_lowering(torch.ops.aten.add.Tensor)
def lower_add(a, b):
    return Pointwise.create(...)   # 返回 Inductor IR 节点
```

`lowerings` 是一个 `{op_overload → lowering_fn}` 字典，op 到 Inductor IR 的翻译完全由此字典驱动。

### 2.2 Fallback 触发路径

`GraphLowering.call_function()` 处理每个 FX `call_function` 节点时，若 op 不在 `lowerings` 中：

```
1. 在 FALLBACK_ALLOW_LIST 中？
   → make_fallback(target, warn=False)

2. config.implicit_fallbacks = True（默认）？
   → 根据 layout constraint 创建 fallback lowering

3. 存在 decomposition？
   → 抛出 MissingOperatorWithDecomp（错误：应先走 decomp）

4. 否则
   → 抛出 MissingOperatorWithoutDecomp
```

### 2.3 FallbackKernel：Fallback 的 IR 表示

`make_fallback()` 向 `lowerings` 中注入一个 `fallback_handler`，它把不支持的 op 包裹为 `FallbackKernel`（继承自 `ExternKernelAlloc`）：

```python
# torch/_inductor/ir.py
class FallbackKernel(ExternKernelAlloc):
    """
    对 Inductor 不直接支持的算子的封装。
    支持：functional ops、view ops、可自动功能化的 inplace ops。
    """
    op_overload: _OpOverloads
    unflatten_args: Callable
    alias_names: list[str]
    mutation_names: list[str]
```

FallbackKernel 在 codegen 阶段会被直接翻译为**调用原始 ATen 算子**：

| Wrapper 类型 | 生成代码 |
|-------------|---------|
| Python wrapper | `torch.ops.aten.op_name(args, kwargs)` |
| C++ wrapper | `at::_ops::op_name::call(args, kwargs)` |

### 2.4 ExternKernel 系列类

```
ExternKernel（基类）
├── ExternKernelAlloc        ← 自行分配输出内存
│   ├── FallbackKernel       ← 通用 ATen fallback
│   ├── TorchExternKernel    ← torch.* 命名空间的 op
│   └── TritonLibCallKernel  ← Triton 库函数调用
└── ExternKernelOut          ← 输出写入已分配 buffer
```

**ExternKernel 类族共同特征**：不经过 Inductor 的 loop-level IR 降低，直接在生成代码中发出函数调用。

---

## 三、核心类及其作用

### 3.1 图降低层

| 类 | 文件 | 作用 |
|----|------|------|
| `GraphLowering` | `graph.py` | 继承 `torch.fx.Interpreter`，逐节点执行 FX 图降低为 Inductor IR；管理 `device_types`、`buffers`、`operations`；控制 `aot_mode`/`cpp_wrapper` 标志 |
| `lowerings` dict | `lowering.py` | op → 降低函数的全局注册表；miss 时触发 fallback |

`GraphLowering.run()` 是整个 lowering 的入口，内部调用 `fx.Interpreter.run()`，逐节点调用 `call_function()` → 查 `lowerings` 表 → 生成 IR 节点。

### 3.2 IR 节点层

| 类 | 作用 |
|----|------|
| `InputBuffer` | 图输入张量 |
| `ComputedBuffer` | 任意计算结果（包含 `data: Loops`，描述 loop 逻辑） |
| `ConstantBuffer` | 常量权重 |
| `Pointwise` | 逐元素操作的 loop IR |
| `Reduction` | 规约操作的 loop IR |
| `FallbackKernel` | 不支持的 ATen op，直接调用原始算子 |
| `ExternKernelOut` | 有明确输出 buffer 的外部 kernel |

### 3.3 调度层

| 类 | 作用 |
|----|------|
| `Scheduler` | 将 IR Operation 列表转化为 SchedulerNode，执行 kernel 融合（pointwise 融合、reduction 融合），然后逐节点调用设备特定 codegen |
| `SchedulerNode` | 对应一个未融合或融合后的 kernel |
| `FusedSchedulerNode` | 多个 SchedulerNode 融合后的视图 |
| `ExternKernelSchedulerNode` | 对应 ExternKernel / FallbackKernel，直接发出函数调用，不生成 loop kernel |

### 3.4 代码生成层

| 类 | 适用场景 | 作用 |
|----|---------|------|
| `PythonWrapperCodegen` | 普通 `torch.compile` | 生成调用内核的 Python 胶水代码 |
| `CppWrapperCpu` | AOTI + CPU | 生成调用 ATen C++ 的 wrapper |
| `CppWrapperCpuArrayRef` | AOTI + CPU + 栈分配 | 同上，支持栈上 tensor |
| `CppWrapperGpu` | AOTI + CUDA/XPU | 生成调用 Triton CUBIN 的 C++ wrapper |
| `TritonKernel` | CUDA | 生成 Triton Python kernel 代码 |
| `CppKernel` | CPU | 生成向量化 C++ kernel 代码 |

### 3.5 编译层（AOTI 专属）

| 类/函数 | 作用 |
|--------|------|
| `AotCodeCompiler.compile()` | 接收 C++ wrapper 源码 + kernel 源码，调用系统编译器（gcc/clang/nvcc）生成 `.so` |
| `AOTInductorModel`（C++ runtime） | `.so` 中导出的推理入口类 |
| `ExternKernelNode` | 序列化 FallbackKernel 元数据，供 `.so` 运行时重建 ATen dispatch |

---

## 四、关键设计思想

### 4.1 Lowering 表驱动 + 自动 Fallback

Inductor 的 op 支持完全由 `lowerings` 字典驱动，而非 if-else 分支链。支持新 op = 注册一个函数，不支持的 op 自动滑入 `FallbackKernel`，调用原始 ATen。

这使得 Inductor 能在"部分支持"状态下正确运行：已支持的 op 走融合编译路径获得加速，未支持的 op 透传给 ATen，行为正确但无加速。

### 4.2 设备与 Codegen 解耦（注册制）

设备到 codegen 的映射通过 `register_backend_for_device()` 在模块初始化时一次性绑定，主流程（`GraphLowering`、`Scheduler`）完全不知道具体设备的 codegen 逻辑。新设备（如 NPU）理论上只需实现三个 `WrapperConstructor` 并注册即可接入。

### 4.3 图级设备 vs. 节点级算子

设备分离是**图级别的关切**（决定用哪个 codegen backend），而 fallback 是**算子级别的关切**（决定单个 op 是走 Inductor loop IR 还是直接调 ATen）。两者正交，互不干扰。

混合设备的场景（如 CPU + CUDA）在 AOTI 中通过上游图分区（每个子图单一设备）处理，而非在 Inductor 内部处理。

### 4.4 两趟编译解决 GPU Autotune 与静态代码的矛盾

Triton kernel 的最优 tile size / block size 需要在真实输入上运行才能确定，而 AOTI 需要在编译期冻结这些参数。两趟编译的设计优雅地解决了这个矛盾：第一趟用 Python 运行一次"热身"完成 autotune，第二趟再用记录好的参数生成静态 C++ 代码。

### 4.5 ExternKernel 作为边界层

`ExternKernel` 系列类是 Inductor 编译世界和 ATen dispatch 世界的边界。在 IR 层，它是一个普通节点；在 codegen 层，它直接发出 `at::_ops::op::call(...)` 或 `torch.ops.aten.op(...)` 调用，不经过 loop 融合。这让 Inductor 可以安全地包含任意 ATen op，而不需要每个 op 都写 lowering。

---

## 参考文件

| 文件 | 作用 |
|------|------|
| `torch/_inductor/compile_fx.py` | 编译入口、`fx_codegen_and_compile()`、AOTI 编译路径 |
| `torch/_inductor/graph.py` | `GraphLowering`、设备检测、两趟编译 |
| `torch/_inductor/lowering.py` | `register_lowering`、`make_fallback`、`fallback_handler` |
| `torch/_inductor/ir.py` | 所有 IR 类：`FallbackKernel`、`ExternKernel`、`Pointwise` 等 |
| `torch/_inductor/codegen/common.py` | `DeviceCodegen`、`register_backend_for_device` |
| `torch/_inductor/codegen/wrapper.py` | `PythonWrapperCodegen` 及 C++ 变体 |
| `torch/_inductor/scheduler.py` | `Scheduler`、kernel 融合、设备 codegen 分发 |
| `torch/_inductor/codecache.py` | `AotCodeCompiler.compile()`，`.so` 生成 |
