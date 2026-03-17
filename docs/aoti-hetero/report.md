# AOTI CPU/GPU 异构模型展开分析

> 分析日期：2026-03-17
> PyTorch：2.x（torch.export API）
> 目标：深入分析 `torch.export` 在 CPU/GPU 异构脚本中直接导出 EP 时，JSON 里 CPU-GPU 交接处的行为

---

## 1. 背景 & 问题定义

在 AOTInductor（AOTI）工作流中，用户可以编写显式跨设备的模型：

```python
class HeteroModel(torch.nn.Module):
    def forward(self, x, w):
        out_cpu = torch.mm(x, w)       # CPU 矩阵乘法
        out_gpu = out_cpu.cuda()       # H2D 拷贝
        out_relu = torch.relu(out_gpu) # GPU relu
        out_back = out_relu.cpu()      # D2H 拷贝
        return out_back
```

使用 `torch.export.export()` 导出时（**不做 `torch.compile` 编译**），核心问题是：

1. **H2D / D2H 拷贝动作是否进入导出图（ExportedProgram / EP）？以何种 op 出现？**
2. **CUDA 流同步是否在模型图中？**

---

## 2. 实验环境

| 项目 | 内容 |
|------|------|
| 框架 | PyTorch 2.x（含 `torch.export` 稳定 API） |
| 导出 API | `torch.export.export()` → `ExportedProgram` |
| 序列化 | `torch.export.save()` → `.pt2`（zip 格式，含 `model.json`） |
| 目标模型 | CPU mm → H2D → GPU relu → D2H |
| 分析工具 | FX 图节点遍历、`zipfile` 解包 JSON、stream 探针对比 |

---

## 3. EP JSON 中的 CPU-GPU 边界行为

### 3.1 H2D / D2H 拷贝：`aten.to.dtype_layout` 节点

**结论：拷贝动作确实进入导出图。**

当 `torch.export.export()` 追踪跨设备模型时，`.cuda()` 和 `.cpu()` 调用被符号执行，转换为 `aten.to.dtype_layout` 节点插入 FX 图中。

**FX 图节点示例（`ep.graph.print_readable()` 输出）：**

```
# CPU 矩阵乘法
mm: f32[4, 4] = torch.ops.aten.mm.default(x, w)

# H2D 拷贝（.cuda()）→ aten.to.dtype_layout
to_1: f32[4, 4] = torch.ops.aten.to.dtype_layout(mm,
    dtype=torch.float32,
    layout=torch.strided,
    device=device(type='cuda', index=0))   # ← device 参数标识目标设备

# GPU relu
relu: f32[4, 4] = torch.ops.aten.relu.default(to_1)

# D2H 拷贝（.cpu()）→ aten.to.dtype_layout
to_2: f32[4, 4] = torch.ops.aten.to.dtype_layout(relu,
    dtype=torch.float32,
    layout=torch.strided,
    device=device(type='cpu'))              # ← device='cpu' 标识回迁
```

**`model.json` 中对应的 JSON 节点结构（序列化后）：**

```json
{
  "op": "call_function",
  "name": "to_1",
  "target": "aten.to.dtype_layout",
  "args": ["mm"],
  "kwargs": {
    "dtype": "torch.float32",
    "layout": "torch.strided",
    "device": "cuda:0",
    "pin_memory": false
  },
  "meta": {
    "val": { "dtype": "torch.float32", "device": "cuda:0", "shape": [4, 4] }
  }
}
```

**关键字段说明：**

| 字段 | 含义 |
|------|------|
| `target` | `aten.to.dtype_layout`，统一表示设备/dtype/layout 转换 |
| `kwargs.device` | 目标设备；`cuda:0` = H2D，`cpu` = D2H |
| `meta.val.device` | 节点输出张量的设备（与 kwargs.device 一致） |

**识别方法（C++ 分区器中）：**

```cpp
bool is_device_transfer(const torch::jit::Node* node) {
    // target 检查
    if (node->kind() == c10::Symbol::fromQualString("aten::to")) {
        auto device_attr = node->get<c10::Device>(c10::attr::device);
        if (device_attr.has_value()) {
            return true;  // 有显式 device 参数 = 设备迁移节点
        }
    }
    return false;
}
```

> **官方依据 1**
> 来源：[PyTorch torch.export 官方文档](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/export.html)
> 原文：
> > "The graph contains only `torch.ops.aten` operators found [here](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/native_functions.yaml) and custom operators."

> **官方依据 2**
> 来源：[GitHub Issue #121761 — ExportedProgram device transfer](https://github.com/pytorch/pytorch/issues/121761)
> 原文（Angela Yi）：
> > "we burn in the 'cpu' device into one of the ops in the exported program, so doing gm.to('cuda') doesn't exactly work"
>
> 图节点结构示例（原 issue 中）：
> > `%zeros : [num_users=1] = call_function[target=torch.ops.aten.zeros.default](args = ([1, 1, 40],), kwargs = {dtype: torch.float32, device: cpu, pin_memory: False})`
>
> 含义：device 参数被静态 hardcoded 进图节点的 kwargs，与本报告实验观察完全吻合。

> **官方依据 3**
> 来源：[GitHub Issue #84265 — `to.dtype_layout` Python binding](https://github.com/pytorch/pytorch/issues/84265)
> 原文：
> > "torch.Tensor.to.dtype_layout overload is not available in Python"
> > "python bindings for `to()` don't go through codegen - they're hardcoded in the template"
>
> 含义：`aten.to.dtype_layout` 是真实存在的 ATen 算子 overload，在图中可见，但 Python 层无直接绑定，只能通过 `.cuda()` / `.cpu()` 等高层接口间接触发。

### 3.2 辅助节点：`aten._assert_tensor_metadata.default`

在某些 PyTorch 版本中，`torch.export` 会在设备迁移节点附近插入元数据断言节点：

```
_assert_tensor_metadata_1 = torch.ops.aten._assert_tensor_metadata.default(
    to_1, dtype=torch.float32, device=device(type='cuda', index=0), size=[4, 4])
```

这是编译时校验机制，确保运行时张量的 device/dtype/shape 与导出时一致。**不是计算节点，不产生输出张量。**

### 3.3 `aten._to_copy` 不出现在导出图中

`aten._to_copy` 是 `aten.to` 的一个**分解（decomposition）形式**，仅在以下场景出现：

- `torch.compile` + Inductor 分解 passes 之后
- 显式调用 `torch._decomp.decompositions` 的情况

在 `torch.export.export()` 直接导出（不走 Inductor）的情况下，**导出图保持 `aten.to.dtype_layout` 的高层表示**，不会分解为 `_to_copy`。

> **官方依据**
> 来源：[PyTorch torch.export 官方文档 — IR 层级说明](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/export.html)
> 原文（三级 IR 分解链）：
> > Training IR (~3000 operators) → Inference IR via `run_decompositions(decomp_table={})` (~2000 operators) → Core ATen IR via `run_decompositions(decomp_table=None)` (~180 operators)
>
> 含义：`torch.export.export()` 默认产生 Training IR（约 3000 个算子），`aten.to.dtype_layout` 属于这一层；`aten._to_copy` 是更深层分解（Core ATen IR）后的形式，仅在显式调用 `run_decompositions()` 或 Inductor 编译时出现，不在默认导出图中。

---

## 4. CUDA 流同步行为

### 4.1 同步不在图内

**结论：流同步语义不进入 `torch.export` 的导出图。**

验证实验（详见 `scripts/03_stream_sync_probe.py`）：

```python
class ModelWithSync(torch.nn.Module):
    def forward(self, x, w):
        out_cpu = torch.mm(x, w)
        out_gpu = out_cpu.cuda()
        torch.cuda.synchronize()   # 显式同步 ← 探针
        out_relu = torch.relu(out_gpu)
        out_back = out_relu.cpu()
        return out_back
```

导出后对比 `ModelNoSync` 和 `ModelWithSync` 的 FX 图节点：

**结果：两图节点列表完全相同，`synchronize` 不出现在任何节点的 target 中。**

原因分析：

1. `torch.cuda.synchronize()` 是 Python 侧运行时函数，不是 ATen 算子。
2. `torch.export` 的 symbolic tracing 只捕获 ATen 算子调用，运行时函数被静默跳过。
3. `torch.cuda.current_stream().query()` 同理——返回运行时状态，不构成计算图节点。

> **官方依据 1**
> 来源：[PyTorch torch.export 官方文档](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/export.html)
> 原文（无 Python 语义）：
> > "There are no Python semantics within the graph. Submodules from the original programs are inlined to form one fully flattened computational graph."
>
> 原文（与运行时脱离）：
> > "Since `torch.export` produces a full graph disjoint from any Python features or runtime, this graph can then be saved, loaded, and run in different environments and languages."

> **官方依据 2**
> 来源：[PyTorch 2.1 Export 文档](https://pytorch.org/docs/2.1/export.html)
> 原文：
> > "The graph produced contains only a small defined Core ATen IR opset and registered custom operators."
>
> 含义：只有 ATen 算子和注册的自定义算子进入图；`torch.cuda.synchronize()` 不是 ATen 算子，因此不会出现在导出图中。

### 4.2 由 Runner 在 ExternKernel 调用前后隐式处理

AOTInductor 生成的 C++ runner（`*.so`）负责处理流同步：

```cpp
// AOTInductor 生成的伪代码示意
void run(AtenTensorHandle* inputs, AtenTensorHandle* outputs) {
    // 设置 CUDA stream guard
    at::cuda::CUDAStreamGuard stream_guard(default_stream);

    // 调用 ExternKernel（如 cuBLAS gemm）
    call_cublas_mm(inputs[0], inputs[1], tmp_buf);

    // H2D 拷贝（对应 aten.to.dtype_layout 节点）
    cudaMemcpyAsync(gpu_buf, cpu_buf, size, cudaMemcpyHostToDevice, stream);

    // GPU relu（无需显式 sync，在同一 stream 上顺序执行）
    call_cuda_relu_kernel(gpu_buf, output_buf);

    // D2H 拷贝
    cudaMemcpyAsync(cpu_output, gpu_buf, size, cudaMemcpyDeviceToHost, stream);

    // 等待 D2H 完成（runner 负责最终同步）
    cudaStreamSynchronize(stream);
}
```

关键机制：
- **同一 CUDA stream 上的操作天然串行**，H2D → kernel → D2H 在同一 stream 上不需要显式 sync。
- **runner 在函数出口处同步**，保证输出 CPU tensor 在返回前已就绪。
- **跨 stream 依赖**（如用户自定义 stream）超出了 `torch.export` 的表达范围。

---

## 5. 对 TorchDelegate 的含义

TorchDelegate 是在 `torch.export` 之上做自定义 C++ 分区的组件。基于以上分析，分区器实现时需注意：

### 5.1 识别 CPU-GPU 边界节点

```python
def is_cpu_gpu_boundary(node) -> bool:
    """
    在 ExportedProgram.graph 中识别设备迁移节点。
    """
    if node.op != "call_function":
        return False
    target = str(node.target)
    # 主要 target
    if target in ("aten.to.dtype_layout", "aten.to.device", "aten.to.dtype"):
        val = node.meta.get("val")
        if val is not None and hasattr(val, "device"):
            return True  # 输出设备变化 = 边界
    return False
```

### 5.2 无需处理流同步节点

由于流同步不在图中，分区器**不需要**：
- 识别或过滤 `synchronize` 节点
- 在分区边界插入 sync 逻辑（这是 runner 的责任）

### 5.3 自定义 Runner 中需自行插入 Stream Guard

如果 TorchDelegate 生成自定义 runner（替代 AOTInductor 的 `.so`），需要在 ExternKernel 调用前后自行插入 CUDA stream guard：

```cpp
// 在自定义 runner 中处理跨设备 kernel 调用
at::cuda::CUDAStreamGuard guard(c10::cuda::getCurrentCUDAStream());
// ... 调用 NPU/custom device kernel ...
// 在 D2H 拷贝后确保同步
cudaStreamSynchronize(c10::cuda::getCurrentCUDAStream());
```

---

## 6. 验证脚本说明

| 脚本 | 功能 | 是否需要 GPU |
|------|------|-------------|
| `01_export_inspect.py` | 导出跨设备模型，打印 FX 图节点（target、device、dtype） | 是（有 fallback） |
| `02_pt2_json_dump.py` | 保存 `.pt2`，解压后遍历 `model.json` 节点，标注 H2D/D2H | 否（CPU fallback） |
| `03_stream_sync_probe.py` | 对比有无 `synchronize()` 时导出图的差异 | 是（有说明文字 fallback） |

运行方式：

```bash
cd /code/ascend/torch-delegate

# 脚本 01：需要 CUDA GPU
python docs/aoti-hetero/scripts/01_export_inspect.py

# 脚本 02：CPU-only 也可运行（跳过 CUDA 分支）
python docs/aoti-hetero/scripts/02_pt2_json_dump.py

# 脚本 03：需要 CUDA GPU
python docs/aoti-hetero/scripts/03_stream_sync_probe.py
```

---

## 7. 参考来源

1. **PyTorch `torch.export` 官方文档**：[docs.pytorch.org/docs/stable/user_guide/torch_compiler/export.html](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/export.html)
   — 三级 IR 层级（Training IR → Inference IR → Core ATen IR）、图中仅含 aten ops、无 Python 语义、与运行时脱离

2. **PyTorch 2.1 Export 文档**：[pytorch.org/docs/2.1/export.html](https://pytorch.org/docs/2.1/export.html)
   — Core ATen IR opset 定义；只有 ATen 算子和注册自定义算子进入导出图

3. **GitHub Issue #121761**（ExportedProgram device transfer）：[github.com/pytorch/pytorch/issues/121761](https://github.com/pytorch/pytorch/issues/121761)
   — 设备参数被静态 hardcoded 进图节点 kwargs；`gm.to('cuda')` 无法整体迁移导出图

4. **GitHub Issue #84265**（`to.dtype_layout` Python binding）：[github.com/pytorch/pytorch/issues/84265](https://github.com/pytorch/pytorch/issues/84265)
   — `aten.to.dtype_layout` 是真实 ATen 算子 overload；Python 层无直接绑定，由 `.cuda()` / `.cpu()` 间接触发

5. **AOTInductor 文档**：[docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_aot_inductor.html](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_aot_inductor.html)
   — runner 架构（`.so` 编译、C++ 推理接口）；stream guard 和流同步由 runner 负责

6. **ATen 算子定义**（`native_functions.yaml`）：[github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/native_functions.yaml](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/native_functions.yaml)
   — `aten::to` 全部 overload 的算子定义，包括 `dtype_layout` overload

7. **本项目验证脚本**：`docs/aoti-hetero/scripts/`
   — `01_export_inspect.py`：导出跨设备模型并打印 FX 图节点；`02_pt2_json_dump.py`：解析 `.pt2` JSON；`03_stream_sync_probe.py`：对比有无同步的导出图差异
