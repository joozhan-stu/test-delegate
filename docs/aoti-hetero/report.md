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

1. **PyTorch `torch.export` 文档**：[pytorch.org/docs/stable/export.html](https://pytorch.org/docs/stable/export.html)
   — ExportedProgram 结构，FX 图节点语义

2. **`aten::to` operator 文档**：PyTorch ATen ops reference
   — `dtype_layout` overload 的参数说明

3. **AOTInductor 设计文档**：`torch/_inductor/codegen/cpp_wrapper_cpu.py`，`torch/_inductor/codegen/wrapper.py`
   — ExternKernel 调用与 stream guard 插入逻辑

4. **PyTorch 源码**：`torch/csrc/jit/frontend/tracer.cpp`
   — 解释为何运行时函数（synchronize 等）不被 tracing 捕获

5. **`torch.export` 序列化格式**：`torch/_export/serde/schema.py`
   — `.pt2` 内部 JSON schema 定义

6. **本项目内部文档**：`docs/aoti-hetero/scripts/` 下三个验证脚本的注释
