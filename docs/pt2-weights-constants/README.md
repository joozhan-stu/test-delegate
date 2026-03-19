# PT2 权重/常量在 model.json 中的图结构分析

> 分析日期：2026-03-19
> PyTorch：2.10.0+cu128（torch.export API）
> 目标：系统性分析 `nn.Parameter`（权重）和 `torch.tensor(...)`（常量）在 `torch.export` 导出的 `model.json` 中的结构表示

---

## 1. 背景与问题定义

在 TorchDelegate 基于 `torch.export` 做模型部署的工作流中，需要正确识别：

1. **`nn.Module` 的 `nn.Parameter`（权重）在 `model.json` 中以什么结构出现？**
2. **模型中的 Python constant（如 `torch.tensor(...)` 常量）在 `model.json` 中如何表示？**
3. **权重/常量被 CPU 使用 vs 被 GPU 使用时，图结构有何差异？**

这些信息对于 CPU/NPU 子图边界识别、分区决策和 C++ codegen 至关重要。

---

## 2. 实验环境

| 项目 | 内容 |
|------|------|
| 框架 | PyTorch 2.10.0+cu128（含 `torch.export` 稳定 API） |
| 导出 API | `torch.export.export()` → `ExportedProgram` |
| 序列化 | `torch.export.save()` → `.pt2`（zip 格式，含 `model.json`） |
| 分析工具 | FX 图节点遍历、`.pt2` zipfile 解包、JSON 结构解析 |

---

## 3. `nn.Parameter` 在 model.json 中的结构特征

### 3.1 核心发现：权重作为 Placeholder 节点

**结论：`nn.Parameter` 在 `torch.export 2.10` 中以 `placeholder` 节点出现，而非 `get_attr` 节点。**

> **来源**: PyTorch `torch/export/graph_signature.py:170-175` 明确说明："Export Graph is functional and does not access 'states' like parameters or buffers within the graph via ``getattr`` nodes. Instead, :func:`export` guarantees that parameters, buffers, and constant tensors are lifted out of the graph as inputs."

这与 `torch.fx.symbolic_trace` 的表示方式不同。在 FX 原先的 tracing 中，权重通过 `get_attr` 节点访问；而在 `torch.export 2.10` 中，权重被提升为图的输入（placeholder），与用户输入平等对待。

**图节点示例（`WeightModelCPU` — 纯 CPU Linear 模型）：**

```
#   名称                             op              target                                    meta.val device
------------------------------------------------------------------------------------------------------
  0 p_linear_weight                placeholder     p_linear_weight                           cpu
  1 p_linear_bias                  placeholder     p_linear_bias                             cpu
  2 x                              placeholder     x                                         cpu
  3 linear                         call_function   aten.linear.default                       cpu
  4 output                         output          output                                    N/A
```

**关键字段说明：**

| 字段 | 含义 |
|------|------|
| `op` | 固定为 `placeholder`，表示图的输入节点 |
| `target` | 参数名，格式为 `p_{module_name}_{param_name}`（如 `p_linear_weight`） |
| `meta.val.device` | 参数实际所在设备（`cpu` 或 `cuda:n`） |

### 3.2 `.pt2` 权重配置文件结构

在导出的 `.pt2` 文件中，权重存储在 `data/weights/` 目录下的二进制文件中（`weight_0`、`weight_1` 等）。`model_weights_config.json` 描述每个权重的元信息：

```json
{
  "config": {
    "linear.weight": {
      "path_name": "weight_0",
      "is_param": true,
      "tensor_meta": {
        "dtype": 7,
        "sizes": [{"as_int": 4}, {"as_int": 8}],
        "requires_grad": true,
        "device": {"type": "cpu", "index": null},
        "strides": [{"as_int": 8}, {"as_int": 1}]
      }
    },
    "linear.bias": {
      "path_name": "weight_1",
      "is_param": true,
      "tensor_meta": {
        "dtype": 7,
        "sizes": [{"as_int": 4}],
        "requires_grad": true,
        "device": {"type": "cpu", "index": null}
      }
    }
  }
}
```

**关键字段说明：**

| 字段 | 含义 |
|------|------|
| `is_param` | `true` 表示这是 `nn.Parameter`（参数） |
| `tensor_meta.device` | 设备信息，格式为 `{"type": "cpu", "index": null}` 或 `{"type": "cuda", "index": 0}` |
| `path_name` | 二进制权重文件在 `data/weights/` 下的文件名 |

### 3.3 signature 中的参数描述

`graph_module.signature.input_specs` 包含参数的完整描述：

```json
{
  "input_specs": [
    {
      "parameter": {
        "arg": {"name": "p_linear_weight"},
        "parameter_name": "linear.weight"
      }
    },
    {
      "parameter": {
        "arg": {"name": "p_linear_bias"},
        "parameter_name": "linear.bias"
      }
    },
    {
      "user_input": {
        "arg": {"as_tensor": {"name": "x"}}
      }
    }
  ]
}
```

**参数识别方法（C++ 分区器中）：**

```cpp
// 在 input_specs 中查找 is_param=true 的条目
// parameter_name 给出原始参数名（如 "linear.weight"）
// arg.name 给出图中节点名（如 "p_linear_weight"）
```

---

## 4. `torch.tensor` 常量在 model.json 中的结构特征

### 4.1 核心发现：常量也作为 Placeholder 节点

**结论：`torch.tensor(...)` 常量（非 Parameter）在 `torch.export 2.10` 中同样以 `placeholder` 节点出现。**

> **来源**: PyTorch `torch/export/graph_signature.py:170-175` + GitHub PR #162926（MTIA 团队）明确证明常量以 `placeholder` 节点出现。PR #123909 说明 `get_attr` 节点仅在 pre-dispatch 图中存在，dispatch 后消失。

这与直觉不同——在 `torch.fx` 时代，buffer 通过 `get_attr` 节点访问。但在 `torch.export 2.10` 中，常量被内联为图的输入节点。

**图节点示例（`ConstantModelCPU` — 含 `torch.tensor` 常量的模型）：**

```
  [placeholder] (3 个节点)
    name=c_const_tensor, target=c_const_tensor, device=cpu, shape=[4]
    name=c_const_2d, target=c_const_2d, device=cpu, shape=[4, 2]
    name=x, target=x, device=cpu, shape=[4, 4]
```

**关键观察：**
- 常量节点的命名模式为 `c_{属性名}`（如 `c_const_tensor`、`c_const_2d`）
- 与权重节点的命名模式 `p_{module_name}_{param_name}` 不同
- `meta.val.device` 同样反映常量实际所在设备

### 4.2 `.pt2` 常量配置文件结构

在 `.pt2` 文件中，常量（非参数）存储在 `data/constants/` 目录下：

```
ConstantModelCPU/
  data/
    constants/
      tensor_0          (16 bytes, 二进制)
      tensor_1          (32 bytes, 二进制)
      model_constants_config.json
```

`model_constants_config.json` 描述每个常量：

```json
{
  "config": {
    "const_tensor": {
      "path_name": "tensor_0",
      "is_param": false,
      "tensor_meta": {
        "dtype": 7,
        "sizes": [{"as_int": 4}],
        "device": {"type": "cpu", "index": null}
      }
    },
    "const_2d": {
      "path_name": "tensor_1",
      "is_param": false,
      "tensor_meta": {
        "dtype": 7,
        "sizes": [{"as_int": 4}, {"as_int": 2}],
        "device": {"type": "cpu", "index": null}
      }
    }
  }
}
```

**关键字段说明：**

| 字段 | 含义 |
|------|------|
| `is_param` | `false` 表示这是常量（非参数） |
| `tensor_meta.device` | 常量所在设备 |

---

## 5. CPU vs GPU 场景差异分析

### 5.1 CPU 权重 + CPU 计算

```
WeightModelCPU:
  placeholder: p_linear_weight (device=cpu), p_linear_bias (device=cpu), x (device=cpu)
  call_function: aten.linear.default (output_device=cpu)
```

- 权重和输入都在 CPU 上
- 无设备迁移节点

### 5.2 GPU 预加载权重 + GPU 计算

```
WeightModelGPU:
  placeholder: p_linear_weight (device=cuda:0), p_linear_bias (device=cuda:0), x (device=cuda:0)
  call_function: aten.linear.default (output_device=cuda:0), aten.relu.default (output_device=cuda:0)
```

- 权重预加载到 GPU（`.cuda()` 后再导出）
- 输入也在 GPU 上
- 无 H2D/D2H 节点

### 5.3 CPU 权重 + GPU 输入 — 关键限制

**`torch.export 2.10` 不允许在同一图的 tracing 中混用不同设备的 tensor。**

尝试导出 `WeightModelGPU`（权重在 CPU、输入在 GPU）会失败：

```
RuntimeError: Unhandled FakeTensor Device Propagation for aten.mm.default,
found two different devices cuda:0, cpu
```

**含义：**
- 即使使用 `strict=False`，设备传播冲突仍然导致 tracing 失败
- 要在 GPU 上执行计算，必须先将权重移到 GPU 再导出
- 不存在"CPU 权重 + GPU 输入"的导出图

### 5.4 设备迁移节点（H2D/D2H）

在 GPU 预加载场景下，**不再出现** `aten.to.dtype_layout` H2D 节点，因为权重已经在 GPU 上。

但如果在模型代码中显式调用 `.cuda()` / `.cpu()`（而非预加载），则会出现：

```python
class HeteroModel(torch.nn.Module):
    def forward(self, x):
        out = self.linear(x)     # CPU 计算
        out_gpu = out.cuda()    # H2D 拷贝
        return torch.relu(out_gpu)
```

对应的图节点：

```
# CPU 矩阵乘法
linear: f32[4, 4] = torch.ops.aten.linear.default(p_linear_weight, p_linear_bias, x)

# H2D 拷贝（aten.to.dtype_layout）
to_1: f32[4, 4] = torch.ops.aten.to.dtype_layout(linear,
    device=device(type='cuda', index=0))

# GPU relu
relu: f32[4, 4] = torch.ops.aten.relu.default(to_1)
```

---

## 6. 结论汇总表

| 维度 | `nn.Parameter`（权重） | `torch.tensor(...)`（常量） |
|------|------------------------|------------------------------|
| **图中节点类型** | `placeholder` | `placeholder` |
| **节点命名模式** | `p_{module}_{param}` | `c_{const_name}` |
| **is_param 字段** | `true`（在 `model_weights_config.json`） | `false`（在 `model_constants_config.json`） |
| **二进制存储位置** | `data/weights/weight_N` | `data/constants/tensor_N` |
| **meta.val.device** | 与模型设备一致 | 与模型设备一致 |
| **CPU 场景** | `device=cpu` | `device=cpu` |
| **GPU 预加载场景** | `device=cuda:N` | `device=cuda:N` |
| **CPU 权重 + GPU 输入** | **不支持**（tracing 失败） | **不支持**（tracing 失败） |

---

## 7. 对 TorchDelegate 分区的含义

### 7.1 权重识别

分区器应通过以下方式识别权重：

1. **检查 `model_weights_config.json`**：遍历 `config`，找 `is_param=true` 的条目
2. **检查 `input_specs`**：在 `input_specs` 中找含 `parameter` 字段的条目（非 `user_input`）
3. **检查 placeholder 节点**：命名模式匹配 `p_.*` 的 placeholder 节点

```cpp
// C++ 分区器中的权重识别逻辑
bool is_weight_parameter(const InputSpec& spec) {
    return spec.has_parameter();  // parameter 字段存在 = 权重
}

bool is_user_input(const InputSpec& spec) {
    return spec.has_user_input();  // user_input 字段存在 = 用户输入
}
```

### 7.2 常量识别

分区器应通过以下方式识别常量：

1. **检查 `model_constants_config.json`**：找 `is_param=false` 的条目
2. **检查 placeholder 节点**：命名模式匹配 `c_.*` 的 placeholder 节点

### 7.3 设备迁移边界识别

- **有显式 `.cuda()` / `.cpu()` 调用**：通过 `aten.to.dtype_layout` 节点识别设备迁移边界
- **无显式调用（权重预加载）**：设备由 `meta.val.device` 或 `tensor_meta.device` 反映，无显式迁移节点

### 7.4 CPU + GPU 混合场景的预处理要求

由于 `torch.export 2.10` 不支持 CPU 权重 + GPU 输入的 tracing，**必须在导出前完成权重迁移**：

```python
# 正确做法：先迁移，再导出
model = MyModel()
model.linear.weight.data = model.linear.weight.data.cuda()
model.linear.bias.data = model.linear.bias.data.cuda()
ep = torch.export.export(model, (x_cuda,))  # 成功

# 错误做法：直接混用
model = MyModel()  # weight on CPU
ep = torch.export.export(model, (x_cuda,))  # 失败
```

---

## 8. 验证脚本说明

| 脚本 | 功能 | 是否需要 GPU |
|------|------|-------------|
| `01_weight_param_inspect.py` | 导出含 `nn.Parameter` 的模型，打印 FX 图节点 | 是（有 CPU fallback） |
| `02_constant_tensor_inspect.py` | 导出含 `torch.tensor` 常量的模型，分析节点分类 | 是（有 CPU fallback） |
| `03_model_json_dump.py` | 解析 `.pt2` 文件，遍历 `model.json` 和权重/常量配置文件 | 否 |
| `04_combined_analysis.py` | 联合分析所有场景，生成汇总表格 | 是（有 CPU fallback） |

运行方式：

```bash
cd /code/ascend/torch-delegate
conda activate pt2.10

# 脚本 01：分析权重节点
python docs/pt2-weights-constants/scripts/01_weight_param_inspect.py

# 脚本 02：分析常量节点
python docs/pt2-weights-constants/scripts/02_constant_tensor_inspect.py

# 脚本 03：解析 model.json
python docs/pt2-weights-constants/scripts/03_model_json_dump.py

# 脚本 04：联合分析汇总
python docs/pt2-weights-constants/scripts/04_combined_analysis.py
```

---

## 9. 参考来源

### 9.1 权威来源（按可信度排序）

#### PyTorch 源码文档（最高优先级）
**文件**: `torch/export/graph_signature.py`（PyTorch 2.10 源码）

**关键引述（第 170-175 行）**：
> "Export Graph is functional and does not access 'states' like parameters or buffers within the graph via ``getattr`` nodes. Instead, :func:`export` guarantees that parameters, buffers, and constant tensors are lifted out of the graph as inputs."

**含义**: 权重（Parameter）、Buffer 和常量（Constant Tensor）都被提升（lifted）为图的输入（placeholder），而不是通过 `get_attr` 节点访问。

**InputKind 枚举（第 81-87 行）**：
```python
class InputKind(Enum):
    USER_INPUT = auto()
    PARAMETER = auto()
    BUFFER = auto()
    CONSTANT_TENSOR = auto()
    CUSTOM_OBJ = auto()
    TOKEN = auto()
```

#### GitHub PR #162926（MTIA 团队，2024）
**URL**: https://github.com/pytorch/pytorch/pull/162926
**标题**: "[MTIA] [PyTorch] [Export] Allow setting names for lifted constants before tracing."

**关键证据**（IR 输出对比）：
```
Before:
 %model_layers_0_self_attn_attn_lifted_tensor_0 = placeholder[target='...']

After (with custom name):
 %model_layers_0_self_attn_attn_kv_cache = placeholder[target='...']
```

**含义**: PR 明确显示常量在 ExportedProgram 中以 `placeholder` 节点存在，而非 `get_attr`。

#### GitHub PR #123909（2024）
**URL**: https://github.com/pytorch/pytorch/pull/123909
**标题**: "fix constant folding with buffer mutation"

**关键发现**：
```
The pre dispatch graph is:
placeholder    arg0_1               arg0              ()                           {}
get_attr       _tensor_constant0    state             ()                           {}
```

**含义**: `get_attr` 节点仅在 **pre-dispatch** 图中出现。经过 `dispatch` 变换后（在 ExportedProgram 中），常量变为 `placeholder` 节点。这解释了 FX graph 与 `torch.export` graph 之间的差异。

#### Runtime 验证（本项目脚本）
所有 4 个脚本的运行结果均证实：权重和常量都以 `placeholder` 节点出现，`get_attr` 节点数量为 0。

---

### 9.2 关键结论的来源映射

| 结论 | 来源 |
|------|------|
| 参数以 `placeholder` 出现 | PyTorch 源码 `graph_signature.py:170-175` + Runtime 验证 |
| 常量以 `placeholder` 出现 | PyTorch 源码 `graph_signature.py:170-175` + PR #162926 + Runtime 验证 |
| 常量在 `input_specs` 中 kind=CONSTANT_TENSOR（JSON key=`tensor_constant`） | PyTorch 源码 `graph_signature.py:81-87` + Runtime 验证 |
| `get_attr` 仅在 pre-dispatch 图中存在 | PR #123909 |
| `.pt2` 中 `data/weights/` 存储权重 | Runtime 验证（Script 03） |
| `.pt2` 中 `data/constants/` 存储常量 | Runtime 验证（Script 03） |
| `is_param=true` 表示权重，`false` 表示常量 | Runtime 验证（Script 03）+ PyTorch 源码结构 |

---

### 9.3 其他参考

1. **PyTorch `torch.export` 官方文档**：[docs.pytorch.org/docs/stable/export.html](https://docs.pytorch.org/docs/stable/export.html)
   — 导出 API、ExportedProgram 结构、signature 说明

2. **PyTorch 2.10 `torch.export` 源码**：`torch/export/__init__.py`、`torch/export/_trace.py`
   — placeholder 节点生成逻辑、input_specs 结构

3. **本项目验证脚本**：`docs/pt2-weights-constants/scripts/`
   — `01_weight_param_inspect.py`：权重节点分析；`02_constant_tensor_inspect.py`：常量节点分析；`03_model_json_dump.py`：JSON 结构解析；`04_combined_analysis.py`：联合汇总

4. **参考报告**：`docs/aoti-hetero/report.md`
   — AOTI 异构模型分析的模式参考（报告格式）
