# TorchDelegate 整体架构

## 1. 项目背景与定位

### 问题陈述

将基于 `torch.export` 的模型部署到 NPU（如 Ascend）时，存在两种典型方案：

1. **AOTInductor（AOTI）**：在 Python 环境中完成所有编译，输出 `.so`。优点是运行时无编译开销；缺点是编译绑定 Inductor，NPU backend 难以替换，且需要在有 Python/Torch 环境的机器上完成编译。

2. **torch.export + 延迟编译**：仅导出计算图，在目标设备上再编译。优点是部署灵活；但标准 PT2 格式不携带 backend IR 信息，目标机器需要重新做 IR 转换，效率低。

### TorchDelegate 的定位

TorchDelegate 是一个**中间路径**：

- 在 Python 侧完成 IR 转换（aten op → Ascend IR），但**不做切图，不做编译**
- 将 IR 信息内联到 EP JSON，连同权重打包为 `.epair`
- C++ 侧加载 `.epair`，在目标设备上完成切图 → 编译 → 调度

与 AOTI 的对比：

| 维度 | AOTI | TorchDelegate IR Archive |
|------|------|--------------------------|
| Python 侧产物 | `.so`（完整编译产物） | `.epair`（IR + 权重） |
| 切图时机 | Python 侧 | C++ 侧（延迟） |
| 编译时机 | Python 侧 | C++ 侧（延迟） |
| Backend 绑定 | Inductor 绑定 | 可插拔（通过 `NodeIRConverter`） |
| 部署环境要求 | 需与编译环境一致 | 灵活，C++ 侧决定 |

---

## 2. 四大模块概览

```
┌────────────────────────────────────────────────────────┐
│  模块 1（Python）：ep → epair                           │
│  ExportedProgram → (节点级 IR 转换) → .epair 归档       │
└─────────────────────────┬──────────────────────────────┘
                          │ .epair 文件
                          ▼
┌────────────────────────────────────────────────────────┐
│  模块 2（C++）：切图                                    │
│  根据 ascend_ir 字段是否存在，对图进行分区               │
├────────────────────────────────────────────────────────┤
│  模块 3（C++）：编译后端                                │
│  NPU 子图 Ascend IR → 可执行 Engine                     │
├────────────────────────────────────────────────────────┤
│  模块 4（C++）：异构调度                                │
│  CPU node → libtorch；NPU 子图 → Engine                │
└────────────────────────────────────────────────────────┘
```

| 模块 | 名称 | 语言 | 输入 | 输出 |
|------|------|------|------|------|
| 1 | EP → EPair 序列化 | Python | `ExportedProgram` | `.epair` 文件 |
| 2 | 切图（Partitioning） | C++ | `.epair` | NPU/CPU 子图集合 |
| 3 | NPU 编译（Backend） | C++ | NPU 子图（含 Ascend IR） | Engine 句柄 |
| 4 | 异构调度（Scheduler） | C++ | CPU 节点 + Engine 句柄 | 执行结果（Tensor） |

---

## 3. 模块间数据流

```
ExportedProgram
      │
      │ (1) torch._export.serde.serialize(ep)
      ▼
  EP JSON bytes
      │
      │ (2) 遍历 nodes，调用 NodeIRConverter.convert_node()
      ▼
  EP JSON + ascend_ir 扩展字段
      │
      │ (3) PT2ArchiveWriter 打包权重 + manifest
      ▼
  .epair 文件
      │
      │ (4) C++ PT2ArchiveReader 读取
      ▼
  graph dict（含 ascend_ir） + weights
      │
      │ (5) 按 ascend_ir 是否存在，分区为 NPU 节点 / CPU 节点
      ▼
  NPU 子图列表 + CPU 节点列表
      │
      ├──────────────────────────────────┐
      │ (6) GE 编译 NPU 子图              │ (7) libtorch 执行 CPU 节点
      ▼                                  ▼
  Engine 句柄                        libtorch op 直接执行
      │                                  │
      └──────────────┬────────────────────┘
                     │ (8) 异构调度，按拓扑顺序执行
                     ▼
               执行结果 Tensor
```

---

## 4. epair 格式总览

epair 复用 **PT2 Archive 格式**，文件结构与 PT2 完全相同，新增 `manifest.json`：

```
model.epair（ZIP 结构）
├── manifest.json                          ← epair 专有，新增
├── models/
│   └── model.json                         ← 标准 EP JSON + ascend_ir 扩展（唯一修改）
└── data/
    ├── weights/
    │   ├── weight_0, weight_1 ...
    │   └── model_weights_config.json
    └── constants/
        ├── tensor_0, tensor_1 ...
        └── model_constants_config.json
```

### 唯一的格式扩展

`models/model.json` 中每个 node 对象可新增可选字段 `ascend_ir`：

```json
{
  "target": "aten::mm.default",
  "inputs": [...],
  "outputs": [...],
  "metadata": {},
  "ascend_ir": {
    "op_type": "MatMul",
    "attrs": {}
  }
}
```

- 无 `ascend_ir` 字段的 node：C++ 侧保留为 CPU 节点，由 libtorch 执行
- 有 `ascend_ir` 字段的 node：C++ 侧划入 NPU 子图，由 GE 编译执行

### manifest.json 结构

```json
{
  "version": 1,
  "backend_name": "ascend_ge",
  "total_nodes": 10,
  "converted_nodes": 7
}
```

---

## 5. 关键设计原则

### 5.1 延迟切图

切图在 C++ 侧完成，Python 侧仅做 IR 标注。这使得：

- `.epair` 文件可在不同硬件配置下复用（切图策略可在 C++ 侧调整）
- Python 侧实现保持简单，不需要感知图的连通性和子图边界

### 5.2 格式克制扩展

对 PT2 格式仅做最小化扩展：

- 不新增顶层目录，不改变 weights/constants 存储方式
- 唯一新增文件：`manifest.json`
- 唯一格式修改：node JSON 对象上的可选 `ascend_ir` 字段
- 这确保 `.epair` 可被标准 PT2 工具部分读取（忽略 `ascend_ir` 字段即可）

### 5.3 后端可替换

`NodeIRConverter` 是抽象基类，当前 `AscendGEStubConverter` 是硬编码规则的 stub 实现。接入正式 GE 组件时，只需实现新的 converter，不需修改序列化/反序列化逻辑。

### 5.4 节点级 IR，而非子图级

IR 转换粒度为单个节点（node），而非子图。这带来：

- 更简单的转换接口（`convert_node` 只看单个 node）
- 子图边界由 C++ 侧根据 `ascend_ir` 字段的连续性决定
- Python 侧不需要理解图的拓扑结构
