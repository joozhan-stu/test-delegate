# 模块 2：C++ 切图（EpairPartitioner）

> **状态**：设计草稿，待实现
>
> 本文档描述模块 2 的设计意图和接口约定，供后续 C++ 开发参考。

---

## 职责

读取 `.epair` 文件，根据每个节点是否含有 `ascend_ir` 字段，将计算图分区为：

- **NPU 子图**（`NpuSubgraph`）：由连续的 `ascend_ir` 节点组成，交由模块 3 的 `IDeviceUnitEmitter` 处理
- **CPU 段**（`CpuSegment`）：无 `ascend_ir` 字段的连续节点，交由模块 3 的 `ICpuUnitEmitter` 处理

**明确不做**：不加载权重数值；不调用 GE API；不做需调整拓扑序的跨段合并（本阶段不展开，但不封闭架构）。

---

## 输入 / 输出

| 项目 | 说明 |
|------|------|
| 输入 | `.epair` 文件路径 |
| 输出 | `PartitionedGraph`：`ExecutionUnit` 列表，保留拓扑顺序和数据流依赖 |

---

## 内部组件

```
EpairPartitioner
├── EpairArchiveReader   — 包装 caffe2::serialize::PyTorchStreamReader
│                          读取 manifest.json 和 models/model.json
├── GraphParser          — model.json → NodeDesc 列表
│   ├── Parse Pass       — 建立节点索引（无需 GE/libtorch，可独立用于格式验证）
│   └── Partition Pass   — 连续 NPU 节点合并为 NpuSubgraph，
│                          连续 CPU 节点合并为 CpuSegment
└── BoundaryAnalyzer     — 提取每个子图的 inputs / outputs 集合
```

---

## 核心数据结构

```cpp
// NodeDesc：从 model.json 解析的节点描述，供 Partition Pass 使用
struct NodeDesc {
    std::string name;
    std::string target;                          // aten op 名称
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
    bool has_ascend_ir;                          // 是否有 ascend_ir 字段
    std::string ascend_op_type;                  // ascend_ir.op_type（若有）
    std::map<std::string, std::string> ascend_attrs;  // ascend_ir.attrs（若有）
};

// NpuSubgraph：连续 NPU 节点组成的子图
struct NpuSubgraph {
    std::vector<NodeDesc> nodes;           // 按拓扑顺序排列的 NPU 节点
    std::vector<std::string> inputs;       // 子图输入（来自外部的 tensor 名）
    std::vector<std::string> outputs;      // 子图输出（流向外部的 tensor 名）
};

// CpuSegment：连续 CPU 节点组成的段
struct CpuSegment {
    std::vector<NodeDesc> nodes;           // 按拓扑顺序排列的 CPU 节点
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
};

// ExecutionUnit：子图或 CPU 段的 variant
using ExecutionUnit = std::variant<NpuSubgraph, CpuSegment>;

// PartitionedGraph：模块 2 的输出，后续所有模块的输入
struct PartitionedGraph {
    std::vector<ExecutionUnit> execution_units;  // 按拓扑顺序排列
    std::vector<std::string> graph_input_names;
    std::vector<std::string> graph_output_names;
    std::string archive_path;    // 输入 .epair 路径，供 Emitter 读取权重
};
```

---

## 对外接口

```cpp
// EpairPartitioner：读取 .epair 并切分计算图，产出 PartitionedGraph
class EpairPartitioner {
public:
    // 切分计算图，返回带拓扑顺序的 PartitionedGraph
    static PartitionedGraph partition(const std::string& epair_path);

    // 仅做格式验证（无需 GE/libtorch），不产出 PartitionedGraph
    static ValidationResult validate(const std::string& epair_path);
};
```

---

## 分区算法（概要）

1. **读取 archive**：`EpairArchiveReader`（包装 `caffe2::serialize::PyTorchStreamReader`）读取 `models/model.json`
2. **解析节点**（Parse Pass）：遍历节点列表，构建 `NodeDesc` 索引，记录 `has_ascend_ir`
3. **分区**（Partition Pass）：按 `ascend_ir` 字段连续性将节点序列切分为交替的 `NpuSubgraph` / `CpuSegment`
4. **提取边界**（BoundaryAnalyzer）：对每个 `ExecutionUnit`，分析 `inputs`（来自外部的 tensor）和 `outputs`（流向外部的 tensor）
5. **构造结果**：填充 `PartitionedGraph`，`archive_path` 设为输入文件路径

### 节点分类示例

```
[CPU: mm] → [CPU: aten.to H2D] → [NPU: relu] → [NPU: add] → [CPU: aten.to D2H] → [CPU: softmax]
                                  ↑────── NpuSubgraph[0] ────↑
  ↑──── CpuSegment[0] ──────────↑                             ↑─── CpuSegment[1] ──────────────↑
```

`aten.to.dtype_layout` 无 `ascend_ir`，自然成为边界处的 CPU 节点（`CpuSegment`）。

---

## 外部依赖

| 依赖 | 用途 |
|------|------|
| `caffe2::serialize::PyTorchStreamReader`（libtorch） | ZIP 读取：`EpairArchiveReader` 底层，与 Python 侧 `PT2ArchiveReader` 共用同一实现 |
| **nlohmann/json** | EP JSON 反序列化：`torch::export` C++ 无公开反序列化接口，使用 nlohmann/json 解析 `model.json` |

本模块**无 GE / CANN 依赖**，可在无 NPU 环境下独立运行（如用于格式验证）。

---

## 关键设计决策

### libtorch 复用

`EpairArchiveReader` 底层使用 `caffe2::serialize::PyTorchStreamReader`，与 Python 侧 `PT2ArchiveReader` 共用同一底层实现。model.json 解析使用 **nlohmann/json**（`torch::export` C++ 无公开反序列化接口）。

### 连续性合并策略

两个相邻的 NPU 节点合并为同一子图，中间若有 CPU 节点则强制断开。后续可通过选项使能跨 CPU 节点的 NPU 子图合并（需调整拓扑序），架构预留，本阶段不实现。

### 权重不加载

本模块只解析 model.json 中的节点描述，不读取 `data/weights/` 下的权重数值。权重由各 `IDeviceUnitEmitter` 在 emit 时按需加载（通过 `archive_path` 访问）。

---

## 与其他模块的接口

| 依赖 | 说明 |
|------|------|
| 上游（模块 1） | 读取 `.epair` 文件（`manifest.json` + `models/model.json`） |
| 下游（模块 3） | `NpuSubgraph` 传递给 `IDeviceUnitEmitter`；`CpuSegment` 传递给 `ICpuUnitEmitter` |
| 下游（模块 4） | 将 `PartitionedGraph`（含 `archive_path`）传递给 `HeteroCodegen` |

---

## 待明确事项

- [ ] 非连续 NPU 节点（被单个 CPU 节点隔断）的合并策略（收益 vs 复杂度分析）
- [ ] `ValidationResult` 的具体字段（错误类型、节点位置等）
- [ ] `ascend_ir.attrs` 的完整 schema（待 Python 侧 converter 正式接入后确定）
