# 模块 2：C++ 切图（EpairPartitioner）

> **状态**：设计文档 v2，待实现
>
> 本文档描述模块 2 的设计意图和接口约定，供后续 C++ 开发参考。

---

## 1. 职责

**做什么：**

- 读取输入 `.epair` 文件中的 `models/model.json`（EP JSON）
- 将计算图节点按 `ascend_ir` 字段是否存在分类为 NPU 节点或 CPU 节点
- 将连续 NPU 节点合并为 `NpuSubgraph`，连续 CPU 节点合并为 `CpuSegment`
- 分析每个 `ExecutionUnit` 的跨段数据流边界（inputs/outputs）
- 产出 `PartitionedGraph`，保留拓扑顺序和边界依赖信息
- 对 EP JSON 结构做格式校验，产出 `ValidationResult`

**不做什么：**

- 不加载权重数值（权重路径通过 `archive_path` 传递给下游）
- 不调用 GE API，不依赖 CANN 库
- 不做需要调整拓扑序的跨 CPU 节点 NPU 子图合并（架构预留，本阶段不实现）
- 不做 `ascend_ir.attrs` 的类型转换（原样传递给模块 3，由 Module 3 用 `std::visit` 解包）

---

## 2. 设计原则

### 严格报错原则

对所有外部输入（`.epair` 文件内容、EP JSON 结构、字段类型）采用严格解析策略：遇到不认识的字段类型、缺失必要字段、类型不符，一律产出 Error 级别的 `ValidationIssue`，不静默跳过、不猜测意图。

具体体现：

- EP JSON inputs 中遇到未知 key（非 `as_tensor`/`as_scalar`/`as_int`/`as_none` 等已知类型）时，报 Error
- `EpairArchiveReader` 读取 archive 条目失败时，报 Error（不回退到默认值）
- `ascend_ir` 字段存在但缺少 `op_type` 时，报 Error

### 组件规模原则

单个组件实现代码控制在 50 行以内时，优先聚合而非拆分；实现复杂度上升后再重构拆分。

---

## 3. 输入 / 输出

| 项目 | 类型 | 说明 |
|------|------|------|
| 输入 | `std::string epair_path` | 输入 `.epair` 文件路径（Module 1 产出） |
| 主要输出 | `PartitionedGraph` | `ExecutionUnit` 列表，按拓扑顺序排列，含边界 inputs/outputs |
| 校验输出 | `ValidationResult` | 包含所有 Error/Warning 级别的 `ValidationIssue`；存在 Error 时 `ok == false` |

`Partition()` 在存在 Error 级别问题时抛出异常（包含 `ValidationResult`）。

---

## 4. 共享工具（`csrc/common/`）

模块 2/3/4 共用以下工具，放在 `csrc/common/` 而非 `csrc/partitioner/`：

| 组件 / 文件 | 定位 |
|-------------|------|
| `types.h` | 所有跨模块数据结构：`AttrValue`/`AttrMap`、`NodeRole`、`NodeDesc`、`NpuSubgraph`、`CpuSegment`、`ExecutionUnit`、`PartitionedGraph`；Module 2/3/4 共用 |
| `EpairArchiveReader` | 封装 `caffe2::serialize::PyTorchStreamReader`，按名称读取 `.epair` ZIP 条目；Module 2 读 `model.json`，Module 3 读权重，共用同一实现 |
| `EpairArchiveWriter` | 封装 `caffe2::serialize::PyTorchStreamWriter`，按名称写入条目；Module 3 写 `.om`，Module 4 写 `runner.so` |

### 两种 archive 的关系

- **输入 epair**：Module 1 产出，只读；Module 2 通过 `EpairArchiveReader` 读取 `model.json`，Module 3 通过同一 reader 读取权重
- **输出 epair**：Module 3 写 `.om`，Module 4 写 `runner.so`；通过 `EpairArchiveWriter` 写入，为只写

两者底层均复用 `caffe2::serialize`，通过 `EpairArchiveReader` / `EpairArchiveWriter` 统一封装，放在 `csrc/common/` 避免重复实现。

---

## 5. 内部组件（`csrc/partitioner/`）

```
EpairPartitioner（对外 API）
├── EpairJsonParser    — EP JSON 字符串 → ParsedGraph（NodeDesc 列表）
│                        处理 EP JSON 嵌套 inputs 结构；提取 placeholder/output 节点
└── GraphPartitioner   — ParsedGraph → PartitionedGraph
                         内部顺序执行：
                           1. 节点角色分类（NPU / CPU / Placeholder / Output）
                           2. 连续同类段合并（NpuSubgraph / CpuSegment）
                           3. 边界分析（producer map 算法）
                           4. graph_input/output_names 提取
                           5. 组装 PartitionedGraph
                           6. 格式校验，产出 ValidationResult
```

**`EpairJsonParser`**：接收 `model.json` 原始字符串，用 nlohmann/json 反序列化，遍历节点列表构建 `NodeDesc`，负责解析 EP JSON 的嵌套 inputs 结构（区分 `as_tensor` 和非 tensor 类型），遇到未知 inputs key 报 Error。

**`GraphPartitioner`**：接收 `ParsedGraph`，顺序执行节点分类→连续段合并→边界分析→组装→校验，产出 `PartitionedGraph` 和 `ValidationResult`。`Placeholder` / `Output` 节点不放入任何 `ExecutionUnit`；其余节点按 `NodeRole::NPU` / `NodeRole::CPU` 合并为 `NpuSubgraph` / `CpuSegment`。

**`EpairPartitioner`**：对外公开入口，组合 `EpairArchiveReader`（读取 archive）、`EpairJsonParser`（解析 JSON）、`GraphPartitioner`（分区），暴露 `Partition()` 方法。

---

## 6. 对外接口

```cpp
// EpairPartitioner：读取 .epair 并切分计算图，产出 PartitionedGraph
class EpairPartitioner {
public:
    // 切分计算图，返回带拓扑顺序的 PartitionedGraph
    // 存在 Error 级别 ValidationIssue 时抛出异常
    static PartitionedGraph Partition(const std::string& epair_path);
};
```

---

## 7. 数据流

```
epair_path
    │
    ▼
EpairArchiveReader
    │  读取 models/model.json → JSON 字符串
    │  （条目不存在 → Error）
    ▼
EpairJsonParser
    │  遍历 graph.nodes → ParsedGraph（NodeDesc 列表）
    │  （未知 inputs key / 缺 op_type → Error）
    ▼
GraphPartitioner
    ├─ 角色分类：NPU / CPU / Placeholder / Output
    ├─ 连续段合并：NpuSubgraph / CpuSegment
    ├─ producer map → 各 unit 的 inputs / outputs 边界
    └─ Placeholder/Output → graph_input/output_names
    │
    ▼
PartitionedGraph
    （含 Error 的 ValidationResult → 抛异常）
```

---

## 8. 关键设计决策

### Gap #1/#7：`ascend_ir.attrs` 类型

**解决方案**：

```cpp
using AttrValue = std::variant<std::monostate, bool, int64_t, double, std::string>;
using AttrMap   = std::map<std::string, AttrValue>;
```

`monostate` 表示空值；Module 3 用 `std::visit` 解包，不在 Module 2 做类型转换。`AttrValue` 的值类型空间与 Python 侧 `attrs: dict[str, Any]` 的实际值类型（`bool`、`int`、`float`、`str`、`None`）一一对应。

### Gap #2：EP JSON `inputs` 嵌套结构解析

EP JSON 每个 node 的 `inputs` 是一个数组，每个元素是单键 JSON 对象，key 表示参数类型：

```json
[
  {"as_tensor": "x"},
  {"as_scalar": 0.5},
  {"as_int": 3},
  {"as_none": null}
]
```

- `as_tensor`：数据流边，提取 tensor name 加入 `input_names`
- `as_scalar` / `as_int` / `as_none` 等已知非 tensor 类型：不构成数据流依赖，合法忽略（这些参数在 emit 阶段通过 `NodeDesc.attrs` 或固定值处理）
- 未知 key：按严格报错原则报 Error

### Gap #3：`placeholder` / `output` 节点处置

`placeholder` 和 `output` 是 EP JSON 中的特殊 op。

**解决方案**：统一创建 `NodeDesc`（`node_role = Placeholder` / `Output`），`GraphPartitioner` 在合并段时过滤，不放入任何 `ExecutionUnit`；由组装阶段单独读取，填充 `PartitionedGraph.graph_input_names` / `graph_output_names`。

### Gap #4：`graph_input_names` / `graph_output_names` 来源

**解决方案**：从 Placeholder / Output 节点提取，不依赖 `graph.inputs` / `graph.outputs` 顶层字段（这些字段在 `torch.export` 不同版本间结构不稳定）。

### Gap #5：`BoundaryAnalyzer` 精确定义

**Producer map 算法**：

1. 构建全局 producer map：`tensor_name → ExecutionUnit index`
2. 对每个 unit，遍历其所有节点的 `input_names`：若该 tensor 由其他 unit 产出（在 producer map 中且 index 不同），则加入本 unit 的 `inputs`
3. 对每个 unit，遍历其所有节点的 `output_names`：若该 tensor 被其他 unit 或图输出消费，则加入本 unit 的 `outputs`

### Gap #6：`ValidationResult` 字段

```cpp
enum class IssueSeverity { Error, Warning };

struct ValidationIssue {
    IssueSeverity severity;   // Error（阻断）或 Warning（不阻断）
    std::string   code;       // 机器可读错误码，如 "MISSING_OP_TYPE"
    std::string   message;    // 人类可读说明
    std::string   context;    // 节点名或空字符串
};

struct ValidationResult {
    bool ok;                              // false 当且仅当存在 Error 级别 issue
    std::vector<ValidationIssue> issues;
};
```

### Gap #7：`get_attr` 节点分区归属

**研究结论（PT2 权重研究文档 + PyTorch 2.9/2.10 实测）**：

`torch.export 2.10` 中，参数（Parameter）、Buffer 和常量（Constant Tensor）均以 **placeholder 节点**形式出现，而非 `get_attr` 节点。`get_attr` 节点仅存在于 `torch.fx.symbolic_trace` 的 pre-dispatch 图中，经过 dispatch 后消失。TorchDelegate 的目标格式（`.epair`）基于 `torch.export 2.10`，因此 `get_attr` 节点在实际输入中不会出现。

**决策**：移除 `get_attr` 节点的专项处理。

- `NodeRole::GetAttr` 枚举值已从 `types.h` 删除
- `EpairJsonParser` 不再对 target 含 `"get_attr"` 或等于 `"_operator.getitem"` 的节点做特殊识别；此类节点若无 `ascend_ir` 字段，将被解析为 `NodeRole::CPU`，进入 `CpuSegment`
- `GraphPartitioner` Step 2b（GetAttr 归属逻辑，~46 行）已完全删除

若未来需要支持 pre-dispatch 格式，可在此处重新引入 `get_attr` 处理，并补充对应测试 fixture。

### Gap #8：组件过细

原草稿将 NodeClassifier / SegmentGrouper / BoundaryAnalyzer / Assembler / Validator 拆为五个独立组件，超出 50 行聚合原则。

**解决方案**：合并为单一 `GraphPartitioner`，内部顺序执行上述五个步骤，后续复杂度上升时再拆分。

---

## 9. 下游接口契约

### 模块 3（编译后端）依赖

| 数据 | 来源字段 | 用途 |
|------|---------|------|
| `NpuSubgraph.nodes` | `NodeDesc.ascend_op_type` + `NodeDesc.attrs` | 构建 GE 图节点 |
| `NpuSubgraph.inputs` / `outputs` | 边界分析结果 | 确定子图 tensor 接口 |
| `PartitionedGraph.archive_path` | 输入 epair 路径 | `IDeviceUnitEmitter` 读取权重 |

Module 3 用 `std::visit` 解包 `AttrValue`，按 `bool`/`int64_t`/`double`/`string`/`monostate` 分支处理，Module 2 不做预转换。

### 模块 4（HeteroCodegen）依赖

| 数据 | 来源字段 | 用途 |
|------|---------|------|
| `PartitionedGraph.execution_units` | 按拓扑顺序 | 驱动 Emitter 生成 Runner 代码 |
| `graph_input_names` / `graph_output_names` | Placeholder/Output 节点 | 生成 Runner 函数签名 |
| `archive_path` | 输入 epair 路径 | `load_runner` 时定位 archive |

---

## 10. 文件布局

```
csrc/
├── common/
│   ├── types.h                   ← AttrValue/AttrMap、NodeDesc、NpuSubgraph、CpuSegment、
│   │                                ExecutionUnit、PartitionedGraph、ValidationResult
│   ├── epair_archive_reader.h/.cc ← 封装 caffe2::serialize::PyTorchStreamReader
│   └── epair_archive_writer.h/.cc ← 封装 caffe2::serialize::PyTorchStreamWriter
└── partitioner/
    ├── epair_partitioner.h/.cc    ← 对外 API：partition() / validate()
    ├── epair_json_parser.h/.cc    ← EP JSON → ParsedGraph（NodeDesc 列表）
    └── graph_partitioner.h/.cc    ← ParsedGraph → PartitionedGraph + ValidationResult
```

---

## 11. 外部依赖

| 依赖 | 用途 |
|------|------|
| `caffe2::serialize::PyTorchStreamReader`（libtorch） | ZIP 读取，`EpairArchiveReader` 底层，与 Python 侧 `PT2ArchiveReader` 共用同一实现 |
| **nlohmann/json** | EP JSON 反序列化；`torch::export` C++ 无公开反序列化接口 |

本模块**无 GE / CANN 依赖**，可在无 NPU 环境下独立运行（如 CI 格式校验）。

---

## 12. 与其他模块的接口

| 关系 | 模块 | 说明 |
|------|------|------|
| 上游 | 模块 1（Python） | 读取 `.epair` 文件（`models/model.json` + `data/weights/`） |
| 下游 | 模块 3（编译后端） | `NpuSubgraph` 传 `IDeviceUnitEmitter`；`CpuSegment` 传 `ICpuUnitEmitter` |
| 下游 | 模块 4（HeteroCodegen） | `PartitionedGraph`（含 `archive_path`）传 `HeteroCodegen` |
| 共享 | 模块 3/4 | `csrc/common/` 中的 `types.h`、`EpairArchiveReader`、`EpairArchiveWriter` |

---

## 13. 待明确事项

- [ ] 非连续 NPU 节点（被单个 CPU 节点隔断）的合并策略（收益 vs 复杂度分析；架构预留，本阶段不实现）
- [ ] `ascend_ir.attrs` 完整 schema（等待 Python 侧 converter 正式接入后确定；当前 stub 实现中 attrs 可为空 `{}`）
- [ ] EP JSON `inputs` 中除 `as_tensor` / `as_scalar` / `as_int` / `as_none` 外，是否还有其他合法类型 key（等待 `torch._export.serde.schema.py` 版本确定）
