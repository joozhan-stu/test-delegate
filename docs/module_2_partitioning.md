# 模块 2：C++ 切图（Partitioning）

> **状态**：设计草稿，待实现
>
> 本文档描述模块 2 的设计意图和接口约定，供后续 C++ 开发参考。

---

## 职责

读取 `.epair` 文件，根据每个节点是否含有 `ascend_ir` 字段，将计算图分区为：

- **NPU 子图**：由连续的 `ascend_ir` 节点组成，交由模块 3（GE 编译）处理
- **CPU 节点**：无 `ascend_ir` 字段的节点，由模块 4（libtorch）直接执行

---

## 输入 / 输出

| 项目 | 说明 |
|------|------|
| 输入 | `.epair` 文件路径（或已解析的 graph dict + weights） |
| 输出 | `PartitionedGraph`：NPU 子图列表 + CPU 节点列表，保留拓扑顺序和数据流依赖 |

---

## 核心数据结构（概念级）

```cpp
struct NodeIR {
    std::string op_type;
    std::map<std::string, Value> attrs;
};

struct NpuSubgraph {
    std::vector<Node> nodes;           // 按拓扑顺序排列的 NPU 节点
    std::vector<std::string> inputs;   // 子图输入（来自 CPU 节点或模型输入）
    std::vector<std::string> outputs;  // 子图输出（流向 CPU 节点或模型输出）
};

struct PartitionedGraph {
    std::vector<NpuSubgraph> npu_subgraphs;
    // CPU 节点保留为原始 EP 表示，由 libtorch 解释执行
    // 拓扑顺序通过节点名称引用维护
};
```

---

## 分区算法（概要）

1. **读取 graph**：通过 `PT2ArchiveReader` 读取 `models/model.json`，解析节点列表
2. **标注节点类型**：遍历节点，含 `ascend_ir` 字段的节点标记为 NPU，否则标记为 CPU
3. **识别连续 NPU 段**：将连续的 NPU 节点合并为一个 `NpuSubgraph`（注意：两个 NPU 节点之间若有 CPU 节点，则形成两个独立子图）
4. **提取子图边界**：
   - 子图输入：该子图内节点的输入，若来自子图外部（CPU 节点或模型输入）
   - 子图输出：该子图内节点的输出，若被子图外部节点（或模型输出）消费
5. **保留拓扑顺序**：`PartitionedGraph` 中的子图和 CPU 节点按原图拓扑顺序排列

---

## 关键设计决策

### 连续性合并策略

两个相邻的 NPU 节点合并为同一子图，中间若有 CPU 节点则强制断开。

这是最简单的策略；后续可扩展为基于内存、延迟等约束的启发式策略（不影响本模块接口）。

### 边界 Tensor 处理

子图边界处的 Tensor（从 CPU 流向 NPU，或从 NPU 流向 CPU）需要在调度阶段完成设备间传输（H2D / D2H）。本模块仅负责识别边界，不负责传输。

### 权重归属

权重（`data/weights/`）归属于包含对应节点的子图（NPU 子图或 CPU 节点）。权重的设备放置在模块 3 编译时确定。

---

## 与其他模块的接口

| 依赖 | 说明 |
|------|------|
| 上游（模块 1） | 读取 `.epair` 文件，使用 `PT2ArchiveReader` 和 `manifest.json` |
| 下游（模块 3） | 将 `NpuSubgraph`（含 `ascend_ir` 字段）传递给 GE 编译 |
| 下游（模块 4） | 将 `PartitionedGraph` 传递给调度器 |

---

## 待明确事项

- [ ] 非连续 NPU 节点（被单个 CPU 节点隔断）是否尝试合并？（需要分析收益与复杂度）
- [ ] 子图粒度的内存约束如何建模？
- [ ] `manifest.json` 中的 `converted_nodes` 计数是否足够验证切图正确性？
