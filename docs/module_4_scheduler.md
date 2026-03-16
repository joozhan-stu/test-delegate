# 模块 4：C++ 异构调度（Scheduler）

> **状态**：设计草稿，待实现
>
> 本文档描述模块 4 的设计意图和接口约定，供后续 C++ 开发参考。

---

## 职责

按拓扑顺序执行 `PartitionedGraph` 中的所有节点：

- **NPU 子图**：通过 GE `Session::RunGraph` 执行，输入/输出为 NPU 设备 Tensor
- **CPU 节点**：通过 libtorch（`torch::jit::getOperation` 或直接调用 ATen kernel）执行
- **设备间传输**：在 CPU → NPU 边界执行 H2D，在 NPU → CPU 边界执行 D2H

---

## 输入 / 输出

| 项目 | 说明 |
|------|------|
| 输入 | `PartitionedGraph` + 所有 `EngineHandle`（来自模块 3） + 模型输入 Tensor |
| 输出 | 模型输出 Tensor |

---

## 执行流程（概要）

```
模型输入 Tensor（CPU）
      │
      │ 按 PartitionedGraph 的拓扑顺序执行：
      │
      ├─ CPU 节点：直接调用 libtorch ATen kernel
      │
      ├─ NPU 子图边界（进入）：
      │     H2D：将 CPU Tensor 拷贝至 NPU 设备
      │
      ├─ NPU 子图：Session::RunGraph(graph_id, npu_inputs)
      │
      ├─ NPU 子图边界（退出）：
      │     D2H：将 NPU 输出 Tensor 拷贝至 CPU
      │
      └─ CPU 节点：继续 libtorch 执行
      │
      ▼
模型输出 Tensor（CPU）
```

---

## 核心接口（概念级）

```cpp
class HeteroScheduler {
public:
    HeteroScheduler(PartitionedGraph graph,
                    std::vector<EngineHandle> engines);

    // 给定输入，按拓扑顺序执行整图，返回输出
    std::vector<torch::Tensor> run(
        const std::vector<torch::Tensor>& inputs);

private:
    // 执行单个 NPU 子图
    std::vector<torch::Tensor> run_npu_subgraph(
        const NpuSubgraph& sg,
        const EngineHandle& engine,
        const std::vector<torch::Tensor>& inputs);

    // 执行单个 CPU 节点（libtorch fallback）
    torch::Tensor run_cpu_node(
        const Node& node,
        const std::vector<torch::Tensor>& inputs);
};
```

---

## 设备间传输策略

### H2D（Host to Device）

在 NPU 子图执行前，将 CPU 侧 Tensor 通过 ACL/GE API 上传至 NPU 设备内存。

### D2H（Device to Host）

在 NPU 子图执行后，若下游节点为 CPU 节点，将 NPU Tensor 下载至 CPU 内存。

若下游仍为 NPU 子图，可考虑保留在 NPU 侧，避免不必要的 D2H + H2D 往返（优化项，非初始版本必须）。

---

## libtorch Fallback

CPU 节点通过 libtorch 的 operator dispatch 机制执行：

- `node.target` 对应 ATen op（如 `aten::relu.default`）
- 通过 `torch::jit::findOperatorFor` 或直接调用 C++ ATen API 执行
- EP JSON 中的节点元信息（shape、dtype）用于校验输入输出

---

## 与其他模块的接口

| 依赖 | 说明 |
|------|------|
| 上游（模块 2） | 接收 `PartitionedGraph` |
| 上游（模块 3） | 接收 `EngineHandle` 列表（与 `NpuSubgraph` 一一对应） |
| 外部调用方 | 提供 `run(inputs)` 接口，返回模型输出 |

---

## 待明确事项

- [ ] NPU → NPU 传输（同一设备相邻子图之间）是否可以跳过 D2H + H2D？
- [ ] 异步执行（子图流水线）是否在初始版本中支持？
- [ ] libtorch fallback 的算子查找方式（JIT dispatch vs 直接 C++ ATen 调用）
- [ ] 输入/输出 Tensor 的内存布局对齐（NCHW vs NHWC 等格式转换）
