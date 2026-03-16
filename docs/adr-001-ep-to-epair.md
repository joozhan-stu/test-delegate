# ADR-001：EP to EPair — 在 EP JSON 中内联 Ascend IR 标注

**状态**：已接受
**日期**：2026-03-16
**作者**：TorchDelegate 项目组

---

## 背景

TorchDelegate IR Archive 模式需要一种中间格式，满足以下约束：

1. **携带 Ascend IR 信息**：Python 侧完成 aten op → Ascend IR 的转换，结果需落盘，供 C++ 侧使用
2. **保留切图灵活性**：切图不在 Python 侧完成，C++ 侧根据硬件配置、内存约束等动态决定子图边界
3. **兼容 PT2 工具链**：格式应尽量与 PyTorch 标准格式兼容，减少重复实现
4. **权重存储复用**：不重新发明权重序列化格式，直接复用 PT2Archive 的权重存储机制

现有选项：

- 直接使用标准 `.pt2` 格式：不携带 Ascend IR 信息，目标机器需重新转换，不满足需求（因为 TorchAir 中，负责 `Aten Op` 到 `Ascend IR` 转换的是 Python 代码，因此 IR 转换需要在 Python 侧完成，而目标机器可能无 Python 上下文，无法调用 TorchAir ）
- 完全自定义格式：灵活但工作量大，且与 PT2 工具链不兼容
- 在 PT2 格式基础上最小化扩展：满足所有约束，工作量最小

---

## 决策

### 1. 复用 PT2Archive 格式（文件结构、路径常数、权重存储完全相同）

使用 `torch.export.pt2_archive.PT2ArchiveWriter/Reader` 作为底层序列化机制。

路径常数统一来自 `torch.export.pt2_archive.constants`：

- `MODELS_FILENAME_FORMAT`（`models/model.json`）
- `WEIGHTS_DIR`（`data/weights/`）
- `CONSTANTS_DIR`（`data/constants/`）
- 等

权重存储直接复用 `_package_state_dict` 和 `_package_constants`，不引入新的存储格式。

**理由**：最小化实现工作量；权重存储是成熟实现，不应重复发明。

### 2. 仅新增 `manifest.json` 和 node 上的可选 `ascend_ir` 字段

两处格式扩展：

**`manifest.json`**（新增文件）：

```json
{
  "version": 1,
  "backend_name": "ascend_ge",
  "total_nodes": 10,
  "converted_nodes": 7
}
```

**node 对象上的 `ascend_ir` 字段**（可选，内联到 `models/model.json`）：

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

`ascend_ir` 字段不重复 EP JSON 中已有的信息（shape、dtype、输入输出引用关系均已在 EP JSON 中），仅包含 Ascend 侧所需的算子类型和属性。

**理由**：内联设计避免了 node IR 文件与 EP JSON 之间的对齐问题（节点引用、顺序同步等）；EP JSON 已有节点索引，内联字段自然保持对应关系。

### 3. IR 转换为节点级，而非子图级

`NodeIRConverter.convert_node(node)` 接收单个 `torch.fx.Node`，返回单个 `NodeIR` 或 `None`。

**理由**：

- 接口更简单，converter 实现者无需理解图拓扑
- 子图边界由 C++ 侧决定，Python 侧不需要感知
- 节点级标注更灵活：C++ 侧可根据连续性、内存约束等动态合并或拆分子图

### 4. 切图推迟至 C++ 侧

Python 侧仅做 IR 标注（哪些节点可以在 NPU 上运行），不做实际的图分区。

**理由**：

- 用户环境可能只有 C++

### 5. `export_to_epair` API 不暴露 `converter` 参数

```python
def export_to_epair(ep: ExportedProgram, output_path: str) -> None:
    EpairWriter(AscendGEStubConverter()).write(ep, output_path)
```

内部 converter 选择对用户不可见。

**理由**：

- 简化公开 API，降低用户心智负担
- 正式接入 GE 组件时，仅需修改内部实现，不影响用户代码
- 当前阶段只有一个 converter，暴露参数会造成不必要的抽象

---

## 被否决的方案

### 方案 A：子图级 IR 转换

在 Python 侧识别连续的 NPU 节点，合并为子图，对子图整体进行 IR 转换。

**否决原因**：

- Python 侧需要实现图分区逻辑（连通分量、边界处理），复杂度高
- 切图结果固化在 `.epair` 中，C++ 侧失去调整灵活性
- 子图级 IR 与 EP JSON 的对应关系更难维护

### 方案 B：独立 `node_irs/` 目录存储

将 Ascend IR 信息存储在单独的目录/文件中，通过节点名称与 EP JSON 中的节点对应。

```
data/node_irs/
    node_irs_config.json   # {node_name: {op_type, attrs}}
```

**否决原因**：

- 需要在 reader/writer 两侧维护节点名称到 IR 的映射，存在对齐风险
- EP JSON 结构修改（如节点重命名）会导致 node_irs 失效
- 内联设计更直观，读者查看单个节点时即可看到其 IR 信息

### 方案 C：在 Python 侧切图

Python 侧直接调用 `torch.fx.passes.operator_support` 等工具完成切图，将 NPU 子图和 CPU 子图分别序列化。

**否决原因**：

- 用户环境可能只有 C++

---

## 后果

### 积极影响

- Python 侧实现简单，职责单一（标注 + 序列化）
- `.epair` 可被标准 PT2 工具部分读取（忽略 `ascend_ir` 字段即可）
- 同一 `.epair` 可在不同硬件配置下复用，切图策略在 C++ 侧调整

### 需要接受的代价

- C++ 侧需要自行实现切图逻辑（模块 2），读取 `ascend_ir` 字段并进行图分区
- `ascend_ir` 字段是非标准扩展，EP JSON 的 schema 校验（如果启用）可能需要跳过此字段
- 节点级 IR 标注意味着 C++ 侧负责算子融合和子图合并，这是必要的复杂性

---

## 相关文档

- [整体架构](architecture.md)
- [模块 2：C++ 切图](module_2_partitioning.md)
- [PT2 格式文档](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/export/pt2_archive.html)
