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
- C++ 侧加载 `.epair`，在目标设备上完成切图 → Codegen → 编译 → 部署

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
│  模块 2（C++）：切图（EpairPartitioner）                │
│  根据 ascend_ir 字段是否存在，对图进行分区               │
├────────────────────────────────────────────────────────┤
│  模块 3（C++）：编译后端（Backend）                     │
│  IUnitEmitter：emit 时随路完成编译，                    │
│  将编译产物写入输出 epair archive                       │
├────────────────────────────────────────────────────────┤
│  模块 4（C++）：异构代码生成（HeteroCodegen）           │
│  驱动 Emitter 生成 Runner 源码 → runner.so              │
│  最终产出：可部署 epair（权重 + NPU 模型 + Runner .so） │
└────────────────────────────────────────────────────────┘
```

| 模块 | 名称 | 语言 | 输入 | 输出 |
|------|------|------|------|------|
| 1 | EP → EPair 序列化 | Python | `ExportedProgram` | `.epair` 文件（IR + 权重） |
| 2 | 切图（EpairPartitioner） | C++ | `.epair` | `PartitionedGraph`（NPU/CPU 分区，带拓扑顺序） |
| 3 | 编译后端（Backend） | C++ | `ExecutionUnit`（`NpuSubgraph` / `CpuSegment`） | Emitter 实现 + 编译产物写入 archive |
| 4 | 异构代码生成（HeteroCodegen） | C++ | `PartitionedGraph` + `IUnitEmitter` 实例 | Runner `.so` + 可部署 epair |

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
  .epair 文件（输入 epair）
      │
      │ (4) EpairPartitioner::partition()
      │     EpairArchiveReader 读取 model.json + weights
      ▼
  PartitionedGraph（ExecutionUnit 列表，带拓扑顺序）
      │
      │ (5) HeteroCodegen::emit(graph, out_archive)
      │     ├─ CpuSegment  → ICpuUnitEmitter::emit()
      │     │    → 生成内联 at::_ops 调用代码
      │     └─ NpuSubgraph → IDeviceUnitEmitter::emit()
      │          → 触发 GE 编译（GeGraphBuilder + aclgrphBuildModel 或 GeSession）
      │          → ge_aot：将 .om 写入 out_archive
      │          → 生成对应执行代码（aot: 从 archive 加载执行；jit: 通过 Session 执行）
      │     SyncEmitter：每个 Device Emitter 之后插入 aclrtSynchronizeStream(g_stream)
      │
      │ (6) HeteroCodegen::compile_and_package(out_archive)
      │     系统编译器编译 runner.cpp → runner.so，写入 out_archive
      ▼
  输出 .epair（可部署：原始权重 + 编译后 NPU 模型 + Runner .so）
      │
      │ (7) load_runner(epair_path)
      ▼
  RunnerFn → run(inputs) → outputs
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

可部署 epair 在输入 epair 基础上额外包含：

```
model_compiled.epair（ZIP 结构）
├── ...（继承输入 epair 全部内容）
├── runner.so                              ← HeteroCodegen 编译产物
└── npu/
    ├── subgraph_0.om                      ← ge_aot 模式下的 NPU 编译产物
    └── subgraph_1.om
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

- 无 `ascend_ir` 字段的 node：C++ 侧保留为 CPU 节点，纳入 `CpuSegment`
- 有 `ascend_ir` 字段的 node：C++ 侧划入 NPU 子图（`NpuSubgraph`），由 GE 编译执行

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

### 5.2 Codegen 而非解释执行

C++ 侧采用 codegen 模型（对齐 AOTI）：

- `HeteroCodegen` 驱动各 `IUnitEmitter` 生成 Runner C++ 源码
- 源码编译为 `runner.so`，部署侧通过 `load_runner` 加载执行
- 不在运行时解释图结构，执行路径固定、可预测

### 5.3 格式克制扩展

对 PT2 格式仅做最小化扩展：

- 不新增顶层目录，不改变 weights/constants 存储方式
- 唯一新增文件：`manifest.json`
- 唯一格式修改：node JSON 对象上的可选 `ascend_ir` 字段
- 这确保 `.epair` 可被标准 PT2 工具部分读取（忽略 `ascend_ir` 字段即可）

### 5.4 后端可替换

`EmitterFactory` 根据 `CompileOptions.backend` 字符串决定 `IDeviceUnitEmitter` 实现（`ge_aot` 或 `ge_jit`），当前默认为 `ge_aot`。接入新 backend 只需实现新的 `IDeviceUnitEmitter`，不影响上下游接口。

### 5.5 节点级 IR，而非子图级

IR 转换粒度为单个节点（node），而非子图。这带来：

- 更简单的转换接口（`convert_node` 只看单个 node）
- 子图边界由 C++ 侧根据 `ascend_ir` 字段的连续性决定
- Python 侧不需要理解图的拓扑结构

---

## 6. C++ 模块 libtorch 复用原则

C++ 侧三个模块对 libtorch / CANN 的复用方案如下，集中说明以避免各模块重复引入不一致的依赖：

| 需求 | 复用方案 | 使用模块 |
|------|---------|---------|
| 读取 `.epair` ZIP | `caffe2::serialize::PyTorchStreamReader`（`EpairArchiveReader` 的底层） | 模块 2 |
| 反序列化 EP JSON | **nlohmann/json** 解析 `model.json`（`torch::export` C++ 无公开反序列化接口） | 模块 2 |
| CPU 节点代码生成 | 生成 `at::_ops::op_name::call(...)` 静态分发（与 AOTI `CppWrapperCpu` 一致） | 模块 3 |
| H2D / D2H 传输代码生成 | 生成 `at::_ops::to_dtype_layout::call(...)`，ATen dispatch 经 Ascend 设备后端处理 | 模块 3 |
| Tensor 内存管理 | `torch::Tensor` + `at::empty()` 等标准接口 | 模块 3、4 |
| 流同步 | `aclrtSynchronizeStream(g_stream)`（CANN runtime 通用接口） | 模块 4 |

---

## 7. C++ 模块间依赖约束

```
模块 2（EpairPartitioner）
    → libtorch（caffe2 序列化）+ nlohmann/json
    无 GE 依赖，可在无 CANN 环境下独立运行（用于格式验证）

模块 3（Backend）
    ICpuUnitEmitter（CpuSegmentEmitter）：无额外依赖
    GeAotEmitter：GE 编译模块（aclgrphBuildModel）+ ACL runtime
    GeJitEmitter：GE Session（内含 GE 编译器和 GE 执行器）

模块 4（HeteroCodegen）
    → libtorch（ATen 算子）+ CANN runtime（aclrtSynchronizeStream）
    通过 IUnitEmitter 接口与模块 3 交互，不直接依赖 GE 编译模块
```

**独立部署**：ge_aot 路径下，输出 epair 的运行侧只需 ACL runtime，不需要 GE 编译模块。

---

## 8. 典型端到端调用序列

```cpp
// ── 编译侧 ──────────────────────────────────────────────
// 步骤 1：切分
auto graph = EpairPartitioner::partition("model.epair");

// 步骤 2：Codegen + GE 编译 + 打包
HeteroCodegen codegen(
    CompileOptions{"ge_aot", "Ascend910B2", "allow_fp32_to_fp16"},
    CodegenOptions{"/tmp/build", ""});

EpairArchiveWriter out_archive("model_compiled.epair");
codegen.emit(graph, out_archive);          // 驱动各 Emitter；ge_aot 将 .om 写入 archive
codegen.compile_and_package(out_archive);  // runner.cpp → runner.so，写入 archive

// ── 部署侧 ──────────────────────────────────────────────
// 步骤 3：加载并执行
auto run = load_runner("model_compiled.epair");
std::vector<at::Tensor> outputs = run(inputs);
```
