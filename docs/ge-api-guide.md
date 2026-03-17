# GE API 使用指南

> 面向 torch-delegate C++ 侧开发者（模块 3：Backend Compiler / 模块 4：Scheduler）
>
> 所有 API 均来自 `ge/inc/external/` 目录下的合法外部接口。

---

## 目录

1. [概述](#1-概述)
2. [核心数据结构](#2-核心数据结构)
3. [构建计算图：EsGraphBuilder + CompliantNodeBuilder](#3-构建计算图)
4. [在线编译与执行：GeSession（v2）](#4-在线编译与执行gesession-v2)
5. [离线编译与执行：aclgrphBuildModel + aclmdl](#5-离线编译与执行)
6. [工具函数](#6-工具函数)
7. [常见问题与注意事项](#7-常见问题与注意事项)

---

## 1. 概述

### 1.1 两条执行路径

| 路径 | 构图 | 编译 | 执行 | 适用场景 |
|------|------|------|------|----------|
| **在线** | `EsGraphBuilder` + `CompliantNodeBuilder` | `GeSession::CompileGraph` | `GeSession::RunGraphWithStreamAsync` | 动态 shape、运行时才确定输入 |
| **离线** | 同上 | `aclgrphBuildModel` → `.om` 文件 | `aclmdlLoadFromFile` + `aclmdlExecuteAsyncV2` | 产物固化部署 |

两条路径在**构图阶段完全相同**，区别只在编译和执行阶段。

### 1.2 头文件与链接库对照表

| 头文件 | 提供内容 | 链接库 |
|--------|----------|--------|
| `ge/ge_api_v2.h` | `GeSession`, `GEInitializeV2`, `GEFinalizeV2` | `libge_runner_v2.so` |
| `ge/ge_ir_build.h` | `aclgrphBuildModel`, `aclgrphSaveModel`, `ModelBufferData` | `libge_compiler.so` |
| `ge/eager_style_graph_builder/cpp/compliant_node_builder.h` | `CompliantNodeBuilder`, `AddEdgeAndUpdatePeerDesc`, `CreateFrom` | `libge_graph.so` |
| `ge/eager_style_graph_builder/cpp/es_graph_builder.h` | `EsGraphBuilder` | `libge_graph.so` |
| `ge/ge_graph_compile_summary.h` | `CompiledGraphSummary` | `libge_runner_v2.so` |
| `ge/ge_utils.h` | `GeUtils::InferShape`, `CheckNodeSupportOnAicore` | `libge_graph.so` |
| `acl/acl_mdl.h` | `aclmdlLoadFromFile`, `aclmdlExecuteAsyncV2` 等 | `libascendcl.so` |

> `ge_api_v2.h` 已包含 `ge_ir_build.h`、`graph/graph.h`、`graph/tensor.h`，在线路径通常只需引入 `ge_api_v2.h`。

### 1.3 与 torch-delegate 项目的关系

```
模块 2（Python 切图）
    │  NpuSubgraph（含 ascend_ir 标注）
    ▼
模块 3（BackendCompiler，C++）
    │  EsGraphBuilder + CompliantNodeBuilder  ──→  ge::Graph
    ├─[在线]  GeSession::AddGraph + CompileGraph  ──→  EngineHandle
    └─[离线]  aclgrphBuildModel → .om
                 │
    ▼            ▼
模块 4（Scheduler，C++）
    ├─[在线]  GeSession::RunGraphWithStreamAsync
    └─[离线]  aclmdlExecuteAsyncV2
```

---

## 2. 核心数据结构

### 2.1 `ge::Graph`

**头文件**：`graph/graph.h`（通过 `ge_api_v2.h` 间接引入）

在 `EsGraphBuilder` 路径下，`ge::Graph` 由 `BuildAndReset()` 返回，**不需要手动构造**。开发中直接使用 `std::unique_ptr<ge::Graph>` 持有即可。

```cpp
// BuildAndReset 返回图对象
auto graph = gb->BuildAndReset({output_holder});

// 图可视化（输出 ONNX 格式文件，用于调试）
graph->DumpToFile(ge::Graph::DumpFormat::kOnnx, ge::AscendString("debug_graph"));
// 或通过全局函数：
const char *f = "debug.onnx";
ge::aclgrphDumpGraph(*graph, f, strlen(f));
```

### 2.2 `EsTensorHolder`

**头文件**：`ge/eager_style_graph_builder/cpp/es_tensor_holder.h`（通过 `es_graph_builder.h` 引入）

`EsTensorHolder` 是 ES 构图体系中流转的核心对象，代表图中某个节点的某个输出端口。`EsGraphBuilder` 的所有创建方法、`CompliantNodeBuilder::Build()` 包装后，都以 `EsTensorHolder` 的形式在函数间传递。

```cpp
// 从 EsTensorHolder 获取生产者节点和输出端口（用于连边）
auto *producer_node = holder.GetProducer();   // GNode*
int32_t out_index   = holder.GetOutIndex();   // 输出端口索引
```

`AddEdgeAndUpdatePeerDesc` 连边时应从 `EsTensorHolder` 读取这两个信息，不要硬编码端口号。

### 2.3 `ModelBufferData`

**头文件**：`ge/ge_ir_build.h`

```cpp
struct ModelBufferData {
  std::shared_ptr<uint8_t> data = nullptr;
  uint64_t length;
};
```

离线编译的产物容器。`aclgrphBuildModel` 将编译结果写入此结构，`aclgrphSaveModel` 将其序列化为 `.om` 文件。在线模式下也可通过 `GeSession::GetCompiledModel` 获取。

---

## 3. 构建计算图

### 3.1 ES 包装函数的本质（重要背景）

GE 仓**不对外发布任何算子的 ES 包装函数**（如 `MatMul()`、`Add()` 等）。这些函数由 CMake 工具 `add_es_library_and_whl` 从算子原型注册（`REG_OP`）**代码生成**，是各使用方工程的私有产物。

因此，torch-delegate 构建任意算子节点的**唯一合法方式**是 `CompliantNodeBuilder`。

> UT 代码中出现的 `phony_1i_1o()`、`Add()` 等函数，是 UT 工程自己通过 `stub_geir_ops.cc` 注册 `REG_OP` 后代码生成的，不代表 GE 公开提供这些接口。

### 3.2 `EsGraphBuilder` + `CompliantNodeBuilder` 构图

**头文件**：
- `ge/eager_style_graph_builder/cpp/es_graph_builder.h`
- `ge/eager_style_graph_builder/cpp/compliant_node_builder.h`

两者必须配合使用：
- `EsGraphBuilder` 持有 `ge::Graph` 对象，提供创建输入/常量节点、最终 `BuildAndReset` 的能力
- `CompliantNodeBuilder` 接受 `ge::Graph*`（从 `EsGraphBuilder` 获取），动态构建任意 `op_type` 的算子节点（`GNode`）
- 构建完节点、连完边后，通过 `GetCGraphBuilder()->GetTensorHolderFromNode(node, idx)` 将 `GNode` 包装回 `EsTensorHolder`，才能传给 `BuildAndReset`

#### 获取 `ge::Graph*`

```cpp
auto gb = std::make_unique<ge::es::EsGraphBuilder>("my_graph");

// GetCGraphBuilder() 返回 EsCGraphBuilder*，GetGraph() 返回底层 ge::Graph*
auto *c_builder = gb->GetCGraphBuilder();
auto *ge_graph  = static_cast<ge::Graph *>(static_cast<void *>(c_builder->GetGraph()));
```

#### 完整构图流程（以 `MatMulV2` 为例）

```cpp
#include "ge/eager_style_graph_builder/cpp/es_graph_builder.h"
#include "ge/eager_style_graph_builder/cpp/compliant_node_builder.h"

using namespace ge::es;

// 1. 创建图构建器
auto gb = std::make_unique<EsGraphBuilder>("matmul_graph");
auto *c_builder = gb->GetCGraphBuilder();
auto *ge_graph  = static_cast<ge::Graph *>(static_cast<void *>(c_builder->GetGraph()));

// 2. 创建图输入节点（index 从 0 连续递增）
auto x1 = gb->CreateInput(0, "x1", ge::DT_FLOAT, ge::FORMAT_ND, {2, 3});
auto x2 = gb->CreateInput(1, "x2", ge::DT_FLOAT, ge::FORMAT_ND, {3, 4});

// 3. 构建算子节点
auto node = CompliantNodeBuilder(ge_graph)
    .OpType("MatMulV2")          // 对应 ascend_ir.op_type，直接使用字符串
    .Name("matmul_0")            // 全图唯一的节点名
    .IrDefInputs({
        {"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""},
        // 可选输入示例：{"bias", CompliantNodeBuilder::kEsIrInputOptional, ""},
    })
    .IrDefOutputs({
        {"y", CompliantNodeBuilder::kEsIrOutputRequired, ""},
    })
    .IrDefAttrs({
        // {属性名, 必需/可选, 类型字符串, 默认值}
        {"transpose_x1", CompliantNodeBuilder::kEsAttrOptional, "Bool", CreateFrom(false)},
        {"transpose_x2", CompliantNodeBuilder::kEsAttrOptional, "Bool", CreateFrom(false)},
    })
    .InstanceOutputShape("y", {2, 4})
    .InstanceOutputDataType("y", ge::DT_FLOAT)
    .InstanceOutputFormat("y", ge::FORMAT_ND)
    .Build();

// 4. 连边：从 EsTensorHolder 取 producer + out_index，不要硬编码
AddEdgeAndUpdatePeerDesc(*ge_graph, *x1.GetProducer(), x1.GetOutIndex(), node, 0);
AddEdgeAndUpdatePeerDesc(*ge_graph, *x2.GetProducer(), x2.GetOutIndex(), node, 1);

// 5. 将 GNode 包装回 EsTensorHolder（BuildAndReset 需要 EsTensorHolder）
auto result = EsTensorHolder(c_builder->GetTensorHolderFromNode(node, 0));

// 6. 构建图
auto graph = gb->BuildAndReset({result});
```

#### 创建常量节点

```cpp
// 多维 Const（类型由模板推导）
auto c_float = gb->CreateConst(std::vector<float>{1.0f, 2.0f}, std::vector<int64_t>{2});
auto c_int64 = gb->CreateConst(std::vector<int64_t>{128, 256}, std::vector<int64_t>{2});

// 泛型版本（需显式指定 DataType，用于 BF16 等无对应 C++ 类型的格式）
auto c_bf16 = gb->CreateConst(std::vector<uint16_t>{...}, dims, ge::DT_BF16);

// 一维 Vector 常量（适合 shape 参数等）
auto v = gb->CreateVector(std::vector<int64_t>{64, 64});

// 标量常量
auto s = gb->CreateScalar(static_cast<int64_t>(42));
```

#### 批量创建输入

```cpp
// 编译期确定数量（C++17 结构化绑定）
auto [in0, in1] = gb->CreateInputs<2>();

// 运行期动态数量
std::vector<EsTensorHolder> inputs = gb->CreateInputs(num_inputs);
```

#### 动态输入数量（variadic 算子）

```cpp
// 例如 Concat 算子，输入数量在运行时确定
auto node = CompliantNodeBuilder(ge_graph)
    .OpType("ConcatV2")
    .Name("concat_0")
    .IrDefInputs({
        {"x",           CompliantNodeBuilder::kEsIrInputDynamic,  ""},
        {"concat_dim",  CompliantNodeBuilder::kEsIrInputRequired, ""},
    })
    .InstanceDynamicInputNum("x", static_cast<int32_t>(num_inputs))
    .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
    .Build();
```

### 3.3 `IrAttrDef` 类型字符串取值表

`attr_data_type` 字段大小写敏感，必须与算子 IR 原型定义精确匹配。torch-delegate 的 Python 侧 converter 负责将 PyTorch 属性类型映射到对应字符串后写入 `ascend_ir.attrs`：

| 类型字符串 | C++ 类型 | `CreateFrom` 示例 |
|------------|----------|-------------------|
| `"Bool"` | `bool` | `CreateFrom(false)` |
| `"Int"` | `int64_t` | `CreateFrom(static_cast<int64_t>(3))` |
| `"Float"` | `float` | `CreateFrom(1.0f)` |
| `"String"` | `ge::AscendString` | `CreateFrom(ge::AscendString("NCHW"))` |
| `"ListInt"` | `std::vector<int64_t>` | `CreateFrom(std::vector<int64_t>{1,1,1,1})` |
| `"ListFloat"` | `std::vector<float>` | `CreateFrom(std::vector<float>{0.1f})` |
| `"ListBool"` | `std::vector<bool>` | `CreateFrom(std::vector<bool>{true, false})` |
| `"VT_TENSOR"` | `ge::Tensor` | 常量权重，见 `EsCreateConst` 实现 |

> `"Bool"` 不能写成 `"bool"`，`"Int"` 不能写成 `"int"`，错误类型字符串会导致属性注册静默失败。

`CreateFromIfNotEqual` 用于可选属性优化——仅当值不等于默认值时才写入节点，避免冗余：

```cpp
// groups 默认为 1，仅分组卷积时才需要写入
AttrValue av = ge::es::CreateFromIfNotEqual(static_cast<int64_t>(groups), int64_t{1});
```

---

## 4. 在线编译与执行：GeSession（v2）

**头文件**：`ge/ge_api_v2.h`
**链接库**：`libge_runner_v2.so`

### 4.1 GE 全局初始化与清理

```cpp
// 进程启动时调用一次
std::map<ge::AscendString, ge::AscendString> ge_options = {
    {ge::AscendString("ge.exec.deviceId"), ge::AscendString("0")},
    {ge::AscendString("ge.graphRunMode"),  ge::AscendString("0")},  // 0=推理
};
ge::GEInitializeV2(ge_options);

// 进程退出时调用一次
ge::GEFinalizeV2();

// 错误信息查询
ge::AscendString err_msg = ge::GEGetErrorMsgV3();
```

### 4.2 `GeSession` 生命周期

```cpp
std::map<ge::AscendString, ge::AscendString> session_options;
ge::GeSession session(session_options);

// ── 编译阶段 ──────────────────────────────────────────────────────────────

// AddGraph：ge::Graph 内部是共享指针，AddGraph 后所有权共享，无生命周期问题，推荐使用
// 注意：编译过程中 GE 可能修改图对象内部状态，若后续还需将此 graph 用于其他用途（如再次编译），
//       应在 AddGraph 前自行保存一份，或改用 AddGraphClone
session.AddGraph(graph_id, graph);
session.AddGraph(graph_id, graph, per_graph_options);  // 附带图级编译选项

// AddGraphClone：对图做深拷贝后再注册，编译不影响原始 graph 对象
// 适用场景：同一张 graph 需要以不同选项编译多次，或编译后还需复用原始 graph
// 注意：深拷贝有额外开销，大多数场景不需要
session.AddGraphClone(graph_id, graph);

// 编译（静态 shape）
session.CompileGraph(graph_id);

// 编译（动态 shape：传入示例输入以推导形状范围）
// sample_inputs 数量必须与图的输入节点数量一致
std::vector<ge::Tensor> sample_inputs = { /* ... */ };
session.CompileGraph(graph_id, sample_inputs);

// ── 执行阶段 ──────────────────────────────────────────────────────────────

// 推荐：流异步执行，在指定 stream 上投递 kernel，立即返回
// 同步操作（aclrtSynchronizeStream）应在调用方外部统一管理
void *stream = nullptr;  // 由调用方通过 aclrtCreateStream(&stream) 创建
std::vector<gert::Tensor> inputs, outputs;
session.RunGraphWithStreamAsync(graph_id, stream, inputs, outputs);

// 执行完后在外部同步 stream
// aclrtSynchronizeStream(stream);

// ── 清理 ──────────────────────────────────────────────────────────────────
session.RemoveGraph(graph_id);
```

> **为什么推荐 `RunGraphWithStreamAsync`**：同步粒度由调用方控制，适合流水线、多图并发等场景；同步在外部做也更便于性能分析和错误定位。

### 4.3 `CompiledGraphSummary`：编译结果查询

```cpp
auto summary = session.GetCompiledGraphSummary(graph_id);

bool is_static = summary->IsStatic();  // true 表示静态图

size_t const_mem_size = 0, feature_mem_size = 0;
summary->GetConstMemorySize(const_mem_size);     // 权重/常量内存
summary->GetFeatureMemorySize(feature_mem_size); // 中间特征图内存

// 查询输出信息（用于预分配输出 buffer）
std::vector<ge::Shape>    output_shapes;
std::vector<ge::DataType> output_dtypes;
summary->GetOutputShapes(output_shapes);
summary->GetOutputDtypes(output_dtypes);
```

### 4.4 内存管理（高级用法）

适用于需要自定义内存分配策略的场景（如统一内存池）：

```cpp
// 设置常量内存基地址（编译后、加载前；仅允许设置一次）
session.SetGraphConstMemoryBase(graph_id, const_mem_ptr, const_mem_size);

// 更新特征图内存基地址（每次推理前可更新）
session.UpdateGraphFeatureMemoryBase(graph_id, feature_mem_ptr, feature_mem_size);

// 注册外部内存分配器
session.RegisterExternalAllocator(stream, allocator);
session.UnregisterExternalAllocator(stream);
```

### 4.5 获取编译产物

```cpp
ge::ModelBufferData model_buffer;
session.GetCompiledModel(graph_id, model_buffer);
// 可进一步通过 aclgrphSaveModel 保存为 .om 文件
```

---

## 5. 离线编译与执行

离线路径分两阶段，通常在不同进程/时间点执行：
- **编译阶段**（构建时）：`aclgrphBuildModel` → `.om` 文件
- **执行阶段**（推理时）：`aclmdl` 系列接口加载并执行 `.om`

### 5.1 离线编译：`aclgrphBuildModel`

**头文件**：`ge/ge_ir_build.h`

```cpp
// 1. 初始化编译环境（进程级，调用一次）
std::map<ge::AscendString, ge::AscendString> global_opts = {
    {ge::AscendString("ge.exec.deviceId"), ge::AscendString("0")},
};
ge::aclgrphBuildInitialize(global_opts);

// 2. 使用 EsGraphBuilder + CompliantNodeBuilder 构建 ge::Graph（同第 3 章）
auto graph = BuildMyGraph();

// 3. 编译为 ModelBufferData
std::map<ge::AscendString, ge::AscendString> build_opts = {
    {ge::AscendString(ge::ir_option::SOC_VERSION),   ge::AscendString("Ascend910B2")},
    {ge::AscendString(ge::ir_option::PRECISION_MODE), ge::AscendString("allow_fp32_to_fp16")},
};
ge::ModelBufferData model_buffer;
ge::aclgrphBuildModel(*graph, build_opts, model_buffer);

// 4. 保存为 .om 文件
ge::aclgrphSaveModel("output.om", model_buffer);

// 5. 清理编译环境
ge::aclgrphBuildFinalize();
```

关键编译选项：

| 选项键 | 说明 | 示例值 |
|--------|------|--------|
| `ge::ir_option::SOC_VERSION` | 目标芯片型号 | `"Ascend910B2"` |
| `ge::ir_option::PRECISION_MODE` | 精度模式 | `"allow_fp32_to_fp16"`, `"force_fp16"` |
| `"ge.exec.deviceId"` | 目标设备 ID | `"0"` |

多图捆绑编译（共享内存或保证参数一致性）：

```cpp
std::vector<ge::GraphWithOptions> graphs_with_opts = {
    {*graph1, build_opts1},
    {*graph2, build_opts2},
};
ge::ModelBufferData bundle_model;
ge::aclgrphBundleBuildModel(graphs_with_opts, bundle_model);
ge::aclgrphBundleSaveModel("bundle.om", bundle_model);
```

### 5.2 离线执行：`aclmdl` 接口

**头文件**：`acl/acl_mdl.h`
**链接库**：`libascendcl.so`

#### 完整执行流程

```cpp
#include "acl/acl_mdl.h"

// ── 加载模型 ──────────────────────────────────────────────────────────────

// 方式 1：从文件加载（系统管理内存，最简单）
uint32_t model_id = 0;
aclmdlLoadFromFile("output.om", &model_id);

// 方式 2：从内存加载（已将 .om 读入内存时使用）
// aclmdlLoadFromMem(model_ptr, model_size, &model_id);

// 方式 3：从文件加载，用户自管理 work/weight 内存（高性能场景）
// size_t work_size = 0, weight_size = 0;
// aclmdlQuerySize("output.om", &work_size, &weight_size);
// void *work_ptr = nullptr, *weight_ptr = nullptr;
// aclrtMalloc(&work_ptr, work_size, ACL_MEM_MALLOC_NORMAL_ONLY);
// aclrtMalloc(&weight_ptr, weight_size, ACL_MEM_MALLOC_NORMAL_ONLY);
// aclmdlLoadFromFileWithMem("output.om", &model_id, work_ptr, work_size, weight_ptr, weight_size);

// ── 查询模型 IO 信息 ───────────────────────────────────────────────────────

aclmdlDesc *model_desc = aclmdlCreateDesc();
aclmdlGetDesc(model_desc, model_id);

size_t num_inputs  = aclmdlGetNumInputs(model_desc);
size_t num_outputs = aclmdlGetNumOutputs(model_desc);

// 查询各输入/输出的 buffer 大小（用于分配 device 内存）
for (size_t i = 0; i < num_inputs; ++i) {
    size_t size = aclmdlGetInputSizeByIndex(model_desc, i);
    // aclmdlGetInputFormat(model_desc, i) → aclFormat
    // aclmdlGetInputDataType(model_desc, i) → aclDataType
    // aclmdlGetInputDims(model_desc, i, &dims) → shape
}

// ── 构建输入/输出 Dataset ──────────────────────────────────────────────────

aclmdlDataset *input_dataset  = aclmdlCreateDataset();
aclmdlDataset *output_dataset = aclmdlCreateDataset();

// 为每个输入分配 device 内存并挂载
for (size_t i = 0; i < num_inputs; ++i) {
    size_t size = aclmdlGetInputSizeByIndex(model_desc, i);
    void *dev_ptr = nullptr;
    aclrtMalloc(&dev_ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY);
    // 将 host 数据拷贝到 device：aclrtMemcpy(dev_ptr, size, host_ptr, size, ACL_MEMCPY_HOST_TO_DEVICE)
    aclDataBuffer *buf = aclCreateDataBuffer(dev_ptr, size);
    aclmdlAddDatasetBuffer(input_dataset, buf);
}

// 为每个输出分配 device 内存并挂载
for (size_t i = 0; i < num_outputs; ++i) {
    size_t size = aclmdlGetOutputSizeByIndex(model_desc, i);
    void *dev_ptr = nullptr;
    aclrtMalloc(&dev_ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY);
    aclDataBuffer *buf = aclCreateDataBuffer(dev_ptr, size);
    aclmdlAddDatasetBuffer(output_dataset, buf);
}

// ── 执行推理 ──────────────────────────────────────────────────────────────

// 推荐：异步执行，在指定 stream 上投递 kernel
void *stream = nullptr;
aclrtCreateStream(&stream);

aclmdlExecuteAsyncV2(model_id, input_dataset, output_dataset, stream, nullptr);

// 同步等待（在外部统一管理）
aclrtSynchronizeStream(stream);

// 读取输出（output_dataset 中的 buffer 已包含结果）
for (size_t i = 0; i < num_outputs; ++i) {
    aclDataBuffer *buf = aclmdlGetDatasetBuffer(output_dataset, i);
    void *dev_ptr = aclGetDataBufferAddr(buf);
    size_t size   = aclGetDataBufferSizeV2(buf);
    // aclrtMemcpy(host_ptr, size, dev_ptr, size, ACL_MEMCPY_DEVICE_TO_HOST)
}

// ── 清理 ──────────────────────────────────────────────────────────────────

// 销毁 buffer 和 dataset
for (size_t i = 0; i < num_inputs; ++i) {
    aclDataBuffer *buf = aclmdlGetDatasetBuffer(input_dataset, i);
    aclrtFree(aclGetDataBufferAddr(buf));
    aclDestroyDataBuffer(buf);
}
for (size_t i = 0; i < num_outputs; ++i) {
    aclDataBuffer *buf = aclmdlGetDatasetBuffer(output_dataset, i);
    aclrtFree(aclGetDataBufferAddr(buf));
    aclDestroyDataBuffer(buf);
}
aclmdlDestroyDataset(input_dataset);
aclmdlDestroyDataset(output_dataset);
aclmdlDestroyDesc(model_desc);
aclmdlUnload(model_id);
aclrtDestroyStream(stream);
```

#### `aclmdlExecuteAsyncV2` vs `aclmdlExecuteAsync`

| 接口 | 签名差异 | 推荐场景 |
|------|----------|----------|
| `aclmdlExecuteAsyncV2` | 有 `aclmdlExecConfigHandle*` 参数（传 `nullptr` 使用默认配置） | 推荐，接口更完整 |
| `aclmdlExecuteAsync` | 无 config handle | 旧代码兼容 |
| `aclmdlExecuteV2` | 同步版本，内部自行等待完成 | 不推荐，sync 粒度由接口内部控制 |

### 5.3 在线 vs 离线路径选择建议

| 维度 | `GeSession`（在线） | `aclgrphBuildModel` + `aclmdl`（离线） |
|------|--------------------|-----------------------------------------|
| 产物 | 内存中，与 session 绑定 | `.om` 文件，可持久化复用 |
| 动态 shape | 运行时传入示例输入推导 | 需编译时枚举档位 |
| 适用场景 | 开发调试、动态输入 | 生产部署、固定模型 |

---

## 6. 工具函数

**头文件**：`ge/ge_utils.h`、`ge/ge_ir_build.h`

```cpp
// ── 形状推导（仅 shape 推导，不做常量折叠等优化）────────────────────────
std::vector<ge::Shape> input_shapes = {ge::Shape({2, 3}), ge::Shape({3, 4})};
ge::GeUtils::InferShape(*graph, input_shapes);

// ── AICore 支持性检查（可用于切图决策）─────────────────────────────────────
bool is_supported = false;
ge::AscendString reason;
ge::GeUtils::CheckNodeSupportOnAicore(node, is_supported, reason);
if (!is_supported) {
    // reason.GetString() 包含不支持的原因
}

// ── IR 版本查询 ────────────────────────────────────────────────────────────
int32_t major = 0, minor = 0, patch = 0;
ge::aclgrphGetIRVersion(&major, &minor, &patch);
```

---

## 7. 常见问题与注意事项

### GE 不提供预建的算子 ES 包装函数

不要写 `#include "es_MatMul.h"` 或调用 `MatMul(x, w, nullptr, true)`——这些头文件在 GE 仓中不存在。所有算子节点必须通过 `CompliantNodeBuilder` 用字符串 `OpType` 动态构建。

### `GNode` 不能直接作为图的输出

`BuildAndReset` 接受 `EsTensorHolder`，不接受 `GNode`。构建完节点后必须包装：

```cpp
// ❌ 错误：类型不匹配
gb->BuildAndReset({node});

// ✓ 正确
auto holder = EsTensorHolder(c_builder->GetTensorHolderFromNode(node, 0));
gb->BuildAndReset({holder});
```

### `AddGraph` vs `AddGraphClone`

`ge::Graph` 内部以共享指针实现，`AddGraph` 传入 session 后所有权共享，不存在调用方"提前释放"导致悬空的问题。**推荐默认使用 `AddGraph`**，性能更好。

需要使用 `AddGraphClone` 的场景很少，仅限于：GE 编译过程中可能修改图对象内部状态，若编译后还需将**同一个** `graph` 对象用于其他用途（例如以不同选项再次编译），才需要通过 Clone 隔离副作用。大多数情况下，一张图只编译一次，不需要 Clone。

```cpp
// 推荐：共享所有权，无额外开销
session.AddGraph(id, *graph);

// 仅在需要编译后复用原始 graph 对象时才用 Clone（深拷贝，有额外开销）
session.AddGraphClone(id, *graph);
```

### `IrDefAttrs` 类型字符串大小写敏感

`"Bool"` 不可写成 `"bool"`，`"Int"` 不可写成 `"int"`，错误会导致属性注册静默失败，运行时行为异常难以定位。

### `std::string` vs `AscendString`

v2 API 全面使用 `ge::AscendString`。`ge_ir_build.h` 中的 `std::string` 版本已标记为 `ATTRIBUTED_DEPRECATED`，新代码使用 `AscendString` 重载：

```cpp
// ❌ 已弃用
aclgrphBuildModel(*graph, std::map<std::string, std::string>{...}, model);

// ✓ 推荐
aclgrphBuildModel(*graph, std::map<ge::AscendString, ge::AscendString>{...}, model);
```

### `GeSession` vs `Session`

- `Session`（`ge/ge_api.h` + `libge_runner.so`）：旧版，含 Feed/Fetch 接口，与 DataFlow 耦合
- `GeSession`（`ge/ge_api_v2.h` + `libge_runner_v2.so`）：新版，**torch-delegate 应使用此版本**

### 图可视化调试

构图完成后、提交编译前输出 ONNX 文件，可通过 Netron 可视化：

```cpp
graph->DumpToFile(ge::Graph::DumpFormat::kOnnx, ge::AscendString("debug"));
// 或：
const char *f = "debug.onnx";
ge::aclgrphDumpGraph(*graph, f, strlen(f));
```
