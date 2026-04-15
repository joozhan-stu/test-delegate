# 编译后端与异构调度模块设计

## 设计范围

### 覆盖范围

torch-delegate 支持以下算子场景：

| 场景 | 描述 | Converter | GE IR | 执行位置 | 本模块支持 |
|------|------|------------|--------|----------|------------|
| **场景 1** | 完整入图交付件算子 | 有 | 有 | NPU | ✅ 支持 |
| **场景 2** | 零入图交付件算子 | 有 | 有 | NPU | ✅ 支持 |
| **场景 3** | 语言无关算子 | 无 | 有 | NPU | ✅ 支持 |
| **场景 4** | CPU 算子 | 无 | 无 | CPU（libtorch） | 规划场景 |
| **场景 5** | `<<<...>>>` 算子 | 无 | 无 | NPU | 规划场景 |

**说明**：
- **场景 1-3**：算子具有 `ascend_ir` 字段，可转换为 Graph 节点，接入 GE 编译执行。
- **场景 4**：算子无 `ascend_ir` 字段，不进入 Graph，由 `HeteroCodegen` 生成的 fallback 代码通过 libtorch 在 CPU 上执行。
- **场景 5**：使用内核调用符 `<<<...>>>` 调用算子，该场景下为算子二进制直调，没有 IR 定义，该场景为规划场景，本文档暂不讨论。
- **非切图场景（客户场景）**：若 EPAIR 中仅存在场景 1-3 类型的算子，那么整图可以下沉到 NPU 执行，且额外支持返回 Graph 由用户触发图编译与调度执行。

本模块提供以下能力：

- **EPAIR 构图**：将 `.epair` 文件中的 NPU 子图转换为 `Graph` 对象，权重转换为 `FileConstant`。
- **JIT 图编译与执行**：通过 `GeSession` 对 Graph 进行在线编译，提供基于 `RunGraphWithStreamAsync` 的执行接口。
- **AOT 图编译与打包**：通过 aclgrph 系列接口编译 `.om/.om2` 模型，编译产物持久化保存为 `.epair`。
- **AOT 模型运行**：加载已编译的 EPAIR，通过 `DelegateSession::LoadEpair/Run` 运行推理。
- **非切图场景支持独立执行**：若 EPAIR 中只有一张整图，支持加载后直接返回 GE Graph，由用户框架负责编译和执行，不依赖 torch-delegate 的图执行流程。

### 不涉及的内容

本模块**不涉及**：

- 图切分逻辑（由 `EpairPartitioner` 负责）
- CPU 节点的 fallback 代码生成
- 场景 3 语言无关算子的 npubin 生成与 Kernel 执行代码生成

## 设计目标

### 核心目标

1. **实现基于 EPAIR 的构图能力**：实现从 EPAIR 构建 Graph 的能力，包括 EPAIR 模型归档文件的解析、json 到 Graph 的构建、torch 权重的加载能力，进而支持 AOT（离线）、JIT（在线）两种后端。
2. **支持 JIT 与 AOT 后端**：初期优先实现 JIT 后端，支持场景 1–3 类型算子接入，满足非切图场景的在线编译与执行；第二阶段在延续 JIT 能力的基础上，引入 AOT 后端，支持场景 1–3 的离线编译与部署能力；最后进一步支持异构切图场景，实现对异构模型的编译、打包与调度。
3. **对外接口归一、对内状态分流**：对外统一使用 `EpairArchive` 管理 epair，统一使用 `DelegateSession` 承载编译、加载、执行与取图行为，保持外部使用的一致感，不把内部差异暴露给用户；对内仍按 annotated / deployable 模型载体 和 JIT / AOT / Graph-only 路径严格分流。
4. **复用 GE 现有能力**：本模块只负责构图、打包与调度，编译、执行、DFX 等能力完整调用 GE API 复用现有能力。

## Artifact Contract（格式契约）

EPAIR 有两种语义，必须通过 `manifest.json` 的 `epair_kind` 字段强区分：

- `annotated`：Python 侧导出，仅含 IR 标注和权重，**不可直接在 NPU 执行**
- `deployable`：C++ 编译后产物，含可执行模型与运行组件，**可直接在 NPU 执行**

| 类型 | 必需文件/目录 | 禁止/不应依赖 | 用途 |
|---|---|---|---|
| `annotated` | `manifest.json`、`epair_model.json`、`epair_state_payload.pt`、`epair_state_meta.json`、`epair_constant_tensors.pt`、`epair_constant_meta.json`、`epair_example_inputs.pt` | `runner.so`、`npu/*.om` | 输入给编译器，且必须可逆恢复为标准 `pt2` |
| `deployable` | `manifest.json`、`runner.so`、`npu/*.om`、`npu/weights/*` | 依赖 Python/torch 环境 | 输入给运行时 |

`manifest.json` 最小建议字段：

```json
{
  "epair_kind": "annotated | deployable",
  "format_version": 1,
  "backend": "ge",
  "state_meta": "epair_state_meta.json",
  "constant_meta": "epair_constant_meta.json"
}
```

## 用户界面（API）和应用场景

```mermaid
flowchart TD

%% ================= Python Layer =================
subgraph Python_Layer["Python 层"]

    subgraph Py_API_Layer["对外 API"]
        PAPI["Python API"]

        P2["export_to_epair"]
        P3["load_epair"]

        PAPI --> P2
        PAPI --> P3
    end

    A["ExportedProgram<br/>外部输入"]
    B["EP JSON bytes"]
    C["EP JSON + ascend_ir 扩展字段<br/>场景1-3含 ascend_ir"]
    D["annotated.epair"]

    P2 --> A
    P3 --> D

    A -->|"1 serialize"| B
    B -->|"2 convert_node"| C
    C -->|"3 打包权重 + manifest"| D
end


%% ================= C++ Layer =================
subgraph CPP_Layer["C++ 层"]

    %% ---- Archive ----
    AR["EpairArchive"]

    D -->|"Open"| AR

    %% ---- Partition ----
    E["PartitionedGraph<br/>ExecutionUnit 拓扑序"]

    AR -->|"LoadEpair"| E

    %% ---- 场景划分 ----
    subgraph Scenario_Split["算子场景划分"]

        S123["场景1-3<br/>含 ascend_ir<br/>NPU 子图"]
        S4["场景4<br/>无 ascend_ir<br/>CPU fallback"]

    end

    E --> S123
    E --> S4


    %% ---- GE Backend ----
    subgraph GE_Backend["GE 编译执行后端"]

        G1["GraphBuilder<br/>epair → ge::Graph"]

        G2["JIT 编译<br/>GeSession::CompileGraph"]
        G3["RunGraphWithStreamAsync"]

        G4["AOT 编译<br/>aclgrphBuildModel"]
        G5["生成 OM / OM2"]

        G1 --> G2
        G2 --> G3

        G1 --> G4
        G4 --> G5

    end


    S123 --> G1


    %% ---- Graph Export ----
    G1 -->|"ExportDelegateGraph"| G6["返回 ge::Graph<br/>用户自管 GeSession"]


    %% ---- CPU ----
    subgraph CPU_Path["CPU 执行路径"]

        C1["libtorch 执行<br/>HeteroCodegen 生成"]

    end

    S4 --> C1


    %% ---- AOT 输出 ----
    F["deployable.epair<br/>权重 + om + runner"]

    G5 --> F


    %% ---- Runtime ----
    subgraph Runtime_Layer["Runtime"]

        R1["RunnerFn"]
        R2["run(inputs) -> outputs"]

        R1 --> R2

    end

    F --> R1


    %% ---- API ----
    subgraph API_Layer["DelegateSession API"]

        API["DelegateSession"]

        API1["LoadEpair"]
        API2["Compile(Jit)"]
        API3["Compile(Aot)"]
        API4["Run"]
        API5["Save"]
        API6["GetDelegateGraph"]

        API --> API1
        API --> API2
        API --> API3
        API --> API4
        API --> API5
        API --> API6

    end


    %% ---- API 映射 ----
    API1 --> AR
    API2 --> G2
    API3 --> G4
    API4 --> G3
    API5 --> F
    API6 --> G1

end
```

### 主要 API

采用“EpairArchive 管模型，DelegateSession 管行为”的统一范式。对外，API 收敛为单一接口，不再暴露 AnnotatedEpair、DeployableEpair、Compiler、RuntimeSession 四套语义；对内，则严格依据 EPAIR 模型形态与 Session 状态作为处理流程区分条件。

```cpp
namespace td {

enum class EpairKind { Annotated, Deployable };

struct EpairMeta {
  EpairKind kind;
  int format_version;
  std::string backend;
  std::string build_id;
};

class EpairArchive {
 public:
  explicit EpairArchive(std::filesystem::path archive_path);
  const EpairMeta& Meta() const noexcept;
  const std::filesystem::path& Path() const noexcept;

  // deployable.epair 默认继承 annotated EPAIR；未来若做瘦身包，能力由此显式暴露。
  bool HasAnnotatedPayload() const noexcept;
  bool HasDeployablePayload() const noexcept;
};

struct CompileOptions {
  enum class Mode { Jit, Aot };
  Mode mode = Mode::Jit;
  std::string soc_version = "Ascend910B2";
  std::string precision_mode = "allow_fp32_to_fp16";
  bool enable_dynamic_shape = false;
  bool use_file_constant = true;

  // 透传 GE / backend 私有选项。
  // 典型用途：从 deployable 重新编译时覆盖构建参数，或承载未来新增开关。
  std::unordered_map<std::string, std::string> extra_options;
};

struct RunOptions {
  void* stream = nullptr;
};

using ModelHandle = uint64_t;
class Status;

class DelegateSession {
 public:
  // 注册一个 epair，返回模型唯一句柄。
  // deployable: 允许后续直接 Run(handle)
  // annotated: 允许后续 Compile(handle, ...)
  Status LoadEpair(const EpairArchive& archive, ModelHandle* out_model_handle);

  // 需要 annotated EPAIR。
  // JIT: 编译完成后立即可运行。
  // AOT: 编译产物驻留内存并立即完成运行态准备，Save() 仅负责落盘。
  Status Compile(ModelHandle model_handle, const CompileOptions& opts = {});

  // 仅当最近一次 Compile(mode=Aot) 成功后可调用。
  Status Save(
      ModelHandle model_handle,
      const std::filesystem::path& output_path);

  // 需要 annotated EPAIR，且必须是“全量下沉”模型。
  // 若切图后存在 CPU segment，则报错，不返回部分图。
  Status GetDelegateGraph(ModelHandle model_handle, ge::Graph* out_graph);

  Status Run(
      ModelHandle model_handle,
      std::span<const gert::Tensor> inputs,
      std::span<gert::Tensor> outputs,
      const RunOptions& opts);
  Status Synchronize(void* stream);
};

}  // namespace td
```

### API 语义

- `EpairArchive(path)`：构造即完成 `.epair` 打开与 `manifest.json` 解析，符合 RAII 用法。
- `DelegateSession::LoadEpair`：向 session 注册一个 epair，通过出参返回 `model_handle`，函数本身返回 `Status`；后续所有操作都通过该 handle 指向唯一模型。LoadEpair 阶段还需要完成拆图、构图、权重转换。
- `DelegateSession::Compile(handle, Jit)`：从 annotated EPAIR 构图并走 `GeSession::AddGraph/CompileGraph`，成功后该 handle 立即可 `Run()`。
- `DelegateSession::Compile(handle, Aot)`：从 annotated EPAIR 编译 deployable 产物，产物驻留 session 内存态并立即完成 `runner.so` / `aclmdl` 运行态准备；不要求先 `Save()` 再重新装载。
- `DelegateSession::Run(handle, ...)`：对 deployable handle 直接恢复并使用运行态；对 JIT/AOT 已编译 handle 直接执行。
- `DelegateSession::Save(handle, path)`：将当前 handle 上的 AOT 编译结果持久化为 `deployable.epair`。
- `DelegateSession::GetDelegateGraph(handle)`：只暴露“整图可入图”的 Graph-only 能力。若 annotated EPAIR 切图后含 CPU 节点，直接报错，避免向用户暴露部分下沉图造成误用。

JIT 与 AOT 调用路径如下：

```mermaid
flowchart LR
    EP["ExportedProgram"] --> AE["annotated.epair"]
    AE --> EA1["EpairArchive(path)"]
    DE["deployable.epair"] --> EA2["EpairArchive(path)"]

    EA1 --> DS1["LoadEpair(..., &handle) -> Status"]
    EA2 --> DS2["LoadEpair(..., &handle) -> Status"]

    DS1 --> CJ["Compile(handle, Jit)"]
    DS1 --> CA["Compile(handle, Aot)"]
    DS1 --> CG["GetDelegateGraph(handle)"]

    CA --> SAVE["Save(handle, optional)"]
    CA --> RUN1["Run(handle)"]
    CJ --> RUN2["Run(handle)"]
    DS2 --> RUN3["Run(handle)"]
    DS2 --> RCA["Compile(handle, Aot/Jit)<br/>requires annotated EPAIR"]
```

### Status 约定

- `DelegateSession` 对外接口统一返回 `Status`，承载成功/失败及错误信息。
- `model_handle`、`ge::Graph` 等对象统一通过出参返回，避免将“状态”和“结果”混在同一个返回值中。
- `Status::OK()` 表示成功；失败时必须包含明确错误原因，如 handle 无效、EPAIR 不匹配、切图后存在 CPU segment、GE/ACL 调用失败等。

### deployable handle 的按需恢复运行态

- `LoadEpair(deployable, &handle)` 只做轻量注册：读取 `manifest`、建立 `handle -> archive` 绑定、校验 deployable EPAIR 存在。
- 这一步不强制立即加载 `runner.so`、不强制立即执行 `aclmdlLoadFromMem()`，因此代价接近“打开模型元信息”。
- 当用户首次调用 `Run(handle, ...)` 时，session 才会真正执行运行态恢复：
- 读取 `runner.so` 和 `npu/*.om`
- 校验 `npu/weights/` 与模型描述一致
- 调用 `aclmdlLoadFromMem()` 建立 ACL/GE 运行句柄
- 将恢复后的句柄缓存到该 `model_handle` 对应的 slot 中
- 后续再次 `Run(handle, ...)` 时，直接复用已恢复的运行态，不再重复加载。
- 这样做的目的，是把“注册模型”和“真正占用设备/进程资源”解耦：用户可以先注册多个 deployable 模型，只有被真正执行的模型才支付加载成本。

### CompileOptions 覆盖策略

- 公共、高频选项保留为强类型字段，如 `mode`、`soc_version`、`precision_mode`。
- backend 私有或未来可变参数统一放入 `extra_options`，类型为 `std::unordered_map<std::string, std::string>`。
- 当输入是 `deployable.epair` 且其内部仍保留 annotated EPAIR 时，允许再次调用 `Compile()` 重新编译；此时用户可通过 `extra_options` 覆盖上一次 AOT 的编译参数。
- 若未来某类 deployable 包不再携带 annotated EPAIR，则 `Compile()` 必须报错，不做隐式回退。

### 应用场景

#### 场景 A：JIT 在线编译并执行

```cpp
td::EpairArchive archive("model_annotated.epair");

td::DelegateSession session;
td::ModelHandle model = 0;
TD_CHECK_OK(session.LoadEpair(archive, &model));

td::CompileOptions opts;
opts.mode = td::CompileOptions::Mode::Jit;
TD_CHECK_OK(session.Compile(model, opts));

td::RunOptions run_opts{.stream = stream};
TD_CHECK_OK(session.Run(model, inputs, outputs, run_opts));
TD_CHECK_OK(session.Synchronize(stream));
```

#### 场景 B1：AOT 编译、保存，切换到另一个进程重新 LoadEpair 并执行

```cpp
// 进程 1：构建部署包
td::EpairArchive archive("model_annotated.epair");

td::DelegateSession session;
td::ModelHandle model = 0;
TD_CHECK_OK(session.LoadEpair(archive, &model));

td::CompileOptions opts;
opts.mode = td::CompileOptions::Mode::Aot;
TD_CHECK_OK(session.Compile(model, opts));
TD_CHECK_OK(session.Save(model, "model_deployable.epair"));

// 进程 2：加载部署包并执行
td::EpairArchive deployable("model_deployable.epair");

td::DelegateSession runtime_session;
td::ModelHandle deployed = 0;
TD_CHECK_OK(runtime_session.LoadEpair(deployable, &deployed));

td::RunOptions run_opts{.stream = stream};
TD_CHECK_OK(runtime_session.Run(deployed, inputs, outputs, run_opts));
TD_CHECK_OK(runtime_session.Synchronize(stream));
```

#### 场景 B2：AOT online 编译后不落盘，直接执行

```cpp
td::EpairArchive archive("model_annotated.epair");

td::DelegateSession session;
td::ModelHandle model = 0;
TD_CHECK_OK(session.LoadEpair(archive, &model));

td::CompileOptions opts;
opts.mode = td::CompileOptions::Mode::Aot;
TD_CHECK_OK(session.Compile(model, opts));  // 编译完成后立即可运行，不必 Save()

td::RunOptions run_opts{.stream = stream};
TD_CHECK_OK(session.Run(model, inputs, outputs, run_opts));
TD_CHECK_OK(session.Synchronize(stream));
```

#### 场景 C：加载已有 deployable.epair 并执行

```cpp
td::EpairArchive archive("model_deployable.epair");

td::DelegateSession session;
td::ModelHandle model = 0;
TD_CHECK_OK(session.LoadEpair(archive, &model));

td::RunOptions run_opts{.stream = stream};
TD_CHECK_OK(session.Run(model, inputs, outputs, run_opts));
TD_CHECK_OK(session.Synchronize(stream));
```

#### 场景 D：只做模型转换，返回自定义 Graph

```cpp
td::EpairArchive archive("model_annotated.epair");

td::DelegateSession session;
td::ModelHandle model = 0;
TD_CHECK_OK(session.LoadEpair(archive, &model));

ge::Graph graph;
TD_CHECK_OK(session.GetDelegateGraph(model, &graph));
```

`GetDelegateGraph()` 的约束：

- 仅适用于 annotated EPAIR。
- 仅适用于非切图场景的全量下沉模型。
- 如果切图结果中存在 CPU segment，直接返回错误；不返回 NPU 子图，不做部分图拼装。

#### 场景 E：基于 deployable 重新编译并覆盖编译选项（规划特性）

```cpp
td::EpairArchive archive("model_deployable.epair");

td::DelegateSession session;
td::ModelHandle model = 0;
TD_CHECK_OK(session.LoadEpair(archive, &model));

td::CompileOptions opts;
opts.mode = td::CompileOptions::Mode::Aot;
opts.extra_options["ge.exec.precision_mode"] = "must_keep_origin_dtype";
opts.extra_options["ge.graphMemoryMaxSize"] = "3221225472";

TD_CHECK_OK(session.Compile(model, opts));  // 要求 archive 仍带 annotated EPAIR
TD_CHECK_OK(session.Save(model, "model_rebuilt.epair"));
```

## 总体流程

### 生命周期总览

```mermaid
stateDiagram-v2
    [*] --> ArchiveReady
    ArchiveReady --> HandleLoaded: LoadEpair(..., &handle)
    HandleLoaded --> JitReady: Compile(handle, Jit)
    HandleLoaded --> AotReady: Compile(handle, Aot)
    HandleLoaded --> GraphReady: GetDelegateGraph(handle)
    AotReady --> Saved: Save(handle)
    JitReady --> Running: Run(handle)
    AotReady --> Running: Run(handle)
    HandleLoaded --> Running: Run(handle) [deployable]
```

### 状态约束

- `LoadEpair(..., &model_handle)`：为每个已注册模型通过出参返回唯一 `model_handle`；session 内部可同时持有多个模型。
- `Compile(model_handle, ...)`：要求对应 archive 具备 annotated EPAIR。
- `Save(model_handle, ...)`：仅允许在 `Compile(model_handle, mode=Aot)` 成功之后调用。
- `Run(model_handle, ...)`：允许用于三类 handle：JIT 已编译、AOT 已编译、deployable handle。
- `GetDelegateGraph(model_handle, ...)`：要求 annotated EPAIR 且切图结果中无 CPU segment。

### 与周边模块的交互

#### 与模块 2（EpairPartitioner）的交互

**数据协议**：
- 输入：`.epair` 文件路径（复用 `EpairArchiveReader`）
- 输出：`PartitionedGraph`（复用 `csrc/common/types.h` 中的定义）

**交互方式**：
- `DelegateSession::Compile(model_handle, ...)` 和 `DelegateSession::GetDelegateGraph(model_handle, ...)` 内部调用 `EpairPartitioner::Partition(epair_path)`。
- `GetDelegateGraph(model_handle, ...)` 在拿到 `PartitionedGraph` 后必须先校验不存在 `CpuSegment`，否则直接失败。

#### 与模块 3（Backend Compiler）的交互

**数据协议**：
- `NpuSubgraph` → `ge::Graph`：通过 `GeGraphBuilder` 转换
- `ge::Graph` → `.om`：通过 `aclgrphBuildModel` 编译
- `ge::Graph` → JIT 会话：通过 `GeSession::AddGraph` + `CompileGraph`

**交互方式**：
- `DelegateSession::Compile(model_handle, Jit)` 内部构图并完成 JIT 编译。
- `DelegateSession::Compile(model_handle, Aot)` 内部构图并完成 AOT 编译，同时准备运行态。
- `DelegateSession::GetDelegateGraph(model_handle)` 复用同一套 `GeGraphBuilder`，但不触发编译。

#### 与模块 4（HeteroCodegen）的交互

**数据协议**：
- `PartitionedGraph`：传递给 `HeteroCodegen::emit()`
- `EpairArchiveWriter`：用于写入编译产物（`.om`、`runner.so`）

**交互方式**：
- `DelegateSession::Compile(model_handle, Aot)` 内部调用 `HeteroCodegen` 生成 `runner.so` 并组装 deployable EPAIR。
- `DelegateSession::Run(model_handle)` 在 deployable handle 上按需加载 `HeteroCodegen` 生成的 `runner.so` 并恢复运行态。

#### 与 GE API 的交互

**依赖库**：
- `ge/ge_api_v2.h` → `libge_runner_v2.so`
- `ge/ge_ir_build.h` → `libge_compiler.so`
- `ge/eager_style_graph_builder/cpp/es_graph_builder.h` → `libge_graph.so`
- `acl/acl_mdl.h` → `libascendcl.so`

**关键调用**：
- `ge::GEInitializeV2()` / `ge::GEFinalizeV2()`：进程级初始化/清理
- `ge::GeSession::AddGraph()` / `CompileGraph()`：JIT 编译阶段
- `ge::GeSession::RunGraphWithStreamAsync()`：JIT 执行阶段
- `ge::aclgrphBuildModel()` / `aclgrphSaveModel()`：AOT 编译阶段
- `aclmdlLoadFromMem()` / `aclmdlExecuteAsyncV2()`：AOT 加载与执行阶段（由 `DelegateSession::Run(model_handle)` 调用）

---

## 实现要点

### 权重处理（FileConstant）

本方案要求 **转换为 GE Graph 时全部使用 `FileConstant`**。

#### 设计目标

- 对大权重友好：避免将权重字节内嵌进 Graph 对象导致峰值内存放大。
- 与 AOT/JIT 路径统一：两条路径共享同一套张量载荷与落盘格式。
- 可追踪：每个张量输入都能从 `epair_model.json` 映射到转换后的 `FileConstant` 文件。
- annotated EPAIR 不保留 PT2 原生文件名，但必须保留足够信息，以便 Python 侧恢复标准 `pt2`。

#### annotated EPAIR 中的张量

annotated EPAIR 使用一组 EPAIR 原生文件承载权重、buffer 和 constant：

- `epair_model.json`：annotated EPAIR 的图主文件；可包含 `ascend_ir`，恢复标准 `pt2` 时删除该字段。
- `epair_example_inputs.pt`：对应原始 example inputs。
- `epair_state_payload.pt`：仅保存 parameter 和 persistent buffer 的 `dict[str, Tensor]`，供 C++ 直接读取。
- `epair_state_meta.json`：保存每个 state 项的恢复信息。
- `epair_constant_tensors.pt`：仅保存 Tensor 类型 constant。
- `epair_constant_meta.json`：保存每个 constant 的来源与类型信息。
- `epair_constant_objects.pt`：可选；仅当存在非 Tensor constant 时写入，保存原始对象常量。

`epair_state_meta.json` 最小结构：

```json
{
  "entries": {
    "linear.weight": {
      "kind": "parameter",
      "requires_grad": true,
      "object_group": 0,
      "storage_group": 0,
      "shape": [3, 4],
      "stride": [4, 1],
      "storage_offset": 0
    },
    "buf": {
      "kind": "buffer",
      "requires_grad": false,
      "object_group": 1,
      "storage_group": 1,
      "shape": [3],
      "stride": [1],
      "storage_offset": 0
    }
  }
}
```

`epair_constant_meta.json` 最小结构：

```json
{
  "entries": {
    "const": {
      "kind": "tensor",
      "source": "epair_constant_tensors.pt"
    },
    "obj": {
      "kind": "object",
      "class_fqn": "__torch__.foo.Bar",
      "source": "epair_constant_objects.pt"
    }
  }
}
```

#### 从 ExportedProgram 导出 epair（Python 侧）

在 `export_to_epair`（模块 1）阶段，Python 侧执行：

1. 从 `ep.graph_signature.input_specs` 解析 parameter、buffer、tensor constant、custom object constant。
2. 生成 `epair_model.json`，保留图结构和 signature；如有 `ascend_ir`，直接内联进去。
3. 生成 `epair_state_payload.pt`：
   - parameter 和 persistent buffer 一律写成 plain `Tensor`
   - 保留 `requires_grad`
4. 生成 `epair_state_meta.json`：
   - 记录 `kind`
   - 记录 `requires_grad`
   - 记录 `object_group`
   - 记录 `storage_group`
   - 记录 `shape`、`stride`、`storage_offset`
5. 生成 constant 载荷：
   - Tensor constant 写入 `epair_constant_tensors.pt`
   - 非 Tensor constant 保留到 `epair_constant_objects.pt`
   - `epair_constant_meta.json` 记录每个名字该从哪个文件恢复
6. 生成 `epair_example_inputs.pt` 和 `manifest.json`

Python 侧不再保留任何 PT2 原生文件名；但恢复标准 `pt2` 所需的信息必须完整保存在上述 EPAIR 原生文件中。用户若需要加载 EPAIR 并验证单算子精度，需要通过 delegate python api 加载 EPAIR 文件。

#### C++ 侧权重转换与 `FileConstant` 生成

`DelegateSession::Compile(model_handle, ...)` 中执行：

1. 读取 `epair_model.json`，从 `input_specs` 建立 `placeholder -> logical_name` 映射。
2. 读取 `epair_state_payload.pt` 和 `epair_constant_tensors.pt`。
3. 读取 `epair_state_meta.json` 和 `epair_constant_meta.json`，确认哪些输入是 parameter、buffer、tensor constant。
4. 仅对 Tensor 类型输入走 `FileConstant` 路径：
   - parameter
   - persistent buffer
   - Tensor constant
5. 按编译选项进行格式转换（如 FP32 -> FP16）并保证 contiguous。
6. 将转换后权重写入临时目录（如 `${workdir}/file_constants/*.bin`）。
7. 构图时为每个张量输入创建 `FileConstant` 节点，节点属性至少包含：
   - `file_path`
   - `dtype`
   - `shape`
   - `offset`（默认 0）
   - `byte_size`

非 Tensor constant 不进入 `FileConstant` 路径。它们只用于 Python 侧恢复标准 `pt2`；如果后端编译路径需要消费这类对象而当前实现不支持，则直接报错。

#### 从 EPAIR 恢复标准 `pt2`（Python 侧）

恢复时不要根据 `epair_model.json` 重建 eager `nn.Module`。正确路径是直接重建标准 `pt2` 归档：

1. 读取 `epair_model.json`，删除 `ascend_ir`，写回标准 `pt2` 的图主条目 `serialized_exported_program.json`。
2. 读取 `epair_state_payload.pt` 和 `epair_state_meta.json`，重建 `state_dict`：
   - `kind=parameter`：重新包装为 `torch.nn.Parameter`
   - `kind=buffer`：保持 `Tensor`
   - 使用 `object_group` 恢复 exact alias
   - 使用 `storage_group`、`shape`、`stride`、`storage_offset` 恢复共享 storage 和 view 关系
3. 读取 `epair_constant_tensors.pt`、`epair_constant_meta.json`、可选的 `epair_constant_objects.pt`，重建 `constants`。
4. 写回标准 `pt2` 的 `serialized_example_inputs.pt` 和 `version`。
5. 重新打包标准 `pt2`，并以 `torch.export.load()` 做最终自检。

#### 打包策略

- annotated epair：只保留 EPAIR 原生文件；不保留 PT2 原生文件名，但必须可逆恢复为标准 `pt2`
- deployable epair：新增 `npu/weights/*.bin`（`FileConstant` 实际引用文件）
- 如果产品要求 `deployable EPAIR` 也能恢复标准 `pt2`，则 deployable 包必须额外保留完整 annotated payload；否则不支持恢复。
- `DelegateSession::Run(model_handle)` 在首次使用 deployable handle 时必须校验 `npu/weights/` 与 `runner.so`、`npu/*.om` 的一致性

#### 失败策略

- 任一 parameter/buffer 在 `epair_state_meta.json` 中缺失 `kind` 或恢复信息：报错并中止
- 非 Tensor constant 存在，但 `epair_constant_objects.pt` 缺失：报错并中止
- alias/storage 元信息自相矛盾：报错并中止
- 权重 dtype 不在支持集合：报错并中止（不静默降级）
- `FileConstant` 文件缺失或大小不匹配：报错并中止

### 错误处理

- GE API 失败时查询 `ge::GEGetErrorMsgV3()` 获取详细错误信息

## 待明确事项

- [ ] `DelegateSession` 的线程安全性（多线程并发调用 LoadEpair/Compile/Save/Run）
- [ ] 多子图并发编译的性能优化（是否需要共享 Session）
- [ ] 内存管理策略（是否支持外部内存分配器）
- [ ] `HeteroCodegen` 与 `DelegateSession::Compile(Aot)` 的集成方式（代码复用 vs 独立实现）
- [ ] 场景 3 语言无关算子的 npubin 生成、 Kernel 执行代码生成与 so 加载时机。
- [ ] CPU 节点的 fallback 代码生成（规划特性）
- [ ] AOT 和 JIT 模型混跑场景，是否存在问题？例如Context切换

## 相关文档

- [整体架构](architecture.md)
- [模块 2：C++ 切图](module_2_partitioning.md)
- [模块 3：编译后端](module_3_backend.md)
- [模块 4：异构代码生成](module_4_hetero_codegen.md)
- [GE API 使用指南](ge-api-guide.md)
