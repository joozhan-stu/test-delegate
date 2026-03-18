# 模块 3：C++ 编译后端（Backend）

> **状态**：设计草稿，待实现
>
> 本文档描述模块 3 的设计意图和接口约定，供后续 C++ 开发参考。

---

## 职责

为每种 `ExecutionUnit` 提供 `IUnitEmitter` 实现。Emitter 在 emit 时随路完成编译，并将编译产物写入输出 epair archive；生成的 Runner 代码从 archive 中读取产物执行。

**明确不做**：不做图切分；不做流同步（由模块 4 的 `SyncEmitter` 负责）。

---

## 输入 / 输出

| 项目 | 说明 |
|------|------|
| 输入 | `ExecutionUnit`（`NpuSubgraph` 或 `CpuSegment`）+ `CompileOptions` + `ArchiveCodegenContext` |
| 输出 | 向 `CodeWriter` 写入可执行代码片段；`IDeviceUnitEmitter` 额外将编译产物写入 archive |

---

## 内部组件

```
ICpuUnitEmitter
└── CpuSegmentEmitter    — 为 CpuSegment 的每个节点生成 at::_ops 静态分发调用

IDeviceUnitEmitter
├── GeAotEmitter         — 触发 aclgrphBuildModel，将 .om 写入 archive，
│                          生成从 archive 加载并调用 aclmdlExecuteAsyncV2 的代码
└── GeJitEmitter         — 触发 GeSession 编译，生成通过运行时 Session 句柄
                           调用 RunGraphWithStreamAsync 的代码（无持久化产物）

GeGraphBuilder（两种 Device Emitter 共用）
    — EsGraphBuilder + CompliantNodeBuilder 构图
    — ascend_ir.op_type 直接作为 OpType 字符串
    — 详见 docs/ge-api-guide.md §3

WeightLoader（两种 Device Emitter 共用）
    — 从输入 .epair 读取权重（通过 archive_path）
    — 精度转换后作为 Const 节点嵌入图中
```

---

## 核心接口

```cpp
// CodeWriter：代码生成辅助类，处理缩进和格式，供所有 Emitter 使用
class CodeWriter {
public:
    void indent();
    void dedent();
    void writeln(const std::string& line);  // 以当前缩进写入一行
    void write(const std::string& code);    // 无换行追加
    std::string str() const;
};

// TensorVarMap：tensor 名 → Runner 代码中对应的 C++ 变量名，贯穿整个生成过程
using TensorVarMap = std::map<std::string, std::string>;

// CompileOptions：编译选项，由 HeteroCodegen 构造时传入，透传至 Device Emitter
struct CompileOptions {
    std::string backend;        // "ge_aot"（默认） 或 "ge_jit"
    std::string soc_version;    // 如 "Ascend910B2"
    std::string precision_mode; // 如 "allow_fp32_to_fp16"
};

// ArchiveCodegenContext：archive 操作的封装上下文，供 Device Emitter 使用
// 提供：向 archive 写入编译产物，以及生成运行时读取 archive 的代码片段
class ArchiveCodegenContext {
public:
    // 将编译产物（字节）写入 archive，返回 archive 内路径（供 emit_read_code 使用）
    std::string write_artifact(const std::string& name, const void* data, size_t size);
    // 向 writer 生成读取指定 archive 内路径的 C++ 代码（由 Device Emitter 调用）
    void emit_read_code(CodeWriter& writer, const std::string& archive_path,
                        const std::string& out_var);
};

// IUnitEmitter：统一的代码生成接口，生成零到多行执行代码
// CPU Emitter 生成本地同步调用；Device Emitter 生成异步设备调用，
// Device Emitter 通过 ArchiveCodegenContext 写入编译产物并生成对应读取代码
class IUnitEmitter {
public:
    virtual void emit(CodeWriter& writer,
                      TensorVarMap& vars,
                      const CompileOptions& opts,
                      ArchiveCodegenContext& ctx) = 0;
    virtual ~IUnitEmitter() = default;
};

// ICpuUnitEmitter：本地同步执行，无编译步骤
class ICpuUnitEmitter : public IUnitEmitter {};

// IDeviceUnitEmitter：设备异步执行，emit 时随路触发编译并向 archive 写入产物
class IDeviceUnitEmitter : public IUnitEmitter {};

// EmitterFactory：根据 ExecutionUnit 类型和 CompileOptions 创建对应 Emitter
class EmitterFactory {
public:
    // 为 CpuSegment 创建 CPU Emitter（无编译选项依赖）
    static std::unique_ptr<ICpuUnitEmitter> create_cpu(const CpuSegment& seg);
    // 为 NpuSubgraph 创建 Device Emitter（由 backend 字符串决定实现）
    static std::unique_ptr<IDeviceUnitEmitter> create_device(
        const NpuSubgraph& sg, const CompileOptions& opts);
};
```

---

## CPU 节点代码生成（CpuSegmentEmitter）

`CpuSegmentEmitter` 为 `CpuSegment` 中每个节点生成内联的 ATen 静态分发调用，与 AOTI `CppWrapperCpu` 代码生成模式一致：

```cpp
// 生成示例（对应 aten.mm.default）
auto var_3 = at::_ops::mm::call(var_1, var_2);

// 生成示例（对应 aten.to.dtype_layout，H2D 传输节点）
auto var_5 = at::_ops::to_dtype_layout::call(var_3, /*dtype=*/...);
// ATen dispatch 经 Ascend 设备后端处理，完成实际 H2D 传输
```

`aten.to.dtype_layout` 作为普通 CPU 节点处理，无 `ascend_ir`，由 ATen dispatch 经设备 backend 完成 H2D/D2H 传输（见 `docs/aoti-hetero/report.md`）。

---

## NPU 子图代码生成（GeAotEmitter / GeJitEmitter）

两种 Device Emitter 共用 `GeGraphBuilder`（按 `docs/ge-api-guide.md §3` 构图）和 `WeightLoader`，差异在于编译执行路径：

### ge_aot（默认）

```
emit() 内部流程：
  1. WeightLoader 从 archive_path 读取权重，精度转换
  2. GeGraphBuilder 构建 ge::Graph（Const 节点嵌入权重）
  3. aclgrphBuildModel() → .om 字节
  4. ArchiveCodegenContext::write_artifact("npu/subgraph_N.om", ...)
  5. 生成代码：
     a. ctx.emit_read_code(writer, "npu/subgraph_N.om", "model_desc")
     b. aclmdlLoadFromMem(...) → model_id
     c. aclmdlExecuteAsyncV2(model_id, inputs, outputs, g_stream)
```

### ge_jit

```
emit() 内部流程：
  1. WeightLoader + GeGraphBuilder（同 ge_aot）
  2. GeSession::AddGraph + GeSession::CompileGraph → graph_id
  3. 无持久化产物写入 archive
  4. 生成代码：
     a. 获取运行时 Session 句柄（g_session）
     b. RunGraphWithStreamAsync(g_session, graph_id, inputs, outputs, g_stream)
```

---

## GE AOT vs JIT 取舍

| | `ge_aot`（**默认**） | `ge_jit` |
|--|---|---|
| 编译时机 | emit 时调用 `aclgrphBuildModel` | emit 时触发 `GeSession::CompileGraph` |
| 产物存储 | `.om` 写入 output epair | 无持久化产物（graph_id 由运行时 GeSession 管理） |
| 执行 API | `aclmdlExecuteAsyncV2` | `GeSession::RunGraphWithStreamAsync` |
| 部署要求 | 运行侧仅需 ACL runtime | 运行侧需 GE Session（含 GE 编译器和 GE 执行器） |
| 额外能力 | — | 类似 Inductor guard 的运行时重编译能力 |
| 构图阶段 | 两者相同，共用 `GeGraphBuilder` | ← 同 |

---

## 与其他模块的接口

| 依赖 | 说明 |
|------|------|
| 上游（模块 2） | 接收 `NpuSubgraph` 和 `CpuSegment`（通过 `EmitterFactory` 创建） |
| 下游（模块 4） | `IUnitEmitter` 实例由 `HeteroCodegen` 持有并调用 `emit()` |

---

## 依赖约束

```
ICpuUnitEmitter（CpuSegmentEmitter）：无额外依赖
GeAotEmitter：GE 编译模块（aclgrphBuildModel）+ ACL runtime
GeJitEmitter：GE Session（含 GE 编译器和 GE 执行器）
```

AOT 路径下，输出 epair 的运行侧只需 ACL runtime，不需要 GE 编译模块。

---

## 待明确事项

- [ ] GE Session 的生命周期管理（`ge_jit` 模式下单 Session vs 多 Session）
- [ ] 多子图的 emit 是否可以并行（编译结果缓存，基于子图哈希）
- [ ] `ascend_ir.attrs` 到 GE 算子属性的完整类型映射（待 Python 侧 converter 正式接入后确定）
- [ ] `WeightLoader` 精度转换的具体规则（FP32 → FP16 等）
