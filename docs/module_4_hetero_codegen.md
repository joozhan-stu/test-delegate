# 模块 4：C++ 异构代码生成（HeteroCodegen）

> **状态**：设计草稿，待实现
>
> 本文档描述模块 4 的设计意图和接口约定，供后续 C++ 开发参考。

---

## 职责

遍历 `PartitionedGraph`，持有 CPU Emitter 和 Device Emitter 实例，驱动各 Emitter 生成 C++ Runner 源码；`SyncEmitter` 在 Device Emitter 之后静态插入 `aclrtSynchronizeStream` 调用；最终将 Runner `.so` 和编译产物一并打包为可部署的输出 epair。

**明确不做**：不做图切分；不做 GE 编译（由 Device Emitter 内部完成）。

---

## 输入 / 输出

| 项目 | 说明 |
|------|------|
| 输入 | `PartitionedGraph`（来自模块 2）+ `CompileOptions` + `CodegenOptions` |
| 输出 | 可部署 epair archive（原始权重 + 编译后 NPU 模型 + Runner `.so`） |

---

## 内部组件

```
HeteroCodegen
├── RunnerCodegen     — 持有 CPU Emitter 和 Device Emitter 实例列表，
│   │                  遍历 PartitionedGraph，分发各 ExecutionUnit 至对应 Emitter
│   └── SyncEmitter  — 静态分析序列：每个 Device Emitter 之后
│                       emit aclrtSynchronizeStream(g_stream)
└── RunnerCompiler   — 调用系统编译器（类比 AOTI AotCodeCompiler），
                       源码 → runner.so
```

---

## 对外接口

```cpp
// HeteroCodegen：驱动整个 codegen 流程，最终产出可部署的 epair
class HeteroCodegen {
public:
    explicit HeteroCodegen(const CompileOptions& compile_opts,
                           const CodegenOptions& codegen_opts);

    // 遍历 PartitionedGraph，驱动各 Emitter 生成 Runner 源码，
    // Device Emitter 将编译产物写入 out_archive，
    // SyncEmitter 在 Device Emitter 之后插入 aclrtSynchronizeStream
    void emit(const PartitionedGraph& graph, EpairArchiveWriter& out_archive);

    // 调用系统编译器将生成的 C++ 源码编译为 runner.so，写入 out_archive
    void compile_and_package(EpairArchiveWriter& out_archive);
};

// CodegenOptions：控制 Runner 编译过程的选项
struct CodegenOptions {
    std::string output_dir;     // 中间文件目录
    std::string compiler_flags;
};

// RunnerFn：从部署 epair 加载后可直接调用的推理函数
using RunnerFn = std::function<
    std::vector<at::Tensor>(const std::vector<at::Tensor>&)>;

// 从部署 epair 加载 Runner 并返回可调用对象
RunnerFn load_runner(const std::string& epair_path);
```

---

## Codegen 流程（概要）

```
PartitionedGraph（ExecutionUnit 列表）
      │
      │ HeteroCodegen::emit(graph, out_archive)
      │
      │ 初始化：
      │   ArchiveCodegenContext ctx(out_archive)
      │   CodeWriter writer
      │   TensorVarMap vars（图输入变量名初始化）
      │
      │ 遍历 execution_units（按拓扑顺序）：
      │   ├─ CpuSegment  → EmitterFactory::create_cpu(seg)
      │   │                → ICpuUnitEmitter::emit(writer, vars, opts, ctx)
      │   │                  生成内联 at::_ops 调用代码
      │   │
      │   └─ NpuSubgraph → EmitterFactory::create_device(sg, compile_opts)
      │                    → IDeviceUnitEmitter::emit(writer, vars, opts, ctx)
      │                      触发 GE 编译 + 生成异步执行代码
      │                    → SyncEmitter::emit(writer)
      │                      生成 aclrtSynchronizeStream(g_stream)
      │
      │ writer.str() → runner.cpp（写入 output_dir）
      │
      │ HeteroCodegen::compile_and_package(out_archive)
      │   RunnerCompiler：系统编译器 runner.cpp → runner.so
      │   out_archive.write("runner.so", ...)
      ▼
输出 .epair（可部署）
```

---

## 同步策略（SyncEmitter）

同步不在 `PartitionedGraph` 中作为节点存在（参见 `docs/aoti-hetero/report.md`）。`SyncEmitter` 在 Runner 源码中静态插入，策略为：**每个 Device Emitter 调用之后紧跟一次 `aclrtSynchronizeStream`**。

```cpp
// 生成示例（Device Emitter emit 之后自动插入）
aclrtSynchronizeStream(g_stream);
```

使用 CANN runtime 通用接口，不依赖具体 backend（`ge_aot` / `ge_jit` 共用）。

**架构预留**：Device Emitter 未来可在内部自行 sync，届时外部 sync 可降级为仅函数出口同步，不影响 `SyncEmitter` 的插入点逻辑。

---

## AOTI 模式映射

| AOTI 概念 | TorchDelegate 对应 |
|-----------|-------------------|
| `register_backend_for_device()` | `EmitterFactory`：`backend` 字符串 → `IDeviceUnitEmitter` 实现 |
| `CppWrapperCpu` codegen | `ICpuUnitEmitter` 生成内联 ATen 调用；`IDeviceUnitEmitter` 生成设备执行调用 |
| `AotCodeCompiler` | `HeteroCodegen::compile_and_package()` |
| `ExternKernel` 边界层 | `aten.to.dtype_layout` CPU 节点：NPU 子图与 ATen dispatch 的自然边界 |
| `.so` 产物 | 输出 epair 中的 Runner `.so` + 编译后 NPU 模型 |

---

## 典型调用序列

```cpp
// 切分
auto graph = EpairPartitioner::partition("model.epair");

// Codegen + 编译 + 打包
HeteroCodegen codegen(
    {"ge_aot", "Ascend910B2", "allow_fp32_to_fp16"},
    {"/tmp/build", ""});

EpairArchiveWriter out_archive("model_compiled.epair");
codegen.emit(graph, out_archive);
codegen.compile_and_package(out_archive);

// 部署侧加载执行
auto run = load_runner("model_compiled.epair");
auto outputs = run(inputs);
```

---

## 与其他模块的接口

| 依赖 | 说明 |
|------|------|
| 上游（模块 2） | 接收 `PartitionedGraph`（含 `archive_path`） |
| 上游（模块 3） | 通过 `EmitterFactory` 创建 `IUnitEmitter` 实例；通过 `IUnitEmitter` 接口调用 `emit()` |
| 外部调用方 | 提供 `emit()` + `compile_and_package()` + `load_runner()` 接口 |

---

## 依赖约束

```
模块 4 → libtorch（ATen 算子）+ CANN runtime（aclrtSynchronizeStream）
          通过 IUnitEmitter 接口与模块 3 交互，不直接依赖 GE 编译模块
```

---

## 待明确事项

- [ ] `runner.cpp` 的整体框架结构（头文件、全局 stream/session 变量声明等）
- [ ] `EpairArchiveWriter` 的并发写入安全性（多个 Device Emitter 写入同一 archive）
- [ ] `RunnerCompiler` 的编译器路径和 flags 配置方式
- [ ] 异步 NPU 执行 + CPU overlap（本阶段 `SyncEmitter` 在每个 Device Emitter 后同步，future work）
