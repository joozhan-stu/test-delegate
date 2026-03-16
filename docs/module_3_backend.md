# 模块 3：C++ 编译后端（Backend）

> **状态**：设计草稿，待实现
>
> 本文档描述模块 3 的设计意图和接口约定，供后续 C++ 开发参考。

---

## 职责

接收模块 2 切图产生的 NPU 子图（含 Ascend IR 标注），调用 GE（Graph Engine）编译为可执行的 Engine 句柄。

---

## 输入 / 输出

| 项目 | 说明 |
|------|------|
| 输入 | `NpuSubgraph`：含 `ascend_ir` 标注的节点列表 + 子图输入输出描述 |
| 输出 | `EngineHandle`：GE 编译产物，可被模块 4 调度执行 |

---

## 编译流程（概要）

```
NpuSubgraph（含 ascend_ir 标注）
      │
      │ (1) 构建 GE Graph
      │     - 遍历子图节点，按 ascend_ir.op_type 创建 GE 算子
      │     - 按 ascend_ir.attrs 设置算子属性
      │     - 按节点输入输出引用关系连接 GE 算子
      ▼
  ge::Graph
      │
      │ (2) 设置 Session 和编译选项
      │     - 目标芯片型号（如 Ascend 910B）
      │     - 精度模式（FP16 / BF16 / FP32）
      │     - 内存优化级别
      ▼
  GE Session::AddGraph + Session::CompileGraph
      │
      │ (3) 编译完成
      ▼
  EngineHandle（封装 graph_id 和 session 引用）
```

---

## 核心接口（概念级）

```cpp
class BackendCompiler {
public:
    // 编译单个 NPU 子图，返回可执行 Engine 句柄
    EngineHandle compile(const NpuSubgraph& subgraph,
                         const CompileOptions& opts);
};

struct CompileOptions {
    std::string soc_version;   // 如 "Ascend910B2"
    std::string precision_mode; // 如 "allow_fp32_to_fp16"
};

struct EngineHandle {
    int graph_id;
    // GE Session 引用（生命周期由 BackendCompiler 管理）
};
```

---

## Ascend IR → GE Graph 映射

`ascend_ir.op_type` 直接对应 GE 算子名称（如 `"MatMul"` → `ge::op::MatMul`）。

`ascend_ir.attrs` 中的键值对对应 GE 算子的属性设置。当前 stub 阶段 attrs 为空 `{}`，正式接入 GE 后由 Python 侧 converter 填充实际属性值。

---

## 权重处理

NPU 子图的权重（来自 `.epair` 的 `data/weights/`）在编译时：

1. 读取权重 Tensor（float32 / float16）
2. 按编译选项转换精度（如 FP32 → FP16）
3. 通过 GE API 设置为常量输入或权重

---

## 与其他模块的接口

| 依赖 | 说明 |
|------|------|
| 上游（模块 2） | 接收 `NpuSubgraph` |
| 下游（模块 4） | 提供 `EngineHandle`，调度器通过 `Session::RunGraph` 执行 |

---

## 待明确事项

- [ ] GE Session 的生命周期管理（单 Session vs 多 Session）
- [ ] 多子图的编译顺序是否可以并行？
- [ ] 编译缓存（避免重复编译相同子图）的策略
- [ ] `ascend_ir.attrs` 的完整 schema（待 Python 侧 converter 正式接入后确定）
