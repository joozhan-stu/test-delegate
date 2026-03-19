# TorchDelegate — Agent 协作指南

本文档为参与 TorchDelegate 开发的 AI agent（及人类开发者）提供项目结构、模块边界和开发约定的快速参考。

---

## 项目结构

```
torch-delegate/
├── README.md
├── AGENTS.md                              ← 本文件
├── pyproject.toml                         ← 纯 Python 包配置
│
├── torch_delegate/
│   ├── __init__.py
│   ├── api.py                             ← 顶层 API：export_to_epair / load_epair
│   ├── converter/
│   │   ├── __init__.py
│   │   ├── base.py                        ← NodeIR 数据类 + NodeIRConverter ABC
│   │   └── stub.py                        ← AscendGEStubConverter（硬编码规则）
│   └── epair/
│       ├── __init__.py
│       ├── schema.py                      ← EpairManifest、EpairContents
│       ├── writer.py                      ← EpairWriter
│       └── reader.py                      ← EpairReader
│
├── tests/python/
│   ├── test_converter.py
│   ├── test_epair_roundtrip.py
│   └── fixtures/
│
├── examples/
│   └── simple_linear.py
│
└── docs/
    ├── architecture.md
    ├── adr-001-ep-to-epair.md
    ├── module_2_partitioning.md
    ├── module_3_backend.md
    └── module_4_scheduler.md
```

---

## 模块边界

| 模块 | 语言 | 职责 | 输入 | 输出 |
|------|------|------|------|------|
| `torch_delegate/converter/` | Python | EP node → Ascend IR 转换 | `torch.fx.Node` | `NodeIR` |
| `torch_delegate/epair/` | Python | epair 序列化 / 反序列化 | `ExportedProgram` | `.epair` 文件 |
| `torch_delegate/api.py` | Python | 顶层入口，组合上面两者 | `ExportedProgram`, 路径 | `.epair` 文件 / `EpairContents` |
| C++ 切图（模块 2，待实现） | C++ | 按 `ascend_ir` 字段分区 | `.epair` | NPU/CPU 子图 |
| C++ 编译（模块 3，待实现） | C++ | NPU 子图 → 可执行 Engine | NPU 子图 | Engine 句柄 |
| C++ 调度（模块 4，待实现） | C++ | 异构执行调度 | CPU 节点 + Engine | 执行结果 |

---

## 开发约定

### 通用

- Python 版本：`>= 3.10`（使用 `dict[str, Any]` 等内置泛型语法，不引入 `from __future__ import annotations`）
- 依赖：仅依赖 `torch`，不引入额外第三方库
- 测试：`pytest`，测试文件放置于 `tests/python/`
- **严格报错原则**：对所有外部输入（`.epair` 文件内容、EP JSON 结构、字段类型）采用严格解析策略；遇到不认识的字段类型、缺失必要字段、类型不符，一律报 Error 级别的 `ValidationIssue`，不静默跳过、不猜测意图
- **组件规模原则**：单个组件实现代码控制在 50 行以内时，优先聚合而非拆分；实现复杂度上升后再重构拆分

### converter 模块

- `NodeIRConverter` 是抽象基类；具体实现（如 `AscendGEStubConverter`）在 `stub.py`
- `is_node_supported` 和 `convert_node` 必须保持幂等，不产生副作用
- stub 中的 `_OP_MAP` 以 `torch.ops.aten.<op>.<overload>` 为键（而非字符串），确保类型安全

### epair 模块

- `EpairWriter.write()` 和 `EpairReader.read()` 须严格对等：writer 写入的每个字段，reader 都能读取还原
- 复用 `torch.export.pt2_archive` 的 `PT2ArchiveWriter` / `PT2ArchiveReader`
- 路径常数统一来自 `torch.export.pt2_archive.constants`，不在代码中硬编码路径字符串
- `manifest.json` 是 epair 对 PT2 格式的唯一新增文件

### 格式约定

- `models/model.json` 是标准 EP JSON，唯一扩展是 node 对象上的可选 `ascend_ir` 字段
- `ascend_ir` 字段内仅含 `op_type`（str）和 `attrs`（dict），不重复 EP JSON 中已有的 shape/dtype 信息
- `manifest.json` 存储 `EpairManifest` 的 JSON 序列化结果

### C++ 模块

- 编码风格遵循 [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html)
- 函数名、方法名使用大驼峰（UpperCamelCase），如 `Partition()`、`BuildGraph()`
- 成员变量加 `_` 后缀，如 `archive_path_`
- 类名使用大驼峰，如 `EpairPartitioner`、`GraphPartitioner`
- **零警告原则**：C++ 代码必须在 `-Wall -Wextra -Werror` 下无警告编译；CMake 已配置 `-Werror`，PR 中不允许引入新的编译器警告
- **公共 Flag 原则**：所有 C++ target（库、可执行文件）必须通过 `DELEGATE_COMMON_FLAGS` 统一管理编译和链接选项；禁止在单个 target 上直接硬编码 `-Wall`/`-Wextra`/`-Werror` 等公共 flags，新增 target 时须显式调用 `target_compile_options` 和 `target_link_options` 并引用此变量。
- **ASAN 强制原则**：开发期间运行 C++ 测试时**必须**开启 ASAN（`cmake -DENABLE_ASAN=ON`）；提交前须确认 `ctest` 在 ASAN 构建下全部通过且无内存错误报告。
- **函数规模原则**：C++ 函数/方法应遵循单一职责原则，实现代码建议控制在 50 行以内（非强制），复杂逻辑应提取为私有辅助方法；与"组件规模原则"相同，50 行是参考阈值而非硬性限制，目标是保持函数可读性和可测试性。

### 不应做的事（避免过度工程）

- 不在 Python 侧做切图（切图推迟到 C++ 模块 2）
- `export_to_epair` API 不暴露 `converter` 参数（内部实现可独立演进）
- 不为假想的未来需求添加额外字段或抽象层
- stub 中的 `attrs` 可以为空 `{}`，等待正式 GE 组件接入后填充

---

## 关键参考文件（PyTorch 源码）

| 文件 | 用途 |
|------|------|
| `torch/export/pt2_archive/constants.py` | `MODELS_FILENAME_FORMAT`、`WEIGHTS_DIR` 等路径常数 |
| `torch/export/pt2_archive/_package.py` | `PT2ArchiveWriter/Reader`、`_package_state_dict`、`_package_constants` |
| `torch/_export/serde/schema.py` | EP JSON 格式的 ground truth（`ExportedProgram`、`Node` 等） |
| `torch/_export/serde/serialize.py` | `serialize(ep)` → `SerializedArtifact`（bytes） |

---

## C++ 工程构建

### 前置条件

- 激活包含 PyTorch（libtorch）的 Python 环境
- CMake >= 3.18，支持 FetchContent（会自动下载 nlohmann/json 和 googletest）
- 网络可访问 github.com（FetchContent 下载第三方依赖；如需代理，设置 `https_proxy`）

### 构建

```bash
TORCH_CMAKE_PREFIX=$(python -c "import torch; print(torch.utils.cmake_prefix_path)")
cmake -B build \
      -DCMAKE_PREFIX_PATH="$TORCH_CMAKE_PREFIX" \
      -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

开发期间**推荐**开启 ASAN（需先删除旧 build 缓存或使用新目录）：

```bash
cmake -B build \
      -DCMAKE_PREFIX_PATH="$TORCH_CMAKE_PREFIX" \
      -DENABLE_ASAN=ON
cmake --build build -j$(nproc)
```

### 运行测试

```bash
cd build && ctest --output-on-failure
# 或直接运行：./torch_delegate_tests

# 显式启用 leak detector（Linux 默认已含）
ASAN_OPTIONS=detect_leaks=1 ./build/torch_delegate_tests
```

### C++ 文件布局

```
csrc/
├── common/
│   ├── types.h                    ← AttrValue/AttrMap、NodeDesc、NpuSubgraph、CpuSegment、
│   │                                 ExecutionUnit、PartitionedGraph、ValidationResult
│   ├── epair_archive_reader.h     ← 封装 caffe2::serialize::PyTorchStreamReader
│   └── epair_archive_reader.cc
└── partitioner/
    ├── epair_json_parser.h/.cc    ← EP JSON 字符串 → ParsedGraph
    ├── graph_partitioner.h/.cc    ← ParsedGraph → PartitionedGraph + ValidationResult
    ├── epair_partitioner.h/.cc    ← 对外 API：EpairPartitioner::Partition()
tests/cpp/
    ├── gen_fixtures.py            ← 生成 .epair 测试固件（CMake 自动调用；支持 --output-dir）
    ├── test_epair_archive_reader.cc
    ├── test_epair_json_parser.cc
    └── test_graph_partitioner.cc
```

---

## 当前阶段状态

- [x] 设计文档（`docs/`）
- [ ] Python 实现（`torch_delegate/`）
- [ ] 测试（`tests/python/`）
- [x] C++ 模块 2（`csrc/partitioner/`）
- [ ] C++ 模块 3–4
