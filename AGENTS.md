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
    ├── module_4_scheduler.md
    └── cann_stub.md                       ← CANN stub 设计文档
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

### CANN stub

- **CANN_ROOT 必须显式指定**：`cmake` 时必须传入 `-DCANN_ROOT=<path>`，指向含 `include/acl/` 和 `lib64/` 的 CANN 安装目录；未指定或头文件不存在均报 `FATAL_ERROR`。
- **stub 与真实库 ABI 等价**：`libascendcl.so` stub 的 SONAME 和导出符号与真实 CANN 库相同，输出到 `${build}/tests/cpp/cann_stub/lib64/libascendcl.so`；编译期无需区分 stub/生产模式，运行时通过 `LD_LIBRARY_PATH` 决定加载哪个。
- **ctest 自动注入 LD_LIBRARY_PATH**：`CMakeLists.txt` 通过 `set_tests_properties` 将 stub 路径注入到 `ctest` 运行环境，无需手动设置。
- **头文件策略**：stub 实现文件直接 `#include <acl/acl_rt.h>`，使用真实 CANN 头文件中的类型定义，不拷贝、不重新定义任何 ACL 类型。
- **stub 文件命名规则**：一个 `.cc` 文件对应一个 `.so`，文件名与 `.so` 去掉 `lib` 前缀后的名称相同（如 `ascendcl.cc` → `libascendcl.so`）；新增 stub `.so` 时在同目录新增对应 `.cc`，不修改已有文件。
- **测试控制接口**：仅供测试文件使用的 `cann_stub_control.h`（`cann_stub` 命名空间）提供 `Reset()`、`IsInitialized()`、`CurrentDevice()`、`LiveStreamCount()`、`LiveAllocCount()`、`SetNextError()`、`LiveAllocSizes()`；每个 GTest fixture 须在 `SetUp()` 调用 `Reset()`，在 `TearDown()` 断言无流/内存泄漏。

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

- CMake >= 3.18，支持 FetchContent（会自动下载 nlohmann/json 和 googletest）
- 网络可访问 github.com（FetchContent 下载第三方依赖；如需代理，设置 `https_proxy`）
- 独立 libtorch 分发包（已包含在项目 `../opensdk/libtorch/libtorch`）
- CANN 安装包（路径通过 `-DCANN_ROOT` 指定）
- Python 环境（用于运行 fixture 生成脚本 `tests/cpp/gen_fixtures.py`，该脚本依赖 `torch` 包）

### 构建

TorchDelegate **必须显式指定 `-DTorch_DIR`**，指向独立 libtorch 分发包的 `TorchConfig.cmake` 所在目录。不支持使用 Python wheel 的 `libtorch.so`（来自 `venv/site-packages/torch/lib`），因为 wheel 版会导出 STL 符号（如 `std::filesystem::remove_all`）与系统 `libstdc++` 冲突导致 SIGSEGV。

```bash
cmake -B build \
      -DCANN_ROOT=/path/to/cann/cann \
      -DTorch_DIR=/path/to/libtorch/share/cmake/Torch \
      -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

开发期间**推荐**开启 ASAN（需先删除旧 build 缓存或使用新目录）：

```bash
cmake -B build \
      -DCANN_ROOT=/path/to/cann/cann \
      -DTorch_DIR=/path/to/libtorch/share/cmake/Torch \
      -DENABLE_ASAN=ON
cmake --build build -j$(nproc)
```

### 验证构建结果

构建完成后，验证测试二进制已正确链接独立 libtorch（而非 Python venv 的 torch/lib）：

```bash
# 检查 RUNPATH：不应包含 site-packages/torch/lib
readelf -d build/torch_delegate_tests | grep RUNPATH

# 检查实际加载的 libtorch.so 路径
ldd build/torch_delegate_tests | grep libtorch.so

# 确认 libtorch.so 不导出 std::filesystem::remove_all（独立 libtorch 的特征）
nm -D $(ldd build/torch_delegate_tests | grep libtorch.so | awk '{print $3}') | c++filt | grep 'std::filesystem::remove_all'
# 期望输出：（无输出，表示独立 libtorch 不导出该符号）
```

### 运行测试

```bash
cd build && ctest --output-on-failure
# 或直接运行：./torch_delegate_tests

# 显式启用 leak detector（Linux 默认已含）
ASAN_OPTIONS=detect_leaks=1 ./build/torch_delegate_tests
```

`ctest` 会自动通过 `set_tests_properties` 注入 `LD_LIBRARY_PATH`，使测试加载 stub `libascendcl.so`，无需手动设置。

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
    ├── cann_stub/
    │   ├── ascendcl.cc            ← libascendcl.so stub 实现（9 个 ACL API）
    │   └── cann_stub_control.h    ← 测试控制接口（Reset/查询/错误注入）
    ├── gen_fixtures.py            ← 生成 .epair 测试固件（CMake 自动调用；支持 --output-dir）
    ├── test_epair_archive_reader.cc
    ├── test_epair_json_parser.cc
    ├── test_graph_partitioner.cc
    └── test_cann_stub.cc          ← CANN stub 单元测试（19 个测试用例）
```

---

## 当前阶段状态

- [x] 设计文档（`docs/`）
- [ ] Python 实现（`torch_delegate/`）
- [ ] 测试（`tests/python/`）
- [x] C++ 模块 2（`csrc/partitioner/`）
- [x] CANN stub（`tests/cpp/cann_stub/`）
- [ ] C++ 模块 3–4
