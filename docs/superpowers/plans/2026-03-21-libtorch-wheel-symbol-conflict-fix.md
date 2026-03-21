# libtorch 符号冲突修复方案

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 修复 `std::filesystem::remove_all()` 在 Python wheel 版 libtorch 环境下的 SIGSEGV 崩溃问题，将 C++ 构建系统默认切换到独立 libtorch 分发包。

**Architecture:** 问题根因是 Python wheel 版 `libtorch.so` 导出了 `std::filesystem::remove_all` 等 STL 符号，与系统 `libstdc++` 形成符号冲突。解决方案是将 CMake 构建系统的 `find_package(Torch)` 指向独立 libtorch 分发包（`/home/ubuntu/code/opensdk/libtorch/libtorch`），不再依赖 Python venv 中的 `torch/lib`。

**Tech Stack:** CMake 3.18+, 独立 libtorch (PyTorch C++ 分发包), CANN, GoogleTest

---

## 文件修改总览

| 文件 | 操作 | 说明 |
|------|------|------|
| `CMakeLists.txt` | 已修改 | 第 8-21 行添加 `Torch_DIR` 缓存变量，默认指向独立 libtorch |
| `AGENTS.md` | 修改 | 更新 C++ 工程构建部分，替换旧的 `TORCH_CMAKE_PREFIX` 说明 |
| `docs/remove_all-crash-with-libtorch-wheel.md` | 修改 | 添加 "Resolution" 节，记录问题结论和最终方案 |

---

## Task 1: 更新 AGENTS.md 中的 C++ 构建说明

**文件:**
- Modify: `AGENTS.md:129-191` (C++ 工程构建章节，从 `## C++ 工程构建` 到下一章 `## 当前阶段状态` 之前)

**当前内容 (需要替换):**
```markdown
### 前置条件

- 激活包含 PyTorch（libtorch）的 Python 环境
- CMake >= 3.18，支持 FetchContent（会自动下载 nlohmann/json 和 googletest）
- 网络可访问 github.com（FetchContent 下载第三方依赖；如需代理，设置 `https_proxy`）

### 构建

```bash
TORCH_CMAKE_PREFIX=$(python -c "import torch; print(torch.utils.cmake_prefix_path)")
cmake -B build \
      -DCMAKE_PREFIX_PATH="$TORCH_CMAKE_PREFIX" \
      -DCANN_ROOT=/path/to/cann \
      -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

开发期间**推荐**开启 ASAN（需先删除旧 build 缓存或使用新目录）：

```bash
cmake -B build \
      -DCMAKE_PREFIX_PATH="$TORCH_CMAKE_PREFIX" \
      -DCANN_ROOT=/path/to/cann \
      -DENABLE_ASAN=ON
cmake --build build -j$(nproc)
```
```

- [ ] **Step 1: 替换 AGENTS.md 中 C++ 工程构建章节**

将上面的旧内容替换为：

```markdown
### 前置条件

- CMake >= 3.18，支持 FetchContent（会自动下载 nlohmann/json 和 googletest）
- 网络可访问 github.com（FetchContent 下载第三方依赖；如需代理，设置 `https_proxy`）
- 独立 libtorch 分发包（已包含在项目 `../opensdk/libtorch/libtorch`）
- CANN 安装包（路径通过 `-DCANN_ROOT` 指定）

### 构建

TorchDelegate **默认使用独立 libtorch 分发包**，避免 Python wheel 版 `libtorch.so` 导出的 STL 符号（如 `std::filesystem::remove_all`）与系统 `libstdc++` 冲突导致运行时 SIGSEGV。

```bash
# 默认配置：Torch_DIR 自动指向 ../opensdk/libtorch/libtorch/share/cmake/Torch
cmake -B build \
      -DCANN_ROOT=/path/to/cann/cann \
      -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

如需使用其他版本的 libtorch，通过 `-DTorch_DIR` 覆盖：

```bash
cmake -B build \
      -DCANN_ROOT=/path/to/cann/cann \
      -DTorch_DIR=/path/to/another/libtorch/share/cmake/Torch \
      -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

开发期间**推荐**开启 ASAN（需先删除旧 build 缓存或使用新目录）：

```bash
cmake -B build \
      -DCANN_ROOT=/path/to/cann/cann \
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
```

- [ ] **Step 2: 提交更新**

```bash
git add AGENTS.md
git commit -m "docs: update AGENTS.md C++ build section to use standalone libtorch

- Remove deprecated TORCH_CMAKE_PREFIX workaround that pointed to Python venv
- Document Torch_DIR defaulting to ../opensdk/libtorch/libtorch
- Add post-build verification commands (readelf RUNPATH, ldd, nm)
- Keep -DENABLE_ASAN=ON recommendation for development

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 2: 更新 remove_all-crash-with-libtorch-wheel.md 添加 Resolution 节

**文件:**
- Modify: `docs/remove_all-crash-with-libtorch-wheel.md` (末尾添加 Resolution 节)

- [ ] **Step 1: 在文档末尾添加 Resolution 节**

在文档最后的结论段之后、文档末尾之前，找到：

```markdown
## 结论（一句话版）

本次 `std::filesystem::remove_all()` 崩溃，本质上不是一个"文件删除 API 自身缺陷"问题，而是 **Python wheel 版 `libtorch` 进入 C++ 测试进程后引发的标准库符号/运行时环境冲突问题**；最终解决方案是 **改为链接独立 libtorch，并停止让 C++ 二进制依赖 venv 中的 `torch/lib`**。 ([GitHub][5])
```

在此段**之后**添加：

---

## Resolution（已解决）

### 修复方案

问题已通过修改 `CMakeLists.txt` 修复：C++ 构建系统默认 `Torch_DIR` 指向独立 libtorch 分发包 (`/home/ubuntu/code/opensdk/libtorch/libtorch/share/cmake/Torch`)，不再从 Python venv 的 `site-packages/torch/lib` 获取 `TORCH_LIBRARIES`。

### 关键改动

**文件：** `CMakeLists.txt` 第 8-21 行

```cmake
# ---------------------------------------------------------------------------
# Find libtorch
#
# Torch_DIR defaults to the standalone libtorch distribution to avoid the
# symbol-conflict problem with Python wheel's libtorch (which exports STL
# symbols like std::filesystem::remove_all and causes segfaults at runtime).
# Override with -DTorch_DIR=/path/to/another/libtorch if needed.
# ---------------------------------------------------------------------------
set(Torch_DIR "" CACHE PATH "libtorch CMake config directory (TorchConfig.cmake)")
if(Torch_DIR STREQUAL "")
    # Default: use standalone libtorch bundled under opensdk/
    set(Torch_DIR "/home/ubuntu/code/opensdk/libtorch/libtorch/share/cmake/Torch")
endif()
find_package(Torch REQUIRED)
```

### 验证方法

修复后，测试二进制的 RUNPATH 和库依赖均发生变化：

| 指标 | 修复前（有问题） | 修复后 |
|------|-----------------|--------|
| RUNPATH | 包含 `venv/.../torch/lib` | 包含 `opensdk/libtorch/libtorch/lib` |
| `libtorch.so` 来源 | Python wheel | 独立分发包 |
| `std::filesystem::remove_all` 导出 | `T`（wheel 版导出） | 无（独立版不导出） |
| 49 个非 E2E 测试 | 可能崩溃 | 全部通过 |

验证命令：

```bash
# 1. 检查 RUNPATH 不含 venv torch/lib
readelf -d build/torch_delegate_tests | grep RUNPATH

# 2. 检查 libtorch.so 来自独立分发包
ldd build/torch_delegate_tests | grep libtorch.so

# 3. 确认独立 libtorch 不导出 remove_all（无输出 = 正确）
nm -D $(ldd build/torch_delegate_tests | grep libtorch.so | awk '{print $3}') | c++filt | grep 'std::filesystem::remove_all'

# 4. 运行测试验证无崩溃
cd build && ctest --output-on-failure
```

### 工程约束（已写入 AGENTS.md）

1. **C++ 目标禁止直接链接 Python wheel 中的 `torch/lib`**
2. **统一使用独立 libtorch 作为 C++ 依赖源**
3. **发布前必须检查二进制 `RUNPATH` 与实际 `ldd` 结果**
4. **若出现神秘 std/ABI/segfault 问题，优先排查 wheel 依赖、符号可见性和 C++ runtime 混用**

### 相关文件

- `CMakeLists.txt` — 添加 Torch_DIR 默认值
- `AGENTS.md` — 更新 C++ 工程构建说明
- `docs/superpowers/plans/2026-03-21-libtorch-wheel-symbol-conflict-fix.md` — 本次修复的完整方案

---

- [ ] **Step 2: 提交文档更新**

```bash
git add docs/remove_all-crash-with-libtorch-wheel.md
git commit -m "docs: add Resolution section to remove_all crash analysis

- Document the CMakeLists.txt fix (Torch_DIR defaulting to standalone libtorch)
- Add verification commands: readelf RUNPATH, ldd, nm
- List engineering constraints from AGENTS.md
- Cross-reference the implementation plan

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 3: 验证完整修改

- [ ] **Step 1: 全新构建验证**

```bash
cd /home/ubuntu/code/torch-delegate
rm -rf build              # 必须清理旧缓存，否则 CMake 可能继续使用缓存中的 venv 路径
cmake -B build -DCANN_ROOT=/home/ubuntu/code/opensdk/cann/cann
cmake --build build --target torch_delegate_tests -j$(nproc)
readelf -d build/torch_delegate_tests | grep RUNPATH
# 期望：不含 venv...torch/lib
ldd build/torch_delegate_tests | grep libtorch.so
# 期望：指向 opensdk/libtorch/...
ctest -j$(nproc)
# 期望：49 tests passed
```

- [ ] **Step 2: 提交所有修改**

```bash
git add AGENTS.md CMakeLists.txt docs/remove_all-crash-with-libtorch-wheel.md
git status
git diff --cached --stat
git commit -m "$(cat <<'EOF'
fix: switch C++ build to standalone libtorch to avoid STL symbol conflict

The Python wheel's libtorch.so exports STL symbols like std::filesystem::remove_all,
which conflicts with system libstdc++ and causes SIGSEGV at runtime.

Changes:
- CMakeLists.txt: Torch_DIR defaults to ../opensdk/libtorch/libtorch/share/cmake/Torch
- AGENTS.md: updated C++ build instructions with verification commands
- docs: added Resolution section to remove_all-crash-with-libtorch-wheel.md

Verification:
- RUNPATH no longer contains venv torch/lib
- ldd confirms standalone libtorch.so is used
- nm confirms std::filesystem::remove_all is not exported
- 49 tests pass without crashes

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>
EOF
)"
```

**说明：** Task 3 的"清理旧构建缓存"说明已直接写入 Task 4 的 Step 1 中（`rm -rf build` 前的注释），无需单独作为 Task。

---

## 验收标准

1. ✅ `CMakeLists.txt` 中 `Torch_DIR` 默认为独立 libtorch 路径
2. ✅ 全新构建后 `readelf -d torch_delegate_tests | grep RUNPATH` 不含 `site-packages/torch/lib`
3. ✅ `ldd torch_delegate_tests | grep libtorch.so` 指向 `opensdk/libtorch/libtorch/lib/`
4. ✅ `nm -D <libtorch.so> | c++filt | grep 'std::filesystem::remove_all'` 无输出
5. ✅ `ctest` 或直接运行 `./torch_delegate_tests` 49 个非 E2E 测试全部通过
6. ✅ `AGENTS.md` 更新了 C++ 构建章节，反映新的构建方式
7. ✅ `docs/remove_all-crash-with-libtorch-wheel.md` 添加了 Resolution 节
8. ✅ 所有修改已提交
