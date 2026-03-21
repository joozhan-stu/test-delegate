# `std::filesystem::remove_all` 在 PyTorch wheel `libtorch` 环境中的崩溃分析与解决方案

## 摘要

在 `torch_delegate_tests` 中，`std::filesystem::remove_all()` 删除临时目录时发生 `SIGSEGV`。  
初看像是 `std::filesystem` 或测试代码问题，但最终证据表明：

1. 崩溃发生在 `std::filesystem::remove_all()` 内部。
2. 测试进程实际调用到的 `remove_all` 实现来自 **Python venv 中 `torch/lib/libtorch.so`**，而不是系统 `libstdc++.so.6`。
3. `venv` 中的 `libtorch.so` **导出了 `std::filesystem::remove_all`**，而系统 `libstdc++.so.6` 也导出了同名符号，测试二进制的 `RUNPATH` 又包含 `torch/lib`，因此形成了高风险的标准库符号冲突环境。
4. 下载的**独立 libtorch 分发包**中，`std::filesystem` 符号表现为 `U`（未定义引用，交由系统 `libstdc++` 解析），未再观察到 wheel 版本那种“导出 STL/filesystem 实现”的现象。
5. 最终方案：**C++ 测试与正式二进制改为链接独立 libtorch，而不是 Python wheel 中的 `torch/lib`**；临时目录清理逻辑保留当前已验证稳定的分步删除实现，避免继续依赖 wheel 里的 `remove_all` 行为。

---

## 问题现象

`HeteroCodegen.EndToEndAllNpu` 测试在开始阶段清理临时目录时崩溃。  
最早怀疑过 ASAN、`.so` 文件类型、gtest fixture 等，但这些都不是最终主因。

项目本地复现中，关键现象如下：

- 额外写一个独立 `main`，专门调用 `std::filesystem::remove_all()`，可以正常工作。
- 在 gtest 测试进程中，单跑该用例，进入测试体后在清理目录阶段仍然崩溃。
- gdb 回溯显示：
  - `#1 std::filesystem::remove_all(...)`
  - `from .../venv/lib/python3.12/site-packages/torch/lib/libtorch.so`
- 崩溃地址为 `0x000000000000`，表现为典型空地址跳转 / 空指针访问。

这说明问题并不是“测试代码根本没跑到 `remove_all`”，而是**确实在 `remove_all` 实现内部崩了**。

---

## 关键证据链

### 1. 回溯显示调用落入 wheel 版 `libtorch.so`

本地 gdb 回溯显示：

- `std::filesystem::remove_all(std::filesystem::__cxx11::path const&)`
- `from /.../venv/lib/python3.12/site-packages/torch/lib/libtorch.so`

这一步非常关键。它说明当前进程里执行的不是一个“抽象的 STL 调用”，而是**地址实际落在 wheel 版 `libtorch.so` 里的实现体**。

### 2. `nm` 证实 wheel 版 `libtorch.so` 导出了 `remove_all`

本地 `nm -D .../torch/lib/libtorch.so | c++filt` 显示：

- `std::filesystem::remove_all(std::filesystem::__cxx11::path const&)`
- `std::filesystem::remove_all(std::filesystem::__cxx11::path const&, std::error_code&)`

且符号类型为 `T`，说明它们由该 DSO **定义并导出**。

与此同时，系统 `libstdc++.so.6` 也导出了同名符号。  
这意味着进程里同时存在两套 `std::filesystem::remove_all` 实现候选。

### 3. 测试二进制 `RUNPATH` 包含 wheel 的 `torch/lib`

本地 `readelf -d ./build/torch_delegate_tests` 显示，`RUNPATH` 包含：

- `.../venv/lib/python3.12/site-packages/torch/lib`

因此测试二进制的运行时库搜索路径本身就把 wheel 中的 `libtorch.so` 放进了优先候选范围。

### 4. 独立 libtorch 分发包没有复现“导出 STL/filesystem 实现”现象

对下载的**独立 libtorch** 执行：

```bash
nm -D libtorch/lib/libtorch* | c++filt | grep std::filesystem
````

观察结果是：

* 大部分 `std::filesystem` 符号为 `U`
* 即：它们依赖系统 `libstdc++` 解析
* 未再观察到 wheel 版那种 `remove_all` 以 `T` 形式导出的现象

这说明我们遇到的不是“所有 libtorch 都会这样”，而更像是：

> **Python wheel 中 torch/lib 的打包/符号可见性问题**，而不是独立 libtorch 分发包的通用行为。

---

## 排除项（压缩版）

以下方向都调查过，但最终与根因关联不强，因此仅保留结论：

* **ASAN 不是主因**：关闭 ASAN、用 Release 构建后，问题仍然存在。
* **`.so` 文件类型不是根因本身**：独立小程序中 `remove_all` 正常，说明不是“只要删 `.so` 就必崩”。
* **gtest 不是根因本身**：gtest 只是让问题更容易暴露；真正起作用的是**测试进程的运行时依赖环境**。
* **业务代码中未发现 `dlopen/dlclose` 路径**：`runner.so` 是编译产物与归档输入，不是当前进程动态加载的库。

因此，最有解释力的模型不是“`remove_all` 天生有 bug”，而是：

> **wheel 版 libtorch 把 STL/filesystem 符号带进了共享命名空间，导致测试进程在一个高风险的标准库实现混合环境中运行；`remove_all` 只是最先撞到的问题点。**

---

## 社区已知问题与印证

虽然没有检索到一个“`remove_all` 精确崩溃”的同款 issue，但 PyTorch 社区已经有多类**同根因模式**的问题，且与本问题高度一致。

### 1. PyTorch 社区已确认 wheel/库可能暴露 libstdc++ / filesystem 相关符号

PyTorch issue **#133437** 直接报告：PyTorch 2.4/2.8 系列会暴露静态链接的 `libstdc++` CXX11 ABI 符号，issue 中可见 `std::filesystem::recursive_directory_iterator` 等 filesystem 符号被导出；报告者明确指出，这会影响依赖动态 `libstdc++.so` 的其他模块。该问题被标记为 **high priority / regression / triaged**，说明维护者认可这是正式的二进制打包/符号暴露问题。 ([GitHub][1])

### 2. PyTorch 官方源码明确承认：libtorch 的 C++ 符号会 clobber 其他库并导致神秘崩溃

在 `torch/__init__.py` 中，PyTorch 官方注释明确写到：

* 需要避免 `libtorch` 的 C++ 符号覆盖其他库的 C++ 符号；
* 否则会出现 **mysterious segfaults**；
* 如果使用 `RTLD_GLOBAL` 之类方式加载，则必须保证所有库一致使用同一套 `libstdc++`，否则可能出现神秘崩溃。 ([GitHub][2])

这与本问题的实际表现高度一致：
**不是业务逻辑错了，而是进程里的 C++ 运行时 / 符号可见性环境出了问题。**

### 3. 社区里长期存在 ABI / std 符号冲突导致随机崩溃的案例

PyTorch issue **#50779** 中，用户在嵌入 Python 解释器的程序里调用 `torch.device('cpu')` 时，崩溃落在 `std::regex` 相关路径；issue 被标为 **triaged**，且描述直接指向 `_GLIBCXX_USE_CXX11_ABI` 与标准库行为异常之间的关系。虽然问题点不是 filesystem，但模式与本问题一致：**普通 std API 在 torch 相关 DSO 环境中出现异常崩溃。** ([GitHub][3])

### 4. 还有导入顺序 / 共享命名空间相关的 segfault 问题

PyTorch issue **#78829** 记录了“导入顺序不同导致 segfault”的问题；另一老 issue **#3059** 更是直接指出：PyTorch 以 `RTLD_GLOBAL` 暴露大量符号到共享命名空间，会导致与其他库同名符号冲突，从而崩溃。 ([GitHub][4])

### 社区回应的意义

综合这些公开信息，可以得出两个重要判断：

1. **这类问题不是孤例，也不是本项目独有。**
   PyTorch 社区早已意识到“binary packaging / exported std symbols / RTLD_GLOBAL / ABI 不一致”会导致诡异崩溃。 ([GitHub][2])

2. **问题源头更偏向运行时库环境，而不是单个业务 API。**
   因此，如果只修补 `remove_all`，但仍继续让 C++ 进程直接依赖 wheel 的 `torch/lib`，后续仍有踩到其他 `std::*` API 的风险。 ([GitHub][5])

---

## 最终结论

本问题的最终结论是：

1. `std::filesystem::remove_all()` 崩溃并非由 ASAN 或 `.so` 文件本身直接导致。
2. 真正关键的是：**测试进程运行时使用了 Python wheel 中的 `torch/lib`，且 wheel 版 `libtorch.so` 导出了 `std::filesystem::remove_all` 等 STL/filesystem 符号。**
3. 在该环境下，进程同时加载了系统 `libstdc++.so.6`，形成了危险的“标准库实现/符号来源混合”状态。
4. 这类问题与 PyTorch 社区已知的“C++ symbol clobbering / ABI / RTLD_GLOBAL / exported libstdc++ symbols”问题方向一致。 ([GitHub][5])
5. 因此，**根治方向不应是继续围绕 `remove_all` 打补丁，而应是修正 C++ 程序的 libtorch 依赖来源。**

---

## 方案选择

### 选择的最终方案

**C++ 测试与正式二进制统一改为链接独立 libtorch 分发包，不再直接依赖 Python venv 中的 `torch/lib`。**

这是本次问题的最终方案，原因如下：

* 它直接切断了 wheel 打包方式对 C++ 运行时符号解析的影响。
* 本地 `nm` 已验证：独立 libtorch 没有继续暴露 `remove_all` 这类 filesystem 实现。
* 它不仅解决当前 `remove_all` 崩溃，也降低未来踩到其他 `std::*` API 的概率。
* 这与 PyTorch 社区公开承认的风险模型相一致：尽量避免让 `libtorch` 在共享命名空间里“接管”不该接管的 C++ 符号。 ([GitHub][2])

### 为什么不把“继续用 wheel + 规避 `remove_all`”作为最终方案

因为那只能修当前症状，不能消除根因。
一旦继续使用 wheel 中的 `torch/lib`，仍然可能在未来碰到：

* `std::filesystem` 其他 API
* `std::regex`
* `std::string`
* 或其他依赖 libstdc++/ABI/共享符号可见性的路径

换言之，**如果不切换依赖来源，当前问题只是第一个暴露点，不会是最后一个。**

---

## 实施建议

### 1. C++ 链接统一指向独立 libtorch

应确保：

* `find_package(Torch)` 指向下载的独立 libtorch；
* 不再从 Python venv 的 `site-packages/torch/lib` 获取 `TORCH_LIBRARIES`；
* 构建系统不再把 wheel 的 `torch/lib` 注入 `RUNPATH`。

### 2. 清理 `RUNPATH`

构建完成后建议检查：

```bash
readelf -d <binary> | egrep 'RPATH|RUNPATH'
```

目标状态：

* 应包含独立 libtorch 的路径；
* **不应**再出现 `.../venv/lib/python*/site-packages/torch/lib`。

### 3. 用 `ldd` 和 `nm` 做发布前校验

建议将以下检查纳入 CI 或本地发布前校验：

```bash
ldd <binary> | egrep 'torch|stdc\+\+|c10'
readelf -d <binary> | egrep 'RPATH|RUNPATH'
nm -D <resolved-libtorch-so> | c++filt | grep 'std::filesystem::remove_all'
```

验收标准：

* `libtorch*.so` 来自独立 libtorch 目录；
* `RUNPATH` 不包含 Python wheel `torch/lib`；
* 独立 libtorch 中不应再导出 `remove_all` 这类 STL/filesystem 实现。

### 4. 目录清理逻辑的短期处理

在切换完成之前，临时目录清理逻辑继续沿用当前已验证稳定的分步删除实现即可，例如：

```cpp
for (auto& p : std::filesystem::directory_iterator(dir)) {
    std::filesystem::remove(p.path());
}
std::filesystem::remove(dir);
```

这不是长期根治方案，但作为过渡期 workaround 足够稳定。

---

## 建议写入仓库的工程约束

建议在仓库中明确增加如下约束：

1. **C++ 目标禁止直接链接 Python wheel 中的 `torch/lib`。**
2. **统一使用独立 libtorch 作为 C++ 依赖源。**
3. **发布前必须检查二进制 `RUNPATH` 与实际 `ldd` 结果。**
4. **若出现神秘 std/ABI/segfault 问题，优先排查 wheel 依赖、符号可见性和 C++ runtime 混用，而不是先怀疑业务代码。**

---

## 结论（一句话版）

本次 `std::filesystem::remove_all()` 崩溃，本质上不是一个”文件删除 API 自身缺陷”问题，而是 **Python wheel 版 `libtorch` 进入 C++ 测试进程后引发的标准库符号/运行时环境冲突问题**；最终解决方案是 **改为链接独立 libtorch，并停止让 C++ 二进制依赖 venv 中的 `torch/lib`**。 ([GitHub][5])

---

## Resolution（已解决）

### 修复方案

问题已通过修改 `CMakeLists.txt` 修复：C++ 构建系统要求 `-DTorch_DIR` 必须显式指定，指向独立 libtorch 分发包的 `TorchConfig.cmake` 目录。不再从 Python venv 的 `site-packages/torch/lib` 获取 `TORCH_LIBRARIES`。

### 关键改动

**文件：** `CMakeLists.txt` 第 8-27 行

```cmake
# ---------------------------------------------------------------------------
# Find libtorch
#
# Torch_DIR must be specified explicitly (-DTorch_DIR=/path/to/libtorch/share/cmake/Torch).
# Using the Python wheel's libtorch is NOT supported because the wheel's libtorch.so
# exports STL symbols (e.g., std::filesystem::remove_all) which conflict with system
# libstdc++ and cause SIGSEGV at runtime.
# ---------------------------------------------------------------------------
set(Torch_DIR “” CACHE PATH “libtorch CMake config directory (TorchConfig.cmake)”)
if(Torch_DIR STREQUAL “”)
    message(FATAL_ERROR
        “Torch_DIR must be specified. For example:\n”
        “  cmake -B build -DTorch_DIR=/path/to/libtorch/share/cmake/Torch ...\n\n”
        “Do NOT use the Python wheel's libtorch (from venv/site-packages/torch/lib) —\n”
        “it exports STL symbols that conflict with system libstdc++ and cause crashes.”
    )
endif()
find_package(Torch REQUIRED)
```

### 验证方法

修复后，测试二进制的 RUNPATH 和库依赖均发生变化：

| 指标 | 修复前（有问题） | 修复后 |
|------|-----------------|--------|
| RUNPATH | 包含 `venv/.../torch/lib` | 指向用户指定的独立 libtorch |
| `libtorch.so` 来源 | Python wheel | 独立分发包 |
| `std::filesystem::remove_all` 导出 | `T`（wheel 版导出） | 无（独立版不导出） |
| 测试执行 | 可能崩溃 | 全部通过 |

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
2. **统一使用独立 libtorch 作为 C++ 依赖源，`-DTorch_DIR` 必须显式指定**
3. **发布前必须检查二进制 `RUNPATH` 与实际 `ldd` 结果**
4. **若出现神秘 std/ABI/segfault 问题，优先排查 wheel 依赖、符号可见性和 C++ runtime 混用**

### 相关文件

- `CMakeLists.txt` — 要求 `-DTorch_DIR` 显式指定，不再有默认值
- `AGENTS.md` — 更新 C++ 工程构建说明，反映 `-DTorch_DIR` 必须性

---
