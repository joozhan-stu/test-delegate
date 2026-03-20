# Command: add-cann-stub-api

## 使用场景

在 `tests/cpp/cann_stub/` 中为一个或多个 CANN/ACL runtime API 添加 stub 实现，并配套添加 GTest 单元测试。

**典型触发场景：**
- 新增使用某 ACL API 的功能模块，需要让 CI 测试在无 NPU 硬件时通过
- 扩展 stub 覆盖范围以支持更复杂的集成测试

**调用示例（支持批量）：**
```
/add-cann-stub-api aclrtMemcpy
/add-cann-stub-api aclrtMemcpy aclrtMemcpyAsync aclrtMemset
```

---

## Skill Prompt

```
请为以下 CANN/ACL API 在 stub 中添加实现：$ARGUMENTS

对每个 API 逐一执行以下 4 个步骤。

---

### 准备：加载项目规范

在开始前，读取以下文件，以其当前内容作为唯一实现基准：

1. `docs/cann_stub.md`（stub 设计文档：目录结构、行为约定、全局状态结构）
2. `tests/cpp/cann_stub/ascendcl.cc`（现有 stub 实现，了解代码风格）
3. `tests/cpp/cann_stub/cann_stub_control.h`（控制接口，了解 CannStubState 字段）
4. `tests/cpp/test_cann_stub.cc`（现有测试，了解 fixture 风格）

**不得跳过此步骤。**

---

### Step 1：定位函数签名

在真实 CANN 头文件中查找该函数的完整声明：

- 主要查找路径：`${CANN_ROOT}/include/acl/acl_rt.h`
- 备用路径：`${CANN_ROOT}/include/acl/acl_base_rt.h` 及同目录其他头文件

记录：
- 完整函数签名（含参数类型和名称）
- 文件路径 + 行号（格式：`acl_rt.h:N`）
- 所有参数涉及的类型来源（哪个头文件定义）

**禁止猜测任何类型或签名。若未找到，停止并报告。**

---

### Step 2：确定 stub 行为

参考 `docs/cann_stub.md` 中的行为约定表，判断该 API 的：

- 返回值（通常 `ACL_SUCCESS`；错误注入路径）
- 副作用（参考下表）

**行为策略表（与 docs/cann_stub.md 保持一致）：**

| 函数类别 | 策略 |
|---------|------|
| Init/Finalize 类 | 更新 `initialized_` 标志 |
| SetDevice/ResetDevice 类 | 更新 `current_device_`（Reset 置 -1） |
| CreateStream 类 | `new` sentinel 对象写入句柄，加入 `live_streams_` |
| DestroyStream 类 | `delete` sentinel，从 `live_streams_` 移除 |
| Synchronize 类 | 无操作，返回 `ACL_SUCCESS` |
| Malloc 类（device 内存） | 真实 `malloc(size)`，记入 `live_allocs_`（pointer → size） |
| Free 类（device 内存） | 真实 `free(p)`，从 `live_allocs_` 移除 |
| 引入新 handle 类型 | 在 `CannStubState` 中新增对应的 `live_xxx_` 容器，并同步更新 `cann_stub_control.h` |
| 不属于上述类别的 API | 默认返回 `ACL_SUCCESS`，无副作用，并在代码注释中注明 |

所有函数均须支持一次性错误注入：在函数入口处检查并消费 `next_error_`。

---

### Step 3：添加实现

根据函数所属的 `.so`（通常为 `libascendcl.so`），在对应文件（`ascendcl.cc`）中添加函数体。

实现规范：
- `#include` 仅使用已在文件头部存在的头文件；不引入新的系统头文件，除非确实需要
- 若引入新 handle 类型，同步更新 `CannStubState` 结构体和 `cann_stub_control.h` 中的查询接口
- 所有访问 `g_state` 的代码必须持有 `state_mutex_`（使用 `std::lock_guard`）
- 错误注入模式：在函数最开始，通过 `std::lock_guard` 加锁后检查并消费 `next_error_`
- 编译约束：实现必须在 `-Wall -Wextra -Werror` 下零警告

**禁止：**
- 不拷贝或重新定义任何 ACL 类型（直接使用头文件中的定义）
- 仅添加本次传入的函数（禁止投机性 stub）
- 不新增 per-function 错误注入机制，使用现有 `next_error_` 一次性注入

---

### Step 4：添加测试

在 `tests/cpp/test_cann_stub.cc` 中，针对每个新增函数添加至少以下测试用例：

**正向测试（happy path）：**
- 调用函数，断言返回 `ACL_SUCCESS`
- 若有句柄/分配追踪：断言 `LiveXxxCount()` 增加

**生命周期/资源追踪测试：**
- Create → Destroy 完整生命周期，TearDown 断言 `LiveXxxCount() == 0`
- Malloc → Free 完整生命周期，可通过 `LiveAllocSizes()` 验证 size

**错误注入测试：**
- 调用 `cann_stub::SetNextError(/* 某个非零错误码 */)`
- 调用该函数，断言返回值为注入的错误码
- 断言 `LiveXxxCount()` 未变化（错误时不应修改状态）

测试 fixture：使用现有 `CannStubTest`（`SetUp` 调用 `Reset()`，`TearDown` 检查无泄漏）。

---

### 完成后输出

对每个处理的 API，输出：

```
### <函数名>

**签名来源：** `<文件>:<行号>`
**行为策略：** <简述>
**修改文件：**
- `tests/cpp/cann_stub/ascendcl.cc`（或其他 .cc）：添加函数体
- `tests/cpp/test_cann_stub.cc`：添加 N 个测试用例
- `tests/cpp/cann_stub/cann_stub_control.h`（若新增 handle 类型）：更新控制接口
```
```
