# Fallback 特性设计文档

**状态**：设计阶段
**日期**：2026-04-01
**作者**：TorchorchDelegate 项目组

---

## 1. 背景与目标

### 1.1 问题场景

在 GE 图模式下集成第三方算子时，用户需要：

1. 实现 kernel（如 Triton、TileLang、AscendC）
2. 实现 GE 自定义算子（继承 `EagerExecuteOp`，通过 `REG_AUTO_MAPPING_OP` 注册）
3. 处理复杂的内存管理和 kernel launch 逻辑

这导致用户适配 GE 图模式的复杂度较高。

### 1.2 设计目标

通过 fallback 机制，降低用户适配 GE 图模式的复杂度：

1. **用户只需提供 PyTorch 自定义算子**：用户已经熟悉 PyTorch 自定义算子开发，无需学习 GE API
2. **自动生成 GE 自定义算子**：通过 codegen 工具自动生成 GE 自定义算子代码
3. **从 epair 文件提取算子描述**：torchair 层导出的 epair 文件包含完整的算子描述信息
4. **透明 fallback**：GE 自定义算子通过 PyTorch Dispatcher 调用用户提供的算子实现
5. **设备一致性**：数据始终在 NPU 设备上执行，避免不必要的设备间拷贝

### 1.3 前置条件

**用户需要提供**：

1. **PyTorch 自定义算子实现**（`.so` 文件）：
   - 注册到 PyTorch Dispatcher（`PrivateUse1` key）
   - 提供 Meta 实现（用于 `torch.compile` 图模式）
   - 算子实现使用 NPU API（如 aclnn、TileLang 等）

2. **epair 文件**（torchair 层导出）：
   - 类似 pt2 的压缩文件格式
   - 包含模型的描述 JSON 文件
   - 包含 fallback 回 aten 需要的自定义算子名描述信息

**用户提供后，TorchorchDelegate 自动生成**：

1. **GE 自定义算子代码**（`custom_op.cpp`）
2. **编译配置**（`CMakeLists.txt`）
3. **编译产物**（`libcust_opapi.so`）

---

## 2. 整体架构

```
┌─────────────────────────────────────────────────────────┐
│ 用户侧（用户提供）                                      │
│                                                          │
│ 1. PyTorch 自定义算子实现（.so）                        │
│    - 注册 PrivateUse1 dispatch key                       │
│    - 提供 Meta 实现                                      │
│    - 使用 NPU API 实现（aclnn、TileLang 等）             │
│                                                          │
│ 2. epair 文件（torchair 层导出）                       │
│    - 类似 pt2 的压缩文件格式                            │
│    - 包含模型的描述 JSON 文件                            │
│    - 包含 fallback 回 aten 需要的自定义算子名描述信息  │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│ Codegen 工具（TorchorchDelegate 提供）                 │
│                                                          │
│ 1. 读取 epair 文件                                     │
│ 2. 提取算子描述信息                                    │
│ 3. 验证配置                                            │
│ 4. 生成 GE 自定义算子代码                                │
│ 5. 生成编译配置                                          │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│ 生成产物（自动生成）                                     │
│                                                          │
│ 1. custom_op.cpp（GE 自定义算子实现）                    │
│ 2. CMakeLists.txt（编译配置）                            │
│ 3. libcust_opapi.so（编译产物）                          │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│ 运行时调用链                                            │
│                                                          │
│ GE 图模式 → GE 自定义算子 Execute                      │
│   → 创建 NPU at::Tensor                               │
│   → PyTorch Dispatcher 调用用户算子（.out 版本）         │
│   → 用户算子使用 NPU API 执行（零拷贝）                  │
└─────────────────────────────────────────────────────────┘
```

---

## 3. epair 文件格式

### 3.1 epair 文件结构

epair 文件是 torchair 层导出的压缩文件，类似 pt2 格式：

```
model.epair（ZIP 结构）
）
├── manifest.json                          # epair 专有文件
├── models/
│   └── model.json                         # 模型描述 JSON 文件
└── data/
    ├── weights/
    │   ├── weight_0, weight_1 ...
    │   └── model_weights_config.json
    └── constants/
        ├── tensor_0, tensor_1 ...
        └── model_constants_config.json
```

### 3.2 算子描述信息来源（最小集）

Codegen 工具从 epair 文件中提取以下**必需**信息：

1. **算子名称**：从 `model.json` 中的节点信息提取
   - 用途：生成 GE 自定义算子类名
   - 示例：`"AddCustom"`

2. **输入输出信息**：从 `model.json` 中的节点 inputs/outputs 提取
   - 用途：生成 Execute 方法中的 tensor 提取和分配代码
   - 示例：`inputs: [{"as_tensor": "x"}, {"as_tensor": "y"}], outputs: ["z"]`

3. **PyTorch 算子名称**：从 `model.json` 中的中的节点 target 提取
   - 用途：通过 Dispatcher 调用用户算子
   - 示例：`"tilelang_op::tilelang_add.default"` 或 `"tilelang_op::tilelang_add.out"`

### 3.3 算子重载处理

PyTorch 自定义算子可能存在多种重载版本，但在 GE 图模式 fallback 场景中，主要关注以下两种：

| 重载类型 | target 示例（FX 图上） | 特点 | 是否需要 codegen |
|---------|---------------------|------|------------------|
| 标准版本 | `tilelang_op::tilelang_add` 或 `tilelang_op::tilelang_add.default` | 返回新 tensor | ✅ 是 |
| out 零拷贝版本 | `tilelang_op::tilelang_add.out` | 写入用户提供的 out tensor | ✅ 是 |

**FX 图上的 target 表达**：

- **out 版本**：FX 图上的 target 以 `.out` 结尾
  - 示例：`torch.ops.tilelang_op.tilelang_add.out`
- **标准版本**：FX 图上的 target 可能**不带** overload 后缀，或带 `.default` 后缀
  - 示例：`torch.ops.tilelang_op.tilelang_add` 或 `torch.ops.tilelang_op.tilelang_add.default`

**重载类型区分逻辑**：

```cpp
// 判断是否为原地操作版本
bool IsInplaceVersion(const std::string& target) {
    return target[target.size() - 1] == '_';
}

// 判断是否为 out 版本
bool IsOutVersion(const std::string& target) {
    return target.find(".out") != std::string::npos;
}

// 判断是否为标准版本（无论是否带 .default）
bool IsDefaultVersion(const std::string& target) {
    return !IsInplaceVersion(target) && !IsOutVersion(target);
}
```

**说明**：
- **优先判断原地操作**：以 `_` 结尾的算子为原地操作，使用 `MakeOutputRefInput`
- **其次判断 `.out`**：`.out` 是一个特殊的 overload，需要特殊处理
- **其他情况为默认版本**：无论是否带 `.default`，都按标准版本处理
- **原因**：
  - 原地操作（`_`）和 out 版本（`.out`）是特殊 overload，需要特殊处理
  - `.default` 是默认 overload 后缀，可以省略

**已知重载后缀列表**（用于 future 扩展）：

| 后缀 | 示例 | 说明 | 当前处理方式 |
|------|------|------|-------------|
| `_` | `tilelang_op::tilelang_add_` | 原地操作重载 | 单独处理（使用 `MakeOutputRefInput`） |
| `.default` | `tilelang_op::tilelang_add.default` | 默认重载 | 按标准版本处理 |
| `.out` | `tilelang_op::tilelang_add.out` | 零拷贝重载 | 单独处理 |
| `.Tensor` | `tilelang_op::tilelang_add.Tensor` | Tensor 重载 | 按标准版本处理（未来可扩展） |

**其他 PyTorch 重载类型**（在 fallback 场景中通常不需要单独处理）：

| 重载类型 | 示例 | 说明 | GE 图模式支持 |
|---------|------|------|--------------|
| Tensor 原地操作 | `tilelang_op::tilelang_add_` | 原地修改输入 tensor | ✅ 支持（通过 `MakeOutputRefInput`） |
| Scalar 重载 | `tilelang_op::tilelang_add.Scalar` | 与标量相加，可通过 dtype 转换处理 | ✅ 支持 |
| dtype 重载 | `tilelang_op::tilelang_add.float` | 指定 dtype，可通过 dtype 转换处理 | ✅ 支持 |

**对 codegen 的影响**（仅针对标准版本、.out 和原地操作）：

1. **算子名称生成**：
    - 标准版本：`AddCustom`
    - out 版本：`AddCustomOut`（自动添加 `Out` 后缀）
    - 原地操作：`AddCustom_`（保留 `_` 后缀）

2. **输入输出处理**：
    - 标准版本：分配输出 tensor
    - out 版本：从输入中获取 out tensor，不分配
    - 原地操作：使用 `MakeOutputRefInput`，输出引用输入

3. **Execute 方法生成**：
    - 标准版本：`ctx->MallocOutputTensor()`
    - out 版本：`ctx->GetInputTensor(out_index)`
    - 原地操作：`ctx->MakeOutputRefInput(output_index, input_index)`

**原地操作实现示例**：

```cpp
// 原地操作：tilelang_add_(Tensor self, Tensor other) -> Tensor
graphStatus Execute(gert::EagerOpExecutionContext *ctx) {
    // 1. 获取输入 tensor
    const gert::Tensor *input_self = ctx->GetInputTensor(0);
    const gert::Tensor *input_other = ctx->GetInputTensor(1);

    // 2. 创建 NPU at::Tensor（无数据拷贝）
    at::Tensor torch_self = CreateNpuTensor(input_self);
    at::Tensor torch_other = CreateNpuTensor(input_other);

    // 3. 通过 Dispatcher 调用 PyTorch 原地操作
    static const auto op_func =
        torch::Dispatcher::singleton()
            .findSchemaOrThrow("tilelang_op::tilelang_add_", "")
            .typed<at::Tensor&(at::Tensor&, const at::Tensor&)>();
    at::Tensor& torch_result = op_func.call(torch_self, torch_other);

    // 4. 输出引用输入（零拷贝）
    // 注意：GE 要求输入输出名称必须相同，否则 MakeOutputRefInput 会失败
    ctx->MakeOutputRefInput(0, 0);

    return GRAPH_SUCCESS;
}
```

**原地操作的 GE 算子注册**：

```cpp
// 注册原地操作算子定义（输入输出名称必须相同）
REG_OP(AddCustom_)
    .INPUT(self, "T")
    .INPUT(other, "T")
    .OUTPUT(self, "T")  // 输出名称与第一个输入相同
    .DATATYPE(T, TensorType({DT_FLOAT, DT_DOUBLE, DT_FLOAT16, DT_BF16, DT_INT32, DT_INT64}))
    .OP_END_FACTORY_REG(AddCustom_);

// 注册形状推导
IMPL_OP(AddCustom_).InferShape(InferShapeForAddCustom_);

// 自动映射注册
REG_AUTO_MAPPING_OP(AddCustom_);
```

**重要说明**：
- **输入输出名称必须相同**：`MakeOutputRefInput` 会检查输入输出名称是否一致，不一致时会返回错误
- **零拷贝**：输出直接引用输入的内存，无需额外分配和拷贝
- **内存安全**：PyTorch 原地操作直接修改输入 tensor 的内存，GE 输出自动获得更新后的数据

### 3.4 model.json 中的节点信息示例

```json
{
  "nodes": [
    {
      "target": "tilelang_op::tilelang_add.default",
      "inputs": [
        {"as_tensor": "x"},
        {"as_tensor": "y"}
      ],
      "outputs": ["z"]
    },
    {
      "target": "tilelang_op::tilelang_add.out",
      "inputs": [
        {"as_tensor": "x"},
        {"as_tensor": "y"},
        {"as_tensor": "out"}
      ],
      "outputs": ["out"]
    }
  ]
}
```

### 3.5 基于 Schema 的 Codegen 方案

**方案概述**：

通过 PyTorch 的 `findSchemaOrThrow` 获取算子 handle，然后通过 handle 拿到 schema 信息，动态生成 fallback 调用代码。

**方案优势**：

1. **无需 epair 文件描述参数细节**：
   - 直接从 PyTorch Schema 获取参数信息
   - 自动处理固定参数、可选参数、动态参数

2. **自动处理参数类型**：
   - Schema 包含完整的参数类型信息
   - 自动区分 tensor 参数和标量参数

3. **简化 codegen**：
   - 只需生成通用的 fallback 调用模板
   - 不需要手动解析多种输入类型

4. **支持所有 PyTorch 参数类型**：
   - Tensor、Scalar、List、Dict 等
   - 自动处理类型转换

**方案可行性分析**：

```cpp
// 1. 通过 findSchemaOrThrow 获取 handle
auto handle = torch::Dispatcher::singleton()
    .findSchemaOrThrow("tilelang_op::tilelang_add", "");

// 2. 通过 handle 获取 schema 信息
const auto& schema = handle.schema();

// 3. 从 schema 获取参数信息
const auto& args = schema.arguments();
bool has_variadic = false;
size_t num_fixed_args = 0;

for (const auto& arg : args) {
    if (arg.is_variadic()) {
        // 发现动态输入
        has_variadic = true;
    } else {
        // 固定参数
        num_fixed_args++;
    }
}

// 4. 从 model.json 节点获取实际输入数量
size_t num_actual_inputs = node["inputs"].size();

// 5. 动态生成参数列表
std::vector<c10::IValue> ivalue_args;

// 处理固定参数
for (size_t i = 0; i < num_fixed_args; ++i) {
    const auto& arg = args[i];
    
    if (i < num_actual_inputs) {
        // 图上提供了该参数
        const auto& input_json = node["inputs"][i];
        if (input_json.contains("as_none")) {
            // 明确标记为 None（可选参数未提供）
            if (arg.has_default_value()) {
                ivalue_args.push_back(arg.default_value());
            } else {
                throw std::runtime_error("Missing required argument");
            }
        } else {
            // 提供了实际值
            ivalue_args.push_back(c10::IValue(ParseInput(input_json)));
        }
    } else if (arg.has_default_value()) {
        // 图上未提供，但有默认值
        ivalue_args.push_back(arg.default_value());
    } else {
        // 图上未提供，且无默认值 → 错误
        throw std::runtime_error("Missing required argument");
    }
}

// 处理动态输入（如果有）
if (has_variadic) {
    // 获取动态输入数量
    int num_dynamic_inputs = num_actual_inputs - num_fixed_args;
    
    // 处理动态输入
    for (int i = 0; i < num_dynamic_inputs; ++i) {
        const auto& input_json = node["inputs"][num_fixed_args + i];
        ivalue_args.push_back(c10::IValue(ParseInput(input_json)));
    }
}

// 6. 动态调用
auto result = handle.call(ivalue_args);
```

**对可选输入场景的支持**：

FX 图通过 `model.json` 中的 `inputs` 数组表达可选输入，有两种方式：

**方式 1：使用 `as_none` 占位符**（推荐）

```json
{
  "target": "my_op::custom_func",
  "inputs": [
    {"as_tensor": "x"},      // a（必需）
    {"as_none": ""},         // b（可选，未提供）
    {"as_tensor": "y"}       // c（必需）
  ],
  "outputs": ["z"]
}
```

**方式 2：省略尾部可选参数**

```json
{
  "target": "my_op::custom_func",
  "inputs": [
    {"as_tensor": "x"},      // a
    {"as_tensor": "y"}       // b
  ],
  "outputs": ["z"]
}
// 假设 Schema 是 func(a, b, c=None)，则 c 未提供
```

**判断逻辑**：

```cpp
// 方式 1：检查 as_none
for (size_t i = 0; i < num_schema_args; ++i) {
    const auto& input_json = node["inputs"][i];
    
    if (input_json.contains("as_none")) {
        // 未提供，使用默认值
        if (args[i].has_default_value()) {
            ivalue_args.push_back(args[i].default_value());
        } else {
            throw std::runtime_error("Missing required argument");
        }
    } else {
        // 提供了，解析实际值
        ivalue_args.push_back(ParseInput(input_json));
    }
}

// 方式 2：比较长度
for (size_t i = 0; i < num_schema_args; ++i) {
    if (i < num_actual_inputs) {
        // 提供了
        ivalue_args.push_back(ParseInput(node["inputs"][i]));
    } else if (args[i].has_default_value()) {
        // 未提供，使用默认值
        ivalue_args.push_back(args[i].default_value());
    }
}
```

**推荐使用方式 1**（`as_none`），因为可以明确区分"未提供"和"提供了 None 值"的情况。

**对动态输入场景的支持**：

1. **自动识别动态输入**：
   ```cpp
   if (arg.is_variadic()) {
       // 发现动态输入
       has_variadic = true;
   }
   ```

2. **动态处理动态参数**：
   ```cpp
   if (has_variadic) {
       // 获取动态输入数量
       int num_dynamic_inputs = ctx->GetInputNum() - num_fixed_args;
       
       // 处理动态输入
       for (int i = 0; i < num_dynamic_inputs; ++i) {
           const gert::Tensor* input = ctx->GetInputTensor(num_fixed_args + i);
           ivalue_args.push_back(c10::IValue(CreateNpuTensor(input)));
       }
   }
   ```

3. **自动适应不同输入数量**：
   - 根据 GE 输入数量动态处理
   - 不需要假设固定的参数数量

**对 codegen 的影响**：

1. **简化输入解析**：
   - 不需要解析 `as_tensor`、`as_scalar`、`as_int`、`as_none` 等多种输入类型
   - 只需从 Schema 获取参数信息

2. **简化 Execute 方法生成**：
   - 只需生成通用的 fallback 调用模板
   - 不需要手动处理多种输入类型

3. **降低复杂度**：
   - 代码生成逻辑更简单
   - 不需要处理多种边界情况

**说明**：基于 PyTorch Schema 的方案可以完美解决可选输入和动态输入场景，同时简化 codegen 的复杂度。

### 3.7 Fallback 实现细节

#### 3.7.1 Tensor 转换（GE → PyTorch）

**问题**：如何将 GE 的 `gert::Tensor` 转换为 PyTorch 的 `at::Tensor`？

**方案**：使用 `torch::from_blob`，无数据拷贝

```cpp
at::Tensor CreateNpuTensor(const gert::Tensor* ge_tensor) {
    // 1. 获取形状和类型
    std::vector<int64_t> sizes;
    for (size_t i = 0; i < ge_tensor->GetShape().GetShape().GetDimNum(); i++) {
        sizes.push_back(ge_tensor->GetShape().GetShape().GetDim(i));
    }
    at::ScalarType torch_dtype = MapGeDtypeToTorch(ge_tensor->GetDataType());

    // 2. 创建 NPU at::Tensor（无数据拷贝）
    return torch::from_blob(
        const_cast<void*>(ge_tensor->GetAddr()),  // GE tensor 的数据指针
        sizes,                                      // 形状
        torch_dtype                                 // 数据类型
    ).to(at::kPrivateUse1);                      // 转换为 NPU 设备
}
```

**优势**：
- **零拷贝**：直接使用 GE tensor 的数据指针，避免数据拷贝
- **设备一致性**：直接创建为 NPU 设备的 tensor，避免设备转换
- **生命周期管理**：`at::Tensor` 由 PyTorch 管理，GE tensor 的内存由 GE 管理

**生命周期管理**：
- GE tensor 的内存由 GE 框架管理，GE Execute 方法执行期间有效
- `at::Tensor` 是栈上对象，函数返回后自动销毁
- Dispatcher 调用期间，`at::Tensor` 保持有效
- 无需手动管理内存，避免内存泄漏

#### 3.7.2 Stream 配合（PyTorch Stream ↔ GE Stream）

**问题**：PyTorch 的 stream 和 GE 的 stream 如何配合？

**约束**：
- **不能选择异步执行**：PyTorch 算子必须在 GE Execute 方法中同步执行
- **外部同步**：由 GE 框架在 Execute 方法返回后统一同步 stream
- **已验证不可行**：PyTorch 算子异步执行、外部同步的方案已经实际验证过，不可行

**方案**：GE Execute 方法中获取 GE stream，PyTorch 算子使用 GE stream，同步执行

```cpp
graphStatus Execute(gert::EagerOpExecutionContext *ctx) {
    // 1. 获取 GE stream
    void* ge_stream = ctx->GetStream();

    // 2. 通过 Dispatcher 调用 PyTorch 算子（同步执行）
    auto result = handle.call(ivalue_args);

    // 3. 同步执行（确保 PyTorch 算子完成）
    aclrtSynchronizeStream(ge_stream);

    return GRAPH_SUCCESS;
}
```

**Stream 配合策略**：

| 策略 | 说明 | 可行性 |
|------|------|--------|
| PyTorch 使用 GE stream，同步执行 | PyTorch 算子在 GE Execute 中同步执行，然后同步 stream | ✅ 可行 |
| PyTorch 使用独立 stream，异步执行 | PyTorch 算子异步执行，外部同步 | ❌ 不可行（已验证） |

**推荐方案**：PyTorch 使用 GE stream，同步执行

**原因**：
1. **符合约束**：同步执行，外部同步
2. **简化同步**：PyTorch 算子和 GE 使用同一个 stream，GE 框架统一同步
3. **避免死锁**：避免多个 stream 之间的依赖问题
4. **已验证可行**：这个方案已经实际验证过

#### 3.7.3 PyTorch 版本兼容性

**问题**：不同 PyTorch 版本的 API 是否有兼容性影响？

**可能受影响的 API**：

| API 类别 | 示例 API | 兼容性风险 | 缓解方案 |
|---------|---------|-----------|---------|
| Dispatcher API | `findSchemaOrThrow`, `schema()`, `arguments()` | 中等 | 使用稳定 API，添加版本检查 |
| Tensor API | `torch::from_blob`, `.to(at::kPrivateUse1)` | 低 | 相对稳定 |
| Type API | `at::ScalarType`, `at::kFloat` | 低 | 枚举值稳定 |
| Schema API | `arg.is_variadic()`, `arg.has_default_value()` | 中等 | 添加版本检查 |
| c10::IValue | `c10::IValue(...)` | 低 | 基本类型稳定 |
| torch-npu API | `c10_npu::NPUStream` | 中等 | 不使用，避免依赖 |

**兼容性策略**：

1. **使用稳定 API**：
   - 优先使用 PyTorch 公开文档中明确标注为 stable 的 API
   - 避免使用 internal API

2. **添加版本检查**：
   ```cpp
   // 在 codegen 生成的代码中添加版本检查
   #if TORCH_VERSION >= 20000
       // 使用新版本 API
   #else
       // 使用旧版本 API
   #endif
   ```

3. **最小化依赖**：
   - 不使用 torch-npu API（避免版本依赖）
   - 只使用核心 PyTorch API（Dispatcher、Tensor、Type）

4. **版本测试**：
   - 在多个 PyTorch 版本上测试生成的代码
   - 确保兼容性

**当前设计评估**：

- **Dispatcher API**：PyTorch 2.0+ 引入，相对稳定
- `torch::from_blob`：长期稳定 API
- `at::kPrivateUse1`：torch-npu 引入的常量，相对稳定
- `c10::IValue`：核心类型，相对稳定

**结论**：当前设计使用的 API 相对稳定，兼容性风险较低。如果遇到兼容性问题，可以通过版本检查和条件编译解决。

---

## 5. 用户侧 PyTorch 算子实现

### 5.1 Execute 方法核心逻辑

```cpp
graphStatus Execute(gert::EagerOpExecutionContext *ctx) {
    // 1. 获取输入 tensor
    const gert::Tensor *input_x = ctx->GetInputTensor(0);
    const gert::Tensor *input_y = ctx->GetInputTensor(1);

    // 2. 获取形状和类型
    std::vector<int64_t> sizes;
    for (size_t i = 0; i < input_x->GetShape().GetShape().GetDimNum(); i++) {
        sizes.push_back(input_x->GetShape().GetShape().GetDim(i));
    }
    at::ScalarType torch_dtype = MapGeDtypeToTorch(input_x->GetDataType());

    // 3. 创建 NPU at::Tensor（无数据拷贝）
    at::Tensor torch_x = torch::from_blob(
        const_cast<void*>(input_x->GetAddr()), 
        sizes, 
        torch_dtype
    ).to(at::kPrivateUse1);
    at::Tensor torch_y = torch::from_blob(
        const_cast<void*>(input_y->GetAddr()), 
        sizes, 
        torch_dtype
    ).to(at::kPrivateUse1);

    // 4. 通过 Dispatcher 调用 PyTorch 算子
    static const auto op_func =
        torch::Dispatcher::singleton()
            .findSchemaOrThrow("tilelang_op::tilelang_add", "")
            .typed<at::Tensor(const at::Tensor&, const at::Tensor&)>();
    at::Tensor torch_z = op_func.call(torch_x, torch_y);

    // 5. 分配输出 tensor 并拷贝结果
    gert::Tensor *output_z = ctx->MallocOutputTensor(0, output_shape, format, data_type);
    aclrtMemcpyAsync(
        const_cast<void*>(output_z->GetAddr()), 
        tensor_bytes,
        torch_z.data_ptr(), 
        tensor_bytes,
        ACL_MEMCPY_DEVICE_TO_DEVICE, 
        stream
    );

    return GRAPH_SUCCESS;
}
```

### 5.2 算子注册

```cpp
// 注册算子定义
REG_OP(AddCustom)
    .INPUT(x, "T")
    .INPUT(y, "T")
    .OUTPUT(z, "T")
    .DATATYPE(T, TensorType({DT_FLOAT, DT_DOUBLE, DT_FLOAT16, DT_BF16, DT_INT32, DT_INT64}))
    .OP_END_FACTORY_REG(AddCustom);

// 注册形状推导
IMPL_OP(AddCustom).InferShape(InferShapeForAddCustom);

// 自动映射注册（参考 GE 源码）
REG_AUTO_MAPPING_OP(AddCustom);
```

---

## 6. 用户侧 PyTorch 算子实现

### 6.1 Dispatch Key 注册

```cpp
// 定义算子 schema
TORCH_LIBRARY(tilelang_op, m) {
    m.def("tilelang_add(Tensor x, Tensor y) -> Tensor");
}

// PrivateUse1 key：NPU 设备实现
TORCH_LIBRARY_IMPL(tilelang_op, PrivateUse1, m) {
    m.impl("tilelang_add", TORCH_FN(tilelang_op::tilelang_add_npu));
}

// Meta key：图模式形状推导
TORCH_LIBRARY_IMPL(tilelang_op, Meta, m) {
    m.impl("tilelang_add", [](const at::Tensor& x, const at::Tensor& y) -> at::Tensor {
        return at::empty_like(x);
    });
}
```

### 6.2 NPU 实现

```cpp
at::Tensor tilelang_add_npu(const at::Tensor& x, const at::Tensor& y) {
    // 使用 NPU API 实现（aclnn、TileLang 等）
    // 这里用户可以使用任何 NPU API
    
    // 示例：使用 aclnnAdd
    return add_aclnn_impl(x, y);
}
```

---

## 7. 工作流程

### 7.1 用户侧工作流程

```
1. 用户实现 PyTorch 自定义算子
   ├── 编写算子实现（使用 NPU API）
   ├── 注册 PrivateUse1 dispatch key
   └── 提供 Meta 实现

2. torchair 层导出 epair 文件
   └── model.epair（包含算子描述信息）

3. 运行 Codegen 工具（C++ 可执行文件）
   └── fallback_codegen --epair model.epair --output-dir ./output

4. 编译生成的代码
   cd output
   bash build.sh

5. 设置环境变量
   export ASCEND_CUSTOM_OPP_PATH=./output:$ASCEND_CUSTOM_OPP_PATH
```

### 7.2 运行时调用链

```
GE 图模式
  → GE 自定义算子 Execute
  → 创建 NPU at::Tensor（torch::from_blob）
  → PyTorch Dispatcher 调用
  → 用户算子 NPU 实现（aclnn、TileLang 等）
  → 结果写回 GE output tensor
```

---

## 8. torchair Converter 注册

### 8.1 Converter 注册

```python
import torchair
from torchair import register_fx_node_ge_converter
from torchair.ge import Tensor, TensorSpec

# 注册 torchair FX converter
@register_fx_node_ge_converter(torch.ops.tilelang_op.tilelang_add.default)
def convert_tilelang_op_tilelang_add(x: Tensor, y: Tensor, meta_outputs: TensorSpec = None):
    return torchair.ge.custom_op(
        "AddCustom",
        inputs={"x": x, "y": y},
        outputs=["z"],
    )
```

### 8.2 图模式调用

```python
import torch
import torchair

# 定义模型
class Model(torch.nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.ops.tilelang_op.tilelang_add(x, y)

# 编译模型
model = Model().npu()
config = torchair.CompilerConfig()
npu_backend = torchair.get_npu_backend(compiler_config=config)
compiled_model = torch.compile(model, backend=npu_backend, fullgraph=True)

# 执行推理
x = torch.rand([8, 2048]).npu()
y = torch.rand([8, 2048]).npu()
z = compiled_model(x, y)
```

---

## 9. 生成产物

### 9.1 文件结构

```
output/
├── custom_op.cpp          # GE 自定义算子实现
├── CMakeLists.txt        # 编译配置
├── build.sh              # 编译脚本
└── build/
    └── libcust_opapi.so  # 编译产物
```

### 9.2 环境变量设置

```bash
# 添加自定义算子库到 GE 搜索路径
export ASCEND_CUSTOM_OPP_PATH=./output:$ASCEND_CUSTOM_OPP_PATH
```

---

## 10. 优势与限制

### 10.1 优势

1. **降低适配复杂度**：用户只需提供 PyTorch 自定义算子，无需学习 GE API
2. **自动化生成**：通过 codegen 工具自动生成 GE 自定义算子代码
3. **设备一致性**：数据始终在 NPU 设备上执行，避免不必要的拷贝
4. **灵活扩展**：支持多种形状推导策略和自定义代码片段
5. **统一代码风格**：生成的代码遵循统一的规范，便于维护

### 10.2 限制

1. **依赖 PyTorch Dispatcher**：需要正确注册 PyTorch 算子
2. **Meta 实现必需**：图模式需要提供 Meta 实现
3. **性能开销**：通过 Dispatcher 调用有轻微的性能开销
4. **调试复杂度**：调用链较长，调试时需要跟踪多个层次

---

## 11. 参考资源

### 11.1 PyTorch 文档

- [PyTorch Dispatcher 机制](https://pytorch.org/docs/stable/notes/dispatcher.html)
- [PyTorch 自定义算子注册](https://pytorch.org/tutorials/advanced/cpp_extension.html)

### 11.2 GE 文档

- [GE 自定义算子开发](https://www.hiascend.com/document)
- [REG_AUTO_MAPPING_OP 宏](GE 源码)

### 11.3 本项目文档

- [整体架构](architecture.md)
- [GE API 使用指南](ge-api-guide.md)

---

## 12. Codegen 工具实现

### 12.1 技术选型

**使用 C++ 实现的原因**：

1. **依赖一致性**：Codegen 工具需要依赖 GE 头文件和 PyTorch 头文件，使用 C++ 实现可以避免跨语言调用的复杂性
2. **性能考虑**：C++ 实现性能更好，适合批量生成算子代码
3. **部署便利**：编译为可执行文件后，可以在任何有 C++ 环境的机器上运行，无需 Python 环境

### 12.2 依赖库

- **nlohmann/json**：JSON 解析和生成
- **GE 头文件**：`graph/custom_op.h`、`register/op_def_registry.h` 等
- **PyTorch 头文件**：`torch/torch.h`、`torch/extension.h` 等
- **标准库**：`<fstream>`、`<sstream>`、`<vector>` 等

### 12.3 编译配置

```cmake
cmake_minimum_required(VERSION 3.16)
project(fallback_codegen LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE TORCH_CMAKE_PREFIX_PATH
)
find_package(Torch REQUIRED HINTS ${TORCH_CMAKE_PREFIX_PATH})

find_package(nlohmann_json 3.2.0 REQUIRED)

add_executable(fallback_codegen
    src/main.cpp
    src/op_desc_validator.cpp
    src/cpp_code_generator.cpp
    src/shape_inference_generator.cpp
    src/cmake_generator.cpp
)

target_include_directories(fallback_codegen PRIVATE
    ${TORCH_INCLUDE_DIRS}
    ${CANN_INCLUDE_DIR}
    ${CANN_INCLUDE_DIR}/graph
    ${CANN_INCLUDE_DIR}/register
)

target_link_libraries(fallback_codegen PRIVATE
    ${TORCH_LIBRARIES}
    nlohmann_json::nlohmann_json
)
```

### 12.4 命令行接口

```cpp
int main(int argc, char** argv) {
    // 解析命令行参数
    std::string epair_path;
    std::string output_dir;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--epair" && i + 1 < argc) {
            epair_path = argv[++i];
        } else if (arg == "--output-dir" && i + 1 < argc) {
            output_dir = argv[++i];
        } else if (arg == "--help") {
            PrintHelp();
            return 0;
        }
    }

    // 验证参数
    if (epair_path.empty() || output_dir.empty()) {
        std::cerr << "Error: Missing required arguments\n";
        PrintHelp();
        return 1;
    }

    // 运行 codegen
    try {
        FallbackOpCodegen codegen(epair_path, output_dir);
        codegen.Generate();
        std::cout << "Successfully generated code to: " << output_dir << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
```

### 12.5 使用示例

```bash
# 编译 codegen 工具
cd tools/fallback_codegen
mkdir -p build && cd build
cmake .. && make -j

# 使用 codegen 工具生成算子代码
./fallback_codegen \
    --epair /path/to/model.epair \
    --output-dir /path/to/output

# 编译生成的算子代码
cd /path/to/output
bash build.sh

# 设置环境变量
export ASCEND_CUSTOM_OPP_PATH=/path/to/output:$ASCEND_CUSTOM_OPP_PATH
```

### 12.5 使用示例

```bash
# 编译 codegen 工具
cd tools/fallback_codegen
mkdir -p build && cd build
cmake .. && make -j

# 使用 codegen 工具生成算子代码
./fallback_codegen \
    --op-desc /path/to/op_desc.json \
    --output-dir /path/to/output

# 编译生成的算子代码
cd /path/to/output
bash build.sh

# 设置环境变量
export ASCEND_CUSTOM_OPP_PATH=/path/to/output:$ASCEND_CUSTOM_OPP_PATH
```

---

## 13. 未来扩展

### 13.1 自动生成 torchair Converter

除了生成 GE 自定义算子代码，还可以自动生成 torchair converter 注册代码。

### 13.2 批量 Codegen

支持一次性生成多个算子的代码：

```bash
./fallback_codegen \
    --op-desc-dir /path/to/op_descs \
    --output-dir /path/to/output
```

### 13.3 性能优化

- 优化 Dispatcher 调用开销
- 支持算子融合
- 优化内存管理

---

## 13. 总结

Fallback 特性通过自动生成 GE 自定义算子代码，实现了在 GE 图模式下 fallback 到 PyTorch 自定义算子的能力。该特性具有以下特点：

1. **降低适配复杂度**：用户只需提供 PyTorch 自定义算子
2. **自动化生成**：通过 codegen 工具从 epair 文件自动生成 GE 自定义算子代码
3. **信息自动提取**：从 torchair 导出的 epair 文件中提取算子描述信息
4. **透明 fallback**：通过 PyTorch Dispatcher 透明调用用户算子
5. **设备一致性**：数据始终在 NPU 设备上执行

该特性为用户提供了便捷的 GE 图模式适配方案，大幅降低了开发复杂度。
