# torch.compile + Inductor + Triton + TileLang 混合示例

这个目录包含两条可运行路径：

- 在线路径：直接运行 `torch.compile`，观察 Triton/TileLang 自定义算子如何入图
- 离线路径：导出 AOTI `.pt2` 包，并在 C++ 里加载执行

所有生成产物统一写到 `generated/`，不再散落在当前目录：

- 在线调试产物：`generated/torch_compile_debug/`
- AOTI 导出产物：`generated/hybrid_model_aoti.pt2`
- sibling TileLang runtime：`generated/hybrid_model_aoti.tilelang_add.so`
- TileLang metadata：`generated/hybrid_model_aoti.tilelang_add.json`
- C++ 构建目录：`generated/aoti_load_and_run_cpp/build/`

## 环境

建议使用 Python 3.11。

```bash
pip install -r requirements.txt
```

`requirements.txt` 记录的是我生成和验证这个示例时使用的版本组合，来自 `py311_pt29` 环境：

- `torch==2.8.0a0+gitba56102`
- `triton==3.4.0`
- `tilelang==0.1.8`
- `tvm_ffi==0.1.9`

如果你使用的是其他环境，只要版本兼容，也可以直接复用下面的在线和离线步骤。

## 目录说明

- `custom_kernels.py`：Triton 和 TileLang 自定义算子
- `compile_custom_triton.py`：在线运行入口
- `export_aoti_pt2.py`：AOTI 导出入口
- `aoti_load_and_run_cpp/demo_kernels_tilelang_stub.cpp`：C++ companion custom op
- `aoti_load_and_run_cpp/load_hybrid_aoti.cpp`：C++ AOTI loader
- `aoti_load_and_run_cpp/CMakeLists.txt`：C++ 构建脚本
- `generated/`：统一产物目录

## 在线路径

在线路径的目标是直接运行 `torch.compile`，观察混合模型被 Inductor 编译后的图和生成代码。

### 代码组成

当前在线模型由下面几个部分组成：

- 普通 ATen 片段：`sin`、`gelu`、`add`、`tanh`
- `torch.mm`
- Triton 自定义算子：`triton_add`
- TileLang 自定义算子：`tilelang_add`

其中：

- `triton_add` 定义在 `custom_kernels.py`
- `tilelang_add` 也是定义在 `custom_kernels.py`，并且会在 `torch.compile` 图里保留成 custom op

### 如何执行

```bash
python compile_custom_triton.py --bs 32 --dim 64
```

### 执行后看什么

先看终端输出：

- backend availability 是否正常
- eager 和 compiled 的数值误差是否很小
- 首次运行和二次运行是否都成功

再看编译产物：

- 目录：`generated/torch_compile_debug/`
- 重点文件：
  - `fx_graph_readable.py`
  - `output_code.py`

重点观察：

1. `tilelang_add` 应该仍然是 custom op，而不是被降成 `aten.add`
2. `triton_add` 应该仍然存在
3. `mm` 应该仍然是独立调用
4. 普通 pointwise/epilogue 片段可以继续被融合

典型观察点：

- `output_code.py` 里应能看到 `torch.ops.demo_kernels.tilelang_add.default(...)`
- `output_code.py` 里应能看到 `torch.ops.demo_kernels.triton_add.default(...)`
- `output_code.py` 里应能看到 `extern_kernels.mm`

## 离线路径

离线路径的目标是：

1. 用 `torch._inductor.aoti_compile_and_package` 导出 `.pt2`
2. 额外导出一个 sibling TileLang runtime `.so`
3. 编译 C++ loader
4. 在 C++ 里加载并执行这个混合模型

### 离线代码组成

离线相关文件：

- `export_aoti_pt2.py`
- `aoti_load_and_run_cpp/demo_kernels_tilelang_stub.cpp`
- `aoti_load_and_run_cpp/load_hybrid_aoti.cpp`
- `aoti_load_and_run_cpp/CMakeLists.txt`

当前离线实现里：

- Python 负责导出 `.pt2`
- Python 还会额外导出 `*.tilelang_add.so`
- C++ companion custom op 在 CUDA + float32 路径下，会真正调用这个 TileLang runtime

### 第一步：导出 AOTI 包

默认会写到 `generated/`：

```bash
python export_aoti_pt2.py --bs 32 --dim 64 --device cuda
```

如果你要显式指定，也可以这样：

```bash
python export_aoti_pt2.py --bs 32 --dim 64 --device cuda --package-path ./generated/hybrid_model_aoti.pt2
```

### 导出后看什么

终端输出里重点看：

- `.pt2` 是否导出成功
- TileLang runtime `.so` 是否导出成功
- `max|runtime-(x+y)|` 是否接近 `0`
- `max|eager-aoti|` 是否在 `1e-6` 量级

导出产物应包含：

- `generated/hybrid_model_aoti.pt2`
- `generated/hybrid_model_aoti.tilelang_add.so`
- `generated/hybrid_model_aoti.tilelang_add.json`

### 第二步：编译 C++ loader

```bash
cmake -S ./aoti_load_and_run_cpp -B ./generated/aoti_load_and_run_cpp/build -DCMAKE_PREFIX_PATH="$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent / \"share\" / \"cmake\")')"
cmake --build ./generated/aoti_load_and_run_cpp/build -j4
```

构建成功后应有：

- `generated/aoti_load_and_run_cpp/build/libdemo_kernels_tilelang_stub.so`
- `generated/aoti_load_and_run_cpp/build/load_hybrid_aoti`

### 第三步：执行 C++ 加载

```bash
LD_LIBRARY_PATH="$(python -c 'import pathlib, torch, tilelang, tvm_ffi; print(\":\".join([str(pathlib.Path(\"generated/aoti_load_and_run_cpp/build\").resolve()), str(pathlib.Path(torch.__file__).resolve().parent / \"lib\"), str(pathlib.Path(tilelang.__file__).resolve().parent / \"lib\"), str(pathlib.Path(tvm_ffi.__file__).resolve().parent / \"lib\")]))'):$LD_LIBRARY_PATH" \
./generated/aoti_load_and_run_cpp/build/load_hybrid_aoti \
./generated/hybrid_model_aoti.pt2 \
./generated/aoti_load_and_run_cpp/build/libdemo_kernels_tilelang_stub.so \
32 64 0
```

### C++ 执行后看什么

终端里重点看：

- 是否自动打印出 TileLang runtime 路径
- 是否成功返回 CUDA tensor

预期输出形态：

- `tilelang runtime: ".../generated/hybrid_model_aoti.tilelang_add.so"`
- `output sizes: [32, 64]`
- `output dtype: float`
- `output device: cuda:0`

## 常见注意事项

### 1. `generated/hybrid_model_aoti.pt2` 和 `generated/*.tilelang_add.so` 要一起保留

离线运行时，AOTI 包本身不包含 sibling TileLang runtime，所以这两个文件必须同时存在。

### 2. C++ 运行时要补齐 `LD_LIBRARY_PATH`

至少要包含：

- `generated/aoti_load_and_run_cpp/build`
- `torch/lib`
- `tilelang/lib`
- `tvm_ffi/lib`

### 3. 重点观察的是“在线入图”和“离线可加载”

在线重点：

- `tilelang_add` 是否仍是 custom op
- `triton_add` 是否仍是 custom op

离线重点：

- `.pt2` 是否能导出
- sibling TileLang runtime 是否能导出
- C++ 是否能成功加载并执行
