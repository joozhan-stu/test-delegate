# Agent Flow

## 1. 目的

这份文档只描述当前目录里最终可工作的实现：

- 在线 `torch.compile` 版本如何组成
- 离线 AOTI 版本如何组成
- 如何执行测试
- 执行后该观察哪些文件和输出

不包含需求演进、聊天背景和历史方案。

## 2. 环境

固定环境：

```bash
source /home/zhanjun/anaconda3/bin/activate py311_pt29
```

Python 执行时建议总是带：

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
```

原因：

- 避免本机自动设备 backend 干扰 `torch` 导入和运行

统一产物目录：

- [generated](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated)
- 在线 debug：`generated/torch_compile_debug/`
- AOTI 导出：`generated/hybrid_model_aoti.pt2`
- C++ build：`generated/aoti_load_and_run_cpp/build/`

## 3. 当前在线代码如何组成

在线路径使用下面两个文件：

- [custom_kernels.py](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/custom_kernels.py)
- [compile_custom_triton.py](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/compile_custom_triton.py)

### 3.1 自定义算子组成

[custom_kernels.py](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/custom_kernels.py) 里保留了两个自定义算子：

- `triton_add`
- `tilelang_add`

其中：

- `triton_add` 是 Triton custom op
- `tilelang_add` 是最小 TileLang custom op

`tilelang_add` 的最小交付件结构是：

- `@torch.library.custom_op`
- op body 里内联 `@T.prim_func`
- op body 里直接 `tilelang.compile(...)`
- `register_fake`

注意：

- 它没有 decomposition 到 `aten.add`
- 所以 `torch.compile` 后会保留成图内 custom op

### 3.2 在线模型组成

[compile_custom_triton.py](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/compile_custom_triton.py) 的当前前向是：

1. `sin`
2. `gelu`
3. `add(scale)`
4. `mm`
5. `triton_add`
6. `tilelang_add`
7. `tanh`
8. `+ 0.125 * y`

## 4. 在线测试怎么跑

执行：

```bash
source /home/zhanjun/anaconda3/bin/activate py311_pt29
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python /home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/compile_custom_triton.py --bs 32 --dim 64
```

### 4.1 命令输出里要看什么

主要看三类信息：

- backend availability 是否正常
- eager 和 compiled 的数值误差是否很小
- 第一次运行和第二次运行是否都成功

### 4.2 调试产物里要看什么

执行后会在 [generated/torch_compile_debug](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated/torch_compile_debug) 下生成一批编译产物。

重点看最近一次 run 目录里的：

- `fx_graph_readable.py`
- `output_code.py`

观察点：

1. `tilelang_add` 必须仍然是 custom op，而不是 `aten.add`
2. `triton_add` 必须仍然存在
3. `mm` 仍然应是独立 kernel 路径
4. 前后普通 ATen 片段可以继续被融合

## 5. 当前离线代码如何组成

离线路径额外使用这些文件：

- [export_aoti_pt2.py](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/export_aoti_pt2.py)
- [aoti_load_and_run_cpp/demo_kernels_tilelang_stub.cpp](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/aoti_load_and_run_cpp/demo_kernels_tilelang_stub.cpp)
- [aoti_load_and_run_cpp/load_hybrid_aoti.cpp](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/aoti_load_and_run_cpp/load_hybrid_aoti.cpp)
- [aoti_load_and_run_cpp/CMakeLists.txt](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/aoti_load_and_run_cpp/CMakeLists.txt)

### 5.1 Python 导出侧

[export_aoti_pt2.py](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/export_aoti_pt2.py) 做两件事：

1. 用 `torch._inductor.aoti_compile_and_package` 导出混合模型 `.pt2`
2. 额外导出一个 sibling TileLang runtime `.so`

当前导出产物固定在 `generated/` 这一组：

- [hybrid_model_aoti.pt2](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated/hybrid_model_aoti.pt2)
- [hybrid_model_aoti.tilelang_add.so](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated/hybrid_model_aoti.tilelang_add.so)
- [hybrid_model_aoti.tilelang_add.json](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated/hybrid_model_aoti.tilelang_add.json)

### 5.2 C++ companion custom op

[aoti_load_and_run_cpp/demo_kernels_tilelang_stub.cpp](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/aoti_load_and_run_cpp/demo_kernels_tilelang_stub.cpp) 现在实际逻辑是：

- CPU 或非 `float32`：fallback 到 `at::add`
- CUDA + `float32`：
  - lazy-load sibling TileLang runtime
  - 把 `at::Tensor` 转成 `DLTensor*`
  - 通过 `tvm_ffi` 调用 TileLang runtime 的 `main`

### 5.3 C++ loader

[aoti_load_and_run_cpp/load_hybrid_aoti.cpp](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/aoti_load_and_run_cpp/load_hybrid_aoti.cpp) 会自动：

1. 根据 `.pt2` 推导 sibling `*.tilelang_add.so`
2. 自动设置 `DEMO_KERNELS_TILELANG_RUNTIME_SO`
3. `dlopen` companion custom-op 库
4. 加载并执行 `.pt2`

### 5.4 CMake

[aoti_load_and_run_cpp/CMakeLists.txt](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/aoti_load_and_run_cpp/CMakeLists.txt) 负责：

- 自动解析 `tilelang` 和 `tvm_ffi` 的 include/lib 路径
- 构建 companion op so
- 构建 C++ loader

## 6. 离线测试怎么跑

### 6.1 导出 `.pt2` 和 sibling TileLang runtime

```bash
source /home/zhanjun/anaconda3/bin/activate py311_pt29
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python /home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/export_aoti_pt2.py --bs 32 --dim 64 --device cuda
```

如果想显式指定路径：

```bash
source /home/zhanjun/anaconda3/bin/activate py311_pt29
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python /home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/export_aoti_pt2.py --bs 32 --dim 64 --device cuda --package-path /home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated/hybrid_model_aoti.pt2
```

### 6.2 Python 导出输出里要看什么

主要看：

- `.pt2` 是否写出成功
- `generated/hybrid_model_aoti.tilelang_add.so` 是否写出成功
- `max|runtime-(x+y)|` 是否接近 `0`
- `max|eager-aoti|` 是否在 `1e-6` 量级

### 6.3 编译 C++

```bash
source /home/zhanjun/anaconda3/bin/activate py311_pt29
cmake -S /home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/aoti_load_and_run_cpp -B /home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated/aoti_load_and_run_cpp/build -DCMAKE_PREFIX_PATH=/home/zhanjun/anaconda3/envs/py311_pt29/lib/python3.11/site-packages/torch/share/cmake
cmake --build /home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated/aoti_load_and_run_cpp/build -j4
```

构建产物应包含：

- [libdemo_kernels_tilelang_stub.so](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated/aoti_load_and_run_cpp/build/libdemo_kernels_tilelang_stub.so)
- [load_hybrid_aoti](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated/aoti_load_and_run_cpp/build/load_hybrid_aoti)

### 6.4 C++ 加载 `.pt2`

```bash
source /home/zhanjun/anaconda3/bin/activate py311_pt29
LD_LIBRARY_PATH=/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated/aoti_load_and_run_cpp/build:/home/zhanjun/anaconda3/envs/py311_pt29/lib/python3.11/site-packages/torch/lib:/home/zhanjun/anaconda3/envs/py311_pt29/lib/python3.11/site-packages/tilelang/lib:/home/zhanjun/anaconda3/envs/py311_pt29/lib/python3.11/site-packages/tvm_ffi/lib:$LD_LIBRARY_PATH \
/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated/aoti_load_and_run_cpp/build/load_hybrid_aoti \
/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated/hybrid_model_aoti.pt2 \
/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated/aoti_load_and_run_cpp/build/libdemo_kernels_tilelang_stub.so \
32 64 0
```

### 6.5 C++ 输出里要看什么

主要看：

- loader 是否打印自动推导出来的 TileLang runtime 路径
- 模型是否成功返回一个 CUDA tensor

预期输出形态：

- `tilelang runtime: ".../generated/hybrid_model_aoti.tilelang_add.so"`
- `output sizes: [32, 64]`
- `output dtype: float`
- `output device: cuda:0`

## 7. 需要观察的关键文件

在线侧重点观察：

- [custom_kernels.py](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/custom_kernels.py)
- [compile_custom_triton.py](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/compile_custom_triton.py)
- 最近一次 [generated/torch_compile_debug](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated/torch_compile_debug) 目录下的 `fx_graph_readable.py`
- 最近一次 [generated/torch_compile_debug](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated/torch_compile_debug) 目录下的 `output_code.py`

离线侧重点观察：

- [export_aoti_pt2.py](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/export_aoti_pt2.py)
- [hybrid_model_aoti.pt2](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated/hybrid_model_aoti.pt2)
- [hybrid_model_aoti.tilelang_add.so](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated/hybrid_model_aoti.tilelang_add.so)
- [hybrid_model_aoti.tilelang_add.json](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/generated/hybrid_model_aoti.tilelang_add.json)
- [aoti_load_and_run_cpp/demo_kernels_tilelang_stub.cpp](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/aoti_load_and_run_cpp/demo_kernels_tilelang_stub.cpp)
- [aoti_load_and_run_cpp/load_hybrid_aoti.cpp](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/aoti_load_and_run_cpp/load_hybrid_aoti.cpp)
- [aoti_load_and_run_cpp/CMakeLists.txt](/home/zhanjun/File/TorchDelegate/torch-delegate/examples/torch_compile_hybrid_model/aoti_load_and_run_cpp/CMakeLists.txt)

## 8. 当前实现的关键观察点

### 8.1 在线观察点

需要确认：

1. `tilelang_add` 仍然是 custom op
2. `triton_add` 仍然是 custom op
3. `mm` 仍然是独立调用
4. 普通 ATen 片段仍可被融合

### 8.2 离线观察点

需要确认：

1. `.pt2` 导出成功
2. sibling TileLang runtime `.so` 导出成功
3. Python 侧 AOTI 校验成功
4. C++ companion so 编译成功
5. C++ loader 成功运行 `.pt2`
6. C++ 侧使用的不是单纯 Python 路径，而是 companion op + TileLang runtime

## 9. 已知稳定性注意事项

只保留最终执行层面必须知道的几点：

1. Python 执行时尽量始终带 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`
2. `generated/hybrid_model_aoti.pt2` 和 `generated/hybrid_model_aoti.tilelang_add.so` 必须一起保留
3. C++ 运行时 `LD_LIBRARY_PATH` 里必须包含：
   - `generated/aoti_load_and_run_cpp/build`
   - `torch/lib`
   - `tilelang/lib`
   - `tvm_ffi/lib`
4. TileLang runtime 的可调用入口是 `main`
5. 导出 sibling TileLang runtime 时已经在脚本里临时禁用了 TileLang cache，避免重复导出失败
