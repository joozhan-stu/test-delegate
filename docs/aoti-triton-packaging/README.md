# AOTI Triton 打包验证脚本

本目录包含用于验证 AOTInductor Triton Kernel 打包机制的脚本。

## 脚本说明

| 脚本 | 功能 | 依赖 |
|------|------|------|
| `01_triton_kernel_inspect.py` | 检查模型是否使用 Triton kernel，并查看缓存 | torch, CUDA |
| `02_aoti_compile_and_inspect.py` | 执行 AOTI 编译，检查输出产物和 CUBIN 嵌入情况 | torch, CUDA |
| `03_cubin_embed_verify.py` | 深入分析 .so 文件，验证 CUBIN 是否嵌入 | nm, objdump, readelf, strings |
| `04_fx_graph_triton_analysis.py` | 分析 Triton 算子在 FX graph 中的表现形式和 symbolic shape 推导 | torch, triton |

## 快速开始

### 环境要求

- Python 3.10+
- PyTorch 2.0+ (with torch.compile support)
- CUDA 11.8+ / ROCm 5.4+ (for GPU 支持)
- Linux 工具: nm, objdump, readelf, strings (部分脚本可选)

### 运行验证

**1. 检查模型是否使用 Triton kernel**

```bash
# 激活包含 PyTorch 的 conda 环境
conda activate pt2.10

# 运行脚本
python 01_triton_kernel_inspect.py
```

**2. AOTI 编译并检查产物**

```bash
# 嵌入式打包（默认）
python 02_aoti_compile_and_inspect.py --output-dir /tmp/aoti_test

# 文件式打包（不嵌入 CUBIN）
python 02_aoti_compile_and_inspect.py --output-dir /tmp/aoti_test --no-embed
```

**3. 验证 .so 中的 CUBIN 嵌入**

```bash
# 分析编译输出的 .so 文件
python 03_cubin_embed_verify.py /tmp/aoti_test/model.so
```

## 预期结果

### 嵌入式打包（embed_kernel_binary=True）

当使用默认的嵌入式打包时：

1. `02_aoti_compile_and_inspect.py` 会生成一个包含所有 CUBIN 的 .so 文件
2. `03_cubin_embed_verify.py` 应该检测到：
   - `__kernel_name_start/end/size` 符号（nm）
   - 非空的 .rodata 段（objdump）
   - Triton 相关字符串

### 文件式打包（embed_kernel_binary=False）

当使用 `--no-embed` 选项时：

1. 会在输出目录生成独立的 .cubin 文件
2. `03_cubin_embed_verify.py` 不会检测到嵌入符号
3. 运行时需要 CUBIN 文件与 .so 在同一目录或可访问路径

## 关键发现

根据 PyTorch 2.10 源码分析：

1. **Triton kernel 通过两趟编译完成**：
   - 第一趟：运行 Python 版本完成 autotune，缓存 CUBIN
   - 第二趟：生成引用 CUBIN 的 C++ 代码

2. **CUBIN 嵌入使用 objcopy 机制**：
   ```bash
   ld -r -b binary -o kernel.cubin.o kernel.cubin
   objcopy --rename-section .data=.rodata ... kernel.cubin.o
   objcopy --redefine-sym ... __kernel_name_start ... kernel.cubin.o
   ```

3. **嵌入式打包是 AOTI standalone 的默认行为**，通过 `config.aot_inductor.embed_kernel_binary` 控制。

## 故障排查

**Q: 脚本报错 "CUDA not available"**
A: 确保在有 CUDA 的机器上运行，或使用 `--no-cuda` 选项（但某些检查将不可用）

**Q: nm/objdump 命令不可用**
A: 在 Ubuntu/Debian 上安装: `sudo apt install binutils`
   在 CentOS/RHEL 上: `sudo yum install binutils`

**Q: AOTI 编译失败**
A: 确保 PyTorch 是从源码编译或安装了 CUDA 版本（而非 CPU 版本）
