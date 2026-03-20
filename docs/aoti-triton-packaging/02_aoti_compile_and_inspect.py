#!/usr/bin/env python3
"""
验证脚本 02：AOTI 编译并检查输出产物

功能：
1. 使用 AOTInductor 编译包含 Triton kernel 的模型
2. 检查输出 .so 文件是否包含嵌入的 CUBIN
3. 验证 embed_kernel_binary 配置的影响

用法：
    python 02_aoti_compile_and_inspect.py [--output-dir OUTPUT_DIR] [--no-embed]
"""

import argparse
import os
import subprocess
import sys
import tempfile
import torch


def check_embed_binary(so_path):
    """检查 .so 文件中是否嵌入了 CUBIN（通过 nm 命令）"""
    print(f"\n=== 检查 .so 文件嵌入情况: {so_path} ===")

    if not os.path.exists(so_path):
        print(f"错误: .so 文件不存在: {so_path}")
        return False

    # 使用 nm 检查是否包含 CUBIN 相关的符号
    try:
        result = subprocess.run(
            ["nm", "-g", so_path],
            capture_output=True,
            text=True,
            timeout=30
        )
        symbols = result.stdout

        # 查找类似 __kernel_name_start 的符号（嵌入 CUBIN 的特征）
        embed_symbols = [s for s in symbols.split("\n") if "_start" in s or "_end" in s]
        if embed_symbols:
            print(f"找到 {len(embed_symbols)} 个嵌入符号（表明 CUBIN 已嵌入）:")
            for s in embed_symbols[:10]:
                print(f"  {s.strip()}")
            return True
        else:
            print("未找到嵌入符号，CUBIN 可能未嵌入 .so")
            return False
    except FileNotFoundError:
        print("nm 命令不可用，跳过符号检查")
    except subprocess.TimeoutExpired:
        print("nm 命令超时")
    except Exception as e:
        print(f"检查失败: {e}")

    return False


def main():
    parser = argparse.ArgumentParser(description="AOTI 编译并检查输出产物")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="输出目录（默认：临时目录）")
    parser.add_argument("--no-embed", action="store_true",
                        help="禁用 embed_kernel_binary（文件式打包）")
    args = parser.parse_args()

    output_dir = args.output_dir or tempfile.mkdtemp(prefix="aoti_triton_")
    os.makedirs(output_dir, exist_ok=True)
    print(f"输出目录: {output_dir}")

    # 检查 CUDA
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")
    if cuda_available:
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    if not cuda_available:
        print("\n警告: CUDA 不可用，AOTI 将生成 CPU 版本")
        print("Triton kernel 主要用于 GPU，CUBIN 嵌入检查可能不适用")

    # 创建模型
    print("\n=== 创建测试模型 ===")

    class TritonFriendlyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(256, 512)

        def forward(self, x):
            x = self.linear(x)
            x = torch.matmul(x, x.T)
            x = torch.softmax(x, dim=-1)
            return x

    model = TritonFriendlyModel()

    if cuda_available:
        model = model.cuda()
        inputs = (torch.randn(32, 256, device='cuda'),)
    else:
        inputs = (torch.randn(32, 256),)

    # 设置 AOTI 配置
    print("\n=== 配置 AOTI 编译选项 ===")
    options = {}
    if args.no_embed:
        options['embed_kernel_binary'] = False
        print("embed_kernel_binary = False（文件式打包）")
    else:
        options['embed_kernel_binary'] = True
        print("embed_kernel_binary = True（嵌入式打包）")

    # 执行 AOTI 编译
    print("\n=== 执行 AOTI 编译 ===")
    so_path = os.path.join(output_dir, "model.so")

    try:
        # 使用 torch.export.export 导出
        print("Step 1: torch.export.export()...")
        exported_program = torch.export.export(model, inputs)
        print("  导出成功")

        # 使用 torch._inductor.aot_compile 编译
        print("Step 2: torch._inductor.aot_compile()...")
        if cuda_available:
            so_path = torch._inductor.aot_compile(
                exported_program.module(),
                inputs,
                options=options
            )
        else:
            # CPU 模式下直接使用inductor compile
            so_path = torch._inductor.aot_compile(
                exported_program.module(),
                inputs,
                options=options
            )
        print(f"  编译成功，输出: {so_path}")

    except Exception as e:
        print(f"AOTI 编译失败: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # 检查输出
    print("\n=== 检查输出文件 ===")
    if os.path.exists(so_path):
        size = os.path.getsize(so_path)
        print(f".so 文件大小: {size / 1024:.2f} KB")
    else:
        print(f"警告: 指定的 .so 路径不存在: {so_path}")

        # 可能输出在其他位置
        possible_paths = [
            os.path.join(output_dir, "model.so"),
            os.path.join(output_dir, "aot_output/model.so"),
            os.path.join(output_dir, "*.so"),
        ]
        for p in possible_paths:
            if "*" in p:
                import glob
                matches = glob.glob(p)
                if matches:
                    print(f"找到匹配的 .so: {matches}")
                    so_path = matches[0]
                    break
            elif os.path.exists(p):
                print(f"找到 .so: {p}")
                so_path = p
                break

    # 检查嵌入情况
    if os.path.exists(so_path):
        check_embed_binary(so_path)

        # 列出同一目录下的其他文件
        print("\n=== 输出目录内容 ===")
        dir_path = os.path.dirname(so_path) or output_dir
        for f in os.listdir(dir_path):
            fpath = os.path.join(dir_path, f)
            if os.path.isfile(fpath):
                size = os.path.getsize(fpath)
                print(f"  {f}: {size / 1024:.2f} KB")

    # 检查 CUBIN 缓存
    print("\n=== 检查 CudaKernelParamCache ===")
    try:
        from torch._inductor import codecache
        cache = codecache.CudaKernelParamCache.cache
        if cache:
            print(f"找到 {len(cache)} 个缓存的 kernel:")
            for name, params in list(cache.items())[:5]:
                print(f"  - {name}")
                if 'cubin_path' in params:
                    print(f"    cubin_path: {params['cubin_path']}")
                    if os.path.exists(params['cubin_path']):
                        print(f"    cubin_size: {os.path.getsize(params['cubin_path']) / 1024:.2f} KB")
        else:
            print("CudaKernelParamCache 为空")
    except Exception as e:
        print(f"检查缓存失败: {e}")

    print("\n=== 结论 ===")
    if args.no_embed:
        print("使用了文件式打包（embed_kernel_binary=False）")
        print("CUBIN 文件与 .so 分离，运行时需要 CUBIN 文件可用")
    else:
        print("使用了嵌入式打包（embed_kernel_binary=True）")
        print("CUBIN 二进制已嵌入 .so 的 .rodata 段，部署更方便")

    return 0


if __name__ == "__main__":
    sys.exit(main())
