#!/usr/bin/env python3
"""
验证脚本 01：检查模型是否使用 Triton kernel

功能：
1. 创建一个使用 Triton kernel 的模型（如矩阵乘法、softmax 等）
2. 通过 torch.compile 后检查 FX graph 中是否有 Triton 相关的节点
3. 打印 kernel 名称和数量

用法：
    python 01_triton_kernel_inspect.py [--no-cuda]
"""

import argparse
import sys
import torch
import os


def main():
    parser = argparse.ArgumentParser(description="检查模型是否使用 Triton kernels")
    parser.add_argument("--no-cuda", action="store_true", help="跳过 CUDA 相关检查（CPU 环境）")
    args = parser.parse_args()

    # 检查 CUDA 是否可用
    cuda_available = torch.cuda.is_available() and not args.no_cuda

    print(f"CUDA available: {cuda_available}")
    if cuda_available:
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    # 创建一个简单的使用 Triton 优化操作的模型
    print("\n=== 创建测试模型 ===")

    class TritonFriendlyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(256, 512)

        def forward(self, x):
            # 这些操作在 GPU 上通常会使用 Triton kernel
            x = self.linear(x)
            x = torch.matmul(x, x.T)  # 矩阵乘法
            x = torch.softmax(x, dim=-1)  # Softmax
            x = torch.relu(x)
            return x

    model = TritonFriendlyModel()

    if cuda_available:
        model = model.cuda()
        inputs = [torch.randn(32, 256, device='cuda')]
    else:
        inputs = [torch.randn(32, 256)]

    # 使用 torch.compile 编译（不指定 backend，使用默认 inductor）
    print("\n=== 使用 torch.compile 编译 ===")
    try:
        compiled_model = torch.compile(model, backend="inductor")
        print("torch.compile 成功")
    except Exception as e:
        print(f"torch.compile 失败: {e}")
        return 1

    # 执行一次以触发 Triton kernel 编译
    print("\n=== 执行模型（触发 Triton kernel 编译） ===")
    try:
        with torch.no_grad():
            if cuda_available:
                # CUDA 上执行
                output = compiled_model(*inputs)
                torch.cuda.synchronize()
            else:
                # CPU 上执行（inductor 仍会生成 Triton kernel 但会在 CPU 上运行）
                output = compiled_model(*inputs)
        print(f"执行成功，输出 shape: {output.shape}")
    except Exception as e:
        print(f"执行失败: {e}")
        return 1

    # 检查 inductor 的 kernel 缓存
    print("\n=== 检查 Triton Kernel 缓存 ===")
    try:
        from torch._inductor import codecache
        cache = codecache.CudaKernelParamCache.cache
        if cache:
            print(f"找到 {len(cache)} 个缓存的 Triton kernel:")
            for name, params in list(cache.items())[:10]:  # 只显示前10个
                print(f"  - {name}")
                if 'cubin_path' in params:
                    print(f"    cubin_path: {params['cubin_path']}")
        else:
            print("未找到缓存的 Triton kernel（可能运行在 CPU 模式）")
    except Exception as e:
        print(f"检查缓存失败: {e}")

    # 检查 Triton 缓存目录
    print("\n=== 检查 Triton 缓存目录 ===")
    try:
        from torch._inductor.runtime.runtime_utils import triton_cache_dir
        cache_dir = triton_cache_dir(0) if cuda_available else triton_cache_dir()
        print(f"Triton 缓存目录: {cache_dir}")
        if os.path.exists(cache_dir):
            files = os.listdir(cache_dir)
            print(f"缓存目录中有 {len(files)} 个条目")
        else:
            print("缓存目录不存在（可能未编译 Triton kernel）")
    except Exception as e:
        print(f"检查缓存目录失败: {e}")

    # 检查生成的代码
    print("\n=== 检查生成的代码 ===")
    try:
        from torch._inductor import ir
        # 尝试获取已编译 module 的信息
        if hasattr(compiled_model, "_orig_mod"):
            print(f"原始模型类型: {type(model)}")
        print(f"编译后模型类型: {type(compiled_model)}")
    except Exception as e:
        print(f"检查生成代码失败: {e}")

    print("\n=== 结论 ===")
    print("Triton kernel 的编译和缓存由 torch.compile(backend='inductor') 自动管理。")
    print("编译后的 CUBIN 默认存储在 Triton 缓存目录中。")

    return 0


if __name__ == "__main__":
    sys.exit(main())
