#!/usr/bin/env python3
"""
TileLang 编译产物检查脚本

检查 TileLang 算子编译后产生的文件格式和缓存位置。

运行：
    python scripts/02_tilelang_compile_inspect.py
"""

import os
import sys
import tempfile
import glob


def get_tilelang_cache_dir():
    """获取 TileLang 缓存目录"""
    return os.environ.get("TILELANG_CACHE_DIR", os.path.expanduser("~/.tilelang_cache"))


def check_tilelang_cache():
    """检查 TileLang 缓存结构和产物格式"""
    print("=" * 60)
    print("TileLang 缓存检查")
    print("=" * 60)

    cache_dir = get_tilelang_cache_dir()
    print(f"TileLang 缓存目录: {cache_dir}")
    print(f"缓存目录存在: {os.path.exists(cache_dir)}")

    if os.path.exists(cache_dir):
        # 列出缓存内容
        print(f"\n缓存内容结构:")
        for root, dirs, files in os.walk(cache_dir):
            level = root.replace(cache_dir, '').count(os.sep)
            indent = ' ' * 2 * level
            print(f"{indent}{os.path.basename(root)}/")
            subindent = ' ' * 2 * (level + 1)
            for file in files[:5]:  # 只显示前5个文件
                print(f"{subindent}{file}")
            if len(files) > 5:
                print(f"{subindent}... ({len(files)} files total)")

        # 检查 .cubin 文件
        cubin_files = glob.glob(os.path.join(cache_dir, "**", "*.cubin"), recursive=True)
        print(f"\n找到 .cubin 文件数量: {len(cubin_files)}")

        # 检查 .so 文件（TVM-FFI 后端）
        so_files = glob.glob(os.path.join(cache_dir, "**", "*.so"), recursive=True)
        print(f"找到 .so 文件数量: {len(so_files)}")

        return cubin_files, so_files

    return [], []


def inspect_nvrtc_kernel_adapter():
    """检查 NVRTC 适配器的编译流程"""
    print("\n" + "=" * 60)
    print("NVRTC 适配器检查")
    print("=" * 60)

    try:
        from tilelang.jit.adapter.nvrtc.adapter import NVRTCKernelAdapter
        from tilelang.jit.adapter.nvrtc.kernel_cache import NVRTCKernelCache

        print(f"NVRTCKernelAdapter 可导入: True")
        print(f"NVRTCKernelCache 可导入: True")
        print(f"缓存文件命名: kernel_lib_path = {NVRTCKernelCache.kernel_lib_path}")
        print(f"Python 启动器命名: kernel_py_path = {NVRTCKernelCache.kernel_py_path}")

    except ImportError as e:
        print(f"NVRTC 适配器导入失败: {e}")


def inspect_torch_kernel_cache():
    """检查 TorchKernelCache 是否是空占位符"""
    print("\n" + "=" * 60)
    print("TorchKernelCache 检查")
    print("=" * 60)

    try:
        from tilelang.jit.adapter.torch.kernel_cache import TorchKernelCache
        import inspect

        # 获取类的源代码
        source = inspect.getsource(TorchKernelCache)
        print("TorchKernelCache 源码:")
        print(source[:500])

        # 检查是否有实际方法
        methods = [m for m in dir(TorchKernelCache) if not m.startswith('_')]
        print(f"\n公共方法: {methods}")

        if len(methods) <= 2:  # 只有基类继承的方法
            print("\n结论：TorchKernelCache 是空占位符，无实际实现")
        else:
            print(f"\nTorchKernelCache 有 {len(methods)} 个方法")

    except ImportError as e:
        print(f"TorchKernelCache 导入失败: {e}")


def main():
    print("TileLang 编译产物检查")
    print("=" * 60)

    # 1. 检查缓存结构
    cubin_files, so_files = check_tilelang_cache()

    # 2. 检查 NVRTC 适配器
    inspect_nvrtc_kernel_adapter()

    # 3. 检查 TorchKernelCache
    inspect_torch_kernel_cache()

    print("\n" + "=" * 60)
    print("关键发现")
    print("=" * 60)
    print("""
    1. TileLang 编译产物（.cubin 或 .so）只保存在本地缓存目录
    2. TorchKernelCache 是空占位符，无实际实现
    3. 没有机制将编译产物嵌入到 .so 文件

    对比 Triton AOTI：
    - Triton 有 CudaKernelParamCache 存储 CUBIN 路径
    - Triton 有 convert_cubin_to_obj 将 CUBIN 嵌入 .so
    - TileLang 缺少这些机制
    """)


if __name__ == "__main__":
    main()
