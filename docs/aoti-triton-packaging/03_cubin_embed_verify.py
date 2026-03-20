#!/usr/bin/env python3
"""
验证脚本 03：CUBIN 嵌入验证工具

功能：
1. 分析 .so 文件中的 CUBIN 嵌入情况
2. 使用 objdump/readelf 检查 .rodata 段
3. 验证 Triton kernel 符号的存在

用法：
    python 03_cubin_embed_verify.py <path_to_so_file>
"""

import argparse
import os
import re
import subprocess
import sys


def check_with_nm(so_path):
    """使用 nm 检查嵌入符号"""
    print("\n--- nm 符号检查 ---")
    try:
        result = subprocess.run(
            ["nm", "-g", "--defined-only", so_path],
            capture_output=True,
            text=True,
            timeout=30
        )
        symbols = result.stdout

        # 查找嵌入的 CUBIN 符号
        embed_pattern = re.compile(r'^[0-9a-f]+ T (__[a-zA-Z0-9_]+_(start|end|size))')
        matches = []
        for line in symbols.split("\n"):
            if embed_pattern.search(line):
                matches.append(line.strip())

        if matches:
            print(f"找到 {len(matches)} 个嵌入内核符号:")
            for m in matches[:20]:
                print(f"  {m}")
            return True
        else:
            print("未找到嵌入内核符号")
            return False
    except FileNotFoundError:
        print("nm 不可用")
        return False
    except Exception as e:
        print(f"nm 检查失败: {e}")
        return False


def check_with_objdump(so_path):
    """使用 objdump 检查段信息"""
    print("\n--- objdump 段检查 ---")
    try:
        result = subprocess.run(
            ["objdump", "-h", so_path],
            capture_output=True,
            text=True,
            timeout=30
        )
        output = result.stdout

        # 查找 .rodata 段
        rodata_info = None
        for line in output.split("\n"):
            if ".rodata" in line:
                rodata_info = line
                break

        if rodata_info:
            print(f"找到 .rodata 段: {rodata_info.strip()}")
            # 提取大小
            parts = rodata_info.split()
            if len(parts) >= 3:
                size = int(parts[2], 16)
                if size > 0:
                    print(f"  .rodata 段大小: {size / 1024:.2f} KB")
                    return True
        else:
            print("未找到 .rodata 段")
            return False
    except FileNotFoundError:
        print("objdump 不可用")
        return False
    except Exception as e:
        print(f"objdump 检查失败: {e}")
        return False


def check_with_readelf(so_path):
    """使用 readelf 检查符号表"""
    print("\n--- readelf 符号表检查 ---")
    try:
        result = subprocess.run(
            ["readelf", "-s", so_path],
            capture_output=True,
            text=True,
            timeout=30
        )
        output = result.stdout

        # 查找内核相关符号
        kernel_symbols = []
        for line in output.split("\n"):
            if "Func" in line or "Object" in line:
                # 查找 __ 开头和 _start/_end/_size 结尾的符号
                parts = line.split()
                if len(parts) >= 8:
                    sym_name = parts[-1]
                    if sym_name.startswith("__") and any(
                        sym_name.endswith(suffix) for suffix in ["_start", "_end", "_size"]
                    ):
                        kernel_symbols.append(sym_name)

        if kernel_symbols:
            print(f"找到 {len(kernel_symbols)} 个内核符号:")
            for s in kernel_symbols[:20]:
                print(f"  {s}")
            return True
        else:
            print("未找到内核符号")
            return False
    except FileNotFoundError:
        print("readelf 不可用")
        return False
    except Exception as e:
        print(f"readelf 检查失败: {e}")
        return False


def check_strings(so_path):
    """使用 strings 检查嵌入的常量字符串"""
    print("\n--- strings 常量字符串检查 ---")
    try:
        result = subprocess.run(
            ["strings", so_path],
            capture_output=True,
            text=True,
            timeout=30
        )
        output = result.stdout

        # 查找 Triton/kernel 相关的字符串
        keywords = ["triton", "kernel", "cubin", "gpu", "cuda"]
        found = []
        for line in output.split("\n"):
            lower_line = line.lower()
            if any(kw in lower_line for kw in keywords) and len(line) > 5:
                found.append(line)

        if found:
            print(f"找到 {len(found)} 个相关字符串:")
            for s in found[:10]:
                print(f"  {s}")
            return True
        else:
            print("未找到相关字符串")
            return False
    except FileNotFoundError:
        print("strings 不可用")
        return False
    except Exception as e:
        print(f"strings 检查失败: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="验证 .so 文件中的 CUBIN 嵌入")
    parser.add_argument("so_file", type=str, help=".so 文件路径")
    args = parser.parse_args()

    so_path = args.so_file

    if not os.path.exists(so_path):
        print(f"错误: 文件不存在: {so_path}")
        return 1

    print(f"=== 分析 .so 文件: {so_path} ===")
    print(f"文件大小: {os.path.getsize(so_path) / 1024:.2f} KB")

    results = []

    # 执行各种检查
    results.append(("nm", check_with_nm(so_path)))
    results.append(("objdump", check_with_objdump(so_path)))
    results.append(("readelf", check_with_readelf(so_path)))
    results.append(("strings", check_strings(so_path)))

    # 总结
    print("\n" + "=" * 50)
    print("=== 检查结果总结 ===")

    any_positive = False
    for name, result in results:
        status = "✓ 通过" if result else "✗ 未通过"
        print(f"  {name}: {status}")
        if result:
            any_positive = True

    print()
    if any_positive:
        print("结论: .so 文件中检测到嵌入的 CUBIN/内核二进制")
        print("这是 embed_kernel_binary=True 的预期行为")
    else:
        print("结论: 未检测到明显的 CUBIN 嵌入")
        print("可能原因:")
        print("  1. 使用的是 embed_kernel_binary=False（文件式打包）")
        print("  2. 文件不是 AOTI 生成的 .so")
        print("  3. 工具（nm/objdump/readelf）不可用")

    return 0


if __name__ == "__main__":
    sys.exit(main())
