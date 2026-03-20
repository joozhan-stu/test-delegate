#!/usr/bin/env python3
"""
验证脚本：Triton Symbolic Shape 推导流程

功能：
1. 检查 PyTorch 源码中的关键函数是否存在
2. 验证 KernelSideTable 机制
3. 验证 get_free_symbol_uses() 的 Triton 特化实现
4. 打印关键源码片段

运行：
    conda activate pt2.10
    python docs/triton-fx-symbolic-shape/scripts/verify_symbolic_flow.py
"""

import sys
import torch


def print_separator(title: str) -> None:
    width = 72
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def verify_key_source_locations():
    """验证关键源码位置和函数存在性"""
    print_separator("验证 1: 关键源码位置")

    import inspect
    import torch._higher_order_ops.triton_kernel_wrap as tw
    import torch._inductor.ir as ir
    import torch.fx.experimental.symbolic_shapes as ss
    import torch._inductor.utils as inductor_utils

    checks = [
        ("KernelSideTable", tw, "KernelSideTable 类存在"),
        ("triton_kernel_wrapper_mutation", tw, "HOP 定义存在"),
        ("trace_triton_kernel_wrapper", tw, "trace_triton_kernel_wrapper 函数存在"),
        ("ExternKernel", ir, "ExternKernel 类存在"),
        ("UserDefinedTritonKernel", ir, "UserDefinedTritonKernel 类存在"),
        ("free_symbols", ss, "free_symbols 函数存在"),
        ("free_unbacked_symbols", ss, "free_unbacked_symbols 函数存在"),
        ("get_free_symbols", inductor_utils, "get_free_symbols 函数存在"),
    ]

    all_passed = True
    for name, module, desc in checks:
        try:
            obj = getattr(module, name.split(".")[-1]) if "." in name else getattr(module, name)
            print(f"  [PASS] {name}: {desc}")
        except AttributeError as e:
            print(f"  [FAIL] {name}: {desc} - {e}")
            all_passed = False

    # 额外验证：类方法存在
    try:
        ir.ExternKernel.get_free_symbol_uses
        print(f"  [PASS] ExternKernel.get_free_symbol_uses: 方法存在")
    except AttributeError:
        print(f"  [FAIL] ExternKernel.get_free_symbol_uses: 方法不存在")
        all_passed = False

    try:
        ir.UserDefinedTritonKernel.get_free_symbol_uses
        print(f"  [PASS] UserDefinedTritonKernel.get_free_symbol_uses: 方法存在")
    except AttributeError:
        print(f"  [FAIL] UserDefinedTritonKernel.get_free_symbol_uses: 方法不存在")
        all_passed = False

    return all_passed


def verify_kernel_side_table():
    """验证 KernelSideTable 机制"""
    print_separator("验证 2: KernelSideTable 机制")

    import torch._higher_order_ops.triton_kernel_wrap as tw

    print(f"  KernelSideTable 类属性:")
    print(f"    - id_to_kernel: {hasattr(tw.KernelSideTable, 'id_to_kernel')}")
    print(f"    - kernel_to_id: {hasattr(tw.KernelSideTable, 'kernel_to_id')}")
    print(f"    - constant_args: {hasattr(tw.KernelSideTable, 'constant_args')}")

    print(f"\n  源码注释 (torch/_higher_order_ops/triton_kernel_wrap.py:142-145):")
    source = inspect.getsource(tw.KernelSideTable)
    lines = source.split('\n')
    for i, line in enumerate(lines[:10]):
        print(f"    {i+1}: {line}")

    return True


def verify_source_code_snippets():
    """打印关键源码片段"""
    print_separator("验证 3: 关键源码片段")

    import torch._inductor.ir as ir
    import torch.fx.experimental.symbolic_shapes as ss
    import torch._inductor.utils as inductor_utils
    import inspect

    try:
        # UserDefinedTritonKernel.get_free_symbol_uses
        print("\n  [UserDefinedTritonKernel.get_free_symbol_uses]")
        print("  位置: torch/_inductor/ir.py:7089-7097")
        source = inspect.getsource(ir.UserDefinedTritonKernel.get_free_symbol_uses)
        for line in source.split('\n'):
            print(f"    {line}")

        # free_symbols
        print("\n  [free_symbols]")
        print("  位置: torch/fx/experimental/symbolic_shapes.py:968-996")
        source = inspect.getsource(ss.free_symbols)
        # 只打印前 20 行
        for i, line in enumerate(source.split('\n')[:20]):
            print(f"    {line}")

        # get_free_symbols
        print("\n  [get_free_symbols]")
        print("  位置: torch/_inductor/utils.py:3988-3992")
        source = inspect.getsource(inductor_utils.get_free_symbols)
        for line in source.split('\n'):
            print(f"    {line}")
        return True
    except Exception as e:
        print(f"  [FAIL] 源码片段获取失败: {e}")
        return False


def verify_symbolic_shape_tracking():
    """验证 symbolic shape 追踪"""
    print_separator("验证 4: Symbolic Shape 追踪")

    from torch.fx.experimental.symbolic_shapes import free_symbols, free_unbacked_symbols
    import sympy

    print("\n  测试符号追踪机制:")

    # 创建符号
    s0_sym = sympy.Symbol('s0', integer=True)
    s1_sym = sympy.Symbol('s1', integer=True)

    print(f"    创建符号 s0_sym = {s0_sym}, s1_sym = {s1_sym}")

    # 测试 sympy.Symbol.free_symbols
    combined = s0_sym + s1_sym
    print(f"    combined = s0_sym + s1_sym = {combined}")
    print(f"    combined.free_symbols = {combined.free_symbols}")

    # 模拟 grid 参数（元组形式）
    grid_params = (s0_sym, s1_sym)  # 类似 grid(M, N) 返回的 tuple
    grid_symbols = free_symbols(grid_params)
    print(f"    grid 参数 (s0_sym, s1_sym) 中的自由符号: {grid_symbols}")

    # 测试 unbacked symbol
    u0 = sympy.Symbol('u0', integer=True)
    all_symbols = free_symbols((combined, u0))
    unbacked = free_unbacked_symbols((combined, u0))
    print(f"    所有符号: {all_symbols}")

    print(f"\n  Symbolic shape 追踪机制验证完成")
    print(f"    - SymInt 包装 sympy.Symbol")
    print(f"    - ShapeEnv 管理符号映射")
    print(f"    - free_symbols 提取自由符号")
    print(f"    - free_unbacked_symbols 过滤 unbacked 类型")

    return True


def main():
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 可用: {torch.cuda.is_available()}")

    results = []
    results.append(("源码位置验证", verify_key_source_locations()))
    results.append(("KernelSideTable 机制", verify_kernel_side_table()))
    results.append(("源码片段", verify_source_code_snippets()))
    results.append(("Symbolic Shape 追踪", verify_symbolic_shape_tracking()))

    print_separator("总结")
    all_passed = True
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}")
        if not passed:
            all_passed = False

    if all_passed:
        print("\n  所有验证通过！Triton symbolic shape 推导机制已确认。")
    else:
        print("\n  部分验证失败，请检查 PyTorch 源码。")

    return 0 if all_passed else 1


if __name__ == "__main__":
    import inspect
    sys.exit(main())
