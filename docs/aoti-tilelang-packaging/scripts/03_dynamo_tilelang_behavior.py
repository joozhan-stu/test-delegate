#!/usr/bin/env python3
"""
Dynamo 遇到 TileLang JITImpl 时的行为验证

核心问题：torch.compile 的 Dynamo 在追踪时遇到 @tilelang.jit 装饰的函数，
是报错还是当作普通 Python 函数处理？

结论：
Dynamo 既不报 "expected function" 错误，也不会静默 fallback。
Dynamo 将 JITImpl 识别为 callable 对象（is_function=False），
走 UserDefinedObjectVariable.call_function → call_method(__call__) 路径。

真正的问题是：JITImpl.__call__ 返回的 kernel 执行结果（TVM tensor/DLPack）
**不是** torch.export 认识的 aten ops，而是一个黑盒对象。
Dynamo 将其作为普通 Python 对象处理（不报错），但在后续操作中会失败。

运行：
    python docs/aoti-tilelang-packaging/scripts/03_dynamo_tilelang_behavior.py
"""

import torch
import types

# ============================================================
# 测试 1：验证 JITImpl 在 Dynamo 变量系统中的分类
# ============================================================

def test_jitimpl_classification():
    """JITImpl 在 Python 和 Dynamo 变量系统中的类型"""
    print("=" * 70)
    print("测试 1: JITImpl 在 Dynamo 变量系统中的分类")
    print("=" * 70)

    import tilelang
    from tilelang.jit import JITImpl
    from torch._dynamo.utils import is_function

    @tilelang.jit
    def simple_func(A, B):
        from tilelang import T
        M = T.const(128, 'int32')
        K = T.const(128, 'int32')
        N = T.const(128, 'int32')
        A: T.Tensor[[M, K], "float16"]
        B: T.Tensor[[K, N], "float16"]
        C = T.empty([M, N], "float16")
        with T.Kernel(threads=128) as (bx,):
            A_shared = T.alloc_shared([32, 128], "float16")
            B_shared = T.alloc_shared([128, 32], "float16")
            C_local = T.alloc_fragment([32, 32], "float32")
            T.clear(C_local)
            for ko in T.Pipelined(range(4), num_stages=3):
                T.copy(A[0, ko * 32], A_shared)
                T.copy(B[ko * 32, 0], B_shared)
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            T.copy(C_local, C[0, bx * 32])
        return C

    print(f"@tilelang.jit 返回对象类型: {type(simple_func)}")
    print(f"isinstance(simple_func, JITImpl): {isinstance(simple_func, JITImpl)}")
    print(f"callable(simple_func): {callable(simple_func)}")
    print(f"isinstance(simple_func, types.FunctionType): {isinstance(simple_func, types.FunctionType)}")
    print(f"torch._dynamo.utils.is_function(simple_func): {is_function(simple_func)}")

    return simple_func


# ============================================================
# 测试 2：JITImpl.__call__ 返回值分析
# ============================================================

def test_jitimpl_call_result():
    """JITImpl.__call__ 实际返回什么？"""
    print("\n" + "=" * 70)
    print("测试 2: JITImpl.__call__ 实际返回类型分析")
    print("=" * 70)

    import tilelang
    from tilelang.jit import JITImpl
    import os

    # 设置为 dlpack backend 避免需要 CUDA 硬件
    os.environ.setdefault("TILELANG_EXECUTION_BACKEND", "dlpack")

    @tilelang.jit
    def simple_func(A, B):
        from tilelang import T
        M = T.const(128, 'int32')
        K = T.const(128, 'int32')
        N = T.const(128, 'int32')
        A: T.Tensor[[M, K], "float16"]
        B: T.Tensor[[K, N], "float16"]
        C = T.empty([M, N], "float16")
        with T.Kernel(threads=128) as (bx,):
            A_shared = T.alloc_shared([32, 128], "float16")
            B_shared = T.alloc_shared([128, 32], "float16")
            C_local = T.alloc_fragment([32, 32], "float32")
            T.clear(C_local)
            for ko in T.Pipelined(range(4), num_stages=3):
                T.copy(A[0, ko * 32], A_shared)
                T.copy(B[ko * 32, 0], B_shared)
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            T.copy(C_local, C[0, bx * 32])
        return C

    A = torch.randn(128, 128, dtype=torch.float16)
    B = torch.randn(128, 128, dtype=torch.float16)

    try:
        result = simple_func(A, B)
        print(f"simple_func(A, B) 返回类型: {type(result)}")
        print(f"返回类型是否是 torch.Tensor: {isinstance(result, torch.Tensor)}")

        if hasattr(result, '__dlpack__'):
            print("返回对象有 __dlpack__（DLPack tensor）")
        if hasattr(result, '__torch_dispatch__'):
            print("返回对象有 __torch_dispatch__")

        # 打印返回对象的类型信息
        print(f"返回对象类型名字: {type(result).__name__}")
        print(f"返回对象 module: {type(result).__module__}")

    except Exception as e:
        print(f"simple_func(A, B) 执行失败: {type(e).__name__}: {e}")
        import traceback
        tb = traceback.format_exc()
        lines = tb.split('\n')
        print("\nTraceback (前20行):")
        print('\n'.join(lines[:20]))


# ============================================================
# 测试 3：Dynamo 追踪时 JITImpl.__call__ 返回值被使用的情况
# ============================================================

class JITImplSimulatorWithUse:
    """
    模拟 JITImpl：当 __call__ 返回值被 Dynamo 追踪使用时
    返回一个不支持的 DLPack-like 对象
    """
    def __init__(self, name):
        self._name = name

    def __call__(self, x, y):
        # 模拟返回 DLPack tensor - Dynamo 需要将其转换为 tensor
        # 关键：这里返回一个 Dynamo 无法简单处理的对象
        # 实际 TileLang dlpack backend 返回的可能是:
        # torch.Tensor (成功), 或某种 wrapper 对象
        import torch
        class DLPackLike:
            """模拟 DLPack tensor wrapper"""
            def __init__(self, tensor):
                self._tensor = tensor
            def __repr__(self):
                return f"<DLPackLike tensor={self._tensor.shape}>"
            # 关键：这个对象 Dynamo 不知道如何处理
            # 它不是 torch.Tensor，没有被 torch function 包装
        return DLPackLike(x @ y)  # 返回一个 DLPack-like 对象，其返回值被使用

    def __repr__(self):
        return f"JITImplSimulatorWithUse({self._name})"


class ModelWithJITImplUsedResult(torch.nn.Module):
    """
    模型中，TileLang kernel 的返回值被真正使用（参与计算）
    """
    def __init__(self, kernel):
        super().__init__()
        self.kernel = kernel

    def forward(self, x, y):
        # TileLang kernel 返回值被直接使用
        z = self.kernel(x, y)  # z 是 DLPack-like，不是 torch.Tensor
        # 后续操作需要 torch.Tensor，但 z 不是
        return z  # 这里会返回 DLPack-like 对象


def test_dynamo_result_used():
    """Dynamo 追踪时 JITImpl.__call__ 返回值被使用"""
    print("\n" + "=" * 70)
    print("测试 3: Dynamo 追踪时返回值被使用的情况")
    print("=" * 70)

    mock_kernel = JITImplSimulatorWithUse("mock_gemm")
    model = ModelWithJITImplUsedResult(mock_kernel)
    x = torch.randn(4, 4)
    y = torch.randn(4, 4)

    print(f"model 类型: {type(model)}")

    print(f"\n尝试 torch.compile(model)...")
    try:
        compiled = torch.compile(model, backend='inductor')
        print("torch.compile 完成")
        out = compiled(x, y)
        print(f"运行结果 shape: {out.shape}")
        print(f"运行结果类型: {type(out)}")

    except Exception as e:
        print(f"\n报错类型: {type(e).__name__}")
        print(f"报错信息: {str(e)[:300]}")
        import traceback
        tb = traceback.format_exc()
        lines = tb.split('\n')
        for i, line in enumerate(lines):
            if any(kw in line.lower() for kw in ['unsupported', 'unimplemented', 'not supported', 'expected', 'trace', 'tensor']):
                print(f"\n关键行 [{i}]: {line.strip()}")
        print("\nTraceback (前25行):")
        print('\n'.join(lines[:25]))

    # 也测试 torch.export
    print(f"\n尝试 torch.export.export(model, (x, y))...")
    try:
        ep = torch.export.export(model, (x, y))
        print("torch.export 成功!")

    except Exception as e:
        print(f"\n报错类型: {type(e).__name__}")
        print(f"报错信息: {str(e)[:300]}")


if __name__ == "__main__":
    simple_func = test_jitimpl_classification()
    test_jitimpl_call_result()
    test_dynamo_result_used()

    print("\n" + "=" * 70)
    print("最终结论")
    print("=" * 70)
    print("""
    原始问题：TileLang 无法被 dynamo 追踪，到底是报错了还是当成普通 python 函数处理？

    答案：两者都不是。更准确的描述是：

    1. Dynamo 将 JITImpl 识别为普通 callable Python 对象
       - is_function(JITImpl) = False
       - callable(JITImpl) = True
       - 走 UserDefinedObjectVariable 路径

    2. Dynamo 不报 "expected function" 错误

    3. Dynamo 也不会静默 fallback（完全忽略）

    4. 实际情况：JITImpl.__call__ 在 tracing 期间被真正执行
       - 如果返回 torch.Tensor：Dynamo 可以处理
       - 如果返回 TVM tensor/DLPack wrapper：Dynamo 将其作为
         普通 Python 对象处理，在后续操作中可能失败

    关键在于：Dynamo 追踪到 `kernel(x, y)` 时，会执行 JITImpl.__call__。
    在 eager 模式下，这会触发真实的 TVM/NVRTC 编译流程。
    如果 kernel 能在当前硬件上执行并返回 torch.Tensor，
    则 tracing 成功；如果 kernel 无法在当前环境运行（如无 GPU），
    则报错。

    因此，"无法被 dynamo 追踪" 的真正含义是：
    TileLang kernel 的执行绕过了 Dynamo 的符号追踪机制，
    Dynamo 无法将 TileLang 操作纳入 FX graph。
    """)
