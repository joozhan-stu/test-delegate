import torch
from torch.library import custom_op, triton_op, wrap_triton

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

try:
    import tilelang
    import tilelang.language as T

    _HAS_TILELANG = True
except Exception:
    tilelang = None
    T = None
    _HAS_TILELANG = False


def _ensure_same_shape_dtype(op_name: str, x: torch.Tensor, y: torch.Tensor) -> None:
    if x.shape != y.shape or x.dtype != y.dtype:
        raise ValueError(f"{op_name} expects tensors with the same shape and dtype")


if _HAS_TRITON:

    @triton.jit
    def _triton_add_kernel(
        x_ptr,
        y_ptr,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        tl.store(out_ptr + offsets, x + y, mask=mask)


@triton_op("demo_kernels::triton_add", mutates_args={})
def triton_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    _ensure_same_shape_dtype("triton_add", x, y)
    if not _HAS_TRITON or (not x.is_cuda) or (not y.is_cuda):
        return x + y

    x_flat = x.contiguous().view(-1)
    y_flat = y.contiguous().view(-1)
    out = torch.empty_like(x_flat)
    n_elements = out.numel()

    def grid(meta):
        return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    wrap_triton(_triton_add_kernel)[grid](
        x_flat,
        y_flat,
        out,
        n_elements,
        BLOCK_SIZE=1024,
    )
    return out.view_as(x)


@custom_op("demo_kernels::tilelang_add", mutates_args=())
def tilelang_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    _ensure_same_shape_dtype("tilelang_add", x, y)
    if not _HAS_TILELANG or (not x.is_cuda) or (not y.is_cuda):
        return x + y

    x_flat = x.contiguous().view(-1)
    y_flat = y.contiguous().view(-1)
    if str(x_flat.dtype) != "torch.float32":
        return x + y

    numel = x_flat.numel()

    @T.prim_func
    def add_kernel(
        a: T.Tensor((numel,), "float32"),
        b: T.Tensor((numel,), "float32"),
        c: T.Tensor((numel,), "float32"),
    ):
        with T.Kernel(T.ceildiv(numel, 256), threads=256) as bx:
            tx = T.get_thread_binding(0)
            idx = bx * 256 + tx
            if idx < numel:
                c[idx] = a[idx] + b[idx]

    kernel = tilelang.compile(
        add_kernel,
        out_idx=[-1],
        execution_backend="auto",
        target="cuda",
    )
    out_flat = kernel(x_flat, y_flat)
    return out_flat.view_as(x)


@tilelang_add.register_fake
def _tilelang_add_fake(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    _ensure_same_shape_dtype("tilelang_add", x, y)
    return torch.empty_like(x)


def backend_status() -> dict:
    return {
        "triton_available": _HAS_TRITON,
        "tilelang_available": _HAS_TILELANG,
    }
