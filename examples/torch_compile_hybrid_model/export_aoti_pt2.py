import argparse
import json
import os
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_GENERATED_DIR = _THIS_DIR / "generated"

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ.setdefault("TORCH_COMPILE_DEBUG", "1")
os.environ.setdefault("TORCH_COMPILE_DEBUG_DIR", str(_GENERATED_DIR))
os.environ.setdefault("TORCHINDUCTOR_FORCE_DISABLE_CACHES", "1")

import torch

import custom_kernels  # noqa: F401
from compile_custom_triton import HybridCompileModule
from custom_kernels import backend_status

try:
    import tilelang
    import tilelang.language as T
    from tilelang import tvm

    _HAS_TILELANG_EXPORT = True
except Exception:
    tilelang = None
    T = None
    tvm = None
    _HAS_TILELANG_EXPORT = False


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return resolved


def _aoti_device_index(device: torch.device) -> int:
    if device.type != "cuda":
        return -1
    return 0 if device.index is None else device.index


def _normalize_loaded_output(output):
    if isinstance(output, (tuple, list)):
        if len(output) != 1:
            raise RuntimeError(f"Expected one output tensor, got {len(output)}")
        return output[0]
    return output


def _tilelang_runtime_path(package_path: Path) -> Path:
    return package_path.with_suffix(".tilelang_add.so")


def _tilelang_metadata_path(package_path: Path) -> Path:
    return package_path.with_suffix(".tilelang_add.json")


def build_inputs(
    batch_size: int,
    hidden_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(batch_size, hidden_dim, device=device, dtype=dtype)
    w = torch.randn(hidden_dim, hidden_dim, device=device, dtype=dtype)
    return x, w


def export_tilelang_runtime_library(
    batch_size: int,
    hidden_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    package_path: Path,
) -> Path | None:
    runtime_path = _tilelang_runtime_path(package_path)
    metadata_path = _tilelang_metadata_path(package_path)

    if not _HAS_TILELANG_EXPORT:
        print("[tilelang] skip runtime export: tilelang is not importable")
        return None
    if device.type != "cuda":
        print("[tilelang] skip runtime export: current export target is not CUDA")
        return None
    if dtype != torch.float32:
        print(
            "[tilelang] skip runtime export: custom_kernels.tilelang_add only uses TileLang for float32; "
            "the C++ companion will fall back to at::add for other dtypes"
        )
        return None

    numel = batch_size * hidden_dim

    @T.prim_func
    def tilelang_add_kernel(
        a: T.Tensor((numel,), "float32"),
        b: T.Tensor((numel,), "float32"),
        c: T.Tensor((numel,), "float32"),
    ):
        with T.Kernel(T.ceildiv(numel, 256), threads=256) as bx:
            tx = T.get_thread_binding(0)
            idx = bx * 256 + tx
            if idx < numel:
                c[idx] = a[idx] + b[idx]

    cache_was_enabled = tilelang.is_cache_enabled()
    try:
        if cache_was_enabled:
            tilelang.disable_cache()
        kernel = tilelang.compile(
            tilelang_add_kernel,
            out_idx=[-1],
            execution_backend="tvm_ffi",
            target="cuda",
        )
    finally:
        if cache_was_enabled:
            tilelang.enable_cache()
    runtime_path.parent.mkdir(parents=True, exist_ok=True)
    kernel.export_library(str(runtime_path))

    with torch.inference_mode():
        x = torch.randn(numel, device=device, dtype=torch.float32)
        y = torch.randn(numel, device=device, dtype=torch.float32)
        reloaded = tvm.runtime.load_module(str(runtime_path))
        entry_name = getattr(reloaded, "entry_name", None) or "__tvm_ffi_main"
        out = torch.empty_like(x)
        reloaded[entry_name](x, y, out)
        torch.cuda.synchronize()
        max_diff = (out - (x + y)).abs().max().item()

    metadata_path.write_text(
        json.dumps(
            {
                "op": "demo_kernels::tilelang_add",
                "tilelang_runtime": str(runtime_path),
                "entry_name": entry_name,
                "dtype": str(dtype),
                "shape": [batch_size, hidden_dim],
                "numel": numel,
                "validation_max_diff": max_diff,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"[tilelang] wrote runtime library {runtime_path}")
    print(f"[tilelang] wrote metadata {metadata_path}")
    print(f"[tilelang] max|runtime-(x+y)| = {max_diff:.6e}")
    return runtime_path


def export_aoti_package(
    batch_size: int,
    hidden_dim: int,
    device: str,
    dtype: torch.dtype,
    package_path: Path,
    package_cpp_only: bool,
    validate_load: bool,
) -> Path:
    resolved_device = _resolve_device(device)
    if resolved_device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    package_path.parent.mkdir(parents=True, exist_ok=True)
    _GENERATED_DIR.mkdir(parents=True, exist_ok=True)

    print(
        "[env]",
        f"torch={torch.__version__}",
        f"device={resolved_device}",
        f"dtype={dtype}",
        f"backends={backend_status()}",
    )
    print(f"[paths] generated_dir={_GENERATED_DIR}")
    print(f"[paths] torch_compile_debug_root={_GENERATED_DIR / 'torch_compile_debug'}")
    print(f"[paths] package_path={package_path}")

    model = HybridCompileModule(hidden_dim).to(device=resolved_device, dtype=dtype).eval()
    example_inputs = build_inputs(batch_size, hidden_dim, resolved_device, dtype)

    with torch.inference_mode():
        eager_out = model(*example_inputs)

    exported_program = torch.export.export(model, example_inputs, strict=False)
    print("[export] graph:")
    print(exported_program.graph_module.code)

    inductor_configs = {
        "aot_inductor.package_cpp_only": package_cpp_only,
        "triton.unique_kernel_names": True,
    }

    pt2_path = Path(
        torch._inductor.aoti_compile_and_package(
            exported_program,
            package_path=str(package_path),
            inductor_configs=inductor_configs,
        )
    ).resolve()
    print(f"[package] wrote {pt2_path}")

    tilelang_runtime = export_tilelang_runtime_library(
        batch_size=batch_size,
        hidden_dim=hidden_dim,
        device=resolved_device,
        dtype=dtype,
        package_path=pt2_path,
    )

    if validate_load:
        loaded = torch._inductor.aoti_load_package(
            str(pt2_path),
            device_index=_aoti_device_index(resolved_device),
        )
        with torch.inference_mode():
            loaded_out = _normalize_loaded_output(loaded(*example_inputs))
        max_diff = (eager_out - loaded_out).abs().max().item()
        print(f"[check] max|eager-aoti| = {max_diff:.6e}")

    print(
        "[note] This package preserves demo_kernels::tilelang_add in the exported graph."
    )
    print(
        "[note] Pure C++ loading therefore needs a companion C++ registration for "
        "demo_kernels::tilelang_add; see "
        f"{(_THIS_DIR / 'aoti_load_and_run_cpp' / 'demo_kernels_tilelang_stub.cpp').resolve()}"
    )
    if tilelang_runtime is not None:
        print(
            "[note] The exported TileLang runtime is a sibling file of the package. "
            "The C++ loader example auto-wires "
            "DEMO_KERNELS_TILELANG_RUNTIME_SO to "
            f"{tilelang_runtime}"
        )
    print(
        "[note] A minimal C++ loader example is available at "
        f"{(_THIS_DIR / 'aoti_load_and_run_cpp' / 'load_hybrid_aoti.cpp').resolve()}"
    )
    return pt2_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export the current mixed custom-op model to a C++-loadable AOTI .pt2 package"
    )
    parser.add_argument("--bs", type=int, default=256, help="Batch size")
    parser.add_argument("--dim", type=int, default=256, help="Hidden dimension")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Device used for export/compile",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "float16", "bfloat16"),
        default="float32",
        help="Input/model dtype",
    )
    parser.add_argument(
        "--package-path",
        type=Path,
        default=_GENERATED_DIR / "hybrid_model_aoti.pt2",
        help="Output .pt2 path",
    )
    parser.add_argument(
        "--no-validate-load",
        action="store_true",
        help="Skip Python-side aoti_load_package() validation",
    )
    parser.set_defaults(package_cpp_only=True)
    parser.add_argument(
        "--cpp-only",
        dest="package_cpp_only",
        action="store_true",
        help="Emit a package intended for pure C++ loading",
    )
    parser.add_argument(
        "--no-cpp-only",
        dest="package_cpp_only",
        action="store_false",
        help="Emit the regular packaged artifact instead of the cpp-only variant",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dtype = getattr(torch, args.dtype)
    export_aoti_package(
        batch_size=args.bs,
        hidden_dim=args.dim,
        device=args.device,
        dtype=dtype,
        package_path=args.package_path.resolve(),
        package_cpp_only=args.package_cpp_only,
        validate_load=not args.no_validate_load,
    )


if __name__ == "__main__":
    main()
