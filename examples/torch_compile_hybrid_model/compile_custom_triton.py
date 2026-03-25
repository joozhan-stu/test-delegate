import argparse
import os
from pathlib import Path
import time

_THIS_DIR = Path(__file__).resolve().parent
_GENERATED_DIR = _THIS_DIR / "generated"

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ.setdefault("TORCH_COMPILE_DEBUG", "1")
os.environ.setdefault("TORCH_COMPILE_DEBUG_DIR", str(_GENERATED_DIR))
os.environ.setdefault("TORCHINDUCTOR_FORCE_DISABLE_CACHES", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

from custom_kernels import backend_status, tilelang_add, triton_add


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class HybridCompileModule(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.scale = nn.Parameter(torch.tensor(0.7, dtype=torch.float32))

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # 1) Plain ATen pointwise ops that Inductor should fuse.
        y = torch.sin(x)
        y = F.gelu(y)
        y = y + self.scale

        # 2) aten.mm stays as an extern kernel in Inductor output_code.
        mm = torch.mm(y, w)

        # 3) Triton custom op path.
        z = triton_add(y, mm)

        # 4) Minimal TileLang custom op delivery. This stays as an opaque
        # torch.library.custom_op node in the compiled graph.
        out = tilelang_add(z, y)
        out = torch.tanh(out)
        return out + 0.125 * y


def run_once(bs: int = 256, dim: int = 256, dtype: torch.dtype = torch.float32) -> None:
    device = _device()
    _GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[env] device={device}, torch={torch.__version__}, backends={backend_status()}")
    print(f"[paths] generated_dir={_GENERATED_DIR}")
    print(f"[paths] torch_compile_debug_root={_GENERATED_DIR / 'torch_compile_debug'}")
    if device == "cuda":
        torch.set_float32_matmul_precision("high")

    model = HybridCompileModule(hidden_dim=dim).to(device=device, dtype=dtype).eval()
    x = torch.randn(bs, dim, device=device, dtype=dtype)
    w = torch.randn(dim, dim, device=device, dtype=dtype)

    with torch.no_grad():
        eager_out = model(x, w)

    compiled_model = torch.compile(model, backend="inductor", dynamic=False, fullgraph=True)

    # Warm-up compilation.
    with torch.no_grad():
        t0 = time.time()
        compiled_out = compiled_model(x, w)
        t1 = time.time()

    # Second run to observe post-compile runtime.
    with torch.no_grad():
        t2 = time.time()
        compiled_out_2 = compiled_model(x, w)
        t3 = time.time()

    max_diff = (eager_out - compiled_out).abs().max().item()
    max_diff_2 = (eager_out - compiled_out_2).abs().max().item()

    print(f"[check] max|eager-compiled(warmup)| = {max_diff:.6e}")
    print(f"[check] max|eager-compiled(steady)| = {max_diff_2:.6e}")
    print(f"[timing] first compile+run: {(t1 - t0) * 1000:.2f} ms")
    print(f"[timing] second run only  : {(t3 - t2) * 1000:.2f} ms")
    print("[note] tilelang_add is the minimal torch.library.custom_op delivery: inline TileLang IR, inline tilelang.compile(...), plus a fake impl for torch.compile metadata propagation.")
    print("[note] torch.compile keeps tilelang_add in-graph as torch.ops.demo_kernels.tilelang_add.default(...), instead of decomposing it to aten.add.")
    print("[note] triton_add uses torch.library.triton_op + wrap_triton, so the Triton kernel is compiler-visible instead of an opaque Python call.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="torch.compile + inductor mixed-op demo")
    parser.add_argument("--bs", type=int, default=256, help="Batch size")
    parser.add_argument("--dim", type=int, default=256, help="Hidden dimension")
    args = parser.parse_args()

    run_once(bs=args.bs, dim=args.dim)
