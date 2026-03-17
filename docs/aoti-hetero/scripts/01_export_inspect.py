"""
01_export_inspect.py — 导出异构模型并打印 FX 图节点

验证目标：
  - CPU mm → .cuda() → GPU relu → .cpu() 的跨设备模型
  - torch.export.export() 导出后，FX 图中是否出现设备迁移节点
  - 打印每个节点的 target、args、meta(device/dtype)

运行：
  python docs/aoti-hetero/scripts/01_export_inspect.py
  （需要 CUDA GPU；无 GPU 时脚本会提示并退出）
"""

import sys
import torch
import torch.export


# ── 1. 定义跨设备模型 ────────────────────────────────────────────────────────

class HeteroModel(torch.nn.Module):
    """
    显式跨设备流水线：
      1. CPU 上做矩阵乘法
      2. 结果搬到 GPU（H2D）
      3. GPU 上做 relu
      4. 结果搬回 CPU（D2H）
    """

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # x, w 均在 CPU
        out_cpu = torch.mm(x, w)                # CPU op
        out_gpu = out_cpu.cuda()                 # H2D — 期望在 FX 图中产生 to 节点
        out_relu = torch.relu(out_gpu)           # GPU op
        out_back = out_relu.cpu()                # D2H — 同上
        return out_back


# ── 2. 工具函数 ─────────────────────────────────────────────────────────────

def print_separator(title: str) -> None:
    width = 72
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def node_device(node) -> str:
    """从 node.meta 提取 device 信息（torch.export 保存在 'val' 字段）"""
    val = node.meta.get("val", None)
    if val is None:
        return "—"
    if isinstance(val, torch.Tensor):
        return str(val.device)
    if isinstance(val, (list, tuple)) and len(val) > 0:
        return str(val[0].device) if isinstance(val[0], torch.Tensor) else "—"
    return "—"


def node_dtype(node) -> str:
    val = node.meta.get("val", None)
    if val is None:
        return "—"
    if isinstance(val, torch.Tensor):
        return str(val.dtype)
    return "—"


def print_graph_nodes(ep: torch.export.ExportedProgram) -> None:
    """打印导出图的所有节点，高亮设备迁移节点。"""
    graph = ep.graph
    boundary_keywords = {"to", "_to_copy", "copy_", "cuda", "cpu"}

    print(f"\n{'Op':12s} {'Target':45s} {'Device':12s} {'Dtype':15s}  {'Note'}")
    print("-" * 100)

    for node in graph.nodes:
        target_str = str(node.target) if node.target else ""
        op = node.op
        device = node_device(node)
        dtype = node_dtype(node)

        # 标注边界节点
        note = ""
        tgt_lower = target_str.lower()
        if any(kw in tgt_lower for kw in boundary_keywords):
            note = "<<< 边界节点 >>>"
        elif "assert_tensor_metadata" in tgt_lower:
            note = "<<< 元数据校验 >>>"

        flag = " ***" if note else ""
        print(f"{op:12s} {target_str:45s} {device:12s} {dtype:15s}  {note}{flag}")


# ── 3. 主流程 ────────────────────────────────────────────────────────────────

def main() -> None:
    if not torch.cuda.is_available():
        print("[WARNING] 未检测到 CUDA GPU，脚本将在 CPU-only 模式下运行。")
        print("          跨设备迁移节点不会出现；仅演示 CPU-only 导出结构。\n")
        run_cpu_only()
        return

    run_with_cuda()


def run_cpu_only() -> None:
    """无 GPU 时的备用演示：纯 CPU 模型，观察 FX 图结构。"""

    class CpuOnlyModel(torch.nn.Module):
        def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return torch.relu(torch.mm(x, w))

    model = CpuOnlyModel()
    x = torch.randn(4, 8)
    w = torch.randn(8, 4)

    print_separator("CPU-only 导出图（无设备迁移节点）")
    ep = torch.export.export(model, (x, w))
    print_graph_nodes(ep)


def run_with_cuda() -> None:
    model = HeteroModel()

    # 输入在 CPU
    x = torch.randn(4, 8)
    w = torch.randn(8, 4)

    print_separator("导出跨设备模型（HeteroModel）")
    print("模型结构：CPU mm → H2D(.cuda()) → GPU relu → D2H(.cpu())")
    print(f"PyTorch 版本：{torch.__version__}")
    print(f"CUDA 设备：{torch.cuda.get_device_name(0)}\n")

    # ── torch.export.export() ──────────────────────────────────────────────
    try:
        ep = torch.export.export(model, (x, w))
    except Exception as exc:
        print(f"[ERROR] export 失败：{exc}")
        print("提示：部分版本不支持跨设备 export，可尝试 strict=False。")
        try:
            ep = torch.export.export(model, (x, w), strict=False)
            print("[INFO] strict=False 模式导出成功。\n")
        except Exception as exc2:
            print(f"[ERROR] strict=False 也失败：{exc2}")
            sys.exit(1)

    print_separator("FX 图节点列表（含设备信息）")
    print_graph_nodes(ep)

    # ── 仅打印边界节点摘要 ─────────────────────────────────────────────────
    print_separator("边界节点摘要（H2D / D2H）")
    boundary_targets = []
    for node in ep.graph.nodes:
        t = str(node.target).lower()
        if any(kw in t for kw in ("to", "_to_copy", "cuda", "cpu")):
            boundary_targets.append((node.name, node.target, node_device(node)))

    if boundary_targets:
        for name, target, dev in boundary_targets:
            print(f"  节点名={name:30s}  target={str(target):45s}  output_device={dev}")
    else:
        print("  未找到明显的设备迁移节点。")
        print("  （说明：torch.export 可能将 .cuda()/.cpu() 折叠为 aten.to.dtype_layout）")

    # ── 打印原始图代码 ─────────────────────────────────────────────────────
    print_separator("ep.graph 原始代码（graph.print_readable）")
    ep.graph.print_readable()


if __name__ == "__main__":
    main()
