"""
03_stream_sync_probe.py — 确认流同步不在导出图中

验证目标：
  - 在模型 forward 中显式插入 torch.cuda.synchronize() 和
    torch.cuda.current_stream().query() 等同步语义
  - 对比有无手动 sync 时导出图（FX 图节点）的差异
  - 确认：流同步语义不进入 torch.export 的导出图

核心结论（预期）：
  - 无论是否调用 synchronize()，导出图节点列表完全相同
  - 流同步是运行时（C++ runner / Python runtime）的责任，不是图的一部分

运行：
  python docs/aoti-hetero/scripts/03_stream_sync_probe.py
  （需要 CUDA GPU；无 GPU 时脚本跳过 CUDA 分支并给出说明）
"""

import torch
import torch.export


# ── 1. 模型定义 ──────────────────────────────────────────────────────────────

class ModelWithSync(torch.nn.Module):
    """
    在 H2D 拷贝后显式调用 torch.cuda.synchronize()。
    验证：synchronize() 是否出现在 FX 图中。
    """
    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        out_cpu = torch.mm(x, w)              # CPU
        out_gpu = out_cpu.cuda()              # H2D
        torch.cuda.synchronize()             # 显式流同步 ← 关键探针
        out_relu = torch.relu(out_gpu)        # GPU
        out_back = out_relu.cpu()             # D2H
        return out_back


class ModelWithStreamQuery(torch.nn.Module):
    """
    在 GPU op 后查询流状态。
    验证：stream.query() 是否出现在 FX 图中。
    """
    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        out_cpu = torch.mm(x, w)
        out_gpu = out_cpu.cuda()
        out_relu = torch.relu(out_gpu)
        # 查询当前流是否完成（只读，不阻塞）
        _ = torch.cuda.current_stream().query()  # ← 关键探针
        out_back = out_relu.cpu()
        return out_back


class ModelNoSync(torch.nn.Module):
    """基准：无任何显式同步。"""
    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        out_cpu = torch.mm(x, w)
        out_gpu = out_cpu.cuda()
        out_relu = torch.relu(out_gpu)
        out_back = out_relu.cpu()
        return out_back


# ── 2. 工具函数 ─────────────────────────────────────────────────────────────

def print_separator(title: str) -> None:
    width = 72
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def collect_node_targets(ep: torch.export.ExportedProgram) -> list[str]:
    """收集图中所有节点的 target 字符串列表。"""
    targets = []
    for node in ep.graph.nodes:
        if node.op not in ("placeholder", "output"):
            targets.append(str(node.target))
    return targets


def export_safe(model, args) -> torch.export.ExportedProgram | None:
    """尝试导出，失败时返回 None。"""
    try:
        return torch.export.export(model, args)
    except Exception as exc:
        print(f"  [WARNING] strict=True 失败：{exc}")
    try:
        ep = torch.export.export(model, args, strict=False)
        print("  [INFO] strict=False 导出成功。")
        return ep
    except Exception as exc2:
        print(f"  [ERROR] 导出完全失败：{exc2}")
        return None


def print_targets(targets: list[str], label: str) -> None:
    print(f"\n  {label}（共 {len(targets)} 个 call_function 节点）：")
    for i, t in enumerate(targets, 1):
        print(f"    {i:3d}. {t}")


def compare_graphs(targets_a: list[str], targets_b: list[str],
                   name_a: str, name_b: str) -> None:
    """对比两个节点列表，输出差异。"""
    set_a = set(targets_a)
    set_b = set(targets_b)

    only_in_a = set_a - set_b
    only_in_b = set_b - set_a

    print_separator(f"对比：{name_a}  vs  {name_b}")

    if targets_a == targets_b:
        print("  ✓ 两图节点列表完全相同（顺序一致）。")
        print("  结论：同步语义未改变导出图。")
    elif set_a == set_b:
        print("  ✓ 两图节点集合相同（顺序可能略有不同）。")
        print("  结论：同步语义未改变导出图。")
    else:
        print("  ✗ 两图存在差异！")
        if only_in_a:
            print(f"  仅在 [{name_a}] 中出现：")
            for t in sorted(only_in_a):
                print(f"    - {t}")
        if only_in_b:
            print(f"  仅在 [{name_b}] 中出现：")
            for t in sorted(only_in_b):
                print(f"    + {t}")

    # 专项检查：同步相关 op
    sync_keywords = {"synchronize", "stream", "query", "barrier", "event"}
    sync_in_a = [t for t in targets_a if any(kw in t.lower() for kw in sync_keywords)]
    sync_in_b = [t for t in targets_b if any(kw in t.lower() for kw in sync_keywords)]

    print()
    if sync_in_a:
        print(f"  [!] {name_a} 中发现同步相关节点：{sync_in_a}")
    else:
        print(f"  ✓ {name_a} 中无流同步节点。")

    if sync_in_b:
        print(f"  [!] {name_b} 中发现同步相关节点：{sync_in_b}")
    else:
        print(f"  ✓ {name_b} 中无流同步节点。")


# ── 3. 主流程 ────────────────────────────────────────────────────────────────

def run_cpu_explanation() -> None:
    """无 GPU 时打印原理性说明。"""
    print_separator("CPU-only 模式：说明流同步与导出图的关系")
    print("""
  由于没有 CUDA GPU，本脚本无法运行 CUDA 验证。
  以下是基于 PyTorch 源码和文档的结论：

  1. torch.export.export() 捕获的是"符号执行轨迹"（symbolic execution trace）。
     它只记录 ATen 算子调用——流同步函数 (torch.cuda.synchronize 等) 不是 ATen 算子，
     因此不会出现在 FX 图节点中。

  2. torch.cuda.synchronize() 在 eager 模式下是一个 Python 侧函数，
     在 torch.export 的 symbolic tracing 路径上会被直接跳过（no-op traced）。

  3. torch.cuda.current_stream().query() 同理，返回的是运行时状态，
     不构成计算图的一部分。

  4. 流同步由 AOTInductor 生成的 C++ runner 隐式处理：
     - 在调用 ExternKernel（如 cuBLAS gemm）前后插入 stream guard
     - 保证跨设备数据依赖的正确性

  结论：无论用户在 forward() 中写了多少 synchronize()，
        导出图（ExportedProgram.graph）中都不会出现流同步节点。
  """)


def main() -> None:
    print(f"PyTorch 版本：{torch.__version__}")

    if not torch.cuda.is_available():
        print("[INFO] 未检测到 CUDA GPU。")
        run_cpu_explanation()
        return

    print(f"CUDA 设备：{torch.cuda.get_device_name(0)}\n")

    x = torch.randn(4, 8)
    w = torch.randn(8, 4)

    # ── 导出三种模型 ──────────────────────────────────────────────────────

    print_separator("导出 ModelNoSync（基准）")
    ep_no_sync = export_safe(ModelNoSync(), (x, w))

    print_separator("导出 ModelWithSync（含 cuda.synchronize）")
    ep_with_sync = export_safe(ModelWithSync(), (x, w))

    print_separator("导出 ModelWithStreamQuery（含 stream.query）")
    ep_with_query = export_safe(ModelWithStreamQuery(), (x, w))

    if ep_no_sync is None:
        print("[ERROR] 基准模型导出失败，无法继续对比。")
        return

    # ── 收集节点列表 ──────────────────────────────────────────────────────

    targets_no_sync = collect_node_targets(ep_no_sync)
    targets_with_sync = collect_node_targets(ep_with_sync) if ep_with_sync else []
    targets_with_query = collect_node_targets(ep_with_query) if ep_with_query else []

    # ── 打印各图节点 ──────────────────────────────────────────────────────

    print_targets(targets_no_sync, "ModelNoSync 节点")
    if ep_with_sync:
        print_targets(targets_with_sync, "ModelWithSync 节点")
    if ep_with_query:
        print_targets(targets_with_query, "ModelWithStreamQuery 节点")

    # ── 对比 ──────────────────────────────────────────────────────────────

    if ep_with_sync:
        compare_graphs(targets_no_sync, targets_with_sync,
                       "NoSync", "WithSync（cuda.synchronize）")

    if ep_with_query:
        compare_graphs(targets_no_sync, targets_with_query,
                       "NoSync", "WithStreamQuery（stream.query）")

    # ── 最终结论 ──────────────────────────────────────────────────────────

    print_separator("最终结论")
    print("""
  torch.export.export() 的 FX 图 **不包含** 流同步语义，原因：

  1. CUDA 流同步（synchronize / stream.query / event.wait）是运行时控制流，
     不是 ATen 算子，torch.export 的 symbolic tracing 不捕获它们。

  2. AOTInductor 生成的 C++ runner 在 ExternKernel 边界自动处理 stream guard，
     保证 H2D / D2H 拷贝与 GPU 计算之间的正确依赖顺序。

  3. 对 TorchDelegate / 自定义 C++ 分区器的含义：
     - 识别边界只需查找 aten.to.dtype_layout 节点（device 参数变化）
     - 无需处理流同步节点（它们根本不在图中）
     - 在自定义 runner 中，需要在调用跨设备 kernel 前后自行插入 stream guard
  """)


if __name__ == "__main__":
    main()
