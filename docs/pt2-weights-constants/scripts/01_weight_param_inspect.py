"""
01_weight_param_inspect.py — 分析 nn.Parameter（权重）在导出图中的结构

验证目标：
  - 定义含 nn.Parameter 的模型（Linear 层）
  - 分别在 CPU 和 GPU 设备上导出
  - 打印 ExportedProgram.graph 节点，标注 weight 节点特征
  - 输出: 每个 weight 节点的 op, target, name, meta.val

运行：
  python docs/pt2-weights-constants/scripts/01_weight_param_inspect.py
  （无 GPU 也可运行 CPU-only 分支）

输出：
  控制台打印 weight 节点详情
"""

import torch
import torch.export


def print_separator(title: str) -> None:
    width = 72
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


class WeightModelCPU(torch.nn.Module):
    """纯 CPU 模型，含 weight parameter."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class WeightModelGPU(torch.nn.Module):
    """跨设备模型：CPU 权重 → GPU 计算.

    注意：在 PyTorch 2.10 中，torch.export 不允许跨设备 traced 模型
    （weight 在 CPU、input 在 GPU），即使 strict=False 也不行。
    这里展示这一限制及 fallback 处理。
    """

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        out_gpu = out.cuda()
        return torch.relu(out_gpu)


class WeightModelGPUPreloaded(torch.nn.Module):
    """将权重预先加载到 GPU 的模型 — 可以成功导出."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(8, 4)
        # 将权重移到 GPU
        self.linear.weight.data = self.linear.weight.data.cuda()
        self.linear.bias.data = self.linear.bias.data.cuda()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        return torch.relu(out)


def print_graph_nodes(ep: torch.export.ExportedProgram, label: str) -> None:
    """打印图中的所有节点（更全面的分析）."""

    print_separator(f"图节点分析：{label}")

    graph = ep.graph

    print(f"\n  {'#':3s} {'名称':30s} {'op':15s} {'target':40s}  {'meta.val device'}")
    print("  " + "-" * 110)

    for i, node in enumerate(graph.nodes):
        name = str(node.name)[:29]
        op = str(node.op)[:14]
        target = str(node.target)[:39]
        val = node.meta.get("val")
        device = str(val.device) if val is not None else "N/A"
        print(f"  {i:3d} {name:30s} {op:15s} {target:40s}  {device}")

    # 按 op 类型统计
    print(f"\n  节点类型统计：")
    op_counts: dict[str, int] = {}
    for node in graph.nodes:
        op_counts[node.op] = op_counts.get(node.op, 0) + 1
    for op, count in sorted(op_counts.items()):
        print(f"    {op}: {count}")


def main() -> None:
    print(f"PyTorch 版本：{torch.__version__}")

    if torch.cuda.is_available():
        print("[INFO] 检测到 CUDA GPU，运行跨设备分支。")

        # --- CPU 导出 ---
        model_cpu = WeightModelCPU()
        x = torch.randn(4, 8)
        print_separator("导出 WeightModelCPU（纯 CPU）")
        print(f"  weight device: {next(model_cpu.parameters()).device}")
        ep_cpu = torch.export.export(model_cpu, (x,))
        print_graph_nodes(ep_cpu, "WeightModelCPU (CPU)")

        # --- GPU 预加载权重模型 ---
        model_gpu_pre = WeightModelGPUPreloaded()
        x_gpu = torch.randn(4, 8).cuda()
        print_separator("导出 WeightModelGPUPreloaded（GPU 预加载权重）")
        print(f"  weight device: {next(model_gpu_pre.parameters()).device}")
        print(f"  输入 device:   {x_gpu.device}")
        ep_gpu_pre = torch.export.export(model_gpu_pre, (x_gpu,))
        print_graph_nodes(ep_gpu_pre, "WeightModelGPUPreloaded (GPU)")

        # --- 跨设备混合场景（会失败，记录该限制）---
        print_separator("跨设备混合场景（CPU weight + GPU input）— 预期失败")
        model_gpu = WeightModelGPU()
        print(f"  weight device: {next(model_gpu.parameters()).device}")
        print(f"  尝试导出...")
        try:
            ep = torch.export.export(model_gpu, (x_gpu,), strict=False)
            print_graph_nodes(ep, "WeightModelGPU (strict=False)")
        except Exception as exc:
            print(f"  [预期失败] torch.export 在 CPU 权重 + GPU 输入场景下无法完成 tracing：")
            print(f"    错误类型: {type(exc).__name__}")
            err_str = str(exc)
            if "Unhandled FakeTensor Device Propagation" in err_str:
                print(f"    原因: FakeTensor 设备传播冲突（aten.mm.default 发现 cuda:0 vs cpu）")
                print(f"    含义: torch.export 2.10 不允许在同一 op 内混用不同设备的 tensor")
                print(f"    解决方案: 需先将权重移到 GPU，或使用 strict=False + 手动处理 H2D 拷贝")

        print_separator("CPU vs GPU 权重节点对比")
        print("  结论：")
        print("    1. 纯 CPU 场景：weight 通过 placeholder 节点传入（参数作为输入）")
        print("    2. GPU 预加载权重场景：weight 同样作为 placeholder，device=cuda")
        print("    3. CPU 权重 + GPU 输入：torch.export 拒绝 tracing（设备传播冲突）")
        print("    4. PyTorch 2.10 需要先将权重移到目标设备再导出")
        print("    5. 注意：get_attr 节点不出现，参数通过 placeholder 方式传入 graph")

    else:
        print("[INFO] 未检测到 CUDA，运行 CPU-only 分支。")

        model_cpu = WeightModelCPU()
        x = torch.randn(4, 8)
        print_separator("导出 WeightModelCPU（纯 CPU）")
        print(f"  weight device: {next(model_cpu.parameters()).device}")
        ep_cpu = torch.export.export(model_cpu, (x,))
        print_graph_nodes(ep_cpu, "WeightModelCPU (CPU)")

        print_separator("完整 Graph Readable 输出（WeightModelCPU）")
        print(ep_cpu.graph.print_readable())


if __name__ == "__main__":
    main()
