"""
02_constant_tensor_inspect.py — 分析 torch.tensor 常量在导出图中的结构

验证目标：
  - 定义含 torch.tensor(...) 常量（非 Parameter）的模型
  - 分别在 CPU 和 GPU 场景下导出
  - 分析常量如何进入 graph（placeholder vs constant nodes）
  - 对比 Parameter vs raw constant 的表示差异

运行：
  python docs/pt2-weights-constants/scripts/02_constant_tensor_inspect.py
  （无 GPU 也可运行 CPU-only 分支）
"""

import torch
import torch.export


def print_separator(title: str) -> None:
    width = 72
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


class ConstantModelCPU(torch.nn.Module):
    """含 torch.tensor 常量的 CPU 模型."""

    def __init__(self) -> None:
        super().__init__()
        # 非 Parameter 常量 - 在 __init__ 中定义为 class 属性（成为 buffer）
        self.const_tensor = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
        self.const_2d = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [4, 4], const_2d: [4, 2]
        y = x + self.const_tensor.view(4, 1)  # broadcast
        z = torch.mm(y, self.const_2d)  # [4, 4] @ [4, 2] = [4, 2]
        return torch.relu(z)


class ConstantModelGPUPreloaded(torch.nn.Module):
    """常量预先放在 GPU 上的模型（可成功导出）."""

    def __init__(self) -> None:
        super().__init__()
        self.const_tensor = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32).cuda()
        self.const_2d = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=torch.float32).cuda()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x + self.const_tensor.view(4, 1)
        z = torch.mm(y, self.const_2d)
        return torch.relu(z)


class ConstantModelMixedDevice(torch.nn.Module):
    """CPU 常量 + GPU 计算混合模型（展示 torch.export 限制）."""

    def __init__(self) -> None:
        super().__init__()
        self.const_tensor = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x + self.const_tensor.view(4, 1)
        y_gpu = y.cuda()
        return torch.relu(y_gpu)


def print_graph_nodes(ep: torch.export.ExportedProgram, label: str) -> None:
    """打印图中所有节点."""

    print_separator(f"节点分析：{label}")

    graph = ep.graph
    nodes_by_op: dict[str, list] = {}

    for node in graph.nodes:
        op = node.op
        if op not in nodes_by_op:
            nodes_by_op[op] = []
        val = node.meta.get("val")
        device = str(val.device) if val is not None else "N/A"
        shape = str(list(val.shape)) if val is not None else "N/A"
        nodes_by_op[op].append({
            "name": node.name,
            "target": node.target,
            "device": device,
            "shape": shape,
        })

    for op, nodes in sorted(nodes_by_op.items()):
        print(f"\n  [{op}] ({len(nodes)} 个节点)")
        for n in nodes:
            print(f"    name={n['name']}, target={n['target']}, device={n['device']}, shape={n['shape']}")

    # 打印 graph readable
    print(f"\n  Graph readable 片段：")
    readable = ep.graph.print_readable()
    lines = readable.split("\n")
    for line in lines[:50]:
        print(f"    {line}")


def main() -> None:
    print(f"PyTorch 版本：{torch.__version__}")

    if torch.cuda.is_available():
        print("[INFO] 检测到 CUDA GPU，运行 GPU 分支。")

        # CPU 常量 + CPU 计算
        model_cpu = ConstantModelCPU()
        x = torch.randn(4, 4)
        print_separator("导出 ConstantModelCPU")
        print(f"  const_tensor device: {model_cpu.const_tensor.device}")
        print(f"  const_2d device:     {model_cpu.const_2d.device}")
        try:
            ep_cpu = torch.export.export(model_cpu, (x,))
            print_graph_nodes(ep_cpu, "ConstantModelCPU")
        except Exception as exc:
            print(f"  [ERROR] 导出失败: {exc}")

        # GPU 预加载常量
        model_gpu_pre = ConstantModelGPUPreloaded()
        x_gpu = torch.randn(4, 4).cuda()
        print_separator("导出 ConstantModelGPUPreloaded（GPU 常量）")
        print(f"  const_tensor device: {model_gpu_pre.const_tensor.device}")
        print(f"  const_2d device:     {model_gpu_pre.const_2d.device}")
        print(f"  输入 device:         {x_gpu.device}")
        try:
            ep_gpu_pre = torch.export.export(model_gpu_pre, (x_gpu,))
            print_graph_nodes(ep_gpu_pre, "ConstantModelGPUPreloaded")
        except Exception as exc:
            print(f"  [ERROR] 导出失败: {exc}")

        # CPU 常量 + GPU 计算（展示限制）
        print_separator("CPU 常量 + GPU 计算混合场景 — 预期行为")
        model_mixed = ConstantModelMixedDevice()
        print(f"  const_tensor device: {model_mixed.const_tensor.device}")
        try:
            ep_mixed = torch.export.export(model_mixed, (x_gpu,), strict=False)
            print_graph_nodes(ep_mixed, "ConstantModelMixedDevice (strict=False)")
        except Exception as exc:
            print(f"  [预期行为] torch.export 对混合设备 tracing 的限制：")
            print(f"    错误类型: {type(exc).__name__}")
            if "Unhandled FakeTensor Device Propagation" in str(exc):
                print(f"    原因: CPU buffer + GPU input 导致 aten.add.Tensor 设备冲突")
                print(f"    含义: torch.export 2.10 不允许 add 操作中 input 在 GPU 而 buffer 在 CPU")

        print_separator("CPU vs GPU 常量节点对比结论")
        print("  结论：")
        print("    1. torch.tensor(...) 常量以 placeholder 节点出现（c_ 前缀，如 c_const_tensor）")
        print("    2. 常量在模型中作为 buffer（非 Parameter）通过 self.name 访问")
        print("    3. GPU 预加载场景：placeholder 节点输出 device=cuda")
        print("    4. CPU 常量 + GPU 计算：torch.export 拒绝 tracing（设备传播冲突）")
        print("    5. 常量与权重都作为 placeholder 节点，区别在于 is_param 字段和命名前缀（p_ vs c_）")

    else:
        print("[INFO] 未检测到 CUDA，运行 CPU-only 分支。")

        model_cpu = ConstantModelCPU()
        x = torch.randn(4, 4)
        print_separator("导出 ConstantModelCPU")
        print(f"  const_tensor device: {model_cpu.const_tensor.device}")
        print(f"  const_2d device:     {model_cpu.const_2d.device}")
        try:
            ep_cpu = torch.export.export(model_cpu, (x,))
            print_graph_nodes(ep_cpu, "ConstantModelCPU")
        except Exception as exc:
            print(f"  [ERROR] 导出失败: {exc}")


if __name__ == "__main__":
    main()
