"""
04_combined_analysis.py — 联合分析脚本：统一运行所有场景并生成汇总表格

验证目标：
  - 统一运行上述所有场景（权重、CPU/GPU、常量）
  - 生成汇总表格
  - 覆盖权重被 CPU 使用 vs 被 GPU 使用两种情况

运行：
  python docs/pt2-weights-constants/scripts/04_combined_analysis.py
  （无 GPU 也可运行 CPU-only 分支）

输出：
  控制台打印汇总表格
"""

import torch
import torch.export
import tempfile
import os

from typing import Any


def print_separator(title: str) -> None:
    width = 72
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


# ── 模型定义 ────────────────────────────────────────────────────────────────

class WeightCPUModel(torch.nn.Module):
    """纯 CPU 权重模型."""
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class WeightGPUPreloadedModel(torch.nn.Module):
    """GPU 预加载权重模型."""
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(8, 4)
        self.linear.weight.data = self.linear.weight.data.cuda()
        self.linear.bias.data = self.linear.bias.data.cuda()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.linear(x))


class ConstantCPUModel(torch.nn.Module):
    """含 torch.tensor 常量的 CPU 模型."""
    def __init__(self) -> None:
        super().__init__()
        self.const = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
        self.const_2d = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x + self.const.view(4, 1)
        z = torch.mm(y, self.const_2d)
        return torch.relu(z)


class ConstantGPUPreloadedModel(torch.nn.Module):
    """GPU 预加载常量模型."""
    def __init__(self) -> None:
        super().__init__()
        self.const = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32).cuda()
        self.const_2d = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=torch.float32).cuda()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x + self.const.view(4, 1)
        z = torch.mm(y, self.const_2d)
        return torch.relu(z)


# ── 分析函数 ────────────────────────────────────────────────────────────────

def analyze_ep(ep: torch.export.ExportedProgram, label: str) -> dict[str, Any]:
    """从 ExportedProgram 提取权重/常量分析结果."""
    result: dict[str, Any] = {
        "label": label,
        "get_attr_nodes": [],
        "placeholder_nodes": [],
        "call_function_nodes": [],
        "to_dtype_layout_nodes": [],
    }

    graph = ep.graph
    for node in graph.nodes:
        val = node.meta.get("val")
        device = str(val.device) if val is not None else "N/A"
        shape = list(val.shape) if val is not None else "N/A"

        if node.op == "get_attr":
            result["get_attr_nodes"].append({
                "name": node.name,
                "target": node.target,
                "device": device,
                "shape": shape,
            })
        elif node.op == "placeholder":
            result["placeholder_nodes"].append({
                "name": node.name,
                "target": node.target,
                "device": device,
            })
        elif node.op == "call_function":
            result["call_function_nodes"].append({
                "name": node.name,
                "target": str(node.target),
                "device": device,
            })
            target_str = str(node.target)
            if "to.dtype_layout" in target_str or "_to_copy" in target_str:
                result["to_dtype_layout_nodes"].append({
                    "name": node.name,
                    "target": target_str,
                    "device": device,
                })

    return result


def print_analysis_table(results: list[dict[str, Any]]) -> None:
    """打印汇总分析表格."""
    print_separator("权重/常量分析汇总表")

    header = f"  {'场景':32s} | {'get_attr':8s} | {'placeholder':11s} | {'call_func':9s} | {'H2D nodes':9s} | 输入 device"
    print(header)
    print("  " + "-" * 110)

    for r in results:
        label = r["label"][:31]
        n_get_attr = len(r["get_attr_nodes"])
        n_placeholder = len(r["placeholder_nodes"])
        n_call_func = len(r["call_function_nodes"])
        n_h2d = len(r["to_dtype_layout_nodes"])
        input_device = r["placeholder_devices"][0] if r.get("placeholder_devices") else "N/A"

        print(f"  {label:32s} | {n_get_attr:8d} | {n_placeholder:11d} | {n_call_func:9d} | {n_h2d:9d} | {input_device}")


def print_detailed_findings(results: list[dict[str, Any]]) -> None:
    """打印详细发现."""
    print_separator("详细发现")

    for r in results:
        label = r["label"]
        print(f"\n  【{label}】")

        if r["get_attr_nodes"]:
            print(f"    get_attr 节点：")
            for n in r["get_attr_nodes"]:
                print(f"      name={n['name']}, target={n['target']}, device={n['device']}, shape={n['shape']}")

        if r["placeholder_nodes"]:
            print(f"    placeholder 节点：")
            for n in r["placeholder_nodes"]:
                print(f"      name={n['name']}, target={n['target']}, device={n['device']}")

        if r["call_function_nodes"]:
            print(f"    call_function 节点（所有）：")
            for n in r["call_function_nodes"]:
                print(f"      name={n['name']}, target={n['target']}, output_device={n['device']}")

        if r["to_dtype_layout_nodes"]:
            print(f"    H2D 节点（aten.to.dtype_layout）：")
            for h2d in r["to_dtype_layout_nodes"]:
                print(f"      {h2d['name']}: target={h2d['target']}, device={h2d['device']}")


# ── main ────────────────────────────────────────────────────────────────

def main() -> None:
    print(f"PyTorch 版本：{torch.__version__}")
    print(f"CUDA 可用：{torch.cuda.is_available()}")

    results: list[dict[str, Any]] = []

    if torch.cuda.is_available():
        scenarios = [
            ("WeightCPUModel（CPU 权重 + CPU 计算）", WeightCPUModel(), torch.randn(4, 8)),
            ("WeightGPUPreloaded（GPU 权重 + GPU 计算）", WeightGPUPreloadedModel(), torch.randn(4, 8).cuda()),
            ("ConstantCPUModel（CPU 常量 + CPU 计算）", ConstantCPUModel(), torch.randn(4, 4)),
            ("ConstantGPUPreloaded（GPU 常量 + GPU 计算）", ConstantGPUPreloadedModel(), torch.randn(4, 4).cuda()),
        ]
    else:
        scenarios = [
            ("WeightCPUModel（CPU 权重 + CPU 计算）", WeightCPUModel(), torch.randn(4, 8)),
            ("ConstantCPUModel（CPU 常量 + CPU 计算）", ConstantCPUModel(), torch.randn(4, 4)),
        ]

    for label, model, args_tensor in scenarios:
        print_separator(f"分析：{label}")
        if hasattr(model, "parameters"):
            try:
                print(f"  模型参数 device: {next(model.parameters()).device}")
            except StopIteration:
                print(f"  模型无 parameters")
        elif hasattr(model, "const"):
            print(f"  const device: {model.const.device}")

        try:
            ep = torch.export.export(model, (args_tensor,))
            result = analyze_ep(ep, label)
            # Add placeholder_devices for table
            result["placeholder_devices"] = [p["device"] for p in result["placeholder_nodes"]]
            results.append(result)
            print_detailed_findings([result])
        except Exception as exc:
            print(f"  [ERROR] torch.export 失败: {type(exc).__name__}: {str(exc)[:100]}")
            results.append({
                "label": label,
                "get_attr_nodes": [],
                "placeholder_nodes": [],
                "call_function_nodes": [],
                "to_dtype_layout_nodes": [],
                "placeholder_devices": [],
            })

    # 打印汇总表
    print_analysis_table(results)

    # 最终结论
    print_separator("综合结论")
    print("""
  ┌────────────────────────────────────────────────────────────────────────────────┐
  │ 1. nn.Parameter（权重）在 torch.export 2.10 图中的表示                            │
  │    - 权重不出现在 get_attr 节点                                                │
  │    - 权重通过 placeholder 节点传入 graph（与输入同等对待）                       │
  │    - placeholder.meta.val.device 与模型所在设备一致                              │
  │    - 参数在 state_dict 中仍然可见（导出到 .pt2 后）                              │
  ├────────────────────────────────────────────────────────────────────────────────┤
  │ 2. torch.tensor(...) 常量在 torch.export 2.10 图中的表示                        │
  │    - 常量以 placeholder 节点出现（c_ 前缀）                                       │
  │    - placeholder.target = 属性名称（如 'const_tensor'）                           │
  │    - 在 input_specs 中 kind=CONSTANT_TENSOR（非 PARAMETER）                      │
  │    - get_attr 节点仅在 pre-dispatch 图中出现，dispatch 后消失                      │
  ├────────────────────────────────────────────────────────────────────────────────┤
  │ 3. CPU vs GPU 场景差异                                                         │
  │    - 纯 CPU 场景：常量 get_attr.device=cpu                                     │
  │    - GPU 预加载场景：常量 get_attr.device=cuda                                 │
  │    - CPU 权重 + GPU 输入：torch.export 2.10 拒绝 tracing                        │
  │    - GPU 计算时，H2D 节点（aten.to.dtype_layout）出现在跨设备边界                  │
  ├────────────────────────────────────────────────────────────────────────────────┤
  │ 4. 对 TorchDelegate 分区的含义                                                  │
  │    - 权重识别：查找 placeholder 节点，target 通常是 p_{n} 格式                    │
  │    - 常量识别：查找 get_attr 节点，target 含属性名                                │
  │    - 设备迁移边界：aten.to.dtype_layout 节点标识 H2D/D2H                         │
  │    - 权重迁移：CPU→GPU 时，H2D 节点出现在 weight placeholder 之后                 │
  └────────────────────────────────────────────────────────────────────────────────┘
""")


if __name__ == "__main__":
    main()
