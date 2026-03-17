"""
02_pt2_json_dump.py — 解压 .pt2 / .epair，直接查看 model.json

验证目标：
  - 将跨设备模型保存为 .pt2 文件
  - 用 zipfile 解包，读取内部 model.json（或等价的 serialized_exported_program）
  - 遍历所有节点，输出 target + device 相关参数
  - 标注 H2D / D2H 节点

运行：
  python docs/aoti-hetero/scripts/02_pt2_json_dump.py
  （无 GPU 也可运行 CPU-only 分支）

输出文件（临时）：
  /tmp/hetero_model.pt2
"""

import json
import os
import sys
import tempfile
import zipfile

import torch
import torch.export


# ── 1. 模型定义（同脚本 01）────────────────────────────────────────────────

class HeteroModel(torch.nn.Module):
    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        out_cpu = torch.mm(x, w)
        out_gpu = out_cpu.cuda()
        out_relu = torch.relu(out_gpu)
        out_back = out_relu.cpu()
        return out_back


class CpuOnlyModel(torch.nn.Module):
    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return torch.relu(torch.mm(x, w))


# ── 2. 工具函数 ─────────────────────────────────────────────────────────────

def print_separator(title: str) -> None:
    width = 72
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def is_device_transfer_node(node_dict: dict) -> tuple[bool, str]:
    """
    判断一个 JSON 节点是否是 H2D 或 D2H 搬运节点。
    返回 (bool, label)。
    """
    target = node_dict.get("target", "") or ""
    op = node_dict.get("op", "") or ""

    # 检查 target 名称
    boundary_targets = {
        "aten.to.dtype_layout",
        "aten._to_copy.default",
        "aten.copy_.default",
        "aten.to.device",
        "aten.to.dtype",
    }
    if target in boundary_targets:
        # 进一步分析参数以区分 H2D / D2H
        args = node_dict.get("args", [])
        kwargs = node_dict.get("kwargs", {}) or {}
        device_str = str(kwargs.get("device", "")).lower()
        if "cuda" in device_str or "cuda" in str(args).lower():
            return True, "H2D"
        if "cpu" in device_str or "cpu" in str(args).lower():
            return True, "D2H"
        return True, "DEVICE_XFER"

    # 宽泛匹配
    if any(kw in target.lower() for kw in ("_to_copy", ".cuda", ".cpu")):
        return True, "DEVICE_XFER"

    return False, ""


def walk_json_nodes(data: dict | list, depth: int = 0) -> list[dict]:
    """
    递归遍历 JSON，收集所有具有 'op' + 'target' 字段的节点（FX 图节点）。
    """
    nodes = []
    if isinstance(data, dict):
        if "op" in data and "target" in data:
            nodes.append(data)
        for v in data.values():
            nodes.extend(walk_json_nodes(v, depth + 1))
    elif isinstance(data, list):
        for item in data:
            nodes.extend(walk_json_nodes(item, depth + 1))
    return nodes


def dump_pt2_contents(pt2_path: str) -> None:
    """解压 .pt2 并打印 JSON 内容摘要。"""

    print_separator(f"解压文件：{pt2_path}")

    with zipfile.ZipFile(pt2_path, "r") as zf:
        names = zf.namelist()
        print(f"  包含文件（共 {len(names)} 个）：")
        for n in names:
            info = zf.getinfo(n)
            print(f"    {n:55s}  {info.file_size:8d} bytes")

        # 找到 JSON 文件（可能是 model.json 或 serialized_exported_program.json）
        json_candidates = [n for n in names if n.endswith(".json")]
        if not json_candidates:
            print("\n  [WARNING] 未找到 JSON 文件，可能是旧版 .pt2 格式（pickle）。")
            return

        for json_name in json_candidates:
            print_separator(f"JSON 文件：{json_name}")
            raw = zf.read(json_name).decode("utf-8")
            data = json.loads(raw)
            dump_graph_nodes(data, json_name)


def dump_graph_nodes(data: dict, source_name: str) -> None:
    """从解析后的 JSON 中提取并打印 FX 图节点。"""

    # 尝试直接路径访问
    graph_module = data.get("graph_module", {})
    graph = graph_module.get("graph", {})
    nodes = graph.get("nodes", [])

    if not nodes:
        # 尝试递归搜索
        nodes = walk_json_nodes(data)

    if not nodes:
        print(f"  [INFO] 未在 {source_name} 中找到 FX 图节点（可能是 pickle 格式）。")
        print(f"  数据结构顶层键：{list(data.keys())[:10]}")
        return

    print(f"\n  共找到 {len(nodes)} 个图节点\n")
    print(f"  {'名称':30s} {'op':12s} {'target':45s} {'设备参数':20s}  {'标注'}")
    print("  " + "-" * 115)

    h2d_count = 0
    d2h_count = 0

    for node in nodes:
        name = str(node.get("name", ""))[:29]
        op = str(node.get("op", ""))[:11]
        target = str(node.get("target", ""))[:44]
        kwargs = node.get("kwargs", {}) or {}
        device_param = str(kwargs.get("device", ""))[:19]

        is_xfer, label = is_device_transfer_node(node)
        note = f"<<< {label} >>>" if is_xfer else ""

        if label == "H2D":
            h2d_count += 1
        elif label == "D2H":
            d2h_count += 1

        print(f"  {name:30s} {op:12s} {target:45s} {device_param:20s}  {note}")

    print(f"\n  汇总：H2D 节点 = {h2d_count}，D2H 节点 = {d2h_count}")

    if h2d_count == 0 and d2h_count == 0:
        print("\n  [注意] 未发现明确的 H2D/D2H 节点。")
        print("  可能原因：")
        print("    1. 当前 PyTorch 版本将 .cuda()/.cpu() 表示为其他 target。")
        print("    2. 模型在 CPU-only 模式下导出（跳过了 CUDA 调用）。")
        print("    3. aten.to.dtype_layout 参数中 device 存储在 args 而非 kwargs。")
        # 打印包含 "to" 的节点供人工检查
        to_nodes = [n for n in nodes if "to" in str(n.get("target", "")).lower()]
        if to_nodes:
            print(f"\n  含有 'to' 的节点（{len(to_nodes)} 个）：")
            for n in to_nodes:
                print(f"    target={n.get('target')}  kwargs={n.get('kwargs')}  args={str(n.get('args', ''))[:80]}")


# ── 3. 主流程 ────────────────────────────────────────────────────────────────

def export_and_save(model, args, pt2_path: str) -> None:
    """导出模型并保存为 .pt2。"""
    print(f"\n[INFO] 导出模型 → {pt2_path}")
    try:
        ep = torch.export.export(model, args)
    except Exception as exc:
        print(f"[WARNING] strict=True 失败 ({exc})，尝试 strict=False …")
        ep = torch.export.export(model, args, strict=False)

    torch.export.save(ep, pt2_path)
    print(f"[INFO] 已保存，文件大小：{os.path.getsize(pt2_path):,} bytes")


def main() -> None:
    pt2_path = os.path.join(tempfile.gettempdir(), "hetero_model.pt2")

    if torch.cuda.is_available():
        print("[INFO] 检测到 CUDA GPU，使用跨设备模型。")
        model = HeteroModel()
        x = torch.randn(4, 8)
        w = torch.randn(8, 4)
        model_name = "HeteroModel（CPU mm → GPU relu）"
    else:
        print("[INFO] 未检测到 CUDA，使用 CPU-only 模型。")
        model = CpuOnlyModel()
        x = torch.randn(4, 8)
        w = torch.randn(8, 4)
        model_name = "CpuOnlyModel（纯 CPU）"

    print_separator(f"模型：{model_name}")
    print(f"PyTorch 版本：{torch.__version__}")

    # 导出 + 保存
    export_and_save(model, (x, w), pt2_path)

    # 检查 .pt2 内容
    dump_pt2_contents(pt2_path)

    # 清理临时文件
    try:
        os.remove(pt2_path)
        print(f"\n[INFO] 已删除临时文件：{pt2_path}")
    except OSError:
        pass


if __name__ == "__main__":
    main()
