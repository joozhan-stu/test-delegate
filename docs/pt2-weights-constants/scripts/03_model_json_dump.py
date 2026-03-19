"""
03_model_json_dump.py — 导出 .pt2 并解析 model.json 中的权重/常量结构

验证目标：
  - 复用 docs/aoti-hetero/scripts/02_pt2_json_dump.py 的模式
  - 专门针对 weight/constant 节点做解析
  - 对比 CPU/GPU 导出的 JSON 结构差异

运行：
  python docs/pt2-weights-constants/scripts/03_model_json_dump.py
  （无 GPU 也可运行 CPU-only 分支）

输出文件（临时）：
  /tmp/weight_model.pt2
  /tmp/constant_model.pt2
"""

import json
import os
import tempfile
import zipfile

import torch
import torch.export


def print_separator(title: str) -> None:
    width = 72
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


# ── 模型定义 ────────────────────────────────────────────────────────────────

class WeightModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class WeightModelGPU(torch.nn.Module):
    """权重预加载到 GPU 的模型."""
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(8, 4)
        self.linear.weight.data = self.linear.weight.data.cuda()
        self.linear.bias.data = self.linear.bias.data.cuda()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.linear(x))


class ConstantModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.const_tensor = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
        self.const_2d = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x + self.const_tensor.view(4, 1)
        z = torch.mm(y, self.const_2d)
        return torch.relu(z)


class ConstantModelGPU(torch.nn.Module):
    """常量预加载到 GPU 的模型."""
    def __init__(self) -> None:
        super().__init__()
        self.const_tensor = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32).cuda()
        self.const_2d = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=torch.float32).cuda()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x + self.const_tensor.view(4, 1)
        z = torch.mm(y, self.const_2d)
        return torch.relu(z)


# ── 工具函数 ────────────────────────────────────────────────────────────────

def dtype_int_to_str(dtype_int: int) -> str:
    """将 PyTorch dtype int 转换为字符串."""
    dtype_map = {
        0: "uint8", 1: "int8", 2: "int16", 3: "int32",
        4: "int64", 5: "float16", 6: "float32", 7: "float64",
        8: "complex32", 9: "complex64", 10: "complex128",
        11: "bool", 12: "qint8", 13: "quint8", 14: "qint32",
        15: "bfloat16", 99: "未定义"
    }
    return dtype_map.get(dtype_int, f"unknown({dtype_int})")


def dump_weights_config(zf: zipfile.ZipFile, prefix: str) -> None:
    """解析并打印 weights config."""
    try:
        raw = zf.read(f"{prefix}/data/weights/model_weights_config.json").decode("utf-8")
        data = json.loads(raw)
        config = data.get("config", {})
        print(f"\n  权重配置（{len(config)} 个参数）：")
        for name, info in config.items():
            is_param = info.get("is_param", False)
            path = info.get("path_name", "N/A")
            meta = info.get("tensor_meta", {})
            dtype_int = meta.get("dtype", 0)
            dtype_str = dtype_int_to_str(dtype_int)
            sizes = [dim.get("as_int", "?") for dim in meta.get("sizes", [])]
            device = meta.get("device", {})
            device_str = f"{device.get('type', '?')}:{device.get('index', '')}" if isinstance(device, dict) else str(device)
            print(f"    {name}: path={path}, is_param={is_param}, shape={sizes}, dtype={dtype_str}, device={device_str}")
    except KeyError:
        print(f"\n  权重配置：无（模型无权重）")


def dump_constants_config(zf: zipfile.ZipFile, prefix: str) -> None:
    """解析并打印 constants config."""
    try:
        raw = zf.read(f"{prefix}/data/constants/model_constants_config.json").decode("utf-8")
        data = json.loads(raw)
        config = data.get("config", {})
        print(f"\n  常量配置（{len(config)} 个常量）：")
        for name, info in config.items():
            path = info.get("path_name", "N/A")
            is_param = info.get("is_param", "N/A")
            meta = info.get("tensor_meta", {})
            dtype_int = meta.get("dtype", 0)
            dtype_str = dtype_int_to_str(dtype_int)
            sizes = [dim.get("as_int", "?") for dim in meta.get("sizes", [])]
            device = meta.get("device", {})
            device_str = f"{device.get('type', '?')}:{device.get('index', '')}" if isinstance(device, dict) else str(device)
            print(f"    {name}: path={path}, is_param={is_param}, shape={sizes}, dtype={dtype_str}, device={device_str}")
    except KeyError:
        print(f"\n  常量配置：无（模型无常量）")


def dump_model_json_graph(zf: zipfile.ZipFile, prefix: str) -> None:
    """解析并打印 model.json 中的图结构."""
    try:
        raw = zf.read(f"{prefix}/models/model.json").decode("utf-8")
        data = json.loads(raw)

        graph_module = data.get("graph_module", {})
        graph = graph_module.get("graph", {})
        nodes = graph.get("nodes", [])
        signature = graph_module.get("signature", {})
        input_specs = signature.get("input_specs", [])

        print(f"\n  图节点（共 {len(nodes)} 个）：")
        for node in nodes:
            target = node.get("target", "N/A")
            metadata = node.get("metadata", {})
            stack = metadata.get("stack_trace", "N/A")
            stack_short = stack.split("\n")[-1].strip() if stack else "N/A"
            print(f"    target={target}")
            print(f"      stack: {stack_short}")

        print(f"\n  输入规格（{len(input_specs)} 个）：")
        for spec in input_specs:
            if "parameter" in spec:
                param = spec["parameter"]
                arg_name = param.get("arg", {}).get("name", "N/A")
                param_name = param.get("parameter_name", "N/A")
                print(f"    [PARAMETER] name={arg_name}, param_name={param_name}")
            elif "user_input" in spec:
                user_input = spec["user_input"]
                arg_name = user_input.get("arg", {}).get("as_tensor", {}).get("name", "N/A")
                print(f"    [USER_INPUT] name={arg_name}")
            elif "tensor_constant" in spec:
                const = spec["tensor_constant"]
                arg_name = const.get("arg", {}).get("name", "N/A")
                const_name = const.get("tensor_constant_name", "N/A")
                print(f"    [TENSOR_CONSTANT] name={arg_name}, tensor_constant_name={const_name}")

    except KeyError as e:
        print(f"\n  [ERROR] 无法读取 model.json: {e}")


# ── 主流程 ────────────────────────────────────────────────────────────────

def export_and_save(model, args, pt2_path: str) -> None:
    """导出模型并保存为 .pt2."""
    print(f"\n[INFO] 导出模型 → {pt2_path}")
    try:
        ep = torch.export.export(model, args)
    except Exception as exc:
        print(f"[WARNING] strict=True 失败 ({exc})，尝试 strict=False …")
        ep = torch.export.export(model, args, strict=False)
    torch.export.save(ep, pt2_path)
    print(f"[INFO] 已保存，文件大小：{os.path.getsize(pt2_path):,} bytes")


def main() -> None:
    tmpdir = tempfile.gettempdir()

    if torch.cuda.is_available():
        print("[INFO] 检测到 CUDA GPU，运行 GPU 分支。")

        scenarios = [
            ("WeightModelCPU", WeightModel(), torch.randn(4, 8), "WeightModelCPU"),
            ("WeightModelGPU", WeightModelGPU(), torch.randn(4, 8).cuda(), "WeightModelGPU"),
            ("ConstantModelCPU", ConstantModel(), torch.randn(4, 4), "ConstantModelCPU"),
            ("ConstantModelGPU", ConstantModelGPU(), torch.randn(4, 4).cuda(), "ConstantModelGPU"),
        ]
    else:
        scenarios = [
            ("WeightModelCPU", WeightModel(), torch.randn(4, 8), "WeightModelCPU"),
            ("ConstantModelCPU", ConstantModel(), torch.randn(4, 4), "ConstantModelCPU"),
        ]

    for model_name, model, args_tensor, label in scenarios:
        print_separator(f"场景：{model_name}")
        try:
            pt2_path = os.path.join(tmpdir, f"{label}.pt2")
            export_and_save(model, (args_tensor,), pt2_path)

            with zipfile.ZipFile(pt2_path, "r") as zf:
                names = zf.namelist()
                print(f"\n  包含文件（共 {len(names)} 个）：")
                for n in names:
                    info = zf.getinfo(n)
                    print(f"    {n:60s}  {info.file_size:8d} bytes")

                dump_weights_config(zf, label)
                dump_constants_config(zf, label)
                dump_model_json_graph(zf, label)

        except Exception as exc:
            print(f"  [ERROR] 处理失败: {exc}")
        finally:
            try:
                os.remove(pt2_path)
            except OSError:
                pass

    print_separator("CPU vs GPU JSON 结构差异汇总")
    print("""
  分析维度：
    1. model_weights_config.json：是否包含 weight/bias？is_param=true？
    2. tensor_meta.device：权重在 CPU 还是 GPU？
    3. input_specs：参数在 signature 中如何描述？
    4. tensor_values：图中 tensor 的 device 信息

  关键发现：
    - torch.export 2.10 将权重存储在 data/weights/ 目录下的二进制文件
    - model_weights_config.json 描述每个权重的元信息（is_param=true 表示参数）
    - graph 中的 placeholder 输入通过 input_specs 中的 parameter 描述
    - 常量（非参数）存储在 data/constants/ 目录
    - model_constants_config.json 中 is_param=false 表示非参数
    - device 信息在 tensor_meta.device 中以 {type: "cpu", index: null} 格式存储
""")


if __name__ == "__main__":
    main()
