import torch

from .base import NodeIR, NodeIRConverter

_OP_MAP: dict[object, NodeIR] = {
    torch.ops.aten.mm.default: NodeIR("MatMulV2", {"transpose_x1": False, "transpose_x2": False}),
    torch.ops.aten.add.Tensor: NodeIR("Add", {}),
    torch.ops.aten.abs.default: NodeIR("Abs", {}),
}


class AscendGEStubConverter(NodeIRConverter):
    def is_node_supported(self, node: torch.fx.Node) -> bool:
        return node.op == "call_function" and node.target in _OP_MAP

    def convert_node(self, node: torch.fx.Node) -> NodeIR | None:
        if node.op != "call_function":
            return None
        return _OP_MAP.get(node.target)
