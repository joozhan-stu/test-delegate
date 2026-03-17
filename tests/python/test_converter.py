import torch
import pytest

from torch_delegate.converter.base import NodeIR
from torch_delegate.converter.stub import AscendGEStubConverter


def _get_call_function_nodes(ep) -> dict[str, torch.fx.Node]:
    return {
        node.name: node
        for node in ep.graph.nodes
        if node.op == "call_function"
    }


class MmModel(torch.nn.Module):
    def forward(self, x, y):
        return torch.mm(x, y)


class AddModel(torch.nn.Module):
    def forward(self, x, y):
        return torch.add(x, y)


class AbsModel(torch.nn.Module):
    def forward(self, x):
        return torch.abs(x)


class ReluModel(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x)


@pytest.fixture
def converter():
    return AscendGEStubConverter()


@pytest.fixture
def mm_node():
    x = torch.randn(2, 4)
    y = torch.randn(4, 2)
    ep = torch.export.export(MmModel(), (x, y))
    nodes = _get_call_function_nodes(ep)
    assert len(nodes) >= 1
    return next(n for n in nodes.values() if n.target == torch.ops.aten.mm.default)


@pytest.fixture
def add_node():
    x = torch.randn(2, 2)
    y = torch.randn(2, 2)
    ep = torch.export.export(AddModel(), (x, y))
    nodes = _get_call_function_nodes(ep)
    return next(n for n in nodes.values() if n.target == torch.ops.aten.add.Tensor)


@pytest.fixture
def abs_node():
    x = torch.randn(2, 2)
    ep = torch.export.export(AbsModel(), (x,))
    nodes = _get_call_function_nodes(ep)
    return next(n for n in nodes.values() if n.target == torch.ops.aten.abs.default)


@pytest.fixture
def relu_node():
    x = torch.randn(2, 2)
    ep = torch.export.export(ReluModel(), (x,))
    nodes = _get_call_function_nodes(ep)
    return next(iter(nodes.values()))


def test_mm_returns_matmulv2(converter, mm_node):
    result = converter.convert_node(mm_node)
    assert result == NodeIR("MatMulV2", {"transpose_x1": False, "transpose_x2": False})


def test_add_returns_add(converter, add_node):
    result = converter.convert_node(add_node)
    assert result == NodeIR("Add", {})


def test_abs_returns_abs(converter, abs_node):
    result = converter.convert_node(abs_node)
    assert result == NodeIR("Abs", {})


def test_unsupported_returns_none(converter, relu_node):
    result = converter.convert_node(relu_node)
    assert result is None


def test_is_node_supported_true(converter, mm_node):
    assert converter.is_node_supported(mm_node) is True


def test_is_node_supported_false(converter, relu_node):
    assert converter.is_node_supported(relu_node) is False


def test_idempotent(converter, mm_node):
    result1 = converter.convert_node(mm_node)
    result2 = converter.convert_node(mm_node)
    assert result1 == result2
