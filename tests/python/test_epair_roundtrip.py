import json
import os
import tempfile

import torch
import pytest

from torch_delegate import export_to_epair, load_epair
from torch_delegate.epair.schema import EpairContents, EpairManifest


class SupportedModel(torch.nn.Module):
    """Only uses operators supported by AscendGEStubConverter."""

    def forward(self, x, y):
        z = torch.mm(x, y)
        return torch.abs(z)


class MixedModel(torch.nn.Module):
    """Uses both supported and unsupported operators."""

    def forward(self, x, y):
        z = torch.mm(x, y)
        return torch.relu(z)


@pytest.fixture(scope="module")
def epair_contents():
    model = SupportedModel()
    x = torch.randn(4, 4)
    y = torch.randn(4, 4)
    ep = torch.export.export(model, (x, y))
    with tempfile.NamedTemporaryFile(suffix=".epair", delete=False) as f:
        path = f.name
    try:
        export_to_epair(ep, path)
        yield load_epair(path)
    finally:
        os.unlink(path)


@pytest.fixture(scope="module")
def mixed_epair_contents():
    model = MixedModel()
    x = torch.randn(4, 4)
    y = torch.randn(4, 4)
    ep = torch.export.export(model, (x, y))
    with tempfile.NamedTemporaryFile(suffix=".epair", delete=False) as f:
        path = f.name
    try:
        export_to_epair(ep, path)
        yield load_epair(path)
    finally:
        os.unlink(path)


def test_manifest_fields(epair_contents: EpairContents):
    m = epair_contents.manifest
    assert m.version == 1
    assert m.backend_name == "ascend_ge"
    assert m.total_nodes > 0
    assert m.converted_nodes <= m.total_nodes


def test_ascend_ir_injected(epair_contents: EpairContents):
    nodes = epair_contents.ep_json["graph_module"]["graph"]["nodes"]
    assert any("ascend_ir" in node for node in nodes)


def test_ascend_ir_schema(epair_contents: EpairContents):
    nodes = epair_contents.ep_json["graph_module"]["graph"]["nodes"]
    for node in nodes:
        if "ascend_ir" in node:
            ir = node["ascend_ir"]
            assert isinstance(ir["op_type"], str)
            assert isinstance(ir["attrs"], dict)


def test_unsupported_node_no_ascend_ir(mixed_epair_contents: EpairContents):
    nodes = mixed_epair_contents.ep_json["graph_module"]["graph"]["nodes"]
    for node in nodes:
        # relu is not in the stub map; its serial node must not have ascend_ir
        target = node.get("target", "")
        if "relu" in target:
            assert "ascend_ir" not in node


def test_roundtrip_via_api():
    model = SupportedModel()
    x = torch.randn(2, 4)
    y = torch.randn(4, 2)
    ep = torch.export.export(model, (x, y))
    with tempfile.NamedTemporaryFile(suffix=".epair", delete=False) as f:
        path = f.name
    try:
        export_to_epair(ep, path)
        contents = load_epair(path)
        assert isinstance(contents, EpairContents)
        assert isinstance(contents.manifest, EpairManifest)
        assert contents.manifest.version == 1
        assert "graph_module" in contents.ep_json
    finally:
        os.unlink(path)
