#!/usr/bin/env python3
"""
Generate .epair test fixtures for the C++ unit tests.

Produces files in build/tests/cpp/fixtures/ (by default):
  all_npu.epair         — mm + abs, both nodes have ascend_ir (all NPU)
  mixed.epair           — mm (NPU) + relu (CPU), two segments
  all_cpu.epair         — relu + relu, no ascend_ir (all CPU)
  empty_compute.epair   — identity f(x)=x, no compute nodes (only placeholder/output)
  npu_cpu_npu.epair     — abs (NPU) + relu (CPU) + abs (NPU), three alternating segments
  shared_input.epair    — mm (NPU) + relu (CPU), both consume the same graph input "x"
  non_adjacent.epair    — mm (NPU) + relu (CPU) + abs (NPU), unit 0 output consumed by unit 2
  no_model_json.epair   — valid epair structure but missing models/model.json entry

Run from the repository root:
    python tests/cpp/gen_fixtures.py
    python tests/cpp/gen_fixtures.py --output-dir /path/to/build/tests/cpp/fixtures
"""

import argparse
import dataclasses
import json
import os
import sys

# Ensure the package is importable when run from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from torch.export.pt2_archive import PT2ArchiveWriter
from torch_delegate import export_to_epair

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIXTURES_DIR = os.path.join(_REPO_ROOT, "build", "tests", "cpp", "fixtures")

# ---------------------------------------------------------------------------
# Minimal manifest written into every fixture so EpairArchiveReader can open
# the file without issues (model.json presence is checked separately).
# ---------------------------------------------------------------------------
_MANIFEST_PATH = "epair_manifest.json"


def _write_manifest(writer: PT2ArchiveWriter, total_nodes: int = 0, converted: int = 0) -> None:
    manifest = {
        "version": 1,
        "backend_name": "ascend_ge",
        "total_nodes": total_nodes,
        "converted_nodes": converted,
    }
    writer.write_string(_MANIFEST_PATH, json.dumps(manifest))


# ---------------------------------------------------------------------------
# Helpers: build minimal EP JSON dicts without a real ExportedProgram
# ---------------------------------------------------------------------------

def _node(target: str, inputs: list, outputs: list, ascend_ir: dict | None = None) -> dict:
    """Build a single EP JSON node dict."""
    n: dict = {"target": target, "inputs": inputs, "outputs": outputs}
    if ascend_ir is not None:
        n["ascend_ir"] = ascend_ir
    return n


def _as_tensor(name: str) -> dict:
    return {"as_tensor": {"name": name}}


def _ep_json(graph_inputs: list[str], graph_outputs: list[str], nodes: list[dict]) -> dict:
    """Wrap nodes into the EP JSON envelope."""
    return {
        "graph_module": {
            "graph": {
                "inputs":  [_as_tensor(n) for n in graph_inputs],
                "outputs": [_as_tensor(n) for n in graph_outputs],
                "nodes":   nodes,
            }
        }
    }


def _arg(name: str, tensor_name: str) -> dict:
    """Build an ARG-kind input referencing a tensor."""
    return {"name": name, "arg": _as_tensor(tensor_name), "kind": "ARG"}


# ---------------------------------------------------------------------------
# Models for torch-export-based fixtures (unchanged)
# ---------------------------------------------------------------------------

class AllNpuModel(torch.nn.Module):
    """mm + abs — both ops are in the stub converter map."""
    def forward(self, x, y):
        z = torch.mm(x, y)
        return torch.abs(z)


class MixedModel(torch.nn.Module):
    """mm (NPU) + relu (CPU) — relu is NOT in the stub converter map."""
    def forward(self, x, y):
        z = torch.mm(x, y)
        return torch.relu(z)


class AllCpuModel(torch.nn.Module):
    """relu + relu — neither op is in the stub converter map."""
    def forward(self, x):
        z = torch.relu(x)
        return torch.relu(z)


# ---------------------------------------------------------------------------
# Fixtures generated from real torch.export (existing three)
# ---------------------------------------------------------------------------

def gen_torch_export_fixtures() -> None:
    x = torch.randn(4, 4)
    y = torch.randn(4, 4)

    model = AllNpuModel()
    ep = torch.export.export(model, (x, y))
    export_to_epair(ep, os.path.join(FIXTURES_DIR, "all_npu.epair"))
    print("Generated: all_npu.epair")

    model = MixedModel()
    ep = torch.export.export(model, (x, y))
    export_to_epair(ep, os.path.join(FIXTURES_DIR, "mixed.epair"))
    print("Generated: mixed.epair")

    model = AllCpuModel()
    ep = torch.export.export(model, (x,))
    export_to_epair(ep, os.path.join(FIXTURES_DIR, "all_cpu.epair"))
    print("Generated: all_cpu.epair")


# ---------------------------------------------------------------------------
# Fixtures built from hand-crafted EP JSON (new)
# ---------------------------------------------------------------------------

def gen_empty_compute() -> None:
    """No compute nodes — only placeholder and output are present in the graph.
    The model.json has a graph with zero nodes in the 'nodes' array.
    GraphPartitioner must produce an empty execution_units list with EMPTY_GRAPH warning.
    """
    ep_json_dict = _ep_json(
        graph_inputs=["x"],
        graph_outputs=["x"],
        nodes=[],
    )
    out = os.path.join(FIXTURES_DIR, "empty_compute.epair")
    with PT2ArchiveWriter(out) as writer:
        writer.write_string("models/model.json", json.dumps(ep_json_dict))
        _write_manifest(writer)
    print("Generated: empty_compute.epair")


def gen_npu_cpu_npu() -> None:
    """Three nodes in NPU→CPU→NPU order.
    abs_1 (NPU) → relu_1 (CPU) → abs_2 (NPU)
    Produces 3 ExecutionUnits alternating device.
    """
    nodes = [
        _node(
            "torch.ops.aten.abs.default",
            inputs=[_arg("x", "x")],
            outputs=[_as_tensor("abs_1")],
            ascend_ir={"op_type": "Abs", "attrs": {}},
        ),
        _node(
            "torch.ops.aten.relu.default",
            inputs=[_arg("self", "abs_1")],
            outputs=[_as_tensor("relu_1")],
            # No ascend_ir → CPU
        ),
        _node(
            "torch.ops.aten.abs.default",
            inputs=[_arg("self", "relu_1")],
            outputs=[_as_tensor("abs_2")],
            ascend_ir={"op_type": "Abs", "attrs": {}},
        ),
    ]
    ep_json_dict = _ep_json(["x"], ["abs_2"], nodes)
    out = os.path.join(FIXTURES_DIR, "npu_cpu_npu.epair")
    with PT2ArchiveWriter(out) as writer:
        writer.write_string("models/model.json", json.dumps(ep_json_dict))
        _write_manifest(writer, total_nodes=3, converted=2)
    print("Generated: npu_cpu_npu.epair")


def gen_shared_input() -> None:
    """Graph input 'x' is consumed by both an NPU unit (mm) and a CPU unit (relu).
    mm (NPU, inputs: x, y) → relu (CPU, inputs: x)
    Both units must list 'x' in their inputs.
    """
    nodes = [
        _node(
            "torch.ops.aten.mm.default",
            inputs=[_arg("self", "x"), _arg("mat2", "y")],
            outputs=[_as_tensor("mm_1")],
            ascend_ir={"op_type": "MatMul", "attrs": {}},
        ),
        _node(
            "torch.ops.aten.relu.default",
            inputs=[_arg("self", "x")],
            outputs=[_as_tensor("relu_1")],
            # No ascend_ir → CPU
        ),
    ]
    ep_json_dict = _ep_json(["x", "y"], ["mm_1", "relu_1"], nodes)
    out = os.path.join(FIXTURES_DIR, "shared_input.epair")
    with PT2ArchiveWriter(out) as writer:
        writer.write_string("models/model.json", json.dumps(ep_json_dict))
        _write_manifest(writer, total_nodes=2, converted=1)
    print("Generated: shared_input.epair")


def gen_non_adjacent() -> None:
    """Unit 0 (NPU: mm) output 'mm_1' is consumed by unit 2 (NPU: abs).
    Unit 1 (CPU: relu) sits between them and does NOT consume 'mm_1'.
    mm (NPU) → relu (CPU, input: x) → abs (NPU, input: mm_1)
    'mm_1' must appear in unit 0's outputs AND unit 2's inputs,
    but NOT in unit 1's inputs.
    """
    nodes = [
        _node(
            "torch.ops.aten.mm.default",
            inputs=[_arg("self", "x"), _arg("mat2", "y")],
            outputs=[_as_tensor("mm_1")],
            ascend_ir={"op_type": "MatMul", "attrs": {}},
        ),
        _node(
            "torch.ops.aten.relu.default",
            inputs=[_arg("self", "x")],
            outputs=[_as_tensor("relu_1")],
            # No ascend_ir → CPU; deliberately does NOT consume mm_1
        ),
        _node(
            "torch.ops.aten.abs.default",
            inputs=[_arg("self", "mm_1")],
            outputs=[_as_tensor("abs_1")],
            ascend_ir={"op_type": "Abs", "attrs": {}},
        ),
    ]
    ep_json_dict = _ep_json(["x", "y"], ["relu_1", "abs_1"], nodes)
    out = os.path.join(FIXTURES_DIR, "non_adjacent.epair")
    with PT2ArchiveWriter(out) as writer:
        writer.write_string("models/model.json", json.dumps(ep_json_dict))
        _write_manifest(writer, total_nodes=3, converted=2)
    print("Generated: non_adjacent.epair")


def gen_no_model_json() -> None:
    """A valid epair archive that intentionally omits models/model.json.
    EpairPartitioner::Partition must throw PartitionError(MISSING_MODEL_JSON).
    """
    out = os.path.join(FIXTURES_DIR, "no_model_json.epair")
    with PT2ArchiveWriter(out) as writer:
        # Write only the manifest; deliberately skip models/model.json
        _write_manifest(writer)
    print("Generated: no_model_json.epair")


def gen_missing_op_type() -> None:
    """A valid epair whose model.json contains a node with ascend_ir but no op_type.
    EpairPartitioner::Partition must throw PartitionError containing MISSING_OP_TYPE.
    """
    nodes = [
        _node(
            "torch.ops.aten.mm.default",
            inputs=[_arg("self", "x"), _arg("mat2", "y")],
            outputs=[_as_tensor("mm_1")],
            ascend_ir={"attrs": {}},  # op_type deliberately omitted
        ),
    ]
    ep_json_dict = _ep_json(["x", "y"], ["mm_1"], nodes)
    out = os.path.join(FIXTURES_DIR, "missing_op_type.epair")
    with PT2ArchiveWriter(out) as writer:
        writer.write_string("models/model.json", json.dumps(ep_json_dict))
        _write_manifest(writer, total_nodes=1, converted=0)
    print("Generated: missing_op_type.epair")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def generate(output_dir: str = FIXTURES_DIR) -> None:
    global FIXTURES_DIR
    FIXTURES_DIR = output_dir
    os.makedirs(FIXTURES_DIR, exist_ok=True)
    gen_torch_export_fixtures()
    gen_empty_compute()
    gen_npu_cpu_npu()
    gen_shared_input()
    gen_non_adjacent()
    gen_no_model_json()
    gen_missing_op_type()
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate .epair test fixtures")
    parser.add_argument("--output-dir", default=FIXTURES_DIR,
                        help="Directory to write fixtures into")
    args = parser.parse_args()
    generate(args.output_dir)
