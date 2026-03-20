import dataclasses
import inspect
import json

import torch
from torch.export import ExportedProgram
from torch.export.pt2_archive import PT2ArchiveWriter
from torch.export.pt2_archive._package import (
    _package_state_dict,
    _package_constants,
    _package_payload_config,
)
import torch.export.pt2_archive.constants as C
from torch._export.serde.serialize import serialize

from ..converter.base import NodeIRConverter
from .schema import EpairManifest

_MANIFEST_PATH = "epair_manifest.json"


class EpairWriter:
    def __init__(self, converter: NodeIRConverter) -> None:
        self._converter = converter

    def write(self, ep: ExportedProgram, output_path: str) -> None:
        with PT2ArchiveWriter(output_path) as writer:
            # PyTorch >= 2.10 (merged PR #164196: https://github.com/pytorch/pytorch/commit/2164b661219ab0a76aa018e955ba3d8e8f99c083)
            # changed _package_state_dict signature from (ep, writer) to (model_name, ep, writer, pickle_protocol=2).
            # The model_name is used for weight deduplication across multiple models in a single archive.
            if len(inspect.signature(_package_state_dict).parameters) >= 4:
                weights_config = _package_state_dict("model", ep, writer)
            else:
                weights_config = _package_state_dict(ep, writer)
            _package_payload_config(writer, weights_config, C.WEIGHTS_CONFIG_FILENAME_FORMAT.format("model"))

            # PyTorch >= 2.10 (same PR #164196) changed _package_constants signature from (ep, writer) to (model_name, ep, writer).
            # We use the same compatibility check since both functions were updated in the same PR.
            if len(inspect.signature(_package_constants).parameters) >= 4:
                constants_config = _package_constants("model", ep, writer)
            else:
                constants_config = _package_constants(ep, writer)
            _package_payload_config(writer, constants_config, C.CONSTANTS_CONFIG_FILENAME_FORMAT.format("model"))

            artifact = serialize(ep)
            ep_json = json.loads(artifact.exported_program)

            ep_json, total_nodes, converted_nodes = self._inject_ascend_ir(ep, ep_json)

            writer.write_string(C.MODELS_FILENAME_FORMAT.format("model"), json.dumps(ep_json))
            writer.write_bytes(C.SAMPLE_INPUTS_FILENAME_FORMAT.format("model"), artifact.example_inputs)

            manifest = EpairManifest(
                version=1,
                backend_name="ascend_ge",
                total_nodes=total_nodes,
                converted_nodes=converted_nodes,
            )
            writer.write_string(_MANIFEST_PATH, json.dumps(dataclasses.asdict(manifest)))

    def _inject_ascend_ir(
        self, ep: ExportedProgram, ep_json: dict
    ) -> tuple[dict, int, int]:
        fx_nodes: dict[str, torch.fx.Node] = {
            node.name: node
            for node in ep.graph.nodes
            if node.op == "call_function"
        }

        graph_nodes: list[dict] = (
            ep_json.get("graph_module", {}).get("graph", {}).get("nodes", [])
        )

        total_nodes = len(graph_nodes)
        converted_nodes = 0

        for serial_node in graph_nodes:
            outputs = serial_node.get("outputs", [])
            if not outputs:
                continue
            first_out = outputs[0]
            as_tensor = first_out.get("as_tensor")
            if as_tensor is None:
                continue
            tensor_name: str = as_tensor.get("name", "")
            fx_node = fx_nodes.get(tensor_name)
            if fx_node is None:
                continue
            node_ir = self._converter.convert_node(fx_node)
            if node_ir is None:
                continue
            serial_node["ascend_ir"] = {"op_type": node_ir.op_type, "attrs": node_ir.attrs}
            converted_nodes += 1

        return ep_json, total_nodes, converted_nodes
