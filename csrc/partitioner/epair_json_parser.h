#pragma once

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "../common/types.h"

/// Intermediate representation produced by EpairJsonParser.
/// Contains the flat list of NodeDescs plus graph-level I/O names.
struct ParsedGraph {
    std::vector<NodeDesc>    nodes;
    std::vector<std::string> graph_input_names;
    std::vector<std::string> graph_output_names;
};

/// Parses an EP JSON string (the content of models/model.json) into a
/// ParsedGraph.  Validation issues are appended to `result`; the caller
/// is responsible for checking result.ok after the call.
class EpairJsonParser {
public:
    ParsedGraph Parse(const std::string& json_str, ValidationResult& result);

private:
    /// Parse and return the graph object from the JSON root.
    /// Returns nullptr and records an error if the path is missing.
    const nlohmann::json* ParseGraphRoot(const nlohmann::json& root,
                                         ValidationResult& result);

    /// Collect tensor names from graph.inputs[*].as_tensor.name.
    std::vector<std::string> ParseIoNames(const nlohmann::json& io_array);

    /// Parse a single node JSON object into a NodeDesc.
    NodeDesc ParseNode(const nlohmann::json& jnode, ValidationResult& result);

    /// Parse node outputs into desc.name and desc.output_names.
    void ParseNodeOutputs(const nlohmann::json& jnode, NodeDesc& desc);

    /// Parse ascend_ir field and set desc.role / desc.ascend_op_type / desc.attrs.
    void ParseNodeRole(const nlohmann::json& jnode, NodeDesc& desc,
                       ValidationResult& result);

    /// Parse node inputs into desc.input_names.
    void ParseNodeInputs(const nlohmann::json& jnode, NodeDesc& desc,
                         ValidationResult& result);
};
