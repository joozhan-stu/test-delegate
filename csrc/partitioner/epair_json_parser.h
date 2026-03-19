#pragma once

#include <string>
#include <vector>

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
};
