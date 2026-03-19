#pragma once

#include <string>

#include "../common/types.h"
#include "epair_json_parser.h"

/// Converts a ParsedGraph into a PartitionedGraph by:
///   1. Filtering special nodes (GetAttr, Placeholder, Output)
///   2. Merging contiguous same-role nodes into Subgraph units (NPU or CPU)
///   3. Attributing GetAttr nodes to their consuming unit
///   4. Running producer-map boundary analysis (inputs / outputs per unit)
///   5. Assembling and validating the final PartitionedGraph
class GraphPartitioner {
public:
    /// archive_path is stored verbatim in the returned PartitionedGraph.
    PartitionedGraph Partition(const ParsedGraph& parsed,
                               const std::string& archive_path,
                               ValidationResult&  result);
};
