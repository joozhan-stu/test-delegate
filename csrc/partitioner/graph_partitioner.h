#pragma once

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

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

private:
    std::vector<NodeDesc> CollectComputeNodes(const ParsedGraph& parsed);
    std::vector<ExecutionUnit> MergeIntoUnits(const std::vector<NodeDesc>& compute_nodes);
    std::unordered_map<std::string, size_t> BuildProducerMap(
        const std::vector<ExecutionUnit>& units);
    std::unordered_map<std::string, std::unordered_set<size_t>> BuildConsumerMap(
        const std::vector<ExecutionUnit>& units);
    void AssignUnitInputs(std::vector<ExecutionUnit>& units,
                          const std::unordered_map<std::string, size_t>& producer_map,
                          const std::unordered_set<std::string>& graph_input_set);
    void AssignUnitOutputs(
        std::vector<ExecutionUnit>& units,
        const std::unordered_map<std::string, std::unordered_set<size_t>>& consumer_map,
        const std::unordered_set<std::string>& graph_output_set);
};
