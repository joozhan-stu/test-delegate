#include "graph_partitioner.h"

#include <unordered_map>
#include <unordered_set>

// ---------------------------------------------------------------------------
// GraphPartitioner::Partition
// ---------------------------------------------------------------------------

PartitionedGraph GraphPartitioner::Partition(const ParsedGraph& parsed,
                                              const std::string& archive_path,
                                              ValidationResult&  result) {
    PartitionedGraph pg;
    pg.archive_path        = archive_path;
    pg.graph_input_names   = parsed.graph_input_names;
    pg.graph_output_names  = parsed.graph_output_names;

    // -----------------------------------------------------------------------
    // Step 1: Collect compute nodes (skip Placeholder / Output)
    // -----------------------------------------------------------------------
    std::vector<NodeDesc> compute_nodes;

    for (const auto& nd : parsed.nodes) {
        if (nd.role == NodeRole::Placeholder || nd.role == NodeRole::Output) {
            // Placeholder/Output nodes are not placed in any unit
        } else {
            compute_nodes.push_back(nd);
        }
    }

    // -----------------------------------------------------------------------
    // Step 2: Merge contiguous same-role nodes into ExecutionUnits
    // -----------------------------------------------------------------------
    std::vector<ExecutionUnit> units;

    for (const auto& nd : compute_nodes) {
        bool same_role = !units.empty() && (units.back().device == nd.role);
        if (same_role) {
            units.back().nodes.push_back(nd);
        } else {
            units.push_back(Subgraph{nd.role, {nd}, {}, {}});
        }
    }

    // -----------------------------------------------------------------------
    // Step 3: Producer-map boundary analysis
    // -----------------------------------------------------------------------

    // 3a. Build producer_map: tensor_name → unit_index
    std::unordered_map<std::string, size_t> producer_map;
    for (size_t ui = 0; ui < units.size(); ++ui) {
        for (const auto& nd : units[ui].nodes) {
            for (const auto& out : nd.output_names) {
                producer_map[out] = ui;
            }
        }
    }

    // Build consumer map: tensor_name → set of unit indices that consume it
    std::unordered_map<std::string, std::unordered_set<size_t>> consumer_map2;
    for (size_t ui = 0; ui < units.size(); ++ui) {
        for (const auto& nd : units[ui].nodes) {
            for (const auto& inp : nd.input_names) {
                consumer_map2[inp].insert(ui);
            }
        }
    }

    // 3b. For each unit, determine inputs (tensors produced by other units
    //     or provided as graph inputs)
    std::unordered_set<std::string> graph_input_set(
        pg.graph_input_names.begin(), pg.graph_input_names.end());
    for (size_t ui = 0; ui < units.size(); ++ui) {
        std::unordered_set<std::string> seen;
        for (const auto& nd : units[ui].nodes) {
            for (const auto& inp : nd.input_names) {
                auto it = producer_map.find(inp);
                bool from_other_unit = (it != producer_map.end() && it->second != ui);
                bool is_graph_input  = graph_input_set.count(inp) > 0;
                if (from_other_unit || is_graph_input) {
                    if (seen.insert(inp).second) {
                        units[ui].inputs.push_back(inp);
                    }
                }
            }
        }
    }

    // 3c. For each unit, determine outputs (tensors consumed by other units
    //     or by the graph output)
    std::unordered_set<std::string> graph_output_set(
        pg.graph_output_names.begin(), pg.graph_output_names.end());
    for (size_t ui = 0; ui < units.size(); ++ui) {
        std::unordered_set<std::string> seen;
        for (const auto& nd : units[ui].nodes) {
            for (const auto& out : nd.output_names) {
                bool consumed_by_other = false;
                auto it = consumer_map2.find(out);
                if (it != consumer_map2.end()) {
                    for (size_t cui : it->second) {
                        if (cui != ui) { consumed_by_other = true; break; }
                    }
                }
                bool is_graph_output = graph_output_set.count(out) > 0;
                if (consumed_by_other || is_graph_output) {
                    if (seen.insert(out).second) {
                        units[ui].outputs.push_back(out);
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Step 4: Assemble PartitionedGraph
    // -----------------------------------------------------------------------
    pg.execution_units = std::move(units);

    // -----------------------------------------------------------------------
    // Step 5: Validate
    // -----------------------------------------------------------------------
    if (pg.execution_units.empty()) {
        result.issues.push_back({IssueSeverity::Warning, "EMPTY_GRAPH",
                                 "PartitionedGraph has no ExecutionUnits", ""});
    }

    return pg;
}
