#include "graph_partitioner.h"

#include <unordered_map>
#include <unordered_set>

// ---------------------------------------------------------------------------
// GraphPartitioner private helpers
// ---------------------------------------------------------------------------

std::vector<NodeDesc> GraphPartitioner::CollectComputeNodes(const ParsedGraph& parsed) {
    std::vector<NodeDesc> compute_nodes;
    for (const auto& nd : parsed.nodes) {
        if (nd.role != NodeRole::Placeholder && nd.role != NodeRole::Output) {
            compute_nodes.push_back(nd);
        }
    }
    return compute_nodes;
}

std::vector<ExecutionUnit> GraphPartitioner::MergeIntoUnits(
    const std::vector<NodeDesc>& compute_nodes) {
    std::vector<ExecutionUnit> units;
    for (const auto& nd : compute_nodes) {
        bool same_role = !units.empty() && (units.back().device == nd.role);
        if (same_role) {
            units.back().nodes.push_back(nd);
        } else {
            units.push_back(Subgraph{nd.role, {nd}, {}, {}});
        }
    }
    return units;
}

std::unordered_map<std::string, size_t> GraphPartitioner::BuildProducerMap(
    const std::vector<ExecutionUnit>& units) {
    std::unordered_map<std::string, size_t> producer_map;
    for (size_t ui = 0; ui < units.size(); ++ui) {
        for (const auto& nd : units[ui].nodes) {
            for (const auto& out : nd.output_names) {
                producer_map[out] = ui;
            }
        }
    }
    return producer_map;
}

std::unordered_map<std::string, std::unordered_set<size_t>> GraphPartitioner::BuildConsumerMap(
    const std::vector<ExecutionUnit>& units) {
    std::unordered_map<std::string, std::unordered_set<size_t>> consumer_map;
    for (size_t ui = 0; ui < units.size(); ++ui) {
        for (const auto& nd : units[ui].nodes) {
            for (const auto& inp : nd.input_names) {
                consumer_map[inp].insert(ui);
            }
        }
    }
    return consumer_map;
}

void GraphPartitioner::AssignUnitInputs(
    std::vector<ExecutionUnit>& units,
    const std::unordered_map<std::string, size_t>& producer_map,
    const std::unordered_set<std::string>& graph_input_set) {
    for (size_t ui = 0; ui < units.size(); ++ui) {
        std::unordered_set<std::string> seen;
        for (const auto& nd : units[ui].nodes) {
            for (const auto& inp : nd.input_names) {
                auto it = producer_map.find(inp);
                bool from_other_unit = (it != producer_map.end() && it->second != ui);
                bool is_graph_input  = graph_input_set.count(inp) > 0;
                if ((from_other_unit || is_graph_input) && seen.insert(inp).second) {
                    units[ui].inputs.push_back(inp);
                }
            }
        }
    }
}

void GraphPartitioner::AssignUnitOutputs(
    std::vector<ExecutionUnit>& units,
    const std::unordered_map<std::string, std::unordered_set<size_t>>& consumer_map,
    const std::unordered_set<std::string>& graph_output_set) {
    for (size_t ui = 0; ui < units.size(); ++ui) {
        std::unordered_set<std::string> seen;
        for (const auto& nd : units[ui].nodes) {
            for (const auto& out : nd.output_names) {
                bool consumed_by_other = false;
                auto it = consumer_map.find(out);
                if (it != consumer_map.end()) {
                    for (size_t cui : it->second) {
                        if (cui != ui) { consumed_by_other = true; break; }
                    }
                }
                bool is_graph_output = graph_output_set.count(out) > 0;
                if ((consumed_by_other || is_graph_output) && seen.insert(out).second) {
                    units[ui].outputs.push_back(out);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// GraphPartitioner::Partition — orchestrator
// ---------------------------------------------------------------------------

PartitionedGraph GraphPartitioner::Partition(const ParsedGraph& parsed,
                                              const std::string& archive_path,
                                              ValidationResult&  result) {
    PartitionedGraph pg;
    pg.archive_path       = archive_path;
    pg.graph_input_names  = parsed.graph_input_names;
    pg.graph_output_names = parsed.graph_output_names;

    auto compute_nodes = CollectComputeNodes(parsed);
    auto units         = MergeIntoUnits(compute_nodes);
    auto producer_map  = BuildProducerMap(units);
    auto consumer_map  = BuildConsumerMap(units);

    std::unordered_set<std::string> graph_input_set(
        pg.graph_input_names.begin(), pg.graph_input_names.end());
    std::unordered_set<std::string> graph_output_set(
        pg.graph_output_names.begin(), pg.graph_output_names.end());

    AssignUnitInputs(units, producer_map, graph_input_set);
    AssignUnitOutputs(units, consumer_map, graph_output_set);

    pg.execution_units = std::move(units);

    if (pg.execution_units.empty()) {
        result.issues.push_back({IssueSeverity::Warning, "EMPTY_GRAPH",
                                 "PartitionedGraph has no ExecutionUnits", ""});
    }

    return pg;
}
