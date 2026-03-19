#include "epair_json_parser.h"

#include <unordered_set>

#include <nlohmann/json.hpp>

using json = nlohmann::json;

// ---------------------------------------------------------------------------
// Known non-tensor input keys (legal to ignore — not data-flow edges)
// ---------------------------------------------------------------------------
static const std::unordered_set<std::string> kKnownNonTensorKeys = {
    "as_scalar",
    "as_int",
    "as_float",
    "as_none",
    "as_bool",
    "as_ints",
    "as_floats",
    "as_strings",
    "as_string",
    "as_scalar_type",
    "as_memory_format",
    "as_layout",
    "as_device",
    "as_sym_int",
    "as_tensors",
    "as_optional_tensors",
    "as_sym_ints",
    "as_optional_tensor",
    "as_graph",
};

// ---------------------------------------------------------------------------
// Helper: add an Error issue
// ---------------------------------------------------------------------------
static void AddError(ValidationResult& result,
                     const std::string& code,
                     const std::string& message,
                     const std::string& context = "") {
    result.issues.push_back({IssueSeverity::Error, code, message, context});
    result.ok = false;
}

// ---------------------------------------------------------------------------
// Helper: parse AttrValue from a JSON value
// ---------------------------------------------------------------------------
static AttrValue ParseAttrValue(const json& v) {
    if (v.is_null())    return std::monostate{};
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_number_integer()) return v.get<int64_t>();
    if (v.is_number_float())   return v.get<double>();
    if (v.is_string())  return v.get<std::string>();
    // Fallback for complex types (arrays, objects): store as JSON string
    return v.dump();
}

// ---------------------------------------------------------------------------
// EpairJsonParser::Parse
// ---------------------------------------------------------------------------
ParsedGraph EpairJsonParser::Parse(const std::string& json_str, ValidationResult& result) {
    ParsedGraph parsed;

    json root;
    try {
        root = json::parse(json_str);
    } catch (const json::parse_error& e) {
        AddError(result, "JSON_PARSE_ERROR",
                 std::string("Failed to parse EP JSON: ") + e.what());
        return parsed;
    }

    // Navigate to graph_module.graph
    const json* graph_module = nullptr;
    const json* graph        = nullptr;
    if (root.contains("graph_module") && root["graph_module"].is_object()) {
        graph_module = &root["graph_module"];
        if ((*graph_module).contains("graph") && (*graph_module)["graph"].is_object()) {
            graph = &(*graph_module)["graph"];
        }
    }
    if (!graph) {
        AddError(result, "MISSING_GRAPH", "EP JSON missing graph_module.graph");
        return parsed;
    }

    // -----------------------------------------------------------------------
    // Extract graph_input_names from graph.inputs[*].as_tensor.name
    // -----------------------------------------------------------------------
    if (graph->contains("inputs") && (*graph)["inputs"].is_array()) {
        for (const auto& inp : (*graph)["inputs"]) {
            if (inp.contains("as_tensor") && inp["as_tensor"].is_object()) {
                const auto& t = inp["as_tensor"];
                if (t.contains("name") && t["name"].is_string()) {
                    parsed.graph_input_names.push_back(t["name"].get<std::string>());
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Extract graph_output_names from graph.outputs[*].as_tensor.name
    // -----------------------------------------------------------------------
    if (graph->contains("outputs") && (*graph)["outputs"].is_array()) {
        for (const auto& out : (*graph)["outputs"]) {
            if (out.contains("as_tensor") && out["as_tensor"].is_object()) {
                const auto& t = out["as_tensor"];
                if (t.contains("name") && t["name"].is_string()) {
                    parsed.graph_output_names.push_back(t["name"].get<std::string>());
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Parse nodes
    // -----------------------------------------------------------------------
    if (!graph->contains("nodes") || !(*graph)["nodes"].is_array()) {
        // Empty graph is valid (will produce a Warning later in GraphPartitioner)
        return parsed;
    }

    for (const auto& jnode : (*graph)["nodes"]) {
        NodeDesc desc;
        desc.role = NodeRole::CPU;  // default

        // --- Determine node name from first output ---
        if (jnode.contains("outputs") && jnode["outputs"].is_array()) {
            for (const auto& out : jnode["outputs"]) {
                if (out.contains("as_tensor") && out["as_tensor"].is_object()) {
                    const auto& t = out["as_tensor"];
                    if (t.contains("name") && t["name"].is_string()) {
                        std::string tname = t["name"].get<std::string>();
                        if (desc.name.empty()) desc.name = tname;
                        desc.output_names.push_back(tname);
                    }
                }
            }
        }

        // --- Determine role ---
        std::string target;
        if (jnode.contains("target") && jnode["target"].is_string()) {
            target = jnode["target"].get<std::string>();
        }

        if (jnode.contains("ascend_ir") && jnode["ascend_ir"].is_object()) {
            const auto& air = jnode["ascend_ir"];
            if (!air.contains("op_type") || !air["op_type"].is_string()) {
                AddError(result, "MISSING_OP_TYPE",
                         "ascend_ir present but op_type missing or not a string",
                         desc.name);
                // Keep role as CPU so parsing continues; node will be invalid
            } else {
                desc.role           = NodeRole::NPU;
                desc.ascend_op_type = air["op_type"].get<std::string>();
                // Parse attrs
                if (air.contains("attrs") && air["attrs"].is_object()) {
                    for (const auto& [k, v] : air["attrs"].items()) {
                        desc.attrs[k] = ParseAttrValue(v);
                    }
                }
            }
        }

        // --- Parse inputs ---
        if (jnode.contains("inputs") && jnode["inputs"].is_array()) {
            for (const auto& inp_entry : jnode["inputs"]) {
                // Each entry has shape: {name, arg:{<key>:<value>}, kind}
                const json* arg_obj = nullptr;
                if (inp_entry.contains("arg") && inp_entry["arg"].is_object()) {
                    arg_obj = &inp_entry["arg"];
                }
                if (!arg_obj) continue;

                for (const auto& [key, val] : arg_obj->items()) {
                    if (key == "as_tensor") {
                        // Data-flow edge: extract tensor name
                        if (val.is_object() && val.contains("name") && val["name"].is_string()) {
                            desc.input_names.push_back(val["name"].get<std::string>());
                        }
                    } else if (kKnownNonTensorKeys.count(key)) {
                        // Legal non-tensor input — not a data-flow edge, ignore
                    } else {
                        AddError(result, "UNKNOWN_INPUT_KEY",
                                 std::string("Unknown input key '") + key + "'",
                                 desc.name);
                    }
                }
            }
        }

        parsed.nodes.push_back(std::move(desc));
    }

    return parsed;
}
