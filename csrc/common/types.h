#pragma once

#include <map>
#include <string>
#include <variant>
#include <vector>


// ---------------------------------------------------------------------------
// AttrValue / AttrMap
// ---------------------------------------------------------------------------

/// Represents a single attribute value from ascend_ir.attrs.
/// monostate = null/None; other alternatives map to Python bool/int/float/str.
using AttrValue = std::variant<std::monostate, bool, int64_t, double, std::string>;

/// Map of attribute name → value, passed through from EP JSON to Module 3.
using AttrMap = std::map<std::string, AttrValue>;

// ---------------------------------------------------------------------------
// NodeRole
// ---------------------------------------------------------------------------

enum class NodeRole {
    NPU,          ///< Has ascend_ir field with valid op_type → runs on NPU
    CPU,          ///< No ascend_ir field → runs on CPU
    Placeholder,  ///< Graph input placeholder node (not placed in any unit)
    Output,       ///< Graph output node (not placed in any unit)
};

// ---------------------------------------------------------------------------
// NodeDesc
// ---------------------------------------------------------------------------

/// Describes a single computation node extracted from EP JSON.
struct NodeDesc {
    std::string name;            ///< First output tensor name (node identifier)
    NodeRole    role;
    std::string ascend_op_type;  ///< Valid only when role == NPU
    AttrMap     attrs;
    std::vector<std::string> input_names;   ///< Data-flow input tensor names
    std::vector<std::string> output_names;  ///< Output tensor names
};

// ---------------------------------------------------------------------------
// Subgraph / ExecutionUnit
// ---------------------------------------------------------------------------

/// A contiguous run of same-device nodes (NPU or CPU).
/// device == NodeRole::NPU  → NPU subgraph
/// device == NodeRole::CPU  → CPU segment
struct Subgraph {
    NodeRole                 device;   ///< NPU or CPU
    std::vector<NodeDesc>    nodes;
    std::vector<std::string> inputs;   ///< Tensors consumed from outside this unit
    std::vector<std::string> outputs;  ///< Tensors produced for other units / graph output
};

/// A single schedulable unit (currently always a Subgraph).
using ExecutionUnit = Subgraph;

// ---------------------------------------------------------------------------
// PartitionedGraph
// ---------------------------------------------------------------------------

/// The output of Module 2: topologically ordered execution units with
/// boundary tensor information and graph-level I/O names.
struct PartitionedGraph {
    std::vector<ExecutionUnit> execution_units;
    std::vector<std::string>   graph_input_names;
    std::vector<std::string>   graph_output_names;
    std::string                archive_path;  ///< Path to the source .epair file
};

// ---------------------------------------------------------------------------
// ValidationResult
// ---------------------------------------------------------------------------

enum class IssueSeverity { Error, Warning };

struct ValidationIssue {
    IssueSeverity severity;
    std::string   code;     ///< Machine-readable error code, e.g. "MISSING_OP_TYPE"
    std::string   message;  ///< Human-readable description
    std::string   context;  ///< Node name or empty string
};

struct ValidationResult {
    bool ok;  ///< false iff at least one Error-severity issue exists
    std::vector<ValidationIssue> issues;
};
