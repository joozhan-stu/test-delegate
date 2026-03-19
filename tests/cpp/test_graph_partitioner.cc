#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "common/types.h"
#include "partitioner/graph_partitioner.h"

// ---------------------------------------------------------------------------
// These tests exercise GraphPartitioner directly by constructing ParsedGraph
// objects that torch.export would never produce: cyclic dependencies and
// dangling (orphaned) input references.  They document the partitioner's
// contract for illegal inputs so that future refactors do not silently change
// the behaviour.
// ---------------------------------------------------------------------------

// Helper: build a minimal NodeDesc
static NodeDesc MakeNode(const std::string&              name,
                         NodeRole                        role,
                         std::vector<std::string>        input_names,
                         std::vector<std::string>        output_names) {
    NodeDesc nd;
    nd.name         = name;
    nd.role         = role;
    nd.input_names  = std::move(input_names);
    nd.output_names = std::move(output_names);
    return nd;
}

// ===========================================================================
// P1 — Same-unit cycle
//
// Two NPU nodes in the same unit form a data-flow cycle:
//   node_a produces "a", consumes "b"
//   node_b produces "b", consumes "a"
//
// Contract: GraphPartitioner must not crash or hang.  Because both nodes merge
// into a single NPU unit, the cycle is invisible to boundary analysis: neither
// "a" nor "b" crosses a unit boundary, so the unit's inputs and outputs are
// both empty (the cycle is entirely internal).
// ===========================================================================
TEST(GraphPartitioner, SameUnitCycleDoesNotCrash) {
    ParsedGraph parsed;
    parsed.graph_input_names  = {};
    parsed.graph_output_names = {};
    parsed.nodes = {
        MakeNode("node_a", NodeRole::NPU, {"b"}, {"a"}),
        MakeNode("node_b", NodeRole::NPU, {"a"}, {"b"}),
    };

    ValidationResult result{true, {}};
    GraphPartitioner gp;
    PartitionedGraph pg = gp.Partition(parsed, "fake.epair", result);

    // No crash; one NPU unit
    ASSERT_EQ(pg.execution_units.size(), 1u);
    EXPECT_EQ(pg.execution_units[0].device, NodeRole::NPU);

    // Cycle is entirely internal: no cross-unit boundary tensors
    EXPECT_TRUE(pg.execution_units[0].inputs.empty())
        << "Same-unit cycle: no external inputs expected";
    EXPECT_TRUE(pg.execution_units[0].outputs.empty())
        << "Same-unit cycle: no external outputs expected";
}

// ===========================================================================
// P2 — Cross-unit cycle
//
// Two nodes in different units (NPU / CPU) form a cycle:
//   node_a (NPU) produces "a", consumes "b"
//   node_b (CPU) produces "b", consumes "a"
//
// Contract: GraphPartitioner must not crash.  The cycle surfaces as mutual
// boundary entries: unit 0 has inputs=["b"] outputs=["a"] and unit 1 has
// inputs=["a"] outputs=["b"].  No cycle detection is performed — that is
// explicitly outside Module 2's responsibility.
// ===========================================================================
TEST(GraphPartitioner, CrossUnitCycleDoesNotCrash) {
    ParsedGraph parsed;
    parsed.graph_input_names  = {};
    parsed.graph_output_names = {};
    parsed.nodes = {
        MakeNode("node_a", NodeRole::NPU, {"b"}, {"a"}),
        MakeNode("node_b", NodeRole::CPU, {"a"}, {"b"}),
    };

    ValidationResult result{true, {}};
    GraphPartitioner gp;
    PartitionedGraph pg = gp.Partition(parsed, "fake.epair", result);

    // No crash; two units
    ASSERT_EQ(pg.execution_units.size(), 2u);

    const auto& u0 = pg.execution_units[0];  // NPU
    const auto& u1 = pg.execution_units[1];  // CPU

    // Cycle is visible at the unit boundary level
    EXPECT_FALSE(u0.inputs.empty())  << "NPU unit must import 'b' from CPU unit";
    EXPECT_FALSE(u0.outputs.empty()) << "NPU unit must export 'a' to CPU unit";
    EXPECT_FALSE(u1.inputs.empty())  << "CPU unit must import 'a' from NPU unit";
    EXPECT_FALSE(u1.outputs.empty()) << "CPU unit must export 'b' to NPU unit";
}

// ===========================================================================
// P3 — Dangling input silently ignored
//
// A node references tensor "ghost" in its input_names, but "ghost" is neither
// produced by any node nor listed in graph_input_names.
//
// Contract: GraphPartitioner silently drops the dangling reference — it does
// not add "ghost" to the unit's inputs and does not emit any Error or Warning.
// This documents the current behaviour so that future changes cannot
// accidentally promote the silent-drop into a noisy error without a deliberate
// decision.
// ===========================================================================
TEST(GraphPartitioner, DanglingInputSilentlyIgnored) {
    ParsedGraph parsed;
    parsed.graph_input_names  = {};   // "ghost" is NOT listed here
    parsed.graph_output_names = {"out"};
    parsed.nodes = {
        MakeNode("node_a", NodeRole::CPU, {"ghost"}, {"out"}),
    };

    ValidationResult result{true, {}};
    GraphPartitioner gp;
    PartitionedGraph pg = gp.Partition(parsed, "fake.epair", result);

    ASSERT_EQ(pg.execution_units.size(), 1u);

    // "ghost" must not appear in unit.inputs (it is silently dropped)
    for (const auto& inp : pg.execution_units[0].inputs) {
        EXPECT_NE(inp, "ghost") << "Dangling input 'ghost' must be silently ignored";
    }

    // No Error or Warning issued for the dangling reference
    for (const auto& issue : result.issues) {
        EXPECT_NE(issue.context, "node_a")
            << "No validation issue should be emitted for the dangling input node";
    }
}
