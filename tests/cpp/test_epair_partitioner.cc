#include <gtest/gtest.h>

#include <algorithm>
#include <stdexcept>
#include <string>

#include "common/types.h"
#include "partitioner/epair_partitioner.h"

// FIXTURES_DIR is injected by CMake. This fallback is only reached outside CMake.
#ifndef FIXTURES_DIR
#define FIXTURES_DIR "build/tests/cpp/fixtures"
#endif

static const std::string kAllNpuEpair       = std::string(FIXTURES_DIR) + "/all_npu.epair";
static const std::string kMixedEpair        = std::string(FIXTURES_DIR) + "/mixed.epair";
static const std::string kAllCpuEpair       = std::string(FIXTURES_DIR) + "/all_cpu.epair";
static const std::string kEmptyComputeEpair = std::string(FIXTURES_DIR) + "/empty_compute.epair";
static const std::string kNpuCpuNpuEpair    = std::string(FIXTURES_DIR) + "/npu_cpu_npu.epair";
static const std::string kSharedInputEpair  = std::string(FIXTURES_DIR) + "/shared_input.epair";
static const std::string kNonAdjacent       = std::string(FIXTURES_DIR) + "/non_adjacent.epair";
static const std::string kNoModelJson       = std::string(FIXTURES_DIR) + "/no_model_json.epair";
static const std::string kMissingOpType     = std::string(FIXTURES_DIR) + "/missing_op_type.epair";

// ---------------------------------------------------------------------------
// Helper
// ---------------------------------------------------------------------------
static bool Contains(const std::vector<std::string>& v, const std::string& s) {
    return std::find(v.begin(), v.end(), s) != v.end();
}

// ===========================================================================
// Migrated from test_graph_partitioner.cc
// ===========================================================================

// ---------------------------------------------------------------------------
// Test: all_npu.epair → 1 NPU Subgraph with 2 nodes, correct inputs/outputs
// ---------------------------------------------------------------------------
TEST(EpairPartitioner, AllNpuOneSubgraphTwoNodes) {
    PartitionedGraph pg = EpairPartitioner::Partition(kAllNpuEpair);

    ASSERT_EQ(pg.execution_units.size(), 1u);
    EXPECT_EQ(pg.execution_units[0].device, NodeRole::NPU);
    EXPECT_EQ(pg.execution_units[0].nodes.size(), 2u);

    const auto& sg = pg.execution_units[0];
    ASSERT_EQ(sg.inputs.size(), 2u);
    EXPECT_EQ(sg.inputs[0], "x");
    EXPECT_EQ(sg.inputs[1], "y");
    ASSERT_EQ(sg.outputs.size(), 1u);
    EXPECT_EQ(sg.outputs[0], "abs_1");
}

// ---------------------------------------------------------------------------
// Test: all_npu.epair — intermediate tensor (mm_1) is internal to the unit
//       and must NOT appear in unit.outputs
// ---------------------------------------------------------------------------
TEST(EpairPartitioner, AllNpuInternalTensorNotInOutputs) {
    PartitionedGraph pg = EpairPartitioner::Partition(kAllNpuEpair);

    ASSERT_EQ(pg.execution_units.size(), 1u);
    const auto& sg = pg.execution_units[0];
    // "abs_1" is the only output; "mm_1" is consumed internally
    EXPECT_FALSE(Contains(sg.outputs, "mm_1"))
        << "Internal tensor mm_1 must not appear in unit.outputs";
    EXPECT_TRUE(Contains(sg.outputs, "abs_1"));
}

// ---------------------------------------------------------------------------
// Test: mixed.epair → 2 units (NPU + CPU), cross-boundary tensor correct
// ---------------------------------------------------------------------------
TEST(EpairPartitioner, MixedTwoUnitsWithBoundary) {
    PartitionedGraph pg = EpairPartitioner::Partition(kMixedEpair);

    ASSERT_EQ(pg.execution_units.size(), 2u);
    EXPECT_EQ(pg.execution_units[0].device, NodeRole::NPU);
    EXPECT_EQ(pg.execution_units[1].device, NodeRole::CPU);

    const auto& npu = pg.execution_units[0];
    const auto& cpu = pg.execution_units[1];
    EXPECT_FALSE(npu.outputs.empty());
    EXPECT_FALSE(cpu.inputs.empty());
    // The cross-boundary tensor name must match on both sides
    EXPECT_EQ(npu.outputs[0], cpu.inputs[0]);
}

// ---------------------------------------------------------------------------
// Test: all_cpu.epair → 1 CPU Subgraph, correct boundary
// ---------------------------------------------------------------------------
TEST(EpairPartitioner, AllCpuOneCpuSegment) {
    PartitionedGraph pg = EpairPartitioner::Partition(kAllCpuEpair);

    ASSERT_EQ(pg.execution_units.size(), 1u);
    EXPECT_EQ(pg.execution_units[0].device, NodeRole::CPU);

    const auto& unit = pg.execution_units[0];
    ASSERT_EQ(unit.inputs.size(), 1u);
    EXPECT_EQ(unit.inputs[0], "x");
    ASSERT_EQ(unit.outputs.size(), 1u);
    EXPECT_EQ(unit.outputs[0], "relu_1");
}

// ---------------------------------------------------------------------------
// Test: graph_input_names and graph_output_names are non-empty
// ---------------------------------------------------------------------------
TEST(EpairPartitioner, GraphInputOutputNamesNonEmpty) {
    PartitionedGraph pg = EpairPartitioner::Partition(kAllNpuEpair);

    EXPECT_FALSE(pg.graph_input_names.empty());
    EXPECT_FALSE(pg.graph_output_names.empty());
}

// ---------------------------------------------------------------------------
// Test: graph output tensor appears in unit.outputs
// ---------------------------------------------------------------------------
TEST(EpairPartitioner, GraphOutputAppearsInUnitOutputs) {
    PartitionedGraph pg = EpairPartitioner::Partition(kAllNpuEpair);

    ASSERT_EQ(pg.execution_units.size(), 1u);
    ASSERT_FALSE(pg.graph_output_names.empty());
    const std::string& final_out = pg.graph_output_names[0];
    EXPECT_TRUE(Contains(pg.execution_units[0].outputs, final_out))
        << "Graph output '" << final_out << "' must appear in Subgraph.outputs";
}

// ---------------------------------------------------------------------------
// Test: archive_path equals the epair_path passed in
// ---------------------------------------------------------------------------
TEST(EpairPartitioner, ArchivePathPreserved) {
    PartitionedGraph pg = EpairPartitioner::Partition(kAllNpuEpair);
    EXPECT_EQ(pg.archive_path, kAllNpuEpair);
}

// ---------------------------------------------------------------------------
// Test: mixed.epair — NPU unit precedes CPU unit (topological order)
// ---------------------------------------------------------------------------
TEST(EpairPartitioner, TopologicalOrderPreserved) {
    PartitionedGraph pg = EpairPartitioner::Partition(kMixedEpair);

    ASSERT_GE(pg.execution_units.size(), 2u);
    EXPECT_EQ(pg.execution_units[0].device, NodeRole::NPU);
    EXPECT_EQ(pg.execution_units[1].device, NodeRole::CPU);
}

// ===========================================================================
// New: G1 – G5 (previously GraphPartitioner direct-construct tests)
// ===========================================================================

// ---------------------------------------------------------------------------
// G1: empty_compute.epair — no compute nodes → empty execution_units + EMPTY_GRAPH warning
//     (tested via result; EpairPartitioner does not throw on Warning)
// ---------------------------------------------------------------------------
TEST(EpairPartitioner, EmptyComputeNodesProducesEmptyUnits) {
    // empty_compute.epair has no compute nodes; should NOT throw (Warning only)
    PartitionedGraph pg = EpairPartitioner::Partition(kEmptyComputeEpair);
    EXPECT_TRUE(pg.execution_units.empty())
        << "Empty compute graph must produce zero ExecutionUnits";
}

// ---------------------------------------------------------------------------
// G2: npu_cpu_npu.epair — alternating NPU/CPU/NPU → 3 units in correct order
// ---------------------------------------------------------------------------
TEST(EpairPartitioner, AlternatingNpuCpuNpuThreeUnits) {
    PartitionedGraph pg = EpairPartitioner::Partition(kNpuCpuNpuEpair);

    ASSERT_EQ(pg.execution_units.size(), 3u);
    EXPECT_EQ(pg.execution_units[0].device, NodeRole::NPU);
    EXPECT_EQ(pg.execution_units[1].device, NodeRole::CPU);
    EXPECT_EQ(pg.execution_units[2].device, NodeRole::NPU);
}

// ---------------------------------------------------------------------------
// G2 (boundary): npu_cpu_npu.epair — cross-segment tensors are correct
//   abs_1: produced by unit 0 (NPU), consumed by unit 1 (CPU)
//   relu_1: produced by unit 1 (CPU), consumed by unit 2 (NPU)
// ---------------------------------------------------------------------------
TEST(EpairPartitioner, AlternatingNpuCpuNpuBoundariesCorrect) {
    PartitionedGraph pg = EpairPartitioner::Partition(kNpuCpuNpuEpair);

    ASSERT_EQ(pg.execution_units.size(), 3u);
    const auto& u0 = pg.execution_units[0];
    const auto& u1 = pg.execution_units[1];
    const auto& u2 = pg.execution_units[2];

    EXPECT_TRUE(Contains(u0.outputs, "abs_1"))  << "unit 0 must export abs_1";
    EXPECT_TRUE(Contains(u1.inputs,  "abs_1"))  << "unit 1 must import abs_1";
    EXPECT_TRUE(Contains(u1.outputs, "relu_1")) << "unit 1 must export relu_1";
    EXPECT_TRUE(Contains(u2.inputs,  "relu_1")) << "unit 2 must import relu_1";
}

// ---------------------------------------------------------------------------
// G4: shared_input.epair — graph input 'x' consumed by both NPU and CPU unit
// ---------------------------------------------------------------------------
TEST(EpairPartitioner, SharedGraphInputAppearsInBothUnits) {
    PartitionedGraph pg = EpairPartitioner::Partition(kSharedInputEpair);

    ASSERT_EQ(pg.execution_units.size(), 2u);
    const auto& npu = pg.execution_units[0];
    const auto& cpu = pg.execution_units[1];

    EXPECT_TRUE(Contains(npu.inputs, "x")) << "NPU unit must list shared graph input 'x'";
    EXPECT_TRUE(Contains(cpu.inputs, "x")) << "CPU unit must list shared graph input 'x'";
}

// ---------------------------------------------------------------------------
// G5: non_adjacent.epair — unit 0 (NPU, mm) output 'mm_1' consumed by unit 2 (NPU, abs)
//     unit 1 (CPU, relu) does NOT consume 'mm_1'
// ---------------------------------------------------------------------------
TEST(EpairPartitioner, NonAdjacentCrossBoundaryTensor) {
    PartitionedGraph pg = EpairPartitioner::Partition(kNonAdjacent);

    ASSERT_EQ(pg.execution_units.size(), 3u);
    const auto& u0 = pg.execution_units[0];  // NPU: mm
    const auto& u1 = pg.execution_units[1];  // CPU: relu
    const auto& u2 = pg.execution_units[2];  // NPU: abs

    EXPECT_TRUE(Contains(u0.outputs, "mm_1"))
        << "unit 0 must export mm_1 (consumed by unit 2)";
    EXPECT_TRUE(Contains(u2.inputs, "mm_1"))
        << "unit 2 must import mm_1 from unit 0";
    EXPECT_FALSE(Contains(u1.inputs, "mm_1"))
        << "unit 1 must NOT import mm_1 (it doesn't use it)";
}

// ===========================================================================
// New: E9 – E11 (EpairPartitioner-specific error paths)
// ===========================================================================

// ---------------------------------------------------------------------------
// E9: epair exists but lacks models/model.json → PartitionError(MISSING_MODEL_JSON)
// ---------------------------------------------------------------------------
TEST(EpairPartitioner, ThrowsMissingModelJson) {
    try {
        EpairPartitioner::Partition(kNoModelJson);
        FAIL() << "Expected PartitionError to be thrown";
    } catch (const PartitionError& e) {
        bool found = false;
        for (const auto& issue : e.result().issues) {
            if (issue.code == "MISSING_MODEL_JSON") { found = true; break; }
        }
        EXPECT_TRUE(found) << "PartitionError must contain MISSING_MODEL_JSON issue";
    }
}

// ---------------------------------------------------------------------------
// E10: non-existent epair path → throws (EpairArchiveReader constructor fails)
// ---------------------------------------------------------------------------
TEST(EpairPartitioner, ThrowsOnNonExistentFile) {
    EXPECT_THROW(
        EpairPartitioner::Partition("/tmp/does_not_exist_torch_delegate.epair"),
        std::exception);
}

// ---------------------------------------------------------------------------
// E11: model.json contains MISSING_OP_TYPE → PartitionError with correct code
//      and ValidationResult is correctly propagated through the exception
// ---------------------------------------------------------------------------
TEST(EpairPartitioner, PartitionErrorContainsMissingOpTypeIssue) {
    try {
        EpairPartitioner::Partition(kMissingOpType);
        FAIL() << "Expected PartitionError to be thrown";
    } catch (const PartitionError& e) {
        EXPECT_FALSE(e.result().ok);
        bool found = false;
        for (const auto& issue : e.result().issues) {
            if (issue.code == "MISSING_OP_TYPE") { found = true; break; }
        }
        EXPECT_TRUE(found) << "PartitionError must propagate MISSING_OP_TYPE from ValidationResult";
    }
}
