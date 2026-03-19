#include <gtest/gtest.h>

#include <string>

#include "common/epair_archive_reader.h"
#include "common/types.h"
#include "partitioner/epair_json_parser.h"

// FIXTURES_DIR is injected by CMake. This fallback is only reached outside CMake.
#ifndef FIXTURES_DIR
#define FIXTURES_DIR "build/tests/cpp/fixtures"
#endif

static const std::string kAllNpuEpair  = std::string(FIXTURES_DIR) + "/all_npu.epair";
static const std::string kMixedEpair   = std::string(FIXTURES_DIR) + "/mixed.epair";
static const std::string kAllCpuEpair  = std::string(FIXTURES_DIR) + "/all_cpu.epair";
static const std::string kModelJson    = "models/model.json";

// ---------------------------------------------------------------------------
// Helper: read model.json and parse it
// ---------------------------------------------------------------------------
static ParsedGraph ParseFixture(const std::string& epair_path, ValidationResult& result) {
    EpairArchiveReader reader(epair_path);
    std::string json_str = reader.ReadRecord(kModelJson);
    EpairJsonParser parser;
    return parser.Parse(json_str, result);
}

// ---------------------------------------------------------------------------
// Test: all_npu.epair → 2 NPU nodes, graph_input_names non-empty
// ---------------------------------------------------------------------------
TEST(EpairJsonParser, AllNpuTwoNpuNodes) {
    ValidationResult result{true, {}};
    ParsedGraph pg = ParseFixture(kAllNpuEpair, result);

    EXPECT_TRUE(result.ok) << "Unexpected errors in all_npu.epair";

    int npu_count = 0;
    for (const auto& nd : pg.nodes) {
        if (nd.role == NodeRole::NPU) ++npu_count;
    }
    EXPECT_EQ(npu_count, 2) << "Expected 2 NPU nodes (mm + abs)";
    EXPECT_FALSE(pg.graph_input_names.empty()) << "graph_input_names should be non-empty";
}

// ---------------------------------------------------------------------------
// Test: mixed.epair → 1 NPU + 1 CPU node
// ---------------------------------------------------------------------------
TEST(EpairJsonParser, MixedOneNpuOneCpu) {
    ValidationResult result{true, {}};
    ParsedGraph pg = ParseFixture(kMixedEpair, result);

    EXPECT_TRUE(result.ok);

    int npu_count = 0, cpu_count = 0;
    for (const auto& nd : pg.nodes) {
        if (nd.role == NodeRole::NPU) ++npu_count;
        else if (nd.role == NodeRole::CPU) ++cpu_count;
    }
    EXPECT_EQ(npu_count, 1) << "Expected 1 NPU node (mm)";
    EXPECT_EQ(cpu_count, 1) << "Expected 1 CPU node (relu)";
}

// ---------------------------------------------------------------------------
// Test: all_cpu.epair → all CPU nodes
// ---------------------------------------------------------------------------
TEST(EpairJsonParser, AllCpuNoNpuNodes) {
    ValidationResult result{true, {}};
    ParsedGraph pg = ParseFixture(kAllCpuEpair, result);

    EXPECT_TRUE(result.ok);

    for (const auto& nd : pg.nodes) {
        EXPECT_NE(nd.role, NodeRole::NPU)
            << "Node " << nd.name << " should not be NPU in all_cpu fixture";
    }
}

// ---------------------------------------------------------------------------
// Test: ascend_ir present but missing op_type → Error MISSING_OP_TYPE
// ---------------------------------------------------------------------------
TEST(EpairJsonParser, MissingOpTypeProducesError) {
    const std::string bad_json = R"({
        "graph_module": {
            "graph": {
                "inputs": [],
                "outputs": [],
                "nodes": [
                    {
                        "target": "torch.ops.aten.mm.default",
                        "inputs": [],
                        "outputs": [{"as_tensor": {"name": "mm_out"}}],
                        "ascend_ir": {"attrs": {}}
                    }
                ]
            }
        }
    })";

    ValidationResult result{true, {}};
    EpairJsonParser parser;
    parser.Parse(bad_json, result);

    EXPECT_FALSE(result.ok);
    bool found = false;
    for (const auto& issue : result.issues) {
        if (issue.code == "MISSING_OP_TYPE") { found = true; break; }
    }
    EXPECT_TRUE(found) << "Expected MISSING_OP_TYPE error";
}

// ---------------------------------------------------------------------------
// Test: as_tensor input is extracted into input_names
// ---------------------------------------------------------------------------
TEST(EpairJsonParser, AsTensorExtractedToInputNames) {
    const std::string json_str = R"({
        "graph_module": {
            "graph": {
                "inputs": [{"as_tensor": {"name": "x"}}],
                "outputs": [{"as_tensor": {"name": "out"}}],
                "nodes": [
                    {
                        "target": "torch.ops.aten.relu.default",
                        "inputs": [
                            {"name": "x", "arg": {"as_tensor": {"name": "x"}}, "kind": "ARG"}
                        ],
                        "outputs": [{"as_tensor": {"name": "out"}}]
                    }
                ]
            }
        }
    })";

    ValidationResult result{true, {}};
    EpairJsonParser parser;
    ParsedGraph pg = parser.Parse(json_str, result);

    EXPECT_TRUE(result.ok);
    ASSERT_EQ(pg.nodes.size(), 1u);
    ASSERT_EQ(pg.nodes[0].input_names.size(), 1u);
    EXPECT_EQ(pg.nodes[0].input_names[0], "x");
}

// ---------------------------------------------------------------------------
// Test: non-tensor inputs (as_int, as_scalar, as_none) are NOT in input_names
// ---------------------------------------------------------------------------
TEST(EpairJsonParser, NonTensorInputsNotInInputNames) {
    const std::string json_str = R"({
        "graph_module": {
            "graph": {
                "inputs": [],
                "outputs": [],
                "nodes": [
                    {
                        "target": "torch.ops.aten.some_op.default",
                        "inputs": [
                            {"name": "a", "arg": {"as_int": 3},    "kind": "ARG"},
                            {"name": "b", "arg": {"as_scalar": 0.5}, "kind": "ARG"},
                            {"name": "c", "arg": {"as_none": null}, "kind": "ARG"}
                        ],
                        "outputs": [{"as_tensor": {"name": "out"}}]
                    }
                ]
            }
        }
    })";

    ValidationResult result{true, {}};
    EpairJsonParser parser;
    ParsedGraph pg = parser.Parse(json_str, result);

    EXPECT_TRUE(result.ok);
    ASSERT_EQ(pg.nodes.size(), 1u);
    EXPECT_TRUE(pg.nodes[0].input_names.empty())
        << "Non-tensor inputs should not appear in input_names";
}

// ---------------------------------------------------------------------------
// Test: unknown input key → Error UNKNOWN_INPUT_KEY
// ---------------------------------------------------------------------------
TEST(EpairJsonParser, UnknownInputKeyProducesError) {
    const std::string json_str = R"({
        "graph_module": {
            "graph": {
                "inputs": [],
                "outputs": [],
                "nodes": [
                    {
                        "target": "torch.ops.aten.some_op.default",
                        "inputs": [
                            {"name": "x", "arg": {"as_future_type": 42}, "kind": "ARG"}
                        ],
                        "outputs": [{"as_tensor": {"name": "out"}}]
                    }
                ]
            }
        }
    })";

    ValidationResult result{true, {}};
    EpairJsonParser parser;
    parser.Parse(json_str, result);

    EXPECT_FALSE(result.ok);
    bool found = false;
    for (const auto& issue : result.issues) {
        if (issue.code == "UNKNOWN_INPUT_KEY") { found = true; break; }
    }
    EXPECT_TRUE(found) << "Expected UNKNOWN_INPUT_KEY error";
}

// ---------------------------------------------------------------------------
// Test: attrs parsing — bool, int64, double, string, null
// ---------------------------------------------------------------------------
TEST(EpairJsonParser, AttrsParsingAllTypes) {
    const std::string json_str = R"({
        "graph_module": {
            "graph": {
                "inputs": [],
                "outputs": [],
                "nodes": [
                    {
                        "target": "torch.ops.aten.mm.default",
                        "inputs": [],
                        "outputs": [{"as_tensor": {"name": "out"}}],
                        "ascend_ir": {
                            "op_type": "MatMul",
                            "attrs": {
                                "transpose_a": false,
                                "count": 42,
                                "scale": 1.5,
                                "name": "my_op",
                                "nothing": null
                            }
                        }
                    }
                ]
            }
        }
    })";

    ValidationResult result{true, {}};
    EpairJsonParser parser;
    ParsedGraph pg = parser.Parse(json_str, result);

    EXPECT_TRUE(result.ok);
    ASSERT_EQ(pg.nodes.size(), 1u);
    const auto& attrs = pg.nodes[0].attrs;

    ASSERT_TRUE(attrs.count("transpose_a"));
    EXPECT_TRUE(std::holds_alternative<bool>(attrs.at("transpose_a")));
    EXPECT_EQ(std::get<bool>(attrs.at("transpose_a")), false);

    ASSERT_TRUE(attrs.count("count"));
    EXPECT_TRUE(std::holds_alternative<int64_t>(attrs.at("count")));
    EXPECT_EQ(std::get<int64_t>(attrs.at("count")), 42);

    ASSERT_TRUE(attrs.count("scale"));
    EXPECT_TRUE(std::holds_alternative<double>(attrs.at("scale")));
    EXPECT_DOUBLE_EQ(std::get<double>(attrs.at("scale")), 1.5);

    ASSERT_TRUE(attrs.count("name"));
    EXPECT_TRUE(std::holds_alternative<std::string>(attrs.at("name")));
    EXPECT_EQ(std::get<std::string>(attrs.at("name")), "my_op");

    ASSERT_TRUE(attrs.count("nothing"));
    EXPECT_TRUE(std::holds_alternative<std::monostate>(attrs.at("nothing")));
}
