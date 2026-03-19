#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "common/epair_archive_reader.h"

// FIXTURES_DIR is injected by CMake. This fallback is only reached outside CMake.
#ifndef FIXTURES_DIR
#define FIXTURES_DIR "build/tests/cpp/fixtures"
#endif

static const std::string kAllNpuEpair = std::string(FIXTURES_DIR) + "/all_npu.epair";
static const std::string kModelJson   = "models/model.json";

// ---------------------------------------------------------------------------
// Test: ReadRecord returns non-empty string for models/model.json
// ---------------------------------------------------------------------------
TEST(EpairArchiveReader, ReadModelJsonNonEmpty) {
    EpairArchiveReader reader(kAllNpuEpair);
    std::string content = reader.ReadRecord(kModelJson);
    EXPECT_FALSE(content.empty());
    // Should be valid JSON starting with '{'
    EXPECT_EQ(content.front(), '{');
}

// ---------------------------------------------------------------------------
// Test: HasRecord returns true for existing key, false for missing key
// ---------------------------------------------------------------------------
TEST(EpairArchiveReader, HasRecordExistingAndMissing) {
    EpairArchiveReader reader(kAllNpuEpair);
    EXPECT_TRUE(reader.HasRecord(kModelJson));
    EXPECT_FALSE(reader.HasRecord("nonexistent/path.json"));
}

// ---------------------------------------------------------------------------
// Test: Constructor throws for non-existent file path
// ---------------------------------------------------------------------------
TEST(EpairArchiveReader, ThrowsOnMissingFile) {
    EXPECT_THROW(
        { EpairArchiveReader reader("/tmp/does_not_exist_12345.epair"); },
        std::exception);
}
