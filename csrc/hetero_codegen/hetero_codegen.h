#pragma once
#include <stdexcept>
#include <string>
#include "common/types.h"

class CodegenError : public std::runtime_error {
public:
    explicit CodegenError(const std::string& msg)
        : std::runtime_error("HeteroCodegen: " + msg) {}
};

class HeteroCodegen {
public:
    /// Generate runner.cpp, compile to runner.so, package into output epair archive.
    /// Compilation paths are injected by CMake as compile-time constants via
    /// TORCH_INCLUDE_DIR / TORCH_LIB_DIR / CANN_ROOT / CANN_STUB_LIB_DIR.
    static void EmitAndCompileAndPackage(const PartitionedGraph& graph,
                                         const std::string& output_archive_path);
};
