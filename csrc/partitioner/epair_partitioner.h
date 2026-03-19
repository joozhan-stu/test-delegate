#pragma once

#include <stdexcept>
#include <string>

#include "../common/types.h"

/// Exception thrown by EpairPartitioner::Partition when the ValidationResult
/// contains at least one Error-severity issue.
class PartitionError : public std::runtime_error {
public:
    explicit PartitionError(const ValidationResult& result)
        : std::runtime_error(BuildMessage(result)), result_(result) {}

    const ValidationResult& result() const { return result_; }

private:
    ValidationResult result_;

    static std::string BuildMessage(const ValidationResult& r) {
        std::string msg = "EpairPartitioner: validation failed with errors:";
        for (const auto& issue : r.issues) {
            if (issue.severity == IssueSeverity::Error) {
                msg += "\n  [" + issue.code + "] " + issue.message;
                if (!issue.context.empty()) msg += " (node: " + issue.context + ")";
            }
        }
        return msg;
    }
};

/// Top-level entry point for Module 2.
/// Reads a .epair archive, parses the EP JSON, and partitions the graph into
/// topologically ordered ExecutionUnits.
class EpairPartitioner {
public:
    /// Reads epair_path, parses models/model.json, and returns a PartitionedGraph.
    /// Throws PartitionError if any Error-severity ValidationIssue is found.
    static PartitionedGraph Partition(const std::string& epair_path);
};
