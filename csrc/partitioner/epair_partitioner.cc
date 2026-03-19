#include "epair_partitioner.h"

#include "../common/epair_archive_reader.h"
#include "epair_json_parser.h"
#include "graph_partitioner.h"

static constexpr const char* kModelJsonPath = "models/model.json";

PartitionedGraph EpairPartitioner::Partition(const std::string& epair_path) {
    // 1. Read models/model.json from the archive
    EpairArchiveReader archive_reader(epair_path);
    if (!archive_reader.HasRecord(kModelJsonPath)) {
        ValidationResult r;
        r.ok = false;
        r.issues.push_back({IssueSeverity::Error, "MISSING_MODEL_JSON",
                            std::string("Record '") + kModelJsonPath +
                                "' not found in archive",
                            ""});
        throw PartitionError(r);
    }
    std::string json_str = archive_reader.ReadRecord(kModelJsonPath);

    // 2. Parse EP JSON → ParsedGraph
    ValidationResult result;
    result.ok = true;

    EpairJsonParser parser;
    ParsedGraph parsed = parser.Parse(json_str, result);

    // 3. Partition ParsedGraph → PartitionedGraph
    GraphPartitioner partitioner;
    PartitionedGraph pg = partitioner.Partition(parsed, epair_path, result);

    // 4. Throw on any Error-level issue
    if (!result.ok) {
        throw PartitionError(result);
    }

    return pg;
}
