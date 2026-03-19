#pragma once

#include <memory>
#include <string>

namespace caffe2 {
namespace serialize {
class PyTorchStreamReader;
}  // namespace serialize
}  // namespace caffe2

/// Wraps caffe2::serialize::PyTorchStreamReader to provide a simple
/// string-based interface for reading entries from a .epair ZIP archive.
class EpairArchiveReader {
public:
    /// Opens the archive at epair_path.
    /// Throws std::runtime_error if the file cannot be opened.
    explicit EpairArchiveReader(const std::string& epair_path);

    ~EpairArchiveReader();

    // Non-copyable, movable
    EpairArchiveReader(const EpairArchiveReader&)            = delete;
    EpairArchiveReader& operator=(const EpairArchiveReader&) = delete;
    EpairArchiveReader(EpairArchiveReader&&)                 = default;
    EpairArchiveReader& operator=(EpairArchiveReader&&)      = default;

    /// Reads the named record and returns its contents as a string.
    /// Throws std::runtime_error if the record does not exist.
    std::string ReadRecord(const std::string& name);

    /// Returns true if the named record exists in the archive.
    bool HasRecord(const std::string& name);

private:
    std::unique_ptr<caffe2::serialize::PyTorchStreamReader> reader_;
};
