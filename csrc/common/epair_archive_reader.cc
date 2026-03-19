#include "epair_archive_reader.h"

#include <stdexcept>
#include <string>

#include <caffe2/serialize/file_adapter.h>
#include <caffe2/serialize/inline_container.h>

EpairArchiveReader::EpairArchiveReader(const std::string& epair_path) {
    try {
        reader_ = std::make_unique<caffe2::serialize::PyTorchStreamReader>(epair_path);
    } catch (const std::exception& e) {
        throw std::runtime_error(
            std::string("EpairArchiveReader: failed to open '") + epair_path + "': " + e.what());
    }
}

EpairArchiveReader::~EpairArchiveReader() = default;

std::string EpairArchiveReader::ReadRecord(const std::string& name) {
    if (!reader_->hasRecord(name)) {
        throw std::runtime_error(
            std::string("EpairArchiveReader: record not found: '") + name + "'");
    }
    auto [data, size] = reader_->getRecord(name);
    return std::string(static_cast<const char*>(data.get()), size);
}

bool EpairArchiveReader::HasRecord(const std::string& name) {
    return reader_->hasRecord(name);
}
