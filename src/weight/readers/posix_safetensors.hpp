#pragma once

#include "strix/weight/admission.hpp"

#include <stdexcept>
#include <string>
#include <utility>

#include <sys/stat.h>

namespace strix::weight {

inline TensorIndex index_open_safetensors(int fd, const std::string& path, std::string shard) {
    std::shared_ptr<const Source> source;
    Status status = open_source(path, source, std::move(shard));
    TensorIndex index;
    if (status) status = index_safetensors(source, index);
    if (!status) throw std::runtime_error("pack " + path + ": " + status.detail);

    // Header offsets apply only to the file retained for payload reads.
    struct stat st{};
    const auto key = source_file_key(*source);
    if (::fstat(fd, &st) != 0 || static_cast<std::uint64_t>(st.st_size) != source->size() ||
        (key && *key != FileKey{static_cast<std::uint64_t>(st.st_dev), static_cast<std::uint64_t>(st.st_ino)}))
        throw std::runtime_error("pack " + path + ": shard changed while it was opened");
    return index;
}

}  // namespace strix::weight
