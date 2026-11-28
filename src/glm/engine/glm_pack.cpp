#include "glm_pack.hpp"

#include "weight/posix_read.hpp"
#include "weight/readers/pack_safetensors.hpp"
#include "weight/readers/posix_safetensors.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>

namespace strix::glm::engine::detail {

namespace {

namespace io = weight::posix_read;
constexpr io::OpenPolicy kLoadPolicy{
    .direct_switch = "STRIX_GLM_LOAD_DIRECT",
    .buffered_fallback = false,
    .drop_buffered_cache = true,
};

std::size_t dtype_width(const std::string& dtype) {
    if (dtype == "BF16" || dtype == "F16") return 2;
    if (dtype == "F32") return 4;
    return 0;
}

float bf16f(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16U;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

PackReader::PackReader(std::string dir) : dir_(std::move(dir)) {
    const std::string index_path = dir_ + "/model.safetensors.index.json";
    std::ifstream manifest(index_path, std::ios::binary);
    std::set<std::string> listed;
    for (const auto& entry : weight::read_safetensors_weight_map(manifest, index_path))
        listed.insert(entry.second);
    std::vector<std::string> files(listed.begin(), listed.end());
    // The shipped MTP layer may live beside the indexed trunk.
    constexpr const char* auxiliary = "mtp.safetensors";
    if (!listed.contains(auxiliary) && std::filesystem::is_regular_file(std::filesystem::path(dir_) / auxiliary))
        files.emplace_back(auxiliary);
    void* p = nullptr;
    if (posix_memalign(&p, io::kAlign, io::kBounce) != 0) throw std::runtime_error("bounce buffer");
    bounce_ = static_cast<std::uint8_t*>(p);
    try {
        open_shards(files);
    } catch (...) {  // the destructor does not run for a throwing constructor
        for (int fd : fds_) ::close(fd);
        std::free(bounce_);
        throw;
    }
}

// O_DIRECT by default; an O_DIRECT open failure FAILS (strict: no page cache). STRIX_GLM_LOAD_DIRECT=0 = buffered reads
// without readahead + DONTNEED after every read (advisory; the small index JSON is always read buffered).
void PackReader::open_shards(const std::vector<std::string>& files) {
    fds_.reserve(files.size());  // the push_backs below cannot throw: no opened fd is ever unowned
    direct_.reserve(files.size());
    const bool want_direct = io::wants_direct(kLoadPolicy);
    for (std::uint32_t f = 0; f < files.size(); ++f) {
        const std::string path = dir_ + "/" + files[f];
        const auto file = io::open(path, kLoadPolicy, want_direct);
        fds_.push_back(file.fd);
        direct_.push_back(file.direct ? 1 : 0);
        const auto index = weight::index_open_safetensors(file.fd, path, files[f]);
        for (const auto& raw : index.tensors) {
            TensorInfo t;
            t.dtype = raw.wire_dtype;
            t.shape = raw.extents;
            t.file = f;
            t.offset = raw.payload.range.offset;
            t.bytes = raw.payload.range.bytes;
            if (!tensors_.emplace(raw.name, std::move(t)).second) throw std::runtime_error("tensor defined twice: " + raw.name);
        }
    }
}

PackReader::~PackReader() {
    for (int fd : fds_) ::close(fd);
    std::free(bounce_);
}

std::size_t PackReader::direct_files() const { return static_cast<std::size_t>(std::count(direct_.begin(), direct_.end(), 1)); }

std::uint64_t PackReader::bounce_bytes() { return io::kBounce; }

const TensorInfo& PackReader::info(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("tensor not in pack: " + name);
    return it->second;
}

void PackReader::read(const TensorInfo& t, std::uint64_t offset, std::uint64_t n, void* dst) {
    if (offset > t.bytes || n > t.bytes - offset) throw std::runtime_error("read past tensor end");
    bytes_read_ += n;
    read_at(t.file, t.offset + offset, n, dst);
}

void PackReader::read_at(std::uint32_t file, std::uint64_t pos, std::uint64_t n, void* dst) {
    io::read({fds_[file], direct_[file] != 0}, dst, n, pos, {bounce_, io::kBounce}, kLoadPolicy, dir_);
}

std::vector<float> PackReader::floats(const std::string& name) {
    const TensorInfo& t = info(name);
    const std::size_t width = dtype_width(t.dtype);
    if (width == 0) throw std::runtime_error("unsupported dtype " + t.dtype + " for " + name);
    if (t.bytes % width != 0) throw std::runtime_error("tensor " + name + " size is not a whole number of " + t.dtype + " elements");
    std::vector<std::uint8_t> raw(t.bytes);
    read(t, 0, t.bytes, raw.data());
    std::vector<float> out;
    if (t.dtype == "BF16") {
        out.resize(t.bytes / 2);
        for (std::size_t i = 0; i < out.size(); ++i) {
            std::uint16_t b;
            std::memcpy(&b, raw.data() + 2 * i, 2);
            out[i] = bf16f(b);
        }
    } else if (t.dtype == "F32") {
        out.resize(t.bytes / 4);
        std::memcpy(out.data(), raw.data(), t.bytes);
    } else if (t.dtype == "F16") {
        out.resize(t.bytes / 2);
        for (std::size_t i = 0; i < out.size(); ++i) {
            _Float16 h;
            std::memcpy(&h, raw.data() + 2 * i, 2);
            out[i] = static_cast<float>(h);
        }
    } else {
        throw std::runtime_error("unsupported dtype " + t.dtype + " for " + name);
    }
    return out;
}

}  // namespace strix::glm::engine::detail
