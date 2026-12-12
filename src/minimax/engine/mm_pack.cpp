// MiniMax engine: safetensors pack index and O_DIRECT reads (see mm_common.hpp).
#include "mm_common.hpp"
#include "core/weight_file_source.hpp"
#include "strix/minimax/model_assets.hpp"
#include "strix/minimax/model_description.hpp"
#include "strix/numeric/bf16_bits.hpp"

#include "weight/posix_read.hpp"
#include "weight/readers/posix_safetensors.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <set>

namespace strix::minimax::engine::detail {

namespace {

namespace io = weight::posix_read;
constexpr io::OpenPolicy kLoadPolicy{
    .direct_switch = "STRIX_MM_LOAD_DIRECT",
    .buffered_fallback = true,
    .drop_buffered_cache = false,
};

// Keep ownership on the constructor stack until PackReader is fully initialized.
struct OwnedFd {
    int value;
    explicit OwnedFd(int fd) noexcept : value(fd) {}
    ~OwnedFd() { if (value >= 0) ::close(value); }
    OwnedFd(const OwnedFd&) = delete;
    OwnedFd& operator=(const OwnedFd&) = delete;
    OwnedFd(OwnedFd&& other) noexcept : value(other.release()) {}
    int release() noexcept { const int fd = value; value = -1; return fd; }
};

}  // namespace

PackReader::PackReader(std::string dir) : dir_(std::move(dir)) {
    const auto files = assets::pack_shards(dir_, &snapshot_);
    const auto root = std::filesystem::canonical(dir_);
    const bool want_direct = io::wants_direct(kLoadPolicy);
    const bool check_description = description::check_enabled();
    std::set<std::pair<std::uint64_t,std::uint64_t>> indexed_files;
    weight::TensorIndex common; common.container = weight::Container::safetensors; common.schema = "safetensors@1";
    std::vector<OwnedFd> opened;
    opened.reserve(files.size());
    for (std::uint32_t f = 0; f < files.size(); ++f) {
        const auto& entry = files[f];
        const auto path = entry.path.string();
        const auto file = io::open(path, kLoadPolicy, want_direct);
        opened.emplace_back(file.fd);
        const int fd = file.fd;
        direct_.push_back(file.direct ? 1 : 0);
        fds_.push_back(fd);
        auto capture = loaded_file(path, fd, true);
        const auto identity = weight::verify_open_shard(file, entry, root, kLoadPolicy);
        if (identity != capture.identity) throw std::runtime_error("shard changed during admission: " + entry.name);
        snapshot_.push_back(capture);
        // Preserve path-based verification as well as the retained descriptor.
        capture.fd = -1;
        snapshot_.push_back(capture);
        // Aliases retain their receipts and contribute a single tensor table.
        if (!indexed_files.emplace(capture.identity.dev, capture.identity.ino).second) continue;
        const auto shard = weight::index_open_safetensors(
            fd, path, std::filesystem::absolute(entry.path).lexically_relative(
                          std::filesystem::absolute(dir_)).generic_string(), identity);
        description::validate_index(shard, check_description);
        common.tensors.insert(common.tensors.end(), shard.tensors.begin(), shard.tensors.end());
        for (const auto& raw : shard.tensors) {
            TensorInfo t;
            t.dtype = raw.wire_dtype;
            t.shape = raw.extents;
            t.file = f;
            t.offset = raw.payload.range.offset;
            t.bytes = raw.payload.range.bytes;
            if (!tensors_.emplace(raw.name, std::move(t)).second)
                throw std::runtime_error("duplicate tensor across safetensors shards: " + raw.name);
        }
    }
    auto admission = weight::bind_minimax(common, weights_);
    if (!admission) throw std::runtime_error("MiniMax admission: " + admission.detail);
    for (std::size_t f = 0; f < fds_.size(); ++f)
        sources_.push_back(std::make_unique<strix::core::FileWeightSource>(fds_[f], direct_[f] != 0));
    void* p = nullptr;
    if (posix_memalign(&p, io::kAlign, io::kBounce) != 0) throw std::runtime_error("bounce buffer");
    bounce_ = static_cast<std::uint8_t*>(p);
    for (auto& fd : opened) (void)fd.release();
}

PackReader::~PackReader() {
    for (int fd : fds_) ::close(fd);
    std::free(bounce_);
}

const TensorInfo& PackReader::info(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("tensor not in pack: " + name);
    return it->second;
}

void PackReader::read(const TensorInfo& t, std::uint64_t offset, std::uint64_t n, void* dst) {
    if (offset > t.bytes || n > t.bytes - offset) throw std::runtime_error("read past tensor end");
    bytes_read_ += n;
    io::read({fds_[t.file], direct_[t.file] != 0}, dst, n, t.offset + offset,
             {bounce_, io::kBounce}, kLoadPolicy, dir_);
}

std::vector<float> PackReader::floats(const std::string& name) {
    const TensorInfo& t = info(name);
    std::vector<std::uint8_t> raw(t.bytes);
    read(t, 0, t.bytes, raw.data());
    std::vector<float> out;
    if (t.dtype == "BF16") {
        out.resize(t.bytes / 2);
        for (std::size_t i = 0; i < out.size(); ++i) {
            std::uint16_t b;
            std::memcpy(&b, raw.data() + 2 * i, 2);
            out[i] = numeric::bf16_bits::bf16_to_float(b);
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

}  // namespace strix::minimax::engine::detail
