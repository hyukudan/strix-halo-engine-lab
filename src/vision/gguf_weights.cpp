#include "strix/vision/gguf_weights.hpp"

#include "strix/weight/tensor_access.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <stdexcept>
#include <utility>

namespace strix::vision {
namespace {

// Admission before allocation: nothing is allocated from the file's own length until that length is inside the
// budget and the header (bounded by `limits`) describes a well-formed file of exactly that length.
std::vector<std::byte> read_all(const std::filesystem::path& path, const gguf::Limits& limits, const HostBudget& budget) {
    const std::string name = path.filename().string();
    std::shared_ptr<const weight::Source> source;
    if (auto status = weight::open_source_path(path, source); !status)
        throw std::runtime_error("vision weights: cannot open " + name + ": " + status.detail);
    const auto size = source->size();
    if (budget.exact_bytes != 0 && size != budget.exact_bytes)
        throw std::invalid_argument("vision weights: " + name + " is " + std::to_string(size) + " bytes, the admitted file is " +
                                    std::to_string(budget.exact_bytes));
    if (size > budget.max_bytes || std::cmp_greater(size, std::numeric_limits<std::size_t>::max()) ||
        std::cmp_greater(size, std::numeric_limits<std::streamsize>::max()))
        throw std::invalid_argument("vision weights: " + name + " is " + std::to_string(size) + " bytes, over the host budget of " +
                                    std::to_string(budget.max_bytes));
    gguf::FileInfo header;
    if (auto status = weight::load_gguf(source, header, limits); !status)
        throw std::runtime_error(status.detail);
    if (budget.admit) budget.admit(header);
    std::vector<std::byte> bytes(static_cast<std::size_t>(size));
    std::size_t done = 0;
    while (done < bytes.size()) {  // bounded chunks: one read of several GiB is not portable
        const std::size_t chunk = std::min<std::size_t>(bytes.size() - done, std::size_t{256} << 20U);
        if (auto status = weight::read_slice({source, {done, chunk}}, std::span(bytes).subspan(done, chunk)); !status)
            throw std::runtime_error("vision weights: " + status.detail);
        done += chunk;
    }
    return bytes;
}

}  // namespace

GgufWeights::GgufWeights(const std::filesystem::path& path, const gguf::Limits& limits, const HostBudget& budget)
    : bytes_(std::make_shared<const std::vector<std::byte>>(read_all(path, limits, budget))),
      owner_(weight::view_source(*bytes_, bytes_)) {
    if (auto status = weight::load_gguf(owner_, info_, limits); !status) throw std::runtime_error(status.detail);
    index();
}

GgufWeights::GgufWeights(gguf::FileInfo info, std::vector<std::byte> bytes)
    : info_(std::move(info)), bytes_(std::make_shared<const std::vector<std::byte>>(std::move(bytes))),
      owner_(weight::view_source(*bytes_, bytes_)) {
    index();
}

GgufWeights GgufWeights::from_index(const std::filesystem::path& path, std::vector<gguf::TensorInfo> tensors,
                                    std::span<const std::string_view> prefixes, const HostBudget& budget) {
    std::ranges::sort(tensors, {}, &gguf::TensorInfo::name);
    std::vector<weight::TensorSpec> specs;
    for (const auto& t : tensors) {
        if (t.ggml_type != 30 || t.dimensions.empty() || t.dimensions.size() > 4)
            throw std::invalid_argument("vision: expected BF16 tensor " + t.name);
        specs.push_back({t.name, "BF16", {t.dimensions.rbegin(), t.dimensions.rend()}});
    }
    weight::TensorLookup lookup;
    const weight::TensorSchema schema{weight::Container::safetensors, "safetensors@1", specs, {}};
    if (auto status = lookup.open_safetensors_index(path.string(), schema, prefixes); !status)
        throw std::invalid_argument("vision index: " + status.detail);
    gguf::FileInfo info;
    info.tensors = std::move(tensors);
    info.file_size = 0;
    for (auto& t : info.tensors) {
        t.byte_size = lookup.find(t.name)->payload.range.bytes;
        if (t.byte_size > budget.max_bytes - info.file_size)
            throw std::invalid_argument("vision index: over host budget");
        t.relative_offset = t.absolute_offset = info.file_size;
        info.file_size += t.byte_size;
        t.absolute_end = info.file_size;
    }
    if ((budget.exact_bytes && budget.exact_bytes != info.file_size) || !std::in_range<std::size_t>(info.file_size))
        throw std::invalid_argument("vision index: wrong payload size");
    if (budget.admit) budget.admit(info);
    std::vector<std::byte> bytes(static_cast<std::size_t>(info.file_size));
    for (const auto& t : info.tensors) {
        auto dst = std::span(bytes).subspan(t.absolute_offset, t.byte_size);
        if (auto status = weight::read_slice(lookup.find(t.name)->payload, dst); !status)
            throw std::runtime_error("vision index: " + t.name + ": " + status.detail);
    }
    return {std::move(info), std::move(bytes)};
}

void GgufWeights::index() {
    for (std::size_t i = 0; i < info_.tensors.size(); ++i)
        if (!by_name_.emplace(info_.tensors[i].name, i).second)
            throw std::invalid_argument("vision weights: duplicate tensor " + info_.tensors[i].name);
}

void GgufWeights::release_payload() {
    auto empty = std::make_shared<const std::vector<std::byte>>();
    by_name_.clear();
    weights_.clear();
    owner_.reset();
    bytes_ = std::move(empty);
}

bool GgufWeights::has(std::string_view name) const { return by_name_.find(std::string(name)) != by_name_.end(); }

Tensor GgufWeights::tensor(std::string_view name) {
    const auto it = by_name_.find(std::string(name));
    if (it == by_name_.end()) throw std::out_of_range("vision weights: no tensor " + std::string(name));
    const gguf::TensorInfo& t = info_.tensors[it->second];
    Tensor out;
    std::size_t element = 0;
    switch (t.ggml_type) {
        case 0: out.type = Tensor::Type::f32; element = 4; break;
        case 1: out.type = Tensor::Type::f16; element = 2; break;
        case 30: out.type = Tensor::Type::bf16; element = 2; break;
        default: throw std::invalid_argument("vision weights: tensor " + t.name + " has an unsupported storage type");
    }
    if (t.dimensions.empty() || t.dimensions.size() > 4) throw std::invalid_argument("vision weights: tensor " + t.name + " has unsupported rank");
    std::uint64_t rows = t.dimensions.back(), cols = 1;
    if (t.dimensions.size() == 1) {
        cols = 1;
    } else {
        for (std::size_t d = 0; d + 1 < t.dimensions.size(); ++d) {
            if (t.dimensions[d] != 0 && cols > std::numeric_limits<std::uint64_t>::max() / t.dimensions[d])
                throw std::invalid_argument("vision weights: tensor " + t.name + " is too large");
            cols *= t.dimensions[d];
        }
    }
    if (rows == 0 || cols == 0 || rows > std::numeric_limits<std::uint64_t>::max() / cols / element ||
        rows * cols * element != t.byte_size || t.absolute_offset % element != 0)
        throw std::invalid_argument("vision weights: tensor " + t.name + " does not fit the file");
    weight::RawTensor raw;
    if (auto status = weight::index_gguf_tensor(info_, t, owner_, raw); !status)
        throw std::invalid_argument("vision weights: tensor " + t.name + " does not fit the file");
    const auto id = raw.id;
    weight::TensorIndex index;
    index.container = weight::Container::gguf;
    index.owner = owner_;
    index.tensors.push_back(std::move(raw));
    weight::WeightMap admitted;
    auto status = weight::bind_vision(index,admitted);
    if (!status) throw std::invalid_argument("vision weight admission: " + status.detail);
    if (std::none_of(weights_.begin(),weights_.end(),[&](const auto& e){ return e.binding.tensor == id; }))
        weights_.insert(weights_.end(),admitted.begin(),admitted.end());
    out.data = bytes_->data() + t.absolute_offset;
    out.rows = static_cast<std::size_t>(rows);
    out.cols = static_cast<std::size_t>(cols);
    return out;
}

}  // namespace strix::vision
