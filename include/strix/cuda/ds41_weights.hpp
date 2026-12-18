#pragma once

// Tensors of a deepseek41 GGUF (the full model or a subset with the same names) by name: host bytes of a tensor or of
// part of it (portable positioned reads, no mapping), and a device copy on first use uploaded through a bounded pinned
// staging ring (multi-threaded positioned/direct reads overlapped with async H2D on a dedicated non-blocking copy stream).
// Optional requantization overlay (strix/ds41_weight_overlay.hpp semantics): a small GGUF whose tensors replace tensors
// of the model by name, each with the model's shape, storage type and byte size (only the bytes differ), so every
// kernel and declared order is unchanged. Routed-expert tensors may not be overlaid (the expert readers use the model
// file's offsets).

#include "strix/cuda/core/staged_upload.hpp"
#include "strix/cuda/ds41_common.hpp"

#include "strix/deepseek41_model.hpp"

#include "strix/weight/formats/bf16_exponent_band.hpp"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::ds41::cuda {

class TensorFile {
public:
    explicit TensorFile(std::string path, std::string overlay = {})
        : path_(std::move(path)), info_(deepseek41::read_file(path_)), file_(path_) {
        for (const auto& t : info_.tensors) index_[t.name] = &t;
        if (overlay.empty()) return;
        overlay_path_ = std::move(overlay);
        overlay_info_ = gguf::read_file(overlay_path_);
        overlay_file_.open(overlay_path_);
        for (const auto& t : overlay_info_.tensors) {
            const auto it = index_.find(t.name);
            if (it == index_.end()) throw std::runtime_error("weights overlay: " + t.name + " is not a model tensor");
            const auto& m = *it->second;
            if (m.dimensions != t.dimensions || m.ggml_type != t.ggml_type || m.byte_size != t.byte_size)
                throw std::runtime_error("weights overlay: " + t.name + " differs from the model in shape, type or size");
            if (t.name.ends_with("_exps.weight")) throw std::runtime_error("weights overlay: routed-expert tensors are not supported");
            overlay_index_[t.name] = &t;
            overlay_bytes_ += t.byte_size;
        }
        if (const auto* id = overlay_info_.find_metadata("ds41.requant.identity"); id != nullptr && id->string_value)
            overlay_identity_ = *id->string_value;
        else
            throw std::runtime_error("weights overlay: missing ds41.requant.identity");
    }
    // "" without an overlay, else: path, identity, tensor count and bytes
    [[nodiscard]] std::string overlay_description() const {
        if (overlay_path_.empty()) return {};
        return overlay_path_ + " identity " + overlay_identity_ + " tensors " + std::to_string(overlay_index_.size()) + " bytes " +
               std::to_string(overlay_bytes_);
    }
    [[nodiscard]] const gguf::FileInfo& info() const { return info_; }
    [[nodiscard]] const gguf::TensorInfo& tensor(const std::string& name) const {
        const auto t = index_.find(name);
        if (t == index_.end()) throw std::runtime_error("weights file has no tensor " + name);
        return *t->second;
    }
    [[nodiscard]] deepseek41::Config config() const {
        const auto* e = info_.find_metadata("deepseek41.config");
        if (!e || !e->string_value) throw std::runtime_error("weights file has no deepseek41.config");
        return deepseek41::parse_config_json(*e->string_value);
    }
    // bytes [offset, offset + size) of a tensor (size 0 = to its end)
    [[nodiscard]] std::vector<std::uint8_t> host(const std::string& name, std::uint64_t offset = 0, std::uint64_t size = 0) const {
        const auto& t = tensor(name);
        if (offset > t.byte_size) throw std::runtime_error("read outside tensor " + name);
        if (size == 0) size = t.byte_size - offset;
        if (size > t.byte_size - offset) throw std::runtime_error("read outside tensor " + name);
        std::vector<std::uint8_t> out(size);
        const auto src = locate(name, t);
        src.first->read_exact(src.second + offset, size, out.data());
        return out;
    }
    template <class T>
    [[nodiscard]] std::vector<T> host_as(const std::string& name) const {
        const auto b = host(name);
        std::vector<T> out(b.size() / sizeof(T));
        std::copy_n(b.data(), out.size() * sizeof(T), reinterpret_cast<std::uint8_t*>(out.data()));
        return out;
    }
    // Admit only bitwise BF16 expansions, including signed zeros and NaN payloads.
    bool try_band(const std::string& name, unsigned rows, unsigned width,
                  DeviceBuffer<std::uint8_t>& device, std::size_t& pitch) {
        const auto& t = tensor(name);
        if (t.ggml_type != 0 || t.byte_size != std::size_t(rows) * width * 4) return false;
        auto image = ::strix::weight::bf16_band::pack_expanded(host_as<float>(name), rows, width);
        if (image.bytes.empty()) return false;
        device.resize(image.bytes.size());
        uploader_.upload_from_host(device.get(), image.bytes.data(), image.bytes.size());
        pitch = image.plan.pitch;
        return true;
    }
    // F16 projections may store exact expansions of BF16 weights. Admit only
    // finite values whose FP32 bit pattern survives the BF16 representation.
    const std::uint16_t* projection(const std::string& name, const std::uint8_t*& band) {
        const auto& t = tensor(name);
        band = nullptr;
        if (t.ggml_type != 1 || t.dimensions.size() != 2) return device_f16_async(name);
        const auto image = ::strix::weight::bf16_band::pack_half(host_as<std::uint16_t>(name), t.dimensions[1], t.dimensions[0]);
        if (image.bytes.empty()) return device_f16_async(name);
        auto& dst = bands_[name];
        if (!dst.size()) {
            dst.resize(image.bytes.size());
            uploader_.upload_from_host(dst.get(), image.bytes.data(), image.bytes.size());
        }
        band = dst.get();
        return nullptr;
    }
    // Queues a pipelined pinned H2D upload without stalling the host; call order_uploads(stream) or drain_uploads()
    // before reading the returned pointer on another stream.
    const std::uint8_t* device_async(const std::string& name) {
        auto it = device_.find(name);
        if (it != device_.end()) return it->second.get();
        const auto& t = tensor(name);
        DeviceBuffer<std::uint8_t> buf(t.byte_size);
        const auto src = locate(name, t);
        const ::strix::cuda::core::PinnedUploadRing::FileRange range{src.first, src.second, buf.get(), t.byte_size};
        uploader_.upload_file_ranges({&range, 1U});
        return device_.emplace(name, std::move(buf)).first->second.get();
    }
    const float* device_f32_async(const std::string& name) { return reinterpret_cast<const float*>(device_async(name)); }
    const std::uint16_t* device_f16_async(const std::string& name) { return reinterpret_cast<const std::uint16_t*>(device_async(name)); }
    const std::uint8_t* device(const std::string& name) {
        const auto it = device_.find(name);
        if (it != device_.end()) {
            uploader_.drain();
            return it->second.get();
        }
        const auto* ptr = device_async(name);
        uploader_.drain();
        return ptr;
    }
    const float* device_f32(const std::string& name) { return reinterpret_cast<const float*>(device(name)); }
    const std::uint16_t* device_f16(const std::string& name) { return reinterpret_cast<const std::uint16_t*>(device(name)); }
    // Streams concatenated tensors directly from disk into `dst` (caller ensures `dst` has room for their combined
    // bytes) and orders `consumer_stream` after the H2D transfer without stalling the host.
    std::size_t upload_concat(const std::vector<std::string>& names, std::uint8_t* dst, cudaStream_t consumer_stream) {
        std::vector<::strix::cuda::core::PinnedUploadRing::FileRange> ranges;
        ranges.reserve(names.size());
        std::size_t at = 0;
        for (const auto& n : names) {
            const auto& t = tensor(n);
            const auto src = locate(n, t);
            ranges.push_back({src.first, src.second, dst + at, t.byte_size});
            at += t.byte_size;
        }
        uploader_.upload_file_ranges(ranges);
        uploader_.order_after(consumer_stream);
        return at;
    }
    void wait_for_consumer(cudaEvent_t ready) {
        STRIX_CUDA_CHECK(cudaStreamWaitEvent(uploader_.stream(), ready, 0U));
    }
    void order_uploads(cudaStream_t consumer_stream) { uploader_.order_after(consumer_stream); }
    void drain_uploads() { uploader_.drain(); }
    void release_staging() noexcept { uploader_.release(); }
    void release(const std::string& name) { device_.erase(name); bands_.erase(name); }

private:
    [[nodiscard]] std::pair<const ::strix::cuda::core::PositionedFile*, std::uint64_t> locate(
        const std::string& name, const gguf::TensorInfo& t) const noexcept {
        const auto o = overlay_index_.find(name);
        if (o != overlay_index_.end()) return {&overlay_file_, o->second->absolute_offset};
        return {&file_, t.absolute_offset};
    }

    std::string path_;
    gguf::FileInfo info_;
    ::strix::cuda::core::PositionedFile file_;
    std::map<std::string, const gguf::TensorInfo*> index_;
    std::string overlay_path_, overlay_identity_;
    gguf::FileInfo overlay_info_;
    ::strix::cuda::core::PositionedFile overlay_file_;
    std::map<std::string, const gguf::TensorInfo*> overlay_index_;
    std::uint64_t overlay_bytes_ = 0;
    ::strix::cuda::core::PinnedUploadRing uploader_;
    std::map<std::string, DeviceBuffer<std::uint8_t>> device_, bands_;
};

}  // namespace strix::ds41::cuda
