#pragma once
// ERNIE 5.5 Flash Preview device weight image (model adapter: names and checkpoint formats are data; the arithmetic is
// the shared row sweep core/dense_linear.hpp and its chunk decoders core/weight_decode.hpp).
//
// Weights uploads a tensor of a rank copy on first use and keeps it resident until destruction:
//   matrix(name)   a projection as a dense_linear View. FP8 E4M3 with its 128 x 128 F32 scale plane -> the row-local
//                  Format::e4m3_b128 image (BlockScaledE4M3::pack_row_blocks: weight bits = the host decode); BF16 ->
//                  Format::bf16 (raw rows). Other formats are packed by their binder and handed to upload_matrix.
//   vector(name)   any small tensor as F32 values, decoded by the host reader the engine uses (CheckpointWeights::read),
//                  so gains / biases / sinks / mixing planes are the host's own F32 values.
//   linear(m, x, y, rows)  y[r] = W x[r] for any row count (the shared sweep: 1..16 rows in one call, more rows as one
//                  grid of 16-row chunks + the tail, core/dense_linear enqueue_tight_row_chunks; every row's bits are
//                  independent of the bucket and the chunk, so the window changes nothing). FAST / TURBO lever
//                  decoded_tile (STRIX_DECODED_TILE=1, pending gate v2; EXACT never sets it): launches of more than 16
//                  rows of an e4m3_b128 / mxfp4_b32 matrix run the shared projection tile instead
//                  (core/decoded_f16_staging.hpp: x in FP16, one WMMA chain per block group; bit-changing).
//                  The pair resolver (strix/profiles/ernie.hpp) passes its FAST / TURBO values; a caller without a
//                  resolver (fixtures, the TP rank) reads the explicit environment switches, default off.
// Activations are FP32 rows [rows][inputs] -> [rows][outputs]; RoundBf16 stores BF16-rounded values (the host's
// B(Linear) store on decoder states).
#include "core/decoded_f16_staging.hpp"
#include "core/dense_linear.hpp"
#include "core/weight_decode.hpp"
#include "ernie/weight_slabs.hpp"
#include "moe_core/packed_expert_rows.hpp"
#include "strix/env_flags.hpp"
#include "strix/ernie/checkpoint.hpp"
#include "strix/ernie/inventory.hpp"
#include "strix/weight/formats/fp8_block.hpp"
#include "strix/weight/formats/microscaled.hpp"
#include "strix/weight/typed_slice.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::ernie::device {

namespace wd = core::weight_decode;
namespace dl = core::dense_linear;

struct Matrix {
    dl::View view{};
    wd::Format format = wd::Format::bf16;
    bool tile = false;  // decoded_tile lever on and the format has a tile staging (core/decoded_f16_staging.hpp)
};

inline void check(hipError_t status, const char* what) {
    if (status != hipSuccess) throw std::runtime_error(std::string("ERNIE device ") + what + ": " + hipGetErrorString(status));
}

template <bool RoundBf16 = false>
inline hipError_t linear(const Matrix& m, const float* x, float* y, unsigned rows, hipStream_t stream) {
    if (core::decoded_f16::use_decoded_tile(m.tile, rows)) {
        namespace tg = core::f16_tile_gemm;
        tg::Q8WeightProjectionGroup<1> group{};
        group.append({m.view.data, m.view.outputs, y});
        if (m.format == wd::Format::e4m3_b128)
            return tg::gemm_decoded_projections<wd::Format::e4m3_b128, RoundBf16>(x, rows, m.view.inputs, group, stream);
        if (m.format == wd::Format::mxfp4_b32)
            return tg::gemm_decoded_projections<wd::Format::mxfp4_b32, RoundBf16>(x, rows, m.view.inputs, group, stream);
    }
    // the exact sweep: whole 16-row chunks in one grid + the tail (the bits of the 16-row loop, core/dense_linear.hpp)
    switch (m.format) {
    case wd::Format::bf16: return dl::enqueue_tight_row_chunks<wd::Format::bf16, RoundBf16>(m.view, x, y, rows, stream);
    case wd::Format::e4m3_b128: return dl::enqueue_tight_row_chunks<wd::Format::e4m3_b128, RoundBf16>(m.view, x, y, rows, stream);
    case wd::Format::mxfp4_b32: return dl::enqueue_tight_row_chunks<wd::Format::mxfp4_b32, RoundBf16>(m.view, x, y, rows, stream);
    default: return hipErrorInvalidValue;
    }
}

inline bool default_decoded_tile() {
    static const bool enabled = env_flag_default_off("STRIX_DECODED_TILE");
    return enabled;
}

inline bool default_index_bf16() {
    static const bool enabled = env_flag_default_off("STRIX_ERNIE_HIP_INDEX_BF16");
    return enabled;
}

class Weights {
public:
    using Fp8 = weight::BlockScaledE4M3<128, 128, float>;

    explicit Weights(const std::string& dir, CheckpointReadPolicy policy = {}, const std::string& expert_pack = {},
                     bool decoded_tile = default_decoded_tile(), bool expert_grouping = true,
                     bool prompt_e4m3_f16 = false, bool index_bf16 = default_index_bf16())
        : decoded_tile_(decoded_tile), expert_grouping_(expert_grouping), prompt_e4m3_f16_(prompt_e4m3_f16),
          index_bf16_(index_bf16) {
        Inventory inventory;
        if (const auto status = inspect_weights(dir, inventory); !status)
            throw std::runtime_error("ERNIE device inventory: " + status.detail);
        if (!expert_pack.empty()) {
            constexpr auto layers = [] {
                unsigned count = 0;
                for (unsigned layer = 0; layer < kLayerCount; ++layer)
                    if (layer_has_moe(layer)) ++count;
                return count;
            }();
            expert_pack_ = std::make_unique<moe_core::PackedExpertRows>(
                dir, expert_pack, data::weights::expert_pack::role, std::size_t{layers} * kExpertCount * 3U,
                data::moe::moe_latent_size, data::moe::moe_intermediate_size, [&](std::string_view name) {
                    const auto it = inventory.tensors.find(name);
                    return it != inventory.tensors.end() && is_target_expert(it->second);
                });
        }
        host_ = std::make_unique<CheckpointWeights>(std::move(inventory), policy);
    }
    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;
    ~Weights() {
        for (auto* p : owned_) (void)hipFree(p);
    }

    [[nodiscard]] const Inventory& inventory() const { return host_->inventory(); }
    [[nodiscard]] const CheckpointWeights& host() const { return *host_; }
    [[nodiscard]] std::size_t device_bytes() const { return bytes_; }
    [[nodiscard]] bool has(const std::string& name) const { return inventory().tensors.contains(name); }

    const Matrix& matrix(const std::string& name) {
        if (const auto it = matrices_.find(name); it != matrices_.end()) return it->second;
        const auto& t = tensor(name);
        if (t.shape.size() != 2U) throw std::runtime_error("ERNIE device: not a matrix: " + name);
        const auto rows = static_cast<std::size_t>(t.shape[0]), columns = static_cast<std::size_t>(t.shape[1]);
        if (expert_pack_ && is_target_expert(t)) {
            const auto image = expert_pack_->sp2_image(name);
            return upload_matrix(name, wd::Format::sp2_b32, unsigned(columns * 2U), unsigned(rows), image);
        }
        const auto window = row_window(name, rows);  // tensor-parallel share: rows [first, first + count)
        if (t.wire_dtype == "BF16") {
            std::vector<std::uint8_t> image(rows * columns * 2U);
            read_raw(t, image, name);
            const auto bytes = std::span<const std::uint8_t>(image).subspan(window.first * columns * 2U, window.second * columns * 2U);
            return upload_matrix(name, wd::Format::bf16, unsigned(columns), unsigned(window.second), bytes);
        }
        if (t.wire_dtype == "I8" && window.second != rows) throw std::runtime_error("ERNIE device: no row window for MXFP4 " + name);
        if (t.wire_dtype == "I8") {  // split MXFP4 expert matrix: two E2M1 per byte + one E8M0 per 32 inputs
            const auto& s = tensor(inverse_scale_name(name));
            const auto inputs = columns * 2U, blocks = inputs / 32U;
            if (inputs % 32U != 0U || s.wire_dtype != "F8_E8M0" || s.shape != std::vector<std::uint64_t>{rows, blocks})
                throw std::runtime_error("ERNIE device: MXFP4 scale plane of " + name);
            std::vector<std::uint8_t> codes(rows * columns), scales(rows * blocks);
            read_raw(t, codes, name);
            read_raw(s, scales, inverse_scale_name(name));
            const auto row_bytes = wd::row_bytes(wd::Format::mxfp4_b32, inputs);
            std::vector<std::uint8_t> image(rows * row_bytes);
            for (std::size_t o = 0; o < rows; ++o)
                weight::microscaled::pack_mxfp4_row_blocks(std::span<const std::uint8_t>(codes).subspan(o * columns, columns),
                                                           std::span<const std::uint8_t>(scales).subspan(o * blocks, blocks),
                                                           std::span(image.data() + o * row_bytes, row_bytes));
            return upload_matrix(name, wd::Format::mxfp4_b32, unsigned(inputs), unsigned(rows), image);
        }
        if (t.wire_dtype != "F8_E4M3" || columns % 128U != 0U)
            throw std::runtime_error("ERNIE device: no row image for " + name + " (" + t.wire_dtype + ")");
        std::vector<std::uint8_t> codes(rows * columns);
        read_raw(t, codes, name);
        std::vector<float> scales(Fp8::scale_rows(rows) * Fp8::scale_columns(columns));
        const auto& s = tensor(inverse_scale_name(name));
        weight::RawTensor raw{};
        raw.name = inverse_scale_name(name);
        raw.wire_dtype = s.wire_dtype;
        raw.payload = s.payload;
        if (!weight::read_float_slice(raw, scales)) throw std::runtime_error("ERNIE device: scale plane of " + name);
        release_pages(s.payload);
        const Fp8 fp8(codes, scales, rows, columns);
        const auto row_bytes = wd::row_bytes(wd::Format::e4m3_b128, columns);
        std::vector<std::uint8_t> image(window.second * row_bytes);
        for (std::size_t o = 0; o < window.second; ++o)
            fp8.pack_row_blocks(window.first + o, std::span(image.data() + o * row_bytes, row_bytes));
        return upload_matrix(name, wd::Format::e4m3_b128, unsigned(columns), unsigned(window.second), image);
    }

    // Tensor-parallel share of a projection (before its first matrix()): the device image keeps output rows
    // [first, first + count) only (FP8 / BF16; a row's image and bits are those of the whole matrix: row-local scales).
    void set_row_window(const std::string& name, std::size_t first, std::size_t count) {
        if (matrices_.contains(name)) throw std::logic_error("ERNIE device: row window after upload: " + name);
        windows_[name] = {first, count};
    }
    // A row image packed by the caller (format-specific binder), registered under `key`.
    const Matrix& upload_matrix(const std::string& key, wd::Format format, unsigned inputs, unsigned outputs,
                                std::span<const std::uint8_t> image) {
        const auto row_bytes = wd::row_bytes(format, inputs);
        if (image.size() != std::size_t{outputs} * row_bytes) throw std::runtime_error("ERNIE device: image size " + key);
        auto* d = static_cast<std::uint8_t*>(allocate(image.size()));
        check(hipMemcpy(d, image.data(), image.size(), hipMemcpyHostToDevice), "upload matrix");
        const bool tile = (decoded_tile_ || (prompt_e4m3_f16_ && format == wd::Format::e4m3_b128)) &&
                          core::decoded_f16::fits_decoded(format, inputs, 1U);
        return matrices_[key] = Matrix{dl::View{d, inputs, outputs, row_bytes}, format, tile};
    }

    // The host decode of a whole tensor (or `count` elements from `first`) as F32 on the device.
    const float* vector(const std::string& name, std::size_t count = 0, std::size_t first = 0) {
        const auto key = name + "#" + std::to_string(first) + "+" + std::to_string(count);
        if (const auto it = vectors_.find(key); it != vectors_.end()) return it->second;
        if (count == 0) {
            count = 1;
            for (const auto extent : tensor(name).shape) count *= static_cast<std::size_t>(extent);
        }
        std::vector<float> values(count);
        host_->read(name, values, first);
        return vectors_[key] = upload_floats(values);
    }

    // Caller-derived F32 data (tables, folded matrices) kept with the weights.
    float* upload_floats(std::span<const float> values) {
        auto* d = static_cast<float*>(allocate(values.size_bytes()));
        check(hipMemcpy(d, values.data(), values.size_bytes(), hipMemcpyHostToDevice), "upload vector");
        return d;
    }

    // The host F32 decode (for binders that fold or reorder on the host before upload).
    [[nodiscard]] std::vector<float> host_values(const std::string& name, std::size_t count = 0, std::size_t first = 0) const {
        if (count == 0) {
            count = 1;
            for (const auto extent : tensor(name).shape) count *= static_cast<std::size_t>(extent);
        }
        std::vector<float> values(count);
        host_->read(name, values, first);
        return values;
    }

    [[nodiscard]] const Tensor& tensor(const std::string& name) const {
        const auto it = inventory().tensors.find(name);
        if (it == inventory().tensors.end()) throw std::runtime_error("ERNIE device: missing tensor " + name);
        return it->second;
    }
    // Reads the stored bytes, then drops the whole file pages of the tensor from the page cache: on a unified-memory
    // node a cached checkpoint and its device image would otherwise both hold host memory (a page the tensor shares
    // with a neighbour stays; a later read of the tensor reads the file again, the bytes are unchanged).
    void read_raw(const Tensor& t, std::span<std::uint8_t> out, const std::string& name) const {
        if (t.payload.range.bytes != out.size() || !weight::read_slice(t.payload, std::as_writable_bytes(out)))
            throw std::runtime_error("ERNIE device: read " + name);
        release_pages(t.payload);
    }

    [[nodiscard]] bool decoded_tile() const { return decoded_tile_; }
    [[nodiscard]] bool grouped_experts() const { return decoded_tile_ && expert_grouping_; }
    // BF16 tensor scores of the MLA sparse index (index_bf16): only launches that take the flash attend read it.
    [[nodiscard]] bool index_bf16() const { return decoded_tile_ && index_bf16_; }

    // Device memory kept with the weights: images of up to 32 MiB share 64 MiB slabs at 256-byte alignment, larger
    // ones get their own allocation (ernie/weight_slabs.hpp). device_bytes() counts the requested bytes.
    void* allocate(std::size_t bytes) {
        const auto at = slabs_.place(bytes, [this](std::uint64_t n) {
            void* p = nullptr;
            check(hipMalloc(&p, static_cast<std::size_t>(n)), "allocate");
            owned_.push_back(p);
            return reinterpret_cast<std::uintptr_t>(p);
        });
        bytes_ += bytes;
        return reinterpret_cast<void*>(at);
    }
    // Device bytes held for the images (slabs and direct allocations).
    [[nodiscard]] std::size_t held_bytes() const { return static_cast<std::size_t>(slabs_.held_bytes()); }

private:
    static void release_pages(const weight::Slice& slice) {
        if (slice.source) (void)slice.source->release(slice.range);
    }
    static bool is_target_expert(const Tensor& t) {
        return t.module == Module::routed_expert && !t.drafter && t.wire_dtype == "I8";
    }

    std::unique_ptr<CheckpointWeights> host_;
    std::unique_ptr<moe_core::PackedExpertRows> expert_pack_;
    std::map<std::string, Matrix> matrices_;
    std::map<std::string, std::pair<std::size_t, std::size_t>> windows_;  // set_row_window: name -> (first, count)
    std::pair<std::size_t, std::size_t> row_window(const std::string& name, std::size_t rows) const {
        const auto it = windows_.find(name);
        if (it == windows_.end()) return {0, rows};
        if (it->second.second == 0U || it->second.first + it->second.second > rows)
            throw std::runtime_error("ERNIE device: row window outside " + name);
        return it->second;
    }
    bool decoded_tile_, expert_grouping_, prompt_e4m3_f16_, index_bf16_;
    std::map<std::string, const float*> vectors_;
    WeightSlabs slabs_;
    std::vector<void*> owned_;  // every slab and direct allocation
    std::size_t bytes_ = 0;
};

} // namespace strix::ernie::device
