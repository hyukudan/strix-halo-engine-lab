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
//   linear(m, x, y, rows)  y[r] = W x[r] for any row count (the shared sweep runs 1..16 rows per launch; every row's
//                  bits are independent of the bucket, so chunking the rows changes nothing). FAST / TURBO lever
//                  decoded_tile (STRIX_DECODED_TILE=1, pending gate v2; EXACT never sets it): launches of more than 16
//                  rows of an e4m3_b128 / mxfp4_b32 matrix run the shared projection tile instead
//                  (core/decoded_f16_staging.hpp: x in FP16, one WMMA chain per block group; bit-changing).
// Activations are FP32 rows [rows][inputs] -> [rows][outputs]; RoundBf16 stores BF16-rounded values (the host's
// B(Linear) store on decoder states).
#include "core/decoded_f16_staging.hpp"
#include "core/dense_linear.hpp"
#include "core/weight_decode.hpp"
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
        tg::Q8ProjectionGroup<1> group{};
        group.append({m.view.data, m.view.outputs, y});
        if (m.format == wd::Format::e4m3_b128)
            return tg::gemm_decoded_projections<wd::Format::e4m3_b128, RoundBf16>(x, rows, m.view.inputs, group, stream);
        if (m.format == wd::Format::mxfp4_b32)
            return tg::gemm_decoded_projections<wd::Format::mxfp4_b32, RoundBf16>(x, rows, m.view.inputs, group, stream);
    }
    for (unsigned first = 0; first < rows; first += 16U) {
        const unsigned n = rows - first < 16U ? rows - first : 16U;
        const float* in = x + std::size_t{first} * m.view.inputs;
        float* out = y + std::size_t{first} * m.view.outputs;
        hipError_t status = hipErrorInvalidValue;
        switch (m.format) {
        case wd::Format::bf16: status = dl::enqueue_tight_rows<wd::Format::bf16, RoundBf16>(m.view, in, out, n, stream); break;
        case wd::Format::e4m3_b128:
            status = dl::enqueue_tight_rows<wd::Format::e4m3_b128, RoundBf16>(m.view, in, out, n, stream);
            break;
        case wd::Format::mxfp4_b32:
            status = dl::enqueue_tight_rows<wd::Format::mxfp4_b32, RoundBf16>(m.view, in, out, n, stream);
            break;
        default: break;
        }
        if (status != hipSuccess) return status;
    }
    return hipSuccess;
}

class Weights {
public:
    using Fp8 = weight::BlockScaledE4M3<128, 128, float>;

    explicit Weights(const std::string& dir, CheckpointReadPolicy policy = {}, const std::string& expert_pack = {}) {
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
        if (t.wire_dtype == "BF16") {
            std::vector<std::uint8_t> image(rows * columns * 2U);
            read_raw(t, image, name);
            return upload_matrix(name, wd::Format::bf16, unsigned(columns), unsigned(rows), image);
        }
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
        const Fp8 fp8(codes, scales, rows, columns);
        const auto row_bytes = wd::row_bytes(wd::Format::e4m3_b128, columns);
        std::vector<std::uint8_t> image(rows * row_bytes);
        for (std::size_t o = 0; o < rows; ++o) fp8.pack_row_blocks(o, std::span(image.data() + o * row_bytes, row_bytes));
        return upload_matrix(name, wd::Format::e4m3_b128, unsigned(columns), unsigned(rows), image);
    }

    // A row image packed by the caller (format-specific binder), registered under `key`.
    const Matrix& upload_matrix(const std::string& key, wd::Format format, unsigned inputs, unsigned outputs,
                                std::span<const std::uint8_t> image) {
        const auto row_bytes = wd::row_bytes(format, inputs);
        if (image.size() != std::size_t{outputs} * row_bytes) throw std::runtime_error("ERNIE device: image size " + key);
        auto* d = static_cast<std::uint8_t*>(allocate(image.size()));
        check(hipMemcpy(d, image.data(), image.size(), hipMemcpyHostToDevice), "upload matrix");
        const bool tile = decoded_tile_ && core::decoded_f16::fits_decoded(format, inputs, 1U);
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
    void read_raw(const Tensor& t, std::span<std::uint8_t> out, const std::string& name) const {
        if (t.payload.range.bytes != out.size() || !weight::read_slice(t.payload, std::as_writable_bytes(out)))
            throw std::runtime_error("ERNIE device: read " + name);
    }

    [[nodiscard]] bool decoded_tile() const { return decoded_tile_; }  // the FAST / TURBO lever decoded_tile

    void* allocate(std::size_t bytes) {
        void* p = nullptr;
        check(hipMalloc(&p, bytes == 0 ? 1 : bytes), "allocate");
        owned_.push_back(p);
        bytes_ += bytes;
        return p;
    }

private:
    static bool is_target_expert(const Tensor& t) {
        return t.module == Module::routed_expert && !t.drafter && t.wire_dtype == "I8";
    }

    std::unique_ptr<CheckpointWeights> host_;
    std::unique_ptr<moe_core::PackedExpertRows> expert_pack_;
    std::map<std::string, Matrix> matrices_;
    bool decoded_tile_ = env_flag_default_off("STRIX_DECODED_TILE");  // FAST / TURBO lever decoded_tile (see linear)
    std::map<std::string, const float*> vectors_;
    std::vector<void*> owned_;
    std::size_t bytes_ = 0;
};

} // namespace strix::ernie::device
