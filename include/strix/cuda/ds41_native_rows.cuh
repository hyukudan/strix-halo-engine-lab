#pragma once

#include "strix/cuda/core/lossless_rows.cuh"
#include "strix/cuda/ds41_common.hpp"
#include "strix/ds41_native_fp8.hpp"

namespace strix::ds41::cuda {

// Native checkpoint matrices are independent of tiled Q8_0 assets. Callers
// bind the product matching the input type and retain the original scales.
class NativeBand {
    DeviceBuffer<std::uint8_t> image_;
    std::size_t pitch_;
    unsigned rows_, width_;
public:
    NativeBand(std::span<const std::uint16_t> bits, unsigned rows, unsigned width)
        : rows_(rows), width_(width) {
        const auto band = weight::bf16_band::pack_matrix(bits, rows, width);
        if (band.bytes.empty()) throw std::invalid_argument("invalid native BF16 shape");
        pitch_ = band.plan.pitch;
        image_.upload(band.bytes);
    }
    void enqueue(const float* x, float* out, cudaStream_t stream) const {
        const ::strix::cuda::core::BandRows w{image_.get(), pitch_};
        ::strix::cuda::core::lossless_rows<<<(rows_ + 7) / 8, 256, 0, stream>>>(w, rows_, x, width_, out);
        STRIX_CUDA_CHECK(cudaGetLastError());
    }
};

class NativePalette {
    DeviceBuffer<weight::fp8_palette::Block> blocks_;
    DeviceBuffer<std::uint32_t> offsets_, escapes_, prefixes_;
    DeviceBuffer<std::uint8_t> raw_, scales_;
    unsigned rows_, width_, palette_;

public:
    explicit NativePalette(const Fp8Tensor& t) {
        if (!t.rows || !t.width || t.rows > UINT32_MAX || t.width > UINT32_MAX ||
            t.bytes.size() != fp8_tensor_bytes(t.rows, t.width))
            throw std::invalid_argument("invalid native FP8 extent");
        const auto all = std::span<const std::uint8_t>(t.bytes);
        const auto codes = all.first(t.rows * t.width), scales = all.subspan(codes.size());
        const auto bad = fp8_tensor_check(codes, scales, t.rows, t.width);
        if (!bad.empty()) throw std::invalid_argument(bad);
        rows_ = static_cast<unsigned>(t.rows);
        width_ = static_cast<unsigned>(t.width);
        const auto image = weight::fp8_palette::pack_matrix(codes, static_cast<unsigned>(t.rows), width_);
        palette_ = image.palette;
        if (image.bytes() < codes.size()) {
            blocks_.upload(image.blocks);
            offsets_.upload(image.offsets);
            if (!image.prefixes.empty()) prefixes_.upload(image.prefixes);
            if (!image.escapes.empty()) escapes_.upload(image.escapes);
        } else {
            raw_.resize(codes.size());
            raw_.upload(codes.data(), codes.size());
        }
        scales_.resize(scales.size());
        scales_.upload(scales.data(), scales.size());
    }

    void enqueue(const std::int8_t* x, const float* deltas, float* out, cudaStream_t stream) const {
        ::strix::cuda::core::lossless_rows<<<(rows_ + 7) / 8, 256, 0, stream>>>(view(), rows_, x, deltas, out);
        STRIX_CUDA_CHECK(cudaGetLastError());
    }

    ::strix::cuda::core::PaletteRows view() const {
        return {{blocks_.get(), offsets_.get(), escapes_.get(), prefixes_.get(), width_, palette_}, raw_.get(), scales_.get()};
    }
};

}  // namespace strix::ds41::cuda
