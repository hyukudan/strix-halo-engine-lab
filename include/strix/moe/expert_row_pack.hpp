#pragma once

#include <strix/moe/mxfp4_soa.hpp>
#include <functional>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_ROW_PACK_INLINE __host__ __device__ __forceinline__
#else
#define STRIX_ROW_PACK_INLINE inline
#endif

namespace strix::moe {

enum class ExpertRowSource { b17, planar };

// One expert per image. Row-major B17 (scale first) or planar (codes first)
// becomes codes[block][row][16] followed by scales[block][row]. No padding.
// An aligned base keeps every code vector aligned even for a partial wave.
struct ExpertRowPack {
    using Byte = std::uint8_t;
    struct Block {
        const Byte* codes;
        Byte scale;
    };

    // Unchecked hot path for an admitted image and in-range row/block.
    struct Row {
        const Byte* codes;
        const Byte* scales;
        std::size_t rows;

        STRIX_ROW_PACK_INLINE Block take(std::size_t block) const {
            const auto offset = block * rows;
            return {codes + offset * kMxfp4CodeBytesPerBlock, scales[offset]};
        }
    };

    static ExpertRowPack make(std::size_t rows, std::size_t cols) {
        const auto layout = make_mxfp4_soa_layout(rows, cols);
        return ExpertRowPack(layout);
    }

    std::size_t bytes() const { return size_; }

    STRIX_ROW_PACK_INLINE Row row(const Byte* image, std::size_t r) const {
        return {image + r * kMxfp4CodeBytesPerBlock, image + codes_bytes_ + r, rows_};
    }

    // One disjoint write per source block for parallel B17 conversion.
    STRIX_ROW_PACK_INLINE void store_block(Byte* image, std::size_t r, std::size_t b, Block w) const {
        const auto j = b * rows_ + r;
        image[codes_bytes_ + j] = w.scale;
        for (std::size_t i = 0; i < kMxfp4CodeBytesPerBlock; ++i)
            image[j * kMxfp4CodeBytesPerBlock + i] = w.codes[i];
    }

    // The callback performs the incumbent block update (including FMA)
    // for block b and prior partial acc. Apply the epilogue after reduction.
    template<class Update>
    STRIX_ROW_PACK_INLINE float sum(Update update) const {
        return subtree<1>(0, update);
    }

    // Source and destination must be disjoint, exactly one expert each.
    template<ExpertRowSource Source>
    void pack(std::span<const Byte> raw, std::span<Byte> packed) const {
        permute<Source, false>(raw, packed);
    }

    template<ExpertRowSource Source>
    void unpack(std::span<const Byte> packed, std::span<Byte> raw) const {
        permute<Source, true>(packed, raw);
    }

private:
    std::size_t rows_, blocks_, codes_bytes_, size_;

    explicit ExpertRowPack(const Mxfp4SoaLayout& layout)
        : rows_(layout.rows), blocks_(layout.blocks_per_row),
          codes_bytes_(layout.codes_bytes), size_(layout.b17_bytes) {}

    // Walk lane zero's XOR tree from root to leaves. Returning from
    // recursion adds in order 16,8,4,2,1. No shuffles or shared state.
    template<unsigned Mask, class Update>
    STRIX_ROW_PACK_INLINE float subtree(unsigned lane, Update& update) const {
        if constexpr (Mask == 32) {
            float acc = 0.0f;
            for (std::size_t b = lane; b < blocks_; b += 32)
                acc = update(b, acc);
            return acc;
        } else {
            const float left = subtree<2 * Mask>(lane, update);
            const float right = subtree<2 * Mask>(lane + Mask, update);
            return left + right;
        }
    }

    template<ExpertRowSource Source, bool Inverse>
    void permute(std::span<const Byte> src, std::span<Byte> dst) const {
        if (src.size() != size_ || dst.size() != size_)
            throw std::invalid_argument("ExpertRowPack: wrong expert image size");
        if (std::less<const Byte*>{}(src.data(), dst.data() + size_) &&
            std::less<const Byte*>{}(dst.data(), src.data() + size_))
            throw std::invalid_argument("ExpertRowPack: overlapping images");

        constexpr auto width = kMxfp4CodeBytesPerBlock;
        constexpr bool planar = Source == ExpertRowSource::planar;
        for (std::size_t r = 0; r < rows_; ++r) {
            for (std::size_t b = 0; b < blocks_; ++b) {
                const auto i = r * blocks_ + b;
                const auto j = b * rows_ + r;
                const auto scale = planar ? codes_bytes_ + i : i * kMxfp4B17BlockBytes;
                const auto code = planar ? width * i : scale + 1;
                if constexpr (Inverse) {
                    dst[scale] = src[codes_bytes_ + j];
                    std::memcpy(dst.data() + code, src.data() + width * j, width);
                } else {
                    dst[codes_bytes_ + j] = src[scale];
                    std::memcpy(dst.data() + width * j, src.data() + code, width);
                }
            }
        }
    }
};

} // namespace strix::moe

#undef STRIX_ROW_PACK_INLINE
