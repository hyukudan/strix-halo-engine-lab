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
    template<class Acc = float, class Update>
    STRIX_ROW_PACK_INLINE Acc sum(Update update) const {
        // Bit-reversed leaves make each completed pair a subtree of the
        // XOR reduction. Carry left + right through masks 16,8,4,2,1.
        // Empty lanes still contribute positive zero.
        Acc m16{}, m8{}, m4{}, m2{}, m1{};
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
        for (unsigned i = 0; i < 32; ++i) {
            const unsigned lane = ((i & 1) << 4) | ((i & 2) << 2) | (i & 4)
                                | ((i & 8) >> 2) | ((i & 16) >> 4);
            Acc v{};
            for (std::size_t b = lane; b < blocks_; b += 32)
                v = update(b, v);
            if (!(i & 1)) { m16 = v; continue; }
            v = m16 + v;
            if (!(i & 2)) { m8 = v; continue; }
            v = m8 + v;
            if (!(i & 4)) { m4 = v; continue; }
            v = m4 + v;
            if (!(i & 8)) { m2 = v; continue; }
            v = m2 + v;
            if (!(i & 16)) m1 = v;
            else m1 = m1 + v;
        }
        return m1;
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
