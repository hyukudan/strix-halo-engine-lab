#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>

namespace strix::moe {

inline constexpr std::size_t kMxfp4BlockElements = 32;
inline constexpr std::size_t kMxfp4CodeBytesPerBlock = 16;
inline constexpr std::size_t kMxfp4ScaleBytesPerBlock = 1;
inline constexpr std::size_t kMxfp4B17BlockBytes = kMxfp4ScaleBytesPerBlock + kMxfp4CodeBytesPerBlock;
inline constexpr std::size_t kMxfp4SoaAlignment = 16;

// Align n up to a multiple of alignment (defaults to 16 bytes).
[[nodiscard]] constexpr std::size_t mxfp4_align_up(std::size_t n,
                                                   std::size_t alignment = kMxfp4SoaAlignment) noexcept {
    if (alignment <= 1 || n == 0) {
        return n;
    }
    const std::size_t rem = n % alignment;
    return rem == 0 ? n : n + (alignment - rem);
}

[[nodiscard]] inline bool mxfp4_is_aligned(const void* ptr,
                                           std::size_t alignment = kMxfp4SoaAlignment) noexcept {
    if (alignment <= 1) {
        return true;
    }
    return (reinterpret_cast<std::uintptr_t>(ptr) % alignment) == 0;
}

[[nodiscard]] constexpr std::size_t mxfp4_soa_codes_row_stride(std::size_t cols) {
    if (cols == 0 || (cols % kMxfp4BlockElements) != 0) {
        throw std::invalid_argument("mxfp4_soa: cols must be a positive multiple of 32");
    }
    return (cols / kMxfp4BlockElements) * kMxfp4CodeBytesPerBlock;
}

[[nodiscard]] constexpr std::size_t mxfp4_soa_scales_row_stride(std::size_t cols) {
    if (cols == 0 || (cols % kMxfp4BlockElements) != 0) {
        throw std::invalid_argument("mxfp4_soa: cols must be a positive multiple of 32");
    }
    return cols / kMxfp4BlockElements;
}

struct Mxfp4SoaLayout {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t blocks_per_row = 0;
    std::size_t total_blocks = 0;
    std::size_t codes_row_stride = 0;
    std::size_t codes_bytes = 0;
    std::size_t scales_row_stride = 0;
    std::size_t scales_bytes = 0;
    std::size_t codes_offset = 0;
    std::size_t scales_offset = 0;
    std::size_t total_bytes = 0;
    std::size_t b17_bytes = 0;

    [[nodiscard]] constexpr std::size_t vram_overhead_bytes() const noexcept {
        return total_bytes >= b17_bytes ? (total_bytes - b17_bytes) : 0;
    }

    [[nodiscard]] constexpr bool codes_plane_16b_aligned() const noexcept {
        return (codes_offset % kMxfp4SoaAlignment) == 0 && (codes_row_stride % kMxfp4SoaAlignment) == 0;
    }

    [[nodiscard]] constexpr bool valid() const noexcept {
        return rows > 0 && cols > 0 && (cols % kMxfp4BlockElements) == 0 &&
               blocks_per_row == cols / kMxfp4BlockElements &&
               codes_row_stride == blocks_per_row * kMxfp4CodeBytesPerBlock &&
               scales_row_stride == blocks_per_row &&
               codes_bytes == total_blocks * kMxfp4CodeBytesPerBlock &&
               scales_bytes == total_blocks * kMxfp4ScaleBytesPerBlock &&
               total_bytes == codes_bytes + scales_bytes &&
               b17_bytes == total_blocks * kMxfp4B17BlockBytes;
    }
};

// Describe the planar 16B-aligned MXFP4_SOA layout split from packed b17 blocks:
//   b17 block: [1B E8M0 scale | 16B packed E2M1 nibbles]
//   MXFP4_SOA: [contiguous 16B-aligned codes plane | contiguous scales plane]
// Because each block contributes exactly 16 code bytes, codes_row_stride and
// codes_bytes are inherently 16B-aligned with zero extra VRAM overhead.
[[nodiscard]] inline Mxfp4SoaLayout make_mxfp4_soa_layout(std::size_t rows, std::size_t cols) {
    if (rows == 0 || cols == 0 || (cols % kMxfp4BlockElements) != 0) {
        throw std::invalid_argument("mxfp4_soa: invalid matrix shape (rows > 0, cols % 32 == 0)");
    }
    const std::size_t blocks_per_row = cols / kMxfp4BlockElements;
    const std::size_t max_size = std::numeric_limits<std::size_t>::max();
    if (rows > max_size / blocks_per_row) {
        throw std::invalid_argument("mxfp4_soa: block count overflow");
    }
    const std::size_t total_blocks = rows * blocks_per_row;
    if (total_blocks > max_size / kMxfp4B17BlockBytes) {
        throw std::invalid_argument("mxfp4_soa: byte size overflow");
    }

    const std::size_t codes_row_stride = blocks_per_row * kMxfp4CodeBytesPerBlock;
    const std::size_t scales_row_stride = blocks_per_row * kMxfp4ScaleBytesPerBlock;
    const std::size_t codes_bytes = total_blocks * kMxfp4CodeBytesPerBlock;
    const std::size_t scales_bytes = total_blocks * kMxfp4ScaleBytesPerBlock;
    const std::size_t b17_bytes = total_blocks * kMxfp4B17BlockBytes;

    return Mxfp4SoaLayout{
        .rows = rows,
        .cols = cols,
        .blocks_per_row = blocks_per_row,
        .total_blocks = total_blocks,
        .codes_row_stride = codes_row_stride,
        .codes_bytes = codes_bytes,
        .scales_row_stride = scales_row_stride,
        .scales_bytes = scales_bytes,
        .codes_offset = 0,
        .scales_offset = codes_bytes,
        .total_bytes = codes_bytes + scales_bytes,
        .b17_bytes = b17_bytes,
    };
}

// Zero-overhead conversion formula helpers for load-time / in-place planning.
[[nodiscard]] inline std::size_t mxfp4_b17_bytes(std::size_t rows, std::size_t cols) {
    return make_mxfp4_soa_layout(rows, cols).b17_bytes;
}

[[nodiscard]] inline std::size_t mxfp4_soa_codes_bytes(std::size_t rows, std::size_t cols) {
    return make_mxfp4_soa_layout(rows, cols).codes_bytes;
}

[[nodiscard]] inline std::size_t mxfp4_soa_scales_bytes(std::size_t rows, std::size_t cols) {
    return make_mxfp4_soa_layout(rows, cols).scales_bytes;
}

[[nodiscard]] inline std::size_t mxfp4_soa_codes_offset(std::size_t rows, std::size_t cols) {
    return make_mxfp4_soa_layout(rows, cols).codes_offset;
}

[[nodiscard]] inline std::size_t mxfp4_soa_scales_offset(std::size_t rows, std::size_t cols) {
    return make_mxfp4_soa_layout(rows, cols).scales_offset;
}

[[nodiscard]] inline std::size_t mxfp4_soa_total_bytes(std::size_t rows, std::size_t cols) {
    return make_mxfp4_soa_layout(rows, cols).total_bytes;
}

[[nodiscard]] inline std::size_t mxfp4_soa_extra_vram_bytes(std::size_t rows, std::size_t cols) {
    return make_mxfp4_soa_layout(rows, cols).vram_overhead_bytes();
}

struct Mxfp4SoaView {
    const std::uint8_t* codes = nullptr;
    const std::uint8_t* scales = nullptr;
    Mxfp4SoaLayout layout{};
};

struct Mxfp4SoaMutableView {
    std::uint8_t* codes = nullptr;
    std::uint8_t* scales = nullptr;
    Mxfp4SoaLayout layout{};
};

[[nodiscard]] inline Mxfp4SoaView make_mxfp4_soa_view(std::span<const std::uint8_t> soa_buf,
                                                      std::size_t rows, std::size_t cols) {
    const auto layout = make_mxfp4_soa_layout(rows, cols);
    if (soa_buf.size() != layout.total_bytes) {
        throw std::invalid_argument("mxfp4_soa: buffer size does not match layout total_bytes");
    }
    return Mxfp4SoaView{
        .codes = soa_buf.data() + layout.codes_offset,
        .scales = soa_buf.data() + layout.scales_offset,
        .layout = layout,
    };
}

[[nodiscard]] inline Mxfp4SoaMutableView make_mxfp4_soa_mutable_view(std::span<std::uint8_t> soa_buf,
                                                                     std::size_t rows, std::size_t cols) {
    const auto layout = make_mxfp4_soa_layout(rows, cols);
    if (soa_buf.size() != layout.total_bytes) {
        throw std::invalid_argument("mxfp4_soa: buffer size does not match layout total_bytes");
    }
    return Mxfp4SoaMutableView{
        .codes = soa_buf.data() + layout.codes_offset,
        .scales = soa_buf.data() + layout.scales_offset,
        .layout = layout,
    };
}

// Split packed b17 blocks ([1B E8M0 scale | 16B packed E2M1 nibbles]) into separate
// contiguous codes and scales planes. Byte-exact and invertible via repack_soa_to_b17.
inline void split_b17_to_soa(std::span<const std::uint8_t> b17,
                             std::span<std::uint8_t> codes_out,
                             std::span<std::uint8_t> scales_out,
                             std::size_t rows, std::size_t cols) {
    const auto layout = make_mxfp4_soa_layout(rows, cols);
    if (b17.size() != layout.b17_bytes) {
        throw std::invalid_argument("split_b17_to_soa: b17 size mismatch");
    }
    if (codes_out.size() != layout.codes_bytes) {
        throw std::invalid_argument("split_b17_to_soa: codes_out size mismatch");
    }
    if (scales_out.size() != layout.scales_bytes) {
        throw std::invalid_argument("split_b17_to_soa: scales_out size mismatch");
    }

    const std::uint8_t* src = b17.data();
    std::uint8_t* dst_codes = codes_out.data();
    std::uint8_t* dst_scales = scales_out.data();
    for (std::size_t b = 0; b < layout.total_blocks; ++b) {
        const std::uint8_t* blk = src + b * kMxfp4B17BlockBytes;
        dst_scales[b] = blk[0];
        std::memcpy(dst_codes + b * kMxfp4CodeBytesPerBlock, blk + kMxfp4ScaleBytesPerBlock,
                    kMxfp4CodeBytesPerBlock);
    }
}

// Overload writing into a single contiguous SOA buffer [codes plane | scales plane].
inline void split_b17_to_soa(std::span<const std::uint8_t> b17,
                             std::span<std::uint8_t> soa_out,
                             std::size_t rows, std::size_t cols) {
    const auto layout = make_mxfp4_soa_layout(rows, cols);
    if (soa_out.size() != layout.total_bytes) {
        throw std::invalid_argument("split_b17_to_soa: soa_out size mismatch");
    }
    split_b17_to_soa(b17, soa_out.subspan(layout.codes_offset, layout.codes_bytes),
                     soa_out.subspan(layout.scales_offset, layout.scales_bytes), rows, cols);
}

// Repack separate contiguous codes and scales planes back into packed b17 blocks.
// Byte-exact inverse of split_b17_to_soa.
inline void repack_soa_to_b17(std::span<const std::uint8_t> codes,
                              std::span<const std::uint8_t> scales,
                              std::span<std::uint8_t> b17_out,
                              std::size_t rows, std::size_t cols) {
    const auto layout = make_mxfp4_soa_layout(rows, cols);
    if (codes.size() != layout.codes_bytes) {
        throw std::invalid_argument("repack_soa_to_b17: codes size mismatch");
    }
    if (scales.size() != layout.scales_bytes) {
        throw std::invalid_argument("repack_soa_to_b17: scales size mismatch");
    }
    if (b17_out.size() != layout.b17_bytes) {
        throw std::invalid_argument("repack_soa_to_b17: b17_out size mismatch");
    }

    const std::uint8_t* src_codes = codes.data();
    const std::uint8_t* src_scales = scales.data();
    std::uint8_t* dst = b17_out.data();
    for (std::size_t b = 0; b < layout.total_blocks; ++b) {
        std::uint8_t* blk = dst + b * kMxfp4B17BlockBytes;
        blk[0] = src_scales[b];
        std::memcpy(blk + kMxfp4ScaleBytesPerBlock, src_codes + b * kMxfp4CodeBytesPerBlock,
                    kMxfp4CodeBytesPerBlock);
    }
}

// Overload reading from a single contiguous SOA buffer [codes plane | scales plane].
inline void repack_soa_to_b17(std::span<const std::uint8_t> soa,
                              std::span<std::uint8_t> b17_out,
                              std::size_t rows, std::size_t cols) {
    const auto layout = make_mxfp4_soa_layout(rows, cols);
    if (soa.size() != layout.total_bytes) {
        throw std::invalid_argument("repack_soa_to_b17: soa size mismatch");
    }
    repack_soa_to_b17(soa.subspan(layout.codes_offset, layout.codes_bytes),
                      soa.subspan(layout.scales_offset, layout.scales_bytes), b17_out, rows, cols);
}

// Reference FP32 E2M1 nibble decode (OCP MX FP4 format).
[[nodiscard]] constexpr float e2m1_nibble_to_fp32(std::uint8_t nibble) noexcept {
    constexpr float kMag[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    const float mag = kMag[nibble & 0x07U];
    return (nibble & 0x08U) ? -mag : mag;
}

// Reference FP32 E8M0 scale decode (255 encodes NaN in OCP MX).
[[nodiscard]] inline float e8m0_to_fp32(std::uint8_t scale) noexcept {
    if (scale == 0xFFU) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return std::ldexp(1.0F, static_cast<int>(scale) - 127);
}

// Reference dequantization of one 32-element MXFP4 SOA block (16 code bytes + 1 E8M0 byte).
inline void dequant_mxfp4_soa_block_fp32(const std::uint8_t* codes16, std::uint8_t e8m0_scale,
                                         std::span<float> out32) {
    if (codes16 == nullptr || out32.size() < kMxfp4BlockElements) {
        throw std::invalid_argument("dequant_mxfp4_soa_block_fp32: invalid buffer");
    }
    const float s = e8m0_to_fp32(e8m0_scale);
    for (std::size_t i = 0; i < kMxfp4CodeBytesPerBlock; ++i) {
        const std::uint8_t packed = codes16[i];
        out32[2 * i] = e2m1_nibble_to_fp32(packed & 0x0FU) * s;
        out32[2 * i + 1] = e2m1_nibble_to_fp32((packed >> 4U) & 0x0FU) * s;
    }
}

// Reference dequantization of one 17-byte b17 block into 32 FP32 elements.
inline void dequant_mxfp4_b17_block_fp32(const std::uint8_t* b17_block, std::span<float> out32) {
    if (b17_block == nullptr) {
        throw std::invalid_argument("dequant_mxfp4_b17_block_fp32: null block");
    }
    dequant_mxfp4_soa_block_fp32(b17_block + kMxfp4ScaleBytesPerBlock, b17_block[0], out32);
}

// Reference dequantization of one full MXFP4 SOA row.
inline void dequant_mxfp4_soa_row_fp32(std::span<const std::uint8_t> row_codes,
                                       std::span<const std::uint8_t> row_scales,
                                       std::span<float> out) {
    if (row_scales.empty() || row_codes.size() != row_scales.size() * kMxfp4CodeBytesPerBlock ||
        out.size() != row_scales.size() * kMxfp4BlockElements) {
        throw std::invalid_argument("dequant_mxfp4_soa_row_fp32: size mismatch");
    }
    for (std::size_t b = 0; b < row_scales.size(); ++b) {
        dequant_mxfp4_soa_block_fp32(row_codes.data() + b * kMxfp4CodeBytesPerBlock, row_scales[b],
                                     out.subspan(b * kMxfp4BlockElements, kMxfp4BlockElements));
    }
}

} // namespace strix::moe
