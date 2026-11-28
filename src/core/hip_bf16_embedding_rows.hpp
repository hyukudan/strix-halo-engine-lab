#pragma once

#include "strix/ggml_dequant.hpp"
#include "strix/hip_embedding_launcher.hpp"
#include "strix/numeric/bf16_bits.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

#include <cstdint>
#include <span>
#include <stdexcept>

namespace strix::core {

// The shared gather validates host token IDs before enqueueing any row.
inline void enqueue_hip_bf16_embedding_rows(std::span<const std::uint16_t> table, unsigned vocabulary,
                                            unsigned width, std::span<const std::uint32_t> ids,
                                            std::span<float> output, void* stream) {
    if (width == 0 || table.size() / width != vocabulary || table.size() % width != 0 ||
        ids.size() > output.size() / width) {
        throw std::invalid_argument("HIP BF16 embedding rows: invalid buffer sizes");
    }
    constexpr auto ggml_bf16 = static_cast<std::uint32_t>(ggml_dequant::Type::bf16);
    launch_hip_embedding_rows({table.data(), ggml_bf16, width, vocabulary},
                              HipActivationStorage::fp32, ids, output.data(), width, stream);
}

inline void enqueue_hip_bf16_embedding_device_row(std::span<const std::uint16_t> table, unsigned vocabulary,
                                                  unsigned width, const std::uint32_t* id,
                                                  std::span<float> output, void* stream) {
    if (width == 0 || table.size() / width != vocabulary || table.size() % width != 0 || output.size() < width)
        throw std::invalid_argument("HIP BF16 embedding device row: invalid buffer sizes");
    constexpr auto ggml_bf16 = static_cast<std::uint32_t>(ggml_dequant::Type::bf16);
    launch_hip_embedding_device_row({table.data(), ggml_bf16, width, vocabulary},
                                    HipActivationStorage::fp32, id, output.data(), stream);
}

#if defined(__HIPCC__)
// Device-resident IDs, one block per (column tile, row), with optional replication
// across residual streams. The caller has already admitted the IDs.
template <unsigned Width, unsigned Streams>
static __global__ void bf16_embedding_device_rows_kernel(const std::uint16_t* table, const std::uint32_t* ids, float* out) {
    const unsigned r = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= Width) return;
    const float value = numeric::bf16_bits::bf16_to_float(table[static_cast<std::size_t>(ids[r]) * Width + d]);
    for (unsigned c = 0; c < Streams; ++c) out[(static_cast<std::size_t>(r) * Streams + c) * Width + d] = value;
}
#endif

}  // namespace strix::core
