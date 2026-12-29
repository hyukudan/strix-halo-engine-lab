#pragma once

#include <cstdint>

namespace strix::cuda::core::flash_attn_sm120 {

constexpr int kBM128 = 128, kBN128 = 64, kD128 = 128, kHeads128 = 56;
constexpr int kThreads128 = 256;
constexpr int kStageElems128 = kBN128 * kD128;  // 8192 bf16 = 16 KB

// Two ping-pong buffers per operand. Stage zero also stages the entire Q tile.
struct alignas(16) D128Storage {
    std::uint16_t k[2][kStageElems128];
    std::uint16_t v[2][kStageElems128];
};
static_assert(kBM128 == 2 * kBN128);
static_assert(sizeof(D128Storage) == 64 * 1024);
constexpr int kD128Bytes = sizeof(D128Storage);

constexpr bool admits_d128(int optin_bytes) { return optin_bytes >= kD128Bytes; }

constexpr bool use_sparse_d128(std::uint32_t rows, std::uint32_t prefix) {
    return rows >= 2U * kBM128 && prefix < rows;
}

}  // namespace strix::cuda::core::flash_attn_sm120
