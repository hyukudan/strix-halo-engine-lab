#pragma once
// Block-tiled KV source of the selected-key flash prefill attend. Included after hip_qsa_fast_prefill.inc (uses its
// Views, attend_body and kv_source alias); the trait, its addressing and word statements are
// attn_core/selected_flash_kv_tiled.hpp.
namespace qsa_fast {
// Block-tiled KV source (STRIX_QSA_ATTEND_KV_TILED, qsa_kv_f16v): attend_body with Kv over the per-call image of the
// KV prefix of the batch. kv_tile_kernel builds the image from the token-major rows, one thread per (block, kv head, 8
// features): kv_source::tile_task, the statement the host reference runs. The attend kernels are attend_multi_kernel
// and attend_order_kernel with the image in place of the rows (same grids, same compute waves). first_block: the
// blocks below it are already the image of these rows (kv_source::retile_first_block); the grid covers the rest.
template <kv_source::Source Kv>
__global__ __launch_bounds__(256) void kv_tile_kernel(const std::uint16_t* rows, std::uint8_t* out, kv_source::Image image,
    std::uint64_t tokens, std::uint64_t first_block) {
    const std::uint64_t task = first_block * kv_source::tasks_per_block(image) +
        static_cast<std::uint64_t>(blockIdx.x) * 256U + threadIdx.x;
    if (task >= kv_source::tile_tasks(image, tokens)) return;
    const std::uint32_t js = image.head_dim / kv_source::kTaskFeatures, per_block = image.kv_heads * js;
    const auto rest = static_cast<std::uint32_t>(task % per_block);
    const auto* in = reinterpret_cast<const std::uint8_t*>(rows);
    kv_source::tile_task(Kv, image, static_cast<std::uint32_t>(task / per_block), rest / js, rest % js, tokens,
        [&](std::uint64_t byte) { return *reinterpret_cast<const std::uint32_t*>(in + byte); },
        [&](std::uint64_t byte, std::uint32_t word) { *reinterpret_cast<std::uint32_t*>(out + byte) = word; });
}
template <bool Compact, unsigned Rows, unsigned TR, unsigned G, kv_source::Source Kv, unsigned D>
__device__ __forceinline__ void attend_tiled_multi_form(const Views<Rows>* groups, kv_source::Image image,
    std::uint32_t heads, std::uint32_t union_at) {
    attend_body<Compact, Rows, TR, G, D, false, false, Kv>(groups[blockIdx.x / (Rows / TR)], nullptr, image.kv_heads, heads,
        union_at, 1U, 0U, blockIdx.x % (Rows / TR), blockIdx.y, image);
}
template <unsigned Rows, unsigned TR, unsigned G, kv_source::Source Kv, unsigned D = 3U>
__global__ __launch_bounds__((2U * G + 4U) * 32U) void attend_tiled_multi_kernel(const Views<Rows>* groups,
    kv_source::Image image, std::uint32_t heads, std::uint32_t union_at) {
    attend_tiled_multi_form<false, Rows, TR, G, Kv, D>(groups, image, heads, union_at);
}
template <unsigned Rows, unsigned TR, unsigned G, kv_source::Source Kv, unsigned D = 3U>
__global__ __launch_bounds__((2U * G + 4U) * 32U) void attend_tiled_multi_kernel_compact(const Views<Rows>* groups,
    kv_source::Image image, std::uint32_t heads, std::uint32_t union_at) {
    attend_tiled_multi_form<true, Rows, TR, G, Kv, D>(groups, image, heads, union_at);
}
template <bool Compact, unsigned Rows, unsigned TR, unsigned G, kv_source::Source Kv, unsigned D>
__device__ __forceinline__ void attend_tiled_order_form(const Views<Rows>* groups, kv_source::Image image,
    std::uint32_t heads, std::uint32_t union_at, std::uint32_t ys) {
    constexpr unsigned tiles = Rows / TR;
    const unsigned bx = blockIdx.x, tile = bx % tiles, y = (bx / tiles) % ys, g = bx / (tiles * ys);
    attend_body<Compact, Rows, TR, G, D, false, false, Kv>(groups[g], nullptr, image.kv_heads, heads, union_at, 1U, 0U, tile, y,
        image);
}
template <unsigned Rows, unsigned TR, unsigned G, kv_source::Source Kv, unsigned D = 3U>
__global__ __launch_bounds__((2U * G + 4U) * 32U) void attend_tiled_order_kernel(const Views<Rows>* groups,
    kv_source::Image image, std::uint32_t heads, std::uint32_t union_at, std::uint32_t ys) {
    attend_tiled_order_form<false, Rows, TR, G, Kv, D>(groups, image, heads, union_at, ys);
}
template <unsigned Rows, unsigned TR, unsigned G, kv_source::Source Kv, unsigned D = 3U>
__global__ __launch_bounds__((2U * G + 4U) * 32U) void attend_tiled_order_kernel_compact(const Views<Rows>* groups,
    kv_source::Image image, std::uint32_t heads, std::uint32_t union_at, std::uint32_t ys) {
    attend_tiled_order_form<true, Rows, TR, G, Kv, D>(groups, image, heads, union_at, ys);
}
} // namespace qsa_fast
