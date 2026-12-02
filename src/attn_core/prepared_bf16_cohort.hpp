#pragma once

#include "prepared_bf16_attention.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/attn/kv_page_rows.hpp"
#include "strix/lowprec/contract.hpp"

namespace strix::attn_core::dense {

// The visit owner retains its staged table and slab until the stream retires.
// K and V use the resident slab's canonical [KV head][physical row][dim] layout.
struct PreparedBf16PageCache {
    std::uint16_t* keys;
    std::uint16_t* values;
    lowprec::KvQRowSelection selection;
};

inline bool valid_prepared_bf16_pages(const PreparedBf16PageCache& cache, unsigned begin, unsigned end,
                                      unsigned heads, unsigned dim) {
    const auto& s = cache.selection;
    if (!cache.keys || !cache.values || cache.keys == cache.values || !s.pages || !s.page_rows ||
        !s.physical_rows || !heads || !dim || s.physical_rows > SIZE_MAX / sizeof(std::uint16_t) / heads / dim ||
        s.physical_rows % s.page_rows != 0U || s.map || s.key_positions || s.key_limits ||
        begin >= end || reinterpret_cast<std::uintptr_t>(cache.keys) % 16U != 0U ||
        reinterpret_cast<std::uintptr_t>(cache.values) % 16U != 0U) return false;
    return s.first_page <= begin / s.page_rows && (end - 1U) / s.page_rows - s.first_page < s.page_count;
}

struct PreparedBf16CohortArgs : PreparedBf16Args {
    lowprec::KvQRowSelection pages;
    std::size_t row_workspace;
    unsigned first_tile, end_tile;
};

template <class Base, unsigned Rows, bool Paged>
struct PreparedBf16CohortPolicy : Base {
    using Args = PreparedBf16CohortArgs;
    using Shape = dense::Shape<Base::Shape::dim, Base::Shape::group, 1U, 16U * Rows>;
    static constexpr bool kCohortDecode = true;

    __device__ static const std::uint16_t* key(const Args& a, unsigned pos, unsigned head) {
        if constexpr (Paged) return page_row(a, a.keys, pos, head);
        else return Base::key(a, pos, head);
    }

    __device__ static const std::uint16_t* value(const Args& a, unsigned pos, unsigned head) {
        if constexpr (Paged) return page_row(a, a.values, pos, head);
        else return Base::value(a, pos, head);
    }

private:
    __device__ static const std::uint16_t* page_row(const Args& a, const std::uint16_t* plane,
                                                   unsigned pos, unsigned head) {
        if (pos < mask::window_lo(a.first_position, a.window) || pos >= a.first_position + a.rows)
            return a.zero_padding;
        const std::size_t offset = attn::kv_pages::bf16_offset(a.pages, pos, head, Shape::dim);
        if (offset != SIZE_MAX) return plane + offset;
        atomicOr(a.failure, 2U);
        return a.zero_padding;
    }
};

template <class P>
__global__ __launch_bounds__(P::Shape::threads) __attribute__((amdgpu_waves_per_eu(waves_per_eu<P>())))
void flash_prepared_bf16_cohort(PreparedBf16CohortArgs a, CohortDecodeTiles plan, float* ws) {
    a.first_tile = plan.cuts[blockIdx.z];
    a.end_tile = plan.cuts[blockIdx.z + 1U];
    flash_body<P>(a, ws, 1U, 0U, 0U);
}

template <class P>
__global__ __launch_bounds__(P::Shape::dim / 4U)
void combine_prepared_bf16_cohort(PreparedBf16Args image, const float* ws, std::size_t row_ws) {
    const unsigned row = blockIdx.x, p = image.first_position + row;
    const auto partition = decode_key_partition(p, image.window);
    if (partition.splits == 1U) return;
    const unsigned heads = image.kv_heads * P::Shape::group;
    const auto args = prepared_bf16_lane_args(image, {nullptr, nullptr, p, image.cache_slots, image.wrapped},
                                             row, heads, P::Shape::dim);
    combine_body<P>(args, ws + std::size_t(row) * row_ws, partition.splits, 0U, blockIdx.y, heads,
                    partition.nonempty_splits());
}

template <unsigned Dim>
__global__ __launch_bounds__(128)
void store_prepared_bf16_pages(PreparedBf16PageCache cache, const float* keys, const float* values,
                               unsigned first, unsigned heads, unsigned* failure) {
    const unsigned row = blockIdx.x, head = blockIdx.y;
    const bool store_values = blockIdx.z != 0U;
    const auto offset = attn::kv_pages::bf16_offset(cache.selection, first + row, head, Dim);
    if (offset == SIZE_MAX) {
        if (threadIdx.x == 0U) atomicOr(failure, 2U);
        return;
    }
    auto* dst = (store_values ? cache.values : cache.keys) + offset;
    const auto* src = (store_values ? values : keys) + (std::size_t(row) * heads + head) * Dim;
    bool finite = true;
    for (unsigned i = threadIdx.x; i < Dim; i += 128U) {
        const float val = src[i];
        const auto bits = attn::cache_rows::encode(val);
        finite &= attn::cache_rows::finite(val) && attn::cache_rows::finite(bits);
        dst[i] = bits;
    }
    if (!finite) atomicOr(failure, 1U);
}

template <class Policy, bool Paged, unsigned Rows>
void launch_prepared_bf16_cohort(const PreparedBf16CohortArgs& args, CohortDecodeTiles plan,
                                 hipStream_t stream, float* ws) {
    using P = PreparedBf16CohortPolicy<Policy, Rows, Paged>;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, flash_prepared_bf16_cohort<P>, dim3(1U, args.kv_heads, plan.bands),
                         dim3(P::Shape::threads), 0, stream, args, plan, ws);
}

struct PreparedBf16CohortLaneTable {
    lowprec::KvQRowSelection pages;

    __device__ bool continues_window(unsigned) const { return true; }

    template <class Policy>
    __device__ typename Policy::Args bind(const PreparedBf16Args& args, unsigned row) const {
        auto lane = prepared_bf16_lane_args(args, {nullptr, nullptr, args.first_position + row,
            args.cache_slots, args.wrapped ? 1U : 0U}, row, args.kv_heads * Policy::Shape::group, Policy::Shape::dim);
        lane.keys = args.keys;
        lane.values = args.values;
        return {lane, pages, 0U, 0U, 0U};
    }
};

// An eager decode/verify window on one sequence. The append is ordered before
// flash and the visible union must fit the ring or the pinned page directory.
template <class Policy, bool ProducersCheckBiasAndSinks = false, bool Paged = false>
hipError_t append_prepared_bf16_cohort(unsigned kv_heads, unsigned window, unsigned relative_extent,
                                      const PreparedGqaAttentionRows& image, const PreparedBf16Cache& cache,
                                      unsigned* failure, hipStream_t stream, std::span<float> workspace,
                                      PreparedBf16PageCache pages = {}, attn::HipDecodeWmma wmma = {}) {
    constexpr unsigned dim = Policy::Shape::dim;
    const auto plan = cohort_decode_tiles(image.first_position, image.count, window);
    const auto args = bind_prepared_bf16<Policy>(kv_heads, window, relative_extent, image, cache, failure);
    if (plan.bands == 0U || kv_heads > UINT_MAX / dim || !Policy::valid(args) || !image.keys || !image.values)
        return hipErrorInvalidValue;
    const unsigned heads = kv_heads * Policy::Shape::group;
    const unsigned width = kv_heads * dim;
    const auto row_ws = lane_workspace_floats(heads, dim);
    const bool split = lane_key_splits(image.first_position + image.count - 1U, window) > 1U;
    if (split && workspace.size() / image.count < row_ws) return hipErrorInvalidValue;

    if constexpr (Paged) {
        if (!valid_prepared_bf16_pages(pages, mask::window_lo(image.first_position, window),
                                       image.first_position + image.count, kv_heads, dim) ||
            cache.keys != pages.keys || cache.values != pages.values || cache.wrapped) return hipErrorInvalidValue;
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, store_prepared_bf16_pages<dim>, dim3(image.count, kv_heads, 2U),
                             dim3(128U), 0, stream, pages, image.keys, image.values,
                             image.first_position, kv_heads, failure);
        if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    } else {
        const attn::cache_rows::Rows layout{width, cache.wrapped ? cache.slots : 0U};
        const auto status = attn_core::cache_rows::store_pair(
            {image.keys, width, nullptr, image.first_position, image.count, layout, cache.keys, failure},
            {image.values, width, nullptr, image.first_position, image.count, layout, cache.values, failure}, stream);
        if (status != hipSuccess) return status;
    }

    using PackedPolicy = PreparedBf16CohortPolicy<Policy, 1U, Paged>;
    const bool packed = packed_decode::supported<PackedPolicy> && packed_hip_decode_attention_enabled();
    bool used_wmma = false;
    if constexpr (packed_decode::wmma_supported<PackedPolicy>) {
        used_wmma = packed && wmma.admits(kv::Form::bf16);
        if (used_wmma) {
            const auto status = packed_decode::launch_wmma<PackedPolicy>(args,
                PreparedBf16CohortLaneTable{pages.selection}, image.count,
                lane_key_splits(image.first_position + image.count - 1U, window), stream, workspace.data(), row_ws);
            if (status != hipSuccess) return status;
        }
    }
    if constexpr (packed_decode::supported<PackedPolicy>) {
        if (packed && !used_wmma) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
                (packed_decode::flash<PackedPolicy, PreparedBf16Args, PreparedBf16CohortLaneTable>),
                dim3(image.count, kv_heads, lane_key_splits(image.first_position + image.count - 1U, window)),
                dim3(packed_decode::threads<PackedPolicy>), 0, stream, args, PreparedBf16CohortLaneTable{pages.selection},
                image.count, workspace.data(), row_ws);
        }
    }
    if (!packed) {
        const PreparedBf16CohortArgs cohort{args, pages.selection, row_ws, 0U, 0U};
        if (image.count <= 2U)
            launch_prepared_bf16_cohort<Policy, Paged, 2U>(cohort, plan, stream, workspace.data());
        else if (image.count <= 4U)
            launch_prepared_bf16_cohort<Policy, Paged, 4U>(cohort, plan, stream, workspace.data());
        else
            launch_prepared_bf16_cohort<Policy, Paged, kMaxCohortDecodeRows>(cohort, plan, stream, workspace.data());
    }
    if (!used_wmma) {
        if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    }

    if (split) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, combine_prepared_bf16_cohort<Policy>, dim3(image.count, heads),
                             dim3(dim / 4U), 0, stream, args, workspace.data(), row_ws);
        if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    }
    if constexpr (!ProducersCheckBiasAndSinks)
        return enqueue_validate_prepared_finite(image, heads, kv_heads, dim, relative_extent, failure, stream);
    return hipSuccess;
}

}  // namespace strix::attn_core::dense
