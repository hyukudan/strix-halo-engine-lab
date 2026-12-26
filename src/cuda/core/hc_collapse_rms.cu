// Shared CUDA fused HC (mix_partial + mix_final + collapse + RMSNorm) and expand kernels.
// Compiled with --fmad=false --prec-div=true --prec-sqrt=true --ftz=false for 0 ULP host-oracle parity.

#include "hc_collapse_rms.cuh"

#include "dense/a8_helpers.cuh"
#include "ops/norm/row_reduction.hpp"
#include "strix/numeric/declared.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::cuda::core::hc {
namespace {

constexpr unsigned kWave = 32U;
constexpr unsigned kChunk = kHcChunk;               // 640
constexpr unsigned kChunkK = kChunk / kWave;        // 20
constexpr unsigned kMixTile = 8U;
constexpr unsigned kRmsLanes = 256U;

__device__ __forceinline__ float warp_butterfly(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v = v + __shfl_xor_sync(0xFFFFFFFFU, v, d, static_cast<int>(kWave));
    }
    return v;
}

template <bool FnIsF16>
__device__ __forceinline__ float load_fn(const void* fn, std::size_t idx) {
    if constexpr (FnIsF16) {
        const auto* p = static_cast<const std::uint16_t*>(fn);
        return ::strix::numeric::f16_to_float(p[idx]);
    } else {
        const auto* p = static_cast<const float*>(fn);
        return p[idx];
    }
}

template <unsigned Streams, unsigned MixRows, bool FnIsF16>
__global__ __launch_bounds__(32U * (MixRows + 1U)) void hc_mix_partial_kernel(
    const float* __restrict__ stream, const void* __restrict__ fn, unsigned hidden, unsigned rows,
    unsigned chunks, float* __restrict__ partial) {
    constexpr unsigned mix_waves = MixRows + 1U;
    const unsigned m = threadIdx.x / kWave;
    const unsigned l = threadIdx.x % kWave;
    const unsigned n = Streams * hidden;
    const unsigned c = blockIdx.x;
    const unsigned r0 = blockIdx.y * kMixTile;
    const unsigned c0 = c * kChunk;
    const unsigned len = (c0 + kChunk < n) ? kChunk : (n - c0);
    const unsigned k_count = len / kWave;
    const bool squares = (m == MixRows);

    float f[kChunkK];
#pragma unroll
    for (unsigned k = 0; k < kChunkK; ++k) {
        f[k] = (!squares && k < k_count)
                   ? load_fn<FnIsF16>(fn, static_cast<std::size_t>(m) * n + c0 + k * kWave + l)
                   : 0.0F;
    }
    for (unsigned r = r0; r < r0 + kMixTile && r < rows; ++r) {
        const float* x = stream + static_cast<std::size_t>(r) * n + c0 + l;
        float xv[kChunkK];
#pragma unroll
        for (unsigned k = 0; k < kChunkK; ++k) {
            xv[k] = (k < k_count) ? x[k * kWave] : 0.0F;
        }
        float acc = 0.0F;
#pragma unroll
        for (unsigned k = 0; k < kChunkK; ++k) {
            if (k < k_count) acc = acc + (squares ? xv[k] : f[k]) * xv[k];
        }
        acc = warp_butterfly(acc);
        if (l == 0U) {
            partial[(static_cast<std::size_t>(r) * mix_waves + m) * chunks + c] = acc;
        }
    }
}

template <unsigned Streams, bool HasPost, bool HasComb, ::strix::hc::Store CollapseStore,
          ::strix::hc::MixEpsilon MixEps, ::strix::ops::norm::OutputForm NormForm, bool StoreA8 = false>
__global__ __launch_bounds__(kRmsLanes) void hc_mix_collapse_rms_kernel(
    const float* __restrict__ stream, const float* __restrict__ partial,
    const float* __restrict__ base, const float* __restrict__ scale,
    unsigned hidden, unsigned chunks, unsigned sinkhorn_iters,
    float pre_eps, float post_eps, float comb_eps, float post_mag,
    float mix_norm_eps, const float* __restrict__ gain, float rms_eps,
    float* __restrict__ mixes, float* __restrict__ output, float* __restrict__ collapsed_out,
    std::int8_t* __restrict__ a8_codes, float* __restrict__ a8_deltas, std::int32_t* __restrict__ a8_sums) {
    constexpr unsigned post_rows = HasPost ? Streams : 0U;
    constexpr unsigned comb_rows = (HasPost && HasComb) ? (Streams * Streams) : 0U;
    constexpr unsigned mix_rows = Streams + post_rows + comb_rows;
    constexpr unsigned mix_waves = mix_rows + 1U;
    static_assert(Streams == 4U && mix_waves <= kWave);

    extern __shared__ float collapsed[];
    __shared__ float sums[kRmsLanes];
    __shared__ float s_pre[Streams];

    const unsigned row = blockIdx.x;
    const unsigned flat = Streams * hidden;

    // Stage 1: Warp 0 finalizes mix row (ascending chunk sums + sigmoid + optional Sinkhorn).
    if (threadIdx.x < kWave) {
        const unsigned t = threadIdx.x;
        float d = 0.0F;
        if (t < mix_waves) {
            const float* p = partial + (static_cast<std::size_t>(row) * mix_waves + t) * chunks;
            for (unsigned c = 0; c < chunks; ++c) d = d + p[c];
        }
        const float mean_square =
            __shfl_sync(0xFFFFFFFFU, d, static_cast<int>(mix_rows), static_cast<int>(kWave)) / static_cast<float>(flat);
        const float rr = ::strix::hc::mix_rms_inverse(mean_square, mix_norm_eps, MixEps);
        float* o = mixes + static_cast<std::size_t>(row) * mix_rows;
        if (t < Streams) {
            const float pv = ::strix::numeric::declared_sigmoid((d * rr) * scale[0] + base[t]) + pre_eps;
            o[t] = pv;
            s_pre[t] = pv;
        } else if constexpr (HasPost) {
            if (t < 2U * Streams) {
                const float sig = ::strix::numeric::declared_sigmoid((d * rr) * scale[1] + base[t]);
                const float pv = post_mag * sig;
                o[t] = (post_eps != 0.0F) ? (pv + post_eps) : pv;
            }
        }
        if constexpr (HasPost && HasComb) {
            const unsigned e = t & 15U;
            const unsigned j = e / Streams;
            const unsigned k = e % Streams;
            float v = (__shfl_sync(0xFFFFFFFFU, d, static_cast<int>(2U * Streams + e), static_cast<int>(kWave)) * rr) *
                          scale[2] +
                      base[2U * Streams + e];
            auto at = [&](float x, unsigned jj, unsigned kk) {
                return __shfl_sync(0xFFFFFFFFU, x, static_cast<int>(jj * Streams + kk), static_cast<int>(kWave));
            };
            float mx = at(v, j, 0U);
            for (unsigned kk = 1U; kk < Streams; ++kk) {
                const float y = at(v, j, kk);
                mx = y > mx ? y : mx;
            }
            v = ::strix::numeric::declared_exp(v - mx);
            float sum = 0.0F;
            for (unsigned kk = 0U; kk < Streams; ++kk) sum = sum + at(v, j, kk);
            v = v / sum + comb_eps;
            for (unsigned it = 0U; it < sinkhorn_iters; ++it) {
                if (it != 0U) {
                    float rs = 0.0F;
                    for (unsigned kk = 0U; kk < Streams; ++kk) rs = rs + at(v, j, kk);
                    v = v / (rs + comb_eps);
                }
                float cs = 0.0F;
                for (unsigned jj = 0U; jj < Streams; ++jj) cs = cs + at(v, jj, k);
                v = v / (cs + comb_eps);
            }
            if (t < 16U) o[2U * Streams + t] = v;
        }
    }
    __syncthreads();

    // Stage 2: Collapse streams into shared memory and accumulate 256-lane FMA square chains.
    const float* x = stream + static_cast<std::size_t>(row) * flat;
    float* c_out = collapsed_out ? (collapsed_out + static_cast<std::size_t>(row) * hidden) : nullptr;
    float a = 0.0F;
    for (unsigned i = threadIdx.x; i < hidden; i += kRmsLanes) {
        const float v = ::strix::hc::collapse_at(x, hidden, i, s_pre, Streams, CollapseStore);
        collapsed[i] = v;
        if (c_out) c_out[i] = v;
        a = __fmaf_rn(v, v, a);
    }

    // Stage 3: 256-lane LDS halving tree + declared 1 / sqrt(ss / hidden + rms_eps) + OutputForm store (+ optional A8Store).
    const float ss = ::strix::ops::norm::lds_halving_sum<kRmsLanes>(sums, a);
    const float r = 1.0F / ::strix::numeric::declared_sqrt(ss / static_cast<float>(hidden) + rms_eps);
    float* row_out = output ? (output + static_cast<std::size_t>(row) * hidden) : nullptr;
    const bool has_gain = (gain != nullptr);
    if constexpr (StoreA8) {
        const unsigned warp = threadIdx.x >> 5U;
        const unsigned lane = threadIdx.x & 31U;
        const unsigned groups = hidden >> 5U;
        for (unsigned g = warp; g < groups; g += (kRmsLanes >> 5U)) {
            const unsigned i = g * 32U + lane;
            const float v = collapsed[i];
            const float wi = has_gain ? gain[i] : 1.0F;
            const float out_v = ::strix::ops::norm::finish<NormForm>(v * r, wi, has_gain);
            if (row_out != nullptr) row_out[i] = out_v;
            dense::detail::store_a8_group(out_v, a8_codes, a8_deltas, a8_sums,
                                          static_cast<std::size_t>(row) * groups + g, lane);
        }
    } else {
        for (unsigned i = threadIdx.x; i < hidden; i += kRmsLanes) {
            const float v = collapsed[i];
            const float wi = has_gain ? gain[i] : 1.0F;
            row_out[i] = ::strix::ops::norm::finish<NormForm>(v * r, wi, has_gain);
        }
    }
}

template <unsigned Streams, bool HasComb, ::strix::hc::Store ExpandStore>
__global__ __launch_bounds__(256) void hc_expand_kernel(
    const float* __restrict__ sub, const float* __restrict__ residual, const float* __restrict__ mixes,
    unsigned hidden, std::uint64_t total, float* __restrict__ out) {
    constexpr unsigned mix_rows = HasComb ? (2U * Streams + Streams * Streams) : (2U * Streams);
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const std::uint64_t per_row = static_cast<std::uint64_t>(Streams) * hidden;
    const unsigned r = static_cast<unsigned>(idx / per_row);
    const unsigned rest = static_cast<unsigned>(idx % per_row);
    const unsigned k = rest / hidden;
    const unsigned i = rest % hidden;
    const float* m = mixes + static_cast<std::size_t>(r) * mix_rows;
    const float* res = residual + static_cast<std::size_t>(r) * per_row;
    const float* comb = HasComb ? (m + 2U * Streams) : nullptr;
    out[idx] = ::strix::hc::expand_at(sub[static_cast<std::size_t>(r) * hidden + i], res, hidden, i, k,
                                      m[Streams + k], comb, Streams, ExpandStore);
}

template <unsigned Streams, bool HasPrevComb, ::strix::hc::Store ExpandStore,
          unsigned NextMixRows, bool NextFnIsF16, unsigned Waves>
__global__ __launch_bounds__(32U * Waves) void hc_expand_mix_partial_kernel(
    const float* __restrict__ sub, const float* residual, const float* __restrict__ prev_mixes,
    const void* __restrict__ next_fn, unsigned hidden, unsigned rows, unsigned chunks, unsigned row_tile,
    float* stream_out, float* __restrict__ next_partial) {
    constexpr unsigned prev_mix_rows = HasPrevComb ? (2U * Streams + Streams * Streams) : (2U * Streams);
    constexpr unsigned mix_waves = NextMixRows + 1U;
    constexpr unsigned block_threads = kWave * Waves;

    // Split decode CTAs process one row. Multi-row tiles need double buffering.
    __shared__ float s_x[Waves == mix_waves ? 2 : 1][kChunk];

    const unsigned m = (Waves == mix_waves ? 0U : blockIdx.z * Waves) + threadIdx.x / kWave;
    const unsigned l = threadIdx.x % kWave;
    const unsigned n = Streams * hidden;
    const unsigned c = blockIdx.x;
    const unsigned r0 = blockIdx.y * row_tile;
    const unsigned c0 = c * kChunk;
    const unsigned len = (c0 + kChunk < n) ? kChunk : (n - c0);
    const unsigned k_count = len / kWave;
    const bool squares = (m == NextMixRows);

    float f[kChunkK];
#pragma unroll
    for (unsigned k = 0; k < kChunkK; ++k) {
        f[k] = (!squares && k < k_count)
                   ? load_fn<NextFnIsF16>(next_fn, static_cast<std::size_t>(m) * n + c0 + k * kWave + l)
                   : 0.0F;
    }

    const unsigned r_end = (r0 + row_tile < rows) ? (r0 + row_tile) : rows;
    const unsigned k0 = c0 / hidden;
    const unsigned i0 = c0 - k0 * hidden;
    const bool fast_div = (hidden >= kChunk);
    for (unsigned r = r0; r < r_end; ++r) {
        float* sx = s_x[Waves == mix_waves ? ((r - r0) & 1U) : 0U];
        const float* sub_r = sub + static_cast<std::size_t>(r) * hidden;
        const float* res_r = residual + static_cast<std::size_t>(r) * n;
        const float* pm = prev_mixes + static_cast<std::size_t>(r) * prev_mix_rows;
        const float* comb = HasPrevComb ? (pm + 2U * Streams) : nullptr;
        float* out_r = stream_out + static_cast<std::size_t>(r) * n + c0;

        for (unsigned t = threadIdx.x; t < len; t += block_threads) {
            unsigned k_stream;
            unsigned i;
            if (fast_div) {
                i = i0 + t;
                k_stream = k0;
                if (i >= hidden) {
                    i -= hidden;
                    ++k_stream;
                }
            } else {
                const unsigned flat_idx = c0 + t;
                k_stream = flat_idx / hidden;
                i = flat_idx % hidden;
            }
            const float val = ::strix::hc::expand_at(sub_r[i], res_r, hidden, i, k_stream,
                                                     pm[Streams + k_stream], comb, Streams, ExpandStore);
            if (Waves == mix_waves || blockIdx.z == 0U) out_r[t] = val;
            sx[t] = val;
        }
        __syncthreads();

        float xv[kChunkK];
#pragma unroll
        for (unsigned k = 0; k < kChunkK; ++k) {
            xv[k] = (k < k_count) ? sx[k * kWave + l] : 0.0F;
        }
        float acc = 0.0F;
#pragma unroll
        for (unsigned k = 0; k < kChunkK; ++k) {
            if (k < k_count) acc = acc + (squares ? xv[k] : f[k]) * xv[k];
        }
        acc = warp_butterfly(acc);
        if (l == 0U) {
            next_partial[(static_cast<std::size_t>(r) * mix_waves + m) * chunks + c] = acc;
        }
        // Finish reading the single buffer before the next row overwrites it.
        if (Waves != mix_waves && r + 1U < r_end) __syncthreads();
    }
}

template <bool HasPost, bool HasComb>
cudaError_t launch_mix_partial_typed(const FusedHcRmsView& v, cudaStream_t s) {
    constexpr unsigned kStreams = 4U;
    constexpr unsigned kMixRows = kStreams + (HasPost ? kStreams : 0U) + ((HasPost && HasComb) ? 16U : 0U);
    const unsigned flat = kStreams * v.spec.hidden;
    const unsigned chunks = (flat + kChunk - 1U) / kChunk;
    const dim3 part_grid(chunks, (v.rows + kMixTile - 1U) / kMixTile);
    const dim3 part_block(kWave * (kMixRows + 1U));
    if (v.spec.fn == ::strix::hc::FnType::f16) {
        hc_mix_partial_kernel<kStreams, kMixRows, true><<<part_grid, part_block, 0, s>>>(
            v.stream, v.fn_f16, v.spec.hidden, v.rows, chunks, v.partial);
    } else {
        hc_mix_partial_kernel<kStreams, kMixRows, false><<<part_grid, part_block, 0, s>>>(
            v.stream, v.fn_f32, v.spec.hidden, v.rows, chunks, v.partial);
    }
    return cudaGetLastError();
}

template <bool HasPost, bool HasComb, ::strix::hc::Store CollapseStore,
          ::strix::hc::MixEpsilon MixEps, ::strix::ops::norm::OutputForm NormForm>
cudaError_t launch_collapse_rms_typed(const FusedHcRmsView& v, cudaStream_t s) {
    constexpr unsigned kStreams = 4U;
    const unsigned flat = kStreams * v.spec.hidden;
    const unsigned chunks = (flat + kChunk - 1U) / kChunk;
    const std::size_t smem = static_cast<std::size_t>(v.spec.hidden) * sizeof(float);
    if (v.a8_codes != nullptr) {
        hc_mix_collapse_rms_kernel<kStreams, HasPost, HasComb, CollapseStore, MixEps, NormForm, true>
            <<<dim3(v.rows), dim3(kRmsLanes), smem, s>>>(
                v.stream, v.partial, v.base, v.scale, v.spec.hidden, chunks, v.spec.sinkhorn_iters,
                v.spec.pre_eps, v.spec.post_eps, v.spec.comb_eps, v.spec.post_magnitude,
                v.spec.norm_eps, v.gain, v.rms_eps, v.mixes, v.output, v.collapsed_out,
                v.a8_codes, v.a8_deltas, v.a8_sums);
    } else {
        hc_mix_collapse_rms_kernel<kStreams, HasPost, HasComb, CollapseStore, MixEps, NormForm, false>
            <<<dim3(v.rows), dim3(kRmsLanes), smem, s>>>(
                v.stream, v.partial, v.base, v.scale, v.spec.hidden, chunks, v.spec.sinkhorn_iters,
                v.spec.pre_eps, v.spec.post_eps, v.spec.comb_eps, v.spec.post_magnitude,
                v.spec.norm_eps, v.gain, v.rms_eps, v.mixes, v.output, v.collapsed_out,
                nullptr, nullptr, nullptr);
    }
    return cudaGetLastError();
}

template <bool HasPost, bool HasComb, ::strix::hc::Store CollapseStore, ::strix::hc::MixEpsilon MixEps>
cudaError_t dispatch_norm_form(const FusedHcRmsView& v, cudaStream_t s) {
    using ::strix::ops::norm::OutputForm;
    if (v.norm_form == OutputForm::bf16_double)
        return launch_collapse_rms_typed<HasPost, HasComb, CollapseStore, MixEps, OutputForm::bf16_double>(v, s);
    if (v.norm_form == OutputForm::bf16_once)
        return launch_collapse_rms_typed<HasPost, HasComb, CollapseStore, MixEps, OutputForm::bf16_once>(v, s);
    return launch_collapse_rms_typed<HasPost, HasComb, CollapseStore, MixEps, OutputForm::plain>(v, s);
}

template <bool HasPost, bool HasComb, ::strix::hc::Store CollapseStore>
cudaError_t dispatch_mix_eps(const FusedHcRmsView& v, cudaStream_t s) {
    if (v.mix_epsilon == ::strix::hc::MixEpsilon::outside_sqrt)
        return dispatch_norm_form<HasPost, HasComb, CollapseStore, ::strix::hc::MixEpsilon::outside_sqrt>(v, s);
    return dispatch_norm_form<HasPost, HasComb, CollapseStore, ::strix::hc::MixEpsilon::inside_sqrt>(v, s);
}

template <bool HasPost, bool HasComb>
cudaError_t dispatch_collapse_rms(const FusedHcRmsView& v, cudaStream_t s) {
    if (v.spec.store == ::strix::hc::Store::bf16)
        return dispatch_mix_eps<HasPost, HasComb, ::strix::hc::Store::bf16>(v, s);
    return dispatch_mix_eps<HasPost, HasComb, ::strix::hc::Store::f32>(v, s);
}

template <bool HasPrevComb, ::strix::hc::Store ExpandStore, unsigned NextMixRows, unsigned Slices = 1U>
cudaError_t launch_expand_mix_partial_typed(const HcExpandMixPartialView& v, cudaStream_t s) {
    constexpr unsigned kStreams = 4U;
    const unsigned flat = kStreams * v.next_spec.hidden;
    const unsigned chunks = (flat + kChunk - 1U) / kChunk;
    // Spread rows across grid.y for decode/verify (R<=8 -> 1 row/CTA -> up to 160 CTAs for hidden=3072, 1 barrier)
    // and medium batches (R<=32 -> 2 rows/CTA -> up to 320 CTAs), keeping next_fn L2-hot across CTAs.
    const unsigned row_tile = (v.rows <= 8U) ? 1U : ((v.rows <= 32U) ? 2U : kMixTile);
    static_assert((NextMixRows + 1U) % Slices == 0U);
    constexpr unsigned waves = (NextMixRows + 1U) / Slices;
    const dim3 part_grid(chunks, (v.rows + row_tile - 1U) / row_tile, Slices);
    const dim3 part_block(kWave * waves);
    if (v.next_spec.fn == ::strix::hc::FnType::f16) {
        hc_expand_mix_partial_kernel<kStreams, HasPrevComb, ExpandStore, NextMixRows, true, waves>
            <<<part_grid, part_block, 0, s>>>(v.sub, v.residual, v.prev_mixes, v.next_fn_f16,
                                              v.next_spec.hidden, v.rows, chunks, row_tile, v.stream_out,
                                              v.next_partial);
    } else {
        hc_expand_mix_partial_kernel<kStreams, HasPrevComb, ExpandStore, NextMixRows, false, waves>
            <<<part_grid, part_block, 0, s>>>(v.sub, v.residual, v.prev_mixes, v.next_fn_f32,
                                              v.next_spec.hidden, v.rows, chunks, row_tile, v.stream_out,
                                              v.next_partial);
    }
    return cudaGetLastError();
}

template <bool HasPrevComb, ::strix::hc::Store ExpandStore>
cudaError_t dispatch_expand_next_site(const HcExpandMixPartialView& v, cudaStream_t s) {
    if (v.next_spec.site == ::strix::hc::Site::head) {
        return launch_expand_mix_partial_typed<HasPrevComb, ExpandStore, 4U>(v, s);
    }
    if (v.next_spec.comb == ::strix::hc::Comb::sinkhorn) {
        // Five equal slices cover the 24 projections and the squares warp.
        // Each CTA recomputes expansion, so in-place updates must stay unsplit.
        if (v.rows == 1U && v.stream_out != v.residual) {
            return launch_expand_mix_partial_typed<HasPrevComb, ExpandStore, 24U, 5U>(v, s);
        }
        return launch_expand_mix_partial_typed<HasPrevComb, ExpandStore, 24U>(v, s);
    }
    return launch_expand_mix_partial_typed<HasPrevComb, ExpandStore, 8U>(v, s);
}

template <bool HasPrevComb>
cudaError_t dispatch_expand_store(const HcExpandMixPartialView& v, cudaStream_t s) {
    if (v.expand_spec.store == ::strix::hc::Store::bf16)
        return dispatch_expand_next_site<HasPrevComb, ::strix::hc::Store::bf16>(v, s);
    return dispatch_expand_next_site<HasPrevComb, ::strix::hc::Store::f32>(v, s);
}

bool valid_fused_rms_view(const FusedHcRmsView& v) {
    if (!v.spec.valid() || v.spec.streams != 4U || v.spec.hidden == 0U || v.spec.hidden > 8192U ||
        (v.spec.flat() % kWave) != 0U || v.rows == 0U ||
        v.stream == nullptr || v.base == nullptr || v.scale == nullptr ||
        v.partial == nullptr || v.mixes == nullptr || (v.output == nullptr && v.a8_codes == nullptr)) {
        return false;
    }
    if (v.a8_codes != nullptr && (v.a8_deltas == nullptr || (v.spec.hidden % 32U) != 0U)) {
        return false;
    }
    if (v.spec.fn == ::strix::hc::FnType::f16 && v.fn_f16 == nullptr) return false;
    if (v.spec.fn == ::strix::hc::FnType::f32 && v.fn_f32 == nullptr) return false;
    return true;
}

cudaError_t enqueue_collapse_rms_only(const FusedHcRmsView& v, cudaStream_t cuda_stream) {
    if (v.spec.site == ::strix::hc::Site::head) {
        return dispatch_collapse_rms<false, false>(v, cuda_stream);
    }
    if (v.spec.comb == ::strix::hc::Comb::sinkhorn) {
        return dispatch_collapse_rms<true, true>(v, cuda_stream);
    }
    return dispatch_collapse_rms<true, false>(v, cuda_stream);
}

}  // namespace

cudaError_t enqueue_hc_mix_partial(const FusedHcRmsView& v, cudaStream_t cuda_stream) {
    if (!v.spec.valid() || v.spec.streams != 4U || v.spec.hidden == 0U || v.spec.hidden > 8192U ||
        (v.spec.flat() % kWave) != 0U || v.rows == 0U || v.stream == nullptr || v.partial == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (v.spec.fn == ::strix::hc::FnType::f16 && v.fn_f16 == nullptr) return cudaErrorInvalidValue;
    if (v.spec.fn == ::strix::hc::FnType::f32 && v.fn_f32 == nullptr) return cudaErrorInvalidValue;

    if (v.spec.site == ::strix::hc::Site::head) {
        return launch_mix_partial_typed<false, false>(v, cuda_stream);
    }
    if (v.spec.comb == ::strix::hc::Comb::sinkhorn) {
        return launch_mix_partial_typed<true, true>(v, cuda_stream);
    }
    return launch_mix_partial_typed<true, false>(v, cuda_stream);
}

cudaError_t enqueue_mix_collapse_rms(const FusedHcRmsView& v, cudaStream_t cuda_stream) {
    if (!valid_fused_rms_view(v)) {
        return cudaErrorInvalidValue;
    }
    if (const cudaError_t e = enqueue_hc_mix_partial(v, cuda_stream); e != cudaSuccess) return e;
    return enqueue_collapse_rms_only(v, cuda_stream);
}

cudaError_t enqueue_hc_expand_mix_partial(const HcExpandMixPartialView& v, cudaStream_t cuda_stream) {
    if (!v.expand_spec.valid() || !v.next_spec.valid() ||
        v.expand_spec.streams != 4U || v.next_spec.streams != 4U ||
        v.expand_spec.site != ::strix::hc::Site::sublayer ||
        v.expand_spec.hidden != v.next_spec.hidden ||
        v.next_spec.hidden == 0U || v.next_spec.hidden > 8192U ||
        (v.next_spec.flat() % kWave) != 0U || v.rows == 0U ||
        v.sub == nullptr || v.residual == nullptr || v.prev_mixes == nullptr ||
        v.stream_out == nullptr || v.next_partial == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (v.expand_spec.comb == ::strix::hc::Comb::sinkhorn && v.stream_out == v.residual) {
        return cudaErrorInvalidValue;
    }
    if (v.next_spec.fn == ::strix::hc::FnType::f16 && v.next_fn_f16 == nullptr) return cudaErrorInvalidValue;
    if (v.next_spec.fn == ::strix::hc::FnType::f32 && v.next_fn_f32 == nullptr) return cudaErrorInvalidValue;

    if (v.expand_spec.comb == ::strix::hc::Comb::sinkhorn) {
        return dispatch_expand_store<true>(v, cuda_stream);
    }
    return dispatch_expand_store<false>(v, cuda_stream);
}

cudaError_t enqueue_hc_expand_mix_collapse_rms(const ::strix::hc::Spec& expand_spec,
                                               const float* sub, const float* residual,
                                               const float* prev_mixes, float* stream_out,
                                               const FusedHcRmsView& next_view,
                                               cudaStream_t cuda_stream) {
    if (stream_out == nullptr) return cudaErrorInvalidValue;
    if (next_view.stream != nullptr && next_view.stream != stream_out) return cudaErrorInvalidValue;
    FusedHcRmsView bound = next_view;
    bound.stream = stream_out;
    if (!valid_fused_rms_view(bound)) return cudaErrorInvalidValue;

    HcExpandMixPartialView ev{};
    ev.expand_spec = expand_spec;
    ev.next_spec = bound.spec;
    ev.rows = bound.rows;
    ev.sub = sub;
    ev.residual = residual;
    ev.prev_mixes = prev_mixes;
    ev.next_fn_f32 = bound.fn_f32;
    ev.next_fn_f16 = bound.fn_f16;
    ev.stream_out = stream_out;
    ev.next_partial = bound.partial;
    if (const cudaError_t e = enqueue_hc_expand_mix_partial(ev, cuda_stream); e != cudaSuccess) return e;
    return enqueue_collapse_rms_only(bound, cuda_stream);
}

cudaError_t enqueue_hc_expand(const ::strix::hc::Spec& spec, std::uint32_t rows,
                              const float* sub, const float* residual, const float* mixes,
                              float* out, cudaStream_t cuda_stream) {
    if (!spec.valid() || spec.streams != 4U || spec.site != ::strix::hc::Site::sublayer || rows == 0U ||
        sub == nullptr || residual == nullptr || mixes == nullptr || out == nullptr) {
        return cudaErrorInvalidValue;
    }
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * 4U * spec.hidden;
    const unsigned blocks = static_cast<unsigned>((total + 255ULL) / 256ULL);
    const bool has_comb = (spec.comb == ::strix::hc::Comb::sinkhorn);
    const bool bf16_store = (spec.store == ::strix::hc::Store::bf16);
    if (has_comb && bf16_store) {
        hc_expand_kernel<4U, true, ::strix::hc::Store::bf16><<<blocks, 256, 0, cuda_stream>>>(
            sub, residual, mixes, spec.hidden, total, out);
    } else if (has_comb) {
        hc_expand_kernel<4U, true, ::strix::hc::Store::f32><<<blocks, 256, 0, cuda_stream>>>(
            sub, residual, mixes, spec.hidden, total, out);
    } else if (bf16_store) {
        hc_expand_kernel<4U, false, ::strix::hc::Store::bf16><<<blocks, 256, 0, cuda_stream>>>(
            sub, residual, mixes, spec.hidden, total, out);
    } else {
        hc_expand_kernel<4U, false, ::strix::hc::Store::f32><<<blocks, 256, 0, cuda_stream>>>(
            sub, residual, mixes, spec.hidden, total, out);
    }
    return cudaGetLastError();
}

}  // namespace strix::cuda::core::hc
