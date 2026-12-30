#pragma once

#include "core/iu4a4_gdp6.hpp"
#include "core/iu4a4_projections.hpp"
#ifdef __HIPCC__
#include "strix/hip/core/gdp6_conv_l2_epilogue.cuh"
#endif

namespace strix::core::iu4a4_gdp6 {

#ifdef __HIPCC__
enum class GdpPanelKind : unsigned { q = 0U, k = 1U, v = 2U };

// Fused GDP6 conv1d + SiLU (+ L2 norm for Q/K) epilogue for iu4a4_dense::gemm_kernel.
// Geometry matches the 128x128 CTA (kWavesM=4 x 32 rows, kWavesN=2 x 64 cols):
//   - Q/K: one CTA covers one 128-channel panel (wn=0 cols 0..63, wn=1 cols 64..127).
//   - V:   each wave covers one 64-channel panel (no L2 norm, no inter-wave sync).
// Rows 0..2 of each 32-row tile are written raw (for fix_prefix<32, false, X> to finish);
// rows 3..31 are convolved (+ L2-normalized for Q/K) inline using the staged LDS buffer.
// Note: Q/K L2 reduction sums (p0+p1) per wave then (w0+w1) across the two waves, which can
// differ by ~1 ULP from packed_panel's single-wave 4-way FMA order; gate behind
// STRIX_NANO_GDP_PANEL_EPI. Un-normalized Q/K SiLU outputs stay in FP32 registers across the
// CTA sync (no FP16 double-rounding, no v.out read-back) and are converted/written once.
// V has zero L2 norm and is bitwise identical to packed_panel when QKV_FP16 == XCONV_FP16.
template <class X, GdpPanelKind Kind>
struct GdpPanelStore {
    static constexpr bool kStagedEpilogue = true;
    static constexpr bool kGdpPanelEpilogue = true;
    static constexpr bool kNeedsCtaSync = (Kind != GdpPanelKind::v);

    strix::hip::core::gdp6::PanelView<X> view;
    unsigned heads;

    __device__ __forceinline__ std::size_t wave_packed_base(unsigned nt0, unsigned wn) const {
        if constexpr (Kind == GdpPanelKind::q) {
            const unsigned cta_col = (nt0 - wn * iu4a4_dense::kTw) * 16U;
            const unsigned h = cta_col / 128U;
            return std::size_t(h) * 704U + std::size_t(wn) * 64U;
        } else if constexpr (Kind == GdpPanelKind::k) {
            const unsigned cta_col = (nt0 - wn * iu4a4_dense::kTw) * 16U;
            const unsigned k_panel = cta_col / 128U;
            const unsigned r_idx = k_panel / heads;
            const unsigned h = k_panel % heads;
            return std::size_t(h) * 704U + std::size_t(1U + r_idx) * 128U + std::size_t(wn) * 64U;
        } else {
            const unsigned v_panel = (nt0 * 16U) / 64U;
            const unsigned v_idx = v_panel / heads;
            const unsigned h = v_panel % heads;
            return std::size_t(h) * 704U + 512U + std::size_t(v_idx) * 64U;
        }
    }

    __device__ __forceinline__ static float round_input(float x) {
        if constexpr (sizeof(X) == 2) {
            return static_cast<float>(static_cast<X>(x));
        } else {
            return x;
        }
    }

    __device__ __forceinline__ void run_staged(
        float* st, unsigned stage_stride, float* ss_lds,
        const float (&acc)[iu4a4_dense::kTw][iu4a4_dense::kTm][8],
        const float (&bm)[iu4a4_dense::kTm],
        unsigned wm, unsigned wn, unsigned lane, unsigned l16, unsigned hi,
        unsigned mt0, unsigned nt0, unsigned total_rows, unsigned row_count,
        bool is_last, unsigned ntiles) const
    {
        namespace g6 = strix::hip::core::gdp6;
        const std::size_t first = std::size_t(mt0) * 16U;
        const bool wave_live = (row_count > 0U) && (nt0 < ntiles) && (first < total_rows);
        const std::size_t base_wave = wave_live ? wave_packed_base(nt0, wn) : 0U;
        const g6::Tile<32U, X> tile{view, first, row_count, is_last};

        if constexpr (kNeedsCtaSync) {
            // Keep un-normalized SiLU values in FP32 registers (64 floats; acc is dead after
            // staging p=1). Unrolled so constant indices avoid local-memory scratch spills.
            float out_reg[iu4a4_dense::kTw / 2U][32U];
#pragma unroll
            for (unsigned p = 0; p < iu4a4_dense::kTw / 2U; ++p) {
                if (wave_live) {
#pragma unroll
                    for (unsigned j = 0; j < iu4a4_dense::kTm; ++j)
#pragma unroll
                        for (unsigned k = 0; k < 2U; ++k)
#pragma unroll
                            for (unsigned e = 0; e < 8U; ++e) {
                                float v = acc[2U * p + k][j][e] * bm[j];
                                asm volatile("" : "+v"(v));
                                st[(j * 16U + l16) * stage_stride + k * 16U + 2U * e + hi] = v;
                            }
                }
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
                __builtin_amdgcn_wave_barrier();
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");

                if (wave_live) {
                    const std::size_t c = base_wave + std::size_t(p) * 32U + lane;
                    const g6::Four taps = g6::load(view.taps + 4U * c);
                    g6::Four s{};
#pragma unroll
                    for (unsigned r = 0; r < 32U; ++r) {
                        if (r < row_count) {
                            const float x = round_input(st[r * stage_stride + lane]);
                            const bool ready = (r >= 3U);
                            const float out_v = g6::push(s, x, taps, ready);
                            out_reg[p][r] = out_v;
                            if (ready) {
                                const float ps = ::strix::core::act_q8_1::warp_sum32(fmaf(out_v, out_v, 0.f));
                                if (lane == 0U) {
                                    const unsigned idx = (wm * iu4a4_dense::kWavesN + wn) * 32U + r;
                                    ss_lds[idx] = (p == 0U) ? ps : (ss_lds[idx] + ps);
                                }
                            }
                        }
                    }
                    tile.template finish<false, false>(c, s);
                }

                if (p + 1U < iu4a4_dense::kTw / 2U) {
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
                    __builtin_amdgcn_wave_barrier();
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
                }
            }

            __syncthreads();
            if (wave_live) {
                const std::size_t c0 = base_wave + lane;
                const std::size_t c1 = base_wave + 32U + lane;
                const unsigned idx0 = (wm * iu4a4_dense::kWavesN + 0U) * 32U;
                const unsigned idx1 = (wm * iu4a4_dense::kWavesN + 1U) * 32U;
#pragma unroll
                for (unsigned r = 0; r < 32U; ++r) {
                    if (r < row_count) {
                        if (r < 3U) {
                            tile.write(r, c0, out_reg[0][r]);
                            tile.write(r, c1, out_reg[1][r]);
                        } else {
                            const float total = ss_lds[idx0 + r] + ss_lds[idx1 + r];
                            const float inv = 1.f / sqrtf(total + view.epsilon);
                            tile.write(r, c0, out_reg[0][r] * inv);
                            tile.write(r, c1, out_reg[1][r] * inv);
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (unsigned p = 0; p < iu4a4_dense::kTw / 2U; ++p) {
                if (wave_live) {
#pragma unroll
                    for (unsigned j = 0; j < iu4a4_dense::kTm; ++j)
#pragma unroll
                        for (unsigned k = 0; k < 2U; ++k)
#pragma unroll
                            for (unsigned e = 0; e < 8U; ++e) {
                                float v = acc[2U * p + k][j][e] * bm[j];
                                asm volatile("" : "+v"(v));
                                st[(j * 16U + l16) * stage_stride + k * 16U + 2U * e + hi] = v;
                            }
                }
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
                __builtin_amdgcn_wave_barrier();
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");

                if (wave_live) {
                    const std::size_t c = base_wave + std::size_t(p) * 32U + lane;
                    const g6::Four taps = g6::load(view.taps + 4U * c);
                    g6::Four s{};
                    for (unsigned r = 0; r < row_count; ++r) {
                        const float x = round_input(st[r * stage_stride + lane]);
                        const bool ready = (r >= 3U);
                        tile.write(r, c, g6::push(s, x, taps, ready));
                    }
                    tile.template finish<false, false>(c, s);
                }

                if (p + 1U < iu4a4_dense::kTw / 2U) {
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
                    __builtin_amdgcn_wave_barrier();
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
                }
            }
        }
    }
};
#endif

// Split at the store so both beta packers and the in-place decay
// precompute keep their compact token strides, without a scatter launch.
struct BetaAlphaStore : f16_dense_tall::RawStore {
    float *beta_out, *alpha_out;

    __device__ Tile open(unsigned tile, const f16_dense_tall::ColumnTile&, unsigned c) const {
        const unsigned col = tile * 16U + c;
        const unsigned p = BetaAlpha::plane(col);
        return {p == beta ? beta_out : alpha_out, T2::slice(p).size, BetaAlpha::local(col)};
    }
    template<class F> __device__ void run(F&& f) { f(*this); }
};

// Opt in at load time. The caller validates the device reader and keeps its
// weights alive through the pack. The two disjoint planes outlive all calls.
template<class Shape = T2>
class T2Image {
    iu4a4_projections::Image image_{};

public:
    template<class Value>
    [[nodiscard]] hipError_t enqueue_build(const typename Shape::template Source<Value>& src, unsigned in,
                                           std::span<std::uint8_t> codes, std::span<float> steps,
                                           iu4a4_projections::RoundPolicy round, hipStream_t stream) {
        using Round = iu4a4_projections::RoundPolicy;
        image_ = {};
        const auto layout = Shape::physical(in);
        if (!layout.admitted() || !Shape::fits(in, codes, steps) ||
            (round != Round::none && round != Round::incumbent))
            return hipErrorInvalidValue;

        iu4a4_dense::enqueue_requantise_source(src, in, Shape::rows, codes.data(), steps.data(), stream);
        const auto status = hipGetLastError();
        if (status == hipSuccess) {
            iu4a4_projections::Seal seal{};
            seal.in = in;
            seal.rule = static_cast<unsigned>(src.rule);
            seal.round = round;
            image_ = {codes.data(), steps.data(), layout, seal};
        }
        return status;
    }

    // Order after build. One activation quantisation and one GEMM. Read
    // Shape::output(y.data(), p) with its parent stride after stream completion.
    [[nodiscard]] hipError_t enqueue_prefill(const float* x, unsigned x_stride, unsigned tokens,
                                             std::span<float> y, const iu4a4_projections::Workspace& ws,
                                             hipStream_t stream) const {
        if (!Shape::fits_output(y, tokens)) return hipErrorInvalidValue;
        float* outputs[] = {y.data()};
        const bool bf16 = image_.seal.round == iu4a4_projections::RoundPolicy::incumbent;
        return iu4a4_projections::enqueue_call(x, nullptr, x_stride, tokens, image_, outputs, bf16, ws, stream);
    }
};

}  // namespace strix::core::iu4a4_gdp6
