// CUDA port, bit-identical to the HIP A8-profile tiled prefill (gfx1151), of the Qwen3.8-Flash-Next hyper-connection
// mixes, the elementwise steps (token embedding, hyper expand, inject, MoE combine), the MoE router (logits + top-10
// selection) and the one-row Q8_0 LM head. Host launch API over device pointers; no engine types.
//
// Layouts (all row-major, rows contiguous):
//   expanded BF16 rows    [rows][10240]          (4 streams x 2560; stream s at s*2560)
//   hidden BF16 rows      [rows][2560]
//   normalized workspace  [rows][kNormalizedPitch] FP32: 10240 normalized values, then the 320 low values (HIP layout)
//   injection             [rows][4] FP32
//   Q8_0 tensors exactly as in the GGUF (34-byte blocks: FP16 scale, 32 int8 codes).
// Every kernel is stream ordered, has no atomics, and computes each (row, output) value with the HIP operation order.
#pragma once

#include <cstddef>
#include "strix/cuda/qwen_exp_shape.hpp"
#include <cstdint>
#include <stdexcept>

#include <cuda_runtime.h>

namespace strix::cuda::amdmath { struct Tables; }

namespace strix::cuda::qwen_hc {

constexpr unsigned kHidden = ::strix::cuda::qwen_exp::kShape.hidden, kStreams = ::strix::cuda::qwen_exp::kShape.hc_streams, kWide = ::strix::cuda::qwen_exp::kShape.expanded(), kRank = ::strix::cuda::qwen_exp::kShape.hc_rank;
constexpr unsigned kNormalizedPitch = kWide + kRank;  // floats per normalized-workspace row
constexpr unsigned kExperts = ::strix::cuda::qwen_exp::kShape.experts, kTopK = ::strix::cuda::qwen_exp::kShape.top_k, kVocab = ::strix::cuda::qwen_exp::kShape.vocab;

// Per-call (or per-load) repack of one mix's Q8_0 down [320][10240] and up [10240][320] weights into coalesced
// layouts. Pure data movement: the values are the same FP16 scales (widened exactly) and int8 codes.
struct HcPacked {
    std::int8_t* down_codes;   // [320 outputs][10240 features]
    float* down_scales;        // [320 outputs][320 blocks]
    std::uint32_t* up_codes;   // [80 k-quads][4 streams][2560 features]: codes k = 4q .. 4q+3 of up row s*2560+f
    float* up_scales;          // [10 blocks][4 streams][2560 features]
};
[[nodiscard]] std::size_t hc_packed_bytes() noexcept;
[[nodiscard]] HcPacked hc_packed_view(void* base) noexcept;  // base: cudaMalloc'ed, hc_packed_bytes(), 16-byte aligned
void hc_pack(const void* down_q8, const void* up_q8, const HcPacked& packed, cudaStream_t stream);

// full preserves every normalized value. compact stores only the four stream inverses
// at [row][0..3] plus low values at [row][kWide..kNormalizedPitch); input/norm must
// remain live and unchanged through all stages, with 8/16-byte alignment respectively.
// Select the same explicit layout for every staged call. Compact does not support gates.
// automatic is allowed only for a complete call: its workspace is private scratch,
// and the governed compact lever, alignment and decode route determine its layout.
enum class HcWorkspaceLayout { full, compact, automatic };

struct HcMixArgs {
    const std::uint16_t* input = nullptr;  // expanded BF16 [rows][10240]
    const float* norm = nullptr;           // hc_*_norm / output_hc_norm F32 [10240]
    const float* inject = nullptr;         // hc_*_inject F32 [4][10240]; nullptr for final_hyper_mix
    HcPacked packed{};                     // from hc_pack of hc_*_down / hc_*_up
    float epsilon = 1e-6F;                 // model rms_norm_epsilon
    std::uint32_t rows = 0;
    float* normalized = nullptr;           // workspace [rows][kNormalizedPitch]
    float* injection = nullptr;            // [rows][4]; ignored when inject == nullptr
    std::uint16_t* output = nullptr;       // BF16 [rows][2560]
    float* gates = nullptr;                // optional scratch [rows][4][2560]: split the sigmoid/mix epilogue into its own
                                           // full-occupancy kernel (same values; nullptr = fused output kernel)
    bool mma = false;                      // FAST form (Config::forms.hc_mma): projection + output on FP16 tensor cores, FP32 acc
                                           // (prefill-sized windows only; false = the exact kernels)
    int inject_exp = 0;                    // mma only: FP16 inject operand = w * 2^inject_exp, accumulator * 2^-inject_exp
                                           // (qwen_hc_fp16_range.hpp inject_exp; 0 = v1 rounding; the exact kernels ignore it)
    HcWorkspaceLayout workspace_layout = HcWorkspaceLayout::full;
    int output_batched = -1;               // exact fused output epilogue: -1 = lever qwen_hc_output_batched_sigmoid (default on),
                                           // 0 = per-element sigmoids, 1 = batched table gathers (same bits; test/timing seam)
};
// Epilogue form of the exact fused output kernel (hc_output_kernel<true, *, Batched>): the explicit per-call choice wins over
// the lever. Both forms give the same bits (amd_expf_batch = amd_expf per element); only the gather schedule differs.
inline bool hc_output_batched(const HcMixArgs& a, bool lever_on) { return a.output_batched < 0 ? lever_on : a.output_batched != 0; }
// One host admission decision, shared by all producers and consumers (including MMA).
// rows_cap: the largest row count hc_mix runs on its rows forms (core::decode_rows_max() with the rows split on, else 8). Those
// forms need the full layout, so an exact automatic call at or below it is never compact (compact sent 9..16-row windows to the
// tiled prefill kernels: 6 + 20 CTAs on the whole GPU). exact_full (lever qwen_hc_exact_full_workspace): exact automatic calls keep
// the full layout; the compact rebuild adds ALU work to latency-bound kernels (sm_120 fixture, 8076 rows: mix 4.045 ms full vs
// 4.227 compact per site, same output / injection / low hashes). The FAST (mma) forms keep the compact admission.
// Defaults (8, false) are the admission before these two rules.
inline bool hc_compact_workspace(const HcMixArgs& a, unsigned stages, bool enabled, bool decode_rows, unsigned rows_cap = 8U,
                                 bool exact_full = false) {
    if (a.workspace_layout == HcWorkspaceLayout::full) return false;
    const bool eligible = !a.gates && a.input && a.norm &&
        (reinterpret_cast<std::uintptr_t>(a.input) & 7U) == 0U &&
        (reinterpret_cast<std::uintptr_t>(a.norm) & 15U) == 0U;
    if (a.workspace_layout == HcWorkspaceLayout::compact) {
        if (!eligible) throw std::invalid_argument("qwen_hc compact workspace: requires aligned input/norm and no gates");
        return true;  // explicit staged format, independent of automatic policy
    }
    if (stages != 15U) throw std::invalid_argument("qwen_hc automatic workspace requires all stages");
    if (!enabled || !eligible) return false;
    if (a.mma) return true;
    if (exact_full) return false;
    return a.rows > rows_cap || !decode_rows;
}
// rows_prepare_hyper_norm + wide2_splitk_hyper_projection<8,Vopd> + wide2_hyper_output<u16,32,RowsFirst> (3 launches).
// stages (test/timing seam): bit 0 norm, bit 1 projection, bit 2 output (gates), bit 3 split epilogue alone.
void hc_mix(const HcMixArgs& args, const amdmath::Tables& tables, cudaStream_t stream, unsigned stages = 15U);
// Decode trait: full normalized workspace, exact FMA schedules, optional unrounded router input.
void hc_mix_f32(const HcMixArgs& args, const float* input, float* router_input, const amdmath::Tables& tables, cudaStream_t stream);

// embedding_kernel<u16, q8_0>: out[r][f] = bf16(scale * code) of row ids[r] of token_embd (Q8_0 [vocab][2560]).
void token_embedding(const void* token_embd_q8, const std::uint32_t* ids, std::uint32_t rows, std::uint16_t* out,
    cudaStream_t stream);
// hyper_expand_kernel<u16>: out[r][s*2560+f] = in[r][f].
void hyper_expand(const std::uint16_t* in, std::uint32_t rows, std::uint16_t* out, cudaStream_t stream);
void hyper_expand(const std::uint16_t* in, std::uint32_t rows, float* out, cudaStream_t stream);
void draft_tap(const float* in, std::uint32_t rows, std::uint16_t* out, cudaStream_t stream);
// inject_rows_kernel / inject_kernel<u16>: out[r][s*2560+f] = bf16(fma(hidden[r][f], injection[r][s], hyper[r][s*2560+f])).
void inject(const std::uint16_t* hyper, const std::uint16_t* hidden, const float* injection, std::uint32_t rows,
    std::uint16_t* out, cudaStream_t stream);
void inject(const float* hyper, const std::uint16_t* hidden, const float* injection, std::uint32_t rows,
    float* out, cudaStream_t stream);
// combine_rows_kernel<u16>: out[r][f] = bf16(shared + routed).
void combine(const std::uint16_t* shared, const std::uint16_t* routed, std::uint32_t rows, std::uint16_t* out,
    cudaStream_t stream);
// Fused combine + inject (bit-identical to combine() followed by inject()): avoids the intermediate combined buffer.
void combine_inject(const std::uint16_t* hyper, const std::uint16_t* shared, const std::uint16_t* routed,
    const float* injection, std::uint32_t rows, std::uint16_t* out, cudaStream_t stream);

// lanes_tiles_moe_route_logits_kernel<u16,2,64>: logits[r][e] = fma chain over f = 0..2559 ascending from 0.
void route_logits(const std::uint16_t* hidden, const float* gate_inp, std::uint32_t rows, float* logits, cudaStream_t stream);
void route_logits(const float* hidden, const float* gate_inp, std::uint32_t rows, float* logits, cudaStream_t stream);
// rows_moe_route_select_kernel<wave>: softmax, top-k (ties: lower index), optional renormalisation.
void route_select(const float* logits, std::uint32_t rows, std::uint32_t top_k, bool normalize, const amdmath::Tables& tables,
    std::uint32_t* ids, float* weights, cudaStream_t stream);

// prefetch8_wave_q8_lm_head_kernel<u16,8> for one row: logits[v] over output.weight (Q8_0 [248320][2560]).
void lm_head(const std::uint16_t* hidden, const void* output_q8, std::uint32_t vocab, float* logits, cudaStream_t stream);
// The same per-row values for 1..8 rows reading output.weight once (hidden row r at hidden + r * hidden_stride, logits row
// r at logits + r * logits_stride).
void lm_head_rows(const std::uint16_t* hidden, std::uint64_t hidden_stride, std::uint32_t rows, const void* output_q8,
    std::uint32_t vocab, float* logits, std::uint64_t logits_stride, cudaStream_t stream);
[[nodiscard]] std::uint32_t first_max_token(const float* logits, std::size_t count);

}  // namespace strix::cuda::qwen_hc
