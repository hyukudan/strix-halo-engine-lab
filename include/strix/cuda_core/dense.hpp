#pragma once
#include "strix/core/rows.hpp"
#include "strix/cuda_core/types.hpp"
#include "strix/head_argmax.hpp"

#include <span>
#include <string_view>

namespace strix::core::rows { struct A8WriteView; }

namespace strix::weight { enum class Exactness : std::uint8_t; }

namespace strix::cuda_core {

// Dense arithmetic identity. fp32: the CUDA-core FP32 reference below (documented fixed order, rows 1..16 fast path).
// mma3 (default, "qwen35-cuda-exact-mma3-v1"): BF16 tensor-core mma.sync m16n8k16, FP32 accumulate, the FP32 activation split exactly
// into hi/mid/lo bf16 terms; FAST policies: mma2 (hi+mid), mma1 (hi only). One fixed K order for every row count 1..32 (see
// src/cuda/core/dense/dense_mma.cu); falls back to fp32 for shapes it does not cover (in % 32, out % 16, f32 weights).
enum class DenseArith : std::uint8_t { fp32, mma3, mma2, mma1 };
void set_dense_arith(DenseArith a);  // takes effect for launches / graph captures made afterwards
DenseArith dense_arith();

// y[r][o] = sum_k W[o][k] * x[r][k] (+ residual[r][o]) for r < rows. x is FP32 [rows][in], y FP32 [rows][out].
// BF16, F32 and Q8_0 admit 1..kMaxRows; calls above kMaxShortRows use successive short-row launches.
// FIXED ORDER (identical for every row count and launch shape): one warp per output o. bf16/f32: lane l owns chunks
// c = l + 32 i of 8 consecutive elements (i ascending) and adds the rounded products in ascending element order into one
// FP32 accumulator; q8_0: lane l owns blocks b = l + 32 i; per block s = sequential sum_j (float(q_j) * x_j), then
// acc = acc + fl(d * s). The 32 lane accumulators are combined by the xor butterfly (offsets 16,8,4,2,1).
// The optional residual is added after the dot is complete, so y = residual + W x is bitwise (W x) then add. y may alias
// residual. Requires in % 8 == 0 (bf16/f32) or in % 32 == 0 (q8_0).
cudaError_t dense_rows(const DenseWeight& w, const float* x, float* y, std::uint32_t rows, const float* residual,
                       cudaStream_t stream, DenseArith arithmetic = dense_arith());

// BF16 or FP32 weights with the same FP32 dot order as dense_rows. For long
// windows, assign an independent row window to each grid Y coordinate.
cudaError_t dense_fp32_rows_grid(const DenseWeight& w, const float* x, float* y, std::uint32_t rows,
                                cudaStream_t stream);

// Q8_0 MMA1, 1..8 rows. Round the completed FP32 sums to BF16, stored as FP32.
cudaError_t dense_q8_mma1_rows_round(const DenseWeight* ws, float* const* ys, int n, const float* x,
                                    std::uint32_t rows, cudaStream_t stream);

// MMA3 BF16 tile shapes only. Round each completed FP32 sum to BF16, stored as FP32.
cudaError_t dense_bf16_mma3_rows_round(const DenseWeight* ws, float* const* ys, int n, const float* x,
                                      std::uint32_t rows, cudaStream_t stream);

// Wide BF16 MMA3 reuses the short-row K chain. Up to 64 rows fit one tile;
// wider decode uses a grid of independent stripes, up to kMaxDecodeRows.
// The separately admitted grouped verify planner is limited to 64 rows.
inline constexpr std::uint32_t kMaxWideBf16Rows = 64U;
enum class Bf16WideRowsReuse { standard, rows64 };
cudaError_t dense_bf16_mma3_rows_wide(const DenseWeight* ws, float* const* ys, int n, const float* x,
                                     std::uint32_t rows, bool round_bf16, cudaStream_t stream,
                                     Bf16WideRowsReuse reuse = Bf16WideRowsReuse::standard, int terms = 3);

// Grouped MMA3 row tiles (1..32, up to 64 for verify). Empty epilogue (0) stores FP32.
// The residual chain adds aux[0] as FP32 [rows][out], and the round chain is
// available for both formats. Supports plain.bf16@1 and gguf.q8_0@1 weights,
// contiguous, 16-byte-aligned FP32 [rows][in] inputs and empty prologues.
inline constexpr std::uint16_t kRowsAddResidual = 1;
inline constexpr std::uint16_t kRowsRoundBf16 = 2;
// Device scratch lets underfilled singleton BF16 jobs spread fixed K chains
// across CTAs. Qualification may also request multirow split-K. A short plane
// keeps the unsplit launch. The stream owns the plane, disjoint from all operands.
using core::rows::kBf16RowsSplitChains;
using core::rows::kMaxBf16RowsSplitK;
using core::rows::Bf16KChainPolicy;
std::size_t dense_mma3_rows_split_floats(const core::rows::Plan& plan,
                                        Bf16KChainPolicy policy = Bf16KChainPolicy::automatic);
cudaError_t dense_mma3_rows_grouped(const core::rows::Plan& plan, cudaStream_t stream, bool fill_waves = false,
                                    std::span<float> split_scratch = {},
                                    Bf16KChainPolicy policy = Bf16KChainPolicy::automatic);

// Packed Q8_0 decode consumers of one shared normalized activation. An
// A8 image replaces the FP32 input only in a FAST/TURBO gate arm or for a
// binding with a gate v2 pass for this arithmetic identity.
inline constexpr std::string_view kQ8A8DecodeIdentity = "q8_0-a8g32-f32-butterfly-v1";
struct Q8A8DecodeProjection {
    DenseWeight weight;
    float* output;
};

// Enqueue the BF16 norm once, storing FP32 and the A8 side image, then all
// projections read that side image. Weights, output rows and writable scratch
// have disjoint storage. The input may be the normalized FP32 buffer.
cudaError_t enqueue_rms_bf16_q8_a8_decode(const float* input, const std::uint16_t* gain, float* normalized,
                                          float epsilon, const core::rows::A8WriteView& activation,
                                          std::span<const Q8A8DecodeProjection> projections,
                                          weight::Exactness admission, cudaStream_t stream);

// Up to 4 weights with the same x, format and in grouped by arithmetic route (ys[j] gets weights[j]'s output); bitwise equal to separate
// dense_rows calls (the per-output-row order does not depend on the launch composition). No residual.
cudaError_t dense_rows_multi(const DenseWeight* ws, float* const* ys, int n, const float* x, std::uint32_t rows,
                             const float* residual, cudaStream_t stream, DenseArith arithmetic = dense_arith());

// y[r][o] = silu(gate_dot) * up_dot with silu(g) = g / (1 + expf(-g)); bitwise equal to two dense_rows calls followed by the
// same epilogue. gate and up must share format/in/out.
cudaError_t dense_gate_up_silu_rows(const DenseWeight& gate, const DenseWeight& up, const float* x, float* y,
                                    std::uint32_t rows, cudaStream_t stream, DenseArith arithmetic = dense_arith());

// out[r][i] = dequant(row ids[r]) of a [vocab][in] table (embedding gather), FP32.
cudaError_t embedding_rows(const DenseWeight& table, const std::uint32_t* ids, float* out, std::uint32_t rows,
                           cudaStream_t stream);

// out[r] = first maximum of the finite logits of row r (lowest index wins ties; 0xffffffff when the row has no finite
// logit): the shared head pick (strix/head_argmax.hpp). workspace: kArgmaxWorkspaceBytes of device memory, sized for the
// runner-up trait (argmax2_rows, Pick2 partials) so one workspace serves both.
constexpr std::size_t kArgmaxWorkspaceBytes = strix::head_argmax::workspace2_bytes(kMaxShortRows);
cudaError_t argmax_rows(const float* logits, std::uint32_t vocab, std::uint32_t rows, std::uint32_t* out, void* workspace,
                        cudaStream_t stream);
// Runner-up trait of the same shared head pick (Pick2): out[r] = the argmax_rows id (same comparisons in the same order),
// out2[r] = the second finite logit in that order (value desc, index asc; 0xFFFFFFFF if none). Token-tree siblings
// (strix/spec/block_drafter.hpp). gap (optional): gap[r] = value(out[r]) - value(out2[r]) (for logits: log p1 / p2, the
// sibling selector's margin), NaN when there is no runner-up.
cudaError_t argmax2_rows(const float* logits, std::uint32_t vocab, std::uint32_t rows, std::uint32_t* out, std::uint32_t* out2,
                         void* workspace, cudaStream_t stream, float* gap = nullptr);

}  // namespace strix::cuda_core
