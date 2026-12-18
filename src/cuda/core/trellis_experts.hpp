#pragma once
// CUDA shared trellis routed experts: K1 / K2 EXL3 trellis (mul1 codebook) gate / up / down of the routed entries of
// one MoE layer, with a per-(expert, matrix) K in {1, 2} read from a descriptor word (uniform K1, uniform K2 and
// mixed K2+K1 layers are one form). Backend body of the same EXL3 linear as the HIP split-trellis family
// (src/moe_core/split_trellis_kernels.hpp); the CUDA operation order below is its own numeric identity
// (kIdentity), reproduced bit for bit by the host emulation in trellis_experts_reference.hpp.
//
// Numeric contract (per routed entry: an activation row, an expert):
//   input   t[k] = RN16(H128(RN16(RN32(x[k] * suh[k]))))     H128: FP32 butterfly of 128 values, ascending strides
//                                                           1 .. 64, then RN32(v * 0x1.6a09e6p-4)
//   core    output n, split s (k tiles [s T / S, (s + 1) T / S)), lane class c = 0..3:
//             a_c = 0; for each k tile ascending, for k = 2c, 2c + 1, 2c + 8, 2c + 9 of the tile: a_c = fma(w(k, n), t[k], a_c)
//             (w and t are FP16 values: every product is exact in FP32, so fma = one rounded add)
//             p_s = (a_0 + a_1) + (a_2 + a_3)
//   finish  acc = (((0 + p_0) + p_1) + ...) + p_{S-1};  y = RN32(H128(acc) * svh)
//   gate/up act = swiglu_clamped(g, u, limit) (strix/moe/declared_exp.hpp); the down input is
//           t_down = RN16(H128(RN16(RN32(act * down_suh))))
//   down    raw[slot] = the down finish (unweighted; the engine's combine applies the router weights)
// Splits are the caller's (the shared vector policy: DS41 gate / up 16, down 4).
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::cuda::core::trellis_experts {

inline constexpr const char* kIdentity = "cuda-trellis-experts-k21-v1";
// Draft arithmetic identity. One ascending-K m16n8k16 FP32 accumulator
// chain replaces the split core above. Transform and finish order stay fixed.
inline constexpr const char* kMmaIdentity = "cuda-trellis-experts-k21-mma-v1";
// Draft per-group dispatch (Table::mma_min_rows): a union group of at least mma_min_rows entries runs the kMmaIdentity
// core, a smaller group the split core of kIdentity; transforms and finishes are those of the chosen core. The bits of
// an entry depend on its group's population, so the identity carries the threshold ("...-mixed-v1:<rows>"). A window
// whose groups all stay below the threshold (decode and verify windows of fewer rows) gives kIdentity's bits.
inline constexpr const char* kMixedIdentity = "cuda-trellis-experts-k21-mixed-v1";
inline constexpr unsigned kRowChunk = 8;        // entries of one expert sharing every decoded tile
inline constexpr unsigned kDescBitsShift = 56;  // descriptor word: byte offset | K << 56
inline constexpr std::uint64_t kDescOffsetMask = (std::uint64_t{1} << kDescBitsShift) - 1U;

// One layer's experts. Matrix m: 0 gate (H -> I), 1 up (H -> I), 2 down (I -> H). Expert e's matrix m tiles start at
// tiles[m] + (desc[e * 3 + m] & kDescOffsetMask) with K = desc >> 56; suh[m] + e * in_m and svh[m] + e * out_m are its
// FP16 sign / scale vectors.
struct Table {
    const std::uint64_t* desc = nullptr;
    const std::uint8_t* tiles[3] = {nullptr, nullptr, nullptr};
    const std::uint16_t* suh[3] = {nullptr, nullptr, nullptr};
    const std::uint16_t* svh[3] = {nullptr, nullptr, nullptr};
    std::uint32_t hidden = 0, inter = 0;          // multiples of 128; H / 16 and I / 16 divisible by the splits
    std::uint32_t gate_splits = 0, down_splits = 0;
    bool mma = false;  // requires both split counts to be one
    std::uint32_t mma_min_rows = 0;  // > 0 (needs !mma): per-group dispatch, kMixedIdentity; 0 = off
};

// Routed entries grouped by expert (the MoeRoutes form of the engine's routes): union slot j < counts[0] holds the
// entries begins[j] .. begins[j + 1] of expert experts[j]; entry i reads activation row rows[i] and writes raw slot
// slots[i] (= row * top_k + k), whose expert is ids[slots[i]]. max_union bounds counts[0] on the host.
struct Groups {
    const std::uint32_t* experts = nullptr;
    const std::uint32_t* begins = nullptr;
    const std::uint32_t* rows = nullptr;
    const std::uint32_t* slots = nullptr;
    const std::uint32_t* counts = nullptr;
    std::uint32_t max_union = 0;
};

// Single-pass ordered combine. order contains absolute raw slots in ascending
// expert order. The optional four-stream HC output can alias its residual.
struct Combine {
    const float *shared, *weights;
    const std::uint32_t *order, *low_counts;
    std::uint32_t top_k;
    float* out;
    const float *hc_residual, *hc_mixes;
    float *hc_out, *hc_pre_carry;
};

struct View {
    Table table;
    Groups groups;
    const float* x = nullptr;              // [rows][hidden] FP32 MoE input
    const std::uint32_t* ids = nullptr;    // [rows][top_k] expert ids (local to the table)
    std::uint32_t entries = 0;             // rows * top_k
    float limit = 10.0F;                   // swiglu limit
    float* raw = nullptr;                  // [entries][hidden], by slot
    void* workspace = nullptr;             // workspace_bytes(table, entries)
};

// Scratch of one launch: the gate / up inputs (FP16 [2][entries][H]), their split partials (FP32 [2][Sg][entries][I]),
// the down input (FP16 [entries][I]) and its split partials (FP32 [Sd][entries][H]); 256-byte aligned parts.
struct Scratch {
    std::uint16_t* gate_up_in = nullptr;
    float* gate_up_part = nullptr;
    std::uint16_t* down_in = nullptr;
    float* down_part = nullptr;
    std::uint32_t* inverse = nullptr;  // [slot] -> grouped entry
    // Mixed only. Each list has a count followed by grouped indices.
    std::uint32_t *split_groups = nullptr, *mma_groups = nullptr;
    std::uint8_t* use_mma = nullptr;  // [grouped entry]
};
[[nodiscard]] std::size_t workspace_bytes(const Table& t, std::uint32_t entries) noexcept;
[[nodiscard]] Scratch scratch_views(const Table& t, std::uint32_t entries, void* workspace) noexcept;

// Throws std::invalid_argument on a geometry the kernels do not cover.
void validate(const Table& t);
void enqueue(const View& v, cudaStream_t stream);
// Instead of enqueue: production through down partials, then the shared
// expert join on the caller's stream, then the fused finish (no raw slots).
void enqueue_partials(const View& v, cudaStream_t stream);
void enqueue_combine(const View& v, const Combine& c, cudaStream_t stream);

}  // namespace strix::cuda::core::trellis_experts
