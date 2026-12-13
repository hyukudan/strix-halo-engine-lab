// qwen-gdn-fp16-chunk: C32 (revisions 2/3) and C64 (revision 4) gated delta rule in WY form on FP16 WMMA operands with
// FP32 accumulation, for the GDN prefill on gfx1151. Bit-changing (FAST) identity; the production token recurrence is
// untouched. The route starts from the raw input-projection rows (conv fused) and ends at the gated-norm output.
//
// Interface: rows.qkv holds per row the raw projection values of q (key_heads x 128) | k (key_heads x 128) |
// v (value_heads x 128) in FP32; conv_state the BF16 conv history (4 per channel, entries 1..3 = rows -3..-1);
// rows.beta / rows.gate one value per (row, value head) after the production gates kernel (beta = sigmoid, gate =
// log-decay); value head h reads key head h % key_heads; the FP32 state stays in its GdnRecurrentStorage layout.
// The includer provides GdnRecurrentStorage, GdnPrefillRows, gwin (ops/recur/gated_delta_window.hpp), SmallWeightKind, load_small,
// float_to_bf16, bf16_to_float, round_bf16, kGdnRowSpanKernel and <hip/hip_runtime.h>,
// <cstdint>, <mutex>, <stdexcept>, <vector>.
//
// Contract (per value head h, key head kh = h % key_heads, chunks of C rows from the call start, m valid rows;
// padded rows have q = k = v = 0, beta = 0, g = 0):
//   q, k, v  production conv values: sum = 0, sum += x_j * w_j (j = 0..3, x = BF16 of the input or the history),
//            SiLU sum / (1 + expf(-sum)), round_bf16. q, k L2-normed with the production tree (gwin::key_sum,
//            rsqrtf(sum + eps)), q *= rsqrtf(128). Q16 = fp16(q), K16 = fp16(k); v stays exact (BF16 value).
//   g_r      gate_r, values below -110 raised to -110 (NaN kept). G = inclusive prefix over the chunk (shuffle-up
//            ladder 1, 2, 4, 8, 16). e_r = expf(G_r), f_r = expf(G_{m-1} - G_r), eL = e_{m-1}; padded rows
//            carry G_{m-1}. C64 joins two wave32 prefixes with the first half total.
//   KK = W(K16, K16^T), QK = W(Q16, K16^T): native v_wmma_f32_16x16x16_f16 chains, K16 panels ascending.
//   D_rs = expf(G_r - G_s) (s <= r).  A_rs = (beta_r * KK_rs) * D_rs (s < r, else 0, FP32).
//   P16_rs = fp16(QK_rs * D_rs) (s <= r, else 0).
//   T = (I + A)^-1, FP32 forward substitution by pivots p = 0..C-2 ascending: x_i = fmaf(-A_ip, x_p, x_i).
//   T'16_rs = fp16(T_rs * beta_s).
//   Per chunk, FP32 state S[v][k] (kept as S^T tiles in accumulators):
//     X16 = fp16(S); KS = W(K16, X16^T), QS = W(Q16, X16^T) (8 panels)
//     Y16 = fp16(fmaf(-e_r, KS_rv, v_rv)); U = W(T'16, Y16) (lower panels); U16 = fp16(U); U2_16 = fp16(U * f_r)
//     S^T <- W(K16^T, U2_16, seed eL * S^T)                                (C/16 panels, state stays FP32)
//     O = W(P16, U16, seed QS * e_r)                                       (lower panels; rows < m are output)
//   Output: the epilogue receives O FP32 per (row, head) in the gated-norm lane layout (channel p * 32 + lane).
// Every call finishes its partial chunk; aligned (multiple of C) call splits are bitwise invariant; results are
// run-to-run deterministic (fixed reduction orders, no atomics on values).
// Rev 3 keeps C32 and scan unchanged: prep walks 16-row conv segments and uses exp(G_r)*exp(-G_s) for bounded
// prefixes [-60,0] (diagonal 1); other intervals keep exp(G_r-G_s). Rev 4 uses the unfactored expression and C64.
namespace gdn_fp16_chunk {
namespace projection_tile = strix::ops::recur::gdn_projection_tile;
namespace chunk_plan = strix::ops::recur::gdn_chunk;
constexpr unsigned kC = 32U, kWideC = 64U, kD = 128U, kSQ = 136U, kMaxGroup = 4U;
static_assert(projection_tile::rows % kWideC == 0U && projection_tile::tail == kGdnRowSpanKernel);
// High bit of the prep schedule's row count selects the projection epilogue input.
constexpr unsigned kProjectedConv = 32U;
constexpr float kGateFloor = -110.0F;
inline unsigned revision() {
    if (const auto* policy = strix::RequestPrefillScope::get()) return strix::gdn_chunk_revision(policy->option_mask);
    static const unsigned startup = strix::gdn_chunk_revision(strix::prefill_options_active());
    return startup;
}
inline unsigned chunk_rows() { return revision() == 4U ? kWideC : kC; }
inline const char* identity() {
    if (revision() == 4U) return "qwen-gdn-fp16-chunk rev 4 (C64)";
    return revision() == 3U ? "qwen-gdn-fp16-chunk rev 3" : "qwen-gdn-fp16-chunk rev 2";
}
inline bool scan_history_requested() {
    static const bool on = strix::envcfg::flag("STRIX_PREFILL_GDN_SCAN_HISTORY", false, strix::EnvFlagMatch::exact);
    return on;
}
inline bool projection_conv_requested() {
    static const bool on = [] {
        std::optional<bool> projection;
        if (const char* value = strix::envcfg::text("STRIX_QPF2K_GDN_PROJECTION_CONV"); value && *value)
            projection = strix::envcfg::parse_flag(value, false);
        return projection_tile::projection_requested(projection, scan_history_requested());
    }();
    return on;
}
typedef _Float16 h16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ f32x8 wmma(h16x16 a, h16x16 b, f32x8 c) {
    return STRIX_HIP_WMMA_F16(a, b, c);
}
// 16 consecutive FP16 values (A row / B column fragment of the native layout).
__device__ __forceinline__ h16x16 frag(const _Float16* p) {
    const auto* v = reinterpret_cast<const u32x4*>(p);
    struct Raw { u32x4 a, b; } raw{v[0], v[1]};
    h16x16 f;
    __builtin_memcpy(&f, &raw, sizeof(f));
    return f;
}
// Accumulator tile (lane: column lane % 16, rows 2e + lane / 16) -> RNE FP16 B fragment (lane: column lane % 16,
// rows 0..15): lanes l and l ^ 16 exchange their packed pairs with one permlanex16 per pair.
__device__ __forceinline__ h16x16 acc_frag(const f32x8& acc) {
    const bool hi = (threadIdx.x & 16U) != 0U;
    const unsigned s0 = hi ? 0x01000504U : 0x05040100U, s1 = hi ? 0x03020706U : 0x07060302U;
    unsigned w[8];
#pragma unroll
    for (unsigned e = 0; e < 8U; e += 2U) {
        const _Float16 pair[2] = {static_cast<_Float16>(acc[e]), static_cast<_Float16>(acc[e + 1U])};
        unsigned a;
        __builtin_memcpy(&a, pair, 4);
        const unsigned b = STRIX_HIP_EXCHANGE16(a, a, true, false);
        w[e] = __builtin_amdgcn_perm(b, a, s0);
        w[e + 1U] = __builtin_amdgcn_perm(b, a, s1);
    }
    h16x16 f;
    __builtin_memcpy(&f, w, sizeof(f));
    return f;
}
__device__ __forceinline__ float floor_gate(float g) { return g < kGateFloor ? kGateFloor : g; }
__device__ __forceinline__ float silu_bf16(float sum) { return round_bf16(sum / (1.0F + expf(-sum))); }
__device__ __forceinline__ float conv_channel(float x0, float x1, float x2, float x3, const float (&w)[kGdnRowSpanKernel]) {
    float sum = 0.0F;
    sum += x0 * w[0];
    sum += x1 * w[1];
    sum += x2 * w[2];
    sum += x3 * w[3];
    return silu_bf16(sum);
}
__device__ __forceinline__ void normalize_qk(float (&v)[4], float epsilon, bool is_q) {
    float sq[4];
#pragma unroll
    for (unsigned p = 0; p < 4U; ++p) sq[p] = v[p] * v[p];
    const float inv = rsqrtf(gwin::key_sum(sq) + epsilon);
    const float q_scale = rsqrtf(static_cast<float>(kD));
#pragma unroll
    for (unsigned p = 0; p < 4U; ++p) v[p] = is_q ? v[p] * inv * q_scale : v[p] * inv;
}

// Scratch: Q16 / K16 rows [key_heads][rows_p][128]; T'16 and P16 [value_heads][chunks][2][matrix_elements];
// (e, f) [value_heads][chunks][C]; v (BF16 bits, exact) [value_heads][rows_p][128].
struct Scratch {
    _Float16* q16 = nullptr;
    _Float16* k16 = nullptr;
    _Float16* tp16 = nullptr;
    float2* ef = nullptr;
    std::uint16_t* v16 = nullptr;
    unsigned chunk_rows = kC;
};
inline std::uint64_t matrix_elements(unsigned rows) {
    return rows == kWideC ? chunk_plan::Geometry<kWideC>::matrix_elements : chunk_plan::Geometry<kC>::matrix_elements;
}
inline std::uint64_t scratch_bytes(std::uint32_t count, std::uint32_t key_heads, std::uint32_t value_heads, unsigned rows = kC) {
    const auto rows_p = chunk_plan::padded_rows(count, rows);
    return 2U * (2U * key_heads * rows_p * kD + value_heads * (rows_p / rows) * 2U * matrix_elements(rows)) +
        8U * value_heads * rows_p + 2U * value_heads * rows_p * kD;
}
inline Scratch scratch_view(void* base, std::uint32_t count, std::uint32_t key_heads, std::uint32_t value_heads, unsigned rows = kC) {
    const auto rows_p = chunk_plan::padded_rows(count, rows);
    Scratch s;
    s.chunk_rows = rows;
    s.q16 = static_cast<_Float16*>(base);
    s.k16 = s.q16 + key_heads * rows_p * kD;
    s.tp16 = s.k16 + key_heads * rows_p * kD;
    s.ef = reinterpret_cast<float2*>(s.tp16 + value_heads * (rows_p / rows) * 2U * matrix_elements(rows));
    s.v16 = reinterpret_cast<std::uint16_t*>(s.ef + value_heads * rows_p);
    return s;
}
// Grow-only per (device, stream, slot). Growth drains the stream before releasing the smaller block (its earlier
// launches are its only users), so steady-state calls never allocate.
inline void* persistent_scratch(hipStream_t stream, std::uint64_t bytes, unsigned slot = 0U) {
    struct Entry { int device; hipStream_t stream; unsigned slot; void* block; std::uint64_t bytes; };
    static std::mutex mutex;
    static std::vector<Entry> entries;
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) throw std::runtime_error("GDN fp16 chunk scratch: no device");
    const std::lock_guard<std::mutex> lock(mutex);
    Entry* entry = nullptr;
    for (auto& candidate : entries)
        if (candidate.device == device && candidate.stream == stream && candidate.slot == slot) entry = &candidate;
    if (entry && entry->bytes >= bytes) return entry->block;
    if (entry && entry->block) {
        if (hipStreamSynchronize(stream) != hipSuccess || hipFree(entry->block) != hipSuccess)
            throw std::runtime_error("GDN fp16 chunk scratch: release on growth failed");
        entry->block = nullptr;
        entry->bytes = 0;
    }
    void* block = nullptr;
    if (hipMalloc(&block, bytes) != hipSuccess) {
        (void)hipGetLastError();
        throw std::runtime_error("GDN fp16 chunk scratch: allocation failed");
    }
    if (!entry) {
        entries.push_back(Entry{device, stream, slot, nullptr, 0});
        entry = &entries.back();
    }
    entry->block = block;
    entry->bytes = bytes;
    return block;
}

// The conv inputs: BF16 history, depthwise weights (4 taps per channel) and, when the projection wrote them, the raw
// projection rows as BF16 (x16: per row q | k | v, then z at z_offset). The projection rounds every output to BF16, so
// x16 holds the same values as the FP32 rows (rows.qkv / rows.z); B16 kernels read it instead.
struct Conv {
    const std::uint16_t* history;
    const void* weights;
    SmallWeightKind kind;
    const std::uint16_t* x16 = nullptr;
    std::uint64_t x16_stride = 0, z_offset = 0;
};
template <bool B16, bool Projected = false>
__device__ __forceinline__ float in_qkv(const GdnPrefillRows& rows, const Conv& conv, std::uint32_t row, std::uint64_t ch,
    std::uint32_t count) {
    if constexpr (Projected) return bf16_to_float(conv.x16[projection_tile::edge_index(count, row) * conv.x16_stride + ch]);
    else if constexpr (B16) return bf16_to_float(conv.x16[row * conv.x16_stride + ch]);
    else return bf16_to_float(float_to_bf16(rows.qkv[row * rows.stride + ch]));
}
template <bool B16>
__device__ __forceinline__ float in_z(const GdnPrefillRows& rows, const Conv& conv, std::uint64_t row, std::uint64_t ch) {
    if constexpr (B16) return bf16_to_float(conv.x16[row * conv.x16_stride + conv.z_offset + ch]);
    else return rows.z[row * rows.stride + ch];
}
#include "core/gdn_chunk_prep.hpp"

// Projection tile epilogue (STRIX_QPF2K_GDN_PROJECTION_CONV): `image` is the LDS image of BF16 projection values of call
// rows [first, first + Rows) and channels [col0, col0 + Cols) (one q, k or v head; Rows / 128 projection tiles), rows
// past `count` unused, convolved by the Threads / 32 waves wave 0 .. (wave: wave-uniform, lane: the Wave32 lane; passed
// in so a caller can recompute them after its K loop). Each projection tile is convolved by its own waves
// (projection_tile::block_wave): its edge rows (projection_tile::edge_row) to `edges` (row pitch edge_stride channels)
// and the convolved rows projection_tile::wave_rows of each wave, with preparation's statements (conv_channel,
// normalize_qk, Q16 / K16 / BF16 V), to the scratch rows preparation would store. The tile's first carry rows are left
// to preparation.
template <unsigned Cols, unsigned Threads, unsigned Rows = projection_tile::rows>
__device__ __forceinline__ void projection_conv_tile(const std::uint16_t* image, unsigned first, unsigned col0, unsigned count,
    const Scratch& scratch, std::uint16_t* edges, std::uint64_t edge_stride, const void* weights, SmallWeightKind kind,
    std::uint32_t key_heads, float epsilon, unsigned wave, unsigned lane) {
    static_assert(Cols == kD && Threads % 32U == 0U &&
        projection_tile::block_fits(Rows, Cols, Cols, Threads / 32U, 2U * Rows * Cols));
    const auto own = projection_tile::block_wave(Rows, Threads / 32U, wave);
    first += own.tile * projection_tile::rows;
    if (first >= count) return;  // a block's projection tile past the call's rows
    image += own.tile * projection_tile::rows * Cols;
    const unsigned tile_rows = projection_tile::size(count, first);
    for (unsigned i = own.wave * 32U + lane; i < projection_tile::slots * Cols; i += own.waves * 32U) {
        const unsigned row = projection_tile::edge_row(tile_rows, i / Cols), col = i % Cols;
        if (row < tile_rows)
            edges[projection_tile::edge_index(count, first + row) * edge_stride + col0 + col] = image[row * Cols + col];
    }

    const auto span = projection_tile::wave_rows(tile_rows, own.wave, own.waves);
    if (span.begin >= span.end) return;
    const unsigned head = col0 / kD;
    const bool is_q = head < key_heads, is_v = head >= 2U * key_heads;
    const unsigned head_index = is_q ? head : is_v ? head - 2U * key_heads : head - key_heads;
    const auto rows_p = chunk_plan::padded_rows(count, scratch.chunk_rows);
    const auto row_base = (head_index * rows_p + first) * kD;
    float w4[4][kGdnRowSpanKernel], x[3][4];
#pragma unroll
    for (unsigned p = 0; p < 4U; ++p) {
        const unsigned col = p * 32U + lane;
#pragma unroll
        for (unsigned j = 0; j < kGdnRowSpanKernel; ++j)
            w4[p][j] = load_small(weights, kind, static_cast<std::uint64_t>(col0 + col) * kGdnRowSpanKernel + j);
#pragma unroll
        for (unsigned j = 0; j < projection_tile::carry; ++j)
            x[j][p] = bf16_to_float(image[(span.begin - projection_tile::carry + j) * Cols + col]);
    }
    for (unsigned row = span.begin; row < span.end; ++row) {
        float v[4];
#pragma unroll
        for (unsigned p = 0; p < 4U; ++p) {
            const float now = bf16_to_float(image[row * Cols + p * 32U + lane]);
            v[p] = conv_channel(x[0][p], x[1][p], x[2][p], now, w4[p]);
            x[0][p] = x[1][p]; x[1][p] = x[2][p]; x[2][p] = now;
        }
        if (!is_v) normalize_qk(v, epsilon, is_q);
        const auto o = row_base + row * kD + lane;
#pragma unroll
        for (unsigned p = 0; p < 4U; ++p) {
            if (is_v) scratch.v16[o + p * 32U] = float_to_bf16(v[p]);
            else (is_q ? scratch.q16 : scratch.k16)[o + p * 32U] = static_cast<_Float16>(v[p]);
        }
    }
}

// Core epilogues. RawCore (kRows = false) stores the raw FP32 core rows. A row epilogue (kRows = true) gets each valid
// row's 128 values of the head in the gated-norm lane layout (channel p * 32 + lane) with that row's z and its own
// per-lane constants (weights(w) once per CTA): epilogue(row, value_head, value, z, w).
struct RawCore {
    static constexpr bool kRows = false;
    __device__ void weights(unsigned, float (&)[4]) const {}
    __device__ void operator()(std::uint64_t, unsigned, const float (&)[4], const float (&)[4], const float (&)[4]) const {}
};
// RawCore over a chunk span of the call: the launch runs chunks [chunk_first, chunk_first + chunk_count) only and stores
// their raw rows densely (call row r at raw + (r - chunk_first * C) * raw_stride). Every span launch loads the state and
// stores it on a chunk boundary, i.e. the spans are an aligned split of the call (bitwise invariant, contract above; a
// 16-bit state is already rounded at every chunk boundary and its store round trip is idempotent).
struct RawCoreSpan {
    static constexpr bool kRows = false;
    float* raw;
    std::uint64_t raw_stride;
    std::uint32_t chunk_first, chunk_count;
    __device__ void weights(unsigned, float (&)[4]) const {}
    __device__ void operator()(std::uint64_t, unsigned, const float (&)[4], const float (&)[4], const float (&)[4]) const {}
};

// Pack the last four projection rows into the history for one channel.
template <bool B16, bool Projected = false>
__device__ __forceinline__ void commit_conv_history_channel(GdnPrefillRows rows, std::uint32_t count, Conv conv,
    std::uint16_t* conv_state, std::uint64_t channel) {
    std::uint16_t* history = conv_state + channel * kGdnRowSpanKernel;
    const std::uint16_t old[3] = {history[1], history[2], history[3]};
    std::uint16_t next[kGdnRowSpanKernel];
#pragma unroll
    for (unsigned i = 0; i < kGdnRowSpanKernel; ++i) {
        const auto row = static_cast<std::int64_t>(count) - static_cast<std::int64_t>(kGdnRowSpanKernel) + i;
        next[i] = row >= 0 ? float_to_bf16(in_qkv<B16, Projected>(rows, conv, static_cast<std::uint32_t>(row), channel, count))
                           : old[static_cast<unsigned>(row + 3)];
    }
#pragma unroll
    for (unsigned i = 0; i < kGdnRowSpanKernel; ++i) history[i] = next[i];
}

template <class Epilogue>
struct ProjectedHistoryEpilogue : Epilogue {
    Conv input;
    std::uint16_t* output;

    __device__ void commit_history(GdnPrefillRows rows, std::uint32_t count, unsigned head, unsigned key_heads,
        unsigned thread) const {
        static_assert(2U * kD == 256U);
        // All old-history readers ran in prep. Every CTA publishes its V channels.
        // The first key_heads CTAs also publish Q and K, with disjoint channel ownership.
        if (thread < kD) {
            const auto v = (std::uint64_t{2U} * key_heads + head) * kD + thread;
            commit_conv_history_channel<true, true>(rows, count, input, output, v);
            if (head < key_heads)
                commit_conv_history_channel<true, true>(rows, count, input, output, std::uint64_t{head} * kD + thread);
        } else if (head < key_heads) {
            const auto k = (std::uint64_t{key_heads} + head) * kD + (thread - kD);
            commit_conv_history_channel<true, true>(rows, count, input, output, k);
        }
    }
};

// Row epilogues opt into scalar wave rows with `static constexpr bool kWaveRows = true` (they then form their output
// pointers with strix::core::wave_row); without it rows stay per-lane.
template <class E> inline constexpr bool kEpilogueWaveRows = false;
template <class E> requires requires { E::kWaveRows; } inline constexpr bool kEpilogueWaveRows<E> = E::kWaveRows;

#include "core/gdn_chunk_scan.hpp"

// The new conv history: the BF16 inputs of rows count - 4 .. count - 1 (the old history below row 0); launched after
// both readers of the old history.
template <bool B16, bool Projected = false>
__device__ __forceinline__ void conv_history_body(GdnPrefillRows rows, std::uint32_t count, Conv conv, std::uint16_t* conv_state) {
    const unsigned channel = blockIdx.x * kD + threadIdx.x;
    commit_conv_history_channel<B16, Projected>(rows, count, conv, conv_state, channel);
}
template <bool B16>
__global__ __launch_bounds__(128) void conv_history_kernel(GdnPrefillRows rows, std::uint32_t count, Conv conv, std::uint16_t* conv_state) {
    conv_history_body<B16>(rows, count, conv, conv_state);
}
__global__ __launch_bounds__(128) void projected_conv_history_kernel(GdnPrefillRows rows, std::uint32_t count, Conv conv, std::uint16_t* conv_state) {
    conv_history_body<true, true>(rows, count, conv, conv_state);
}
} // namespace gdn_fp16_chunk

// Stages (the fixture times them separately) and the full route. Requirements: head_dim 128, value_heads a multiple
// of key_heads with value_heads / key_heads <= 4, rows.stride % 4 == 0, rows.qkv 16-byte aligned. conv.x16 (optional)
// selects the BF16 projection rows.
inline void enqueue_gdn_fp16_chunk_prep(const gdn_fp16_chunk::Scratch& scratch, GdnPrefillRows rows, std::uint32_t count,
    gdn_fp16_chunk::Conv conv, std::uint32_t key_heads, std::uint32_t value_heads, float epsilon, hipStream_t stream,
    bool projected = false) {
    const auto n = static_cast<std::uint32_t>(gdn_fp16_chunk::chunk_plan::padded_rows(count, scratch.chunk_rows) / scratch.chunk_rows);
    const auto launch = [&]<bool B16, unsigned Input = 0U>() {
        if (scratch.chunk_rows == gdn_fp16_chunk::kWideC)
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_fp16_chunk::prep_kernel<B16, 16U | Input, false, gdn_fp16_chunk::kWideC>),
                dim3(key_heads, n), dim3(256), 0, stream, rows, count, conv, key_heads, value_heads, epsilon, scratch);
        else if (gdn_fp16_chunk::revision() == 3U)
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_fp16_chunk::prep_kernel<B16, 16U | Input, true>), dim3(key_heads, n), dim3(256), 0,
                stream, rows, count, conv, key_heads, value_heads, epsilon, scratch);
        else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_fp16_chunk::prep_kernel<B16, 8U | Input>), dim3(key_heads, n), dim3(256), 0,
            stream, rows, count, conv, key_heads, value_heads, epsilon, scratch);
    };
    if (projected) launch.template operator()<true, gdn_fp16_chunk::kProjectedConv>();
    else if (conv.x16) launch.template operator()<true>();
    else launch.template operator()<false>();
}
template <GdnRecurrentStorage Storage, class Epilogue = gdn_fp16_chunk::RawCore,
    strix::RecurrentStateType State = strix::RecurrentStateType::f32>
void enqueue_gdn_fp16_chunk_scan(const gdn_fp16_chunk::Scratch& scratch, GdnPrefillRows rows, std::uint32_t count, void* state,
    gdn_fp16_chunk::Conv conv, std::uint32_t key_heads, std::uint32_t value_heads, hipStream_t stream, Epilogue epilogue = {}) {
    auto* matrix = static_cast<typename strix::attn_core::rstate::Codec<State>::Elem*>(state);
    const auto launch = [&]<unsigned C>() {
        if (conv.x16) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_fp16_chunk::scan_kernel<Storage, true, Epilogue, State, C>),
            dim3(value_heads), dim3(256), 0, stream, rows, count, matrix, key_heads, conv, scratch, epilogue);
        else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gdn_fp16_chunk::scan_kernel<Storage, false, Epilogue, State, C>),
            dim3(value_heads), dim3(256), 0, stream, rows, count, matrix, key_heads, conv, scratch, epilogue);
    };
    if (scratch.chunk_rows == gdn_fp16_chunk::kWideC) launch.template operator()<gdn_fp16_chunk::kWideC>();
    else launch.template operator()<gdn_fp16_chunk::kC>();
}
inline bool gdn_fp16_chunk_supported(std::uint32_t head_dim, std::uint32_t key_heads, std::uint32_t value_heads,
    const GdnPrefillRows& rows) {
    return head_dim == gdn_fp16_chunk::kD && key_heads && value_heads % key_heads == 0U &&
        value_heads / key_heads <= gdn_fp16_chunk::kMaxGroup && rows.stride % 4U == 0U &&
        reinterpret_cast<std::uintptr_t>(rows.qkv) % 16U == 0U;
}
// BF16 projection rows for the route (grow-only per (device, stream)): `rows` x `width` elements.
inline std::uint16_t* gdn_fp16_chunk_input16(hipStream_t stream, std::uint32_t rows, std::uint64_t width) {
    return static_cast<std::uint16_t*>(gdn_fp16_chunk::persistent_scratch(stream, 2U * rows * width, 1U));
}
namespace gdn_fp16_chunk {
// Operands of one call of the route: the per-stream scratch and the conv inputs of the scan and of preparation
// (preparation reads the projection's tile edges when the projection ran the convolution).
struct RouteInputs {
    Scratch scratch;
    Conv conv, prep_conv;
};
inline RouteInputs route_inputs(std::uint32_t count, std::uint16_t* conv_state, const void* conv_weights, SmallWeightKind conv_kind,
    std::uint32_t key_heads, std::uint32_t value_heads, hipStream_t stream, const std::uint16_t* x16, std::uint64_t x16_stride,
    std::uint64_t z_offset, const std::uint16_t* projection_edges) {
    const unsigned geometry = chunk_rows();
    void* base = persistent_scratch(stream, scratch_bytes(count, key_heads, value_heads, geometry));
    const Conv conv{conv_state, conv_weights, conv_kind, x16, x16_stride, z_offset};
    const auto edge_width = (2U * key_heads + value_heads) * kD;
    return {scratch_view(base, count, key_heads, value_heads, geometry), conv,
        projection_edges ? Conv{conv_state, conv_weights, conv_kind, projection_edges, edge_width} : conv};
}
// The new conv history, after both readers of the old one (preparation and the scan).
inline void enqueue_conv_history(GdnPrefillRows rows, std::uint32_t count, const RouteInputs& in, std::uint16_t* conv_state,
    std::uint32_t key_heads, std::uint32_t value_heads, hipStream_t stream, bool projected) {
    if (projected) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, projected_conv_history_kernel, dim3(2U * key_heads + value_heads), dim3(128), 0, stream,
        rows, count, in.prep_conv, conv_state);
    else if (in.conv.x16) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(conv_history_kernel<true>), dim3(2U * key_heads + value_heads), dim3(128), 0, stream,
        rows, count, in.conv, conv_state);
    else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(conv_history_kernel<false>), dim3(2U * key_heads + value_heads), dim3(128), 0, stream,
        rows, count, in.conv, conv_state);
}
} // namespace gdn_fp16_chunk
template <GdnRecurrentStorage Storage, class Epilogue = gdn_fp16_chunk::RawCore,
    strix::RecurrentStateType State = strix::RecurrentStateType::f32>
void launch_gdn_fp16_chunk_conv_fast(GdnPrefillRows rows, std::uint32_t count, void* state, std::uint16_t* conv_state,
    const void* conv_weights, SmallWeightKind conv_kind, std::uint32_t key_heads, std::uint32_t value_heads, float epsilon,
    hipStream_t stream, Epilogue epilogue = {}, const std::uint16_t* x16 = nullptr, std::uint64_t x16_stride = 0,
    std::uint64_t z_offset = 0, const std::uint16_t* projection_edges = nullptr) {
    if (!count) return;
    if (!gdn_fp16_chunk_supported(gdn_fp16_chunk::kD, key_heads, value_heads, rows))
        throw std::runtime_error("GDN fp16 chunk: unsupported geometry or alignment");
    using namespace gdn_fp16_chunk;
    const auto in = route_inputs(count, conv_state, conv_weights, conv_kind, key_heads, value_heads, stream, x16, x16_stride, z_offset,
        projection_edges);
    enqueue_gdn_fp16_chunk_prep(in.scratch, rows, count, in.prep_conv, key_heads, value_heads, epsilon, stream, projection_edges != nullptr);
    if (projection_edges && x16 && scan_history_requested()) {
        enqueue_gdn_fp16_chunk_scan<Storage, ProjectedHistoryEpilogue<Epilogue>, State>(in.scratch, rows, count, state, in.conv, key_heads, value_heads, stream,
            ProjectedHistoryEpilogue<Epilogue>{epilogue, in.prep_conv, conv_state});
        if (hipGetLastError() != hipSuccess) throw std::runtime_error("GDN fp16 chunk: scan with history launch failed");
        return;
    }
    enqueue_gdn_fp16_chunk_scan<Storage, Epilogue, State>(in.scratch, rows, count, state, in.conv, key_heads, value_heads, stream, epilogue);
    enqueue_conv_history(rows, count, in, conv_state, key_heads, value_heads, stream, projection_edges != nullptr);
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("GDN fp16 chunk: launch failed");
}
// The route with the scan split into chunk spans (the output-norm prologue, ops/recur/gated_delta_out_prologue.hpp):
// preparation once, then per span the RawCoreSpan scan into `raw` (span_rows x raw_stride floats, overwritten by every
// span) followed by after_span(first_row, rows), the caller's reader of those raw rows on `stream`, then the conv
// history. span_rows is a positive multiple of the chunk. Same values as one launch_gdn_fp16_chunk_conv_fast<RawCore>.
template <GdnRecurrentStorage Storage, strix::RecurrentStateType State, class AfterSpan>
void launch_gdn_fp16_chunk_conv_spans(GdnPrefillRows rows, std::uint32_t count, void* state, std::uint16_t* conv_state,
    const void* conv_weights, SmallWeightKind conv_kind, std::uint32_t key_heads, std::uint32_t value_heads, float epsilon,
    hipStream_t stream, const std::uint16_t* x16, std::uint64_t x16_stride, std::uint64_t z_offset,
    const std::uint16_t* projection_edges, float* raw, std::uint64_t raw_stride, std::uint32_t span_rows, AfterSpan&& after_span) {
    if (!count) return;
    using namespace gdn_fp16_chunk;
    if (!gdn_fp16_chunk_supported(kD, key_heads, value_heads, rows))
        throw std::runtime_error("GDN fp16 chunk: unsupported geometry or alignment");
    const std::uint32_t chunk = chunk_rows();
    if (!raw || !span_rows || span_rows % chunk != 0U || scan_history_requested())
        throw std::logic_error("GDN fp16 chunk spans: a span is whole chunks of the scan without its history epilogue");
    const auto in = route_inputs(count, conv_state, conv_weights, conv_kind, key_heads, value_heads, stream, x16, x16_stride, z_offset,
        projection_edges);
    enqueue_gdn_fp16_chunk_prep(in.scratch, rows, count, in.prep_conv, key_heads, value_heads, epsilon, stream, projection_edges != nullptr);
    for (std::uint32_t first = 0; first < count; first += span_rows) {
        const std::uint32_t span = std::min(span_rows, count - first);
        enqueue_gdn_fp16_chunk_scan<Storage, RawCoreSpan, State>(in.scratch, rows, count, state, in.conv, key_heads, value_heads, stream,
            RawCoreSpan{raw, raw_stride, first / chunk, span_rows / chunk});
        if (hipGetLastError() != hipSuccess) throw std::runtime_error("GDN fp16 chunk: span scan launch failed");
        after_span(first, span);
    }
    enqueue_conv_history(rows, count, in, conv_state, key_heads, value_heads, stream, projection_edges != nullptr);
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("GDN fp16 chunk: launch failed");
}
