#pragma once
// GLM-5.3-Flash engine (strix-glm5-rank), TP2 over the pair or one node (world = 1). Plan: design notes; arithmetic
// contract: design notes (approved arithmetic contract): Tier A ops bitwise to src/glm/host, EXL3 linears bitwise to strix_gemv.
//
// Rank r of 2 holds (tools/glm/split_plan.py): KDA heads 32r..32r+31 (q/k/v out-slices, conv/f_b/g_b/b/A_log/dt rows,
// o_proj in-slice), MLA heads 32r.. (q_b out-slice, kv_b rows, o_proj in-slice), I-half of every MLP (dense 6144,
// shared and all 288 experts 1024), vocab half of the head (77,440 ids); replicated: embedding, mHC, norms, q_a,
// kv_a, the indexer, f_a/g_a, the router, eh_proj. Per layer two reductions of FP32 partial rows (after o_proj, after
// the FFN), y = p0 + p1 in rank order on both ranks, so every replicated value is bit-identical on both ranks.
//
// PLUG-IN SEAMS (design notes): AttnPath, MoePath, Exchange, PrefillPath,
// and the speculative hooks on Engine (speculative decoding). Each seam has a default implementation (Tier A kernels + strix_gemv)
// that is the bitwise reference; an alternative must reproduce its outputs AND state bit for bit (arithmetic contract section 1)
// unless a declared arithmetic deviation is approved. Implementations are installed with Engine::set_*() before load() or between
// calls; the engine owns weights and state, seams own only their scratch.
#include "glm/spec/glm_spec_merge.hpp"
#include "strix/session/embed_splice.hpp"
#include "strix/model_data/glm_5_3_flash.hpp"
#include "strix/pair/producer_publish.hpp"
#include "strix/block_summary_state.hpp"
#include "strix/weight/resident_slices.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

namespace strix::dist {
class Communicator;
}
namespace strix::pair { struct TpBinding; }

namespace strix::serve {
class DecodeOverlap;
}

namespace strix::glm::engine {
namespace mem { struct LoadAdmission; }

// ---------------------------------------------------------------- weights handed to the seams (device memory)
// EXL3 linear in two forms: a prepared strix-trellis handle (for strix_gemv / strix_gemm, the Tier B reference) and
// the raw rank slice in the strix-trellis device layout (= file layout: trellis words, suh / svh FP16) for fused kernels.
struct Exl3Raw {
    const std::uint32_t* trellis = nullptr;
    const std::uint16_t* suh = nullptr;  // [input] FP16
    const std::uint16_t* svh = nullptr;  // [output] FP16
    std::uint32_t input = 0, output = 0, bits = 0;
    std::uint32_t codebook = 2;  // mul1; loader creates only mul1, also for prepared-only linears
};
struct Linear {
    void* prepared = nullptr;  // strix_weights (opaque here)
    Exl3Raw raw;               // filled when the loader keeps raw copies (STRIX_GLM_RAW_LINEARS / a seam asks for it)
    // STRIX_GLM_DECODE_SP4 (glm_sp4_attn.hpp): this rank's slice of the same matrix as Strix pack SP4 rows, read by the
    // decode rows of the fast attention seam beside the trellis image above; rows == 0: not bound (the trellis runs).
    strix::weight::ResidentMatrixView sp4{};
    [[nodiscard]] bool has_sp4() const noexcept { return sp4.rows != 0; }
};
struct Mlp {  // one expert / shared / dense MLP, rank slice: gate, up = output slices; down = input slice
    Linear gate, up, down;
};
struct KdaLayerWeights {
    Linear qkv[3];                      // q, k, v rank out-slices (heads 32r..), 4096 outputs each on TP2
    Linear o;                           // in-slice [4096 rank channels] -> 4096 partial
    const std::uint16_t* f_a = nullptr;  // F16 [128][4096] replicated
    const std::uint16_t* g_a = nullptr;  // F16 [128][4096] replicated
    const std::uint16_t* f_b = nullptr;  // F16 [rank channels][128]
    const std::uint16_t* g_b = nullptr;  // F16 [rank channels][128]
    const std::uint16_t* b = nullptr;    // F16 [rank heads][4096]
    const std::uint16_t* conv = nullptr; // BF16 [3 * rank channels][4] (q | k | v)
    const float* A_log = nullptr;        // [rank heads]
    const float* dt_bias = nullptr;      // [rank channels]
    const std::uint16_t* o_norm = nullptr;  // BF16 [128]
    std::uint32_t heads = 0;             // rank heads (32 on TP2, 64 on one node)
    // Optional R1b v5 copies; originals retained for identity switching / multi-row calls.
    const std::uint16_t* f_a_packed = nullptr;
    const std::uint16_t* g_a_packed = nullptr;
    const std::uint16_t* b_packed = nullptr;
};
struct DsaLayerWeights {
    Linear q_a, kv_a, q_b, o, wq_b;      // q_a, kv_a, wq_b replicated; q_b out-slice; o in-slice
    const std::uint16_t* q_a_norm = nullptr;   // BF16 [1536]
    const std::uint16_t* kv_a_norm = nullptr;  // BF16 [512]
    const std::uint16_t* kv_b = nullptr;       // F16 rank rows [heads * 512][512] (K rows h*512+d, V rows h*512+256+d)
    const std::uint16_t* wk = nullptr;         // F16 [128][4096]
    const std::uint16_t* gate = nullptr;       // F16 [128][4096] (index_kpool_compress_gate)
    const std::uint16_t* weights_proj = nullptr;  // F16 [32][4096]
    const std::uint16_t* k_norm_w = nullptr;   // F16 [128]
    const std::uint16_t* k_norm_b = nullptr;   // F16 [128]
    const float* ape = nullptr;                // [4][128]
    std::uint32_t heads = 0;                   // rank MLA heads
};
// STRIX_GLM_MODEL_FORMAT=fast_i4: one MoE layer's routed experts as the IU4 g64 pack (strix-trellis core/iu4.hpp
// layout, converted at load from the decoded EXL3 tiles or read from a matching STRIX_GLM_FAST_I4_PACK). The routed
// EXL3 trellis buffers are freed (experts[e].*.raw.trellis == nullptr); suh / svh stay. One device allocation (base).
// fast_i4 just-in-time conversion (layers without a resident pack): two reusable layer slots converted on a side
// stream from the resident EXL3 (strix-trellis convert_exl3_iu4) - the next JIT layer is converted while the current one
// computes. Engine-owned; the prefill path drives it (glm_pf_path.hip). order = the JIT layers in forward order.
struct MoeLayerWeights;
struct I4Routed {
    std::uint8_t* wq[3] = {};                  // m 0 gate, 1 up, 2 down: [288][K/16][N/16][16][8] nibbles
    std::uint16_t* ws[3] = {};                 // FP16 [288][N][K/64]
    const std::uint16_t* const* svh[3] = {};   // device [288] svh pointer tables (prefill fused output transform)
    void* base = nullptr;
    std::uint64_t bytes = 0;
    bool on() const { return wq[0] != nullptr; }
};
// The routed replacement (STRIX_HYBRID_ROT_LUT_ROUTED=rot-lut325, glm/load/glm_hybrid_rot_lut.hpp): this rank's routed
// experts of one layer as three contiguous rot-lut325 banks (strix/core/rot_lut325.hpp) in one device allocation,
// gate / up [288][inter][4096] and down [288][4096][inter]. The layer then has no EXL3 routed slice (its `experts`
// are empty) and runs on the rot-lut325 MoE seam.
struct RotLut325Routed {
    const std::uint8_t* gate = nullptr;
    const std::uint8_t* up = nullptr;
    const std::uint8_t* down = nullptr;
    std::uint32_t inter = 0;   // the rank slice of the expert width
    std::uint64_t bytes = 0;
    bool on() const { return gate != nullptr; }
};
struct MoeLayerWeights {
    const std::uint16_t* router = nullptr;  // F16 [288][4096] replicated
    const float* bias = nullptr;            // [288] e_score_correction_bias
    std::vector<Mlp> experts;               // 288 rank slices (I_local 1024)
    const Mlp* experts_d = nullptr;         // the same array in device memory (for one-launch kernels)
    Mlp shared;                             // rank slice
    const std::uint16_t* router_packed = nullptr;  // optional R1b v5 copy
    I4Routed i4;                                   // fast_i4 only (else empty)
    I4Routed prefill_i4;                           // prefill-only pilot; source EXL3 remains resident
    RotLut325Routed r325;                          // routed replacement only (else empty)
    std::uint32_t layer = ~0U;                     // layer index (the W4A4 policy's layer set)
};

// ---------------------------------------------------------------- per-slot state (device memory, owned by the engine)
struct KdaState {  // one KDA layer, all slots
    float* S = nullptr;     // [slots][rank heads][128][128] fp32
    float* conv = nullptr;  // [slots][3 * rank channels][3] fp32, oldest first
    // Speculative verify (Options::spec, design notes §1): the deferred-replay inputs of each slot's pending rows,
    // two disjoint sets (ping-pong) per slot: qkv [slots][2][8][3C] (raw pre-conv), scr [slots][2][8][H][4][128],
    // beta [slots][2][8][H]. Engine-owned; a verify reads set SpecRows::cur and writes set 1 - cur.
    float* rep_qkv = nullptr;
    float* rep_scr = nullptr;
    float* rep_beta = nullptr;
};
class KvShard;
struct DsaState {  // one DSA layer, all slots: capacity positions per slot (arithmetic contract 1.4)
    std::uint16_t* latent = nullptr;  // [slots][cap][512] bf16
    std::uint16_t* ikey = nullptr;    // [slots][cap][128] bf16
    std::uint16_t* igate = nullptr;   // [slots][cap][128] bf16
    float* pooled = nullptr;          // [slots][cap / 4][128] fp32
    std::uint64_t cap = 0;
    // KV sharding: cap remains global; allocation/slot stride is rounded half-capacity.
    // Null preserves the original layout and arithmetic.
    KvShard* shard = nullptr;
    unsigned shard_layer = 0;
    unsigned dump_rank = 0;  // diagnostic naming only, in both storage modes
    std::uint64_t dump_epoch = 0;
};

// One call row: a sequence slot, the token at `pos`, and its position. Rows of one slot in one call must have
// consecutive ascending positions (a verify window); rows of different slots are independent.
struct Row {
    std::uint32_t slot = 0, token = 0;
    std::uint64_t pos = 0;
};
// Runs a prepared EXL3 linear through the engine's strix-trellis context: out[rows][N] = in[rows][I] @ W
// (strix_gemv for rows <= 8, strix_gemm above) - the Tier B reference every fused kernel must reproduce bit for bit.
class LinearRunner {
public:
    virtual ~LinearRunner() = default;
    virtual void run(const Linear& l, const float* in, float* out, unsigned rows, hipStream_t s) const = 0;
    // Prefill identity glm-pf-wmma-v1 (design notes section 1.1, deviation D10): strix_gemm_pinned with
    // a caller-pinned K split, WMMA for every rows >= 1, so a row's bits do not depend on the rows of the call.
    virtual void run_pinned(const Linear& l, const float* in, float* out, unsigned rows, unsigned splits, hipStream_t s) const {
        (void)l, (void)in, (void)out, (void)rows, (void)splits, (void)s;
        throw std::logic_error("LinearRunner::run_pinned not available");
    }
    // Grow the shared matmul workspace to >= bytes now (so no call allocates later); default: no workspace to reserve.
    virtual void reserve(std::uint64_t workspace_bytes) const { (void)workspace_bytes; }
    virtual std::uint64_t workspace_generation() const noexcept { return 0U; }
};
// One slot's window inside a multi-slot verify call: rows row0 .. row0 + n - 1 of the call (consecutive positions).
struct SpecSeg {
    std::uint32_t slot = 0;
    unsigned n_rep = 0, cur = 0;      // as SpecRows, for this slot
    unsigned row0 = 0, n = 0;
    bool operator==(const SpecSeg&) const = default;
};
// Speculative verify call (design notes §1): the call's rows are R <= 8 consecutive positions of ONE slot, or with
// `seg` (Engine::verify_multi, nseg >= 2) the windows of several slots, sorted by slot; slot / n_rep / cur then
// describe seg[0].
struct SpecRows {
    std::uint32_t slot = 0;
    unsigned n_rep = 0;               // pending rows of the slot replayed into the committed KDA state by this call
    unsigned cur = 0;                 // replay set read by this call; its new rows go to set 1 - cur
    unsigned* row_flag = nullptr;     // device [R]: per-row C1-C5 (new rows' C2 included)
    unsigned* replay_flag = nullptr;  // device [1]: C2 of the replayed (committed) rows
    const SpecSeg* seg = nullptr;     // host [nseg]: multi-slot verify windows (nullptr: one slot)
    unsigned nseg = 0;
};
// What a seam sees of the current call (host + device copies, valid during the call).
struct CallCtx {
    const LinearRunner* lin = nullptr;
    std::span<const Row> rows;          // host
    const std::uint32_t* slot_d = nullptr;  // [rows] device
    const std::uint64_t* pos_d = nullptr;   // [rows] device
    unsigned* flag = nullptr;           // device non-finite flag (C1-C5)
    hipStream_t stream = nullptr;
    bool decode = true;                 // false: prefill chunk
    const SpecRows* spec = nullptr;     // non-null: speculative verify rows; checkpoints go to spec->row_flag[r]
    // Set by the engine when y is the exchange's TX slot (Exchange::producer_slot): the seam's last kernel publishes
    // the partial itself. Only passed to a seam whose publishes() is true.
    strix::pair::ProducerPublish publish{};
    // Split-producer chunk frame (xport/split_frame.hpp, SplitLayout{rows, 4096, split_cols}); split_cols != 0 only when
    // the engine called Exchange::producer_slot_split and the seam's splits_o / publishes_split said yes. y is then the
    // TX slot: the head part (rows x split_cols, stride split_cols) is written first and published through `publish`,
    // then split_mid(split_mid_ctx) runs on the host (Channel::split_head), then the tail part (the next
    // rows x (4096 - split_cols) floats of the slot) is written and published through `publish_tail`.
    unsigned split_cols = 0;
    strix::pair::ProducerPublish publish_tail{};
    void (*split_mid)(void*) = nullptr;
    void* split_mid_ctx = nullptr;
    unsigned flag_stride = 0;  // drafter: per-row flags when several slots share DSA
    unsigned graph_stage = ~0U;  // native decode layer, or eager
    // Prefill-only borrowed index-list collective; absent routes stay replicated.
    unsigned index_rank = 0, index_lane = 0;
    void* index_context = nullptr;
    void (*index_finish)(void*, unsigned, hipStream_t) = nullptr;
    void (*index_gather)(void*, unsigned, std::uint32_t*, std::uint32_t*, unsigned, unsigned, unsigned, unsigned, hipStream_t) = nullptr;
};

// ---------------------------------------------------------------- seams
// Attention of one layer: x = normed layer input [R][4096] (replicated, identical on both ranks) -> y = this rank's
// partial [R][4096] (after o_proj, before the reduction). Updates the layer's state for every row.
class AttnPath {
public:
    struct PairGraphShape {
        std::uint64_t generation;  // launch epoch
        std::uint64_t scratch;     // graph_generation() of the seam's device scratch the recorded launches address
        unsigned index_route, index_tiles;
        bool query, staged;
        bool operator==(const PairGraphShape&) const = default;
    };
    virtual std::optional<PairGraphShape> pair_graph_shape(std::span<const Row>, bool) const { return std::nullopt; }
    // Generation of the seam's device scratch addressed by recorded launches: it changes (before the old scratch is freed) whenever
    // such an address changes, so every graph key that carries it, enclosing graphs included, stops matching. Monotone.
    virtual std::uint64_t graph_generation() const noexcept { return 0U; }

    virtual ~AttnPath() = default;
    virtual void kda(const KdaLayerWeights& w, KdaState& st, const CallCtx& c, const float* x, float* y) = 0;
    virtual void dsa(const DsaLayerWeights& w, DsaState& st, const CallCtx& c, const float* x, float* y) = 0;
    // Speculative verify calls with the windows of several slots (SpecRows::seg); false: one slot per verify call.
    virtual bool supports_multi_slot_verify() const { return false; }
    // True when kda() / dsa() honour CallCtx::publish (y is the exchange TX slot; the partial is published by the seam).
    virtual bool publishes() const { return false; }
    // True when kda() / dsa() of these weights honour CallCtx::split_cols (the o projection as two column-half launches).
    virtual bool splits_o(const KdaLayerWeights&) const { return false; }
    virtual bool splits_o(const DsaLayerWeights&) const { return false; }
};
// FFN of one MoE layer: x = normed [R][4096]; route ids [R][8] ascending + weights [R][8] (computed by the engine,
// R5/R14) -> y = sum over the row's experts in ascending id of fmaf(w, expert(x)) + shared(x), this rank's partial.
class MoePath {
public:
    virtual ~MoePath() = default;
    virtual void forward(const MoeLayerWeights& w, const CallCtx& c, const float* x, const std::uint32_t* ids,
                         const float* wts, float* y) = 0;
    // Per-layer tables a seam builds lazily on its first forward of `w`: bytes to admit before building them (upper
    // bound of the device allocation plus the host staging held meanwhile; 0 once built), and building them now (Engine
    // prefill install and set_moe with a prefill installed: a prefill allocates no device memory).
    virtual std::uint64_t warm_bytes(const MoeLayerWeights& w) const {
        (void)w;
        return 0;
    }
    virtual void warm(const MoeLayerWeights& w) { (void)w; }
    // True when forward() of these weights honours CallCtx::publish (the partial is published by the seam's last
    // kernel). Asked per layer: a wrapping seam may publish on some layers and not on others.
    virtual bool publishes(const MoeLayerWeights&) const { return false; }
    // True when forward() of these weights honours CallCtx::split_cols (the down projection as two column-half launches).
    virtual bool publishes_split(const MoeLayerWeights&) const { return false; }
    // Bumped when an internal workspace reallocates so captured graphs invalidate instead of holding stale pointers.
    virtual std::uint64_t workspace_generation() const noexcept { return 0U; }
};
// TP reduction: p [R][4096] in place -> p0 + p1 (rank order) on both ranks; head argmax merge. world = 1: identity.
class Exchange {
public:
    virtual ~Exchange() = default;
    virtual void reduce(float* p, unsigned rows, hipStream_t s) = 0;
    // One reduction in flight, on one stream: start, enqueue independent work, finish.
    // The default is synchronous; implementations may overlap transport, preserving reduce() arithmetic.
    virtual void start_reduce(float* p, unsigned rows, hipStream_t s) { reduce(p, rows, s); }
    virtual void finish_reduce(hipStream_t /*s*/) {}
    // (value, id) of each row's local argmax -> the global one on both ranks (larger value, ties -> lower id).
    // `nonfinite` (device, may be null) is this rank's sticky non-finite flag: when set, the rank's candidates travel
    // as strix::pair::kNonFiniteId, which dominates the merge, so both ranks fail after the same exchange.
    virtual void argmax(float* value, std::uint32_t* id, const unsigned* nonfinite, unsigned rows, hipStream_t s) = 0;
    // Completion point of a call that ends without argmax (prefill chunk, gate_residual): returns once every exchange
    // posted on `s` is complete and verified, throws otherwise. Asynchronous exchanges (XferExchange) seal
    // their last deferred CRC here; synchronous ones have nothing to do.
    virtual void complete(hipStream_t /*s*/) {}
    // Optional fused boundary in place of reduce(part) + dev::hc_expand(X, mix, part, Xout, flag) with ONE flag for the call
    // (XferExchange: send, then R17 + R7 in one kernel with the in-kernel wait; same bits).
    // Returns false when not provided: the engine then runs reduce + hc_expand.
    virtual bool fused_boundary(const float* /*part*/, const float* /*X*/, const float* /*mix*/, float* /*Xout*/,
                                unsigned* /*flag*/, unsigned /*rows*/, hipStream_t /*s*/) {
        return false;
    }
    // Producer publication (strix/pair/producer_publish.hpp): the TX slot of the next reduction of `rows` rows and what
    // its producer needs to publish it. A seam that returns a slot accepts it as `part` in fused_boundary_rows (the
    // message is then already written and published: nothing is copied). nullptr data = not provided.
    struct ProducerSlot {
        float* data = nullptr;
        strix::pair::ProducerPublish publish{};
    };
    virtual ProducerSlot producer_slot(unsigned /*rows*/, hipStream_t /*s*/) { return {}; }
    // Split-producer chunk frame: producer_slot for a message produced in two column parts (head: rows x head_cols,
    // published through `publish`; tail: the rest, published through `publish_tail`); the next fused_boundary_rows reads the
    // payload through SplitLayout{rows, 4096, head_cols}. data == nullptr = not provided (unsplit path). The producer
    // calls split_head(rows, head_cols) on the host between the two parts.
    struct SplitSlot {
        float* data = nullptr;
        strix::pair::ProducerPublish head{}, tail{};
    };
    virtual SplitSlot producer_slot_split(unsigned /*rows*/, unsigned /*head_cols*/, hipStream_t /*s*/) { return {}; }
    virtual void split_head(unsigned /*rows*/, unsigned /*head_cols*/) {}
    // Row-aware hook: existing seams retain the single-flag contract.
    virtual bool fused_boundary_rows(const float* part, const float* X, const float* mix, float* Xout,
                                     unsigned* flags, unsigned rows, unsigned flag_stride, hipStream_t s) {
        return flag_stride == 0 && fused_boundary(part, X, mix, Xout, flags, rows, s);
    }
    // Speculative control merge (design notes §2), host side, one call per verify / MTP step: per row R18 on
    // (value, id) and OR on flag; OR on ctl.replay_flag; rank 0's cost table; MTP confidence (max M, sum Z) merged as
    // M = max(M0, M1), Z = Z0 e^(M0-M) + Z1 e^(M1-M); a (cycle, step, kind) mismatch between ranks throws on both.
    using MergeRow = spec::MergeRow;
    using MergeCtl = spec::MergeCtl;
    virtual void merge(MergeRow* rows, unsigned n, MergeCtl& ctl, hipStream_t s);
    // One packed drafter result, with an independent control word per slot.
    virtual void merge_batch(std::span<MergeRow> rows, std::span<MergeCtl> controls,
                             std::span<const unsigned> ends, hipStream_t s);
};
// Prefill of one layer over a chunk of rows of ONE slot at consecutive positions. Default: row-by-row decode order
// (the --reference identity). A chunked implementation must reproduce it bit for bit or carry a declared deviation.
class PrefillPath {
public:
    virtual ~PrefillPath() = default;
    virtual void kda(const KdaLayerWeights& w, KdaState& st, const CallCtx& c, const float* x, float* y) = 0;
    virtual void dsa(const DsaLayerWeights& w, DsaState& st, const CallCtx& c, const float* x, float* y) = 0;
    virtual void moe(const MoeLayerWeights& w, const CallCtx& c, const float* x, const std::uint32_t* ids,
                     const float* wts, float* y) = 0;
    // Cache-only DSA form (src/glm/engine/glm_mtp_trim.hpp): only the producers of the slot's DSA state (latent,
    // index key / gate, pooled keys) for rows whose attention output no caller reads, with the same launches and
    // bits as those producers inside dsa(). Paths without it keep dsa() (the trimmed plan is then refused).
    virtual bool supports_dsa_cache(const DsaState& st) const { (void)st; return false; }
    virtual void dsa_cache(const DsaLayerWeights& w, DsaState& st, const CallCtx& c, const float* x) {
        (void)w, (void)st, (void)c, (void)x;
        throw std::logic_error("PrefillPath::dsa_cache not implemented by this seam");
    }
    // Dense FFN of layers 0-2 over the chunk (rank I-slice): y = down(swiglu(gate(x), up(x))), this rank's partial.
    virtual void dense(const Mlp& m, const CallCtx& c, const float* x, unsigned I, float* y) {
        (void)m, (void)c, (void)x, (void)I, (void)y;
        throw std::logic_error("PrefillPath::dense not implemented by this seam");
    }
    // Exact under consecutive half-row calls on one stream (including recurrence / cache commits).
    virtual bool supports_pipeline() const { return false; }
    // Exact row-invariant linear for bootstrap projections. Unsupported paths fail closed.
    virtual bool exact_linears() const { return false; }
    virtual void linear_exact(const Linear& l, const CallCtx& c, const float* x, float* y,
                              unsigned K, unsigned N) const {
        (void)l, (void)c, (void)x, (void)y, (void)K, (void)N;
        throw std::logic_error("PrefillPath::linear_exact not implemented by this seam");
    }
    // Largest LinearRunner workspace any call of this path needs; Engine::set_prefill reserves it up front.
    virtual std::uint64_t linear_workspace_bytes() const { return 0; }
    // Free-memory margin (device and host) the reservation must leave; the path's own admission uses the same one.
    virtual std::uint64_t admission_margin() const { return std::uint64_t{1} << 30; }
    // true: the engine runs the chunk's routed + shared experts through its own MoePath one row at a time (the decode
    // identity; needed when experts are loaded raw-only for the fast MoE seam) instead of calling moe().
    virtual bool moe_by_row() const { return false; }
    // Rows per MoePath call when moe_by_row (1..8): a row's bits do not depend on it (P1 batch invariance R = 1..8).
    virtual unsigned moe_row_block() const { return 1; }
    // true: moe() runs the shared expert through LinearRunner, so Engine::set_prefill gives every raw-only shared
    // expert a prepared handle (from its raw parts, admitted against free memory) before installing the path.
    virtual bool needs_prepared_shared() const { return false; }
};

// ---------------------------------------------------------------- engine
enum class IdentityMode { kR1, kR1b, kR1bAll };
inline const char* identity_mode_name(IdentityMode mode) {
    switch (mode) {
        case IdentityMode::kR1: return "r1";
        case IdentityMode::kR1b: return "r1b";
        case IdentityMode::kR1bAll: return "r1b-all";
    }
    throw std::invalid_argument("invalid GLM identity mode");
}
inline constexpr unsigned kPrefillIu4Layer = 44U;

inline constexpr auto reference_world = static_cast<std::uint32_t>(model_data::glm_5_3_flash::pair::world);

struct Options {
    std::string model_dir;
    std::uint32_t rank = 0, world = reference_world;   // group-local; world 1 holds the full tensors
    std::uint32_t slots = 1;
    std::uint64_t capacity = 8192;       // positions per slot (multiple of 4)
    bool auto_rows = false;             // recheck admission after communication growth, before weights
    unsigned step_rows = 8;          // target-forward rows reserved by serving
    unsigned exchange_rows = 0;         // 0 uses max_rows; startup may grow Comm buffers after selection
    std::uint32_t max_rows = 1024;       // rows per forward call (prefill chunk)
    bool prefill_iu4 = false;             // Explicit FAST/TURBO pilot on kPrefillIu4Layer
    // Prefill units (serving under load): reserve 8 decode rows above max_rows in every row buffer a forward writes,
    // so a prefill piece can pause at a layer boundary while decode runs (prefill_mtp_begin / _advance); ~2.2 MiB.
    bool prefill_units = false;
    std::uint32_t layers = 45;           // first `layers` main layers only (G3 uses 6); the head needs all 45
    bool mtp = true;                     // load layer 45 (MTP) + its DSA state
    bool raw_linears = false;            // keep raw EXL3 copies of every linear (fused seams need them)
    bool spec = false;                   // allocate the speculative-verify buffers (KDA replay sets, row flags)
    IdentityMode identity = IdentityMode::kR1b;  // Default: R1 prompts, R1b generated forwards.
    // STRIX_GLM_IDENTITY=r1|r1b|r1b-all overrides this option at construction.
    bool external_exchange = false;      // world 2 without a Communicator: the caller installs its Exchange
                                         // (set_exchange) before the first forward (e.g. XferExchange)
    // Split-producer chunk frames of the decode exchanges (xport::SplitFramePolicy, resolved once by apps/glm_rank_defaults.hpp
    // for CLI and serve): mode 0 automatic (rows >= split_frame_crossover), 1 off (default), 2 on.
    unsigned split_frame_mode = 1, split_frame_crossover = 4;
    // Decode-join wire format of the Xfer decode exchange (xport::ExchangeFormat value, resolved by
    // xport/pair_exchange_adapter.hpp in glm_rank_defaults.hpp: STRIX_GLM_XPORT_FMT). 0 = f32, the exact incumbent
    // path; a packed format is a FAST / TURBO opt-in with its identity. pair_run_ahead (STRIX_GLM_PAIR_RUN_AHEAD=1):
    // recorded decode rounds are verified while the next round runs (exact schedule). Both default off.
    std::uint32_t decode_wire_format = 0;
    std::string decode_wire_identity;
    bool pair_run_ahead = false;
    // The tier admits the FAST sharded KV layout (rank_defaults::Effective::kv_shard_fast: --profile fast or turbo,
    // baseline off). false: STRIX_GLM_KV_SHARD=1 is refused and `auto` admits only the replicated layouts.
    bool kv_shard_fast = false;
    // Qualification of the BF16 prefill wire as the resolver derived it (rank_defaults::Effective::
    // wire_bf16_qualification); printed by the sequence-parallel exchange when it runs the wire.
    std::string prefill_wire_qualification = "unresolved";
    bool decode_xfer = true;             // TP2 decode/verify transport, including wide replay.
                                         // STRIX_GLM_DECODE_XCH=comm|xfer overrides this option on both ranks.
                                         // STRIX_GLM_SPEC_XCH=comm keeps Verify/MTP on Comm (default xfer).
    bool decode_xfer_explicit = false;   // true when --decode-xch was passed explicitly on the CLI (honored under direct)
    std::uint64_t host_budget = 0;      // host bytes the caller keeps in this process (the server's prefix cache):
                                         // added to the watchdog's default RSS limit (STRIX_GLM_WD_RSS_GIB overrides)
    unsigned pf_pipeline = 1;           // 1: current schedule; 2: half-row whole-layer overlap
                                         // STRIX_GLM_PF_PIPELINE=1|2 overrides this option on both ranks.
    bool prefill_hc_wmma = false;        // Explicit FAST/TURBO mHC projection for chunked prefill
    bool prefill_hc_bank = false;        // STRIX_GLM_PF_HC_BANK=1: resident FP16 fn image for that projection (same bits)
};
struct LoadReport {
    double seconds = 0, gib_read = 0, device_gib = 0;
    bool direct_io = false;
};
// Device time per component, summed over profiled calls (ms), from HIP events at every segment boundary of the
// engine stream (set_profiling(true)); exchange includes the host-side wait of a synchronous Exchange.
struct Profile {
    double embed = 0, hc = 0, attn = 0, exchange = 0, ffn = 0, head = 0;  // attn = kda + dsa, ffn = moe + dense
    double kda = 0, dsa = 0, moe = 0, dense = 0;
    std::uint64_t calls = 0;
};

// Decode producer publication (STRIX_GLM_XB_PUBLISH): -1 = the environment (default), 0 / 1 = forced for the process.
// Rank-local and bit-identical, so it may change between steps (in-process A/B).
void set_decode_producer_publish(int mode);

class Engine {
public:
    Engine(Options options, dist::Communicator* comm);  // comm may be null when world == 1
    // The plan supplies the local rank, width and resident layer segment for grouped decode.
    Engine(Options options, dist::Communicator* comm, const pair::TpBinding& stage);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // Optional startup selector runs after calibration/planning, before load admission or weight/row allocation.
    // Receives the calibrated load terms and headroom; may reduce max_rows, causing a fresh plan.
    // The caller must coordinate the result across ranks. Comm row buffers grow only after selection.
    // Row negotiation precedes layout votes. admit_prefill must be read-only
    // for candidate admissions; the final call may install a pre-load path.
    // make_prefill builds the post-load path inside the startup install vote.
    // A joint install refusal releases the failed load and retries the next
    // permitted layout (including AUTO sharding) before any forward executes.
    LoadReport load(const std::function<unsigned(const mem::LoadAdmission&)>& select_max_rows = {},
                    const std::function<void(const mem::LoadAdmission&)>& admit_prefill = {},
                    const std::function<std::shared_ptr<PrefillPath>(bool kv_shard)>& make_prefill = {});
    // Positions [pos0, pos0 + n) of `slot`; returns the greedy next token after the last row (both ranks).
    // Default kR1b runs all prompt forwards in R1, restoring R1b on return or exception.
    // kR1bAll requires the reference path and runs prompts in R1b; kR1 uses R1 throughout.
    // With the reference PrefillPath (default) the prompt runs as decode steps row by row. With another PrefillPath
    // (prefill: set_prefill(pf::make_prefill_path(...))) it runs in chunks of Options::max_rows rows through that seam;
    // the head runs on the last row only, and the slot's MTP cache is not filled (mtp() refuses the slot until reset).
    std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0);
    // Provided embedding rows of the NEXT prefill(), prefill_mtp() or prefill_mtp_begin() call (image input;
    // strix/session/embed_splice.hpp): the run rows the splice names take their layer-0 input from it instead of the
    // embedding table, in all four residual streams; run row i is tokens[i] of that call, whose id must still be a
    // vocabulary token. prefill_mtp also gives the drafter the provided row where it embeds the next prompt row.
    // Consumed by that call, also when it throws. It needs a chunked PrefillPath (the row-by-row reference prefill
    // refuses it). With two ranks both must be given the same splice. The device staging (rows of one chunk, 2 bytes
    // per element) is allocated here, never inside a prefill.
    void set_embed_rows(session::EmbedSplice splice);
    // One target forward within the loaded workspace; returns each row's merged greedy token.
    [[nodiscard]] std::uint32_t max_step_rows() const;
    std::vector<std::uint32_t> step(std::span<const Row> rows);
    // Both ranks use the binding passed at construction. The front writes FP32
    // [rows][HC][hidden] to seam. The tail reads it and returns the head's decisions.
    std::vector<std::uint32_t> step_group(std::span<const Row> rows, const pair::TpBinding& stage, std::span<float> seam);
    void with_decode_overlap(::strix::serve::DecodeOverlap& overlap, const std::function<void()>& forward);
    // Reset a slot (sequence start): token caches emptied, KDA / conv state zeroed.
    void reset(std::uint32_t slot);

    // ---- seams
    // Default R1b uses R1 inside prefill; R1bAll also uses R1b for reference prompts.
    void set_identity_mode(IdentityMode mode);
    [[nodiscard]] IdentityMode identity_mode() const;
    // Compatibility: true -> R1bAll, false -> R1; does not flush state.
    void set_identity(bool r1b);
    [[nodiscard]] bool identity_r1b() const;  // Generated forwards use R1b (both kR1b and kR1bAll).
    // Route log: router top-8 ids of row 0 per layer of the last forward ([kLayers + 1][8], 0xFFFFFFFF = no MoE).
    void set_route_log(bool on);
    // G3-style teacher forcing (R = 1, slot 0, positions 0..T-1, caller resets) returning the residual after EVERY layer
    // < n_layers: [T][n_layers][4][4096] (one load for per-layer comparisons).
    [[nodiscard]] std::vector<float> gate_residual_layers(std::span<const std::uint32_t> tokens, unsigned n_layers);
    [[nodiscard]] std::vector<std::uint32_t> route_log() const;
    void set_attn(std::shared_ptr<AttnPath> p);
    void set_moe(std::shared_ptr<MoePath> p);
    // Explicit seam override disables automatic decode routing (including when restoring exchange() for an A/B).
    // Both ranks must install the same policy between forwards; the outgoing exchange is completed before switching.
    void set_exchange(std::shared_ptr<Exchange> p);
    [[nodiscard]] std::shared_ptr<Exchange> exchange() const;  // installed fallback, independent of the last forward
    [[nodiscard]] bool decode_xfer_enabled() const;
    [[nodiscard]] bool model_fast_i4() const;  // STRIX_GLM_MODEL_FORMAT=fast_i4 (lossy glm-fast-i4 identity)
    [[nodiscard]] bool kv_shard_enabled() const;
    // The hybrid head outcome both ranks agreed on at load (role, arithmetic, pack content digest, routed tag), or
    // "hybrid-head declined-incumbent ..." when the pair kept the trellis head; empty when STRIX_HYBRID_ROT_LUT_PACK is off.
    [[nodiscard]] const std::string& hybrid_identity() const;
    [[nodiscard]] unsigned prefill_pipeline() const;
    // Post-load effective hybrid rot-lut identities (content-addressed, never path-based; "none" when not requested).
    [[nodiscard]] std::string hybrid_head_identity() const;
    [[nodiscard]] std::string hybrid_routed_identity() const;
    void set_prefill(std::shared_ptr<PrefillPath> p);
    // Bytes the installed MoE seam would still allocate lazily (sum of warm_bytes over the loaded MoE layers); 0 after
    // a prefill install or a set_moe with a prefill installed (test hook: a prefill must not allocate).
    std::uint64_t moe_cold_bytes() const;
    // Test hook (D10 noise reference, measurement test 1 nulls): after layer `layer` of the forward that holds position
    // `pos`, add 1 ulp (+1 to the bit pattern) to residual stream 0, element `elem`, of that row. layer < 0 disables.
    void set_null_flip(int layer, std::uint64_t pos, unsigned elem);

    // ---- speculative decoding (deferred replay; design notes v3, approved arithmetic contract; needs Options::spec)
    // Verify rows tokens[0..R) of `slot` at positions p..p+R-1 (R <= 8, consecutive). Returns each row's merged argmax
    // and merged flag word; checkpoints never throw here (accept_greedy decides). h rows: last_hidden().
    struct VerifyOut {
        std::vector<std::uint32_t> id, flag;
        bool replay_flag = false;
    };
    VerifyOut verify(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t p, Exchange::MergeCtl& ctl);
    // The verify windows of several slots in ONE call (served batched self-speculation): rows sorted by slot, each slot's
    // rows at consecutive positions (its anchor, then its drafts), R <= 8 in total. Per-row merged ids / flags as
    // verify(); each slot then commits its accepted rows with commit(slot, ...). One slot == verify(). Several slots
    // need an AttnPath with supports_multi_slot_verify() (verify_multi_supported()); otherwise this throws.
    VerifyOut verify_multi(std::span<const Row> rows, Exchange::MergeCtl& ctl);
    [[nodiscard]] bool verify_multi_supported() const;
    // Commit the first `rows` rows of the last verify of `slot` (verify at p): DSA frontier p + rows, KDA pending =
    // those rows (ping-pong swap), MTP cache truncated to p. Not called on abort.
    void commit(std::uint32_t slot, unsigned rows, std::uint64_t p);
    // Apply the slot's pending KDA rows to its stored state (n_new = 0 replay); before mode changes, reset, state_bytes.
    void flush(std::uint32_t slot);
    // The final-normed hidden h_p (mean of the 4 streams, then norm) of the last step's / verify's rows, device
    // [rows][4096]: the MTP input (design notes); valid until the next call on the engine.
    [[nodiscard]] const float* last_hidden() const;
    // The rank's logits slice of the last step's / verify's rows, device [rows][vocab_slice()] (gates: per-row logits
    // of spec vs plain); valid until the next call.
    [[nodiscard]] const float* last_logits() const;
    [[nodiscard]] hipStream_t execution_stream() const;
    [[nodiscard]] std::uint32_t vocab_slice() const;
    // One vocabulary slice, allocated/planned with MTP: preserve bootstrap trunk logits across the seed drafter.
    void save_trunk_logits();
    void restore_trunk_logits();
    // The MTP layer (45, design notes) on n <= 8 pairs (h_j, x_{j+1}) of `slot` at MTP cache indices mtp_pos0..:
    // h = device [n][4096] (trunk last_hidden rows or the previous step's mtp_hidden), tokens = x_{j+1}. Writes the
    // pairs into the MTP DSA cache (its frontier is implicit: later passes overwrite) and returns each row's merged
    // greedy draft, the last row's merged confidence (softmax probability of its argmax) and a drafter non-finite flag
    // (drafts are then discarded; output exactness never depends on the drafter). h' rows: mtp_hidden().
    // v1 selects a fresh indexer pool for each row. Index sharing is a separate policy.
    static constexpr unsigned kMtpRows = 8U;  // row capacity of the packed drafter workspace
    struct MtpOut {
        std::vector<std::uint32_t> id;
        float confidence = 0;
        bool flagged = false;
    };
    MtpOut mtp(std::uint32_t slot, const float* h, std::span<const std::uint32_t> tokens, std::uint64_t mtp_pos0,
               Exchange::MergeCtl& ctl);
    // Catch up distinct slots after one target verify. The combined rows
    // fit one drafter pass; each slot keeps its own cache and confidence.
    struct MtpWindow {
        std::uint32_t slot;
        const float* hidden;
        std::span<const std::uint32_t> tokens;
        std::uint64_t pos;
    };
    // In slot order; each input hidden slice comes from the trunk or the
    // window's own resident MTP rows. The returned confidence is per window.
    std::vector<MtpOut> mtp_batch(std::span<const MtpWindow> windows, std::span<Exchange::MergeCtl> controls);
    [[nodiscard]] const float* mtp_hidden() const;
    // The same h' rows of the last mtp() call of `slot`, kept per slot ([<= 8][4096] device) until that slot's next
    // mtp() call: drafter chains of several slots interleave (served batched self-speculation).
    [[nodiscard]] const float* mtp_hidden(std::uint32_t slot) const;
    // Exact chunked R1 prompt bootstrap, including layer 45. hp is device [4096], valid until the next call.
    // Requires an exact PrefillPath, all trunk layers and MTP; restores the generated identity on every exit.
    struct MtpPrefillOut {
        std::uint32_t y0 = 0;
        MtpOut mtp;
        const float* hp = nullptr;
    };
    // Intermediate chunks may omit the seed. Only y0 is returned, with layer-45 KV still populated.
    MtpPrefillOut prefill_mtp(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0,
                             Exchange::MergeCtl& ctl, bool seed_needed = true);
    // Grouped whole prompts (the shared cohort's prefill_group): several slots' prompts, each at most max_rows rows and
    // started at position 0, as ONE pass per solo route (xfer::group_pieces: the members' sequence-parallel pieces in
    // one forward, their legacy pieces in a second one). Attention runs per member; row-local work (dense, MoE, linears)
    // over all rows. Each member's state, y0 and drafter seed equal prefill_mtp(slot, tokens, 0, ctl) with this `ctl`
    // (every member starts from a copy of it, as solo prompts start from a fresh control; on return `ctl` is the last
    // member's). out[i].hp is valid only for the last member (mtp_hidden(slot) keeps every member's rows). Refused:
    // embedding rows, prefill units in progress, pipeline 2, KV sharding, repeated slots.
    struct GroupPrompt {
        std::uint32_t slot = 0;
        std::span<const std::uint32_t> tokens;
    };
    std::vector<MtpPrefillOut> prefill_mtp_group(std::span<const GroupPrompt> members, Exchange::MergeCtl& ctl);
    // Whether prefill_mtp_group admits members on this engine (install-time geometry; rows per member <= max_rows).
    [[nodiscard]] bool prefill_mtp_group_supported() const;
    [[nodiscard]] std::uint32_t prefill_max_rows() const;
    // prefill_mtp as a session of layer units (strix/session/prefill_session.hpp LayerUnits: pieces of max_rows rows,
    // `layers` units each). begin takes the prompt (no device work); each advance runs at most `units` layer units of
    // the current piece onward (a piece's MTP cache after its last layer) and returns with no collective in flight;
    // the call that completes the prompt runs the head and the drafter seed (`ctl` is used only then) and returns true
    // with `out` as prefill_mtp's. Pausing inside a piece needs Options::prefill_units: while paused, calls of other
    // slots (<= 8 rows) run in the reserved decode window. prefill_mtp == begin + advance(~0U): same bits.
    // Partial advances require prefill_units_admit(tokens.size()); otherwise use whole calls/token chunks.
    void prefill_mtp_begin(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0);
    bool prefill_mtp_advance(std::uint32_t units, Exchange::MergeCtl& ctl, MtpPrefillOut& out);
    void prefill_mtp_cancel();
    // True only when every piece can honor an exact layer-unit budget.
    [[nodiscard]] bool prefill_units_admit(std::uint64_t rows) const;
    // True when prefill pieces are cut even (sequence-parallel prefill on): layer-unit totals follow LayerUnits::even.
    [[nodiscard]] bool prefill_pieces_even() const;
    [[nodiscard]] std::uint32_t prefill_units_done() const;
    [[nodiscard]] std::uint32_t prefill_units_total() const;
    [[nodiscard]] bool prefill_units_active() const;

    // ---- gates (G3 / G4 / replay)
    // Teacher-forced run of the first `layers` layers over `tokens` (slot 0, positions 0..): returns the 4-stream
    // residual [T][4][4096] after layer layers-1; with `dump` set, every op's output is kept for the op-level checks.
    std::vector<float> gate_residual(std::span<const std::uint32_t> tokens, unsigned layers, bool dump = false);
    // Copies of every persistent state buffer of `slot` (KDA S/conv, latents, indexer key/gate, pooled), for replay.
    std::vector<std::uint8_t> state_bytes(std::uint32_t slot) const;
    // The same, frontier-bounded (spec gates): DSA token caches of positions < frontier and pooled keys of the pools
    // closed below it (positions written by rejected verify rows beyond the frontier are excluded); KDA S / conv in full
    // (call flush first).
    std::vector<std::uint8_t> state_bytes_upto(std::uint32_t slot, std::uint64_t frontier) const;
    // Same per-layer bytes for the half-open target range of a grouped stage.
    std::vector<std::uint8_t> state_bytes_layers(std::uint32_t slot, std::uint64_t frontier,
                                                unsigned first_layer, unsigned end_layer) const;
    // Inverse of state_bytes_upto (same capacity / layers / mtp): reset(slot), then every segment written back, so the
    // slot continues at `frontier` as if it had run there (G4 runs across turns; gate SR). Throws on a size mismatch.
    void restore_state(std::uint32_t slot, std::span<const std::uint8_t> bytes, std::uint64_t frontier);
    // The same with the DSA index key / gate in `index_rows` form: open_tail carries only the open pool block's rows
    // [frontier - frontier % 4, frontier) (hand-off v3/v4); the closed blocks' rows stay at their reset value, never read
    // (strix/block_summary_state.hpp contract). Refused on kv-sharded DSA.
    void restore_state(std::uint32_t slot, std::span<const std::uint8_t> bytes, std::uint64_t frontier, strix::state::RawRows index_rows);

    // Bench-only override of the split-producer chunk frames: -1 resolved policy (default), 0 off, 1 on (rows >= 2, the
    // supported splits). Both ranks must flip at the same step.
    void set_split_frame(int mode);
    [[nodiscard]] int split_frame() const;
    void set_profiling(bool on);
    [[nodiscard]] const Profile& profile() const;
    [[nodiscard]] std::uint32_t rank() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The engine installs its default AttnPath / MoePath (Tier A kernels + strix_gemv, one row at a time: the bitwise
// references) and the exchange for its world size; these two are available standalone.
std::shared_ptr<PrefillPath> reference_prefill();  // row-by-row decode order
std::shared_ptr<Exchange> local_exchange();        // world = 1

}  // namespace strix::glm::engine
