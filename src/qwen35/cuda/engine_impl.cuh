#pragma once

// Internal device state shared by the CUDA engine phase implementations.
#include "strix/attn/kv_nvfp4_decode.hpp"
#include "strix/serve/forward_graphs.hpp"
#include "strix/qwen35/cuda_engine.hpp"
#include "strix/session/slot_book.hpp"
#include "strix/qwen/prefill_allocation.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <unordered_map>

#include "strix/cuda_core/attention.hpp"
#include "strix/cuda_core/dense.hpp"
#include "strix/cuda_core/gdn.hpp"
#include "strix/cuda_core/gdn_chunk.hpp"
#include "strix/cuda_core/nvfp4.hpp"
#include "strix/cuda_core/norms.hpp"
#include "strix/cuda_core/dense_big.hpp"
#include "strix/cuda_core/rope.hpp"
#include "strix/cuda_core/submit_window.hpp"
#include "strix/spec/verify/linear_verify_step.hpp"
#include "strix/session/recurrent_slot_state.hpp"
#include "strix/spec/draft/draft_rows.hpp"
#include "strix/wave_fit.hpp"
#include "../../core/dense_linear.hpp"
#include "../../cuda/core/step_inputs.cuh"
#ifdef STRIX_QWEN27_STEP_PROGRAM
#include "qwen27_program_cuda.hpp"
#endif

namespace cc = strix::cuda_core;
namespace si = strix::cuda::core::step_inputs;

#define CK(x)                                                                                                  \
    do {                                                                                                       \
        const cudaError_t e__ = (x);                                                                           \
        if (e__ != cudaSuccess) {                                                                              \
            throw std::runtime_error(std::string(#x) + " failed: " + cudaGetErrorString(e__) + " at line " + \
                                     std::to_string(__LINE__));                                                \
        }                                                                                                      \
    } while (0)

namespace strix::qwen35 {
namespace cuda_engine_detail {

struct PackTensorSpec {
    std::string name;
    int type = 0;  // ggml: 30 bf16, 8 q8_0, 0 f32
    std::uint64_t in = 0, out = 1, bytes = 0, file_off = 0;
    // TURBO onfly: the source is BF16 (src_bytes) and the stored copy is NVFP4 (bytes); gscale is set at conversion.
    // TURBO converted: fp4 with src_bytes == 0: the file already holds the NVFP4 tile bytes, gscale comes from the pack's table.
    bool fp4 = false;
    std::uint64_t src_bytes = 0;
    float gscale = 1.0f;
};


// Synthetic fill: counter-based RNG (splitmix64), deterministic in (seed, tensor, index).
enum class Fill : int { weight = 0, affine = 1 };
struct FillSpec {
    Fill kind = Fill::weight;
    float base = 0.0f, amp = 1.0f;  // value = base + amp * u, u in [-1, 1)
};


struct WeightStore {
    split_k::Plan split_plan{};
    cc::UniqueHandle<void*, cudaFree> owner;
    unsigned char* base = nullptr;
    std::uint64_t total = 0, trunk_bytes = 0;
    std::map<std::string, PackTensorSpec> spec;
    std::map<std::string, std::uint64_t> off;
    [[nodiscard]] bool has(const std::string& n) const { return off.count(n) != 0; }
    [[nodiscard]] const void* ptr(const std::string& n) const { return base + off.at(n); }
    [[nodiscard]] cc::DenseWeight dense(const std::string& n) const {
        const auto& t = spec.at(n);
        cc::DenseWeight w;
        w.data = ptr(n);
        w.in = static_cast<std::uint32_t>(t.in);
        w.out = static_cast<std::uint32_t>(t.out);
        if (t.fp4) {
            w.format = cc::WeightFormat::nvfp4;
            w.nvfp4_splits = split_plan.splits(w.out, w.in);
            w.gscale = t.gscale;
            return w;
        }
        switch (t.type) {
            case 30: w.format = cc::WeightFormat::bf16; break;
            case 8: w.format = cc::WeightFormat::q8_0; break;
            case 0: w.format = cc::WeightFormat::f32; break;
            default: throw std::runtime_error("unsupported ggml type for " + n);
        }
        return w;
    }
    [[nodiscard]] const float* f32(const std::string& n) const {
        if (spec.at(n).type != 0) throw std::runtime_error(n + " must be F32");
        return static_cast<const float*>(ptr(n));
    }
};


struct LayerW {
    bool attn = false;
    cc::DenseWeight qkv, gate, beta, alpha, out;  // GDN (out = ssm_out)
    cc::DenseWeight q, k, v, o;                    // attention
    cc::DenseWeight ffn_gate, ffn_up, ffn_down;
    const float *attn_norm = nullptr, *post_norm = nullptr;
    const float *conv = nullptr, *ssm_a = nullptr, *dt = nullptr, *ssm_norm = nullptr, *qn = nullptr, *kn = nullptr;
};

static_assert(cc::kMaxRows == si::kRows);

// Upload the descriptor plus just the sidecar needed by this scatter view.
struct StepUpload {
    exec::StepBlock step;
    union {
        si::TreeMetadata tree;
        std::uint32_t feed_indices[si::kRows];
        si::SlotGroups groups;
    };
};

inline void set_step_width(exec::StepBlock& step, std::uint32_t rows) {
    step.h.rows = std::bit_ceil(rows);
    step.h.valid_mask = exec::step_mask_bit(rows) - 1U;
}

inline exec::StepBlock linear_inputs(const std::uint32_t* tokens, std::uint32_t rows, std::uint32_t pos0) {
    constexpr std::array<std::uint32_t, exec::kStepMaxRows> feed_placeholders{};
    // Exact attention can read each row's own K/V through the ancestor mask.
    return session::linear_verify_step({std::bit_ceil(rows), pos0, 0U, 0U, session::LinearVerifyRows::inclusive_valid},
                                       {tokens ? tokens : feed_placeholders.data(), rows});
}

struct SlotDev {
    std::uint32_t *ids, *pos, *slot, *g_row0, *g_rows, *g_slot;
};

}  // namespace cuda_engine_detail

using cuda_engine_detail::LayerW;
using cuda_engine_detail::SlotDev;
using cuda_engine_detail::StepUpload;
using cuda_engine_detail::WeightStore;
using cuda_engine_detail::linear_inputs;
using cuda_engine_detail::set_step_width;

struct CudaEngine::Impl {
    Config c;
    EngineOptions opt;
    CaptureBuffers capture;
    const float* captured = nullptr;

    void copy_capture(float* dst, const float* src, std::uint32_t rows, cudaStream_t stream) {
        CK(cudaMemcpyAsync(dst, src, static_cast<std::size_t>(rows) * c.hidden * sizeof(float),
                           cudaMemcpyDeviceToDevice, stream));
    }
    WeightStore W;
    std::unique_ptr<cc::NarrowRows, decltype(&cc::narrow_rows_destroy)> narrow_rows{nullptr, cc::narrow_rows_destroy};
    using Activation = strix::core::dense::Activation;
    using NarrowWeight = cc::NarrowWeight;
    static constexpr auto attn_output_activation = core::dense::activation(
        model_data::qwen3_8_27b::profile::dense_activation::attention_output);
    static constexpr auto recur_output_activation = core::dense::activation(
        model_data::qwen3_8_27b::profile::dense_activation::recurrent_output);
    static constexpr auto ffn_down_activation = core::dense::activation(
        model_data::qwen3_8_27b::profile::dense_activation::ffn_down);
    std::vector<LayerW> L;
    LayerW M;  // MTP block
    bool mtp_ok = false;
    cc::DenseWeight head, embd;
    const float* out_norm = nullptr;
    const float *m_enorm = nullptr, *m_hnorm = nullptr, *m_shnorm = nullptr;
    cc::DenseWeight m_eh;

    static constexpr std::uint32_t RM = cc::kMaxRows;
    int device = 0;
    std::vector<cc::UniqueHandle<void*, cudaFree>> allocations;
    cudaStream_t s = nullptr;
    cc::GdnDims gd;
    cc::AttentionDims ad;

    // activations
    float *x = nullptr, *xn = nullptr, *z = nullptr, *gout = nullptr, *qg = nullptr, *q = nullptr, *k = nullptr, *v = nullptr,
          *ao = nullptr, *hid = nullptr, *logits = nullptr, *scratch = nullptr, *cos_t = nullptr, *sin_t = nullptr;
    float *mx = nullptr, *mxn = nullptr, *mcat = nullptr, *mtmp = nullptr, *mlogits = nullptr;
    std::uint32_t *d_pos = nullptr, *d_top = nullptr, *d_parity = nullptr;
    std::span<std::uint32_t> d_ids, d_mids;
    std::span<std::uint32_t> d_tree;  // token-tree scratch (leaf mask, absolute positions / K/V indices)
    StepUpload *d_step = nullptr, *d_mstep = nullptr;
    // Each queued upload owns its pinned source until the copy-completion event.
    cc::UniqueHandle<void*, cudaFreeHost> h_step_uploads;
    std::array<cc::UniqueHandle<cudaEvent_t, cudaEventDestroy>, CudaEngine::kMtpFeedSlots> step_uploaded;
    std::size_t step_upload_next = 0;
    bool tree_mode = false;           // the trunk being run / captured verifies a token tree
    bool last_tree = false;           // the last window was a tree (commit_path accepts it; commit(k) refuses)
    cc::KvLayerCaches kv_layers{};    // attention-layer caches for the tree commit's K/V row move
    std::uint32_t kv_layer_n = 0;
    void* d_argws = nullptr;
    std::uint32_t *d_rpos = nullptr, *d_rslot = nullptr, *d_rfeed = nullptr;  // MTP round rows (mtp_slot_rows)
    float* d_rgather = nullptr;
    std::uint32_t *d_mpos = nullptr, *d_mtop = nullptr, *d_mtop2 = nullptr;  // d_mtop2: draft runner-ups
    float* d_mgap = nullptr;  // draft head top-1 minus runner-up logit per row (sibling selector)
    // Draft runner-ups (argmax2 + gap) are computed only while a token-tree target asks for them (set_runner_ups); off,
    // the draft head runs the plain argmax launches and the feed's runner-up slots read back as none.
    bool ru_on = false;
    // device-fed MTP chain: drafted ids, CudaEngine::kMtpFeedSlots entries, then the same slots' runner-ups, then their gaps
    std::uint32_t* d_feed = nullptr;
    // Verify pre-launch: pinned staging of the feed ids + the event that marks their copy (mtp_feed_read_async / _wait).
    cc::UniqueHandle<void*, cudaFreeHost> h_feed_owner;
    std::uint32_t* h_feed = nullptr;
    cc::UniqueHandle<cudaEvent_t, cudaEventDestroy> feed_ev;
    // One-step-ahead greedy feed (forward_top_fed / read_top_async): rows of d_top the last main-session window wrote
    // (0 = none readable), and kTopStages pinned staging rows of top ids, each with the event that marks its copy.
    std::uint32_t top_valid = 0;
    cc::UniqueHandle<void*, cudaFreeHost> h_top_owner;
    std::uint32_t* h_top = nullptr;
    std::array<cc::UniqueHandle<cudaEvent_t, cudaEventDestroy>, CudaEngine::kTopStages> top_ev;
    // Draft-only subset head (set_draft_rows): compact NVFP4 tiles of `head` + slot -> source tile table.
    strix::spec::DraftRows* drows = nullptr;
    unsigned char* dhead = nullptr;
    std::uint32_t* d_dmap = nullptr;
    std::uint32_t dhead_slots = 0;
    // per-layer state / window buffers
    std::vector<float*> conv, delta, raw, qkvc, ar, br;
    std::vector<__nv_bfloat16*> kc, vc;
    __nv_bfloat16 *mkc = nullptr, *mvc = nullptr;
    std::vector<cc::GdnCommitLayer> commit_layers;

    std::uint32_t committed = 0, last_rows = 0;
    std::vector<cudaEvent_t> last_chunk_ends;  // prefill(): end event of each queued chunk (SubmitWindow input)
    std::uint32_t last_window_waits = 0;       // host waits the bounded submission issued in the last prefill
    bool graphs_on = true;
    using RowGraphs = ::strix::serve::ForwardGraphs<std::uint32_t, 32>;
    RowGraphs graphs{1U, true};
#ifdef STRIX_QWEN27_STEP_PROGRAM
    struct StepProgram {
        exec::CudaRecipeProgram recipe;
        exec::CudaExecutor executor{true, true, exec::CudaDescriptorLayout::resident};
        bool receipt_emitted = false;
    };
    std::unique_ptr<StepProgram> step_program;
#endif
    std::uint64_t last_nodes = 0;
    // A one-row MTP graph captures both the hidden input and the session's cache.
    using MtpGraphKey = std::pair<const float*, const __nv_bfloat16*>;
    std::vector<std::pair<MtpGraphKey, ::strix::serve::ForwardGraph>> mtp_graphs;
    std::vector<MtpGraphKey> mtp_eager;

    template <class T>
    T* alloc(std::size_t n, bool zero = false) {
        cc::UniqueHandle<void*, cudaFree> owner;
        CK(cudaMalloc(owner.put(), core::checked_product({n, sizeof(T)})));
        T* p = static_cast<T*>(owner.get());
        allocations.push_back(std::move(owner));
        if (zero) CK(cudaMemset(p, 0, core::checked_product({n, sizeof(T)})));
        return p;
    }

    template <class T>
    std::span<T> alloc_span(std::size_t n, bool zero = false) {
        return {alloc<T>(n, zero), n};
    }

    void upload_step(StepUpload* dst, const StepUpload& in, std::size_t bytes = sizeof(exec::StepBlock));
    [[nodiscard]] std::string nm(std::uint32_t l, const char* suffix) const { return "blk." + std::to_string(l) + "." + suffix; }

    std::optional<weight::PrefillAllocation> allocation;
    std::unordered_map<const void*, cc::DenseWeight> allocated_prefill;

    LayerW resolve(std::uint32_t l, bool attn);

    static NarrowWeight narrow_weight(const cc::DenseWeight& w, Activation activation) {
        return {w, core::dense::select(activation, w.format == cc::WeightFormat::nvfp4, w.in, w.out)};
    }

    void prepare_narrow_rows();

    void window_project(const cc::DenseWeight& w, Activation activation, bool trunk_projection,
                        const float* x_in, float* out, std::uint32_t rows, const float* residual) {
        if (trunk_projection && narrow_rows) {
            const auto job = narrow_weight(w, activation);
            if (job.activation != Activation::native) {
                CK(cc::narrow_rows_project(narrow_rows.get(), job, x_in, rows, out, residual));
                return;
            }
        }
        CK(cc::dense_rows(w, x_in, out, rows, residual, s, opt.dense_arithmetic));
    }
    // window_project(..., out, rows, residual) followed by the norm of `out` into xn (rmsnorm with `gain`, one group per
    // row) when the NVFP4 split-K finish can carry it (cuda_core::nvfp4_dense_rows_norm: bitwise the two launches).
    // Returns false, having run only the projection, when it cannot: the caller runs its own rmsnorm as before.
    bool project_norm(const cc::DenseWeight& w, Activation activation, bool trunk_projection, const float* x_in, float* out,
                      std::uint32_t rows, const float* residual, const float* gain, float* xn) {
        if (gain && w.format == cc::WeightFormat::nvfp4 && !(trunk_projection && narrow_rows &&
                                                             narrow_weight(w, activation).activation != Activation::native)) {
            const auto e = cc::nvfp4_dense_rows_norm(w, x_in, out, rows, residual, gain, xn, c.rms_eps, s);
            if (e == cudaSuccess) return true;
            if (e != cudaErrorNotSupported) CK(e);
        }
        window_project(w, activation, trunk_projection, x_in, out, rows, residual);
        return false;
    }

    void init();

    void reset();

    // ---- one attention layer body (shared by the trunk and the MTP block): mixer + MLP on rows of xa (residual stream).
    struct Bufs {
        float *x, *xn;
        const std::uint32_t* pos;
        __nv_bfloat16 *kc, *vc;
        cc::RowMap rm{};
        const cc::KvShadowE4m3* sh8 = nullptr;  // decode_attn8: the layer's e4m3 shadow (FAST8 decode attention), else BF16 attention
        bool trunk_projection = false;
        const cc::KvShadowNvfp4* sh4 = nullptr;  // decode_nvfp4: the layer's NVFP4 shadow (split-K decode over the 4-bit planes)
    };

    void multi(const cc::DenseWeight* ws, float* const* ys, int n, const float* xin, std::uint32_t rows);

    // post_gain (trunk windows): the o projection also writes b.xn = rmsnorm(b.x, post_gain) when it can carry the norm
    // (project_norm); returns whether it did. mlp: normed = b.xn already holds post_norm(b.x); next_gain = the next
    // layer's attn_norm for its down projection to carry; returns whether b.xn now holds that norm.
    bool attn_mixer(const LayerW& w, const Bufs& b, std::uint32_t rows, bool kv_only = false, const float* post_gain = nullptr);

    bool mlp(const LayerW& w, const Bufs& b, std::uint32_t rows, bool normed = false, const float* next_gain = nullptr);

    void output_norm(const float* x_in, const cc::GroupedView& src, float* y, const cc::GroupedView& dst,
                     cudaStream_t stream) {
        const auto norm = opt.qual_null_order ? cc::rmsnorm_order_null : cc::rmsnorm;
        CK(norm(x_in, src, out_norm, y, dst, c.rms_eps, stream));
    }

    template<bool Capture>
    void trunk(std::uint32_t rows, LogitRows want);

    void window_prologue(std::uint32_t rows);

    RowsOut forward(const std::uint32_t* tokens, std::uint32_t rows, LogitRows want, const strix::spec::TreeWindow* tree = nullptr);

    RowsOut forward_fed(const std::uint32_t* host_ids, std::uint32_t nhost, const std::uint32_t* slot, const std::uint32_t* host_vals,
                        std::uint32_t k, LogitRows want);
    RowsOut forward_top_fed(std::uint32_t src_row, LogitRows want);
    void read_top_async(const RowsOut& o, std::uint32_t rows, std::uint32_t stage);
    void read_top_wait(std::uint32_t stage, std::uint32_t rows, std::uint32_t* host);
    void mtp_feed_read_async(std::uint32_t n);
    void mtp_feed_wait(std::uint32_t n, std::uint32_t* host);

#ifdef STRIX_QWEN27_STEP_PROGRAM
    void prepare_step_program();

    RowsOut forward_step_program(std::uint32_t token);
#endif

    RowsOut run_rows(std::uint32_t rows, LogitRows want);

    void commit_rows(std::uint32_t kk);

    void commit_path(const strix::spec::PathCommit& pc);

    // ================= multi-session (slots)
    struct SlotState {
        std::uint32_t n = 0;
        std::vector<__nv_bfloat16*> kc, vc;  // per layer [slot][kvh][maxpos][D] (attention layers)
        std::vector<float*> conv, delta;     // per layer [slot][C*3], [slot][2][side] (GDN layers)
        std::uint32_t* parity = nullptr;     // [slot]
        SlotDev dev{};
        std::uint32_t *accept = nullptr;
        cc::UniqueHandle<void*, cudaFreeHost> h_accept_owner;
        std::uint32_t* h_accept = nullptr;
        cc::UniqueHandle<cudaEvent_t, cudaEventDestroy> accept_ev;
        std::uint32_t eager_groups = 0;
        strix::session::SlotBook book;  // lengths, batch layout, per-group commit (shared: strix/session/slot_book.hpp)
        std::vector<cc::GdnCommitLayer> cl;
        ::strix::serve::ForwardGraphs<std::uint64_t, 32> graphs{1U, true};
        __nv_bfloat16 *mtp_k = nullptr, *mtp_v = nullptr;
        std::size_t kv_stride = 0, conv_stride = 0, delta_stride = 0;
    } ss;

    ~Impl() {
        int previous = device;
        (void)cudaGetDevice(&previous);
        (void)cudaSetDevice(device);
        if (s) (void)cudaStreamSynchronize(s);
#ifdef STRIX_QWEN27_STEP_PROGRAM
        step_program.reset();
#endif
        graphs.clear();
        mtp_graphs.clear();
        ss.graphs.clear();
        ss.accept_ev.reset();
        ss.h_accept_owner.reset();
        ss.h_accept = nullptr;
        feed_ev.reset();
        h_feed_owner.reset();
        for (auto& event : top_ev) event.reset();
        h_top_owner.reset();
        for (auto& event : step_uploaded) event.reset();
        h_step_uploads.reset();
        narrow_rows.reset();
        if (s) cc::nvfp4_release_workspace(s);
        pf.sl.clear();  // drain slot streams before freeing shared model/state buffers
        allocations.clear();
        W.owner.reset();
        if (s) (void)cudaStreamDestroy(s);
        (void)cudaSetDevice(previous);
    }

    cc::GdnSlotTable slot_table() const {
        cc::GdnSlotTable t;
        t.row0 = ss.dev.g_row0;
        t.nrows = ss.dev.g_rows;
        t.state_slot = ss.dev.g_slot;
        t.parity = ss.parity;
        t.conv_stride = ss.conv_stride;
        t.delta_stride = ss.delta_stride;
        return t;
    }

    void configure_slots(std::uint32_t n, bool mtp);

    void check_slot(std::uint32_t slot) const {
        if (slot >= ss.n) throw std::runtime_error("slot out of range (configure_slots first)");
    }

    void select_mtp_slot(std::uint32_t slot) {
        check_slot(slot);
        if (!ss.mtp_k) throw std::logic_error("slot MTP cache is unavailable");
        mkc = ss.mtp_k + slot * ss.kv_stride;
        mvc = ss.mtp_v + slot * ss.kv_stride;
    }

    void reset_slot(std::uint32_t slot) {
        check_slot(slot);
        for (std::uint32_t l = 0; l < c.layers; ++l) {
            if (L[l].attn) continue;
            CK(cudaMemsetAsync(ss.conv[l] + slot * ss.conv_stride, 0, ss.conv_stride * 4, s));
            CK(cudaMemsetAsync(ss.delta[l] + slot * ss.delta_stride, 0, ss.delta_stride * 4, s));
        }
        CK(cudaMemsetAsync(ss.parity + slot, 0, 4, s));
        CK(cudaStreamSynchronize(s));
        ss.book.reset(slot);
    }

    void copy_slot(std::uint32_t dst, std::uint32_t src);

    template<bool Capture>
    void trunk_slots(std::uint32_t rows, std::uint32_t groups, LogitRows want, bool auto_commit,
                     std::uint32_t score_row0 = 0);

    RowsOut forward_slots(const SlotRows* g, std::uint32_t n, const std::uint32_t* tokens, LogitRows want,
                          bool auto_commit, std::uint32_t eager_groups, std::uint32_t score_row0 = 0);

    void enqueue_commit_slot_state(std::span<const std::uint32_t> keep, bool partial);

    void commit_slot_state(std::span<const std::uint32_t> keep, bool partial);

    void commit_slots(const std::uint32_t* accept);

    // ============================================================ large-M prefill (see cuda_engine.hpp prefill())
    // A SLOT is the buffer set + stream + GEMM scratch of one chunk in flight. With 2 slots chunk c runs on slot c % 2; chunk c layer l
    // only waits for chunk c-1 layer l (GDN state, conv state, KV rows), so the sequential GDN delta kernel of one chunk overlaps the
    // GEMMs of the other. Every state hand-off keeps the single-chunk order, so the result is bitwise the same for any slot count.
    struct Slot {
        cudaStream_t st = nullptr;
        cc::BigCtx* bc = nullptr;
        std::vector<cc::UniqueHandle<void*, cudaFree>> allocations;
        ~Slot() {
            if (st) (void)cudaStreamSynchronize(st);
            cc::dense_big_ctx_destroy(bc);
            allocations.clear();
            if (st) (void)cudaStreamDestroy(st);
        }
        template <class T> T* alloc(std::size_t n) {
            cc::UniqueHandle<void*, cudaFree> owner;
            CK(cudaMalloc(owner.put(), core::checked_product({n, sizeof(T)})));
            T* p = static_cast<T*>(owner.get());
            allocations.push_back(std::move(owner));
            return p;
        }
        cc::GdnChunkWork gdn_ws;  // FAST gdn-chunk16 workspace (prefill_gdn chunk16 only; ws null = serial delta rule)
        float *x = nullptr, *xn = nullptr, *z = nullptr, *gout = nullptr, *raw = nullptr, *qkvc = nullptr, *ar = nullptr, *br = nullptr,
              *qg = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *ao = nullptr, *hid = nullptr, *scr = nullptr;
        std::uint32_t *ids = nullptr, *wpos = nullptr, *pos = nullptr, *cpar = nullptr;
        // activation split cache for the current x
        const float* act_x = nullptr;
        std::uint32_t act_in = 0, act_rows = 0;
        cc::BigAct act[2];
        bool have[2] = {false, false};
        PrefillArith act_arith[2] = {PrefillArith::exact, PrefillArith::exact};
        // FAST4 norm fold: xn = rmsnorm(x, norm_gain) is PENDING (never written) while norm_gain != nullptr; pf_act quantises it
        // straight from x or materialises the f32 rows. A GEMM writing x drops a pending xn (xn_dead: reading it would be an error).
        const float* norm_gain = nullptr;
        bool xn_dead = false;
        // The same for the chunked GDN output: gout holds the raw delta-rule rows and its gated RMSNorm (gain gout_gain, gate z) is
        // PENDING while gout_gain != nullptr (gdn_prefill_layer ran with defer_norm); pf_act folds it into the ssm_out quantiser.
        const float* gout_gain = nullptr;
    };
    struct CacheDel {
        void operator()(cc::BigOperandCache* p) const { cc::dense_big_cache_destroy(p); }
    };
    struct Pf {
        std::uint32_t C = 0;
        // resident expanded operands shared by every slot context; declared before sl so it is destroyed after the slots have
        // drained their streams
        std::unique_ptr<cc::BigOperandCache, CacheDel> cache;
        bool cache_tried = false;
        std::vector<std::unique_ptr<Slot>> sl;
        // E4M3 KV storage is shared by prefill and decode, allocated on first use.
        std::vector<cc::KvShadowE4m3> sh;
        std::uint32_t sh_from = 0, start = 0;
        // admit_prefill: slots the budget admitted (no call: unbounded, the old behaviour); declined: prefill() runs windows
        std::uint32_t slot_cap = UINT32_MAX;
        bool declined = false;
    } pf;
    [[nodiscard]] bool attn8_on() const { return opt.prefill_attn8 && opt.prefill_arith != PrefillArith::exact; }
    // Each physical shadow mirrors the committed BF16 prefix up to its own cursor.
    // Slot batches (rm.slot) and the MTP block keep BF16 attention_decode.
    std::uint32_t e4m3_valid_end = 0, q4_valid_end = 0;
    [[nodiscard]] bool decode8_on() const { return opt.decode_attn8; }
    [[nodiscard]] bool q4_on() const { return opt.decode_nvfp4 || opt.decode_int4; }
    [[nodiscard]] bool shadow_on() const { return decode8_on() || q4_on(); }
    [[nodiscard]] std::uint32_t& decode_valid_end() { return q4_on() ? q4_valid_end : e4m3_valid_end; }
    std::vector<cc::KvShadowNvfp4> q4;
    void q4_init() {
        if (!q4.empty()) return;
        const std::size_t bytes = cc::kv_shadow_nvfp4_plane_bytes(ad, opt.decode_int4);
        auto* failure = alloc<unsigned>(1, true);
        for (std::uint32_t l = 0; l < c.layers; ++l) {
            cc::KvShadowNvfp4 sh;
            if (L[l].attn) sh = {alloc<std::uint8_t>(bytes, true), alloc<std::uint8_t>(bytes, true), failure, opt.decode_int4, opt.nvfp4_rne};
            q4.push_back(sh);
        }
    }
    [[nodiscard]] bool supports_tree_kv() const { return cc::attention_decode_kv_supports_tree(ad, decode8_on(), q4_on()); }
    void decode8_catch_up();
    void pf_shadow_init();

    [[nodiscard]] const char* big_fallback() const;
    [[nodiscard]] bool big_supported() const {
        return big_fallback() == nullptr;
    }

    void pf_make_slot(Slot& sl, std::uint32_t C);

    // Rows per prefill step: opt.prefill_chunk, or for prompts >= opt.prefill_wave_min_tokens the wave-aligned rows of the
    // flash grid (strix/wave_fit.hpp; <= prefill_chunk, so the slot buffers are unchanged). Scheduling only.
    std::uint32_t pf_wave_rows = 0;  // resolved once per engine (device geometry)
    std::uint32_t pf_step_rows(std::uint32_t n);

    void pf_init(std::uint32_t nslots);

    void pf_cache_init();

    [[nodiscard]] cc::BigClass pf_class() const {
        return opt.prefill_arith == PrefillArith::fast4   ? cc::BigClass::fast4
               : opt.prefill_arith == PrefillArith::fast8 ? cc::BigClass::fast8
                                                          : cc::BigClass::exact;
    }
    [[nodiscard]] const cc::DenseWeight* compact_projection(const cc::DenseWeight& w, std::uint32_t rows) const {
        if (!allocation || rows <= RM) return nullptr;
        const auto found = allocated_prefill.find(w.data);
        return found == allocated_prefill.end() ? nullptr : &found->second;
    }
    [[nodiscard]] PrefillArith projection_arith(const cc::DenseWeight& w, std::uint32_t rows) const {
        if (!allocation) return opt.prefill_arith;
        return compact_projection(w, rows) ? PrefillArith::fast4 : PrefillArith::exact;
    }
    [[nodiscard]] int pf_terms() const {
        if (opt.prefill_arith == PrefillArith::fast || opt.prefill_arith == PrefillArith::fast8 || opt.prefill_arith == PrefillArith::fast4)
            return 1;
        if (opt.prefill_arith == PrefillArith::fast2) return 2;
        const auto a = opt.dense_arithmetic;
        return a == cc::DenseArith::mma3 ? 3 : a == cc::DenseArith::mma2 ? 2 : 1;
    }

    const cc::BigAct& pf_act(Slot& sl, const float* x, std::uint32_t rows, const cc::DenseWeight& w, PrefillArith arith);
    static void pf_dirty(Slot& sl);

    void pf_norm(Slot& sl, const float* gain, std::uint32_t rows);
    void pf_norm_materialise(Slot& sl, std::uint32_t rows);

    void pf_gemm(Slot& sl, const cc::DenseWeight& w, const float* x, std::uint32_t rows, float* y, const float* aux, cc::BigEpi epi);

    void pf_mlp(Slot& sl, const LayerW& w, std::uint32_t rows);

    void pf_attn(Slot& sl, std::uint32_t l, const LayerW& w, std::uint32_t rows, std::uint32_t pos0);

    template<bool Capture>
    void pf_chunk(Slot& sl, const std::uint32_t* tokens, std::uint32_t rows, std::uint32_t pos0, std::uint32_t read_side,
                  const cudaEvent_t* prev, cudaEvent_t* mine);

    CudaEngine::PrefillAdmission admit_prefill(std::uint32_t n, std::uint64_t headroom);

    RowsOut prefill(const std::uint32_t* tokens, std::uint32_t n, LogitRows want, float* rows_out = nullptr, bool rows_pre = false);

    void set_draft_rows(strix::spec::DraftRows* r);
    void draft_rows_sync();
    void mtp_linear_inputs(const std::uint32_t* tokens, std::uint32_t rows, std::uint32_t pos0);

    void mtp_kv(const std::uint32_t* next_tokens, const float* hidden_dev, std::uint32_t rows, std::uint32_t pos0);
    void mtp_kv_read(std::uint32_t pos0, std::uint32_t rows, std::uint16_t* k_host, std::uint16_t* v_host);
    CudaEngine::MtpOut mtp(const std::uint32_t* next_tokens, const float* hidden_dev, std::uint32_t rows, std::uint32_t pos0, bool want_top);
    CudaEngine::MtpOut mtp_fed(const std::uint32_t* in_host, std::uint32_t in_slot, std::uint32_t out_slot, const float* hidden_dev,
                               std::uint32_t pos, bool want_top);
    void mtp_slot_rows(const CudaEngine::MtpSlotRow* rows, std::uint32_t n, bool post);
    void mtp_round_read(std::uint32_t n, std::uint32_t* host);
    void mtp_feed_put(std::uint32_t slot, const std::uint32_t* top_dev);
    void mtp_feed_read2(std::uint32_t n, std::uint32_t* host, std::uint32_t* host2, float* gaps);
    void mtp_feed_read(std::uint32_t n, std::uint32_t* host);
    void mtp_body(const float* hidden_dev, std::uint32_t rows, bool kv_only = false, const cc::RowMap* slots = nullptr);
    void mtp_body_launch(const float* hidden_dev, std::uint32_t rows);
    // Runner-up slot of a feed slot (nullptr stays nullptr).
    std::uint32_t* feed2(std::uint32_t* feed_out) const { return feed_out ? feed_out + CudaEngine::kMtpFeedSlots : nullptr; }
    void mtp_head(std::uint32_t rows, std::uint32_t* feed_out, CudaEngine::MtpOut& o);
};

}  // namespace strix::qwen35
