#pragma once

// Internal state of the DeepSeek batch forward, shared by its native phases.
#include "strix/env_flags.hpp"
#include "strix/device/hip_dispatch_keepalive.hpp"
#include "strix/file_snapshot.hpp"
#include "strix/hip_check.hpp"
#include "strix/deepseek41_batch_forward.hpp"
#include "strix/hip_logprob_partials.hpp"
#include "strix/hip_token_sampling.hpp"
#include "strix/hip_token_sampling_device.hpp"
#include "strix/serve/async_decode.hpp"
#include "strix/serve/batch_sampling.hpp"
#include "strix/serve/forward_graphs.hpp"

#include "strix/deepseek41_attention_host.hpp"
#include "strix/deepseek41_plan.hpp"
#include "strix/dist/communicator_hip.hpp"
#include "strix/dist/run_ahead.hpp"
#include "hip_ds41_staged_ready.hpp"
#include "xport/ds41_adapter.hpp"
#include "xport/pair_exchange_adapter_hip.hpp"
#include "hip_deepseek41_prefill_xport.hpp"
#include "strix/ds41_decode_xport.hpp"
#include "strix/ds41_stage_state.hpp"
#include "strix/engram/step_worker.hpp"
#include "strix/ds41_engram.hpp"
#include "strix/ds41_expert_tp.hpp"
#include "strix/ds41_moe.hpp"
#include "strix/ds41_weight_overlay.hpp"
#include "strix/ds41_packed.hpp"
#include "strix/ds41_dense_u6.hpp"
#include "strix/ds41_shexp_tp.hpp"
#include "strix/ds41_trellis.hpp"
#include "strix/ds41_trellis_group.hpp"
#include "strix/ds41_prefill_trellis.hpp"
#include "strix/ds41_engram_tp.hpp"
#include "strix/ds41_touch_batch.hpp"
#include "strix/ds41_exact_flags.hpp"
#include "strix/ds41_head_rows.hpp"
#include "strix/ds41_hybrid_rot_lut.hpp"
#include "strix/hip_ds41_routed_rot_lut.hpp"
#include "strix/hip_ds41_k2_experts.hpp"
#include "ds41_strix.hpp"
#include "strix/hip_hybrid_rot_lut_overlay.hpp"
#include "strix/hip_ds41_attention.hpp"
#include "strix/hip_ds41_expert_tp.hpp"
#include "strix/hip_ds41_formats.hpp"
#include "strix/hip_ds41_layer.hpp"
#include "hip_ds41_step_trace.hpp"

#include "hip_ds41_prepared_load.hpp"

#include "core/hip_range_weight_loader.hpp"
#include "core/hip_screened_head.hpp"
#include "exec/hip_run_ahead.hpp"
#include "core/tp_join_sum.hpp"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <optional>
#include <cstring>
#include <exception>
#include <future>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace strix::deepseek41 {

namespace batch_forward_detail {

constexpr std::size_t control_bytes = 64U << 10U;

inline constexpr xport::PairWireCapability kDs41DecodeWireCaps[] = {
    {xport::ExchangeFormat::bf16, profile::Name::fast, "bf16-rne-v1"},
};
inline constexpr xport::PairWireBinding kDs41DecodeWire{"ds41", "STRIX_DS41_DECODE_WIRE", kDs41DecodeWireCaps};

inline xport::ExchangeFormat parse_ds41_decode_wire(const char* raw, profile::Name tier, bool baseline) {
    if (raw == nullptr || *raw == '\0') return xport::ExchangeFormat::f32;
    const std::string_view v(raw);
    const char* normalized = (v == "fp32") ? "f32" : raw;
    return xport::resolve_pair_wire(kDs41DecodeWire, normalized, tier, baseline).format;
}

inline void check(hipError_t e, const char* what) {
    ::strix::hip_check_prefixed("deepseek41 batch forward: ", e, what);
}

template <typename T>
struct Dev {
    T* p = nullptr;
    std::size_t n = 0;
    Dev() = default;
    // 256 bytes of slack past the end: the prefill split kernels' weight tiles read whole 4-group chunks, up to 252 bytes
    // past a row's last group (never decoded); on the last row of the last expert that is past the tensor.
    explicit Dev(std::size_t count) : n(count) {
        check(hipMalloc(reinterpret_cast<void**>(&p), std::max<std::size_t>(count, 1) * sizeof(T) + 256U), "hipMalloc");
    }
    ~Dev() {
        if (p != nullptr) (void)hipFree(p);
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    Dev(Dev&& o) noexcept : p(std::exchange(o.p, nullptr)), n(o.n) {}
    Dev& operator=(Dev&& o) noexcept {
        std::swap(p, o.p);
        std::swap(n, o.n);
        return *this;
    }
    [[nodiscard]] std::size_t bytes() const noexcept { return n * sizeof(T); }
    template <typename C>
    void upload(const C& host, hipStream_t s) {
        check(hipMemcpyAsync(p, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice, s), "upload");
    }
};

// Pinned host memory (asynchronous uploads of per-step inputs, asynchronous copies of per-layer counters).
template <typename T>
struct Pinned {
    T* p = nullptr;
    std::size_t n = 0;
    Pinned() = default;
    explicit Pinned(std::size_t count) : n(count) {
        check(hipHostMalloc(reinterpret_cast<void**>(&p), std::max<std::size_t>(count, 1) * sizeof(T), hipHostMallocDefault), "hipHostMalloc");
    }
    ~Pinned() {
        if (p != nullptr) (void)hipHostFree(p);
    }
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
    Pinned(Pinned&& o) noexcept : p(std::exchange(o.p, nullptr)), n(o.n) {}
    Pinned& operator=(Pinned&& o) noexcept {
        std::swap(p, o.p);
        std::swap(n, o.n);
        return *this;
    }
};

class Mapped {
public:
    explicit Mapped(const std::filesystem::path& path) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) throw std::runtime_error("deepseek41 batch forward: cannot open " + path.string());
        strix::LoaderCapture::record(path, fd_);
        struct stat st {};
        if (::fstat(fd_, &st) != 0) throw std::runtime_error("deepseek41 batch forward: cannot stat the model");
        size_ = static_cast<std::uint64_t>(st.st_size);
        void* p = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
        if (p == MAP_FAILED) throw std::runtime_error("deepseek41 batch forward: mmap failed");
        base_ = static_cast<const std::uint8_t*>(p);
    }
    ~Mapped() {
        if (base_ != nullptr) ::munmap(const_cast<std::uint8_t*>(base_), size_);
        if (fd_ >= 0) ::close(fd_);
    }
    Mapped(const Mapped&) = delete;
    Mapped& operator=(const Mapped&) = delete;
    [[nodiscard]] std::span<const std::uint8_t> bytes(std::uint64_t offset, std::uint64_t size) const {
        if (offset > size_ || size > size_ - offset) throw std::out_of_range("deepseek41 batch forward: tensor outside the file");
        return {base_ + offset, static_cast<std::size_t>(size)};
    }

private:
    int fd_ = -1;
    std::uint64_t size_ = 0;
    const std::uint8_t* base_ = nullptr;
};

inline double seconds_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

// Bytes this rank keeps resident for `options` (the loader's slicing: its expert range, its vocabulary slice).
// Per tensor: the bytes this rank keeps resident in file form before any load-time conversion.
inline std::uint64_t pool_units(const BatchForwardOptions& options) {
    return options.pool_positions == 0U ? 0U : std::uint64_t{options.pool_positions} + 16U * options.slots;
}
}  // namespace batch_forward_detail

using batch_forward_detail::Dev;
using batch_forward_detail::Mapped;
using batch_forward_detail::Pinned;
using batch_forward_detail::check;
using batch_forward_detail::control_bytes;
using batch_forward_detail::pool_units;
using batch_forward_detail::seconds_since;

#ifdef STRIX_HAVE_TIERSTREAM_HIP
struct PassState {
    int cur = 0;
    bool identity = false, head_rows = false;
    std::array<int, 40> carry{};
    bool operator==(const PassState&) const = default;
};
struct PassKey {
    unsigned rows, slot, grid;
    std::uint64_t pool_begin;
    PassState entry;
    bool operator==(const PassKey&) const = default;
};
#endif

struct BatchForward::Impl {
    BatchForwardOptions options;
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    std::unique_ptr<HipTierSite> native;
    using WarmPassGraph = ::strix::serve::ForwardGraphs<PassKey, 16, PassState>;
    WarmPassGraph warm_pass{1, true};
    struct Shadow {
        Dev<float> residual, expanded, x, scores, weights;
        Dev<ds41::HcMix> mix;
        Dev<std::uint32_t> ids, index, counts;
        Dev<std::uint8_t> ring;
    } shadow;
    void shadow_probe(unsigned next, unsigned slot, unsigned rows, unsigned position,
                      const float* residual, bool attention, hipStream_t st);
#endif
    const std::uint32_t row_capacity = BatchForward::configured_row_limit();
    bool reuse_rot_lut_routes = false;
    TargetModel model;
    Plan plan;
    std::unique_ptr<Mapped> file;
    std::map<std::string, const ManifestTensor*> tensors;
    std::map<std::string, Dev<std::uint8_t>> weights;
    // trellis sites (STRIX_DS41_TRELLIS=pack dir, STRIX_DS41_TRELLIS_SITES=classes; ds41_trellis.hpp, identity
    // ds41-trellis-k5-v1): as DeviceForward, the same sites, slices and calls (a step of R <= max_rows rows is one window)
    std::unique_ptr<ds41::TrellisPack> trellis_pack;
    std::unique_ptr<ds41::TrellisContext> trellis;
    std::vector<std::string> trellis_classes;
    std::string trellis_announced;          // identity of the prepared sites (TrellisContext::announced_identity)
    std::uint64_t trellis_device = 0;       // weights + staging + HEADOUT rows + o_a group staging (== footprint().trellis)
    std::uint64_t trellis_library = 0;      // the library workspaces (queried at load; not in footprint())
    // Head-rows bytes added solely for the bound hybrid head (0 when trellis HEADOUT already owns head_rows).
    std::uint64_t hybrid_head_rows_bytes = 0;
    Dev<float> hybrid_scratch;
    std::string hybrid_linear_identity;
    unsigned hybrid_dense6_max_rows = 0U;
    std::map<std::string, const ds41::TrellisSite*> trellis_sites;
    // STRIX_DS41_TRELLIS_PREFILL=1 (strix/ds41_prefill_trellis.hpp; default off): tensors with no Q8_0 copy on this rank
    // (every reader runs their trellis site), the bytes not loaded, and the sites the device prefill binds for them
    std::set<std::string> trellis_replaced;
    std::uint64_t trellis_replaced_bytes = 0;
    std::shared_ptr<const ds41::PrefillTrellis> prefill_trellis;
    Dev<float> tr_gate, tr_up, tr_act;  // trellis shared expert [R][I] (F32)
    // STRIX_DS41_SHEXP_TP=1 (ds41-trellis-k5-v1:shexp-tp, as DeviceForward): per layer the rank slices this process runs;
    // tr_p1 = rank 1's partial when one process runs both
    bool shexp_tp = false;
    // STRIX_DS41_HALF_SUM_ADD=1 (default off until a same-build pair identity receipt): where the shared expert's
    // partial joins this rank's MoE half sum (shexp-tp, shared split), one fused launch (enqueue_half_sum_add) in place
    // of the half sum and an in-place add over the coherent TX rows. Same fp32 sum + partial (EXACT).
    bool half_sum_add = false;
    std::vector<std::vector<ds41::ShexpTpSlices>> trellis_shexp_tp;
    Dev<float> tr_p1;
    // trellis attention projections (as DeviceForward): per layer, this process's linears in rank-slice order
    struct TrellisAttn { std::vector<const ds41::TrellisSite*> q_b, o_a, o_b; };
    std::vector<TrellisAttn> trellis_attn;
    std::map<int, std::vector<const ds41::TrellisSite*>> trellis_shared_halves;
    std::unique_ptr<ds41::TrellisGroupRunner> trellis_oa;  // STRIX_DS41_TRELLIS_OA_GROUP=1|2: o_a groups in one staged call
    // trellis LM head (ds41-trellis-k5-v1:head): as DeviceForward, the vocabulary slices this process computes
    std::vector<std::pair<ds41::VocabSlice, const ds41::TrellisSite*>> trellis_head;
    // STRIX_DS41_TRELLIS_HEADOUT (as DeviceForward): a step of R > 1 rows writes the head to head_rows ([slice k][max_rows]
    // [count], in place, R5..7 as 8 rows; not in the workspace bytes, like the trellis weights), R1 writes logits in place
    bool headout = false, head_rows_valid = false;
    std::array<std::uint32_t, batch_rows::physical_rows> sampling_inputs{};
    void patch_sample_rows(TokenSampler& sampler, std::span<const DeviceSampleRow> rows) {
        if (!sampler.history) return;
        const auto vocab = model.config.vocab_size;
        patch_target_rows(sampler.history.get(), rows.size(), [&](std::size_t i) {
            const auto offset = rows[i].logits.address - reinterpret_cast<std::uintptr_t>(logits.p);
            return sampling_inputs.at(offset / (sizeof(float) * vocab));
        }, [&](std::size_t i, const LogitPatch& patch) {
            patch_hip_logits_row(rows[i].logits, vocab, stream, patch);
        });
    }
    struct SegmentBinding {
        unsigned rows;
        bool input_ready;
        bool operator==(const SegmentBinding&) const = default;
    };
    // The host bookkeeping of the step loop that a captured span reads and changes (run_step's enqueue_op). A replay
    // runs no host code, so it applies the exit state recorded with the graph, and only from the recorded entry state.
    struct SpanHostState {
        int cur = 0;
        bool identity_pre = false, x_a8 = false, q_a8 = false, kv_done = false, routes_ready = false, post_on = false;
        const float* post_sub = nullptr;
        const float* post_sub_low = nullptr;
        const float* post_sub_high = nullptr;
        const float* post_residual = nullptr;
        const void* post_mixes = nullptr;
        const void* site_mix = nullptr;
        const void* late_mix = nullptr;
        const void* deferred_shared = nullptr;
        bool shared_forked = false;  // STRIX_DS41_SHARED_OVERLAP: a shared expert forked and not yet joined
        std::int64_t pending_layer = -1;
        const float* pending_shared = nullptr;
        const float* pending_low = nullptr;
        const float* pending_high = nullptr;
        std::int64_t capture_at = -1;
        std::uint32_t* layer_counts = nullptr;
        bool operator==(const SpanHostState&) const = default;
    };
    struct SpanRecord {
        bool recorded = false;
        std::size_t end = 0U;  // one past the span's last step
        SpanHostState entry, exit;
    };
    // Per cohort width: one record per stage (the span's first step); empty until the first span of the width runs.
    struct SpanRecords {
        std::vector<SpanRecord> spans;
    };
    // Two input states per cohort width. After a cache worth of recaptures, stay eager.
    static constexpr std::size_t graph_capacity = 64U;
    using SegmentGraphs = ::strix::serve::ForwardGraphs<SegmentBinding, graph_capacity, SpanRecords>;
    std::unique_ptr<SegmentGraphs> segment_graphs;
    bool graph_spans = false;               // STRIX_DS41_BATCH_GRAPH_SPANS with STRIX_DS41_BATCH_GRAPHS
    std::uint64_t span_entry_mismatches = 0;  // spans run eagerly: the entry state differed from the recorded one
    struct HeadBinding {
        const float* stream_rows;
        const float* residual;
        const float* sub;
        const float* low;
        const float* high;
        const ds41::HcMix* expand;
        unsigned rows;
        bool fused;
        bool screened = false;
        bool operator==(const HeadBinding&) const = default;
    };
    ::strix::serve::DecodeOverlapAfterSubmit<::strix::serve::ForwardGraphs<HeadBinding, graph_capacity>> head_graphs;
    // Opt-in Cauchy-Schwarz screened greedy LM head (core/hip_screened_head.hpp, STRIX_DS41_SCREENED_LM_HEAD=1).
    // Evaluates Q8_0 x FP32 (exact w.r.t. Q8_0 x FP32, skipping A8 activation quantization; not bit-exact with the
    // incumbent Q8_0 x A8 head because core::hip_screened_head has no Q8_0 x A8 pass-2 kernel).
    // Disabled whenever options.sampling, slice_logits, or gather_logits is set, since it does not populate m.logits.
    struct HostReplyFree {
        void operator()(HipGreedyRowsReply* p) const noexcept { if (p) (void)hipHostFree(p); }
    };
    std::unique_ptr<core::hip_screened_head::ResidentScreen> screened_head;
    std::unique_ptr<HipGreedyRowsReply, HostReplyFree> screened_reply_host;
    HipGreedyRowsReply* screened_reply_dev = nullptr;
    bool last_step_screened = false;
    // STRIX_HYBRID_ROT_LUT_PACK (strix/weight/hybrid_rot_lut_overlay.hpp, strix/ds41_hybrid_rot_lut.hpp), as
    // DeviceForward: the vocabulary slices this process computes as row windows of a rot-lut head next to the model's
    // own head, through the one shared launch (HybridDevice::launch). Empty (the default): the head step is the
    // incumbent one, unchanged. It writes like HEADOUT (R1 in logits, R > 1 contiguous rows in head_rows), for one
    // lane and for a cohort alike. The routed expert banks are never in the overlay.
    ::strix::hip_rot_lut::HybridDevice hybrid;
    std::vector<std::pair<ds41::VocabSlice, ::strix::hip_rot_lut::HybridDevice::HeadWindow>> hybrid_head;
    // Routed expert replacement on pair banks (rot-lut275 / rot-lut325, uniform or intra-layer mixed gate/up vs down):
    // replaced layers skip incumbent _exps.weight allocations at plan time and dispatch the shared pair walks.
    ds41::hip_routed_rot_lut::State routed_rot_lut;
    // STRIX_DS41_K2_EXPERTS=1 + STRIX_DS41_K2_PACK (lever decode_k2_experts; default off; world 1, or world 2 expert
    // parallel: this rank's whole experts [expert_first, expert_end)): the routed experts of every layer run the EXL3 trellis
    // pack (K2, K1 or a per-matrix K2+K1 mix); their _exps.weight banks are never loaded.
    ds41::k2::Experts k2;
    std::shared_ptr<const strix::weight::hybrid_rot_lut::Overlay> prefill_overlay;
    // The slices of a head step that went to head_rows.
    [[nodiscard]] std::size_t head_row_slices() const noexcept {
        return hybrid_head.empty() ? trellis_head.size() : hybrid_head.size();
    }
    [[nodiscard]] const ds41::VocabSlice& head_row_slice(std::size_t k) const noexcept {
        return hybrid_head.empty() ? trellis_head[k].first : hybrid_head[k].first;
    }
    // strix/ds41_head_rows.hpp: the one placement rule of both forwards.
    [[nodiscard]] std::pair<const float*, std::size_t> logits_rows(std::uint32_t first, std::uint32_t vocab) const {
        const auto at = ds41::head_rows_at(head_row_slices(), [this](std::size_t k) { return head_row_slice(k); },
                                           head_rows_valid, first, vocab, row_capacity);
        return {(at.in_head_rows ? head_rows.p : logits.p) + at.offset, at.pitch};
    }
    [[nodiscard]] const ds41::TrellisSite* trellis_site(const std::string& name) const {
        const auto it = trellis_sites.find(name);
        return it == trellis_sites.end() ? nullptr : it->second;
    }
    std::unique_ptr<ds41::StepTrace> trace;
    struct TraceEvents {
        std::vector<hipEvent_t> events;
        ~TraceEvents() { for (auto e : events) (void)hipEventDestroy(e); }
    } trace_events;
    hipStream_t stream = nullptr;
    std::array<ds41::attn::LayerAttention, 40> roles{};
    std::vector<ds41::pipe::LayerStateUse> state_uses;

    // ---- per request (slot) ----
    struct LayerState {
        Dev<std::uint8_t> ring, kv_cache, idx_cache;  // the caches are owned only without a KV pool
        std::uint8_t *kv = nullptr, *idx = nullptr;   // the slot's caches (its own, or its range of the pool's arenas)
        std::size_t kv_bytes = 0, idx_bytes = 0;
        Dev<float> carry[2];
        Dev<std::uint32_t> carry_valid[2];
        int carry_cur = 0;
    };
    struct Slot {
        std::vector<LayerState> layers;
        std::unique_ptr<ds41::EngramHasher> hasher;
        std::uint32_t position = 0;
        std::uint32_t capacity = 0;                    // positions the slot may hold
        std::uint64_t pool_begin = 0, pool_units = 0;  // KV pool: its range of arena position units
    };
    std::vector<Slot> slots;
    // KV pool: per KV-source layer one arena of pool_units(options) / ratio entries for the KV and one for the index
    // keys; the free ranges of position units (begin -> length), merged on release
    std::vector<Dev<std::uint8_t>> kv_arena, idx_arena;
    std::map<std::uint64_t, std::uint64_t> pool_free;

    // ---- per step (rows) ----
    struct LayerScratch {
        Dev<std::uint32_t> idx, idx_count;  // index sources: R x top-k selection read by later layers of the step
    };
    std::vector<LayerScratch> scratch;
    std::vector<Dev<float>> ckv, cscore;  // per KV-owning layer: compressor inputs of the last step's rows (commit)
    Dev<std::uint32_t> candidates;  // candidate bits (strix/attn/candidate_bits.hpp): a step row's words start at row x cand_words
    std::size_t cand_words = 0, max_count = 1;  // per-row strides of the candidate pool (32-bit words) and the index scores
    Dev<float> index_scores, iq, iw, attn_partial;
    Dev<std::uint32_t> select_keys;
    Dev<std::uint8_t> index_qprep;
    Dev<std::uint32_t> attn_tickets;
    Dev<std::uint32_t> router_tickets;  // 1, zero between calls (STRIX_DS41_ROUTER_FAST: the last scores block selects)
    Dev<std::uint64_t> pos64;
    Dev<ds41::attn::RopeRow> rope_rows;  // [window @ pos][compressed @ pos][compressed @ even group start], W rows each
    Dev<float> streams[2];
    Dev<float> capture[3];  // capture_main_hidden: input streams of the last three layers, [R][hc][hidden]
    int cur = 0;
    bool identity_pre = true;
    Dev<float> x, qr, q, kv, o, o_low, y, shared, raw, low, high, h, logits, emb, ekv, ekv_tx, ekv_rx, scores, route_w;
    Dev<float> head_rows;  // STRIX_DS41_TRELLIS_HEADOUT (see headout)
    Dev<std::uint8_t> erows, image_row;
    Pinned<std::uint8_t> erows_pinned;
    Pinned<std::uint8_t> front_pinned;  // a FRONT step's packed boundaries (ds41_pipeline_export.hpp), reused
    Pinned<std::uint32_t> token_pinned, pos_pinned;
    Pinned<std::uint64_t> pos64_pinned;
    Pinned<ds41::attn::RopeRow> rope_pinned;
    Dev<std::uint32_t> token, pos, ids;
    Dev<ds41::HcMix> mix_attn, mix_ffn;
    Dev<float> mix_partial;
    Dev<std::uint32_t> hc_counters;  // enqueue_hc_site's per-row counters, back at zero after every launch
    Dev<std::int8_t> site_codes;
    Dev<std::int8_t> o_codes;  // the attention output's A8 from its combine (STRIX_DS41_ATTN_A8=1)
    Dev<float> o_deltas;
    Dev<std::int32_t> o_sums;
    Dev<float> site_deltas;
    Dev<std::int32_t> site_sums;
    Dev<std::int8_t> codes, act_codes, sh_act_codes;
    Dev<float> deltas, act_deltas, sh_act_deltas;
    Dev<std::int32_t> sums, act_sums, sh_act_sums;
    Dev<ds41::ArgmaxCandidate> partial, cand0, cand1, best, cand_own, cand_other;
    Pinned<ds41::ArgmaxCandidate> best_pinned;
    Dev<float> sample_tx, sample_rx;
    std::unique_ptr<HipTokenSamplerDevice> device_sampler;
    std::vector<float> sample_host;

    void gather_sampled_logits(prefill_xport::Communicator&, std::span<const std::uint32_t> indices);
    void decide_sampled_logits(TokenSampler&, std::span<const DeviceSampleRow>, std::span<std::uint32_t>);
    void publish_sampled_tokens(std::span<std::uint32_t>, std::uint32_t tag);
    // logprob scoring (BatchForward::set_score_slots): [slice 0 rows | slice 1 rows] partials
    Dev<LogprobPartial> score_own, score_other;
    Pinned<LogprobPartial> score_pinned;
    struct BuiltRoutes {
        Dev<std::uint32_t> experts, begins, rows, slots, order, low_counts, counts;
    } built;
    Pinned<std::uint32_t> counts_pinned;  // [layer][2]: the rank's union of experts and the most rows of one expert
    struct SharedRoutes {
        Dev<std::uint32_t> experts, begins, rows, slots;
        std::uint32_t count = 0, max_rows = 0;
    };
    std::map<std::uint32_t, SharedRoutes> shared_routes;  // per row count: the shared expert as expert 0
    std::uint32_t expert_first = 0, expert_end = 0;
    // STRIX_DS41_EXPERT_TP=1 (two ranks): every routed expert split by its intermediate rows over the ranks
    // (ds41-expert-tp2-i1152-v1, ds41_expert_tp.hpp); expert_first/end then cover all experts.
    bool expert_tp = false;
    ds41::VocabSlice head_slice{};
    std::shared_ptr<ds41::EngramRowReader> engram_reader;
    std::shared_ptr<ds41::LazyEngramRowReader> engram_reader_lazy;
    std::uint32_t engram_spec_rows = 0;  // rows of last step that staged misses via read_speculative()
    [[nodiscard]] bool has_engram_reader() const noexcept {
        return engram_reader != nullptr || engram_reader_lazy != nullptr;
    }
    ds41::EngramRowReader* ensure_engram_reader() {
        if (!engram_reader && engram_reader_lazy) engram_reader = engram_reader_lazy->get();
        return engram_reader.get();
    }
    void flush_engram_speculative() {
        if (engram_spec_rows == 0U) return;
        const std::uint32_t rows = engram_spec_rows;
        engram_spec_rows = 0U;
        if (!engram_reader) return;
        std::vector<std::uint8_t> keep(rows, 0U);
        for (const auto& g : last_segments) {
            for (std::uint32_t k = 0; k < g.count && g.first + k < rows; ++k)
                keep[g.first + k] = 1U;
        }
        engram_reader->commit_speculative_mask(keep);
    }
    engram::StepWorker engram_worker;
    std::vector<std::uint8_t> engram_bytes;
    // STRIX_DS41_ENGRAM_ASYNC=1: the NVMe reads run on a host thread, one batch per Engram layer straight into its
    // pinned staging, while the plan is enqueued; each layer's upload waits only for its own rows (same bytes).
    // STRIX_DS41_COMPRESS_RING=1: commit restores every ratio-2 carry in one kernel and does not synchronise (the carries
    // are only read by the stream's later work; host reads of them download, which synchronises).
    bool engram_async = false, compress_ring = false;
    // STRIX_DS41_ENGRAM_FROM_LEAD (default on, =0 off): on the pair only rank 0 reads the Engram rows from storage and
    // sends each layer's rows to rank 1 in an exchange as soon as it has them (one read of the same file instead of two;
    // rank 1 no longer waits for its own storage). The other direction of the exchange carries nothing that is used.
    // half_other is free between combines; startup agreement checks the complete payload fits on both ranks.
    bool engram_from_lead = false;
    Dev<float> half_own, half_other;  // R x H, including the local shared partial in split mode
    // STRIX_DS41_HALF_SUM_CHUNKS (1..4, default 1): the decode Channel's MoE half sum in this many row chunks, each its
    // own message (one TX slot each, within the Channel's depth). Both ranks agree at load; a mismatch keeps 1.
    static constexpr std::uint32_t max_half_sum_chunks = 4U;
    std::uint32_t half_sum_chunks = 1U;
    // 0 replicated, 1 replicated with overlap (default), 2 intermediate-axis TP (different reduction order).
    int shared_mode = 0;
    // world 2: while an exchange travels, read ahead the weights of the next steps (at most prefetch_bytes) so they
    // come from the MALL afterwards. STRIX_DS41_BATCH_PREFETCH=MB (0 off, default).
    std::uint64_t prefetch_bytes = 0;
    // STRIX_DS41_PREFETCH_SIDE=1 (with BATCH_PREFETCH): the read-ahead on a lowest-priority stream that joins the main
    // one after the exchange start, so the exchange's copy back never queues behind it; trellis sites (read from their
    // own pack) are skipped. Only reads: the same bits. The budget is then also capped at STRIX_DS41_PREFETCH_ROW_MB
    // (default 3) per row of the step: the exchange wait grows with the rows (N=2 with the whole 24 MB: +3.2 %).
    std::uint64_t prefetch_row_bytes = 0;
    hipStream_t prefetch_stream = nullptr;
    hipEvent_t prefetch_ready = nullptr;
    // STRIX_DS41_SHARED_OVERLAP=1 (exact, default off): the shared expert of each layer on this queue, forked from
    // `stream` after the A8 of x (shared_fork) and joined back after the routed experts (shared_join), so it runs
    // alongside the router and the routed experts. It reads x / its A8 and writes only the shared expert's scratch and
    // `shared`; same kernels, same inputs, same bits. Created at load (and reserved on the trellis context); used only
    // with the replicated shared expert before the routed experts (shared_mode 0, no shexp-tp): world 1, or world 2
    // with STRIX_DS41_BATCH_SHARED=off. Both events and the fork/join work inside the batch graphs' capture.
    hipStream_t shared_stream = nullptr;
    hipEvent_t shared_fork = nullptr, shared_join = nullptr;
    bool shared_stream_trellis = false;     // shared_stream holds its own trellis workspace (released with the context)
    std::uint64_t shared_stream_bytes = 0;  // that workspace (opt-in memory, outside footprint())
    Dev<std::uint32_t> never;
    std::vector<float> logits_host;  // [row][slice or vocab]
    std::uint64_t fixed_bytes = 0, expert_bytes = 0, state_bytes = 0, workspace = 0;
    struct LastSegment {
        std::uint32_t slot, first, count, position;  // rows [first, first + count) of the last step, from `position`
    };
    std::vector<LastSegment> last_segments;
    std::uint32_t last_first_layer = 0;  // the last step's first layer (step_boundary: its cut; commit skips the layers before)
    std::vector<LastSegment> front_segments;  // the segments of the last step_front (its TAIL half may follow in this process)
    Dev<std::uint8_t> control;  // the serving control channel: [out][in], control_bytes each
    // STRIX_DS41_DECODE_XPORT=channel (strix/ds41_decode_xport.hpp, agreed by both ranks at load): every exchange of a
    // plain TP step runs on a Channel that leases the communicator's transport for the step (release_transport at the
    // step start, drain at its end). The two never progress the transport together (as the prefill lease, prefill.hip).
    bool decode_xport = false;
    bool decode_eager = false;  // xport-decode-eager agreed at load: the decode Channel's frames on the eager loop
    std::size_t decode_channel_capacity = ds41::kMinDecodeChannelCapacity;
    xport::ExchangeFormat decode_wire_fmt = xport::ExchangeFormat::f32;
    xport::hip::PackedPairJoin decode_pair_join;
    std::unique_ptr<::strix::device::HipDispatchKeepalive> keepalive;  // armed by run_step; nullptr = off
    std::optional<exec::HipRunAhead> run_ahead;
    std::optional<exec::HipHostReady> run_ahead_engram;
    Pinned<float> run_ahead_logits;
    bool run_ahead_reported = false;
    std::unique_ptr<prefill_xport::Exchange> decode_channel;  // created at the first channel step (transport released)
    prefill_xport::Runtime decode_runtime;
    std::unique_ptr<prefill_xport::Communicator> decode_wire;
    std::uint64_t decode_xport_steps = 0, decode_xport_declined = 0;

    [[nodiscard]] bool distributed() const noexcept { return options.world == 2U; }
    [[nodiscard]] double comm_seconds() const { return distributed() ? options.communicator->stats().seconds : 0.0; }
    std::unique_ptr<ds41::WeightOverlay> overlay;  // weights_overlay (Q8_0 form)
    // DeviceForward's exact storage forms (same env switches, same defaults): routers as their BF16 copy, engram_kv as
    // its F8 rows, each only when the check at load finds every value representable. compact_saved = the bytes they
    // save against the header (footprint() stays the F32/F16 size).
    std::set<std::string> router_bf16, f8;
    std::uint64_t compact_saved = 0;
    // STRIX_DS41_BATCH_PACKED (default on since P11; =0 keeps the Q8_0 form): the overlay's Q8_0 x A8 sites and shared
    // expert held as DeviceForward's exact packed rows (ds41_packed: CB4 + table, U5 / U6), read by the same products
    // at every R <= max_rows.
    std::map<std::string, std::array<std::uint32_t, 4>> cb4;  // weights packed to CB4 and their tables
    std::map<std::string, std::uint32_t> uniform;              // weights packed to U5 / U6 (bits)
    std::string dense_u6_suffix;  // STRIX_DS41_DENSE_U6 (ds41_dense_u6.hpp): weight identity suffix, empty when off
    [[nodiscard]] const std::uint8_t* dev(const std::string& name) const { return weights.at(name).p; }
    void site_weight(ds41::Q8A8View& v, const std::string& name) const {  // Q8_0 rows, or the packed rows of an overlay tensor
        v.weight = dev(name);
        const auto it = cb4.find(name);
        v.packed = it != cb4.end() ? 4U : uniform.contains(name) ? uniform.at(name) : 0U;
        if (it != cb4.end()) std::copy(it->second.begin(), it->second.end(), v.table);
    }
    [[nodiscard]] ds41::WeightFormat fmt_of(const std::string& name) const {  // storage format of a shared-expert tensor
        return cb4.contains(name) ? ds41::WeightFormat::cb4
            : uniform.contains(name) ? (uniform.at(name) == 5U ? ds41::WeightFormat::u5 : ds41::WeightFormat::u6)
                                     : ds41::WeightFormat::q8_0;
    }
    template <typename View>
    void set_table(View& v, const std::string& name) const {
        if (const auto it = cb4.find(name); it != cb4.end()) std::copy(it->second.begin(), it->second.end(), v.table);
    }
    [[nodiscard]] const float* devf(const std::string& name) const { return reinterpret_cast<const float*>(weights.at(name).p); }
    [[nodiscard]] const std::uint16_t* devh(const std::string& name) const {
        return reinterpret_cast<const std::uint16_t*>(weights.at(name).p);
    }
    std::span<const std::uint8_t> host_tensor(const std::string& name) const {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::invalid_argument("deepseek41 batch forward: no tensor " + name);
        if (overlay)
            if (const auto* e = overlay->find(name)) return overlay->bytes(*e);
        return file->bytes(it->second->absolute_offset, it->second->byte_size);
    }
    template <typename T>
    Dev<T> track(std::size_t count) {
        Dev<T> d(count);
        workspace += d.bytes();
        return d;
    }
    void zero_slot(Slot& s) {
        for (auto& L : s.layers) {
            if (L.ring.p != nullptr) check(hipMemsetAsync(L.ring.p, 0, L.ring.bytes(), stream), "ring");
            if (L.kv != nullptr) {
                check(hipMemsetAsync(L.kv, 0, L.kv_bytes, stream), "kv cache");
                check(hipMemsetAsync(L.idx, 0, L.idx_bytes, stream), "index cache");
            }
            if (L.carry[0].p != nullptr) {
                for (int k = 0; k < 2; ++k) {
                    check(hipMemsetAsync(L.carry[k].p, 0, L.carry[k].bytes(), stream), "carry");
                    check(hipMemsetAsync(L.carry_valid[k].p, 0, L.carry_valid[k].bytes(), stream), "carry");
                }
            }
            L.carry_cur = 0;
        }
        s.hasher->reset();
        s.position = 0;
    }
    ~Impl() {
        segment_graphs.reset();
        head_graphs.clear();
        screened_head.reset();
        screened_reply_host.reset();
        screened_reply_dev = nullptr;
        trellis_oa.reset();
        trellis.reset();
    }
};

}  // namespace strix::deepseek41
