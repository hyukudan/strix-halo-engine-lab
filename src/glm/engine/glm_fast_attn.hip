// GLM engine: the attention seam on the fast decode kernels (src/glm/attn, review finding, gate
// 40/40 bitwise vs the Tier A host emulation and the P1 kernels). Same op sequence per row as DefaultAttn (engine.hip):
// Tier B linears through the engine's LinearRunner, Tier A through glm::fast; rows go in chunks of <= 8 sharing every
// weight read. KDA: one launch when the chunk's slots are consecutive and distinct, kda_steps_seq for consecutive
// positions of one slot, a gathered launch for distinct gapped slots when STRIX_GLM_KDA_GATHER admits the chunk
// (opt-in, glm_kda_gather.hpp), otherwise one launch per row in row order (the default's sequential semantics). DSA row
// descriptors are built on the device from CallCtx::slot_d / pos_d (no host copies). STRIX_GLM_ATTN=ref keeps DefaultAttn.
#include "glm/engine/glm_fast_attn.hpp"
#include "glm/engine/glm_r1b.hpp"
#include "glm/engine/glm_kvshard.hpp"
#include "glm/engine/glm_kvshard_dump.hpp"
#include <cstdlib>
#include "strix/levers.hpp"

#include "glm/attn/glm_attn_fast.hpp"
#include "glm/attn/glm_kda_gather.hpp"
#include "strix/hip/legacy_intrinsics.hpp"  // STRIX_HIP_WMMA_* and STRIX_HIP_LAUNCH: core/resident_q8_rows.hpp expands them
#include "strix/hip/legacy_launch.hpp"
#include "core/resident_q8_rows.hpp"
#include "glm/attn/glm_attn_tierb.hpp"
#include "glm/engine/glm_lib.hpp"
#include "glm/spec/glm_spec_dev.hpp"
#include "strix/sparse_select_policy.hpp"
#include "strix/exec/graph_scratch.hpp"
#include "strix/serve/forward_graphs.hpp"
#include "strix/pair/producer_publish_hip.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::glm::engine {

namespace {

using namespace detail;
namespace D = strix::glm::dev;
namespace F = strix::glm::fast;
namespace TB = strix::glm::attn_tierb;

// Tier B dispatch: raw-only linears (engine loader, attn_tierb) go through the fused attention groups, prepared ones
// through the engine's LinearRunner (strix_gemv); both give the strix_gemv bits.
bool raw(const Linear& l) { return l.prepared == nullptr && l.raw.trellis != nullptr; }
TB::Mat mat(const Linear& l) { return TB::Mat{l.raw.trellis, l.raw.suh, l.raw.svh, l.raw.input, l.raw.output, l.raw.bits}; }

// STRIX_GLM_DECODE_SP4 (glm_sp4_attn.hpp): decode rows (<= 8 per call, never a prefill chunk or a split-producer frame) of a
// linear whose SP4 slice is bound read Strix pack SP4 rows through the shared small-M grouped launch; every other call keeps
// the trellis image. The same input rows, the same output placement as the Tier B group they replace.
bool sp4_on(const CallCtx& c, const Linear& l) { return c.decode && c.split_cols == 0 && l.has_sp4(); }
void sp4_launch(const float* x, unsigned width, unsigned rows, std::span<const strix::core::ResidentRowProjection> pr, hipStream_t s) {
    const auto st = strix::core::enqueue_resident_q8_weight_projections<4>(x, width, rows, pr, s, strix::core::LowBitArithmetic::f16_group_scale);
    if (st != hipSuccess) throw std::runtime_error("fast attention: SP4 decode launch refused (geometry or alignment)");
}
void sp4_one(const Linear& l, const float* x, unsigned rows, float* out, hipStream_t s) {
    const strix::core::ResidentRowProjection pr[1] = {{l.sp4, static_cast<unsigned>(l.sp4.rows), out}};
    sp4_launch(x, static_cast<unsigned>(l.sp4.columns), rows, pr, s);
}

__global__ void dsa_rows_kernel(const std::uint32_t* slot, const std::uint64_t* pos, std::uint16_t* latent, std::uint16_t* ikey,
                                std::uint16_t* igate, float* pooled, unsigned cap, D::DsaSlot* out, unsigned* tpos, unsigned n) {
    const unsigned r = threadIdx.x;
    if (r >= n) return;
    const std::size_t s = slot[r];
    out[r] = D::DsaSlot{latent + s * cap * kKvLora, ikey + s * cap * kIdxDim, igate + s * cap * kIdxDim,
                        pooled + s * (cap / kKpool) * kIdxDim, cap};
    tpos[r] = static_cast<unsigned>(pos[r]);
}

// The partial was not written by one publishing launch: one thread raises the TX flag after its producers.
__global__ void publish_partial_kernel(strix::pair::ProducerPublish t) {
    if (threadIdx.x == 0) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
        __hip_atomic_store(t.flag, strix::pair::device_sequence(t.sequence, t.sequence_base), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}
void publish_partial(const strix::pair::ProducerPublish& t, hipStream_t s) {
    publish_partial_kernel<<<1, 32, 0, s>>>(t);
    if (hipGetLastError() != hipSuccess) throw std::runtime_error("fast attention: publish launch");
}

// hipMalloc / hipFree for the KDA shared-prep scratch (exec::GraphScratch allocator).
struct KdaPrepAllocator {
    void* allocate(std::size_t bytes) {
        void* data = nullptr;
        hip_ok(hipMalloc(&data, std::max<std::size_t>(bytes, 1U)), "fast attention kda prep scratch");
        return data;
    }
    void release(void* data) { hip_ok(hipFree(data), "fast attention kda prep scratch free"); }
};

class FastAttn final : public AttnPath {
public:
    FastAttn(unsigned kda_heads, unsigned mla_heads, std::uint64_t cap)
        : Hk_(kda_heads), Hm_(mla_heads), C_(kda_heads * kKdaDim), cap_(cap), kstride_(static_cast<unsigned>(cap / kKpool)) {
        if (const char* directory = ::strix::levers::raw("STRIX_GLM_KVSHARD_DUMP")) dump_directory_ = directory;
        skip_query_ = strix::sparse_select::query_skip_enabled();
        constexpr std::size_t R = F::kMaxRows;
        qkv3_ = dalloc<float>(3 * R * C_);
        qkv_ = dalloc<float>(R * 3 * C_);
        fa_ = dalloc<float>(R * kKdaDim);
        ga_ = dalloc<float>(R * kKdaDim);
        bb_ = dalloc<float>(R * Hk_);
        f_ = dalloc<float>(R * C_);
        g_ = dalloc<float>(R * C_);
        ky_ = dalloc<float>(R * C_);
        o_kda_ = dalloc<float>(R * C_);  // kda_verify o scratch [n][H][128]
        qa_ = dalloc<float>(R * kQLora);
        qr_ = dalloc<float>(R * kQLora);
        q_ = dalloc<float>(R * Hm_ * kMlaDim);
        kva_ = dalloc<float>(R * kKvLora);
        lat_ = dalloc<float>(R * kKvLora);
        qI_ = dalloc<float>(R * kIdxHeads * kIdxDim);
        key_ = dalloc<float>(R * kIdxDim);
        gt_ = dalloc<float>(R * kIdxDim);
        wraw_ = dalloc<float>(R * kIdxHeads);
        keys_ = dalloc<std::uint32_t>(R * std::max(kstride_, 1U));
        hist_ = dalloc<std::uint32_t>(R * 256);
        tok_ = dalloc<std::uint32_t>(R * F::kTokStride);
        ntok_ = dalloc<std::uint32_t>(R);
        mw_ = F::MlaWork{dalloc<float>(R * Hm_ * kKvLora), dalloc<std::uint32_t>(R * Hm_), dalloc<float>(R * Hm_ * F::kTokStride),
                         dalloc<float>(R * Hm_ * F::kTokStride), dalloc<float>(R * Hm_ * kKvLora)};
        o_ = dalloc<float>(R * Hm_ * kMlaDim);
        slots_ = dalloc<D::DsaSlot>(R);
        tpos_ = dalloc<unsigned>(R);
        // Admitted maximum (kMaxRows rows of Hk_ heads) before any graph records: the launches below bake its address.
        kda_prep_.reserve(F::kda_prep_floats(Hk_, R) * sizeof(float));
        tb_ws_ = dalloc<unsigned char>(TB::workspace_bytes());
        hip_ok(hipMemset(tb_ws_, 0, TB::workspace_bytes()), "tierb workspace");
    }
    ~FastAttn() override {
        kda_graphs_.clear();  // before kda_prep_ (a member) frees the scratch the graphs address
        dsa_graphs_.clear();
        for (void* p : {static_cast<void*>(qkv3_), static_cast<void*>(qkv_), static_cast<void*>(fa_), static_cast<void*>(ga_),
                        static_cast<void*>(bb_), static_cast<void*>(f_), static_cast<void*>(g_), static_cast<void*>(ky_), static_cast<void*>(o_kda_),
                        static_cast<void*>(qa_), static_cast<void*>(qr_), static_cast<void*>(q_), static_cast<void*>(kva_),
                        static_cast<void*>(lat_), static_cast<void*>(qI_), static_cast<void*>(key_), static_cast<void*>(gt_),
                        static_cast<void*>(wraw_), static_cast<void*>(keys_), static_cast<void*>(hist_), static_cast<void*>(tok_),
                        static_cast<void*>(ntok_), static_cast<void*>(mw_.qt), static_cast<void*>(mw_.mkey),
                        static_cast<void*>(mw_.sc), static_cast<void*>(mw_.p), static_cast<void*>(mw_.ob), static_cast<void*>(o_),
                        static_cast<void*>(slots_), static_cast<void*>(tpos_), static_cast<void*>(tb_ws_)})
            (void)hipFree(p);
    }

    std::optional<PairGraphShape> pair_graph_shape(std::span<const Row> rows, bool verify) const override {
        if (rows.empty() || rows.size() > F::kMaxRows || !dump_directory_.empty()) return std::nullopt;
        const auto launch = dsa_launch(rows, false);
        const auto n = static_cast<unsigned>(rows.size());
        const auto score = F::indexer_score_launch(n, launch.score ? launch.p_bound : 0U, verify);
        return PairGraphShape{::strix::serve::launch_epoch(), kda_prep_.generation(), score.route, score.tiles, launch.query,
                              F::mla_scores_staged(launch.visible, n)};
    }

    bool publishes() const override { return true; }
    std::uint64_t graph_generation() const noexcept override { return kda_prep_.generation(); }
    // Split-producer chunk frames: only the Tier B o projection (raw weights) writes its halves in two launches.
    bool splits_o(const KdaLayerWeights& w) const override { return raw(w.o); }
    bool splits_o(const DsaLayerWeights& w) const override { return raw(w.o); }
    void kda(const KdaLayerWeights& w, KdaState& st, const CallCtx& c, const float* x, float* y) override {
        pub_begin(c, y);
        kda_run(w, st, c, x, y);
        pub_end(c);
    }
    void dsa(const DsaLayerWeights& w, DsaState& st, const CallCtx& c, const float* x, float* y) override {
        pub_begin(c, y);
        dsa_run(w, st, c, x, y);
        pub_end(c);
    }

private:
    // Producer publication (CallCtx::publish): the o projection that writes the whole partial in one launch publishes
    // it in-kernel; any other form (row groups, prepared o_proj) is followed by one publish launch.
    strix::pair::ProducerPublish pub_{};
    const float* pub_y_ = nullptr;
    unsigned pub_rows_ = 0;
    bool pub_done_ = false;
    const CallCtx* split_c_ = nullptr;  // CallCtx::split_cols != 0: the o projection must run as split_o (checked by pub_end)
    void pub_begin(const CallCtx& c, const float* y) {
        split_c_ = c.split_cols != 0 ? &c : nullptr;
        pub_ = c.publish;
        pub_y_ = y;
        pub_rows_ = static_cast<unsigned>(c.rows.size());
        pub_done_ = false;
    }
    const strix::pair::ProducerPublish* pub_for(const float* y, unsigned n) {
        if (!pub_.on() || pub_done_ || y != pub_y_ || n != pub_rows_) return nullptr;
        pub_done_ = true;
        return &pub_;
    }
    // The split o projection: true (once) when the partial at y is the whole TX slot of a split message.
    bool split_for(const float* y, unsigned n) {
        if (split_c_ == nullptr || !pub_.on() || pub_done_ || y != pub_y_ || n != pub_rows_) return false;
        pub_done_ = true;
        return true;
    }
    void pub_end(const CallCtx& c) {
        if (split_c_ != nullptr && !pub_done_) throw std::logic_error("fast attention: split producer slot but the o projection did not split it");
        split_c_ = nullptr;
        if (pub_.on() && !pub_done_) publish_partial(pub_, c.stream);
        pub_ = {};
    }
    struct KdaBinding {
        const float* input;
        unsigned* flags;
        unsigned* replay_flags;
        std::uint64_t workspace, scratch, launches;
        unsigned rows;
        bool r1b, verify, split;
        ::strix::serve::SpecLayoutKey<F::kMaxRows> layout{};
        bool operator==(const KdaBinding&) const = default;
    };
    struct DsaBinding {
        const float* input;
        const std::uint32_t* slots;
        const std::uint64_t* positions;
        unsigned* flags;
        std::uint64_t workspace, launches;
        F::IndexerScoreLaunch score;
        unsigned rows, flag_stride;
        bool query, staged, verify, split;
        bool operator==(const DsaBinding&) const = default;
    };
    // Owned by this execution object, not the process. Declared before the graphs that address it, so it is released after them.
    ::strix::exec::GraphScratch<KdaPrepAllocator> kda_prep_;
    ::strix::serve::ForwardGraphs<KdaBinding, 16> kda_graphs_{kLayers};
    ::strix::serve::ForwardGraphs<DsaBinding, 16> dsa_graphs_{kLayers};

    // KDA still binds its recurrent state addresses on the host. Include the
    // slot and (for verify) the source/target replay bank and replay length.
    [[nodiscard]] KdaBinding kda_binding(const CallCtx& c, const float* x, unsigned rows) {
        KdaBinding key{x, c.spec ? c.spec->row_flag : c.flag, c.spec ? c.spec->replay_flag : nullptr,
                       c.lin->workspace_generation(), kda_prep_.generation(), ::strix::serve::launch_epoch(), rows,
                       strix::glm::r1b::active(), c.spec != nullptr, c.split_cols != 0U};
        key.layout.bind(c.rows, c.spec);
        return key;
    }

    // The scratch for `rows` rows. Sized to kMaxRows at construction, so growth is unreachable today; if it is ever needed
    // it is refused while a graph records (the eager retry grows it), and otherwise drains the stream, drops every KDA graph and
    // bumps graph_generation() (which keys the enclosing layer / pair graphs) before the old scratch is freed.
    [[nodiscard]] F::KdaPrepWork kda_prep_work(unsigned rows, hipStream_t stream) {
        const auto floats = F::kda_prep_floats(Hk_, rows);
        if (floats * sizeof(float) > kda_prep_.capacity()) {
            kda_prep_.recording(::strix::serve::stream_recording_forward(stream));
            kda_prep_.reserve(floats * sizeof(float), [] { hip_ok(hipDeviceSynchronize(), "kda prep scratch growth sync"); },
                              [this](std::uint64_t) { kda_graphs_.clear(); });
        }
        return {static_cast<float*>(kda_prep_.data()), kda_prep_.capacity() / sizeof(float)};
    }

    [[nodiscard]] static bool gather_rows(std::span<const Row> rows) {
        const unsigned min_rows = F::kda_gather_min_rows();
        if (min_rows == 0U) return false;
        std::array<std::uint32_t, F::kMaxRows> slots{};
        if (rows.size() > slots.size()) return false;
        for (std::size_t r = 0; r < rows.size(); ++r) slots[r] = rows[r].slot;
        return F::kda_gather_admits(std::span<const std::uint32_t>(slots.data(), rows.size()), min_rows, F::kMaxRows);
    }

    void kda_run(const KdaLayerWeights& w, KdaState& st, const CallCtx& c, const float* x, float* y) {
        if (w.heads != Hk_) throw std::invalid_argument("fast attention: KDA heads");
        const std::size_t SZ = static_cast<std::size_t>(Hk_) * kKdaDim * kKdaDim, CZ = static_cast<std::size_t>(3) * C_ * 3;
        const D::KdaDev kd{Hk_, w.conv, w.A_log, w.dt_bias, w.o_norm};
        // Before the key is bound: it carries the scratch generation.
        const F::KdaPrepWork prep = kda_prep_work(static_cast<unsigned>(std::min<std::size_t>(F::kMaxRows, c.rows.size())), c.stream);
        auto* programs = c.graph_stage < kLayers && c.rows.size() <= F::kMaxRows
            ? kda_graphs_.programs(kda_binding(c, x, static_cast<unsigned>(c.rows.size()))) : nullptr;
        if (c.spec) {
            const auto enqueue = [&] { kda_verify(w, st, c, x, kd, SZ, CZ); };
            kda_graphs_.run(programs, c.graph_stage, c.stream, enqueue);
            kda_o(w, y, static_cast<unsigned>(c.rows.size()), c);
            return;
        }
        for (std::size_t r0 = 0; r0 < c.rows.size(); r0 += F::kMaxRows) {
            const auto n = static_cast<unsigned>(std::min<std::size_t>(F::kMaxRows, c.rows.size() - r0));
            const float* xr = x + r0 * kHidden;
            kda_graphs_.run(programs, c.graph_stage, c.stream, [&] {
                qkv(w, xr, qkv_, n, c);
                small_a(w, xr, n, c.stream);
                const F::DenseJob j2[2] = {{w.f_b, fa_, f_, C_, kKdaDim, kKdaDim, C_}, {w.g_b, ga_, g_, C_, kKdaDim, kKdaDim, C_}};
                F::dense_f16(j2, 2, n, c.stream);
                const auto rows = c.rows.subspan(r0, n);
                bool distinct_consecutive = true, one_slot_seq = n > 1;
                for (unsigned r = 1; r < n; ++r) {
                    distinct_consecutive = distinct_consecutive && rows[r].slot == rows[0].slot + r;
                    one_slot_seq = one_slot_seq && rows[r].slot == rows[0].slot && rows[r].pos == rows[0].pos + r;
                }
                if (distinct_consecutive) {
                    F::kda_step(kd, qkv_, f_, g_, bb_, st.S + rows[0].slot * SZ, st.conv + rows[0].slot * CZ, ky_, c.flag, n, c.stream, prep);
                } else if (one_slot_seq) {
                    F::kda_steps_seq(kd, qkv_, f_, g_, bb_, st.S + rows[0].slot * SZ, st.conv + rows[0].slot * CZ, ky_, nullptr, nullptr,
                                     c.flag, n, c.stream, prep);
                } else if (c.slot_d != nullptr && gather_rows(rows) &&
                           F::kda_step_slots(kd, qkv_, f_, g_, bb_, st.S, st.conv, ky_, c.flag, n, c.slot_d + r0, c.stream, prep)) {
                    // gapped distinct slots: one gathered launch (STRIX_GLM_KDA_GATHER, glm_kda_gather.hpp)
                } else {
                    for (unsigned r = 0; r < n; ++r)
                        F::kda_step(kd, qkv_ + static_cast<std::size_t>(r) * 3 * C_, f_ + static_cast<std::size_t>(r) * C_,
                                    g_ + static_cast<std::size_t>(r) * C_, bb_ + static_cast<std::size_t>(r) * Hk_, st.S + rows[r].slot * SZ,
                                    st.conv + rows[r].slot * CZ, ky_ + static_cast<std::size_t>(r) * C_, c.flag, 1, c.stream, prep);
                }
            });
            kda_o(w, y + r0 * kHidden, n, c);
        }
    }


public:
    bool supports_multi_slot_verify() const override { return true; }

private:

    struct DsaLaunch {
        unsigned p_bound, visible;
        bool score, query;
    };
    DsaLaunch dsa_launch(std::span<const Row> rows, bool dumping) const {
        unsigned p_bound = 1;
        std::uint64_t visible = 0;
        bool identity = true;
        for (const auto& row : rows) {
            if (row.pos >= cap_) throw std::out_of_range("DSA position beyond the slot capacity");
            p_bound = std::max(p_bound, static_cast<unsigned>((row.pos + 1) / kKpool));
            visible = std::max(visible, row.pos + 1);
            identity = identity && strix::sparse_select::selection_is_identity(kDsaSelect, row.pos);
        }
        // Identity selection consumes neither the scores nor the query projections.
        const bool score = !identity || dumping;
        return {p_bound, static_cast<unsigned>(std::min<std::uint64_t>(visible, 1U << 30)), score, score || !skip_query_};
    }

    void dsa_run(const DsaLayerWeights& w, DsaState& st, const CallCtx& c, const float* x, float* y) {
        if (w.heads != Hm_ || st.cap != cap_) throw std::invalid_argument("fast attention: DSA heads / capacity");
        if (st.shard != nullptr && (c.rows.size() != 1 || c.spec != nullptr || Hm_ != 32))
            throw std::invalid_argument("kvshard: single-row TP2 plain decode required");
        if (w.kv_a.raw.output != kKvLora || w.q_a.raw.output != kQLora) throw std::invalid_argument("fast attention: q_a / kv_a width");
        // The existing filename contract describes committed slot-0 decode only.
        const bool dumping = !dump_directory_.empty() && c.rows.size() == 1 &&
                             c.rows[0].slot == 0 && c.spec == nullptr;
        const D::IndexerDev iw{w.wk, w.gate, w.weights_proj, w.k_norm_w, w.k_norm_b, w.ape};
        for (std::size_t r0 = 0; r0 < c.rows.size(); r0 += F::kMaxRows) {
            const auto n = static_cast<unsigned>(std::min<std::size_t>(F::kMaxRows, c.rows.size() - r0));
            const float* xr = x + r0 * kHidden;
            const auto [p_bound, visible, score, query] = dsa_launch(c.rows.subspan(r0, n), dumping);
            auto* programs = c.graph_stage < kLayers && c.rows.size() <= F::kMaxRows && !dumping && !st.shard
                ? dsa_graphs_.programs({xr, c.slot_d + r0, c.pos_d + r0, c.spec ? c.spec->row_flag : c.flag,
                    c.lin->workspace_generation(), ::strix::serve::launch_epoch(), F::indexer_score_launch(n, score ? p_bound : 0U, c.spec != nullptr),
                    n, c.flag_stride, query, F::mla_scores_staged(visible, n), c.spec != nullptr, c.split_cols != 0U})
                : nullptr;
            dsa_graphs_.run(programs, c.graph_stage, c.stream, [&] {
                if (sp4_on(c, w.q_a) && w.kv_a.has_sp4() && w.q_b.has_sp4() && w.wq_b.has_sp4()) {  // SP4 rows: [q_a + kv_a], norms, [q_b (+ wq_b)]
                    const strix::core::ResidentRowProjection pa[2] = {{w.q_a.sp4, kQLora, qa_}, {w.kv_a.sp4, kKvLora, kva_}};
                    sp4_launch(xr, kHidden, n, pa, c.stream);
                    D::rmsnorm(qa_, w.q_a_norm, D::WType::BF16, kQLora, kEps, qr_, n, c.stream);
                    D::rmsnorm(kva_, w.kv_a_norm, D::WType::BF16, kKvLora, kEps, lat_, n, c.stream);
                    const strix::core::ResidentRowProjection pb[2] = {{w.q_b.sp4, Hm_ * kMlaDim, q_}, {w.wq_b.sp4, kIdxHeads * kIdxDim, qI_}};
                    sp4_launch(qr_, kQLora, n, std::span<const strix::core::ResidentRowProjection>(pb, query ? 2U : 1U), c.stream);
                } else if (raw(w.q_a)) {  // [q_a + kv_a], both norms, [q_b + wq_b]: the same ops on the same inputs, fused launches
                    TB::dsa_a(mat(w.q_a), mat(w.kv_a), xr, kHidden, n, qa_, kQLora, kva_, kKvLora, tb_ws_, c.stream);
                    D::rmsnorm(qa_, w.q_a_norm, D::WType::BF16, kQLora, kEps, qr_, n, c.stream);
                    D::rmsnorm(kva_, w.kv_a_norm, D::WType::BF16, kKvLora, kEps, lat_, n, c.stream);
                    TB::dsa_b(mat(w.q_b), mat(w.wq_b), qr_, kQLora, n, q_, Hm_ * kMlaDim, query ? qI_ : nullptr, kIdxHeads * kIdxDim, tb_ws_,
                              c.stream);
                } else {
                    c.lin->run(w.q_a, xr, qa_, n, c.stream);
                    D::rmsnorm(qa_, w.q_a_norm, D::WType::BF16, kQLora, kEps, qr_, n, c.stream);
                    c.lin->run(w.q_b, qr_, q_, n, c.stream);
                    c.lin->run(w.kv_a, xr, kva_, n, c.stream);
                    D::rmsnorm(kva_, w.kv_a_norm, D::WType::BF16, kKvLora, kEps, lat_, n, c.stream);
                    if (query) c.lin->run(w.wq_b, qr_, qI_, n, c.stream);
                }
                // Each job is its own chain, so dropping the last job leaves the key / gate bits unchanged.
                const F::DenseJob j3[3] = {{w.wk, xr, key_, kIdxDim, kHidden, kHidden, kIdxDim},
                                           {w.gate, xr, gt_, kIdxDim, kHidden, kHidden, kIdxDim},
                                           {w.weights_proj, xr, wraw_, kIdxHeads, kHidden, kHidden, kIdxHeads}};
                F::dense_f16(j3, query ? 3U : 2U, n, c.stream);
                dsa_rows_kernel<<<1, F::kMaxRows, 0, c.stream>>>(c.slot_d + r0, c.pos_d + r0, st.latent, st.ikey, st.igate, st.pooled,
                                                                  static_cast<unsigned>(st.shard ? kvshard::storage_tokens(st.cap) : st.cap), slots_, tpos_, n);
                hip_ok(hipGetLastError(), "dsa rows");
                const F::DsaRows d{slots_, tpos_, n};
                if (st.shard) st.shard->append(st, c, d, lat_, key_, gt_, iw, hist_);
                else if (c.spec) F::dsa_store(d, lat_, key_, gt_, iw, hist_, c.spec->row_flag + r0, c.stream, 1);  // C3/C4 per row
                else F::dsa_store(d, lat_, key_, gt_, iw, hist_,
                                  c.flag + r0 * c.flag_stride, c.stream, c.flag_stride);
                if (st.shard) st.shard->prepare(st, c, d, qI_, wraw_, keys_, kstride_, hist_, q_, w.kv_b, mw_, score);
                else if (score) {
                    F::indexer_score(d, qI_, wraw_, keys_, kstride_, hist_, p_bound, c.stream, c.spec != nullptr);
                }
                F::indexer_select(d, keys_, kstride_, hist_, tok_, ntok_, c.stream);
                if (st.shard) st.shard->attention(st, c, d, tok_, ntok_, q_, w.kv_b, mw_, o_);
                else F::mla_attention(d, tok_, ntok_, q_, w.kv_b, Hm_, mw_, o_, c.stream, visible);
            });
            if (dumping) dump_decode(st, c);
            if (sp4_on(c, w.o)) sp4_one(w.o, o_, n, y + r0 * kHidden, c.stream);
            else if (raw(w.o) && split_for(y + r0 * kHidden, n))
                TB::dsa_o_split(mat(w.o), o_, Hm_ * kMlaDim, n, y + r0 * kHidden, y + r0 * kHidden + static_cast<std::size_t>(n) * c.split_cols,
                                tb_ws_, c.stream, TB::env_knobs(), c.publish, c.publish_tail, c.split_mid, c.split_mid_ctx);
            else if (raw(w.o)) TB::dsa_o(mat(w.o), o_, Hm_ * kMlaDim, n, y + r0 * kHidden, kHidden, tb_ws_, c.stream, TB::env_knobs(), pub_for(y + r0 * kHidden, n));
            else c.lin->run(w.o, o_, y + r0 * kHidden, n, c.stream);
        }
    }

private:
    // Observe production selection and the local MLA output before w.o. No device writes.
    void dump_decode(const DsaState& st, const CallCtx& c) const {
        std::uint32_t count = 0;
        hip_ok(hipMemcpyAsync(&count, ntok_, sizeof(count), hipMemcpyDeviceToHost, c.stream), "DSA dump count");
        hip_ok(hipStreamSynchronize(c.stream), "DSA dump count wait");
        if (count > F::kTokStride) throw std::runtime_error("kvshard: invalid debug selection size");
        const auto position = c.rows[0].pos;
        std::vector<std::uint32_t> selected(count), scores(static_cast<std::size_t>((position + 1) / kKpool));
        std::array<float, 16> output{};
        if (!selected.empty())
            hip_ok(hipMemcpyAsync(selected.data(), tok_, selected.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost, c.stream), "DSA dump IDs");
        if (!scores.empty())
            hip_ok(hipMemcpyAsync(scores.data(), keys_, scores.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost, c.stream), "DSA dump keys");
        hip_ok(hipMemcpyAsync(output.data(), o_, sizeof(output), hipMemcpyDeviceToHost, c.stream), "DSA dump output");
        hip_ok(hipStreamSynchronize(c.stream), "DSA dump wait");
        kvshard::write_decode_dump(dump_directory_, st.dump_rank, st.dump_epoch, st.shard_layer, position, selected, scores);
        kvshard::write_attention_dump(dump_directory_, st.dump_rank, st.dump_epoch, st.shard_layer, position, output);
    }

    // Speculative verify (design notes section 1): R consecutive rows of ONE slot through dev::kda_verify (deferred
    // replay of the slot's pending rows from set cur, new rows' raw qkv / prep outputs into set 1 - cur). With
    // SpecRows::seg (Engine::verify_multi) the windows of several slots: the projections run batched over all rows (row
    // invariant), then dev::kda_verify once per window on its rows and its slot's state and replay sets.
    void kda_verify(const KdaLayerWeights& w, KdaState& st, const CallCtx& c, const float* x, const D::KdaDev& kd,
                    std::size_t SZ, std::size_t CZ) {
        const auto n = static_cast<unsigned>(c.rows.size());
        const SpecRows& sp = *c.spec;
        if (n == 0 || n > F::kMaxRows || st.rep_qkv == nullptr) throw std::logic_error("spec verify: rows / Options::spec");
        const std::size_t scr = static_cast<std::size_t>(Hk_) * 4 * kKdaDim;
        if (sp.seg != nullptr && sp.nseg > 1) {
            qkv(w, x, qkv_, n, c);
            small_a(w, x, n, c.stream);
            const F::DenseJob j2[2] = {{w.f_b, fa_, f_, C_, kKdaDim, kKdaDim, C_}, {w.g_b, ga_, g_, C_, kKdaDim, kKdaDim, C_}};
            F::dense_f16(j2, 2, n, c.stream);
            for (unsigned g = 0; g < sp.nseg; ++g) {
                const SpecSeg& sg = sp.seg[g];
                if (sg.n == 0 || sg.row0 + sg.n > n) throw std::logic_error("spec verify: window rows");
                const std::size_t base = static_cast<std::size_t>(sg.slot) * 2;
                const std::size_t rep = (base + sg.cur) * F::kMaxRows, nxt = (base + 1 - sg.cur) * F::kMaxRows;
                float* qkv_new = st.rep_qkv + nxt * 3 * C_;  // the window's raw pre-conv rows: its slot's next replay input
                hip_ok(hipMemcpyAsync(qkv_new, qkv_ + static_cast<std::size_t>(sg.row0) * 3 * C_,
                                      static_cast<std::size_t>(sg.n) * 3 * C_ * sizeof(float), hipMemcpyDeviceToDevice, c.stream),
                       "spec verify window qkv");
                D::kda_verify(kd, st.rep_qkv + rep * 3 * C_, st.rep_scr + rep * scr, st.rep_beta + rep * Hk_, sg.n_rep, qkv_new,
                              f_ + static_cast<std::size_t>(sg.row0) * C_, g_ + static_cast<std::size_t>(sg.row0) * C_,
                              bb_ + static_cast<std::size_t>(sg.row0) * Hk_, sg.n, st.S + sg.slot * SZ, st.conv + sg.slot * CZ,
                              st.rep_scr + nxt * scr, st.rep_beta + nxt * Hk_, o_kda_ + static_cast<std::size_t>(sg.row0) * C_,
                              ky_ + static_cast<std::size_t>(sg.row0) * C_, sp.replay_flag, sp.row_flag + sg.row0, c.stream);
            }
            return;
        }
        const std::size_t base = static_cast<std::size_t>(sp.slot) * 2;
        const std::size_t rep = (base + sp.cur) * F::kMaxRows, nxt = (base + 1 - sp.cur) * F::kMaxRows;
        float* qkv_new = st.rep_qkv + nxt * 3 * C_;  // [n][3C] raw pre-conv: the next call's replay input
        qkv(w, x, qkv_new, n, c);
        small_a(w, x, n, c.stream);
        const F::DenseJob j2[2] = {{w.f_b, fa_, f_, C_, kKdaDim, kKdaDim, C_}, {w.g_b, ga_, g_, C_, kKdaDim, kKdaDim, C_}};
        F::dense_f16(j2, 2, n, c.stream);
        D::kda_verify(kd, st.rep_qkv + rep * 3 * C_, st.rep_scr + rep * scr, st.rep_beta + rep * Hk_, sp.n_rep, qkv_new, f_, g_, bb_, n,
                      st.S + sp.slot * SZ, st.conv + sp.slot * CZ, st.rep_scr + nxt * scr, st.rep_beta + nxt * Hk_, o_kda_, ky_,
                      sp.replay_flag, sp.row_flag, c.stream);
    }

    // KDA f_a, g_a (128 x 4096) and b_proj (rank rows x 4096): R1 chains (attention dense_f16) or, in the R1b identity
    // default for generated forwards (glm_r1b.hpp), the blocked chains; default prompts use R1. f_b / g_b (K 128) stay R1 in both identities.
    void small_a(const KdaLayerWeights& w, const float* x, unsigned n, hipStream_t s) {
        if (strix::glm::r1b::active()) {
            const int selected = strix::glm::r1b::dense_variant();
            const bool packed = (selected == 7 || selected == 6 || (selected == 5 && n == 1)) && w.f_a_packed != nullptr &&
                                w.g_a_packed != nullptr && w.b_packed != nullptr;
            const std::uint16_t* const W[3] = {packed ? w.f_a_packed : w.f_a, packed ? w.g_a_packed : w.g_a,
                                             packed ? w.b_packed : w.b};
            const unsigned N[3] = {kKdaDim, kKdaDim, Hk_};
            float* const Y[3] = {fa_, ga_, bb_};
            strix::glm::r1b::dense_f16_k4096_x3(x, kHidden, W, N, Y, N, n, s,
                                               selected == 5 || selected == 6 || selected == 7 ? (packed ? selected : 2) : selected);
            return;
        }
        const F::DenseJob j3[3] = {{w.f_a, x, fa_, kKdaDim, kHidden, kHidden, kKdaDim},
                                   {w.g_a, x, ga_, kKdaDim, kHidden, kHidden, kKdaDim},
                                   {w.b, x, bb_, Hk_, kHidden, kHidden, Hk_}};
        F::dense_f16(j3, 3, n, s);
    }

    // KDA q | k | v into [n][3C] (y): one fused launch for raw linears; else three library calls + packs.
    void qkv(const KdaLayerWeights& w, const float* x, float* y, unsigned n, const CallCtx& c) {
        if (sp4_on(c, w.qkv[0]) && w.qkv[1].has_sp4() && w.qkv[2].has_sp4()) {  // one SP4 launch; one row lands in place, rows > 1 are packed
            float* const dst[3] = {n == 1 ? y : qkv3_, n == 1 ? y + C_ : qkv3_ + static_cast<std::size_t>(n) * C_,
                                   n == 1 ? y + 2 * static_cast<std::size_t>(C_) : qkv3_ + 2 * static_cast<std::size_t>(n) * C_};
            const strix::core::ResidentRowProjection pr[3] = {{w.qkv[0].sp4, C_, dst[0]}, {w.qkv[1].sp4, C_, dst[1]}, {w.qkv[2].sp4, C_, dst[2]}};
            sp4_launch(x, kHidden, n, pr, c.stream);
            if (n != 1)
                for (unsigned p = 0; p < 3; ++p)
                    hip_ok(hipMemcpy2DAsync(y + static_cast<std::size_t>(p) * C_, 3 * C_ * sizeof(float), dst[p], C_ * sizeof(float),
                                            C_ * sizeof(float), n, hipMemcpyDeviceToDevice, c.stream),
                           "qkv pack");
            return;
        }
        if (raw(w.qkv[0])) {
            const TB::Mat m[3] = {mat(w.qkv[0]), mat(w.qkv[1]), mat(w.qkv[2])};
            TB::kda_qkv(m, x, kHidden, n, y, 3 * C_, tb_ws_, c.stream);
            return;
        }
        for (unsigned p = 0; p < 3; ++p) {
            c.lin->run(w.qkv[p], x, qkv3_ + static_cast<std::size_t>(p) * n * C_, n, c.stream);
            hip_ok(hipMemcpy2DAsync(y + static_cast<std::size_t>(p) * C_, 3 * C_ * sizeof(float), qkv3_ + static_cast<std::size_t>(p) * n * C_,
                                    C_ * sizeof(float), C_ * sizeof(float), n, hipMemcpyDeviceToDevice, c.stream),
                   "qkv pack");
        }
    }
    void kda_o(const KdaLayerWeights& w, float* y, unsigned n, const CallCtx& c) {
        if (sp4_on(c, w.o)) sp4_one(w.o, ky_, n, y, c.stream);
        else if (raw(w.o) && split_for(y, n))
            TB::kda_o_split(mat(w.o), ky_, C_, n, y, y + static_cast<std::size_t>(n) * c.split_cols, tb_ws_, c.stream, TB::env_knobs(),
                            c.publish, c.publish_tail, c.split_mid, c.split_mid_ctx);
        else if (raw(w.o)) TB::kda_o(mat(w.o), ky_, C_, n, y, kHidden, tb_ws_, c.stream, TB::env_knobs(), pub_for(y, n));
        else c.lin->run(w.o, ky_, y, n, c.stream);
    }

    // DSA selection geometry: pools of kKpool tokens, kIdxPools kept, only completed pools ranked (the tail always attends).
    static constexpr strix::sparse_select::Geometry kDsaSelect{kKpool, kIdxPools, false};
    std::string dump_directory_;
    bool skip_query_ = true;  // STRIX_SELECT_SHORT_SKIP (read once)
    unsigned Hk_, Hm_, C_;
    std::uint64_t cap_;
    unsigned kstride_;
    float *qkv3_, *qkv_, *fa_, *ga_, *bb_, *f_, *g_, *ky_, *o_kda_;
    float *qa_, *qr_, *q_, *kva_, *lat_, *qI_, *key_, *gt_, *wraw_, *o_;
    std::uint32_t *keys_, *hist_, *tok_, *ntok_;
    F::MlaWork mw_{};
    D::DsaSlot* slots_;
    unsigned* tpos_;
    unsigned char* tb_ws_;  // attention Tier B workspace (stream-ordered calls only)
};

}  // namespace

std::shared_ptr<AttnPath> fast_attention(unsigned kda_heads, unsigned mla_heads, std::uint64_t capacity) {
    return std::make_shared<FastAttn>(kda_heads, mla_heads, capacity);
}

}  // namespace strix::glm::engine
