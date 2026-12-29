#include "engine_impl.hpp"
#include "core/hc_prompt_wmma.hpp"
#include "strix/levers.hpp"

namespace strix::glm::engine {

namespace {

// ---------------------------------------------------------------- small engine-only kernels
__global__ void cat2_kernel(const float* a, const float* b, float* y) {  // y[r] = [a[r] | b[r]], 2 x 4096
    const unsigned r = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= kHidden) return;
    y[static_cast<std::size_t>(r) * 2 * kHidden + d] = a[static_cast<std::size_t>(r) * kHidden + d];
    y[static_cast<std::size_t>(r) * 2 * kHidden + kHidden + d] = b[static_cast<std::size_t>(r) * kHidden + d];
}
// Drafter confidence: max M and Z = sum exp(l - M) of one row's rank slice (fixed tree order: identical per rank).
__global__ __launch_bounds__(256) void lse_kernel(const float* l, unsigned n, float* mz) {
    __shared__ float s[256];
    const unsigned t = threadIdx.x;
    float m = -__builtin_huge_valf();
    for (unsigned i = t; i < n; i += 256) m = fmaxf(m, l[i]);
    s[t] = m;
    __syncthreads();
    for (unsigned h = 128; h > 0; h >>= 1U) {
        if (t < h) s[t] = fmaxf(s[t], s[t + h]);
        __syncthreads();
    }
    const float M = s[0];
    __syncthreads();
    float z = 0.0F;
    for (unsigned i = t; i < n; i += 256) z += expf(l[i] - M);
    s[t] = z;
    __syncthreads();
    for (unsigned h = 128; h > 0; h >>= 1U) {
        if (t < h) s[t] = s[t] + s[t + h];
        __syncthreads();
    }
    if (t == 0) {
        mz[0] = M;
        mz[1] = s[0];
    }
}

// Staged prefill exchange: the partial goes into the communicator's coherent TX view on the compute stream.
__global__ void stage_copy_kernel(const float4* __restrict__ src, float4* __restrict__ dst, std::size_t n4) {
    const std::size_t i = blockIdx.x * std::size_t{256} + threadIdx.x;
    if (i < n4) dst[i] = src[i];
}
// STRIX_GLM_PF_STAGED (default on, =0 off): pipelined prefill exchanges through the communicator's coherent staging
// views (one copy kernel into TX, sum2 reads RX in place) instead of the async chunked D2H / H2D copies, which a side
// stream only gets between the long prefill kernels. Same p0 + p1 adds in rank order, same bits.
bool pf_staged_enabled() {
    static const bool on = [] {
        const char* v = ::strix::levers::raw("STRIX_GLM_PF_STAGED");
        if (v == nullptr || *v == '\0') return true;
        const std::string s(v);
        if (s != "0" && s != "1") throw std::invalid_argument("STRIX_GLM_PF_STAGED must be 0 or 1");
        return s == "1";
    }();
    return on;
}

// ---------------------------------------------------------------- default seams (bitwise references)
class DefaultAttn final : public AttnPath {
public:
    explicit DefaultAttn(std::shared_ptr<Scratch> s) : s_(std::move(s)) {}
    void kda(const KdaLayerWeights& w, KdaState& st, const CallCtx& c, const float* x, float* y) override {
        if (c.spec) throw std::logic_error("speculative verify runs on the FastAttn seam (STRIX_GLM_ATTN=ref is plain only)");
        const unsigned H = w.heads, C = H * kKdaDim;
        const D::KdaDev kd{H, w.conv, w.A_log, w.dt_bias, w.o_norm};
        for (std::size_t r = 0; r < c.rows.size(); ++r) {
            const float* xr = x + r * kHidden;
            const std::uint32_t slot = c.rows[r].slot;
            for (unsigned p = 0; p < 3; ++p) c.lin->run(w.qkv[p], xr, s_->qkv + p * C, 1, c.stream);
            if (strix::glm::r1b::active()) {  // R1b generated identity (default; prefill scopes R1): the K = 4096 chains blocked; f_b / g_b (K 128) unchanged
                const int selected = strix::glm::r1b::dense_variant();
                const bool packed = (selected == 5 || selected == 6 || selected == 7) && w.f_a_packed != nullptr &&
                                    w.g_a_packed != nullptr && w.b_packed != nullptr;
                const int variant = selected == 5 || selected == 6 || selected == 7 ? (packed ? selected : 2) : selected;
                strix::glm::r1b::dense_f16_k4096(xr, kHidden, packed ? w.f_a_packed : w.f_a,
                                               kKdaDim, s_->t128a, kKdaDim, 1, c.stream, variant);
                strix::glm::r1b::dense_f16_k4096(xr, kHidden, packed ? w.g_a_packed : w.g_a,
                                               kKdaDim, s_->t128b, kKdaDim, 1, c.stream, variant);
                strix::glm::r1b::dense_f16_k4096(xr, kHidden, packed ? w.b_packed : w.b,
                                               H, s_->b, H, 1, c.stream, variant);
            } else {
                D::dense(xr, w.f_a, D::WType::F16, kHidden, 0, kKdaDim, s_->t128a, 1, c.stream);
                D::dense(xr, w.g_a, D::WType::F16, kHidden, 0, kKdaDim, s_->t128b, 1, c.stream);
                D::dense(xr, w.b, D::WType::F16, kHidden, 0, H, s_->b, 1, c.stream);
            }
            D::dense(s_->t128a, w.f_b, D::WType::F16, kKdaDim, 0, C, s_->f, 1, c.stream);
            D::dense(s_->t128b, w.g_b, D::WType::F16, kKdaDim, 0, C, s_->g, 1, c.stream);
            float* S = st.S + static_cast<std::size_t>(slot) * H * kKdaDim * kKdaDim;
            float* cv = st.conv + static_cast<std::size_t>(slot) * 3 * C * 3;
            D::kda_step(kd, s_->qkv, s_->f, s_->g, s_->b, S, cv, s_->kda_scr, s_->beta, s_->o, s_->y1, c.flag, 1, c.stream);
            c.lin->run(w.o, s_->y1, y + r * kHidden, 1, c.stream);
        }
    }
    void dsa(const DsaLayerWeights& w, DsaState& st, const CallCtx& c, const float* x, float* y) override {
        if (c.spec) throw std::logic_error("speculative verify runs on the FastAttn seam (STRIX_GLM_ATTN=ref is plain only)");
        const unsigned H = w.heads;
        const D::IndexerDev iw{w.wk, w.gate, w.weights_proj, w.k_norm_w, w.k_norm_b, w.ape};
        for (std::size_t r = 0; r < c.rows.size(); ++r) {
            const float* xr = x + r * kHidden;
            const std::uint32_t slot = c.rows[r].slot;
            const auto t = static_cast<unsigned>(c.rows[r].pos);
            if (t >= st.cap) throw std::out_of_range("DSA position beyond the slot capacity");
            c.lin->run(w.q_a, xr, s_->qa, 1, c.stream);
            D::GlmNorm::run(s_->qa, w.q_a_norm, D::WType::BF16, kQLora, kEps, s_->qr, 1, c.stream);
            c.lin->run(w.q_b, s_->qr, s_->q, 1, c.stream);
            c.lin->run(w.kv_a, xr, s_->kva, 1, c.stream);
            D::GlmNorm::run(s_->kva, w.kv_a_norm, D::WType::BF16, kKvLora, kEps, s_->lat, 1, c.stream);
            c.lin->run(w.wq_b, s_->qr, s_->qI, 1, c.stream);
            const D::DsaSlot sl{st.latent + static_cast<std::size_t>(slot) * st.cap * kKvLora,
                                st.ikey + static_cast<std::size_t>(slot) * st.cap * kIdxDim,
                                st.igate + static_cast<std::size_t>(slot) * st.cap * kIdxDim,
                                st.pooled + static_cast<std::size_t>(slot) * (st.cap / kKpool) * kIdxDim, static_cast<unsigned>(st.cap)};
            hip_ok(hipMemcpyAsync(s_->slot_d, &sl, sizeof(sl), hipMemcpyHostToDevice, c.stream), "slot");
            hip_ok(hipMemcpyAsync(s_->t_d, &t, sizeof(t), hipMemcpyHostToDevice, c.stream), "t");
            D::dsa_append(s_->slot_d, s_->t_d, s_->lat, xr, iw, s_->key, s_->gate, c.flag + r * c.flag_stride, 1, c.stream);
            D::indexer_select(sl, t, s_->qI, xr, iw, s_->wh, s_->scores, s_->work, s_->tokens, s_->ntok, c.stream);
            D::mla_attention(sl, s_->tokens, s_->ntok, s_->q, w.kv_b, H, s_->qt, s_->o, c.stream);
            c.lin->run(w.o, s_->o, y + r * kHidden, 1, c.stream);
            hip_ok(hipStreamSynchronize(c.stream), "dsa row");  // host-to-device argument copies above are reused per row
        }
    }

private:
    std::shared_ptr<Scratch> s_;
};

class DefaultMoe final : public MoePath {
public:
    explicit DefaultMoe(std::shared_ptr<Scratch> s) : s_(std::move(s)) {}
    void forward(const MoeLayerWeights& w, const CallCtx& c, const float* x, const std::uint32_t* ids, const float* wts,
                 float* y) override {
        const std::size_t R = c.rows.size();
        std::vector<std::uint32_t> hid(R * kTopE);
        hip_ok(hipMemcpyAsync(hid.data(), ids, hid.size() * 4, hipMemcpyDeviceToHost, c.stream), "ids");
        hip_ok(hipStreamSynchronize(c.stream), "ids sync");
        const unsigned I = w.shared.down.raw.input;  // I_local
        for (std::size_t r = 0; r < R; ++r) {
            const float* xr = x + r * kHidden;
            for (unsigned k = 0; k < kTopE; ++k) mlp(w.experts.at(hid[r * kTopE + k]), xr, I, s_->eo + static_cast<std::size_t>(k) * kHidden, c);
            mlp(w.shared, xr, I, s_->sh, c);
            D::moe_combine(wts + r * kTopE, s_->eo, s_->sh, y + r * kHidden, 1, c.stream);
        }
    }
    void mlp(const Mlp& m, const float* x, unsigned I, float* out, const CallCtx& c) {
        if (m.gate.prepared == nullptr) throw std::logic_error("DefaultMoe needs prepared experts (loaded raw-only for the fast MoE seam)");
        c.lin->run(m.gate, x, s_->ge, 1, c.stream);
        c.lin->run(m.up, x, s_->ue, 1, c.stream);
        D::swiglu(s_->ge, s_->ue, s_->ae, I, c.stream);
        c.lin->run(m.down, s_->ae, out, 1, c.stream);
    }

private:
    std::shared_ptr<Scratch> s_;
};

class ReferencePrefill final : public PrefillPath {  // never called: Engine::prefill runs decode steps row by row
public:
    void kda(const KdaLayerWeights&, KdaState&, const CallCtx&, const float*, float*) override { throw std::logic_error("reference prefill = decode"); }
    void dsa(const DsaLayerWeights&, DsaState&, const CallCtx&, const float*, float*) override { throw std::logic_error("reference prefill = decode"); }
    void moe(const MoeLayerWeights&, const CallCtx&, const float*, const std::uint32_t*, const float*, float*) override {
        throw std::logic_error("reference prefill = decode");
    }
    void dense(const Mlp&, const CallCtx&, const float*, unsigned, float*) override { throw std::logic_error("reference prefill = decode"); }
};

// Placeholder for Options::external_exchange until the caller's set_exchange: any use is an error.
class MissingExchange final : public Exchange {
public:
    void reduce(float*, unsigned, hipStream_t) override { throw std::logic_error("external exchange not installed (set_exchange)"); }
    void argmax(float*, std::uint32_t*, const unsigned*, unsigned, hipStream_t) override { throw std::logic_error("external exchange not installed (set_exchange)"); }
};

class LocalExchange final : public Exchange {
public:
    void reduce(float*, unsigned, hipStream_t) override {}
    void argmax(float*, std::uint32_t*, const unsigned*, unsigned, hipStream_t) override {}  // the caller checks its own flag
    void merge(MergeRow*, unsigned, MergeCtl&, hipStream_t) override {}  // one rank: already merged
};

// TP2 over the communicator: send this rank's partial, receive the peer's, y = p0 + p1 in rank order on both ranks.
// Communicator framing remains unchanged. The core owns the slot leases and
// their events; this backend supplies stream operations and the existing copies.
struct CommStagingRuntime {
    using Stream = hipStream_t;
    using Event = hipEvent_t;
    float*& storage;
    unsigned& capacity;
    unsigned depth;
    hipStream_t stream = nullptr;
    void destroy(Event event) { if (event) (void)hipEventDestroy(event); }
    void init(Event& source, Event& remote, Stream s) {
        if (!source) hip_ok(hipEventCreateWithFlags(&source, hipEventDisableTiming), "prefill source event");
        if (!remote) {
            hip_ok(hipEventCreateWithFlags(&remote, hipEventDisableTiming), "prefill remote event");
            hip_ok(hipEventRecord(remote, s), "prefill initial remote lifetime");
        }
        stream = s;
    }
    void wait_source(Event source, Stream s) {
        hip_ok(hipStreamWaitEvent(s, source, 0), "prefill source lifetime");
    }
    void reuse(Event source, Event, Stream s) {
        wait_source(source, s);
        // start_async enqueues remote_last_use on its H2D stream, as before.
    }
    void* remote(unsigned slot, unsigned offset) {
        // The first two views retain today's disjoint half regions and bytes.
        const std::size_t row = depth == 2 ? offset : std::size_t{slot} * capacity;
        return storage + row * kHidden;
    }
    void copy(void* local, void* target, std::size_t bytes, Event remote_event) {
        hip_ok(hipStreamWaitEvent(stream, remote_event, 0), "prefill staged slot lifetime");
        const std::size_t n4 = bytes / sizeof(float4);
        STRIX_HIP_LAUNCH(Rdna3Layout, stage_copy_kernel<<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(local), static_cast<float4*>(target), n4));
        hip_ok(hipGetLastError(), "prefill stage copy");
    }
    void record_source(Event source, Stream s, bool staged) {
        hip_ok(hipEventRecord(source, s), staged ? "prefill staged source lifetime" : "prefill fallback source lifetime");
    }
    void record_remote(Event remote, Stream s) {
        hip_ok(hipEventRecord(remote, s), "prefill remote last use");
    }
};
using CommBackend = xport::CommunicatorBackend<dist::Communicator, CommStagingRuntime, dist::Tag>;
using CommStagingOps = xport::BackendStagingOps<CommBackend>;
struct CommStagingTraits : glm::xfer::GlmTraits { using Tag = dist::Tag; };
using CommStaging = xport::Channel<CommStagingTraits>::Staging<CommStagingOps>;

class CommExchange final : public Exchange {
public:
    CommExchange(dist::Communicator& comm, std::uint32_t rank, unsigned max_rows)
        : comm_(comm), rank_(rank), capacity_(max_rows), slots_(xport::staging_slots(CommStagingTraits::kStagingSlots)),
          remote_(dalloc<float>(static_cast<std::size_t>(max_rows) * kHidden * (slots_ == 2 ? 1 : slots_))),
          staging_runtime_{remote_, capacity_, slots_}, staging_backend_{comm_, staging_runtime_}, staging_ops_{staging_backend_}, staging_channel_(staging_ops_, slots_, xport::staging_trace_enabled()),
          am_l_(dalloc<std::uint64_t>(max_rows)), am_r_(dalloc<std::uint64_t>(max_rows)),
          merge_l_(dalloc<std::uint8_t>(kMergeBytes)), merge_r_(dalloc<std::uint8_t>(kMergeBytes)) {}
    ~CommExchange() override {
        if (xport::staging_trace_enabled()) {
            const auto& c = staging_channel_.counters();
            std::fprintf(stderr, "xport prefill bytes=%llu copied=%llu messages=%llu reuse_dependencies=%llu\n",
                static_cast<unsigned long long>(c.bytes), static_cast<unsigned long long>(c.staging_bytes),
                static_cast<unsigned long long>(c.exchanges), static_cast<unsigned long long>(c.reuse_dependencies));
        }
        (void)hipFree(remote_);
        (void)hipFree(am_l_);
        (void)hipFree(am_r_);
        (void)hipFree(merge_l_);
        (void)hipFree(merge_r_);
    }
    void resize_rows(unsigned rows) {
        if (rows == capacity_) return;
        hip_ok(hipDeviceSynchronize(), "exchange resize sync");
        (void)hipFree(remote_);
        (void)hipFree(am_l_);
        (void)hipFree(am_r_);
        remote_ = nullptr; am_l_ = am_r_ = nullptr;
        remote_ = dalloc<float>(static_cast<std::size_t>(rows) * kHidden * (slots_ == 2 ? 1 : slots_));
        am_l_ = dalloc<std::uint64_t>(rows);
        am_r_ = dalloc<std::uint64_t>(rows);
        capacity_ = rows;
    }
    void reduce(float* p, unsigned rows, hipStream_t s) override {
        dist::Tag tag;
        tag.kind = static_cast<std::uint32_t>(dist::TagKind::half_sum);
        tag.request = seq_++;
        const std::size_t n = static_cast<std::size_t>(rows) * kHidden;
        const std::size_t bytes = n * sizeof(float);
        comm_.set_next_direct_hint(bytes);
        comm_.exchange(s, p, remote_, bytes, tag);
        const float* p0 = rank_ == 0 ? p : remote_;
        const float* p1 = rank_ == 0 ? remote_ : p;
        STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::contiguous_kernel<256><<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(n, core::pointwise::NativeAdd{p0, p1, p}));
        hip_ok(hipGetLastError(), "sum2");
    }
    void start_reduce(float* p, unsigned rows, hipStream_t s) override {
        start_reduce_region(p, rows, 0, -1, s);
    }
    // STRIX_GLM_PF_STAGED: staged and chunked framings do not interoperate, so both ranks vote once (whatever their
    // environment) before the first pipelined layer and use the staging views only if both offer them.
    void agree_staged(hipStream_t s, bool async_start) {
        if (staged_vote_ >= 0) return;
        const std::size_t probe = static_cast<std::size_t>(capacity_ / 2U + 1U) * kHidden * sizeof(float);
        const std::uint64_t mine = async_start && pf_staged_enabled() && comm_.send_staging(std::min(probe, comm_.max_bytes())) != nullptr ? 1U : 0U;
        std::uint64_t peer = 0;
        dist::Tag tag;
        tag.kind = static_cast<std::uint32_t>(dist::TagKind::control);
        tag.request = seq_++;
        hip_ok(hipMemcpyAsync(am_l_, &mine, sizeof(mine), hipMemcpyHostToDevice, s), "staged vote");
        comm_.exchange(s, am_l_, am_r_, sizeof(mine), tag);
        hip_ok(hipMemcpyAsync(&peer, am_r_, sizeof(peer), hipMemcpyDeviceToHost, s), "staged vote peer");
        hip_ok(hipStreamSynchronize(s), "staged vote sync");
        staged_vote_ = mine == 1U && peer == 1U ? 1 : 0;
        std::fprintf(stderr, "rank %u prefill exchange: %s (local %u, peer %u)\n", rank_,
                     staged_vote_ == 1 ? "staging views" : "chunked copies", static_cast<unsigned>(mine), static_cast<unsigned>(peer));
    }
    // Producer buffers still have two halves; their latest ticket carries the
    // source lifetime independently of the number of channel staging slots.
    void wait_source(unsigned half, hipStream_t s) {
        if (source_pending_[half]) {
            staging_channel_.wait_source(source_fence_[half], s);
            source_pending_[half] = false;
        }
    }
    void start_reduce_region(float* p, unsigned rows, unsigned offset, int half, hipStream_t s) {
        if (pending_part_ != nullptr) throw std::logic_error("prefill reduction already in flight");
        if (held_) throw std::logic_error("prefill pair still held (release_pair before the next start)");
        dist::Tag tag;
        tag.kind = static_cast<std::uint32_t>(dist::TagKind::half_sum);
        tag.request = seq_++;
        const std::size_t bytes = static_cast<std::size_t>(rows) * kHidden * sizeof(float);
        const unsigned preferred = slots_ == 2 ? (half >= 0 ? static_cast<unsigned>(half) : 0U) : next_slot_++ % slots_;
        auto view = staging_channel_.staging(p, offset, s, preferred);
        pending_ticket_ = staging_channel_.post(tag, view, bytes, CommStagingOps::How{half >= 0 && staged_vote_ == 1, half >= 0});
        if (half >= 0) {
            source_fence_[half] = staging_channel_.source_fence(pending_ticket_);
            source_pending_[half] = true;
        }
        pending_part_ = p;
        pending_rows_ = rows;
    }
    void finish_reduce(hipStream_t s) override {
        float* p = pending_part_;
        const std::size_t n = static_cast<std::size_t>(pending_rows_) * kHidden;
        const float *p0 = nullptr, *p1 = nullptr;
        finish_reduce_pair(s, &p0, &p1);
        STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::contiguous_kernel<256><<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(n, core::pointwise::NativeAdd{p0, p1, p}));
        hip_ok(hipGetLastError(), "sum2 prefill pipeline");
        release_pair(s);
    }
    // SUMEXP retains the lease until the fused consumer has been enqueued.
    void finish_reduce_pair(hipStream_t s, const float** p0, const float** p1) {
        if (pending_part_ == nullptr) throw std::logic_error("prefill reduction not in flight");
        if (held_) throw std::logic_error("prefill pair already held");
        const float* p = pending_part_;
        pending_part_ = nullptr;
        const float* r;
        const auto view = staging_channel_.wait(pending_ticket_, s);
        r = static_cast<const float*>(view.remote);
        held_ = true;
        held_ticket_ = pending_ticket_;
        xport::rank_pair(rank_, p, r, p0, p1);
    }
    void release_pair(hipStream_t s) {
        if (!held_) throw std::logic_error("prefill pair not held");
        held_ = false;
        staging_channel_.release(held_ticket_, s);
    }
    void complete(hipStream_t s) override {
        if (held_) release_pair(s);
        if (pending_part_ != nullptr) finish_reduce(s);
    }
    void argmax(float* value, std::uint32_t* id, const unsigned* nonfinite, unsigned rows, hipStream_t s) override {
        std::vector<float> v(rows);
        std::vector<std::uint32_t> i(rows);
        std::vector<std::uint64_t> packed(rows), peer(rows);
        unsigned bad = 0;
        hip_ok(hipMemcpyAsync(v.data(), value, rows * 4, hipMemcpyDeviceToHost, s), "am v");
        hip_ok(hipMemcpyAsync(i.data(), id, rows * 4, hipMemcpyDeviceToHost, s), "am i");
        if (nonfinite != nullptr) hip_ok(hipMemcpyAsync(&bad, nonfinite, 4, hipMemcpyDeviceToHost, s), "am flag");
        hip_ok(hipStreamSynchronize(s), "am sync");
        for (unsigned r = 0; r < rows; ++r) {
            std::uint32_t vb;
            std::memcpy(&vb, &v[r], 4);
            if (bad != 0) i[r] = strix::pair::kNonFiniteId;  // the status rides in the collective (both ranks fail together)
            packed[r] = strix::pair::argmax_pack(vb, i[r], bad != 0);
        }
        hip_ok(hipMemcpy(am_l_, packed.data(), rows * 8, hipMemcpyHostToDevice), "am up");
        dist::Tag tag;
        tag.kind = static_cast<std::uint32_t>(dist::TagKind::argmax);
        tag.request = seq_++;
        comm_.set_next_direct_hint(0);
        comm_.exchange(s, am_l_, am_r_, rows * 8, tag);
        hip_ok(hipMemcpyAsync(peer.data(), am_r_, rows * 8, hipMemcpyDeviceToHost, s), "am down");
        hip_ok(hipStreamSynchronize(s), "am sync2");
        for (unsigned r = 0; r < rows; ++r) {
            float pv;
            const auto pb = static_cast<std::uint32_t>(peer[r]);
            std::memcpy(&pv, &pb, 4);
            const auto pi = static_cast<std::uint32_t>(peer[r] >> 32U);
            if (strix::pair::argmax_take_peer(v[r], i[r], pv, pi)) {  // R18: larger value, ties -> lower id; non-finite sticky
                v[r] = pv;
                i[r] = pi;
            }
        }
        hip_ok(hipMemcpy(value, v.data(), rows * 4, hipMemcpyHostToDevice), "am v up");
        hip_ok(hipMemcpy(id, i.data(), rows * 4, hipMemcpyHostToDevice), "am i up");
    }
    // One exchange for the head results of all slots in this forward.
    void merge(MergeRow* rows, unsigned n, MergeCtl& ctl, hipStream_t s) override {
        merge_batch({rows, n}, {&ctl, 1}, {&n, 1}, s);
    }
    void merge_batch(std::span<MergeRow> rows, std::span<MergeCtl> controls,
                     std::span<const unsigned> ends, hipStream_t s) override {
        const auto exchange = [&](std::span<const std::byte> mine, std::span<std::byte> peer) {
                hip_ok(hipMemcpy(merge_l_, mine.data(), mine.size(), hipMemcpyHostToDevice), "merge up");
                dist::Tag tag;
                tag.kind = static_cast<std::uint32_t>(dist::TagKind::argmax);
                tag.request = seq_++;
                comm_.set_next_direct_hint(0);
                comm_.exchange(s, merge_l_, merge_r_, mine.size(), tag);
                hip_ok(hipMemcpyAsync(peer.data(), merge_r_, peer.size(), hipMemcpyDeviceToHost, s), "merge down");
                hip_ok(hipStreamSynchronize(s), "merge sync");
        };
        const auto merge = [&](auto mine, auto& ctl, auto peer, const auto& pc) {
            spec::merge_rank_order(mine, ctl, peer, pc, rank_);
        };
        pair::exchange_segmented_merge(rows, controls, ends, exchange, merge);
    }

private:
    dist::Communicator& comm_;
    std::uint32_t rank_;
    unsigned capacity_;
    unsigned slots_;
    unsigned next_slot_ = 0;
    float* remote_;
    CommStagingRuntime staging_runtime_;
    CommBackend staging_backend_;
    CommStagingOps staging_ops_;
    CommStaging staging_channel_;
    CommStaging::Ticket pending_ticket_{}, held_ticket_{};
    CommStaging::SourceFence source_fence_[2]{};
    static constexpr std::size_t kMergeBytes = pair::segmented_merge_bytes<exec::kCohortTableMaxRows, MergeRow, MergeCtl>;
    std::uint64_t *am_l_, *am_r_;
    std::uint8_t *merge_l_, *merge_r_;
    std::uint64_t seq_ = 0;
    float* pending_part_ = nullptr;
    unsigned pending_rows_ = 0;
    bool source_pending_[2] = {};
    int staged_vote_ = -1;  // -1 not yet agreed, 0 chunked copies, 1 staging views (both ranks)
    bool held_ = false;  // the consumer holds a ticket until release_pair
};

}  // namespace

void Exchange::merge(MergeRow*, unsigned, MergeCtl&, hipStream_t) {
    throw std::logic_error("this Exchange does not implement the speculative merge (design notes section 2)");
}

void Exchange::merge_batch(std::span<MergeRow> rows, std::span<MergeCtl> controls,
                           std::span<const unsigned> ends, hipStream_t s) {
    unsigned begin = 0;
    for (std::size_t i = 0; i < ends.size(); ++i) {
        auto slice = rows.subspan(begin, ends[i] - begin);
        merge(slice.data(), static_cast<unsigned>(slice.size()), controls[i], s);
        begin = ends[i];
    }
}


std::shared_ptr<PrefillPath> reference_prefill() { return std::make_shared<ReferencePrefill>(); }
std::shared_ptr<Exchange> local_exchange() { return std::make_shared<LocalExchange>(); }

namespace {
std::atomic<int> g_xb_publish{-1};
}  // namespace
void set_decode_producer_publish(int mode) { g_xb_publish.store(mode, std::memory_order_relaxed); }

Engine::Impl::Impl(Options o, dist::Communicator* c, const pair::TpBinding* stage)
    : opt([&] {
          if (stage) {
              pair::check_tp_stage(*stage, kLayers, reference_world);
              if (o.layers != kLayers || o.mtp || o.spec || o.external_exchange || c == nullptr)
                  throw std::invalid_argument("GLM grouped decode requires the full model plan, an internal pair and MTP/spec off");
              o.rank = stage->rank;
              o.world = stage->world;
          }
          return std::move(o);
      }()),
      resident(stage ? *stage : pair::TpBinding{opt.rank, opt.world, 0, opt.layers, false, true}),
      comm(c), pack(opt.model_dir), lib(pack, opt.raw_linears) {
    const char* shard_env = ::strix::levers::raw("STRIX_GLM_KV_SHARD");
    const std::string shard_policy = shard_env == nullptr ? "0" : shard_env;
    if (shard_policy != "0" && shard_policy != "1" && shard_policy != "auto")
        throw std::invalid_argument("STRIX_GLM_KV_SHARD must be 0, 1 or auto");
    kv_shard_auto = shard_policy == "auto";
    const bool shard_requested = shard_policy == "1";
    if (shard_requested && !opt.kv_shard_fast)
        throw std::invalid_argument("STRIX_GLM_KV_SHARD=1 is a FAST identity: the tier (Options::kv_shard_fast) does not admit it");
    if (shard_requested || kv_shard_auto) {
        if (resident.grouped || opt.world != 2 || opt.rank > 1 || opt.slots != 1 || opt.spec || opt.mtp ||
            opt.external_exchange || c == nullptr || opt.pf_pipeline != 1)
            throw std::invalid_argument("STRIX_GLM_KV_SHARD: draft TP2 plain decode only; requires communicator, one slot, MTP/spec OFF, pipeline 1");
        (void)kvshard::storage_tokens(opt.capacity);
        if (shard_requested) kv_shard = std::make_unique<KvShard>(*c, opt.rank);
    }
    opt.pf_pipeline = xfer::prefill_pipeline(opt.pf_pipeline, ::strix::levers::raw("STRIX_GLM_PF_PIPELINE"));
    if ((kv_shard || kv_shard_auto) && opt.pf_pipeline != 1) throw std::invalid_argument("kvshard: prefill pipeline 1 required");
    // STRIX_GLM_PF_SEQPAR: auto (default) | 1 | 0. auto = on for ordinary TP2 replicated attention ownership on host
    // transports, off (declined, legacy communicator path) for TP1, external exchange, KV-shard policy, or an open
    // direct DeviceExchange (usb4gpu); 1 forces SeqparExchange on an eligible TP2 communicator.
    const bool direct_exchange = c != nullptr && c->device_exchange() != nullptr;
    const auto seqpar_mode = profile::resolve_pair_collective(kOwnerNorm, true, false);
    const bool seqpar_eligible = opt.world == 2 && opt.rank <= 1 && c != nullptr && !opt.external_exchange &&
                                 !kv_shard && !kv_shard_auto;
    pf_seqpar = admit_seqpar_prefill(seqpar_mode, seqpar_eligible, direct_exchange,
        "glm seqpar: requires TP2 communicator and ordinary attention cache ownership");
    pf_seqpar_auto_eligible = seqpar_mode == profile::PairCollectiveMode::automatic && seqpar_eligible && !direct_exchange;
    if (const char* value = ::strix::levers::raw("STRIX_GLM_PF_STREAMS")) pf_streams = xfer::seqpar_compute_streams(value);
    if (pf_streams == 1 && !pf_seqpar)
        throw std::invalid_argument("STRIX_GLM_PF_STREAMS=1 requires seqpar TP2 prefill");
    if (seqpar_mode == profile::PairCollectiveMode::automatic && (!seqpar_eligible || direct_exchange) && opt.world == 2)
        std::fprintf(stderr, "glm prefill seqpar auto declined: %s; legacy path\n",
                     kv_shard || kv_shard_auto ? "kv-shard policy"
                     : opt.external_exchange   ? "external exchange"
                     : direct_exchange         ? "direct DeviceExchange"
                                               : "no TP2 communicator");
    if (opt.world != 1 && opt.world != reference_world) throw std::invalid_argument("world must be 1 or the reference TP width");
    if (opt.rank >= opt.world || (opt.world == reference_world && comm &&
                                  (comm->group().world != opt.world || comm->group().rank != opt.rank)))
        throw std::invalid_argument("GLM needs a matching TP rank and communicator");
    // STRIX_GLM_LOAD_TEST=1: one rank's slice loaded without a peer (load timing only; any forward throws).
    load_test = opt.world == 2 && comm == nullptr && ::strix::levers::raw("STRIX_GLM_LOAD_TEST") != nullptr &&
                std::string(::strix::levers::raw("STRIX_GLM_LOAD_TEST")) == "1";
    if (opt.world == 2 && comm == nullptr && !load_test && !opt.external_exchange)
        throw std::invalid_argument("world 2 needs a communicator (or Options::external_exchange + set_exchange)");
    // The packed prefill wire exists only inside the sequence-parallel exchange: a process that can never install it
    // refuses the switch instead of running FP32 under a packed receipt (rank_defaults::prefill_seqpar_decline is the
    // resolver's form of the same rule; a single prefill path without the pipeline declines per install, logged).
    if ((prefill_wire_bf16() || prefill_wire_int8()) && !load_test && (!(pf_seqpar || pf_seqpar_auto_eligible) || opt.max_rows < 2))
        throw std::invalid_argument(std::string(prefill_wire_int8() ? "STRIX_TP2_WIRE_INT8=1" : "STRIX_GLM_PF_WIRE_BF16=1") +
            " needs the TP2 sequence-parallel prefill exchange (" +
            (opt.max_rows < 2 ? "max_rows < 2" : opt.world != 2 ? "requires TP2" : opt.external_exchange ? "external exchange" :
             kv_shard || kv_shard_auto ? "kv-shard policy" : c == nullptr ? "no TP2 communicator" :
             direct_exchange ? "direct DeviceExchange (set STRIX_GLM_PF_SEQPAR=1 to force)" : "STRIX_GLM_PF_SEQPAR=0") + ")");
    if (opt.capacity % kKpool != 0) throw std::invalid_argument("capacity must be a multiple of 4");
    if (const char* env = ::strix::levers::raw("STRIX_GLM_IDENTITY")) {
        const std::string mode(env);
        if (mode == "r1") identity = IdentityMode::kR1;
        else if (mode == "r1b") identity = IdentityMode::kR1b;
        else if (mode == "r1b-all") identity = IdentityMode::kR1bAll;
        else throw std::invalid_argument("STRIX_GLM_IDENTITY must be r1|r1b|r1b-all");
    }
    (void)identity_mode_name(identity);  // Reject invalid Options enum values as well.
    r1b = identity != IdentityMode::kR1;
    strix::glm::r1b::set_active(r1b);  // KDA seams follow generated forwards; prefill scopes R1.
    kda_heads = kKdaHeads / opt.world;
    mla_heads = kMlaHeads / opt.world;
    expert_i = strix::plan::uniform_rank_cut(kExpertI, opt.world);
    dense_i = kDenseI / opt.world;
    vocab_n = kVocab / opt.world;
    vocab0 = opt.rank * vocab_n;
    const char* attn_env = ::strix::levers::raw("STRIX_GLM_ATTN");
    if ((kv_shard || kv_shard_auto) && attn_env != nullptr && std::string(attn_env) == "ref")
        throw std::invalid_argument("kvshard: fast attention seam required");
    if (attn_env != nullptr && std::string(attn_env) == "ref") attn = std::make_shared<DefaultAttn>(scr);
    else attn = fast_attention(kda_heads, mla_heads, opt.capacity);
    moe = moe_fast ? fast_moe() : std::make_shared<DefaultMoe>(scr);
    if (opt.prefill_iu4) {
        if (!moe_fast || !pf::exact_moe::iu4::built() || opt.layers <= kPrefillIu4Layer ||
            model_fast_i4 || kv_shard || kv_shard_auto || !pf::wmma_x::enabled())
            throw std::invalid_argument("STRIX_GLM_PF_IU4=1 needs the HIP pair grouped IU4 build, the full EXL3 trunk, "
                                        "replicated KV and STRIX_GLM_PF_WMMA=1");
        const auto variant = pf::exact_moe::selected_variant(opt.max_rows);
        if ((variant != 11U && variant != 14U) || !pf::exact_moe::device_plan(opt.max_rows))
            throw std::invalid_argument("STRIX_GLM_PF_IU4=1 needs the V11/V14 device-planned routed prefill");
    }
    if (model_fast_i4) {
        const char* why = nullptr;
        if (!moe_fast) why = "needs --world 2 and the MoE kernels (STRIX_GLM_MOE=ref refused)";
        else if (!glm::pf::exact_moe::iu4::built() || !moe::fast_i4_built()) why = "this build has no IU4 / W4A16 core (shared stored INT4 core)";
        else if (::strix::levers::raw("STRIX_GLM_PF_IU4") != nullptr && std::string(::strix::levers::raw("STRIX_GLM_PF_IU4")) == "1")
            why = "replaces STRIX_GLM_PF_IU4=1 (the duplicate-copy opt-in): unset it";
        else if (kv_shard || kv_shard_auto) why = "is not qualified with STRIX_GLM_KV_SHARD";
        if (why) throw std::invalid_argument(std::string("STRIX_GLM_MODEL_FORMAT=fast_i4 ") + why);
        std::printf("glm model format: fast_i4 (routed INT4 g64 stored, scope %s, EXL3 MoE ordinals mask 0x%llx, scale %s; "
                    "W4A4 prefill / W4A16 decode; lossy)\n", i4_matrices == 3U ? "all" : "gate_up",
                    static_cast<unsigned long long>(i4_policy.source_mask),
                    i4_scale_rule == strix::core::iu4_scale_rule_legacy ? "legacy" : "fast_full");
    }
    xch = opt.world == 1 || load_test ? local_exchange()
          : opt.external_exchange   ? std::shared_ptr<Exchange>(std::make_shared<MissingExchange>())
                                    : std::shared_ptr<Exchange>(std::make_shared<CommExchange>(*comm, opt.rank, std::max(8U, opt.exchange_rows ? opt.exchange_rows : opt.max_rows)));  // decode / verify calls carry up to 8 rows
    fallback_xch = xch;
    opt.decode_xfer = resolve_decode_xfer(opt.decode_xfer, direct_exchange, ::strix::levers::raw("STRIX_GLM_DECODE_XCH"),
                                          opt.decode_xfer_explicit);
    // Attention can borrow an idle Channel while TP uses the communicator.
    if (opt.world == 2 && comm != nullptr && !opt.external_exchange && opt.decode_xfer) {
        const unsigned rows = ::strix::serve::pair_forward_graph_enabled()
            ? std::clamp(opt.step_rows, decode_rows, exec::kCohortTableMaxRows) : decode_rows;
        auto decode = std::make_shared<xfer::XferExchange>(comm->transport(), opt.rank, rows);
        if (opt.decode_wire_format != 0U) {
            strix::xport::PairWire wire;
            wire.format = static_cast<strix::xport::ExchangeFormat>(opt.decode_wire_format);
            wire.identity = opt.decode_wire_identity;
            decode->bind_wire(wire);
        }
        if (opt.pair_run_ahead) decode->bind_run_ahead(true);
        decode_xch = std::move(decode);
    } else if (!opt.external_exchange && !load_test) {
        if (opt.decode_wire_format != 0U) {
            const auto fmt = static_cast<strix::xport::ExchangeFormat>(opt.decode_wire_format);
            throw std::invalid_argument(std::string("packed decode wire ") + strix::xport::exchange_format_name(fmt) +
                " requires XferExchange decode routing (" +
                (direct_exchange
                     ? "direct DeviceExchange defaulted decode to comm; set STRIX_GLM_DECODE_XCH=xfer or --decode-xch xfer to force XferExchange"
                     : "decode_xfer is off") + ")");
        }
        if (opt.pair_run_ahead) {
            opt.pair_run_ahead = false;
            static_cast<void>(::strix::profile::record_decline(
                {"pair_run_ahead", "1", "0", ::strix::profile::DeclineOrigin::conflict, {},
                 direct_exchange ? "direct DeviceExchange routes decode without XferExchange" : "decode_xfer is off"},
                std::cerr));
        }
    }
    if (kv_shard) bind_shard_exchange();
    pf = reference_prefill();
}

bool Engine::Impl::xb_publish_on() const {
    const int forced = g_xb_publish.load(std::memory_order_relaxed);
    return forced < 0 ? xb_publish_env : forced != 0;
}

void Engine::Impl::enqueue_mtp_concat(unsigned rows) {
    STRIX_HIP_LAUNCH(Rdna3Layout, cat2_kernel<<<dim3(kHidden / 256, rows), 256, 0, stream>>>(m_en, m_hn, m_cat));
}

void Engine::Impl::enqueue_mtp_confidence(const float* row_logits, unsigned window) {
    STRIX_HIP_LAUNCH(Rdna3Layout, lse_kernel<<<1, 256, 0, stream>>>(row_logits, vocab_n, m_mz + 2U * window));
}

void Engine::Impl::bind_shard_exchange() {
    auto shared = opt.decode_xfer ? std::dynamic_pointer_cast<xfer::XferExchange>(decode_xch)
                                 : std::make_shared<xfer::XferExchange>(comm->transport(), opt.rank, 8U);
    if (!shared) throw std::logic_error("kvshard: attention Channel required");
    shared->reserve_attention_bytes(kvshard::decode_capacity(opt.capacity));
    kv_shard->bind_exchange(std::move(shared), opt.decode_xfer);
}

void Engine::Impl::load_hc(LayerW& w, unsigned l) {
    for (int s = 0; s < 2; ++s) {
        HcSite& h = s == 0 ? w.hc_attn : w.hc_ffn;
        const std::string n = L(l) + (s == 0 ? "hc_attn_" : "hc_ffn_");
        if (lib.dtype(n + "fn") != "F32") throw std::runtime_error("hc fn must be F32 (identity): " + n + "fn");
        h.fn = static_cast<float*>(lib.upload_rows(n + "fn"));
        h.base = static_cast<float*>(lib.upload_rows(n + "base"));
        h.scale = static_cast<float*>(lib.upload_rows(n + "scale"));
    }
}

// STRIX_GLM_PF_HC_BANK=1: narrow every mHC site's FP32 fn once into a resident FP16 image for the explicit prompt mHC
// WMMA projection (the FP32 fn stay; same operands and bits as the per-CTA narrowing). Admitted after the planned load
// against the free device memory like the other later owners; any decline keeps the per-CTA narrowing source.
void Engine::Impl::bind_hc_bank() {
    namespace cb = strix::hc::coeff_bank;
    if (!opt.prefill_hc_bank) return;
    constexpr std::uint64_t elements = std::uint64_t{kHcMix} * kHc * kHidden;
    std::vector<cb::Source> sources;
    for (const auto& lw : layers) {
        if (lw.mtp) continue;
        for (const HcSite* h : {&lw.hc_attn, &lw.hc_ffn})
            if (h->fn != nullptr) sources.push_back({h->fn, elements});
    }
    const auto t0 = Clock::now();
    const cb::Plan bank_plan = cb::plan(sources);
    std::size_t free_bytes = 0, total_bytes = 0;
    if (hipMemGetInfo(&free_bytes, &total_bytes) != hipSuccess) {
        (void)hipGetLastError();
        free_bytes = 0;
    }
    cb::Outcome outcome = cb::admit(true, opt.prefill_hc_wmma, bank_plan, free_bytes);
    if (outcome == cb::Outcome::on && hipMalloc(&hc_bank_arena.ptr, bank_plan.bytes) != hipSuccess) {
        (void)hipGetLastError();
        hc_bank_arena.ptr = nullptr;
        outcome = cb::Outcome::allocation;
    }
    if (outcome != cb::Outcome::on) {
        std::printf("rank %u: prefill mHC bank %s (sites %zu, %llu bytes; %s)\n", opt.rank, cb::outcome_text(outcome).data(),
                    sources.size(), static_cast<unsigned long long>(bank_plan.bytes), bank_plan.ok() ? "fp32 narrowing kept" : bank_plan.error.c_str());
        std::fflush(stdout);
        return;
    }
    hc_bank.prepare(bank_plan, hc_bank_arena.ptr, [&](const void* f32, void* f16, std::uint64_t n) {
        core::hc::prompt_wmma::narrow_bank(static_cast<const float*>(f32), static_cast<std::uint16_t*>(f16), n, stream);
        hip_ok(hipGetLastError(), "glm hc bank narrow");
    });
    hip_ok(hipStreamSynchronize(stream), "glm hc bank sync");
    std::size_t bound = 0;
    for (auto& lw : layers) {
        if (lw.mtp) continue;
        for (HcSite* h : {&lw.hc_attn, &lw.hc_ffn}) {
            h->fn16 = h->fn != nullptr ? hc_bank.find(h->fn, elements) : nullptr;
            if (h->fn != nullptr && h->fn16 == nullptr) throw std::logic_error("glm hc bank: a planned site has no slot");
            bound += h->fn16 != nullptr ? 1U : 0U;
        }
    }
    std::printf("rank %u: prefill mHC bank on (%s; sites %zu, slots %zu, %llu bytes resident, fp32 %llu bytes kept, setup %.2f ms)\n",
                opt.rank, cb::kResidencyIdentity.data(), bound, hc_bank.slots(), static_cast<unsigned long long>(hc_bank.bytes()),
                static_cast<unsigned long long>(bank_plan.source_bytes),
                std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    std::fflush(stdout);
}

// STRIX_GLM_DECODE_SP4: place this rank's slices of the transcoded SP4 pack beside the trellis image and bind them to the
// attention linears. Declines to the trellis incumbent, with a receipt line, whenever the pack is absent, not the pinned
// one, lacks a tensor in the expected geometry or the device has no room for it; nothing is half bound. Runs after the
// planned load (its parity check covers the trellis allocations only).
// ---- STRIX_HYBRID_ROT_LUT_PACK: this rank's vocabulary slice of the overlay's head (shared contract and launch) --------
// Every refusal is a strix-decline/v1 record of the shared contract; the trellis head then serves every pass.
// Staged, agreed, then committed: the overlay head is loaded beside the trellis head, the two ranks exchange its identity
// (pack content digest, role, arithmetic, window) and run the shared pure decision (hybrid_rot_lut_agreement.hpp), and
// only a commit on both ranks releases the trellis head. A decline on either rank frees the staged head on both; a
// content or role mismatch fails the load on both. The memory ledger counts the staged head (plan.swap_peak).
// Residency (weight::hybrid_rot_lut::Residency): only this rank's vocabulary rows [vocab0, +vocab_n) of the pack head
// are uploaded (the trellis head is the same out-slice), and a head labelled `head` serves every pass, so the trellis
// head is released once the overlay window is verified: the overlay replaces it instead of sitting next to it. A
// drafter-labelled head serves the draft pass only and the trellis head stays for the target passes.
void Engine::Impl::bind_hybrid_rot_lut() {
    namespace hy = ::strix::weight::hybrid_rot_lut;
    if (lib.planning()) return;
    const hy::Request& request = hy::process_request();
    if (!request.on()) return;
    const std::string regime = ::strix::profile::decline_regime("load", 0U, 0U, {}, opt.rank);
    const bool pair = opt.world == 2;
    const bool can_vote = pair && comm != nullptr && !opt.external_exchange && !load_test;
    const auto drop_staged = [&] {
        hybrid = {};  // frees the overlay head and input packs; the incumbent head was never touched
        hybrid_head = {};
    };
    const auto local_decline = [&](std::string reason) {
        drop_staged();
        static_cast<void>(::strix::profile::record_decline(
            hy::decline_of("head@" + routed325.overlay.summary().tag, ::strix::profile::DeclineOrigin::load, regime, std::move(reason)),
            std::cerr));
    };

    // 1. Stage: the overlay head is resident beside the incumbent head. Nothing is released and no pass uses it yet, so a
    // decline anywhere in the pair can still keep the incumbent head on every rank.
    hy::StagedHead mine;
    mine.rank = opt.rank;
    mine.requested = true;
    mine.routed_tag = routed325.tag;
    try {
        if (head.prepared == nullptr) {
            local_decline("this rank has no resident trellis head to replace");
        } else if (!routed325.overlay.on()) {
            drop_staged();  // Overlay::open declined: its record is written
        } else {
            // The pack was opened once, before the memory plan; its whole-file digest serves the head and the routed banks.
            const hy::RowWindow window{vocab0, vocab_n};
            hybrid = ::strix::hip_rot_lut::HybridDevice::load(routed325.overlay, hy::kIntegerRows, std::cerr, window);
            hybrid_head = hybrid.head_window(kVocab, kHidden, vocab0, vocab_n, std::cerr);
            const std::uint64_t planned = ::strix::hip_rot_lut::HybridDevice::planned_bytes(routed325.overlay, hy::kIntegerRows, window);
            if (!hybrid_head) {
                if (hybrid.on() && hybrid.head() == nullptr)
                    local_decline("the overlay has no resident vocabulary head (pack roles or request roles)");
                else drop_staged();  // head_window wrote its record, or load declined with its own
            } else if (hybrid.device_bytes() > planned) {
                local_decline("the overlay holds " + std::to_string(hybrid.device_bytes()) + " device bytes, more than the " +
                              std::to_string(planned) + " the memory ledger counted for the swap");
            } else {
                const hy::AdmittedSite* site = routed325.overlay.find(hybrid.head()->tensor);
                mine.staged = true;
                mine.role = hybrid_head.role;
                mine.wide = hybrid.wide();
                mine.window_first = vocab0;
                mine.window_count = vocab_n;
                mine.arithmetic = hy::arithmetic_word(routed325.overlay.summary().identity, hybrid.head()->tensor,
                                                      site != nullptr ? site->bits : 0U);
                mine.content = routed325.overlay.content_identity();
            }
        }
    } catch (const std::exception& e) {
        local_decline(std::string("staging the overlay head failed: ") + e.what());
    }

    // 2. Agree: both ranks exchange the staged identity and run the same pure decision before either releases anything.
    hy::Decision decision;
    if (can_vote) {
        const hy::AgreementWords words = hy::encode(mine);
        hy::AgreementWords peer_words{};
        comm->exchange_host({reinterpret_cast<const std::byte*>(words.data()), sizeof(words)},
                            {reinterpret_cast<std::byte*>(peer_words.data()), sizeof(peer_words)},
                            {static_cast<std::uint32_t>(dist::TagKind::raw_slots), 0xFFFFFFFAU, 0});
        hy::StagedHead peer;
        if (!hy::decode(peer_words, peer)) {
            drop_staged();
            throw std::runtime_error("glm: the peer's hybrid head agreement word is invalid");
        }
        decision = hy::decide(mine, peer, kVocab);
    } else if (pair) {
        // Two ranks without a host exchange to agree over (xfer-only exchange, load test): a head one rank might decline
        // alone cannot be admitted. Both ranks make the same choice and keep the incumbent head.
        decision = {hy::Verdict::decline, "a two-rank run needs the host exchange of the startup policy vote to agree on the hybrid head"};
    } else {
        decision = mine.staged ? hy::Decision{hy::Verdict::commit, {}} : hy::Decision{hy::Verdict::decline, "the head was declined"};
    }
    hybrid_identity = decision.verdict == hy::Verdict::commit
                          ? hy::identity_text(mine)
                          : "hybrid-head declined-incumbent routed=" + std::to_string(routed325.tag);
    const std::string reason_text = decision.reason.empty() ? std::string() : " (" + decision.reason + ")";
    std::printf("rank %u: hybrid head agreement %s%s\n", opt.rank, std::string(hy::verdict_name(decision.verdict)).c_str(),
                reason_text.c_str());
    std::fflush(stdout);
    if (decision.verdict == hy::Verdict::refuse) {
        drop_staged();
        throw std::runtime_error("glm: hybrid head agreement refused: " + decision.reason);
    }
    if (decision.verdict != hy::Verdict::commit) {
        // Every rank keeps the incumbent head: a rank that staged frees it, a rank that declined already holds nothing.
        const bool had = static_cast<bool>(hybrid_head);
        drop_staged();
        hybrid_head_id = hybrid.effective_head_identity(request.on() && head.prepared != nullptr, hybrid_head);
        if (had)
            static_cast<void>(::strix::profile::record_decline(
                hy::decline_of("head@" + routed325.overlay.summary().tag, ::strix::profile::DeclineOrigin::load, regime, decision.reason),
                std::cerr));
        return;
    }

    // 3. Commit: the overlay head serves the passes it supersedes, so the trellis head is released.
    hybrid_head_id = hybrid.effective_head_identity(true, hybrid_head);
    const bool release = hy::supersedes(hybrid_head.role);
    const std::uint64_t base_bytes = mem::prepared_bytes(Lib::raw_trellis_bytes(head.raw), std::uint64_t{head.raw.input} * 2U,
                                                         std::uint64_t{head.raw.output} * 2U, 0, STRIX_TRELLIS_WORKSPACE_ALIGNMENT);
    const std::uint64_t released = release ? lib.release_prepared(head) : 0U;
    if (release && released != base_bytes) throw std::logic_error("glm hybrid head: released bytes differ from the trellis head's");
    // raw_linears keeps a raw EXL3 copy of every linear in the arena (glm_lib.hpp linear()); releasing the prepared head
    // does not free it, so the receipt names those bytes instead of reporting the whole trellis head as gone.
    const std::uint64_t raw_kept = release && opt.raw_linears
                                       ? Lib::raw_trellis_bytes(head.raw) + 256U + std::uint64_t{head.raw.input} * 2U + 256U +
                                             std::uint64_t{head.raw.output} * 2U
                                       : 0U;
    hy::Residency residency;
    residency.add(hybrid_head.role, base_bytes, hybrid.device_bytes(), hybrid.device_bytes() + hybrid.trimmed_bytes(), release);
    if (raw_kept != 0U) residency.add(hy::Role::drafter, raw_kept, 0U, 0U, false);  // a surviving incumbent copy: kept, not released
    if (residency.double_resident()) throw std::logic_error("glm hybrid head: a superseded trellis head stayed resident");
    const std::string raw_text =
        raw_kept != 0U ? ", raw EXL3 head copy kept by raw_linears=1: " + std::to_string(raw_kept) + " bytes" : std::string();
    std::printf("rank %u: hybrid rot-lut head on (%s, vocabulary [%u, +%u), serves %s, %.3f GiB resident, trellis head %s%s; "
                "routed experts: see the routed receipt) hybrid_rot_lut residency %s identity [%s]\n", opt.rank, hybrid.tag().c_str(),
                vocab0, vocab_n, std::string(hy::role_name(hybrid_head.role)).c_str(),
                static_cast<double>(hybrid.device_bytes()) / 1073741824.0, release ? "released" : "kept for the target passes",
                raw_text.c_str(), residency.describe().c_str(), hybrid_identity.c_str());
    std::fflush(stdout);
}

// Device bytes the staged overlay head holds beside the incumbent head (HybridDevice::planned_bytes mirrors load()).
std::uint64_t Engine::Impl::hybrid_swap_peak_bytes() const {
    namespace hy = ::strix::weight::hybrid_rot_lut;
    if (!hy::process_request().on() || !routed325.overlay.on()) return 0U;
    return ::strix::hip_rot_lut::HybridDevice::planned_bytes(routed325.overlay, hy::kIntegerRows, hy::RowWindow{vocab0, vocab_n});
}

// The routed replacement, decided on the host before the memory plan (see engine_impl.hpp). A request this build
// cannot serve is refused by name; a pack or tier the contract declines leaves every layer on EXL3 with its record.
void Engine::Impl::open_routed_rot_lut325() {
    namespace hy = ::strix::weight::hybrid_rot_lut;
    namespace gr = glm::hybrid_rot_lut;
    const hy::Request& request = hy::process_request();
    if (!request.on()) return;
    if (request.routed) {
        // Fail closed where another reader of the routed experts needs their EXL3 image.
        const char* why = nullptr;
        if (!moe_fast) why = "needs --world 2 and the MoE kernels (STRIX_GLM_MOE=ref runs prepared EXL3 experts)";
        else if (model_fast_i4) why = "cannot be combined with STRIX_GLM_MODEL_FORMAT=fast_i4";
        else if (opt.prefill_iu4) why = "cannot be combined with STRIX_GLM_PF_IU4=1";
        if (why != nullptr) throw std::invalid_argument(std::string(hy::kRoutedEnv) + "=rot-lut325 " + why);
        routed325.geometry = gr::routed_geometry(kHidden, kExpertI, kExperts, opt.world);
        if (!routed325.geometry.valid() || routed325.geometry.wide.rows != expert_i)
            throw std::invalid_argument(std::string(hy::kRoutedEnv) + "=rot-lut325: this rank's slice of the expert width is not a rot-lut325 bank shape");
    }
    const std::string regime = ::strix::profile::decline_regime("load", 0U, 0U, {}, opt.rank);
    // One open (and one whole-file digest) serves the routed plan and the head: the head stage (bind_hybrid_rot_lut) loads
    // from this overlay, and the memory plan counts its swap peak (hybrid_swap_peak_bytes) before any byte is allocated.
    routed325.overlay = hy::Overlay::open(gr::kFamily, request, regime, std::cerr);
    if (!routed325.overlay.on() || !request.routed) return;
    routed325.plan = gr::plan_routed(routed325.overlay.sites(), kFirstMoe > resident.layer_begin ? kFirstMoe : resident.layer_begin,
                                  resident.layer_end, kMtpLayer, kExperts, kHidden, kExpertI);
    for (const std::string& line : routed325.plan.declines)
        static_cast<void>(::strix::profile::record_decline(
            hy::decline_of("routed-expert@" + routed325.overlay.summary().tag, ::strix::profile::DeclineOrigin::load, regime, line), std::cerr));
    if (routed325.plan.replaced == 0) return;
    std::uint32_t tag = 0x52333235U;
    for (unsigned l = 0; l < routed325.plan.layers.size(); ++l)
        if (routed325.plan.replaces(l)) tag = (tag ^ l) * 16777619U;
    for (const char ch : routed325.overlay.summary().tag) tag = (tag ^ static_cast<std::uint8_t>(ch)) * 16777619U;
    routed325.tag = tag | 1U;
    moe = rot_lut325_moe(moe);
    std::printf("rank %u: rot-lut325 routed experts planned on %u MoE layers (%s, identity %s): %.3f GiB per layer in place of "
                "the EXL3 routed slices, which are not loaded\n", opt.rank, routed325.plan.replaced, routed325.overlay.summary().tag.c_str(),
                std::string(gr::kRoutedIdentity).c_str(), static_cast<double>(routed325.geometry.bank_bytes()) / 1073741824.0);
}

// One replaced layer: no EXL3 routed slice is staged, planned or allocated; one exact allocation holds the rank's
// three banks, assembled from the pack's per-expert entries (gate / up: this rank's output rows; down: this rank's
// input groups). The allocation is the same in the plan and in the load.
void Engine::Impl::load_routed_rot_lut325(LayerW& w, const std::string& m) {
    namespace hy = ::strix::weight::hybrid_rot_lut;
    namespace pair = ::strix::core::rot_lut325;
    const auto& g = routed325.geometry;
    const auto r = static_cast<unsigned>(opt.rank), I = static_cast<unsigned>(expert_i);
    w.moew.experts.assign(kExperts, Mlp{});
    auto* bank = static_cast<std::uint8_t*>(lib.dedicated(g.bank_bytes(), "rot-lut325 routed bank"));
    if (lib.planning()) {
        // The assembly vector below is pageable host memory the memory ledger must admit (whole_max), as the staging is.
        plan.note_host_buffer(glm::hybrid_rot_lut::routed_build_buffer_bytes(g));
        return;
    }
    const auto t0 = Clock::now();
    const auto& sites = routed325.plan.layers.at(w.index);
    std::vector<std::uint8_t> stage(glm::hybrid_rot_lut::routed_build_buffer_bytes(g));  // counted in plan.whole_max
    std::uint64_t whole = 0, exl3_bytes = 0;
    for (unsigned mat = 0; mat < glm::hybrid_rot_lut::kRoutedMatrices; ++mat) {
        const bool wide = mat != 2U;
        const pair::Shape shape = wide ? g.wide : g.down;
        const std::size_t one = shape.bytes() / kExperts;
        for (unsigned e = 0; e < kExperts; ++e) {
            ::strix::weight::rot_lut::PackTiles tiles;
            const hy::AdmittedSite& site = *sites[std::size_t{e} * glm::hybrid_rot_lut::kRoutedMatrices + mat];
            if (const auto status = routed325.overlay.bind_tiles(site, tiles); !status)
                throw std::runtime_error("glm rot-lut325 routed bank: " + status.detail);
            const std::span<std::uint8_t> out{stage.data() + std::size_t{e} * one, one};
            if (wide) pair::window(tiles.view(), 0U, r * I, I, 0U, kHidden / pair::kGroup, shape, out);
            else pair::window(tiles.view(), 0U, 0U, kHidden, r * I / pair::kGroup, I / pair::kGroup, shape, out);
            whole += tiles.tiles.size();
        }
        hip_ok(hipMemcpy(bank + std::size_t{mat} * g.wide.bytes(), stage.data(), shape.bytes(), hipMemcpyHostToDevice),
               "rot-lut325 routed bank upload");
    }
    w.moew.r325 = {bank, bank + g.wide.bytes(), bank + 2U * g.wide.bytes(), I, g.bank_bytes()};
    for (unsigned e = 0; e < kExperts; ++e) {
        const std::string p = m + "experts." + std::to_string(e) + ".";
        exl3_bytes += lib.raw_slice_bytes(p + "gate_proj", true, I) + lib.raw_slice_bytes(p + "up_proj", true, I) +
                lib.raw_slice_bytes(p + "down_proj", false, I);
    }
    routed325.residency.add(hy::Role::routed_expert, exl3_bytes, g.bank_bytes(), whole, true);
    ++routed325.loaded;
    routed325.seconds += std::chrono::duration<double>(Clock::now() - t0).count();
}

// After the load: the receipt, and its check. A replaced layer that still holds an EXL3 routed matrix is double
// residency (the defect the receipt exists to catch) and stops the load.
void Engine::Impl::report_routed_rot_lut325() {
    namespace hy = ::strix::weight::hybrid_rot_lut;
    if (routed325.plan.replaced == 0) return;
    for (const LayerW& w : layers) {
        if (!w.moe || !routed325.plan.replaces(w.index)) continue;
        if (!w.moew.r325.on()) throw std::logic_error("glm rot-lut325 routed bank: a planned layer has no bank");
        const std::string m = L(w.index) + "mlp.";
        for (unsigned e = 0; e < w.moew.experts.size(); ++e) {
            const Mlp& x = w.moew.experts[e];
            const Linear* matrices[3] = {&x.gate, &x.up, &x.down};
            for (unsigned mat = 0; mat < 3U; ++mat)
                if (matrices[mat]->prepared != nullptr || matrices[mat]->raw.trellis != nullptr)
                    routed325.residency.add(hy::Role::routed_expert,
                                         lib.raw_slice_bytes(m + "experts." + std::to_string(e) + "." +
                                                                 std::string(glm::hybrid_rot_lut::kRoutedMatrixNames[mat]),
                                                             mat != 2U, expert_i),
                                         0U, 0U, false);
        }
    }
    std::printf("rank %u: rot-lut325 routed experts on %u MoE layers (%s, identity %s, %.3f GiB resident, EXL3 routed slices "
                "never loaded, bank assembly %.1f s; prefill rows of these layers take the grouped wide-tile MoE seam) "
                "hybrid_rot_lut routed residency %s\n", opt.rank, routed325.loaded, routed325.overlay.summary().tag.c_str(),
                std::string(glm::hybrid_rot_lut::kRoutedIdentity).c_str(),
                static_cast<double>(routed325.residency.overlay_bytes) / 1073741824.0, routed325.seconds, routed325.residency.describe().c_str());
    std::fflush(stdout);
    if (routed325.residency.double_resident())
        throw std::logic_error("glm rot-lut325 routed bank: an EXL3 routed slice stayed resident next to its replacement");
}

void Engine::Impl::bind_sp4_decode() {
    namespace sa = strix::glm::sp4attn;
    namespace w = strix::weight;
    const char* lever = strix::envcfg::text("STRIX_GLM_DECODE_SP4");
    const auto want = sa::parse_request(lever != nullptr ? lever : "");
    if (!want.any()) return;
    const char* baseline_env = strix::envcfg::text("STRIX_GLM_BASELINE");
    const bool baseline = baseline_env != nullptr && std::string(baseline_env) == "1";
    const sa::Dims d{kHidden, kKdaQkv, kQLora, kKvLora, std::uint64_t{kMlaHeads} * kMlaDim, std::uint64_t{kIdxHeads} * kIdxDim, opt.layers, opt.world};
    const char* pe = strix::envcfg::text("STRIX_GLM_SP4_PACK");
    const std::string path = pe != nullptr && *pe != '\0' ? std::string(pe) : opt.model_dir + "/glm-attn.sp4t.pack";
    const char* pin_env = strix::envcfg::text("STRIX_GLM_SP4_PACK_ID");
    const std::string pin = pin_env != nullptr ? pin_env : "";
    // The shared rank-pack rule (strix/weight/sp4_rank_pack.hpp): this rank's needs, the pack facts, one decision.
    const auto needs = sa::needs(want, opt.rank, d, kP, resident.layer_begin, resident.layer_end);
    w::LowbitPack pk;
    std::error_code ec;
    const bool exists = std::filesystem::exists(path, ec);
    const bool opened = exists && static_cast<bool>(w::LowbitPack::inspect(path, pk));
    const sa::PackFacts f = w::sp4_rank::pack_facts(exists, opened, pk, pin, needs, w::kSP4TWeightStorage);
    const std::string id_hex = opened ? sa::hex(pk.identity()) : std::string{};
    const sa::Outcome outcome = sa::decide(want, attn_tierb, baseline, f);
    if (outcome != sa::Outcome::on) {
        std::printf("rank %u: decode-sp4 %s (pack %s)\n", opt.rank, sa::outcome_text(outcome, baseline), path.c_str());
        std::fflush(stdout);
        return;
    }
    const std::uint64_t bytes = w::sp4_rank::arena_bytes(needs);
    if (hipMalloc(&sp4_arena.ptr, bytes) != hipSuccess) {
        (void)hipGetLastError();
        sp4_arena.ptr = nullptr;
        std::printf("rank %u: decode-sp4 declined: no device memory for the %.3f GiB SP4 image (pack %s)\n", opt.rank,
                    static_cast<double>(bytes) / 1073741824.0, path.c_str());
        std::fflush(stdout);
        return;
    }
    std::uint64_t at = 0;
    std::size_t next = 0;  // needs are placed in their order (layer by layer, see sa::needs)
    std::string mapped_name;
    w::MappedBytes mb;
    const auto place = [&](unsigned layer, sa::Site s) {
        const auto& need = needs.at(next++);
        if (need.tensor != sa::tensor_name(kP, layer, s) || need.cut.first != sa::cut_of(s, opt.rank, d).first)
            throw std::logic_error("decode sp4: placement order differs from the needs");
        const auto* e = pk.entry(need.tensor);
        if (need.tensor != mapped_name) {  // q, k, v of a KDA layer are three cuts of one tensor
            if (const auto st = pk.map_tensor(need.tensor, mb); !st)
                throw std::runtime_error("decode sp4: cannot read " + need.tensor + ": " + st.detail);
            mapped_name = need.tensor;
        }
        const std::span<const std::uint8_t> whole(reinterpret_cast<const std::uint8_t*>(mb.bytes.data()), mb.bytes.size());
        std::vector<std::uint8_t> gathered;
        const auto slice_bytes = w::sp4_rank::materialize(need.cut, whole, gathered);
        auto* dst = static_cast<std::uint8_t*>(sp4_arena.ptr) + at;
        hip_ok(hipMemcpy(dst, slice_bytes.data(), slice_bytes.size(), hipMemcpyHostToDevice), "decode sp4 upload");
        at += (slice_bytes.size() + 255U) & ~std::uint64_t{255};
        return w::ResidentMatrixView{std::span<const std::uint8_t>(dst, slice_bytes.size()), w::kSP4TWeightStorage, need.cut.slice_rows(),
                                     need.cut.slice_columns(), w::sp4_slice::row_bytes(need.cut.slice_columns()), false,
                                     static_cast<std::int32_t>(e->sp_header->base)};
    };
    for (unsigned L = resident.layer_begin; L < resident.layer_end; ++L) {
        auto& lw = layers.at(L);
        if (lw.kda != sa::is_kda_layer(L, opt.layers)) throw std::logic_error("decode sp4: layer kind differs from the attention pattern");
        if (lw.kda) {
            lw.kdaw.qkv[0].sp4 = place(L, sa::Site::qkv_q);
            lw.kdaw.qkv[1].sp4 = place(L, sa::Site::qkv_k);
            lw.kdaw.qkv[2].sp4 = place(L, sa::Site::qkv_v);
            lw.kdaw.o.sp4 = place(L, sa::Site::kda_o);
        } else {
            lw.dsaw.q_a.sp4 = place(L, sa::Site::q_a);
            lw.dsaw.kv_a.sp4 = place(L, sa::Site::kv_a);
            lw.dsaw.wq_b.sp4 = place(L, sa::Site::wq_b);
            lw.dsaw.q_b.sp4 = place(L, sa::Site::q_b);
            lw.dsaw.o.sp4 = place(L, sa::Site::dsa_o);
        }
    }
    sp4_attn_on = true;
    std::printf("rank %u: decode-sp4 on (attention; pack %s, identity %s, +%.3f GiB resident next to the trellis image)\n", opt.rank,
                path.c_str(), id_hex.c_str(), static_cast<double>(at) / 1073741824.0);
    std::fflush(stdout);
}

void Engine::Impl::load_dsa(LayerW& w, const std::string& a) {
    const std::uint64_t r = opt.rank, H = mla_heads;
    auto& d = w.dsaw;
    d.heads = mla_heads;
    const bool raw = attn_tierb && !w.mtp;
    d.q_a = raw ? lib.whole_raw(a + "q_a_proj") : lib.whole(a + "q_a_proj");
    d.kv_a = raw ? lib.whole_raw(a + "kv_a_proj_with_mqa") : lib.whole(a + "kv_a_proj_with_mqa");
    d.wq_b = raw ? lib.whole_raw(a + "indexer.wq_b") : lib.whole(a + "indexer.wq_b");
    d.q_b = raw ? lib.out_slice_raw(a + "q_b_proj", r * H * kMlaDim, H * kMlaDim) : lib.out_slice(a + "q_b_proj", r * H * kMlaDim, H * kMlaDim);
    d.o = raw ? lib.in_slice_raw(a + "o_proj", r * H * kMlaDim, H * kMlaDim) : lib.in_slice(a + "o_proj", r * H * kMlaDim, H * kMlaDim);
    d.q_a_norm = static_cast<const std::uint16_t*>(lib.upload_rows(a + "q_a_layernorm.weight"));
    d.kv_a_norm = static_cast<const std::uint16_t*>(lib.upload_rows(a + "kv_a_layernorm.weight"));
    d.kv_b = static_cast<const std::uint16_t*>(lib.upload_rows(a + "kv_b_proj.weight", r * H * 2 * kMlaDim, H * 2 * kMlaDim));
    d.wk = static_cast<const std::uint16_t*>(lib.upload_rows(a + "indexer.wk.weight"));
    d.gate = static_cast<const std::uint16_t*>(lib.upload_rows(a + "indexer.index_kpool_compress_gate"));
    d.weights_proj = static_cast<const std::uint16_t*>(lib.upload_rows(a + "indexer.weights_proj.weight"));
    d.k_norm_w = static_cast<const std::uint16_t*>(lib.upload_rows(a + "indexer.k_norm.weight"));
    d.k_norm_b = static_cast<const std::uint16_t*>(lib.upload_rows(a + "indexer.k_norm.bias"));
    d.ape = static_cast<const float*>(lib.upload_rows(a + "indexer.index_kpool_compress_ape"));
    for (const char* n : {"indexer.wk.weight", "indexer.index_kpool_compress_gate", "indexer.weights_proj.weight", "indexer.k_norm.weight",
                          "indexer.k_norm.bias", "kv_b_proj.weight"})
        if (lib.dtype(a + n) != "F16") throw std::runtime_error(std::string("expected F16: ") + a + n);
    if (lib.dtype(a + "indexer.index_kpool_compress_ape") != "F32") throw std::runtime_error("ape must be F32");
    const std::size_t S = opt.slots, cap = static_cast<std::size_t>(kv_shard ? kvshard::storage_tokens(opt.capacity) : opt.capacity);
    w.dst.cap = opt.capacity;
    w.dst.shard = kv_shard.get();
    w.dst.latent = lib.state<std::uint16_t>(S * cap * kKvLora);
    w.dst.ikey = lib.state<std::uint16_t>(S * cap * kIdxDim);
    w.dst.igate = lib.state<std::uint16_t>(S * cap * kIdxDim);
    w.dst.pooled = lib.state<float>(S * (cap / kKpool) * kIdxDim);
}

const std::uint16_t* Engine::Impl::pack_r1b(const std::uint16_t* w, unsigned n) {
    const int variant = strix::glm::r1b::dense_variant();
    if (load_identity == IdentityMode::kR1 || (variant != 5 && variant != 6 && variant != 7)) return nullptr;
    // Identical load-time condition and lib.buffer allocation in both planning/loading passes.
    auto* packed = lib.buffer<std::uint16_t>(static_cast<std::size_t>(n) * kHidden);
    if (!lib.planning()) {
        strix::glm::r1b::pack_k4096(w, n, packed, stream);
        hip_ok(hipStreamSynchronize(stream), "r1b load pack");
    }
    return packed;
}

void Engine::Impl::load_moe(LayerW& w, const std::string& m) {
    const std::uint64_t r = opt.rank, I = expert_i;
    w.moew.router = static_cast<const std::uint16_t*>(lib.upload_rows(m + "gate.weight"));
    if (lib.dtype(m + "gate.weight") != "F16") throw std::runtime_error("router must be F16: " + m);
    w.moew.router_packed = pack_r1b(w.moew.router, kExperts);
    w.moew.bias = static_cast<const float*>(lib.upload_rows(m + "gate.e_score_correction_bias"));
    auto mlp = [&](const std::string& p) {
        if (moe_fast)  // MoE kernels read the raw file layout: no strix_weights per expert (no 2 MiB granules)
            return Mlp{lib.out_slice_raw(p + "gate_proj", r * I, I), lib.out_slice_raw(p + "up_proj", r * I, I),
                       lib.in_slice_raw(p + "down_proj", r * I, I)};
        return Mlp{lib.out_slice(p + "gate_proj", r * I, I), lib.out_slice(p + "up_proj", r * I, I), lib.in_slice(p + "down_proj", r * I, I)};
    };
    w.moew.experts.reserve(kExperts);
    const bool r325 = routed325.plan.replaces(w.index);  // routed replacement: this layer's EXL3 routed slices are skipped
    const bool i4_layer = i4_layer_at(w.index);
    const bool i4_hit = i4_layer && !lib.planning() && i4pack.has(w.index);
    if (i4_layer)
        lib.i4_routed_begin(std::uint64_t{kExperts} * i4_matrices * (kHidden / 16U) * (I / 16U) * 4U * 32U, i4_hit);
    auto routed = [&](const std::string& p) {  // scope gate_up: the routed down stays a resident EXL3 raw slice
        if (!i4_layer || i4_matrices == 3U) return mlp(p);
        Mlp x;
        x.gate = lib.out_slice_raw(p + "gate_proj", r * I, I);
        x.up = lib.out_slice_raw(p + "up_proj", r * I, I);
        lib.i4_suspend(true);
        x.down = lib.in_slice_raw(p + "down_proj", r * I, I);
        lib.i4_suspend(false);
        return x;
    };
    if (r325) load_routed_rot_lut325(w, m);
    else
        for (unsigned e = 0; e < kExperts; ++e) w.moew.experts.push_back(routed(m + "experts." + std::to_string(e) + "."));
    if (i4_layer) lib.i4_routed_end();
    // A replaced layer runs its shared expert through the LinearRunner (prepared), not the fused raw MoE kernels.
    const std::string sh = m + "shared_experts.";
    w.moew.shared = r325 ? Mlp{lib.out_slice(sh + "gate_proj", r * I, I), lib.out_slice(sh + "up_proj", r * I, I),
                               lib.in_slice(sh + "down_proj", r * I, I)}
                         : mlp(sh);
    if (i4_layer) install_i4(w, i4_hit);
    else if (opt.prefill_iu4 && w.index == kPrefillIu4Layer) install_i4(w, false, true);
    auto* ed = static_cast<Mlp*>(lib.arena(sizeof(Mlp) * kExperts));
    if (!lib.planning()) hip_ok(hipMemcpy(ed, w.moew.experts.data(), sizeof(Mlp) * kExperts, hipMemcpyHostToDevice), "experts_d");
    w.moew.experts_d = ed;
    w.moew.layer = w.index;
}

// fast_i4: one dedicated allocation per MoE layer: per matrix the nibbles, the FP16 scales and the [288] svh table.
void Engine::Impl::install_i4(LayerW& w, bool hit, bool prefill_only) {
    namespace X = glm::pf::exact_moe::iu4;
    const std::uint64_t wb = X::weight_bytes(), sb = X::scale_bytes(0), tb = (kExperts * sizeof(void*) + 255) & ~std::size_t{255};
    const unsigned nm = prefill_only ? 2U : i4_matrices;
    auto* blk = static_cast<std::uint8_t*>(lib.dedicated(nm * (wb + sb + tb), "fast_i4 layer pack"));
    if (lib.planning()) return;
    auto& q = prefill_only ? w.moew.prefill_i4 : w.moew.i4;
    q.base = blk;
    q.bytes = nm * (wb + sb);
    X::Layer v;
    std::uint8_t* p = blk;
    for (unsigned m = 0; m < nm; ++m) {
        q.wq[m] = p;
        q.ws[m] = reinterpret_cast<std::uint16_t*>(p + wb);
        q.svh[m] = reinterpret_cast<const std::uint16_t* const*>(p + wb + sb);
        p += wb + sb + tb;
        v.wq[m] = q.wq[m];
        v.ws[m] = q.ws[m];
        v.svh[m] = q.svh[m];
    }
    auto ex = [](const Linear& l) { return moe::Exl3{l.raw.trellis, l.raw.suh, l.raw.svh, l.raw.input, l.raw.output, l.raw.bits}; };
    std::vector<moe::ExpertSlices> host(kExperts);
    for (unsigned e = 0; e < kExperts; ++e) {
        const Mlp& x = w.moew.experts[e];
        host[e] = {ex(x.gate), ex(x.up), ex(x.down)};
    }
    if (prefill_only) {
        (void)X::convert_into(host.data(), v, stream, strix::core::iu4_scale_rule_legacy);
        std::printf("glm rank %u prefill IU4 prepared: layer %u, gate/up, %llu bytes\n",
                    opt.rank, w.index, static_cast<unsigned long long>(q.bytes));
        return;
    }
    if (hit) {
        i4_pack_read(q, w.index, w.moew.experts);
        std::vector<const std::uint16_t*> cols(kExperts);
        for (unsigned m = 0; m < nm; ++m) {
            for (unsigned e = 0; e < kExperts; ++e) cols[e] = (&host[e].gate)[m].svh;
            hip_ok(hipMemcpy(const_cast<const std::uint16_t**>(q.svh[m]), cols.data(), kExperts * sizeof(void*), hipMemcpyHostToDevice),
                   "fast_i4 svh table");
        }
    } else {
        double s = 0;
        auto conv = [&] { s = X::convert_into(host.data(), v, stream, i4_scale_rule); };
        if (i4_converted == 0) i4_receipt(w, host, conv);  // first converted layer: the MoE block, EXL3 vs fast_i4
        else conv();
        i4_convert_s += s;
        ++i4_converted;
        if (!i4pack.dir.empty()) i4_pack_write(q, w.index, w.moew.experts);
    }
    for (Mlp& x : w.moew.experts) {
        x.gate.raw.trellis = x.up.raw.trellis = nullptr;
        if (nm == 3U) x.down.raw.trellis = nullptr;
    }
    ++i4_layers;
    i4_bytes += q.bytes;
    if (i4_layers % 8 == 1)
        std::printf("glm fast_i4: rank %u layer %u %s (%u layers, %.2f GiB INT4, convert %.2f s, pack read %.2f s)\n", opt.rank, w.index,
                    hit ? "read from pack" : "converted", i4_layers, static_cast<double>(i4_bytes) / double(1ULL << 30), i4_convert_s,
                    i4pack.read_seconds);
}

void Engine::Impl::i4_pack_read(const I4Routed& q, unsigned layer, const std::vector<Mlp>& experts) {
    namespace X = glm::pf::exact_moe::iu4;
    const auto t0 = Clock::now();
    const std::string f = i4pack.dir + "/L" + std::to_string(layer) + ".i4";
    std::FILE* in = std::fopen(f.c_str(), "rb");
    if (!in) throw std::runtime_error("glm fast_i4 pack: cannot open " + f);
    std::uint64_t h = 0;
    try {
        for (unsigned r = 0; r < 2 * i4_matrices; ++r) {
            auto* dst = r % 2 == 0 ? q.wq[r / 2] : reinterpret_cast<std::uint8_t*>(q.ws[r / 2]);
            const std::uint64_t n = r % 2 == 0 ? X::weight_bytes() : X::scale_bytes(r / 2);
            for (std::uint64_t o = 0; o < n; o += fast_i4::kChunk) {
                const std::uint64_t c = std::min(fast_i4::kChunk, n - o);
                std::uint8_t* s = lib.staging(c);
                if (std::fread(s, 1, c, in) != c) throw std::runtime_error("glm fast_i4 pack: short read " + f);
                if (i4pack.verify) h = fast_i4::fold(h, fast_i4::chunk_hash(s, c));
                hip_ok(hipMemcpy(dst + o, s, c, hipMemcpyHostToDevice), "fast_i4 pack upload");
            }
        }
        if (i4_pack_suh()) {
            const std::uint64_t c = std::uint64_t{kExperts} * expert_i * 2U;
            std::uint8_t* s = lib.staging(c);
            if (std::fread(s, 1, c, in) != c) throw std::runtime_error("glm fast_i4 pack: short read " + f);
            if (i4pack.verify) h = fast_i4::fold(h, fast_i4::chunk_hash(s, c));
            for (unsigned e = 0; e < kExperts; ++e)
                hip_ok(hipMemcpy(const_cast<std::uint16_t*>(experts[e].down.raw.suh), s + std::size_t{e} * expert_i * 2U, expert_i * 2U,
                                 hipMemcpyHostToDevice), "fast_i4 pack suh");
        }
    } catch (...) {
        std::fclose(in);
        throw;
    }
    std::fclose(in);
    if (i4pack.verify && h != i4pack.layers.at(layer).second)
        throw std::runtime_error("glm fast_i4 pack: checksum mismatch in " + f + " (pack corrupt: rewrite it or unset STRIX_GLM_FAST_I4_PACK)");
    i4pack.read_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
    ++i4pack.read_layers;
}

void Engine::Impl::i4_pack_write(const I4Routed& q, unsigned layer, const std::vector<Mlp>& experts) {
    namespace X = glm::pf::exact_moe::iu4;
    const std::uint64_t total = i4_matrices * (X::weight_bytes() + X::scale_bytes(0)) + (i4_pack_suh() ? std::uint64_t{kExperts} * expert_i * 2U : 0U);
    if (!i4pack.want_write(total)) return;
    const auto t0 = Clock::now();
    const std::string f = i4pack.dir + "/L" + std::to_string(layer) + ".i4", tmp = f + ".tmp";
    std::FILE* out = std::fopen(tmp.c_str(), "wb");
    if (!out) throw std::runtime_error("glm fast_i4 pack: cannot create " + tmp);
    std::uint64_t h = 0;
    try {
        for (unsigned r = 0; r < 2 * i4_matrices; ++r) {
            const auto* src = r % 2 == 0 ? q.wq[r / 2] : reinterpret_cast<const std::uint8_t*>(q.ws[r / 2]);
            const std::uint64_t n = r % 2 == 0 ? X::weight_bytes() : X::scale_bytes(r / 2);
            for (std::uint64_t o = 0; o < n; o += fast_i4::kChunk) {
                const std::uint64_t c = std::min(fast_i4::kChunk, n - o);
                std::uint8_t* s = lib.staging(c);
                hip_ok(hipMemcpy(s, src + o, c, hipMemcpyDeviceToHost), "fast_i4 pack download");
                h = fast_i4::fold(h, fast_i4::chunk_hash(s, c));
                if (std::fwrite(s, 1, c, out) != c) throw std::runtime_error("glm fast_i4 pack: short write " + tmp);
            }
        }
        if (i4_pack_suh()) {
            const std::uint64_t c = std::uint64_t{kExperts} * expert_i * 2U;
            std::uint8_t* s = lib.staging(c);
            for (unsigned e = 0; e < kExperts; ++e)
                hip_ok(hipMemcpy(s + std::size_t{e} * expert_i * 2U, experts[e].down.raw.suh, expert_i * 2U, hipMemcpyDeviceToHost),
                       "fast_i4 pack suh");
            h = fast_i4::fold(h, fast_i4::chunk_hash(s, c));
            if (std::fwrite(s, 1, c, out) != c) throw std::runtime_error("glm fast_i4 pack: short write " + tmp);
        }
    } catch (...) {
        std::fclose(out);
        std::remove(tmp.c_str());
        throw;
    }
    if (std::fclose(out) != 0) throw std::runtime_error("glm fast_i4 pack: close failed " + tmp);
    std::filesystem::rename(tmp, f);
    i4pack.layers[layer] = {total, h};
    i4pack.save_manifest();
    if (i4pack.write_left != ~0U) --i4pack.write_left;
    ++i4pack.written_layers;
    i4pack.write_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
}

void Engine::Impl::load_layer(unsigned l) {
    LayerW w;
    w.index = l;
    w.mtp = l == kMtpLayer;
    w.kda = !w.mtp && is_kda_layer(l);
    w.moe = is_moe_layer(l);
    const std::string p = L(l), a = p + "self_attn.";
    if (!w.mtp) load_hc(w, l);
    w.in_norm = static_cast<const std::uint16_t*>(lib.upload_rows(p + "input_layernorm.weight"));
    w.post_norm = static_cast<const std::uint16_t*>(lib.upload_rows(p + "post_attention_layernorm.weight"));
    if (w.kda) {
        const std::uint64_t r = opt.rank, H = kda_heads, C = H * kKdaDim;
        auto& k = w.kdaw;
        k.heads = kda_heads;
        for (unsigned c = 0; c < 3; ++c)
            k.qkv[c] = attn_tierb ? lib.out_slice_raw(a + "qkv_proj", c * kKdaQkv + r * C, C) : lib.out_slice(a + "qkv_proj", c * kKdaQkv + r * C, C);
        k.o = attn_tierb ? lib.in_slice_raw(a + "o_proj", r * C, C) : lib.in_slice(a + "o_proj", r * C, C);
        k.f_a = static_cast<const std::uint16_t*>(lib.upload_rows(a + "f_a_proj.weight"));
        k.g_a = static_cast<const std::uint16_t*>(lib.upload_rows(a + "g_a_proj.weight"));
        k.f_b = static_cast<const std::uint16_t*>(lib.upload_rows(a + "f_b_proj.weight", r * C, C));
        k.g_b = static_cast<const std::uint16_t*>(lib.upload_rows(a + "g_b_proj.weight", r * C, C));
        k.b = static_cast<const std::uint16_t*>(lib.upload_rows(a + "b_proj.weight", r * H, H));
        k.f_a_packed = pack_r1b(k.f_a, kKdaDim);
        k.g_a_packed = pack_r1b(k.g_a, kKdaDim);
        k.b_packed = pack_r1b(k.b, kda_heads);
        k.conv = static_cast<const std::uint16_t*>(
            lib.upload_row_ranges(a + "conv1d.weight", {{r * C, C}, {kKdaQkv + r * C, C}, {2 * kKdaQkv + r * C, C}}));
        k.A_log = static_cast<const float*>(lib.upload_rows(a + "A_log", r * H, H));
        k.dt_bias = static_cast<const float*>(lib.upload_rows(a + "dt_bias", r * C, C));
        k.o_norm = static_cast<const std::uint16_t*>(lib.upload_rows(a + "o_norm.weight"));
        for (const char* n : {"f_a_proj.weight", "g_a_proj.weight", "f_b_proj.weight", "g_b_proj.weight", "b_proj.weight"})
            if (lib.dtype(a + n) != "F16") throw std::runtime_error(std::string("expected F16: ") + a + n);
        if (lib.dtype(a + "conv1d.weight") != "BF16" || lib.dtype(a + "o_norm.weight") != "BF16")
            throw std::runtime_error("expected BF16 conv1d / o_norm: " + a);
        w.kst.S = lib.state<float>(static_cast<std::size_t>(opt.slots) * H * kKdaDim * kKdaDim);
        w.kst.conv = lib.state<float>(static_cast<std::size_t>(opt.slots) * 3 * C * 3);
        if (opt.spec) {  // deferred-replay sets (design notes section 1): [slots][2][8] rows
            const std::size_t sets = static_cast<std::size_t>(opt.slots) * 2 * 8;
            w.kst.rep_qkv = lib.state<float>(sets * 3 * C);
            w.kst.rep_scr = lib.state<float>(sets * H * 4 * kKdaDim);
            w.kst.rep_beta = lib.state<float>(sets * H);
        }
    } else {
        load_dsa(w, a);
        w.dst.shard_layer = l;
        w.dst.dump_rank = opt.rank;
    }
    if (w.moe) {
        load_moe(w, p + "mlp.");
    } else {
        const std::uint64_t r = opt.rank, I = dense_i;
        const std::string m = p + "mlp.";
        w.dense = Mlp{lib.out_slice(m + "gate_proj", r * I, I), lib.out_slice(m + "up_proj", r * I, I), lib.in_slice(m + "down_proj", r * I, I)};
    }
    if (w.mtp) {
        w.eh_proj = lib.whole(p + "eh_proj");
        w.enorm = static_cast<const std::uint16_t*>(lib.upload_rows(p + "enorm.weight"));
        w.hnorm = static_cast<const std::uint16_t*>(lib.upload_rows(p + "hnorm.weight"));
        w.head_norm = static_cast<const std::uint16_t*>(lib.upload_rows(p + "shared_head.norm.weight"));
    }
    if (resident.grouped) layers[l] = std::move(w);
    else layers.push_back(std::move(w));
}

// STRIX_GLM_MEMTRACE=FILE ('-' = stderr): one memory line per second for the engine's lifetime (load + forwards).
// Watchdog (default ON, STRIX_GLM_WATCHDOG=0 off): aborts the process (exit 86) near the OOM line (glm_mem.hpp).
void Engine::Impl::start_monitor() {
    const char* tp = ::strix::levers::raw("STRIX_GLM_MEMTRACE");
    monitor = std::make_unique<mem::Monitor>(probe, tp ? std::string(tp) : std::string(), mem::Watchdog::from_env(opt.host_budget));
    monitor->phase("plan");
}

// Physical bytes of one hipMalloc of the plan's dominant size (the expert linear): K touched allocations, delta of
// the driver's device counters (amdgpu GTT + VRAM used; else /proc/meminfo GPUActive). STRIX_GLM_ALLOC_GRANULE=BYTES
// skips the measurement; no counters -> 2 MiB assumed.
void Engine::Impl::calibrate() {
    const std::uint64_t size = plan.dominant_size();
    if (const char* e = ::strix::levers::raw("STRIX_GLM_ALLOC_GRANULE"); e != nullptr && *e) {
        amodel = mem::AllocModel{};
        amodel.granule = std::strtoull(e, nullptr, 10);
        if (amodel.granule == 0) throw std::invalid_argument("STRIX_GLM_ALLOC_GRANULE must be > 0 bytes");
        return;
    }
    const mem::Snapshot a = probe.read();
    if (!a.dev_counters() || size == 0) {
        amodel = mem::infer_alloc_model(size, 0.0);
        std::fprintf(stderr, "mem: no device memory counters: allocation cost assumed %s\n", amodel.str().c_str());
        return;
    }
    // Retained batches (a repeatable slope, not one global delta): kBatches x K touched allocations, all kept until
    // the end; per batch the larger of (GTT + VRAM used) and GPUActive deltas. Two attempts, then the conservative model.
    constexpr int K = 16, kBatches = 4;
    mem::admit("allocation calibration",
               {{"calibration buffers (2x worst case)", 2 * K * kBatches * mem::round_up(size, 2 * mem::kMiB), 0}}, a, margins);
    struct Bufs {  // freed on every exit path (a HIP error included)
        std::vector<void*> p;
        ~Bufs() {
            for (void* q : p) (void)hipFree(q);
        }
    };
    bool consistent = false;
    for (int attempt = 0; attempt < 2 && !consistent; ++attempt) {
        Bufs bufs;
        bufs.p.reserve(static_cast<std::size_t>(K) * kBatches);  // push_back after hipMalloc cannot throw
        std::vector<double> per;
        std::string detail;
        mem::Snapshot prev = probe.read();
        for (int b = 0; b < kBatches; ++b) {
            for (int i = 0; i < K; ++i) {
                void* p = nullptr;
                hip_ok(hipMalloc(&p, size), "calibration malloc");
                bufs.p.push_back(p);
                hip_ok(hipMemset(p, 0, size), "calibration memset");
            }
            hip_ok(hipDeviceSynchronize(), "calibration sync");
            const mem::Snapshot now_s = probe.read();
            const double dev = now_s.dev_used() > prev.dev_used() ? static_cast<double>(now_s.dev_used() - prev.dev_used()) / K : 0.0;
            const double act = now_s.gpu_active > prev.gpu_active ? static_cast<double>(now_s.gpu_active - prev.gpu_active) / K : 0.0;
            per.push_back(std::max(dev, act));
            detail += " " + std::to_string(static_cast<long long>(dev)) + "/" + std::to_string(static_cast<long long>(act));
            prev = now_s;
        }
        amodel = mem::model_from_batches(size, per, consistent);
        std::fprintf(stderr, "mem: calibration attempt %d: %d x %d x hipMalloc(%llu B), B each per batch (GTT+VRAM / GPUActive):%s -> %s%s\n",
                     attempt + 1, kBatches, K, static_cast<unsigned long long>(size), detail.c_str(), amodel.str().c_str(),
                     consistent ? "" : " (batches disagree)");
    }
}

LoadReport Engine::Impl::load(const std::function<unsigned(const mem::LoadAdmission&)>& select_max_rows,
                const std::function<void(const mem::LoadAdmission&)>& admit_prefill,
                const std::function<std::shared_ptr<PrefillPath>(bool)>& make_prefill) {
    try {
        return load_checked(select_max_rows, admit_prefill, make_prefill);
    } catch (const InstallRefused&) {
        throw;  // a coordinated capacity fallback, not a failed load
    } catch (const std::exception& e) {  // printed before the unwinding (HIP teardown can stall)
        std::fprintf(stderr, "load: rank %u FAILED: %s\n", opt.rank, e.what());
        if (monitor) monitor->phase("failed");
        throw;
    }
}

LoadReport Engine::Impl::load_checked(const std::function<unsigned(const mem::LoadAdmission&)>& select_max_rows,
                        const std::function<void(const mem::LoadAdmission&)>& admit_prefill,
                const std::function<std::shared_ptr<PrefillPath>(bool)>& make_prefill) {
    model::validate_model_directory(opt.model_dir);
    load_identity = identity;
    const auto t0 = Clock::now();
    start_monitor();
    hip_ok(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
    if (const char* v = ::strix::envcfg::lookup_unrecorded("STRIX_GLM_PROBE_HW_QUEUES");
        v != nullptr && v[0] == '1' && v[1] == '\0') {
        auto probe_set = ::strix::hip::core::create_early_stream_pair(true);
        if (probe_set.all_valid()) {
            const auto report = ::strix::hip::core::probe_streams_concurrent(probe_set);
            std::printf("%s\n", report.summary().c_str());
        } else {
            std::printf("hw_queue_probe: failed to create probe streams (%d)\n",
                        static_cast<int>(probe_set.last_error()));
        }
    }
    if (device::hip_pinned_replies_enabled()) {
        id_reply.emplace();
        ::strix::session::record_pinned_reply(*id_reply, std::cerr);
    }
    const auto& pf_policy = pf::capacity_policy();
    const auto initial_pf_layout = pf::capacity_candidates(pf_policy, kv_shard != nullptr).front();
    pf::capacity_layout() = initial_pf_layout;
    open_routed_rot_lut325();  // host only: which layers the plan and the load replace
    const bool capacity_peer = opt.world == 2 && comm != nullptr && !opt.external_exchange && !load_test;
    if (opt.world == 2 && comm != nullptr && !opt.external_exchange && !load_test) {
        // All policies participate, so mismatched auto/explicit peers fail
        // before only one rank can enter the memory-plan vote.
        // `auto` carries the tier's shard admission (3 = replicated layouts only): an auto pair whose ranks disagree on
        // it would walk different capacity candidate lists and wait on a vote the peer never sends.
        const std::array<std::uint32_t, 5> policy{pf::kv_shard_policy_word(kv_shard_auto, kv_shard != nullptr, opt.kv_shard_fast),
            static_cast<std::uint32_t>(pf_policy.scratch), static_cast<std::uint32_t>(pf_policy.query_window + 1),
            pf_seqpar ? 4U | (opt.pf_pipeline << 3U) | (pf_streams == 1 ? 1U << 5U : 0U) : 0U,
            model_fast_i4 ? 0x46493400U ^ i4_policy.tag(static_cast<unsigned>(i4_scale_rule))
                          : (opt.prefill_iu4 ? 0x4934472cU : 0x45584c33U) ^ routed325.tag /* operand class and layer */};
        std::array<std::uint32_t, 5> peer_policy{};
        comm->exchange_host({reinterpret_cast<const std::byte*>(policy.data()), sizeof(policy)},
                            {reinterpret_cast<std::byte*>(peer_policy.data()), sizeof(peer_policy)},
                            {static_cast<std::uint32_t>(dist::TagKind::raw_slots), 0xFFFFFFFDU, 0});
        if (peer_policy != policy)
            throw std::runtime_error(peer_policy[4] != policy[4]
                                         ? "glm: rank routed-weight or prefill IU4 policy mismatch"
                                         : "glm: rank policy mismatch (KV_SHARD and its tier/PF_SCRATCH/PF_ATTN_QWIN/PF_SEQPAR)");
        if (model_fast_i4) std::printf("rank %u model format agreed: fast_i4 on both ranks\n", opt.rank);
    }
    // STRIX_GLM_SMOKE_HEAD=1 (test only): the head on a truncated stack, allowed only for a synthetic model
    // (tools/glm/make_synth_model.py writes "synthetic": true into the index metadata); refused for any other model.
    if (const char* e = ::strix::levers::raw("STRIX_GLM_SMOKE_HEAD"); e != nullptr && std::string(e) == "1" && opt.layers != kLayers) {
        std::ifstream f(opt.model_dir + "/model.safetensors.index.json");
        const std::string idx((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (idx.find("\"synthetic\": true") == std::string::npos)
            throw std::invalid_argument("STRIX_GLM_SMOKE_HEAD=1 is only allowed on a synthetic model");
        smoke_head = true;
    }
    const bool want_head = resident.head && (opt.layers == kLayers || smoke_head);

    // 1. Plan: the exact list of device allocations, staging and file bytes, before the first byte is allocated.
    margins = mem::Margins::from_env();
    std::uint64_t prefill_install = 0;
    auto make_plan = [&]() {
        plan = {};
        lib.set_plan(&plan);
        load_steps(want_head, [&](const std::string& n) { plan.step(n); });
        alloc();
        plan.step("buffers");
        lib.set_plan(nullptr);
        // The staged overlay head (and its input packs) is resident beside the trellis head until the pair agrees: the peak
        // of the swap is the whole plan plus those bytes. Counted from the admitted sites, before any allocation.
        plan.note_swap_peak(want_head ? hybrid_swap_peak_bytes() : 0U);
        // Planned handles are null: conservatively include every shared
        // expert, using the SAME accounting as the later install guard.
        prefill_install = prefill_install_bytes(true);
        if (pf_seqpar) prefill_install += xfer::SeqparExchange::workspace_bytes(opt.max_rows);
        layers.clear();
    };
    make_plan();
    // 2. Physical cost of the dominant allocation, 3. admission: fail closed before loading anything.
    monitor->phase("calibrate");
    calibrate();
    auto load_terms = [&]() -> std::vector<mem::Term> {
        return plan.load_terms(plan.physical(amodel), amodel.physical(plan.swap_peak), fwd_reserve());
    };
    auto select_rows = [&](bool recheck) {
        std::size_t dev_free = 0, dev_total = 0;
        hip_ok(hipMemGetInfo(&dev_free, &dev_total), "row admission mem info");
        const unsigned rows = select_max_rows({load_terms(), probe.read(), margins, prefill_install, dev_free, recheck, amodel,
                                               plan.logical, plan.physical(amodel), kv_shard != nullptr, false, fwd_reserve()});
        if (rows == 0 || rows > opt.max_rows) throw std::invalid_argument("load row selector must reduce max_rows within 1..max_rows");
        if (rows != opt.max_rows) {
            opt.max_rows = rows;
            make_plan();
        }
        if (auto* cx = dynamic_cast<CommExchange*>(fallback_xch.get())) cx->resize_rows(std::max(8U, rows));
    };
    auto prefill_admission = [&](bool candidate) {
        std::size_t dev_free = 0, dev_total = 0;
        hip_ok(hipMemGetInfo(&dev_free, &dev_total), "prefill layout mem info");
        return mem::LoadAdmission{load_terms(), probe.read(), margins, prefill_install, dev_free,
                                  opt.auto_rows, amodel, plan.logical, plan.physical(amodel),
                                  kv_shard != nullptr, candidate, fwd_reserve()};
    };
    if (select_max_rows) {
        select_rows(false);
        // Only negotiated auto peers enter this second round. It sees actual communication allocations,
        // so an admission refusal at the larger size becomes a shared fallback before the first weight.
        if (opt.auto_rows) select_rows(true);
    }
    if (model_fast_i4) {
        // Context, slots, KV, state and prefill workspace keep their planned sizes.
        std::size_t dev_free = 0, dev_total = 0;
        hip_ok(hipMemGetInfo(&dev_free, &dev_total), "fast_i4 budget");
        unsigned n = 0, total = 0;
        for (unsigned l = resident.layer_begin; l < resident.layer_end; ++l) {
            n += i4_layer_at(l) ? 1U : 0U;
            total += l != kMtpLayer && is_moe_layer(l) ? 1U : 0U;
        }
        auto a = prefill_admission(false);
        std::printf("glm fast_i4 budget: rank %u context %llu x %u slots, max_rows %u (KV/state/workspace planned first); "
                    "%u of %u routed layers INT4 (%s), their routed EXL3 released; device plan %.2f GiB of %.2f GiB free; decode W4A16\n",
                    opt.rank, static_cast<unsigned long long>(opt.capacity), opt.slots, opt.max_rows, n, total,
                    i4_matrices == 3U ? "gate, up, down" : "gate, up",
                    static_cast<double>(plan.physical(amodel)) / double(1ULL << 30), static_cast<double>(dev_free) / double(1ULL << 30));
        if (!mem::fits(a.terms, a.snapshot, a.margins, a.device_free))
            throw std::runtime_error("fast_i4: the routed INT4 layers do not fit after configured KV/state/workspace");
        if (admit_prefill) admit_prefill(a);
    }
    if (admit_prefill || kv_shard_auto) {
        // Exhaust replicated capacity levers BEFORE considering sharding.
        // The same candidate must pass on both ranks; candidate checks never
        // install a path. The post-load guard keeps the chosen layout fixed.
        struct Vote { std::uint32_t fits = 0; std::array<char, 768> reason{}; };
        std::array<Vote, 2> last_votes{};
        unsigned phase = capacity_skip;
        pf::CapacityLayout selected;
        const bool initial_sharded = kv_shard != nullptr;
        // `auto` reaches the sharded (FAST) pass only when the tier admits it; otherwise it chooses among the
        // replicated layouts and refuses cleanly when none fits.
        const bool admitted = pf::select_capacity_layout(pf_policy, initial_sharded, kv_shard_auto && opt.kv_shard_fast,
            [&](pf::CapacityLayout layout) {
                last_votes = {};
                std::exception_ptr install_error;
                try {
                    if (layout.sharded && !kv_shard) {
                        kv_shard = std::make_unique<KvShard>(*comm, opt.rank);
                        bind_shard_exchange();
                        make_plan();
                    }
                    pf::capacity_layout() = layout;
                    if (opt.world == 2 && !capacity_peer && !load_test &&
                        (layout.routed != initial_pf_layout.routed || layout.query_window != initial_pf_layout.query_window))
                        throw std::runtime_error("automatic scratch/window fallback requires the internal two-rank startup policy vote");
                    const auto a = prefill_admission(true);
                    if (!mem::fits(a.terms, a.snapshot, a.margins, a.device_free))
                        throw std::runtime_error("load plan / first-forward reserve exceeds RAM, GTT or device headroom");
                    if (!admit_prefill) throw std::runtime_error("unified prefill admission callback required");
                    admit_prefill(a);
                    last_votes[0].fits = 1;
                    std::snprintf(last_votes[0].reason.data(), last_votes[0].reason.size(), "admitted");
                } catch (const std::runtime_error& e) {
                    std::snprintf(last_votes[0].reason.data(), last_votes[0].reason.size(), "%s", e.what());
                } catch (...) {
                    install_error = std::current_exception();
                    last_votes[0].fits = 2;
                    std::snprintf(last_votes[0].reason.data(), last_votes[0].reason.size(), "install failed");
                }
                if (capacity_peer) {
                    comm->exchange_host({reinterpret_cast<const std::byte*>(&last_votes[0]), sizeof(Vote)},
                                        {reinterpret_cast<std::byte*>(&last_votes[1]), sizeof(Vote)},
                                        {static_cast<std::uint32_t>(dist::TagKind::raw_slots), 0xFFFFFFFEU, phase});
                    if (last_votes[1].fits > 2U || last_votes[1].reason.back() != '\0')
                        throw std::runtime_error("glm capacity: invalid auto admission vote");
                } else {
                    last_votes[1] = last_votes[0];
                }
                if (install_error) std::rethrow_exception(install_error);
                if (last_votes[1].fits == 2U) throw std::runtime_error("peer install failed");
                std::fprintf(stderr, "glm capacity candidate: rank=%u kv=%s scratch=%s qwin=%u local=%s peer=%s\n",
                    opt.rank, layout.sharded ? "sharded" : "replicated", layout.routed ? "routed" : "full",
                    layout.query_window, last_votes[0].reason.data(), last_votes[1].reason.data());
                capacity_candidate = phase++;
                return std::array<bool, 2>{last_votes[0].fits != 0, last_votes[1].fits != 0};
            }, selected, capacity_skip);
        if (!admitted)
            throw std::runtime_error(std::string("glm capacity: no layout admitted; local: ") +
                last_votes[0].reason.data() + "; peer: " + last_votes[1].reason.data());
        pf::capacity_layout() = selected;
        const std::string requested_window = pf_policy.query_window < 0 ? "auto" : std::to_string(pf_policy.query_window);
        std::fprintf(stderr, "glm capacity: rank=%u context=%llu scratch requested=%s resolved=%s; qwin requested=%s resolved=%u; kv=%s reason=%s\n",
            opt.rank, static_cast<unsigned long long>(opt.capacity), pf::scratch_policy_name(pf_policy.scratch),
            selected.routed ? "routed" : "full", requested_window.c_str(), selected.query_window,
            selected.sharded ? "sharded" : "replicated",
            initial_sharded ? "explicit-sharding-first-admitted-scratch-window" : pf::capacity_layout_reason(selected));
    }
    if (admit_prefill) vote_prefill_install([&] { admit_prefill(prefill_admission(false)); }, 0xFFFFFFFDU);
    const std::uint64_t stage = mem::round_up(std::max<std::uint64_t>(plan.stage_max, 1), 2 * mem::kMiB);
    lib.set_stage_bytes(stage);
    const std::uint64_t phys = plan.physical(amodel);
    mem::Snapshot s0 = probe.read();
    std::fprintf(stderr, "mem: rank %u %s\nmem: node %s\n", opt.rank, plan.summary(amodel).c_str(), mem::describe(s0).c_str());
    if (const char* e = ::strix::levers::raw("STRIX_GLM_MEM_ADMIT"); e != nullptr && std::string(e) == "0") {
        std::fprintf(stderr, "mem: WARNING admission check disabled (STRIX_GLM_MEM_ADMIT=0); the watchdog stays on\n");
    } else {
        // A node that is short may still be getting memory back from a process that is exiting (the previous run):
        // the shared recovery wait re-reads while the load does not fit and MemAvailable keeps rising (bounded,
        // STRIX_HOST_MEMORY_WAIT_S), then the admission below decides on the last reading.
        const auto terms = load_terms();
        const auto waited = strix::host_memory::await_memory(
            strix::host_memory::WaitPolicy::from_env(), [&] { return probe.read(); },
            [](const mem::Snapshot& s) { return s.mem_available; },
            [&](const mem::Snapshot& s) { return mem::fits(terms, s, margins); },
            [](double sec) { std::this_thread::sleep_for(std::chrono::duration<double>(sec)); }, s0);
        if (waited.reads > 1)
            std::fprintf(stderr, "mem: rank %u %s\n", opt.rank, strix::host_memory::describe(waited).c_str());
        mem::admit("rank " + std::to_string(opt.rank) + " load (" + std::to_string(opt.layers) + " layers)",
                   terms,
                   s0, margins);
    }
    if (const char* e = ::strix::levers::raw("STRIX_GLM_MEM_PLAN_ONLY"); e != nullptr && std::string(e) == "1") {  // --mem-plan
        monitor->phase("plan-only");
        LoadReport rep;
        rep.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
        return rep;
    }
    // Free the RAM the load takes before the first device allocation (shared step, core/host_free_memory.hpp): a node
    // whose page cache holds that memory would otherwise reclaim and migrate pages under the load and the first
    // forward, and the driver suspends this process's queues at every migrated locked page (the "slow rank" of a pair).
    // Opt-in (STRIX_HOST_FREE_PREPARE=1). The request is what a load was measured to take from MemFree: the physical
    // plan plus a fifth.
    {
        const auto prep = strix::core::prepare_free_memory(phys + phys / 5);
        std::fprintf(stderr, "mem: rank %u %s\n", opt.rank, strix::core::describe(prep).c_str());
    }
    lib.reserve_staging();
    base = probe.read();
    const bool load_limit = base.dev_counters() && mem::Watchdog::from_env().max_gtt_used == 0;
    if (load_limit) monitor->set_max_gtt_used(base.dev_used() + phys + 2 * mem::kGiB);

    // 4. The load, checked after every step against the plan (measured gtt_used growth) and the node's headroom.
    monitor->phase("load");
    if (model_fast_i4) {
        i4pack = fast_i4::Pack::open(opt.model_dir, opt.rank, opt.world, expert_i, i4_matrices, "none",
                                     i4_scale_rule == strix::core::iu4_scale_rule_legacy ? "" : "fast_full");
    }
    const auto t_i4 = Clock::now();
    std::size_t idx = 0;
    load_steps(want_head, [&](const std::string& n) { check_step(n, idx++, t0); });
    if (model_fast_i4) {
        const auto freed = lib.i4_temp_release();
        std::printf("glm fast_i4 startup: rank %u %u routed layers stored INT4, %.3f GiB; "
                    "routed EXL3 released (scratch %.3f GiB); load+pack %.2f s; decode W4A16\n",
                    opt.rank, i4_layers, static_cast<double>(i4_bytes) / double(1ULL << 30),
                    static_cast<double>(freed) / double(1ULL << 30), std::chrono::duration<double>(Clock::now() - t_i4).count());
    }
    lib.release_staging();
    alloc();
    check_step("buffers", idx++, t0);
    // parity: the real pass made exactly the planned allocations, in order (covers raw linears, MTP, spec, options)
    const auto& real = lib.recorded();
    if (real != plan.device) {
        std::size_t i = 0;
        while (i < real.size() && i < plan.device.size() && real[i] == plan.device[i]) ++i;
        throw std::logic_error("memory plan diverged from the load at allocation " + std::to_string(i) + " (plan " +
                               std::to_string(plan.device.size()) + " allocations, real " + std::to_string(real.size()) + ")");
    }
    // the plan-derived device limit covers the load only: later owners (prefill path, strix workspaces) admit their own
    // allocations; the RAM headroom / swap / PSI / RSS thresholds stay on
    if (load_limit) monitor->set_max_gtt_used(0);
    bind_sp4_decode();
    bind_hc_bank();
    report_routed_rot_lut325();
    bind_hybrid_rot_lut();
    monitor->phase("ready");
    loaded = true;
    if (make_prefill || (pf_installed && pf)) vote_prefill_install([&] {
        auto path = make_prefill ? make_prefill(kv_shard != nullptr) : pf;
        if (!path) return;
        install_prefill(*path);
        pf = std::move(path);
        pf_installed = true;
    }, 0xFFFFFFFCU);
    LoadReport rep;
    rep.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
    rep.gib_read = pack.gib_read();
    rep.device_gib = lib.device_gib();
    return rep;
}

// After load step `i`: measured gtt_used growth must follow the plan (a model error fails closed long before the
// OOM line) and the rest of the plan must still fit the node's current headroom (other tenants can grow).
void Engine::Impl::check_step(const std::string& name, std::size_t i, Clock::time_point t0) {
    if (i >= plan.mark.size() || plan.step_name[i] != name) throw std::logic_error("load diverged from its plan at " + name);
    monitor->counters(lib.allocated_bytes(), pack.bytes_read());
    const mem::Snapshot s = probe.read();
    const std::uint64_t pred = plan.physical(amodel, plan.mark[i]), total = plan.physical(amodel);
    const std::uint64_t measured = s.dev_counters() && base.dev_counters() && s.dev_used() > base.dev_used() ? s.dev_used() - base.dev_used() : 0;
    const bool report = name.rfind("layer ", 0) != 0 || (std::stoul(name.substr(6)) % 5 == 4) || i + 2 >= plan.mark.size();
    if (report)
        std::fprintf(stderr, "load: rank %u %s %.1f s %.1f GiB read %.2f GiB device (plan %.2f, measured +%.2f GiB) headroom ram %.2f gtt %.2f GiB\n",
                     opt.rank, name.c_str(), std::chrono::duration<double>(Clock::now() - t0).count(), pack.gib_read(),
                     mem::gib(lib.allocated_bytes()), mem::gib(pred), mem::gib(measured), mem::gib(s.ram_headroom()),
                     mem::gib(s.gtt_headroom()));
    if (s.dev_counters() && base.dev_counters() && measured > pred + pred / 32 + 512 * mem::kMiB)
        throw mem::BudgetError("memory budget: STOPPED at " + name + ": device memory used grew " + std::to_string(measured >> 20) +
                               " MiB but the plan predicts " + std::to_string(pred >> 20) + " MiB (" + amodel.str() +
                               "): the allocation model is wrong; nothing more is allocated. node: " + mem::describe(s));
    if (::strix::levers::raw("STRIX_GLM_MEM_ADMIT") == nullptr || std::string(::strix::levers::raw("STRIX_GLM_MEM_ADMIT")) != "0")
    {
        std::vector<mem::Term> rest{{"device plan still to allocate", total > pred ? total - pred : 0, 0},
                                    {"first-forward reserve", fwd_reserve(), 0},
                                    {"pageable whole-tensor reads", 0, plan.whole_max}};
        if (plan.swap_peak != 0U) rest.push_back({"hybrid head swap peak (overlay head beside the incumbent)", amodel.physical(plan.swap_peak), 0});
        mem::admit("rest of the load after " + name, rest, s, margins);
    }
}

std::uint64_t Engine::Impl::prefill_install_bytes(bool prepared_shared) const {
    constexpr std::uint64_t kGranule = std::uint64_t{2} << 20;
    auto granules = [&](std::uint64_t b) { return (b + kGranule - 1) / kGranule * kGranule; };
    std::uint64_t need = 0, staging = 0;
    for (auto& w : layers) {
        if (!w.moe) continue;
        need += moe->warm_bytes(w.moew);
        if (!prepared_shared) continue;
        for (const Linear* l : {&w.moew.shared.gate, &w.moew.shared.up, &w.moew.shared.down}) {
            if (l->prepared != nullptr) continue;
            const std::uint64_t parts = Lib::raw_trellis_bytes(l->raw) + std::uint64_t{l->raw.input} * 2 + std::uint64_t{l->raw.output} * 2;
            need += granules(parts + 3 * 256);  // one allocation per prepared matrix, regions 256-byte aligned
            staging = std::max(staging, parts);  // prepare_from_raw's host copy, one matrix at a time
        }
    }
    return need + staging;
}

void Engine::Impl::install_prefill(PrefillPath& p) {
    if (pf_streams == 1 && (!p.supports_pipeline() || p.moe_by_row() || opt.max_rows < 2))
        throw std::invalid_argument("STRIX_GLM_PF_STREAMS=1 requires row-invariant grouped prefill");
    if (pf_seqpar_auto_eligible) {
        pf_seqpar = p.supports_pipeline() && opt.max_rows >= 2;
        if (!pf_seqpar)
            static_cast<void>(::strix::profile::record_decline(
                {"STRIX_GLM_PF_SEQPAR", "auto", "0", ::strix::profile::DeclineOrigin::load, {},
                 std::string(!p.supports_pipeline() ? "prefill path does not support pipeline" : "max_rows < 2") +
                     "; legacy path" + ((prefill_wire_bf16() || prefill_wire_int8()) ? " (prefill wire fp32 on this path)" : "")},
                std::cerr));
    }
    const auto need = prefill_install_bytes(p.needs_prepared_shared());
    if (need != 0) {
        hip_ok(hipDeviceSynchronize(), "sync");
        Lib::admit(need, p.admission_margin(), "prefill install (prepared shared experts, MoE tables)");
        for (std::size_t i = 0; i < layers.size(); ++i) {
            auto& w = layers[i];
            if (!w.moe) continue;
            moe->warm(w.moew);
            if (!p.needs_prepared_shared()) continue;
            const std::string s = "layer " + std::to_string(i) + " shared ";
            lib.prepare_from_raw(w.moew.shared.gate, s + "gate");
            lib.prepare_from_raw(w.moew.shared.up, s + "up");
            lib.prepare_from_raw(w.moew.shared.down, s + "down");
        }
    }
    // No workspace growth during a prefill: the path's own calls and every GEMV call (gemv-mode Tier B, the head)
    // fit. The reservation fails closed (device free and MemAvailable must cover it + the margin while the old
    // workspace still exists).
    lib.reserve(std::max(p.linear_workspace_bytes(), lib.gemv_workspace_bound(8, p.admission_margin())), p.admission_margin());
    if (pf_seqpar && p.supports_pipeline() && opt.max_rows >= 2 && !seqpar_xch) {
        Lib::admit(xfer::SeqparExchange::workspace_bytes(opt.max_rows), p.admission_margin(), "prefill seqpar channel");
        xch->complete(stream);
        hip_ok(hipStreamSynchronize(stream), "seqpar install");
        if (comm->device_exchange()) comm->release_transport(stream);
        seqpar_xch = std::make_unique<xfer::SeqparExchange>(comm->transport(), opt.rank, opt.max_rows, stream, pf_streams,
                                                            opt.prefill_wire_qualification);
        std::fprintf(stderr, "glm prefill seqpar: on even chunks=owner-mhc-norm odd/singleton=legacy pipeline=%u\n",
                     opt.pf_pipeline);
    }
}

void Engine::Impl::warm_moe(MoePath& m, std::uint64_t margin) {
    std::uint64_t need = 0;
    for (auto& w : layers)
        if (w.moe) need += m.warm_bytes(w.moew);
    if (need == 0) return;
    hip_ok(hipDeviceSynchronize(), "sync");
    Lib::admit(need, margin, "MoE seam tables");
    for (auto& w : layers)
        if (w.moe) m.warm(w.moew);
}

void Engine::Impl::alloc() {
    opt.step_rows = std::clamp(opt.step_rows, decode_rows,
                               std::min(exec::kCohortTableMaxRows, std::max(decode_rows, opt.max_rows)));
    const std::size_t R = opt.step_rows;
    const std::size_t RC = std::max<std::size_t>(R, opt.max_rows);  // chunked prefill rows (PrefillPath)
    // Options::prefill_units: R decode rows reserved above the RC prefill rows in every row buffer a forward
    // writes (the window decode runs in while a prefill piece is paused at a layer boundary; ~280 KB per row).
    unit_rows = RC;
    const std::size_t RW = RC + (opt.prefill_units ? R : 0);
    X = lib.buffer<float>(RW * kHc * kHidden);
    X2 = lib.buffer<float>(RW * kHc * kHidden);
    F = lib.buffer<float>(RW * kHc * kHidden);
    hz = lib.buffer<float>(RW * kHcMix);
    hrr = lib.buffer<float>(RW);
    mix = lib.buffer<float>(RW * kHcMix);
    xc = lib.buffer<float>(RW * kHidden);
    xn = lib.buffer<float>(RW * kHidden);
    part = lib.buffer<float>(RW * kHidden);
    hfin = lib.buffer<float>(RW * kHidden);
    hidden = lib.buffer<float>(RW * kHidden);
    logits = lib.buffer<float>(R * std::max<std::size_t>(vocab_n, kExperts));
    rlog = lib.buffer<float>(RW * kExperts);
    if (glm::pf::router_wmma::enabled()) rflags = lib.state<std::uint32_t>(RW);  // zeroed; FAST router only
    wts = lib.buffer<float>(RW * kTopE);
    ids = lib.buffer<std::uint32_t>(RW * kTopE);
    tok_d = lib.buffer<std::uint32_t>(RW);
    slot_d = lib.buffer<std::uint32_t>(RW);
    pos_d = lib.buffer<std::uint64_t>(RW);
    amv = lib.buffer<float>(R);
    ami = lib.buffer<std::uint32_t>(R);
    flag = lib.state<unsigned>(1);
    if (opt.spec) {
        row_flag = lib.state<unsigned>(R);
        replay_flag = lib.state<unsigned>(1);
        pending.assign(opt.slots, 0);
        cur.assign(opt.slots, 0);
    }
    if (opt.mtp) {
        mtp_flag = lib.state<unsigned>(8);
        trunk_logits = lib.buffer<float>(vocab_n);
        mtp_rows.reserve(RC);
        mtp_slots.reserve(RC);
        mtp_positions.reserve(RC);
        m_e = lib.buffer<float>(RC * kHidden);
        m_en = lib.buffer<float>(RC * kHidden);
        m_hn = lib.buffer<float>(RC * kHidden);
        m_cat = lib.buffer<float>(RC * 2 * kHidden);
        m_z = lib.buffer<float>(RC * kHidden);
        m_r = lib.buffer<float>(RC * kHidden);
        m_y = lib.buffer<float>(RC * kHidden);
        m_h = lib.buffer<float>(RC * kHidden);
        m_hs = lib.buffer<float>(static_cast<std::size_t>(opt.slots) * 8 * kHidden);
        const bool pinned_reply = ::strix::envcfg::flag("STRIX_GLM_MTP_PINNED_REPLY", false,
                                                       ::strix::EnvFlagMatch::exact);
        mtp_pinned_reply = pinned_reply && mtp_readback.reserve(5U * Engine::kMtpRows);
        m_mz = lib.buffer<float>(mtp_pinned_reply ? 2U * Engine::kMtpRows : 2U);
        std::printf("rank %u: MTP pinned reply requested=%s effective=%s\n", opt.rank,
                    pinned_reply ? "on" : "off", mtp_pinned_reply ? "on" : "off");
    }
    dg = lib.buffer<float>(R * dense_i);
    du = lib.buffer<float>(R * dense_i);
    da = lib.buffer<float>(R * dense_i);
    no_mtp.assign(opt.slots, 0);
    Scratch& s = *scr;
    const unsigned C = kda_heads * kKdaDim;
    s.qkv = lib.buffer<float>(3 * C);
    s.f = lib.buffer<float>(C);
    s.g = lib.buffer<float>(C);
    s.b = lib.buffer<float>(kda_heads);
    s.t128a = lib.buffer<float>(kKdaDim);
    s.t128b = lib.buffer<float>(kKdaDim);
    s.kda_scr = lib.buffer<float>(static_cast<std::size_t>(kda_heads) * 4 * kKdaDim);
    s.beta = lib.buffer<float>(kda_heads);
    s.o = lib.buffer<float>(std::max<std::size_t>(C, static_cast<std::size_t>(mla_heads) * kMlaDim));
    s.y1 = lib.buffer<float>(C);
    s.qa = lib.buffer<float>(kQLora);
    s.qr = lib.buffer<float>(kQLora);
    s.q = lib.buffer<float>(static_cast<std::size_t>(mla_heads) * kMlaDim);
    s.kva = lib.buffer<float>(kKvLora);
    s.lat = lib.buffer<float>(kKvLora);
    s.qI = lib.buffer<float>(kIdxHeads * kIdxDim);
    s.wh = lib.buffer<float>(kIdxHeads);
    s.cap = opt.capacity;
    s.scores = lib.buffer<float>(opt.capacity / kKpool);
    s.work = lib.buffer<std::uint32_t>(opt.capacity / kKpool);
    s.tokens = lib.buffer<std::uint32_t>(kIdxTopk + kKpool);
    s.ntok = lib.buffer<std::uint32_t>(1);
    s.qt = lib.buffer<float>(static_cast<std::size_t>(mla_heads) * kKvLora);
    s.key = lib.buffer<float>(kIdxDim);
    s.gate = lib.buffer<float>(kIdxDim);
    s.slot_d = lib.buffer<D::DsaSlot>(1);
    s.t_d = lib.buffer<unsigned>(1);
    s.eo = lib.buffer<float>(static_cast<std::size_t>(kTopE) * kHidden);
    s.ge = lib.buffer<float>(expert_i);
    s.ue = lib.buffer<float>(expert_i);
    s.ae = lib.buffer<float>(expert_i);
    s.sh = lib.buffer<float>(kHidden);
    if (!lib.planning()) {  // STRIX_GLM_ALLOC_LOG=1: names of the per-row buffers (the dalloc lines carry only sizes)
        const std::pair<const char*, const void*> named[] = {{"X", X}, {"X2", X2}, {"F", F}, {"mix", mix}, {"xc", xc}, {"xn", xn},
                                                             {"part", part}, {"logits", logits}, {"tok_d", tok_d}, {"slot_d", slot_d},
                                                             {"pos_d", pos_d}, {"flag", flag}, {"dg", dg}, {"da", da}};
        for (const auto& [n, q] : named) alloc_log(q, 0, n);
    }
}

bool Engine::Impl::reference_prefill_installed() const { return dynamic_cast<const ReferencePrefill*>(pf.get()) != nullptr; }

// N=2 whole-layer schedule. Only transport progresses off-stream; every seam and boundary is
// enqueued on stream. Each half swaps its own residual pointers twice per layer, ending in X.
void Engine::Impl::layers_forward_pipeline(std::span<const Row> rows, unsigned n_layers) {
    const unsigned R = static_cast<unsigned>(rows.size()), A = (R + 1) / 2;
    struct Half {
        unsigned offset, count;
        float *x, *out;
        bool normed = false;  // the half's F already holds its next site's norm (STRIX_GLM_PF_HC_FUSE)
    };
    Half a{0, A, X, X2};
    Half b{A, R - A, X + static_cast<std::size_t>(A) * kHc * kHidden,
           X2 + static_cast<std::size_t>(A) * kHc * kHidden};
    const bool hc_fuse = glm::pf::hc_expand_norm_enabled();
    const bool mixnorm = glm::pf::hc_mix_norm_enabled();
    CommExchange* async_xch = nullptr;
    if (const char* v = ::strix::levers::raw("STRIX_DIST_ASYNC_START"); v && std::string(v) == "1")
        async_xch = dynamic_cast<CommExchange*>(xch.get());
    // Every Comm rank votes (the async start is part of the vote: only its half regions use the staging views).
    if (auto* cx = dynamic_cast<CommExchange*>(xch.get())) cx->agree_staged(stream, async_xch != nullptr);
    auto wait_source = [&](const Half& h) {
        if (async_xch) async_xch->wait_source(h.offset == 0 ? 0U : 1U, stream);
    };
    auto context = [&](const Half& h) {
        return CallCtx{&lib, rows.subspan(h.offset, h.count), slot_d + h.offset, pos_d + h.offset,
                       flag, stream, false, nullptr};
    };
    auto partial = [&](const Half& h) { return part + static_cast<std::size_t>(h.offset) * kHidden; };
    auto pre = [&](Half& h, const HcSite& site, const std::uint16_t* norm) {
        const std::size_t q = h.offset;
        if (mixnorm) {
            if (h.normed) glm::pf::hc_pre_rows_normed(h.x, site.fn, site.base, site.scale, hrr + q,
                                                      hz + q * kHcMix, mix + q * kHcMix, norm, xn + q * kHidden, h.count, stream, hc_projection(site));
            else glm::pf::hc_pre_rows_v2(h.x, site.fn, site.base, site.scale, F + q * kHc * kHidden,
                                         hz + q * kHcMix, mix + q * kHcMix, norm, xn + q * kHidden, h.count, stream, hc_projection(site));
        } else {
            if (h.normed) glm::pf::hc_pre_rows_normed(h.x, site.fn, site.base, site.scale, hrr + q,
                                                      hz + q * kHcMix, mix + q * kHcMix, xc + q * kHidden, h.count, stream, hc_projection(site));
            else glm::pf::hc_pre_rows(h.x, site.fn, site.base, site.scale, F + q * kHc * kHidden,
                                      hz + q * kHcMix, mix + q * kHcMix, xc + q * kHidden, h.count, stream, hc_projection(site));
            D::GlmNorm::run(xc + q * kHidden, norm, D::WType::BF16, kHidden, kEps, xn + q * kHidden, h.count, stream);
        }
        h.normed = false;
        mark(segHc);
    };
    auto attention = [&](Half& h, LayerW& w) {
        wait_source(h);  // this half's seam may overwrite part; the other half remains independent
        pre(h, w.hc_attn, w.in_norm);
        const CallCtx c = context(h);
        const float* x = xn + static_cast<std::size_t>(h.offset) * kHidden;
        if (w.kda) pf->kda(w.kdaw, w.kst, c, x, partial(h));
        else if (kv_shard) kv_shard->prefill(*pf, w.dsaw, w.dst, c, x, partial(h));
        else pf->dsa(w.dsaw, w.dst, c, x, partial(h));
        mark(w.kda ? segKda : segDsa);
    };
    auto ffn = [&](Half& h, LayerW& w) {
        wait_source(h);
        pre(h, w.hc_ffn, w.post_norm);
        const CallCtx c = context(h);
        const std::size_t q = h.offset;
        const float* x = xn + q * kHidden;
        if (w.moe) {
            float* log = rlog + q * kExperts;
            std::uint32_t* id = ids + q * kTopE;
            float* wt = wts + q * kTopE;
            pf_router(x, w.moew, log, h.count, q, stream);
            D::route(log, w.moew.bias, id, wt, h.count, stream);
            strix::moe_core::route_tap(w.index, h.count, kTopE, kExperts, id, wt, stream);  // FAST gate v2 tap (inactive: no copy)
            if (moe_rows_by_seam(w)) {
                const unsigned B = moe_seam_block(w);
                for (unsigned r = 0; r < h.count; r += B) {
                    const CallCtx cr{&lib, c.rows.subspan(r, std::min(B, h.count - r)), slot_d + q + r,
                                     pos_d + q + r, flag, stream, false, nullptr};
                    moe->forward(w.moew, cr, x + static_cast<std::size_t>(r) * kHidden,
                                 id + static_cast<std::size_t>(r) * kTopE, wt + static_cast<std::size_t>(r) * kTopE,
                                 partial(h) + static_cast<std::size_t>(r) * kHidden);
                }
            } else pf->moe(w.moew, c, x, id, wt, partial(h));
        } else pf->dense(w.dense, c, x, dense_i, partial(h));
        mark(w.moe ? segMoe : segDense);
    };
    auto start = [&](const Half& h) {
        if (async_xch) async_xch->start_reduce_region(partial(h), h.count, h.offset, h.offset == 0 ? 0 : 1, stream);
        else xch->start_reduce(partial(h), h.count, stream);
    };
    auto finish = [&] {
        xch->finish_reduce(stream);
        mark(segXch);
    };
    auto expand = [&](Half& h) {
        if (hc_fuse && glm::pf::hc_expand_norm_split()) {  // split control: unfused expand, then rr alone
            D::hc_expand(h.x, mix + static_cast<std::size_t>(h.offset) * kHcMix, partial(h), h.out, flag, h.count, stream);
            glm::pf::hc_norm_factor_rows(h.out, hrr + h.offset, h.count, stream);
            h.normed = true;
        } else if (hc_fuse) {  // also this half's next-site norm factors (its next pre skips hc_norm_rows and F)
            glm::pf::hc_expand_norm_rows(h.x, mix + static_cast<std::size_t>(h.offset) * kHcMix, partial(h), h.out,
                                         hrr + h.offset, flag, h.count, stream);
            h.normed = true;
        } else {
            D::hc_expand(h.x, mix + static_cast<std::size_t>(h.offset) * kHcMix, partial(h), h.out, flag, h.count, stream);
        }
        mark(segHc);
        std::swap(h.x, h.out);
    };
    // STRIX_GLM_PF_SUMEXP (async half regions + the fused expand only): the seam hands both partials to the expand,
    // which sums them on load, and frees RX / the remote region before the next start (one staging RX buffer).
    // Otherwise the exchange sums into part and the next start precedes the expand, as before.
    CommExchange* sum_xch = async_xch != nullptr && glm::pf::hc_sum_expand_enabled() ? async_xch : nullptr;
    auto seam = [&](Half& done, Half* next) {
        if (sum_xch == nullptr) {
            finish();
            if (next) start(*next);
            expand(done);
            return;
        }
        const float *p0 = nullptr, *p1 = nullptr;
        sum_xch->finish_reduce_pair(stream, &p0, &p1);
        mark(segXch);
        const std::size_t q = done.offset;
        // p0 / p1 already point at this half's first row (its part region and its RX / remote region).
        glm::pf::hc_sum_expand_norm_rows(done.x, mix + q * kHcMix, p0, p1, done.out, hrr + q, flag, done.count, stream);
        done.normed = true;
        sum_xch->release_pair(stream);
        mark(segHc);
        std::swap(done.x, done.out);
        if (next) start(*next);
    };
    try {
        for (unsigned li = 0; li < n_layers; ++li) {
            LayerW& w = layers[li];
            cur_layer = li;
            attention(a, w);
            // B's previous FFN may overlap next-layer attention A. Retire before the next start.
            if (li != 0 && b.count != 0) seam(b, nullptr);
            start(a);
            if (b.count != 0) attention(b, w);  // A's recurrence / cache commits precede B on stream
            seam(a, b.count != 0 ? &b : nullptr);
            ffn(a, w);
            if (b.count != 0) seam(b, &a);
            else start(a);
            if (b.count != 0) ffn(b, w);
            seam(a, b.count != 0 ? &b : nullptr);
        }
        if (n_layers != 0 && b.count != 0) seam(b, nullptr);
    } catch (...) {
        // Do not leave a producer / host transfer borrowing row buffers after a seam throws.
        try { xch->complete(stream); } catch (...) {}
        throw;
    }
    check_flag("layers");
}

Engine::Engine(Options options, dist::Communicator* comm) : impl_(std::make_unique<Impl>(std::move(options), comm)) {}
Engine::Engine(Options options, dist::Communicator* comm, const pair::TpBinding& stage)
    : impl_(std::make_unique<Impl>(std::move(options), comm, &stage)) {}
Engine::~Engine() {
    impl_->decode_graph_stats.pair_summary(impl_->pair_graphs.instantiations(), impl_->pair_graphs.runs());
}
LoadReport Engine::load(const std::function<unsigned(const mem::LoadAdmission&)>& select_max_rows,
                        const std::function<void(const mem::LoadAdmission&)>& admit_prefill,
                    const std::function<std::shared_ptr<PrefillPath>(bool)>& make_prefill) {
    if (impl_->resident.grouped && (admit_prefill || make_prefill))
        throw std::invalid_argument("GLM grouped decode does not install a prefill path");
    for (;;) {
        try {
            return impl_->load(select_max_rows, admit_prefill, make_prefill);
        } catch (const Impl::InstallRefused&) {
            // No forward has run. Drop the rejected path, weights, KV and any
            // partial install before replanning; AUTO may now change KV storage.
            const auto options = impl_->opt;
            auto* comm = impl_->comm;
            const auto skip = impl_->capacity_candidate + 1;
            auto external = options.external_exchange ? impl_->fallback_xch : nullptr;
            impl_.reset();
            impl_ = std::make_unique<Impl>(options, comm);
            impl_->capacity_skip = skip;
            if (external) set_exchange(std::move(external));
        }
    }
}
std::uint32_t Engine::max_step_rows() const { return impl_->opt.step_rows; }
std::vector<std::uint32_t> Engine::step(std::span<const Row> rows) { return impl_->step(rows); }
void Engine::with_decode_overlap(::strix::serve::DecodeOverlap& overlap, const std::function<void()>& forward) {
    constexpr std::size_t kVerifyReplyWords = 3U * 8U + 1U;
    if (impl_->decode_readback.reserve(kVerifyReplyWords)) overlap.bind(impl_->decode_overlap, forward);
    else forward();
}
void Engine::set_embed_rows(strix::session::EmbedSplice splice) {
    auto& m = *impl_;
    if (m.units.active) throw std::logic_error("set_embed_rows: a prompt's prefill units are in progress");
    if (!splice.empty()) {
        if (splice.width != kHidden) throw std::invalid_argument("embed rows: row width differs from the model");
        // A chunk holds at most max_rows rows, and never more provided rows than the whole splice.
        const std::size_t need = static_cast<std::size_t>(std::min<std::uint64_t>(splice.rows(), std::max<std::uint32_t>(8U, m.opt.max_rows)));
        if (need > m.embed_stage_rows) {
            hip_ok(hipStreamSynchronize(m.stream), "embed rows staging");
            if (m.embed_stage != nullptr) hip_ok(hipFree(m.embed_stage), "embed rows staging free");
            m.embed_stage = nullptr;
            m.embed_stage_rows = 0;
            m.embed_stage = dalloc<std::uint16_t>(need * kHidden);
            m.embed_stage_rows = need;
        }
    }
    m.embed_next = std::move(splice);
}
void Engine::reset(std::uint32_t slot) { impl_->reset(slot); }
void Engine::set_attn(std::shared_ptr<AttnPath> p) {
    if (impl_->kv_shard) throw std::logic_error("kvshard: replacing the attention seam is not admitted");
    impl_->pair_graphs.clear();
    impl_->attn = std::move(p);
    impl_->native_step_paths = false;
}
void Engine::set_null_flip(int layer, std::uint64_t pos, unsigned elem) {
    if (layer >= 0 && (layer >= static_cast<int>(impl_->layers.size()) || elem >= kHidden)) throw std::invalid_argument("null flip: layer / elem");
    impl_->null_layer = layer;
    impl_->null_pos = pos;
    impl_->null_elem = elem;
}
std::uint64_t Engine::moe_cold_bytes() const {
    std::uint64_t n = 0;
    for (const auto& w : impl_->layers)
        if (w.moe) n += impl_->moe->warm_bytes(w.moew);
    return n;
}
void Engine::set_moe(std::shared_ptr<MoePath> p) {
    // With a prefill path installed, the new seam's tables are admitted and built first (a failure keeps the old seam).
    if (p && impl_->loaded && impl_->pf_installed && impl_->pf) impl_->warm_moe(*p, impl_->pf->admission_margin());
    impl_->pair_graphs.clear();
    impl_->moe = std::move(p);
    impl_->native_step_paths = false;
}
void Engine::set_identity_mode(IdentityMode mode) {
    (void)identity_mode_name(mode);
    impl_->identity = mode;
    impl_->r1b = mode != IdentityMode::kR1;
    strix::glm::r1b::set_active(impl_->r1b);
}
IdentityMode Engine::identity_mode() const { return impl_->identity; }
void Engine::set_identity(bool r1b) { set_identity_mode(r1b ? IdentityMode::kR1bAll : IdentityMode::kR1); }
bool Engine::identity_r1b() const { return impl_->identity != IdentityMode::kR1; }
void Engine::set_route_log(bool on) {
    if (on && impl_->route_log_d == nullptr) {
        impl_->route_log_d = dalloc<std::uint32_t>(static_cast<std::size_t>(kLayers + 1) * kTopE);
        hip_ok(hipMemset(impl_->route_log_d, 0xFF, static_cast<std::size_t>(kLayers + 1) * kTopE * 4), "route log init");
    }
    impl_->route_log = on;
}
std::vector<float> Engine::gate_residual_layers(std::span<const std::uint32_t> tokens, unsigned n_layers) {
    return impl_->gate_residual_layers(tokens, n_layers);
}
std::vector<std::uint32_t> Engine::route_log() const {
    std::vector<std::uint32_t> v(static_cast<std::size_t>(kLayers + 1) * kTopE, 0xFFFFFFFFU);
    if (impl_->route_log_d == nullptr) return v;
    hip_ok(hipStreamSynchronize(impl_->stream), "route log sync");
    hip_ok(hipMemcpy(v.data(), impl_->route_log_d, v.size() * 4, hipMemcpyDeviceToHost), "route log copy");
    return v;
}
void Engine::set_exchange(std::shared_ptr<Exchange> p) {
    if (!p) throw std::invalid_argument("set_exchange: null exchange");
    impl_->switch_exchange(p);
    impl_->pair_graphs.clear();
    impl_->fallback_xch = std::move(p);
    impl_->decode_xch.reset();  // explicit seam overrides retain their original all-forward meaning
}
std::shared_ptr<Exchange> Engine::exchange() const { return impl_->fallback_xch; }
bool Engine::decode_xfer_enabled() const { return impl_->decode_xch != nullptr; }
bool Engine::model_fast_i4() const { return impl_->model_fast_i4; }
bool Engine::kv_shard_enabled() const { return impl_->kv_shard != nullptr; }
const std::string& Engine::hybrid_identity() const { return impl_->hybrid_identity; }
std::string Engine::Impl::hybrid_routed_identity() const {
    namespace hy = ::strix::weight::hybrid_rot_lut;
    const hy::Request& request = hy::process_request();
    if (routed325.plan.replaced == 0U) return request.on() && request.routed ? "declined" : "none";
    std::string out = routed325.overlay.summary().tag + ":content=" + routed325.overlay.content_hex() + ":layers=";
    for (unsigned l = 0; l < routed325.plan.layers.size(); ++l) out += routed325.plan.replaces(l) ? '1' : '0';
    return out;
}
unsigned Engine::prefill_pipeline() const { return impl_->opt.pf_pipeline; }
std::string Engine::hybrid_head_identity() const { return impl_->hybrid_head_id; }
std::string Engine::hybrid_routed_identity() const { return impl_->hybrid_routed_identity(); }
void Engine::set_prefill(std::shared_ptr<PrefillPath> p) {
    // Before load() the path is only stored; load() installs it once the weights exist (Impl::install_prefill).
    if (impl_->loaded) {
        hip_ok(hipStreamSynchronize(impl_->stream), "set_prefill sync");
        impl_->pair_graphs.clear();
    }
    if (p && impl_->loaded) impl_->install_prefill(*p);
    impl_->pf = std::move(p);
    impl_->pf_installed = impl_->pf != nullptr;
}
const float* Engine::last_hidden() const { return impl_->hidden; }
const float* Engine::last_logits() const { return impl_->logits; }
hipStream_t Engine::execution_stream() const { return impl_->stream; }
std::uint32_t Engine::vocab_slice() const { return impl_->vocab_n; }
void Engine::save_trunk_logits() {
    if (!impl_->trunk_logits) throw std::logic_error("save_trunk_logits requires MTP");
    hip_ok(hipMemcpyAsync(impl_->trunk_logits, impl_->logits, std::size_t{impl_->vocab_n} * sizeof(float),
                          hipMemcpyDeviceToDevice, impl_->stream), "save trunk logits");
}
void Engine::restore_trunk_logits() {
    if (!impl_->trunk_logits) throw std::logic_error("restore_trunk_logits requires MTP");
    hip_ok(hipMemcpyAsync(impl_->logits, impl_->trunk_logits, std::size_t{impl_->vocab_n} * sizeof(float),
                          hipMemcpyDeviceToDevice, impl_->stream), "restore trunk logits");
    hip_ok(hipStreamSynchronize(impl_->stream), "trunk logits sync");
}
std::vector<std::uint8_t> Engine::state_bytes_upto(std::uint32_t slot, std::uint64_t frontier) const {
    return impl_->state_bytes(slot, frontier);
}
std::vector<std::uint8_t> Engine::state_bytes_layers(std::uint32_t slot, std::uint64_t frontier,
                                                    unsigned first_layer, unsigned end_layer) const {
    if (slot >= impl_->opt.slots || first_layer >= end_layer || first_layer < impl_->resident.layer_begin ||
        end_layer > impl_->resident.layer_end || impl_->kv_shard)
        throw std::invalid_argument("state_bytes_layers: slot, layer range or KV layout");
    return impl_->state_bytes(slot, frontier, first_layer, end_layer);
}
void Engine::restore_state(std::uint32_t slot, std::span<const std::uint8_t> bytes, std::uint64_t frontier) {
    impl_->restore_state(slot, bytes, frontier);
}
void Engine::restore_state(std::uint32_t slot, std::span<const std::uint8_t> bytes, std::uint64_t frontier,
                           strix::state::RawRows index_rows) {
    impl_->restore_state(slot, bytes, frontier, index_rows);
}
std::vector<float> Engine::gate_residual(std::span<const std::uint32_t> tokens, unsigned layers, bool) {
    return impl_->gate_residual(tokens, layers);
}
std::vector<std::uint8_t> Engine::state_bytes(std::uint32_t slot) const { return impl_->state_bytes(slot); }
void Engine::set_profiling(bool on) { impl_->profiling = on; }
void Engine::set_split_frame(int mode) { impl_->split_override = mode < 0 ? -1 : mode ? 1 : 0; }
int Engine::split_frame() const { return impl_->split_override; }
const Profile& Engine::profile() const { return impl_->prof; }
std::uint32_t Engine::rank() const { return impl_->opt.rank; }

}  // namespace strix::glm::engine
