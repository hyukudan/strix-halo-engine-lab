#pragma once

// Internal state of the native MiniMax engine, shared by its execution phases.
#include "strix/exec/cohort_limits.hpp"
#include "strix/pair/tp_binding.hpp"
#include "strix/serve/slot_windows.hpp"
#include "strix/serve/forward_graphs.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "minimax/engine/route_identity.hpp"
#include "core/layer_set.hpp"
#include "core/trellis_tile_policy.hpp"
#include "core/trellis_wmma_tile_scope.hpp"
#include "core/i4_shadow.hpp"
#include "core/f16_dense_tall.hpp"
#include "core/hip_range_weight_loader.hpp"
#include "exec/hip_run_ahead.hpp"
#include "minimax/engine/mm_fast_i4.hpp"
// MiniMax M3.1 Flash engine, TP2 (see include/strix/minimax/engine.hpp and qualification notes).
//
// Layer flow (per call of n rows), identical to the G4 harness (tests/hip_minimax_g4.hip) so the teacher-forced gate is
// bitwise: q/k/v slices (EXL3) and the index projections (FP32 dense_t) on hn -> K1 prep (norms, RoPE, cache write)
// -> K2 scores / K3 select / K4 attention in groups of <= 8 rows -> o_proj input slice -> exchange X1 + fused
// post-exchange (h += p0 + p1, post-attention norm, router top-4) -> dense MLP or shared + routed experts (ascending
// expert id per token, batch invariant) -> exchange X2 + fused post-exchange (next input norm / final norm).
// Linears: strix_gemm for prefill / gate calls, strix_gemv for decode steps (<= 8 rows).
#include "strix/prefill_headless.hpp"
#include "strix/session/state_image.hpp"
#include "strix/minimax/engine.hpp"
#include "strix/plan/rank_split.hpp"
#include "strix/minimax/model_assets.hpp"
#include "strix/dist/communicator_hip.hpp"
#include "strix/head_argmax.hpp"
#include "strix/pair/prefill_group.hpp"
#include "strix/pair/handshake_hip.hpp"
#include "strix/serve/cohort_pair_hello.hpp"

#include "mm_kernels.hpp"
#include "strix/hip_minimax_moe.hpp"
#include "strix/hip_minimax_msa.hpp"
#include "minimax/attn/index_proj.hpp"
#include "minimax/attn/msa_fused.hpp"
#include "minimax/dspark/hip_minimax_dspark.hpp"
#include "draft_lin.hpp"
#include "prefill_timeline.hpp"
#include "minimax/xfer/minimax_xfer.hpp"
#include "minimax/pfx/pf_exchange.hpp"
#include "strix/sparse_select_policy.hpp"
#include "xport/exchange_format.hpp"
#include "minimax/pfx/pf_route.hpp"
#include "minimax/moe/mmx_moe.hpp"
#include "minimax/moe/mmx_prefill.hpp"
#include "minimax/moe/mmx_moe_traits.hpp"
#include "moe_core/exl3_rot_source.hpp"
#include "moe_core/grouped_policy.hpp"
#include "moe_core/route_tap_hip.hpp"
#include "minimax/rtxpf/fp32_identity.hpp"
#include "minimax/engine/mm_defaults.hpp"
#include "minimax/engine/mm_moment_tap.hpp"
#include "minimax/engine/mm_sp4_attn.hpp"
#include "minimax/engine/mm_hybrid_rot_lut.hpp"
#include "strix/hip_hybrid_rot_lut_overlay.hpp"
#include "core/resident_q8_rows.hpp"
#include "core/hip_pair_topk.hpp"
#include "strix/weight/lowbit_pack.hpp"
#include "strix/deploy/device.hpp"
#include "strix/env_flags.hpp"
#include "hip/core/hw_queue_probe.hpp"
#include "strix/route_receipt.hpp"

#include "strix/core/trellis_sdk.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <system_error>
#include <fstream>
#include <memory>
#include <optional>
#include <set>

// Startup initializes the same cached governed order used by MoE dispatch.
namespace strix::minimax::moe::opt {
const ::strix::moe_core::GroupedSplitContract& prefill_moe_order();
}

namespace strix::xport::hip { class PackedPairJoin; }

namespace strix::minimax::engine {

namespace engine_detail {

// Physical-device telemetry shares the deployment probe. Allocator admission and
// nested allocation guards below retain hipMemGetInfo's established behavior.
inline std::uint64_t device_used_bytes() {
    bool selected = false;
    for (const char* name : {"HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"})
        if (const char* value = ::strix::envcfg::lookup_unrecorded(name); value && *value) selected = true;
    if (!selected) {
        const auto facts = strix::deploy::probe_device();
        if (facts.mem_total_bytes) return facts.mem_total_bytes - facts.mem_free_bytes;
    }
    std::size_t free_bytes = 0, total_bytes = 0;
    detail::hip_ok(hipMemGetInfo(&free_bytes, &total_bytes), "meminfo");
    return total_bytes - free_bytes;
}

using namespace detail;
namespace msa = strix::minimax::msa;
namespace mh = strix::minimax::msa::hip;
namespace mmoe = strix::minimax::moe::opt;
namespace mfused = strix::minimax::msa::fused;
namespace mx = strix::minimax::xfer;
namespace rtxpf = strix::minimax::rtxpf;
using Clock = std::chrono::steady_clock;

static_assert(kv::pieces[kv::key].layers == kLayers && kv::rows[kv::key].width == kKV / pair::state::decl::minimax.world &&
              kv::rows[kv::value].width == kv::rows[kv::key].width && kv::rows[kv::index_key].width == msa::kIdxDim);
constexpr std::size_t kGatherRows = 256;  // G4's head gather chunk
constexpr std::uint32_t kMaxStepRows = 8;
constexpr std::size_t kControlBytes = std::size_t{64} << 10;
constexpr std::uint32_t kF32JobRing = 4096;  // FP32 prefill identity: job-table entries between two stream syncs

inline double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

inline void lib_ok(strix_status s, const std::string& what) {
    if (s != STRIX_SUCCESS) throw std::runtime_error("trellis " + what + ": " + strix_status_string(s));
}

template <class T> T* dalloc(std::size_t n) {
    T* p = nullptr;
    hip_ok(hipMalloc(&p, std::max<std::size_t>(n, 1) * sizeof(T)), "malloc");
    return p;
}
template <class T> T* dupload(const std::vector<T>& h) {
    T* p = dalloc<T>(h.size());
    hip_ok(hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice), "h2d");
    return p;
}
inline std::vector<float> transpose_f(const std::vector<float>& w, std::size_t n, std::size_t d) {  // [n][d] -> [d][n]
    std::vector<float> t(n * d);
    for (std::size_t o = 0; o < n; ++o)
        for (std::size_t i = 0; i < d; ++i) t[i * n + o] = w[o * d + i];
    return t;
}

inline bool env_flag(const char* name, bool def) {
    const char* v = ::strix::envcfg::lookup_unrecorded(name);
    return v == nullptr ? def : std::atoi(v) != 0;
}

inline bool kv_tile_available() {
    if (core::trellis_tile::wmma_override_available()) return true;
    static const bool reported = [] {
        std::printf("STRIX_MM_PF_KV_TILE: linked Trellis WMMA tile override unavailable\n");
        return true;
    }();
    (void)reported;
    return false;
}

// strix-trellis EXL3 linears, resident. Slices are built in ONE pinned staging buffer from O_DIRECT reads (never from
// file pages), then prepared; the layout is the G4 harness's (H128-aligned output / input slices).
class Lib {
public:
    explicit Lib(PackReader& pack) : pack_(pack) {
        strix_context_desc d{};
        d.struct_size = sizeof(d);
        d.abi_version = STRIX_TRELLIS_ABI_VERSION;
        d.device_ordinal = 0;
        lib_ok(strix_context_create(&d, &ctx_), "context");
        st_.struct_size = sizeof(st_);
        st_.abi_version = STRIX_TRELLIS_ABI_VERSION;
        st_.hip_stream = nullptr;
    }
    ~Lib() {
        load_.reset();  // the read workers stop and the copy stream is quiet before any destination goes away
        if (hash_file_ != nullptr) std::fclose(hash_file_);
        (void)hipDeviceSynchronize();
        for (auto w : all_) (void)strix_weights_destroy(w);
        for (void* p : arenas_) (void)hipFree(p);
        if (ws_) (void)hipFree(ws_);
        (void)strix_context_destroy(ctx_);
    }
    struct Lin {
        strix_weights w = nullptr;
        std::uint64_t rows = 0, cols = 0;  // N outputs, I inputs
        std::uint64_t bits = 0;
    };
    // One H128-aligned rank slice of an EXL3 linear assembled in its ticket's pinned staging (G4 layout): an output
    // slice [o0, o0 + n) keeps those outputs' tiles of every input row and the matching svh; an input slice
    // [i0, i0 + n) keeps the contiguous trellis rows and the matching suh (a partial sum to reduce across ranks).
    struct Staged {
        const std::uint8_t *tr = nullptr, *suh = nullptr, *svh = nullptr;
        std::uint64_t tr_bytes = 0, suh_bytes = 0, svh_bytes = 0, rows = 0, cols = 0, bits = 0;
    };
    // A slice as a load-queue manifest (core/weight_load_queue.hpp): its reads, the tile gather of an output slice,
    // and where each part lands in the ticket's staging. Built here from the pack's metadata; nothing is read yet.
    struct Plan {
        strix::core::WeightLoadManifest m;
        std::uint64_t tr = 0, suh = 0, svh = 0;  // staging offsets
        std::uint64_t tr_bytes = 0, suh_bytes = 0, svh_bytes = 0, rows = 0, cols = 0, bits = 0;
    };
    Plan plan_out(PackReader& pk, const std::string& prefix, std::uint64_t o0, std::uint64_t n) {
        const TensorInfo &tr = pk.info(prefix + ".trellis"), &suh = pk.info(prefix + ".suh"), &svh = pk.info(prefix + ".svh");
        if (o0 % 128 != 0 || n % 128 != 0 || o0 + n > svh.shape[0]) throw std::invalid_argument("bad output slice " + prefix);
        const std::uint64_t in_tiles = tr.shape[0], out_tiles = tr.shape[1], w = tr.shape[2] * 2;  // bytes per tile
        Plan p;
        // The whole trellis is read; the gather then packs this slice's tiles of every input row to the front of the
        // same staging (in place: row i moves down, never over a row not yet moved).
        p.tr = p.m.read(pk.source(tr), tr.offset, tr.bytes);
        const std::uint64_t at = p.tr, row = (n / 16) * w, stride = out_tiles * w, first = (o0 / 16) * w;
        if (row != stride)
            p.m.convert([=](std::uint8_t* st) {
                for (std::uint64_t i = 0; i < in_tiles; ++i) std::memmove(st + at + i * row, st + at + i * stride + first, row);
            });
        p.suh = p.m.read(pk.source(suh), suh.offset, suh.bytes);
        p.svh = p.m.read(pk.source(svh), svh.offset + o0 * 2, n * 2);
        pk.count_read(tr.bytes + suh.bytes + n * 2);
        p.tr_bytes = in_tiles * row;
        p.suh_bytes = suh.bytes;
        p.svh_bytes = n * 2;
        p.rows = n;
        p.cols = suh.shape[0];
        p.bits = tr.shape[2] / 16;
        return p;
    }
    Plan plan_in(const std::string& prefix, std::uint64_t i0, std::uint64_t n) {
        const TensorInfo &tr = pack_.info(prefix + ".trellis"), &suh = pack_.info(prefix + ".suh"), &svh = pack_.info(prefix + ".svh");
        if (i0 % 128 != 0 || n % 128 != 0 || i0 + n > suh.shape[0]) throw std::invalid_argument("bad input slice " + prefix);
        const std::uint64_t row_bytes = tr.shape[1] * tr.shape[2] * 2;
        Plan p;
        p.tr_bytes = (n / 16) * row_bytes;
        p.suh_bytes = n * 2;
        p.svh_bytes = svh.bytes;
        p.tr = p.m.read(pack_.source(tr), tr.offset + (i0 / 16) * row_bytes, p.tr_bytes);
        p.suh = p.m.read(pack_.source(suh), suh.offset + i0 * 2, p.suh_bytes);
        p.svh = p.m.read(pack_.source(svh), svh.offset, p.svh_bytes);
        pack_.count_read(p.tr_bytes + p.suh_bytes + p.svh_bytes);
        p.rows = svh.shape[0];
        p.cols = n;
        p.bits = tr.shape[2] / 16;
        return p;
    }
    // Prepared linears. The *_later forms only queue the slice: `dst` is filled when its staging is consumed, in
    // submit order, by a later call or by settle() / publish(), and must stay where it is until then.
    void out_slice_later(Lin& dst, const std::string& prefix, std::uint64_t o0, std::uint64_t n) { defer(dst, prefix, plan_out(pack_, prefix, o0, n)); }
    void in_slice_later(Lin& dst, const std::string& prefix, std::uint64_t i0, std::uint64_t n) { defer(dst, prefix, plan_in(prefix, i0, n)); }
    Lin out_slice(const std::string& prefix, std::uint64_t o0, std::uint64_t n) { return out_slice(pack_, prefix, o0, n); }
    // The same from another pack (a draft-only requant of a target tensor, Engine::attach_draft_head).
    Lin out_slice(PackReader& pk, const std::string& prefix, std::uint64_t o0, std::uint64_t n) {
        Lin l;
        defer(l, prefix, plan_out(pk, prefix, o0, n));
        settle();
        return l;
    }
    Lin in_slice(const std::string& prefix, std::uint64_t i0, std::uint64_t n) {
        Lin l;
        defer(l, prefix, plan_in(prefix, i0, n));
        settle();
        return l;
    }
    // The same slices as raw device buffers in the strix-trellis device layout (= file layout), for the MiniMax MoE
    // kernels (src/minimax/moe): trellis words, suh / svh FP16. The addresses are final at once; the bytes are in
    // device memory after publish().
    mmoe::Exl3 raw_out(const std::string& prefix, std::uint64_t o0, std::uint64_t n) { return raw(plan_out(pack_, prefix, o0, n)); }
    // From another pack into its own exact-size device allocation (not the 1 GiB arena chunks: a draft-only copy).
    mmoe::Exl3 raw_out(PackReader& pk, const std::string& prefix, std::uint64_t o0, std::uint64_t n) {
        const mmoe::Exl3 e = raw(plan_out(pk, prefix, o0, n), true);
        publish();
        return e;
    }
    mmoe::Exl3 raw_in(const std::string& prefix, std::uint64_t i0, std::uint64_t n) { return raw(plan_in(prefix, i0, n)); }
    // Raw bytes of a plain tensor to device memory; in device memory after publish().
    void upload_raw(const std::string& name, void* dst) {
        const TensorInfo& t = pack_.info(name);
        constexpr std::uint64_t chunk = std::uint64_t{64} << 20;
        for (std::uint64_t off = 0; off < t.bytes; off += chunk) {
            const std::uint64_t n = std::min(chunk, t.bytes - off);
            strix::core::WeightLoadManifest m;
            m.upload(m.read(pack_.source(t), t.offset + off, n), n, static_cast<std::uint8_t*>(dst) + off);
            (void)loader().queue.submit(std::move(m));
        }
        pack_.count_read(t.bytes);
        note_raw("U:" + name, dst, t.bytes, nullptr, 0, nullptr, 0);
    }
    // Every queued prepared linear is prepared (its `dst` is filled).
    void settle() {
        while (!pending_.empty()) consume_front();
    }
    // End-of-load publication: settle(), then the one wait for every raw upload.
    void publish() {
        if (!load_) return;
        settle();
        load_->queue.publish();
        close_hashes();
    }
    // Publishes, then gives the staging (pinned pool, read workers, copy stream) back.
    void release_staging() {
        if (!load_) return;
        publish();
        const auto st = load_->queue.stats();
        if (st.tickets > 16)
            std::fprintf(stderr, "strix-minimax %s\n", strix::core::weight_load_line(st, load_->up.peak_pinned_bytes(), load_->queue.options()).c_str());
        load_.reset();
    }
    // Failure-path cleanup (destructors): the queue is cancelled and its copies drained, nothing is prepared or
    // published and nothing throws. Linears still pending stay unfilled: their owner is being unwound.
    void drop_staging() noexcept {
        if (!load_) return;
        load_->queue.cancel();
        pending_.clear();
        load_.reset();
    }
    // out[t][N] = in[t][I] @ W; gemv (the decode entry point) when `gemv`, else gemm.
    void mm(const Lin& l, const float* in, float* out, std::uint64_t t, bool gemv, hipStream_t stream = nullptr) {
        if (t == 0) return;
        strix_matmul_desc d{};
        strix_matmul_desc_init(&d);
        d.weights = l.w;
        set(d.input, const_cast<float*>(in), t, l.cols);
        set(d.output, out, t, l.rows);
        std::uint64_t bytes = 0;
        lib_ok(strix_matmul_workspace_bytes(ctx_, &d, &bytes), "workspace");
        if (bytes > ws_bytes_) {
            if (reserved_ && grows_++ == 0)  // a shape reserve() did not see: the stall it removes is back for this one
                std::fprintf(stderr, "strix-minimax: matmul workspace grows past the start-up reserve (%llu -> %llu bytes, %llu x %llu, %llu rows)\n",
                             static_cast<unsigned long long>(ws_bytes_), static_cast<unsigned long long>(bytes),
                             static_cast<unsigned long long>(l.rows), static_cast<unsigned long long>(l.cols),
                             static_cast<unsigned long long>(t));
            hip_ok(hipDeviceSynchronize(), "sync");
            if (ws_) hip_ok(hipFree(ws_), "free");
            hip_ok(hipMalloc(&ws_, bytes), "workspace");
            ws_bytes_ = bytes;
            ++ws_generation_;
        }
        d.workspace = bytes ? ws_ : nullptr;
        d.workspace_bytes = bytes ? ws_bytes_ : 0;
        auto st = st_;
        st.hip_stream = stream;
        lib_ok(gemv ? strix_gemv(ctx_, &d, &st) : strix_gemm(ctx_, &d, &st), gemv ? "gemv" : "gemm");
    }

    [[nodiscard]] std::uint64_t workspace_generation() const noexcept { return ws_generation_; }

    // The largest workspace mm(l, in, out, t, .) needs for t = 1..t_max (host-only queries on the given buffers, which
    // must hold t_max rows of l.cols / l.rows floats).
    std::uint64_t workspace_bound(const Lin& l, float* in, float* out, std::uint64_t t_max) const {
        std::uint64_t most = 0;
        for (std::uint64_t t = 1; t <= t_max; ++t) {
            strix_matmul_desc d{};
            strix_matmul_desc_init(&d);
            d.weights = l.w;
            set(d.input, in, t, l.cols);
            set(d.output, out, t, l.rows);
            std::uint64_t bytes = 0;
            lib_ok(strix_matmul_workspace_bytes(ctx_, &d, &bytes), "workspace");
            most = std::max(most, bytes);
        }
        return most;
    }
    // Start-up allocation of the workspace (gap audit 14): mm() then never synchronises / frees / allocates for a shape
    // the reserve covered (the grow path stays for any other and prints once).
    void reserve_workspace(std::uint64_t bytes) {
        if (bytes > ws_bytes_) {
            hip_ok(hipDeviceSynchronize(), "sync");
            if (ws_) hip_ok(hipFree(ws_), "free");
            hip_ok(hipMalloc(&ws_, bytes), "workspace");
            ws_bytes_ = bytes;
            ++ws_generation_;
        }
        reserved_ = true;
    }
    [[nodiscard]] std::uint64_t workspace_bytes() const { return ws_bytes_; }
    [[nodiscard]] std::uint64_t workspace_grows() const { return grows_; }

    // Identity gate (STRIX_LOAD_HASH_OUT): one line per loaded slice, in load order.
    void note_prepared(const std::string& what, std::uint64_t h) {
        if (hash_file_ != nullptr) std::fprintf(hash_file_, "P %s %016llx\n", what.c_str(), static_cast<unsigned long long>(h));
    }
    struct RawNote {
        std::string name;
        const void* p[3];
        std::uint64_t n[3];
    };
    void note_raw(const std::string& name, const void* a, std::uint64_t na, const void* b, std::uint64_t nb, const void* c, std::uint64_t nc) {
        if (hash_file_ != nullptr) raws_.push_back({name, {a, b, c}, {na, nb, nc}});
    }
    void open_hashes() {
        if (hash_file_ != nullptr) return;
        if (const char* out = strix::envcfg::text("STRIX_LOAD_HASH_OUT")) {
            hash_file_ = std::fopen(out, hash_opened_ ? "a" : "w");
            if (hash_file_ == nullptr) throw std::runtime_error("STRIX_LOAD_HASH_OUT: cannot write the hash file");
            hash_opened_ = true;
        }
    }
    void close_hashes() {  // device read-back of the raw slices, after their uploads completed
        if (hash_file_ == nullptr) return;
        for (const auto& r : raws_) {
            std::fprintf(hash_file_, "R %s", r.name.c_str());
            for (int k = 0; k < 3; ++k)
                if (r.p[k] != nullptr)
                    std::fprintf(hash_file_, " %016llx", static_cast<unsigned long long>(strix::core::device_weight_hash64(r.p[k], r.n[k])));
            std::fprintf(hash_file_, "\n");
        }
        raws_.clear();
        std::fclose(hash_file_);
        hash_file_ = nullptr;
    }
private:
    bool reserved_ = false;
    std::uint64_t grows_ = 0;
    // Resident pinned staging of a load (STRIX_LOAD_STAGING_MIB overrides): the largest ticket is the whole lm_head
    // trellis (~1.3 GiB with its size class); the rest is read-ahead for the workers.
    static constexpr std::uint64_t kStageBudget = std::uint64_t{2} << 30;
    // How many queued prepared linears may wait for the GPU before a submit prepares the oldest itself.
    static constexpr std::size_t kBacklog = 1024;
    struct Load {
        strix::core::HipWeightUploader up;
        strix::core::WeightLoadQueue queue;
        explicit Load(const strix::core::WeightLoadOptions& o) : queue(up, o) {}
    };
    Load& loader() {
        if (!load_) {
            load_ = std::make_unique<Load>(strix::core::weight_load_options_from_environment(kStageBudget));
            open_hashes();
        }
        return *load_;
    }
    struct Pending {
        strix::core::WeightLoadQueue::Ticket ticket;
        Lin* dst;
        std::string what;
        std::uint64_t tr, suh, svh, tr_bytes, suh_bytes, svh_bytes, rows, cols, bits;
    };
    void defer(Lin& dst, const std::string& what, Plan p) {
        p.m.hold();
        p.m.output(p.tr, p.tr_bytes);
        p.m.output(p.suh, p.suh_bytes);
        p.m.output(p.svh, p.svh_bytes);
        auto& q = loader().queue;
        pending_.push_back({q.submit(std::move(p.m)), &dst, what, p.tr, p.suh, p.svh, p.tr_bytes, p.suh_bytes, p.svh_bytes, p.rows, p.cols, p.bits});
        // Prepare what the workers already read (the reads of the slices behind it go on meanwhile); never wait here
        // unless the backlog is full.
        while (!pending_.empty() && (pending_.size() > kBacklog || q.read_done(pending_.front().ticket))) consume_front();
    }
    void consume_front() {
        const Pending p = pending_.front();
        pending_.pop_front();
        auto& q = load_->queue;
        const std::uint8_t* st = q.take(p.ticket);  // prepare_parts finishes its upload before returning
        if (hash_file_ != nullptr) note_prepared(p.what, q.hash(p.ticket));
        *p.dst = prepared(p.what, Staged{st + p.tr, st + p.suh, st + p.svh, p.tr_bytes, p.suh_bytes, p.svh_bytes, p.rows, p.cols, p.bits});
        q.release(p.ticket);
    }
    Lin prepared(const std::string& what, const Staged& g) {
        strix_exl3_parts_desc p{};
        p.struct_size = sizeof(p);
        p.abi_version = STRIX_TRELLIS_ABI_VERSION;
        p.transport_version = STRIX_TRELLIS_TRANSPORT_VERSION;
        p.bits_x2 = static_cast<std::uint32_t>(2 * g.bits);
        p.rows = g.rows;
        p.columns = g.cols;
        p.codebook = STRIX_CODEBOOK_MUL1;
        p.marker = STRIX_EXL3_MARKER_MUL1;
        p.trellis = {g.tr, g.tr_bytes};
        p.suh = {g.suh, g.suh_bytes};
        p.svh = {g.svh, g.svh_bytes};
        Lin l;
        lib_ok(strix_stage_resident_weights_parts(ctx_, &p, &st_, &l.w), "prepare " + what);
        l.rows = g.rows;
        l.cols = g.cols;
        l.bits = g.bits;
        all_.push_back(l.w);
        return l;
    }
    // Bump allocation in 1 GiB device chunks (tens of thousands of expert slices).
    std::uint8_t* arena(std::uint64_t bytes) {
        bytes = (bytes + 255) & ~std::uint64_t{255};
        if (arena_left_ < bytes) {
            const std::uint64_t chunk = std::max<std::uint64_t>(bytes, std::uint64_t{1} << 30);
            void* p = nullptr;
            hip_ok(hipMalloc(&p, chunk), "arena");
            arenas_.push_back(p);
            arena_next_ = static_cast<std::uint8_t*>(p);
            arena_left_ = chunk;
        }
        std::uint8_t* r = arena_next_;
        arena_next_ += bytes;
        arena_left_ -= bytes;
        return r;
    }
    mmoe::Exl3 raw(Plan g, bool own = false) {
        const std::uint64_t bytes = g.tr_bytes + 256 + g.suh_bytes + 256 + g.svh_bytes;
        std::uint8_t* d = nullptr;
        if (own) {
            void* p = nullptr;
            hip_ok(hipMalloc(&p, bytes), "raw");
            arenas_.push_back(p);
            d = static_cast<std::uint8_t*>(p);
        } else {
            d = arena(bytes);
        }
        std::uint8_t* d_suh = d + ((g.tr_bytes + 255) & ~std::uint64_t{255});
        std::uint8_t* d_svh = d_suh + ((g.suh_bytes + 255) & ~std::uint64_t{255});
        g.m.upload(g.tr, g.tr_bytes, d);
        g.m.upload(g.suh, g.suh_bytes, d_suh);
        g.m.upload(g.svh, g.svh_bytes, d_svh);
        (void)loader().queue.submit(std::move(g.m));
        note_raw("#" + std::to_string(raw_seq_++), d, g.tr_bytes, d_suh, g.suh_bytes, d_svh, g.svh_bytes);
        mmoe::Exl3 e;
        e.trellis = reinterpret_cast<const std::uint32_t*>(d);
        e.suh = reinterpret_cast<const std::uint16_t*>(d_suh);
        e.svh = reinterpret_cast<const std::uint16_t*>(d_svh);
        e.input = static_cast<std::uint32_t>(g.cols);
        e.output = static_cast<std::uint32_t>(g.rows);
        e.bits = static_cast<std::uint32_t>(g.bits);
        return e;
    }
    static void set(strix_tensor_desc& t, float* p, std::uint64_t rows, std::uint64_t width) {
        t.data = p;
        t.buffer_bytes = rows * width * sizeof(float);
        t.dtype = STRIX_DTYPE_F32;
        t.rank = 2;
        t.shape[0] = rows;
        t.shape[1] = width;
        t.strides[0] = width;
        t.strides[1] = 1;
    }
    PackReader& pack_;
    strix_context ctx_ = nullptr;
    strix_stream st_{};
    void* ws_ = nullptr;
    std::uint64_t ws_bytes_ = 0;
    std::uint64_t ws_generation_ = 0;
    std::unique_ptr<Load> load_;
    std::deque<Pending> pending_;
    std::uint64_t raw_seq_ = 0;
    std::FILE* hash_file_ = nullptr;
    bool hash_opened_ = false;
    std::vector<RawNote> raws_;
    std::vector<strix_weights> all_;
    std::vector<void*> arenas_;
    std::uint8_t* arena_next_ = nullptr;
    std::uint64_t arena_left_ = 0;
};
using Lin = Lib::Lin;

struct Mlp {
    Lin g, u, d;
};
struct Layer {
    Lin q, k, v, o;
    // STRIX_MM_LINEARS: raw copies of the decode linears for src/minimax/moe enqueue_linears (q/k/v/o, dense MLP)
    mmoe::Exl3 rq{}, rk{}, rv{}, ro{};
    mmoe::ExpertSlices rdense{};
    _Float16 *wiq16 = nullptr, *wik16 = nullptr;
    _Float16 *wiq16b = nullptr, *wik16b = nullptr;
    _Float16* wip = nullptr;  // packed index projection (pack_index_proj layout); only the selected layouts are resident
    float *wiq = nullptr, *wik = nullptr, *norm[4] = {}, *w_post = nullptr, *w_next = nullptr, *wr = nullptr, *wb = nullptr;
    core::f16_dense_tall::DeviceStorage<std::uint16_t> wr16;  // FAST router weights, owned even during constructor unwinding
    bool moe = false;
    Mlp dense, shared;
    std::vector<Mlp> experts;
    // STRIX_MM_MOE=opt: raw rank slices for src/minimax/moe (host array for prefill, device array for decode)
    std::vector<mmoe::ExpertSlices> experts_raw;
    mmoe::ExpertSlices* experts_raw_d = nullptr;
    mmoe::ExpertSlices shared_raw{};
    mmoe::I4Source i4src{};      // read-only converter tables; EXL3 remains resident
    void* i4src_base = nullptr;
};

}  // namespace engine_detail

using namespace detail;
using namespace engine_detail;

struct Engine::Impl {
    Options opt;
    const pair::TpBinding resident;
    const unsigned kQLocal, kKVLocal, kIdxLocal, kDenseLocal, kExpertLocal;
    dist::Communicator& comm;
    PackReader pack;
    Lib lib;
    std::vector<Layer> layers;
    float* w_in0 = nullptr;
    std::uint16_t* embed = nullptr;  // [vocab][6144] BF16, replicated
    Lin head;
    std::uint64_t vn = 0;
    // STRIX_MM_DECODE_SP4 (mm_sp4_attn.hpp): decode rows (<= 8) of q/k/v/o and of the head read this rank's slices of a
    // Strix pack SP4 image through the shared small-M SP4 launch; prefill and every other call keep the trellis image.
    struct Sp4Layer {
        strix::weight::ResidentMatrixView q, k, v, o;
    };
    std::vector<Sp4Layer> sp4_layers;
    strix::weight::ResidentMatrixView sp4_head{};
    void* sp4_arena = nullptr;
    bool sp4_attn_on = false, sp4_head_on = false;
    std::unique_ptr<sp4attn::MomentTap> mom_tap;  // STRIX_MM_MOMENTS_OUT (rank 0, gate_logits windows)
    // activations, max_rows rows
    float *h = nullptr, *hn = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *iq = nullptr, *ik = nullptr, *attn = nullptr,
          *big1 = nullptr, *big2 = nullptr, *xe = nullptr, *ye = nullptr, *part = nullptr, *remote = nullptr, *logits = nullptr,
          *scores = nullptr, *partial = nullptr, *wts4_d = nullptr;
    mutable strix::core::HipPairTopkScratch pair_topk_scratch;
    std::uint32_t* route_tap_ids_d = nullptr;  // decode route tap scratch (lazy; only with a STRIX_MOE_ROUTES_* switch)
    float* route_tap_w_d = nullptr;
    // routes of the current call: [ids n x 4][weights n x 4] (post-exchange output), and the per-expert packing
    // [rows (n x 4)][weights (n x 4)], each moved with ONE pinned copy per MoE layer
    std::uint32_t *route_d = nullptr, *route_h = nullptr, *pack_d = nullptr, *pack_h = nullptr;
    std::uint8_t *ctl_local = nullptr, *ctl_remote = nullptr;
    std::uint32_t *ids_d = nullptr, *idx = nullptr, *cnt = nullptr, *rows_d = nullptr, *tok_d = nullptr, *am_local = nullptr,
                  *am_remote = nullptr;
    std::array<std::uint16_t*, kv::rows.size()> cache{};  // each plane: [slot][layer][position]
    msa::RopeRow* d_rope = nullptr;
    std::uint64_t* d_pos = nullptr;
    std::uint64_t calls = 0, controls = 0;
    bool profiling = false;
    bool pf_table_stats = false;
    std::uint64_t pf_table_calls = 0;
    double pf_table_host_ms = 0;
    Profile prof;
    std::unique_ptr<PrefillTimeline> timeline;
    PrefillTimeline* tl = nullptr;
    bool gemv = false;  // linears of the current call
    bool fused = false;  // STRIX_MM_STAGING=fused
    bool shared_first = false;  // STRIX_MM_SHARED_FIRST=1: shared expert enqueued before the route copy
    hipStream_t route_stream = nullptr;
    hipStream_t idx_side = nullptr;  // concurrent index projection (decode): side stream + per-layer events
    std::vector<hipEvent_t> idx_fork, idx_join;
    std::vector<hipEvent_t> pf_idx_fork, pf_idx_join;
    std::vector<hipEvent_t> pf_idx_fork_device, pf_idx_join_device;
    int pf_idx_conc = 0;  // 0 off, 1 original events, 2 device-only event fences
    int pf_kv_tile = -2;  // STRIX_MM_PF_KV_TILE: -1 off, -2 auto (default), otherwise config index
    std::set<std::pair<std::size_t, int>> pf_kv_receipts;
    core::trellis_tile::Witness pf_kv_witness;
    std::size_t pf_idx_member = 0;
    hipEvent_t routes_ready = nullptr;
    float* xs = nullptr;  // shared expert output
    bool attn_fused = true;  // STRIX_MM_ATTN (runtime, default fused; =off: per-row K1-K4): decode MSA in fused launches
    std::uint16_t** cache_tab_h = nullptr;  // per step: [layer][3][row] cache pointers (k, v, index key)
    std::uint16_t** cache_tab_d = nullptr;
    // cache_tab_d holds the table of (tab_seqs, tab_slots) while tab_valid: a step with the same slot set skips the
    // rebuild and the H2D. tab_free: the H2D that read cache_tab_h has retired, so the pinned table may be rewritten
    // (checked before every rewrite, so an exception between enqueue and the step's final sync is safe; no fence).
    bool tab_valid = false;
    std::size_t tab_seqs = 0;
    std::array<std::uint32_t, kMaxStepRows> tab_slots{};
    hipEvent_t tab_free = nullptr;
    // embed_rows' pinned token staging (async H2D on the null stream); tok_free guards its rewrite like tab_free.
    std::uint32_t* tok_h = nullptr;
    hipEvent_t tok_free = nullptr;
    bool step_event = ::strix::envcfg::strict_flag("STRIX_MM_STEP_EVENT", false);
    hipEvent_t warm_done = nullptr;
    std::uint32_t* ticket = nullptr;
    msa::RopeRow* step_rope = nullptr;  // per step: the rows' RoPE rows and positions (contiguous)
    std::uint64_t* step_pos = nullptr;
    // fused MSA grouping of the current step: rows in distinct slots (seqs = n, 1 row each) or one slot's verify
    // window (1 sequence, n consecutive rows); 0 = mixed (per-row K1-K4 path)
    struct DecodeTile {
        std::size_t first, rows;
        route::StepLayout layout;
    };
    std::vector<DecodeTile> decode_tiles;
    std::size_t step_tile = 0, step_row = 0;
    std::uint32_t step_seqs = 0, step_rows_per_seq = 0;
    mx::Exchanger* xf = nullptr;  // exchange module (decode steps), set by the app
    bool xfer_on = false;         // STRIX_MM_XFER (runtime switch once an exchanger is set)
    std::uint32_t* out_ids_d = nullptr;  // argmax_exchange output (one id per row)
    std::optional<exec::HipRunAhead> run_ahead;
    bool use_xfer() const { return xf != nullptr && xfer_on && gemv; }
    bool index_conc = false;  // STRIX_MM_INDEX_CONC=1 (runtime): decode index projection on a side stream, concurrent with q/k/v
    bool attend_diet = false;  // STRIX_MM_ATTEND_DIET (default ON via mm_defaults): v3 at its 32 KB LDS on route::attend_n2_sparse grids
    bool attend4_decode = false;  // STRIX_MM_ATTEND4_DECODE (default ON via mm_defaults): v4, one head per wave, on the same grids
    std::uint64_t select_once_calls = 0;  // decode attention calls that took the selection-once route (diagnostic)
    bool select_once = false;  // STRIX_MM_SELECT_ONCE (default ON via mm_defaults): one selection launch per (row, KV head) on route::select_once calls
    bool select_short_skip = true;  // STRIX_SELECT_SHORT_SKIP (default on): dense decode steps skip the iq projection (no reader)
    // MSA selection geometry: blocks of kBlock positions, kTopK kept, the newest unfinished block is ranked too.
    static constexpr strix::sparse_select::Geometry kMsaSelect{msa::kBlock, msa::kTopK, true};
    // decode fused exchange boundary (decode, module path; qualification notes), same bits:
    bool xb_wait = false;     // STRIX_MM_XB_WAIT=1: post_exchange waits for the peer's partial in-kernel (recv_view) instead of a stream wait packet
    // STRIX_MM_DECODE_WIRE_BF16 (defaults::decode_wire): the decode joins through the shared pair adapter
    // (xport/pair_exchange_adapter_hip.hpp PackedPairJoin: send packs into the TX slot, receive gives the rank-ordered
    // wire operands and the in-kernel wait, settle reads its host-coherent invalid counter). f32: no join object; the
    // module path below stays as it is. The adapter is included by engine_decode.hip only (its sole user), so the other
    // engine TUs keep their machine code.
    strix::xport::ExchangeFormat decode_fmt = strix::xport::ExchangeFormat::f32;
    struct DecodeJoinDelete {
        void operator()(strix::xport::hip::PackedPairJoin* join) const noexcept;
    };
    std::unique_ptr<strix::xport::hip::PackedPairJoin, DecodeJoinDelete> decode_join;
    void bind_decode_join(strix::xport::ExchangeFormat format);
    void settle_decode_join(bool agree);
    bool xb_inplace = false;  // STRIX_MM_XB_INPLACE=1: o_proj / FFN producers write the module's TX slot, a publish kernel replaces the copy
    float* xb_tx = nullptr;   // the TX slot send_buffer() handed to the producers of the next exchange (XB_INPLACE), else null
    std::uint64_t xb_count[6] = {0, 0, 0, 0, 0, 0};  // in-kernel wait / in-place producer / prepare fold / self-publish / warms / ilp posts
    bool xb_postilp = false;  // STRIX_MM_XB_POSTILP=1|2: post_exchange loads-first (1) or partials staged through LDS (2), same bits
    unsigned xb_postilp_mode = 2;
    bool xb_pub = false;       // STRIX_MM_XB_PUBLISH=1 (with XB_INPLACE): the in-place producer publishes itself (lean), no publish launch
    mmoe::PublishTarget xb_pt{};  // the target handed to the producers of the next exchange (flag null: none)
    bool xb_published = false;    // the producer enqueued for xb_tx carries xb_pt
    // Split-producer chunk frames (STRIX_XPORT_SPLIT_ROWS, defaults::split_frame_policy): resolved once, decided per step by rows.
    strix::xport::SplitFramePolicy split_policy{};
    int split_override = -1;  // Engine::set_split_frame (benches): -1 resolved policy, 0 off, 1 on (from SplitFramePolicy::kMinRows)
    [[nodiscard]] bool split_on(unsigned n) const {
        using P = strix::xport::SplitFramePolicy;
        return split_override >= 0 ? P{split_override == 1 ? P::Mode::on : P::Mode::off, 0}.on(n) : split_policy.on(n);
    }
    bool xb_split_ask = false;                 // this message's producers may split (policy on for the rows, default producer forms)
    bool xb_split = false;                     // the producer of xb_tx split it: the message is SplitLayout{n, 6144, 3072}
    mmoe::PublishTarget xb_head_pt{};          // the head part's target (Channel::head_target)
    static constexpr unsigned kSplitHead = kHidden / 2;
    unsigned xb_warm_mb = 8;      // STRIX_MM_XB_WARM=MB (0 = off; default 8, exchange boundary set): per exchange, warm up to MB of the next phase's weights
    hipStream_t xb_warm_stream = nullptr;  // side stream: waits for each message's TX flag, then the warm kernel
    unsigned* xb_warm_sink = nullptr;
    unsigned xb_warm_o_mb = 8;    // STRIX_MM_XB_WARM_O=MB (0 = off; default 8): during each layer's MSA, warm up to MB of its o_proj on the warm stream
    std::vector<hipEvent_t> xb_attn_ev;  // per layer: q/k/v and index projections done (the warm's gate), re-recorded each step
    std::uint64_t xb_warm_o_count = 0;
    bool xb_prep = false;      // STRIX_MM_XB_PREP=1: the FFN post_exchange writes the next layer's q/k/v input transform (no prepare launch)
    bool xb_fold = true;       // exchange row fold when the module has fold slots (STRIX_MMX_FOLD=rows)
    bool xb_prepped = false;   // the next q/k/v call's inputs were transformed by the post_exchange just enqueued
    unsigned xb_layers = 0;    // layers of the current layers_forward call (the fold needs a next layer)
    bool index_attn = true;  // STRIX_MM_INDEX_PROJ (runtime; default attn = index_proj, decode and prefill)
    bool index_decode = true;  // STRIX_MM_INDEX_DECODE (runtime, default 1; =0: tiled dense_t form): decode rows on index_proj_decode_kernel
    bool index_tiled = true;  // STRIX_MM_INDEX_PROJ (runtime; default tiled, =off: dense_t): index q/k projections, token-tiled, F16 weights
    unsigned index_layouts_loaded = 0;
    bool index_weights_ready = false;

    void require_index_policy(route::IndexProjection policy) const {
        if (index_weights_ready) route::require_index_layouts(index_layouts_loaded, route::index_projection_layouts(policy));
    }
    bool attn_prefill_fused = true;  // STRIX_MM_ATTN_PREFILL (runtime; default fused, =off: K1-K4): prefill MSA in fused 16-row windows
    bool pf_idx_tile = false;
    unsigned pf_msa_scratch_mb = 1152;  // STRIX_MM_PF_MSA_SCRATCH_MB: prefill MSA window scratch cap (former 512)
    bool pf_dense_o = true;  // STRIX_MM_PF_DENSE_O (default ON): prefill o_proj on the v4 core for full 4096-row pieces; =0 library
    bool pf_dense_qkv = true;  // STRIX_MM_PF_DENSE_QKV (default ON): prefill q/k/v in one v4-core call from 1024 rows (same bits as strix_gemm); =0 library
    unsigned pf_idx_rows = 32;
    unsigned pf_msa_rework = 10;  // STRIX_MM_PF_MSA_REWORK: prefill only, default 10 (in-block chunk loop, LDS-staged block list/partials, no global partials); =8 (= 7 with the 16-key tile max as an exact ds_swizzle lane tree) / =7 / =6 / =5 / =3 previous defaults, =0 original, =9 DPP diagnostic
    // STRIX_MM_PF_MSA_FLASH (FAST, lossy, opt-in; 1 | 2): prefill MSA attention of windows > 8 rows on the shared BF16 WMMA key-split
    // flash core instead of the exact in-block kernel; selection, block lists and K/V caches unchanged. Governed rows of the
    // MiniMax FAST prefill profile (mm_profile_table.hpp; STRIX_MM_FAST_PREFILL=1 selects msa-flash-bf16-l40-v1).
    unsigned pf_msa_flash = 0;
    // its layers: the q finish writes q's BF16 image after norm + RoPE for the flash core's query_op (bitwise, half
    // the q bytes); default on, STRIX_MM_PF_MSA_Q16=0 keeps the FP32 q and the flash prologue
    bool pf_msa_q16 = true;  // read after defaults::apply(), including baseline and explicit overrides
    std::string pf_msa_flash_asked = "default";  // receipt: "default", the explicit value or "fast_prefill"
    strix::core::LayerSet pf_msa_flash_layers;  // STRIX_MM_PF_MSA_FLASH_LAYERS: layers that use it (unset: defaults::kMsaFlashLayers)
    // STRIX_MM_PF_IDX_WMMA=1 (minimax-index-proj-wmma-v1): prefill index projections (rows > 8) of the layers in
    // pf_idx_wmma_layers on the shared FP16 WMMA core; pf_idx_xt = its x16 tiles (max_rows x 6144 FP16).
    bool pf_idx_wmma = false;
    std::string pf_idx_wmma_asked = "default";
    strix::core::LayerSet pf_idx_wmma_layers;
    _Float16* pf_idx_xt = nullptr;
    std::size_t pf_idx_xt_rows = 0;
    // STRIX_MM_PF_HEADLESS (default ON, exact): the last layer of a headless chunk runs cache-only (strix/prefill_headless.hpp):
    // q/k/v + index projections and the cache prep unchanged, no attention / o_proj / exchanges / FFN for that chunk.
    bool pf_headless = true;
    // STRIX_MM_PF_FLASH_KEYS (default 2 = key halves, schedule only, same bits): FAST flash key-fragment load schedule
    // (PrefillView::flash_keys; 0 = incumbent, 1 = keys first). Bench: scripts/bench/mmattn.
    unsigned pf_flash_keys = 2;
    unsigned pf_rg_rows = 0;  // STRIX_MM_PF_MSA_RG_ROWS=0 (auto) | 4 | 8: row-group flash rows per work-group (same bits)
    std::array<std::uint64_t, 7> pf_flash_launches{};
    // STRIX_MM_PF_DENSE_MLP prefers v4 for 4096-row pieces. STRIX_MM_PF_DENSE_TAIL_FIXED=1 (opt-in, identity
    // mmx-pf-linear-s1-v2) also requires it with the invariant order wherever the library split differs (any tail).
    bool pf_dense_mlp = true;
    bool pf_dense_tail_fixed = false;
    bool pf_headless_logged = false;
    std::uint64_t pf_headless_chunks = 0;  // chunks that ran their last layer cache-only
    std::uint64_t pf_dense_mlp_calls = 0;  // preferred 4096-row v4 MLP pieces (A/B coverage)
    bool pf_msa_batch = true;  // STRIX_MM_PF_MSA_BATCH (default ON, exact measurement): independent scratch per prefill window
    unsigned pf_msa_windows = 0;
    float *pf_scores = nullptr, *pf_partial = nullptr;
    std::uint32_t *pf_idx = nullptr, *pf_cnt = nullptr, *pf_ticket = nullptr;
    void set_prefill_msa_rework(unsigned mode) {
        if (mode > 10) throw std::invalid_argument("prefill MSA rework must be 0..10");
        pf_msa_rework = mode;
    }
    bool pf_attend4 = true;  // STRIX_MM_PF_ATTEND4 (default ON, exact measurement): prefill windows use v4, two heads per wave
    std::uint16_t** pf_tab_h = nullptr;  // prefill: [member][layer][3] cache pointers of the call's slot(s)
    std::size_t pf_tab_member = 0;       // the multi-slot unit member whose table the attention reads (0 otherwise)
    float* pf_heads_d = nullptr;         // multi-slot prefill: the members' last final-normed rows (one head call)
    std::uint16_t** pf_tab_d = nullptr;
    std::uint32_t pf_tab_slot = ~0U;  // immutable cache allocation/layout; decode has its own table
    bool linears_loaded = true;  // STRIX_MM_LINEARS (load time; default on; =off: no raw copies, =load: loaded but off)
    bool dense_raw_only = false;  // true when raw q/k/v/o + dense MLP serve both decode and all prefill widths (no <strix_trellis.h> duplicate)
    bool linears_opt = true;     // decode linears on enqueue_linears (runtime switch once loaded)
    bool lin_sched_safe = false; // non-publishing sites use per-site schedule unless STRIX_MMX_LINEAR_V was set explicitly
    void* lin_ws = nullptr;
    bool moe_opt = true;  // STRIX_MM_MOE (load time; default opt, =off: G4 chain): MoE layers on the src/minimax/moe kernels
    mmoe::MoeWorkspace moe_ws{};
    // Only enqueue_prefill_moe uses this workspace, always on the default stream, including interleaved chunks.
    void* pf_ws = nullptr;
    std::size_t pf_ws_bytes = 0;
    //: prefill exchange module (pf_active only inside prefill()) and the chunk-interleaved schedule
    strix::minimax::pfx::Exchanger* pf = nullptr;
    bool pf_on = false, pf_active = false, pf_interleave = true;  // interleave ON by default (measurement: exact, 8K -11.5 %)
    bool pf_force_comm = false;                // STRIX_MM_PF_INTERLEAVE=comm: the communicator backend even with the module on
    bool pf_router_batch = true;               // STRIX_MM_PF_ROUTER_BATCH: prefill only, default ON (prefill measurement exact); =0 off
    unsigned pf_slabs = 0;                     // STRIX_MM_PFX_SLABS=2..8: consumer-side row slabs of the FP32 prefill exchange; 0/1 = off (default)
    unsigned pf_router_rows = 32;               // STRIX_MM_PF_ROUTER_ROWS: 32 (default: tiled scores, weights read once per 16 rows), 4 or 8; same bits
    float* router_scratch = nullptr;           // tiled router scores [2][128][rows] (STRIX_MM_PF_ROUTER_ROWS=32)
    // STRIX_MM_PF_ROUTER_WMMA=1 (FAST mm-pf-router-wmma-v1, opt-in; defaults::prefill_policy): the tiled router's product
    // on the shared FP16 WMMA core for the layers of STRIX_MM_PF_ROUTER_WMMA_LAYERS (default 40-59), same scores scratch
    // and selection; router_flags = its overflow guard (T rows, zero).
    bool pf_router_wmma = false;
    strix::core::LayerSet pf_router_wmma_layers;
    core::f16_dense_tall::DeviceStorage<std::uint32_t> router_flags;
    bool pf_tx_uncached = false;              // STRIX_MM_PF_TX_UNCACHED: prefill producers write uncached TX
    // Multi-slot prefill units (prefill_slots): the routed experts of a unit's members in ONE group-wide call. A short
    // member (198 rows: ~6 rows per local expert) reads every local expert's weights (~77 GiB per rank) per call, so a
    // unit of 4 reads them once instead of four times (the long-prompt automatic MoE width, half the chunks of >= 8, is 1
    // for a unit of 4). The workspace is sized at start-up for pf_slots_rows rows per member of the group width
    // (STRIX_MM_PF_SLOTS_ROWS, default 512: a unit of 4 x 512 rows, 2.10 GiB measured; 0 = one MoE call per member); a unit with
    // more summed rows calls per member (same bits either way).
    std::uint32_t pf_slots_rows = 512;
    void* pf_sws = nullptr;
    std::size_t pf_sws_bytes = 0;
    std::uint32_t pf_sws_rows = 0;
    bool pf_inplace = false;                   // STRIX_MM_PFX_INPLACE: o_proj / FFN outputs written straight into the TX slot
    // STRIX_TP2_EXCHANGE_FMT (resolved by prefill_policy). For packed formats the producers write FP32 into
    // device buffers (part / grp_part), and the module's pack kernel rounds
    // them to binary16 into the TX slot, and post_exchange widens both ranks' halves (same bits on both ranks).
    strix::xport::ExchangeFormat pf_fmt = strix::xport::ExchangeFormat::f32;
    bool pf_packed_ready = false;   // the per-member FP32 device partials exist (--ab x16fmt needs them)
    std::uint64_t pf_pack_overflow0 = 0;  // module overflow count at the prefill start
    strix::minimax::pfx::Stats pf_stats0{};  // module counters at the prefill start (exchange receipt)
    bool pf_packed() const { return pf_active && pf_fmt != strix::xport::ExchangeFormat::f32; }
    void check_prefill_pack(bool packed);
    bool pf_async_start = true, pf_late_src_fence = true;
    std::size_t pf_async_min_rows = 2048;
    // Persistent per-member/per-activation-bank fences. Children currently fit
    // one chunk, but must never alias the parked parent's event generations.
    static constexpr unsigned kPfGroupMax = strix::pair::prefill_group::kMax;  // one 32K prompt (8 x 4096 rows) as one group
    struct PfFences {
        std::array<hipEvent_t, kPfGroupMax> last_r_use{}, p_free{};
        std::array<bool, kPfGroupMax> destination_untracked{};
        std::array<bool, kPfGroupMax> source_pending{};
    };
    std::array<PfFences, 2> pf_fences{};
    bool pf_comm_inflight = false;
    bool unaligned_resume = false;             // conversation mode: a resident prefill may restart mid-chunk
    bool pf_group_explicit = false;            // STRIX_MM_PF_GROUP given (then a narrower exchange depth is an error)
    unsigned pf_group = strix::pair::prefill_group::kDefault;  // STRIX_MM_PF_GROUP: chunks interleaved together (2..8;
                                               // clamped to the prompt's chunk count, and to the exchange depth)
    std::vector<float*> grp_h, grp_hn;         // residual / normed rows of group members 1.. (member 0 uses h / hn)
    // STRIX_MM_PF_MOE_GROUP: chunks of the group per group-wide EXL3 MoE call (strix/pair/prefill_group.hpp moe_width;
    // 0 = automatic, 1 = one call per chunk). Same bits at every width.
    unsigned pf_moe_group = strix::pair::prefill_group::kMoeAuto;
    unsigned pf_moe_cap = 1;                   // widest sub-group the start-up buffers admit
    std::vector<std::uint32_t*> grp_route;     // router tables of group members 1.. (member 0 uses route_d)
    void* pf_gws = nullptr;                    // group-wide MoE workspace (pf_moe_cap chunks)
    std::size_t pf_gws_bytes = 0;
    std::vector<float*> grp_part, grp_remote;  // communicator backend: each member's local / peer partials (member 0: part / remote)
    bool pf_comm_interleave = true;            // the communicator backend is available (start/finish; used when the module is off)
    // DSpark taps: residual after layers 3, 17, 31, 45, 59 of the current call's rows, [rows][5][6144]
    bool taps_on = false;
    float* taps_d = nullptr;
    Engine::PrefillTapSink tap_sink;
    // StepTrace: events [start][layer][6][head end], routed ids [layer][8][4] (device + pinned host)
    bool trace_on = false;
    std::vector<hipEvent_t> tev;
    std::uint32_t *trace_ids_d = nullptr, *trace_ids_h = nullptr;
    StepTrace trace;
    bool tracing() const { return trace_on && gemv; }
    void tmark(std::size_t i) {
        if (tracing()) hip_ok(hipEventRecord(tev[i], nullptr), "trace event");
    }
    static std::size_t tmark_at(unsigned L, unsigned phase) { return 1 + std::size_t{L} * StepTrace::kPhases + phase; }

    struct HeadBinding {
        const float* input;
        std::uint64_t workspace;
        std::size_t rows;
        bool sp4;
        ::strix::weight::hybrid_rot_lut::Pass pass;
        bool operator==(const HeadBinding&) const = default;
    };
    std::optional<device::native::StreamOwner> head_capture_stream;
    ::strix::serve::ForwardGraphs<HeadBinding, 16> head_graphs;

    // The events and streams created once per Engine (decode 13:52: ~154 runtime signals left at exit otherwise; one
    // Engine per process made it harmless, re-created Engines would leak). Device buffers stay with the process.
    ~Impl() {
        if (pf_comm_inflight) comm.cancel_pending("MiniMax destroyed during grouped prefill");
        (void)hipDeviceSynchronize();
        head_graphs.clear();
        for (auto& bank : pf_fences) {
            for (auto ev : bank.last_r_use) if (ev) (void)hipEventDestroy(ev);
            for (auto ev : bank.p_free) if (ev) (void)hipEventDestroy(ev);
        }
        if (sp4_arena != nullptr) (void)hipFree(sp4_arena);
        moe::opt::cleanup_prefill_table_ring();
        moe::opt::cleanup_prefill_dense();
        moe::opt::cleanup_prefill_tail_stream();
        moe::opt::cleanup_prefill_device_plan();
        for (auto* ptr : {nest_bank.h, nest_bank.hn, nest_bank.taps}) if (ptr) (void)hipFree(ptr);
        for (auto* events : {&idx_fork, &idx_join, &xb_attn_ev, &pf_idx_fork, &pf_idx_join, &pf_idx_fork_device, &pf_idx_join_device, &tev})
            for (hipEvent_t ev : *events)
                if (ev != nullptr) (void)hipEventDestroy(ev);
        if (routes_ready != nullptr) (void)hipEventDestroy(routes_ready);
        for (hipEvent_t ev : {tab_free, tok_free, warm_done}) if (ev != nullptr) (void)hipEventDestroy(ev);
        if (idx_side != nullptr) (void)hipStreamDestroy(idx_side);
        if (route_stream != nullptr) (void)hipStreamDestroy(route_stream);
        if (xb_warm_stream != nullptr) (void)hipStreamDestroy(xb_warm_stream);  // decode: warm side stream and its sink
        if (xb_warm_sink != nullptr) (void)hipFree(xb_warm_sink);
        for (void* ptr : {static_cast<void*>(pf_scores), static_cast<void*>(pf_partial), static_cast<void*>(pf_idx),
                          static_cast<void*>(pf_cnt), static_cast<void*>(pf_ticket)})
            if (ptr != nullptr) (void)hipFree(ptr);
        for (auto& y : layers)
            if (y.i4src_base != nullptr) (void)hipFree(y.i4src_base);
        for (auto& j : jit) {
            if (j.pack != nullptr) (void)hipFree(j.pack);
            for (hipEvent_t ev : {j.ready, j.free}) if (ev != nullptr) (void)hipEventDestroy(ev);
        }
        if (jit_stream != nullptr) (void)hipStreamDestroy(jit_stream);
        if (i4_shadow_outputs != nullptr) (void)hipFree(i4_shadow_outputs);
        if (i4_shadow_sums != nullptr) (void)hipFree(i4_shadow_sums);
        for (auto& t : jit_timing)
            for (hipEvent_t ev : {t.convert0, t.convert1, t.moe0, t.moe1})
                if (ev != nullptr) (void)hipEventDestroy(ev);
    }
    // STRIX_MM_PREFILL_IDENTITY=fp32 (runtime, default off): prefill linears (q/k/v/o, dense MLP,
    // experts, shared) in the FP32 identity of src/minimax/rtxpf (FP32 activations, one fmaf chain per output), which the
    // RTX PRO prefill service reproduces bit for bit. Decode steps are unchanged.
    bool fp32_prefill = false;
    // Wide decode (> 8 rows) single-pass prefill MoE / dense MLP / head GEMM are bit-changing relative to <= 8-row
    // decode tiles; enabled only under FAST / TURBO (not EXACT, quality, or baseline).
    bool wide_batched_decode_allowed = false;
    bool model_fast_i4 = false;   // transient IU4 policy from defaults::prefill_policy
    bool i4_shadow = false;      // STRIX_MMX_FAST_I4_SHADOW (measurement only)
    float* i4_shadow_outputs = nullptr;  // two max_rows x kHidden buffers: exact and fakeq
    float* i4_shadow_sums = nullptr;     // two pairs of {squared error, exact energy}
    fast_i4::Scope i4_scope = fast_i4::Scope::all;
    strix::core::LayerSet iu4_layers;     // resolved absolute trunk layers that use transient IU4
    unsigned i4_a8 = 0;                    // STRIX_MMX_FAST_I4_A8: bit 0 gate/up input, bit 1 down input as two A4 planes
    strix::core::LayerSet i4_a8_layers;    // STRIX_MMX_FAST_I4_A8_LAYERS: the layers it applies to (unset: all MoE layers)
    bool pf_i4_chain = mmoe::prefill_i4_chain(); // per prompt: prefill_begin sets it from the prompt rows
    // STRIX_MOE_EXPERT_GEMM=w4a4 (FAST / TURBO, default off): the routed and shared experts of the layers the model's
    // [moe.a4_policy] keeps at A4 run on the shared rotated W4A4 body over the stored EXL3 (moe_core/exl3_rot_source.hpp).
    // Resident step tables per layer (built on first use), one codes scratch + buffers (created on first use).
    fast_i4::RotatedW4a4 w4a4;
    static constexpr auto kW4a4Policy = fast_i4::RotatedW4a4::policy;
    static_assert(kW4a4Policy.gate_up.rotation == 128 && kW4a4Policy.gate_up.group == 32 && kW4a4Policy.down.rotation == 128 &&
                      kW4a4Policy.down.group == 32 && kW4a4Policy.gate_up.weight == kW4a4Policy.down.weight,
                  "the rotated W4A4 body is rotation 128, group 32, one weight rule");
    static constexpr strix::core::iu4a4_rot::WeightRule w4a4_weight_rule() {
        return strix::moe_core::grouped_iu4a4_csr::weight_rule(kW4a4Policy.gate_up.weight);
    }
    struct W4a4Swiglu {  // mmx_moe_traits.hpp Epilogue::swiglu: min(g, 7) sigmoid(1.702 min(g, 7)) (clamp(u, +-7) + 1)
        __device__ __forceinline__ float operator()(float g, float u) const { return mmoe::Epilogue::swiglu(g, u); }
    };
    struct W4a4State {
        std::map<unsigned, strix::moe_core::exl3_rot::Layer> routed, shared;
        strix::moe_core::exl3_rot::RoutedWithShared<kExperts, kTopE, kHidden> pass;
        W4a4State() = default;
        W4a4State(const W4a4State&) = delete;
        W4a4State& operator=(const W4a4State&) = delete;
        ~W4a4State() {
            for (auto* m : {&routed, &shared})
                for (auto& l : *m) strix::moe_core::exl3_rot::release_layer(l.second);
            pass.release();
        }
    } w4a4_state;
    std::uint64_t w4a4_encodes = 0, w4a4_reuses = 0;  // routed passes that encoded / reused the layer's codes
    void w4a4_report() const {  // with the prefill timeline (STRIX_MM_PF_TIMELINE): the encode / reuse split since load
        if (w4a4.enabled)
            std::printf("pftimeline rank %u: w4a4 layer codes encoded %llu, reused %llu (passes since load)\n", opt.rank,
                        static_cast<unsigned long long>(w4a4_encodes), static_cast<unsigned long long>(w4a4_reuses));
    }
    // The resident step table of layer L of one bank (routed or shared): built by setup_w4a4 at load; a layer missing
    // there (none in production) is built here, synchronously, as before.
    const strix::moe_core::exl3_rot::Layer& w4a4_layer(std::map<unsigned, strix::moe_core::exl3_rot::Layer>& cached, unsigned L,
                                                       const mmoe::ExpertSlices* slices, unsigned experts_n) {
        auto it = cached.find(L);
        if (it == cached.end()) {
            strix::moe_core::exl3_rot::Layer l;
            hip_ok(strix::moe_core::exl3_rot::build_layer(l, slices, experts_n, kHidden, kExpertLocal, w4a4_weight_rule(), nullptr),
                   "w4a4 layer steps");
            it = cached.emplace(L, l).first;
        }
        return it->second;
    }
    // STRIX_MOE_EXPERT_GEMM=w4a4: every A4 layer's step tables and the pass buffers at load (the step search is a
    // synchronous device search per layer; the first prompt no longer pays it inside its prefill).
    void setup_w4a4();
    void setup_w4a4_cache(unsigned candidates);  // STRIX_MM_W4A4_CACHE_LAYERS: resident layer codes (opt-in)
    std::size_t i4_min_rows = fast_i4::kMinRows;  // STRIX_MMX_FAST_I4_MIN_ROWS: shorter prompts prefill on EXL3
    struct JitSlot {
        std::uint8_t* pack = nullptr;
        mmoe::I4Layer weights{};   // fixed wq/ws and reusable device svh tables
        hipEvent_t ready = nullptr, free = nullptr;
    };
    std::array<JitSlot, fast_i4::Schedule::slots> jit{};
    fast_i4::Schedule jit_schedule;
    hipStream_t jit_stream = nullptr;
    bool jit_prefetch = false;    // STRIX_MMX_FAST_I4_PREFETCH (default 0)
    bool jit_stats = false;
    struct JitTiming {
        hipEvent_t convert0 = nullptr, convert1 = nullptr, moe0 = nullptr, moe1 = nullptr;
        bool convert_pending = false, moe_pending = false, moe_started = false;
        bool moe_i4 = false;  // arithmetic of the sampled MoE group
    };  // event handles only: counts and sampled times belong to the task (PfTask::i4_stats)
    std::array<JitTiming, kLayers> jit_timing{};
    float *f32_xt = nullptr, *f32_raw = nullptr, *f32_g = nullptr, *f32_u = nullptr, *f32_ye = nullptr;
    rtxpf::F32Job *f32_jobs_h = nullptr, *f32_jobs_d = nullptr;
    std::uint32_t f32_jobs_used = 0;
    std::uint32_t *f32_map_h = nullptr, *f32_map_d = nullptr;  // [pair source rows][row slots n x 4][row weights n x 4]

    Impl(Options o, dist::Communicator& c, const pair::TpBinding* stage = nullptr);

    std::uint16_t* cache_rows(unsigned plane, std::uint32_t slot, unsigned layer, std::uint64_t position = 0) const {
        return cache[plane] + kv::plane_offset(plane, slot, layer, opt.capacity, position);
    }

    // Synchronised phase timer (profiling only).
    Clock::time_point mark_t{};
    void mark() {
        if (!profiling) return;
        hip_ok(hipDeviceSynchronize(), "profile");
        mark_t = Clock::now();
    }
    void lap(double& acc) {
        if (!profiling) return;
        hip_ok(hipDeviceSynchronize(), "profile");
        const auto t = Clock::now();
        acc += secs(mark_t, t);
        mark_t = t;
    }

    LoadReport load();

    void setup_fast_i4();
    bool i4_jit_layer(unsigned L) const { return model_fast_i4 && iu4_layers.test(L); }
    // Shared route receipt (strix/route_receipt.hpp): why a MoE layer's prefill runs IU4 or keeps the EXL3 operator.
    strix::route::Reason route_i4_reason(unsigned L, bool i4) const {
        using R = strix::route::Reason;
        if (w4a4.enabled) return w4a4.layer(L) ? R::selected : R::layer_mask;
        return i4 ? R::selected : !model_fast_i4 || !mmoe::prefill_iu4() ? R::disabled : !task.i4.on ? R::short_call :
               !i4_jit_layer(L) ? R::layer_mask : R::no_match;
    }
    void route_levers() const;
    // Timing collection is nonblocking. At prompt completion the existing prefill fence makes
    // every sample available; no host fence is introduced for conversion or prefetch.
    // Samples and counts go to the current task. A task switch settles first (jit_settle), so a pending sample is never
    // charged to another task.
    void jit_collect(bool report = false) {
        if (!jit_stats) return;
        double sum_i4 = 0, sum_exl3 = 0, sum_convert = 0;
        for (unsigned L = kFirstMoe; L < kLayers; ++L) {
            auto& t = jit_timing[L];
            auto& s = task.i4_stats.layer[L];
            auto collect = [&](bool& pending, hipEvent_t a, hipEvent_t b, auto&& add) {
                if (!pending) return;
                const auto status = hipEventQuery(b);
                if (status == hipErrorNotReady) return;
                hip_ok(status, "fast_i4 timing query");
                float ms = 0;
                hip_ok(hipEventElapsedTime(&ms, a, b), "fast_i4 timing");
                add(static_cast<double>(ms));
                pending = false;
            };
            collect(t.convert_pending, t.convert0, t.convert1, [&](double ms) { s.converted(ms); });
            collect(t.moe_pending, t.moe0, t.moe1, [&](double ms) { s.sample(t.moe_i4, ms); });
            if (!report) continue;
            if (s.any()) {  // launch counts print without a timing sample (a prompt under the row gate has only EXL3 launches)
                using S = fast_i4::LayerStats;
                std::printf("rank %u fast_i4 L%u: launches IU4 %llu EXL3 %llu, MoE group IU4 %.3f ms (%llu) EXL3 %.3f ms (%llu), "
                            "converter %.3f ms (%llu)\n",
                            opt.rank, L, static_cast<unsigned long long>(s.i4_calls), static_cast<unsigned long long>(s.exl3_calls),
                            S::mean(s.i4_ms, s.i4_samples), static_cast<unsigned long long>(s.i4_samples),
                            S::mean(s.exl3_ms, s.exl3_samples), static_cast<unsigned long long>(s.exl3_samples),
                            S::mean(s.convert_ms, s.converts), static_cast<unsigned long long>(s.converts));
                sum_i4 += s.i4_ms;
                sum_exl3 += s.exl3_ms;
                sum_convert += s.convert_ms;
            }
            s = {};  // one prompt per report
        }
        if (report)
            std::printf("rank %u fast_i4 prompt: sampled MoE group time IU4 %.1f ms, EXL3 %.1f ms, converter %.1f ms\n", opt.rank,
                        sum_i4, sum_exl3, sum_convert);
    }
    // Task switch (park, begin, resume). own: the device is idle, so every pending sample is ready and goes to the
    // current task. Anything still pending afterwards belongs to no live task and is dropped.
    void jit_settle(bool own) {
        if (!jit_stats) return;
        if (own) jit_collect();
        for (auto& t : jit_timing) t.convert_pending = t.moe_pending = t.moe_started = false;
    }
    void jit_begin() { jit_collect(); jit_schedule.begin(); }
    const mmoe::I4Layer* jit_acquire(unsigned L, unsigned end) {
        const unsigned s = jit_schedule.acquire(L, end, jit_prefetch && i4_jit_layer(L + 1U),
            [&](unsigned slot, unsigned layer, bool side) {
                auto& j = jit[slot];
                hipStream_t stream = side ? jit_stream : nullptr;
                if (side) hip_ok(hipStreamWaitEvent(stream, j.free, 0), "fast_i4 prefetch wait free");
                auto& t = jit_timing[layer];
                const bool timing = jit_stats && !t.convert_pending;
                if (timing) hip_ok(hipEventRecord(t.convert0, stream), "fast_i4 convert begin");
                mmoe::i4_convert(layers[layer].i4src, j.weights, stream, i4_scope == fast_i4::Scope::all);
                if (timing) {
                    hip_ok(hipEventRecord(t.convert1, stream), "fast_i4 convert end");
                    t.convert_pending = true;
                }
                if (side) hip_ok(hipEventRecord(j.ready, stream), "fast_i4 prefetch ready");
            },
            [&](unsigned slot) { hip_ok(hipStreamWaitEvent(nullptr, jit[slot].ready, 0), "fast_i4 wait ready"); });
        jit_moe_begin(L, true);
        return &jit[s].weights;
    }
    // STATS: the same group timer and launch counts for the layers kept on EXL3, so one run gives both sides.
    void jit_moe_begin(unsigned L, bool i4 = false) {
        auto& t = jit_timing[L];
        t.moe_started = jit_stats && t.moe0 != nullptr && !t.moe_pending;
        if (t.moe_started) {
            t.moe_i4 = i4;
            hip_ok(hipEventRecord(t.moe0, nullptr), "fast_i4 MoE begin");
        }
    }
    void jit_moe_end(unsigned L) {
        if (jit_timing[L].moe_started) {
            hip_ok(hipEventRecord(jit_timing[L].moe1, nullptr), "fast_i4 MoE end");
            jit_timing[L].moe_pending = true;
            jit_timing[L].moe_started = false;
        }
    }
    void jit_count(unsigned L, bool i4, std::size_t n_calls = 1) {  // n_calls: Impl has a field named calls
        if (!jit_stats) return;
        task.i4_stats.layer[L].count(i4, n_calls);
    }
    void jit_release(unsigned L) {
        jit_moe_end(L);
        hip_ok(hipEventRecord(jit[L & 1U].free, nullptr), "fast_i4 slot free");
    }

    void alloc();

    void reserve_workspace(unsigned bound_rows = 0);

    // Where the producer of an exchanged partial writes: the communicator's pinned send buffer with fused staging
    // (STRIX_MM_STAGING=fused, host-path routes only: no device-to-host copy; the post-exchange kernel then reads the
    // peer's partial in the pinned receive buffer), else the device buffer `part`.
    float* send_buffer(std::size_t n) {
        if (pf_packed()) return part;  // the pack kernel reads the FP32 partial from device memory
        if (pf_active && (pf_inplace || (pf_tx_uncached && n > kMaxStepRows))) return static_cast<float*>(pf->tx());  // direct prefill TX
        if (xb_inplace_now()) {  // STRIX_MM_XB_INPLACE: the decode producer writes the module's next TX slot
            xb_tx = static_cast<float*>(xf->tx());
            xb_pt = {};
            xb_published = false;
            xb_split = false;
            xb_split_ask = false;
            xb_head_pt = {};
            if (xb_pub) {  // STRIX_MM_XB_PUBLISH: ... and publishes it itself (supported forms checked when the flag is set)
                const auto t = xf->producer_target();
                xb_pt = mmoe::PublishTarget{t.flag, t.counter, t.sequence};
                // Split frame: only with the producer-published in-place TX slot (the default forms); the producers below
                // decide per site whether they split, exchange_post reads xb_split. Rows decide, identically on both ranks.
                if (split_on(static_cast<unsigned>(n))) {
                    const auto hd = xf->head_target();
                    xb_head_pt = mmoe::PublishTarget{hd.flag, hd.counter, hd.sequence};
                    xb_split_ask = true;
                }
            }
            return xb_tx;
        }
        if (!fused || use_xfer()) return part;
        void* s = comm.send_staging(n * kHidden * sizeof(float));
        return s != nullptr ? static_cast<float*>(s) : part;
    }

    // STRIX_MM_XB_INPLACE applies to the decode module path with the optimized producers only (enqueue_linears o_proj /
    // dense down, enqueue_moe); no decode reader of the partial exists after its exchange (taps read h, tracing records
    // events and routes), so taps / tracing keep the in-place path.
    bool xb_inplace_now() const {
        return decode_fmt == strix::xport::ExchangeFormat::f32 && xb_inplace && use_xfer() && !pf_active && linears_opt && moe_opt && decode_tiles.empty();
    }

    void xb_warm(unsigned layer, unsigned which, const std::uint64_t* flag, std::uint64_t seq);

    void xb_warm_o(unsigned layer);

    // The FP16 router weights of the layer whose FP32 router weights are `w` (nullptr: not a FAST router layer).
    const std::uint16_t* router_f16(const float* w) const {
        if (!pf_router_wmma || w == nullptr) return nullptr;
        for (const Layer& y : layers)
            if (y.wr == w) return y.wr16.get();
        return nullptr;
    }
    void enqueue_post(moe::hip::PostExchangeView view, hipStream_t stream, std::size_t full_rows = 0);

    // Consumer slab bytes of an n-row FP32 prefill message (STRIX_MM_PFX_SLABS); 0 = whole message (always for the f16
    // exchange form, whose rows are not kHidden floats wide).
    std::size_t pf_slab_bytes(std::size_t n) const {
        return pf_active && !pf_packed() ? strix::xport::row_slab_bytes(n, pf_slabs, kHidden * sizeof(float)) : 0;
    }

    void post_view(std::size_t n, const strix::minimax::pfx::Exchanger::View& x, const float* norm_w, const float* router_w,
                   const float* bias);

    void exchange_post(std::size_t n, std::uint32_t layer, std::uint32_t which, const float* local, const float* norm_w,
                       const float* router_w, const float* bias);

    void f32_grouped(std::vector<rtxpf::F32Job>& jobs, const float* x, std::uint32_t x_stride, const std::uint32_t* xmap, float* y,
                     std::uint32_t y_stride);
    void f32_linear(const mmoe::Exl3& w, const float* x, std::uint32_t x_stride, float* y, std::uint32_t y_stride, std::size_t n);
    void f32_mlp(const mmoe::ExpertSlices& m, const float* xin, std::size_t n, unsigned inter_local, float* out);
    void f32_moe(const Layer& y, std::size_t n, float* out);

    void run_mlp(const Mlp& m, const float* xin, std::size_t n, unsigned inter_local, float* out) {
        const bool use_gemv = gemv && n <= kMaxStepRows;
        lib.mm(m.g, xin, big1, n, use_gemv);
        lib.mm(m.u, xin, big2, n, use_gemv);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, swiglu_kernel, dim3(grid(n * inter_local)), dim3(256), 0, nullptr, big1, big2, big1, n * inter_local);
        lib.mm(m.d, big1, out, n, use_gemv);
    }

    void prefill_table(std::uint32_t slot);

    void prefill_tables(std::span<const std::uint32_t> slots);

    void layers_forward(std::size_t n, std::span<const Row> rows, std::uint32_t slot, std::uint64_t pos0, unsigned n_layers);
    void layers_range(std::size_t n, std::span<const Row> rows, std::uint32_t slot, std::uint64_t pos0, unsigned L0, unsigned L1);

    // Prefill q/k/v on the v4 core: measured faster than three strix_gemm calls from 1024 rows (bench pfdv4 q+k+v
    // T1024 0.78, T4096 0.70; o alone is slower at 1024 rows and stays on the library).
    static constexpr std::size_t kDenseQkvMinRows = 1024;
    // Invariant order (STRIX_MMX_PF_ORDER=invariant): strix_gemm's split follows the rows
    // (route::gemm_splits; <= 8 rows a GEMV chain), so a call whose library split differs from the fixed contract runs on
    // the v4 core with S = kDenseFixedSplits. Where they agree (> 8 rows, S = 1) both give the same bits
    // (test_prefill_dense: v4 == strix_gemm bitwise at equal S) and the measured route choice stays.
    template <class W> static bool lib_off_contract(std::size_t n, const W& w) {
        return n <= 8 || route::gemm_splits(w.input, w.output, w.bits, static_cast<unsigned>(n)) !=
                             static_cast<unsigned>(mmoe::kDenseFixedSplits);
    }
    template <std::size_t N> static bool dense_forced(std::size_t n, const mmoe::PrefillDenseJob (&jobs)[N]) {
        if (!mmoe::prefill_order_invariant()) return false;
        for (const auto& j : jobs)
            if (lib_off_contract(n, j.w)) return true;
        return false;
    }
    template <std::size_t N> bool dense_available(std::size_t n, const mmoe::PrefillDenseJob (&jobs)[N]) const {
        if (pf_ws == nullptr) return false;
        for (const auto& j : jobs)
            if (j.w.trellis == nullptr || j.w.suh == nullptr || j.w.svh == nullptr || j.w.input == 0 || j.w.output == 0 ||
                j.w.input != jobs[0].w.input || !mmoe::prefill_dense_supported(j.w)) return false;
        return mmoe::prefill_dense_workspace_bytes(jobs, static_cast<unsigned>(N), static_cast<unsigned>(n)) <= pf_ws_bytes;
    }
    // Invariant prefill must cover every layer and every tail, even when the preferred dense routes are OFF.
    // With fixed S=1, workspace size is monotone in rows, so max_rows bounds every admitted chunk.
    // A table default (pf_order) that cannot hold declines to adaptive with a printed reason, before receipts (the
    // decline re-exports STRIX_MMX_PF_ORDER, so route receipt and cache identity name the effective order); an
    // explicit STRIX_MMX_PF_ORDER=invariant, or STRIX_MM_PF_DENSE_TAIL_FIXED=1 (which needs the invariant order), keeps
    // the hard error. The startup hello compares the effective order after both ranks have admitted it.
    void require_invariant_dense() const {
        if (!mmoe::prefill_order_invariant()) return;
        const char* unmet = nullptr;
        if (!linears_loaded || !moe_opt) unmet = "STRIX_MMX_PF_ORDER=invariant requires STRIX_MM_LINEARS!=off and STRIX_MM_MOE!=off";
        for (unsigned l = resident.layer_begin; l < resident.layer_end && !unmet; ++l) {
            const auto& y = layers[l];
            const mmoe::PrefillDenseJob qkv[3] = {{y.rq, q}, {y.rk, k}, {y.rv, v}};
            const mmoe::PrefillDenseJob o1[1] = {{y.ro, part}};
            if (!dense_available(opt.max_rows, qkv) || !dense_available(opt.max_rows, o1))
                unmet = "STRIX_MMX_PF_ORDER=invariant requires supported resident q/k/v/o weights and sufficient prefill workspace";
            else if (pf_dense_tail_fixed && !y.moe && !fp32_prefill) {
                const mmoe::PrefillDenseJob gu[2] = {{y.rdense.gate, big1}, {y.rdense.up, big2}};
                const mmoe::PrefillDenseJob dn[1] = {{y.rdense.down, part}};
                if (!dense_available(opt.max_rows, gu) || !dense_available(opt.max_rows, dn))
                    unmet = "STRIX_MMX_PF_ORDER=invariant requires supported resident dense MLP gate/up/down weights and sufficient prefill workspace";
            }
        }
        if (unmet == nullptr) return;
        if (!defaults::from_defaults("STRIX_MMX_PF_ORDER") || pf_dense_tail_fixed) throw std::invalid_argument(unmet);
        defaults::decline_default("STRIX_MMX_PF_ORDER", "adaptive", unmet);
        mmoe::set_prefill_moe_order(0);
    }
    template <std::size_t N> bool dense_admit(std::size_t n, const mmoe::PrefillDenseJob (&jobs)[N], bool preferred) const {
        if (gemv) return false;  // decode and verification retain their existing GEMV arithmetic
        const bool forced = dense_forced(n, jobs);
        if (!forced && !preferred) return false;
        const bool available = dense_available(n, jobs);
        if (forced && !available)
            throw std::runtime_error("STRIX_MMX_PF_ORDER=invariant dense route unavailable; refusing adaptive fallback");
        return available;
    }
    bool dense_qkv(std::size_t n, const mmoe::PrefillDenseJob (&jobs)[3]) const {
        return dense_admit(n, jobs, dense_raw_only || (pf_dense_qkv && n >= kDenseQkvMinRows));
    }

    // Prefill o_proj on the v4 core only for exactly 4096-row pieces (bench pfdv4 o: 0.96 at 4096 rows, 1.10 at 1024 rows;
    // larger --max-rows pieces are not qualified). When dense_raw_only is active (no duplicate <strix_trellis.h> copy),
    // the v4 core serves every prefill width n >= 1.
    static constexpr std::size_t kDenseORows = 4096;
    bool dense_o(std::size_t n, const mmoe::PrefillDenseJob (&job)[1]) const {
        return dense_admit(n, job, dense_raw_only || (pf_dense_o && n == kDenseORows));
    }

    // With STRIX_MM_PF_DENSE_TAIL_FIXED=1 or dense_raw_only the three projections move together so an off-contract gate,
    // up or down cannot send the chain to the library.
    bool dense_mlp(std::size_t n, const mmoe::PrefillDenseJob (&gu)[2], const mmoe::PrefillDenseJob (&dn)[1]) const {
        const bool forced = dense_raw_only || (pf_dense_tail_fixed && (dense_forced(n, gu) || dense_forced(n, dn)));
        if (!forced && !(pf_dense_mlp && n == kDenseORows)) return false;
        const bool available = dense_available(n, gu) && dense_available(n, dn);
        if (forced && !available)
            throw std::runtime_error("STRIX_MMX_PF_ORDER=invariant dense MLP route unavailable; refusing adaptive fallback");
        return available;
    }

    bool stage_attn(unsigned L, std::size_t n, std::span<const Row> rows, std::uint32_t slot, std::uint64_t pos0, float* out,
                    bool cache_only = false);

    void stage_ffn(unsigned L, std::size_t n, float* out, const mmoe::I4Layer* prefill_i4 = nullptr);

    // Chunks per group-wide MoE call for layer L of a unit of m chunks (1 = one stage_ffn per chunk). The conditions are
    // those of stage_ffn_impl's device-plan branch for an EXL3 layer; identical on both ranks.
    std::size_t pf_moe_width(unsigned L, bool i4_layer, std::size_t m) const {
        if (pf_gws == nullptr || i4_layer || w4a4.layer(L) || !layers[L].moe || !moe_opt || gemv || fp32_prefill || pf_table_stats || profiling ||
            !mmoe::prefill_moe_device_plan(opt.max_rows))
            return 1;
        return std::min<std::size_t>(pf_moe_cap, strix::pair::prefill_group::moe_width(pf_moe_group, static_cast<unsigned>(m)));
    }
    // Members per group-wide MoE call of a multi-slot unit: all of them when their summed rows fit the multi-slot
    // workspace (the eligibility of pf_moe_width otherwise), else one call per member.
    std::size_t pf_slots_moe_width(unsigned L, bool i4_layer, std::span<const std::size_t> rows) const {
        if (pf_sws == nullptr || i4_layer || w4a4.layer(L) || !layers[L].moe || !moe_opt || gemv || fp32_prefill || pf_table_stats ||
            profiling || !mmoe::prefill_moe_device_plan(opt.max_rows) || grp_route.size() + 1U < rows.size())
            return 1;
        std::size_t total = 0;
        for (const auto n : rows) total += n;
        return total <= pf_sws_rows ? std::min<std::size_t>(rows.size(), mmoe::kPrefillMoeSegments) : 1U;
    }
    void stage_ffn_group(unsigned L, mmoe::PrefillMoeGroupView& gv, bool slots = false);

    void stage_ffn_impl(unsigned L, std::size_t n, float* out, const mmoe::I4Layer* prefill_i4,
                        mmoe::PrefillFakeq fakeq_a4 = mmoe::PrefillFakeq::environment);

    void capture_tap(unsigned L, std::size_t n);

    void embed_rows(const std::uint32_t* toks, std::size_t n, bool staging_retired = false);

    // ---- STRIX_MM_MOMENTS_OUT (rank 0, gate_logits windows): host copies of the projection inputs, second moments ----
    bool mom_on = false;
    void mom_capture_attention(unsigned L, std::size_t n);
    void mom_capture_head(const float* dev_rows, std::size_t n);

    void load_sp4_decode();
    void sp4_launch(const float* x, unsigned width, unsigned rows, std::span<const strix::core::ResidentRowProjection> pr,
                    hipStream_t stream = nullptr);
    void sp4_qkv(const Sp4Layer& s, const float* x, unsigned rows, float* qo, float* ko, float* vo);
    void sp4_one(const strix::weight::ResidentMatrixView& m, unsigned outputs, const float* x, unsigned rows, float* out,
                 hipStream_t stream = nullptr);
    // STRIX_HYBRID_ROT_LUT_PACK (strix/weight/hybrid_rot_lut_overlay.hpp, mm_hybrid_rot_lut.hpp): this rank's vocabulary
    // slice of a rot-lut head next to the EXL3 image. Off (the default): hybrid_head is empty and every head call is the
    // incumbent one, unchanged. The routed experts are never in the overlay.
    ::strix::hip_rot_lut::HybridDevice hybrid;
    ::strix::hip_rot_lut::HybridDevice::HeadWindow hybrid_head{};
    void load_hybrid_rot_lut(std::uint64_t vocab_first);
    [[nodiscard]] std::string hybrid_head_identity() const {
        return hybrid.effective_head_identity(
            resident.head && ::strix::weight::hybrid_rot_lut::process_request().on(), hybrid_head);
    }
    // True when the overlay's head ran the pass ([count][kHidden] FP32 -> y [count][vn]); false: the caller's head runs.
    bool hybrid_head_rows(const float* x, std::size_t count, float* y, ::strix::weight::hybrid_rot_lut::Pass pass,
                          hipStream_t stream) {
        return hybrid_head && hybrid.launch(hybrid_head.view, hybrid_head.role, pass, x, static_cast<unsigned>(count), y, stream);
    }
    void enqueue_head_tiles(const float* rows_in, std::size_t n, float* out, std::size_t tile_rows, hipStream_t stream,
                            ::strix::weight::hybrid_rot_lut::Pass pass);
    void head_decode(const float* rows_in, std::size_t n, ::strix::weight::hybrid_rot_lut::Pass pass);

    std::vector<std::uint32_t> head_argmax(const float* rows_in, std::size_t n);

    // The greedy pick of the prompt's last row (prefill tail): with the transfer module the same device argmax and
    // exchange as a decode step (shared strix::xport::argmax_exchange: no full-logits download, no CPU scan), else
    // head_argmax. Same rule on both paths (first max, rank 0 wins ties, non-finite fails both ranks). The prefill
    // module has been drained by the caller; the routed communicator gives the transport back as before a decode step.
    std::uint32_t head_pick_last(const float* row) { return head_pick_rows(row, 1)[0]; }
    std::vector<std::uint32_t> head_pick_rows(const float* rows_in, std::size_t n);

    // Resumable prefill (serve scheduler, qualification notes): prefill()'s walk over the chunks / groups as a
    // state machine that can pause between two layers. The resumed call makes the same kernel calls with the same rows
    // and arguments as the uninterrupted one (prefill() = begin + one resume of every layer). A pause happens with no
    // exchange in flight; step() calls of OTHER slots may run in between, and they write rows [0, 8) of h / hn (and of
    // the taps), so those rows of the open chunk are saved at the pause and restored at the resume.
    struct PfTask {
        bool open = false, grouped = false, saved = false;
        std::uint32_t slot = 0, next = 0;
        std::vector<std::uint32_t> toks;
        std::uint64_t pos0 = 0;
        std::size_t c0 = 0, c = 0, chunks = 0, m = 1, rows = 0;  // next chunk's first row / index; the open unit's members, rows
        unsigned first_layer = 0;
        Engine::CutFetch cut_fetch;
        bool cut_link = false;                                   // rank 0's fetched rows go to rank 1 over the pair link
        unsigned layer = 0;                                     // next layer of the open chunk / group (0: not started)
        std::uint64_t output_fnv = 14695981039346656037ULL;
        strix::core::LayerSet idx_wmma_executed;  // successful submissions, published only after the completion fence
        Engine::PfTaskId id = 0, parent = 0;
        std::uint64_t generation = 0;
        std::unique_ptr<strix::core::i4_shadow::Accumulator<kLayers>> shadow;
        fast_i4::RowGate i4;  // per task: a nested child's begin must not change the parked parent's INT4 decision
        fast_i4::TaskStats<kLayers> i4_stats;  // per task: a nested child's report must not print or clear the parent's
    } task, parked;
    struct ActivationBank { float *h = nullptr, *hn = nullptr, *taps = nullptr; } base_bank, nest_bank;
    bool child_bank = false;
    unsigned nest_rows = 0;
    std::string nest_reason = "not_reserved";
    Engine::PrefillTapSink parked_sink;
    std::unique_ptr<PrefillTimeline> child_timeline;

    bool check_prompt_outputs = false;
    float *sav_h = nullptr, *sav_hn = nullptr, *sav_taps = nullptr;  // rows [0, kMaxStepRows) of h, hn, taps

    void no_task(const char* what);

    void prefill_begin(std::uint32_t slot, std::span<const std::uint32_t> toks, std::uint64_t pos0);

    void prefill_begin_cut(std::uint32_t slot, std::span<const std::uint32_t> toks, std::uint64_t pos0,
                           unsigned first_layer, Engine::CutFetch fetch, bool link_relay);
    void fetch_cut(std::uint64_t row0, std::size_t rows);

    bool prefill_resume(unsigned budget, std::uint32_t* next);

    void prefill_cancel();

    void retire_prefill();
    void bind_bank(bool child);
    void park_task(Engine::PfTaskId id);
    void resume_parked(Engine::PfTaskId id);
    void cancel_task(Engine::PfTaskId id);

    // Rows [0, min(rows of the open chunk, kMaxStepRows)) of h and hn (a group's member 0 uses the base buffers) and taps.
    std::size_t unit_width() const { return opt.unit_chunks >= 2 ? std::min<std::size_t>(pf_group, opt.unit_chunks) : pf_group; }
    std::size_t saved_rows() const { return std::min<std::size_t>(opt.step_rows, task.rows); }
    void save_rows();
    void restore_rows();

    std::uint32_t prefill(std::uint32_t slot, std::span<const std::uint32_t> toks, std::uint64_t pos0);

    unsigned prefill_slots_width() const;
    std::vector<std::uint32_t> prefill_slots(std::span<const Engine::PrefillMember> members);

    const float* prefill_group(std::uint32_t slot, std::span<const std::uint32_t> toks, std::uint64_t pos0, unsigned L0 = 0,
                               unsigned L1 = kLayers);
    // One member of an interleaved prefill unit: a chunk of one prompt, or (multi-slot unit) a whole prompt of its own
    // slot. Each member's kernels get the arguments of its own chunk-serial call (rows, slot, positions, tables).
    struct UnitMember {
        std::uint32_t slot = 0;
        std::uint64_t pos0 = 0;
        const std::uint32_t* toks = nullptr;
        std::size_t rows = 0;
    };
    const float* run_unit(std::span<const UnitMember> unit, bool slots, unsigned L0, unsigned L1);

    // FNV-1a of the last prefill's final normed rows (the head's input; exactness checks).
    std::pair<const float*, std::size_t> last_out{nullptr, 0};
    Engine::PfResult last_result;
    std::vector<float> prefill_out_rows();
    std::vector<float> prefill_out_logits(std::size_t want);
    std::uint64_t prefill_out_fnv();

    void check_output(const float* src, std::size_t rows) {
        // Qualification only: retain a digest of ALL final normalized prompt rows, including earlier groups.
        hip_ok(hipDeviceSynchronize(), "check prompt output");
        std::vector<float> host(rows * kHidden);
        hip_ok(hipMemcpy(host.data(), src, host.size() * sizeof(float), hipMemcpyDeviceToHost), "check prompt output copy");
        task.output_fnv = strix::session::state_image::fnv64(std::as_bytes(std::span(host)), task.output_fnv);
    }

    std::uint64_t activation_fnv(Engine::PfTaskId id);

    std::uint64_t state_fnv(std::uint32_t slot, std::uint64_t positions) {
        if (slot >= opt.slots || positions > opt.capacity) throw std::invalid_argument("state_fnv: bad slot / range");
        hip_ok(hipDeviceSynchronize(), "state fnv");
        std::uint64_t f = 14695981039346656037ULL;
        std::vector<std::uint16_t> buf(positions * kKVLocal);
        for (unsigned L = 0; L < kLayers; ++L) {
            for (unsigned plane = 0; plane < cache.size(); ++plane) {
                const auto bytes = pair::state::piece_bytes(kv::pieces[plane], 0, positions);
                hip_ok(hipMemcpy(buf.data(), cache_rows(plane, slot, L), bytes, hipMemcpyDeviceToHost), "state fnv copy");
                f = strix::session::state_image::fnv64(std::as_bytes(std::span(buf.data(), bytes / sizeof(buf[0]))), f);
            }
        }
        return f;
    }

    [[nodiscard]] std::size_t decode_table_tiles() const noexcept {
        if (opt.slots == 1U) return (opt.step_rows + kMaxStepRows - 1U) / kMaxStepRows;
        return opt.step_rows > kMaxStepRows ? std::max(1U, std::min(opt.slots, opt.step_rows)) : 1U;
    }

    [[nodiscard]] static std::size_t cache_table_offset(std::size_t tile, unsigned layer = 0U) noexcept {
        return (tile * kLayers + layer) * 3U * kMaxStepRows;
    }

    void update_step_tables(std::span<const Row> rows);

    void fill_step_table(std::size_t tile, std::span<const Row> rows, unsigned seqs);

    void upload_step_tables(std::size_t tiles);

    std::vector<std::uint32_t> step(std::span<const Row> rows, const pair::TpBinding* stage = nullptr, std::span<float> seam = {});

    void set_trace(bool on) {
        if (on && tev.empty()) {
            tev.resize(tmark_at(kLayers, 0) + 1);
            for (auto& e : tev) hip_ok(hipEventCreate(&e), "trace event");
        }
        trace_on = on;
    }

    // After the step's synchronisation: phase times from consecutive events, routed ids of the MoE layers.
    void read_trace(std::size_t n) {
        auto ms = [&](std::size_t a, std::size_t b) {
            float t = 0;
            hip_ok(hipEventElapsedTime(&t, tev[a], tev[b]), "trace time");
            return t;
        };
        trace.rows = static_cast<std::uint32_t>(n);
        trace.layer_ms.assign(std::size_t{kLayers} * StepTrace::kPhases, 0.0F);
        for (unsigned L = 0; L < kLayers; ++L)
            for (unsigned p = 0; p < StepTrace::kPhases; ++p) trace.layer_ms[L * StepTrace::kPhases + p] = ms(tmark_at(L, p) - 1, tmark_at(L, p));
        trace.head_ms = ms(tmark_at(kLayers, 0) - 1, tmark_at(kLayers, 0));
        trace.total_ms = ms(0, tmark_at(kLayers, 0));
        hip_ok(hipMemcpy(trace_ids_h, trace_ids_d, std::size_t{kLayers} * opt.step_rows * kTopE * 4, hipMemcpyDeviceToHost), "trace ids");
        trace.routes.assign(std::size_t{kLayers} * n * kTopE, 0U);
        for (unsigned L = kFirstMoe; L < kLayers; ++L)
            std::memcpy(trace.routes.data() + std::size_t{L} * n * kTopE, trace_ids_h + std::size_t{L} * opt.step_rows * kTopE, n * kTopE * 4);
    }

    std::vector<float> gate_residual(std::span<const std::uint32_t> toks, unsigned n_layers);

    std::vector<float> gate_logits(std::span<const std::uint32_t> toks, std::span<const std::uint32_t> rows);

    std::uint32_t agree(std::uint32_t val) {  // a collective: both ranks exchange, rank 0's value wins
        const std::uint32_t other = peer(val);
        return opt.rank == 0 ? val : other;
    }

    void copy_slot(std::uint32_t dst, std::uint32_t src, std::uint64_t positions) {
        no_task("copy_slot");
        if (dst >= opt.slots || src >= opt.slots || positions > opt.capacity) throw std::invalid_argument("copy_slot");
        for (unsigned L = 0; L < kLayers; ++L) {
            for (unsigned plane = 0; plane < cache.size(); ++plane) {
                const auto bytes = pair::state::piece_bytes(kv::pieces[plane], 0, positions);
                hip_ok(hipMemcpy(cache_rows(plane, dst, L), cache_rows(plane, src, L), bytes,
                                 hipMemcpyDeviceToDevice), "copy cache plane");
            }
        }
    }

    // Prompt-state hand-off blob (engine.hpp export_rows / import_rows): per layer K, V, index key rows.
    void state_rows(std::uint32_t slot, std::uint64_t pos0, std::uint64_t n, std::uint8_t* host, bool to_host, unsigned l0 = 0,
                    unsigned l1 = kLayers, std::uint64_t captured = 0) {
        no_task("state rows");
        if (slot >= opt.slots || pos0 > opt.capacity || n > opt.capacity - pos0 || l1 > kLayers) throw std::invalid_argument("state rows: bad slot / range");
        const hipMemcpyKind kind = to_host ? hipMemcpyDeviceToHost : hipMemcpyHostToDevice;
        pair::state::for_each_dense_plane(kv::pieces, l0, l1, captured ? captured : n, n,
            [&](unsigned layer, unsigned plane, std::size_t offset, std::size_t bytes) {
                auto* dev = cache_rows(plane, slot, layer, pos0);
                if (to_host) hip_ok(hipMemcpy(host + offset, dev, bytes, kind), "export rows");
                else hip_ok(hipMemcpy(dev, host + offset, bytes, kind), "import rows");
            });
    }

    void set_taps(bool on) {
        no_task("set_taps");
        if (child_bank) bind_bank(false);
        if (on && taps_d == nullptr) taps_d = dalloc<float>(static_cast<std::size_t>(opt.max_rows) * 5 * kHidden);
        taps_on = on;
    }
    const float* head_logits(const float* rows_in, std::size_t n);
    void draft_head_tile(const float* rows_in, std::size_t n, float* out);
    void head_logits_blocks(const float* rows_in, std::size_t n, std::size_t block_rows, float* out);
    // Draft-only head (attach_draft_head): this rank's slice of a requant of the lm_head, read by head_logits() only.
    // STRIX_MM_DRAFT_HEAD=lib (default: strix_gemv) | sched (enqueue_linears_scheduled on a raw copy, strix_gemv bits) |
    // sched:V (that enqueue_linears form, V in 4 8 9 10; measured at R=7: K4 v9 1.77 ms vs K8 strix_gemv 2.96 ms).
    struct HipFree {
        void operator()(void* p) const { (void)hipFree(p); }
    };
    // Several may be attached (in-process comparisons); head_logits() reads dheads[dhead_sel], the last attached by
    // default, the target's head when dhead_sel < 0 (set_draft_head).
    struct DraftHead {
        Lin lin;                            // lib
        mmoe::Exl3 raw{};                   // sched
        std::unique_ptr<void, HipFree> ws;  // sched: enqueue_linears workspace (block counters zeroed)
        int version = 0;                    // sched:V
    };
    std::vector<DraftHead> dheads;
    int dhead_sel = -1;
    void attach_draft_head(const std::string& dir);
    // DSpark draft linears (attach_draft_exl3): DraftLinears, STRIX_MM_DRAFT_LIN=opt (default: q+k+v and gate+up grouped on
    // enqueue_linears, strix_gemv bits) | lib (strix_gemv per linear, 9bc47241) | load (both, Engine::set_draft_linears_opt).
    std::unique_ptr<DraftLinears> dlin;
    void attach_draft_exl3(const std::string& dir, dspark::DeviceDrafter& dd);

    // One host control message each way. When the route table puts this size on the host transport (no device
    // exchange, or the table's host band: both ranks the same answer), the communicator moves it straight from host
    // memory (exchange_host: the same message on the wire as exchange(), so a peer may use either); otherwise it
    // crosses the device buffers as before (H2D, exchange, D2H).
    void control_exchange(const void* out, void* in, std::size_t bytes, void* local_dev, void* remote_dev) {
        dist::Tag tag;
        tag.kind = static_cast<std::uint32_t>(dist::TagKind::control);
        tag.request = controls++;
        if (comm.host_routed(bytes)) {
            comm.exchange_host({static_cast<const std::byte*>(out), bytes}, {static_cast<std::byte*>(in), bytes}, tag);
            return;
        }
        hip_ok(hipMemcpy(local_dev, out, bytes, hipMemcpyHostToDevice), "ctl");
        comm.exchange(nullptr, local_dev, remote_dev, bytes, tag);
        hip_ok(hipMemcpy(in, remote_dev, bytes, hipMemcpyDeviceToHost), "ctl r");
    }

    std::array<std::uint32_t, 2> peer2(std::uint32_t a, std::uint32_t b) {
        const std::uint32_t mine[2] = {a, b};
        std::array<std::uint32_t, 2> theirs{};
        control_exchange(mine, theirs.data(), 8, am_local, am_remote);
        return theirs;
    }

    // Control channel (serve): `bytes` <= kControlBytes of host memory each way, same size on both ranks.
    void exchange_bytes(const void* out, void* in, std::size_t bytes) {
        if (bytes == 0 || bytes > kControlBytes) throw std::invalid_argument("exchange_bytes: 1..65536 bytes");
        control_exchange(out, in, bytes, ctl_local, ctl_remote);
    }

    void exchange_device(const void* src_dev, void* dst_dev, std::size_t bytes, hipStream_t on) {
        if (bytes == 0) throw std::invalid_argument("exchange_device: bytes must be > 0");
        dist::Tag tag;
        tag.kind = static_cast<std::uint32_t>(dist::TagKind::control);
        tag.request = controls++;
        comm.exchange(on, src_dev, dst_dev, bytes, tag);
    }

    std::uint32_t peer(std::uint32_t val) {
        std::uint32_t mine[2] = {val, 0}, theirs[2] = {0, 0};
        hip_ok(hipMemcpy(am_local, mine, 8, hipMemcpyHostToDevice), "ctl");
        dist::Tag tag;
        tag.kind = static_cast<std::uint32_t>(dist::TagKind::control);
        tag.request = controls++;
        comm.exchange(nullptr, am_local, am_remote, 8, tag);
        hip_ok(hipMemcpy(theirs, am_remote, 8, hipMemcpyDeviceToHost), "ctl r");
        return theirs[0];
    }
};

}  // namespace strix::minimax::engine
