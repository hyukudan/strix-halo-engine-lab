// MiniMax-H3-Image CUDA sm_120a DiT Forward Engine.
// Keeps all 50 INT8 ConvRot blocks + refiner + norms + adaLN + persistent workspace in VRAM.
// Zero per-step cudaMalloc/cudaFree. Fused fc1+SwiGLU epilogue. Fused single-pass Flash Attention.

#include "h3_cuda_backend.hpp"
#include "h3_cuda_common.cuh"
#include "h3/gemm/ref.hpp"
#include "h3/block/image_euler.hpp"
#include "core/pointwise.hpp"
#include "strix/env_flags.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <future>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace strix::h3::cuda {

namespace {

using namespace strix::h3::block;

bool prof_enabled() {
    static const bool on = []() {
        const char* s = strix::envcfg::lookup_unrecorded("STRIX_H3_CUDA_PROF");
        return s && s[0] == '1' && s[1] == '\0';
    }();
    return on;
}

struct AdaCacheKey {
    std::uint32_t nt = 0;
    std::uint32_t mrows = 0;
    std::vector<std::uint32_t> t_bits;

    bool operator==(const AdaCacheKey& o) const noexcept {
        return nt == o.nt && mrows == o.mrows && t_bits == o.t_bits;
    }
};

struct AdaCacheKeyHash {
    std::size_t operator()(const AdaCacheKey& k) const noexcept {
        std::uint64_t h = 14695981039346656037ULL;
        auto mix = [&](const void* p, std::size_t n) {
            const auto* b = static_cast<const unsigned char*>(p);
            for (std::size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ULL;
        };
        mix(&k.nt, sizeof(k.nt));
        mix(&k.mrows, sizeof(k.mrows));
        mix(k.t_bits.data(), k.t_bits.size() * sizeof(std::uint32_t));
        return static_cast<std::size_t>(h);
    }
};

AdaCacheKey make_adaln_key(std::uint32_t nt, std::uint32_t mrows, const std::vector<float>& t_vals) {
    AdaCacheKey key;
    key.nt = nt;
    key.mrows = mrows;
    key.t_bits.resize(t_vals.size());
    std::memcpy(key.t_bits.data(), t_vals.data(), t_vals.size() * sizeof(float));
    return key;
}

struct BlockModCache {
    DevBuf mod[6];
};

struct AdaCacheEntry {
    std::vector<BlockModCache> blocks;
    std::uint64_t bytes = 0;
    bool ready = false;
};

struct ProfSlot {
    cudaEvent_t a = nullptr;
    cudaEvent_t b = nullptr;
    int kind = 0;  // 0=ada, 1=quant, 2=gemm, 3=attn, 4=glue, 5=head
};

struct LinearDev {
    DevBuf w, ws;
    std::uint32_t n = 0, k = 0;
};

struct BlockDev {
    DevBuf norm1, norm2, q_norm, k_norm;
    DevBuf ada_w, ada_b;
    std::uint32_t ada_n = 0;
    LinearDev qkv, out, fc1, fc2;
};

struct RefinerBlockDev {
    DevBuf norm1, norm2, q_norm, k_norm;
    DevBuf qkv_w, qkv_b, out_w, out_b, fc1_w, fc1_b, fc2_w, fc2_b;
};

// Permute fc1 rows [2*kFfn, K] into 8-col gate / 8-col up pairs matching int8_imma_gemm_kernel<true>.
void permute_fc1_8pair(const QLinear& src, std::vector<std::int8_t>& w_out, std::vector<float>& ws_out) {
    const std::uint32_t half = src.n / 2U;
    const std::uint32_t k = src.k;
    w_out.resize(src.w.size());
    ws_out.resize(src.ws.size());
    for (std::uint32_t r = 0; r < src.n; ++r) {
        const std::uint32_t pair_id = r / 16U;
        const std::uint32_t in_pair = r % 16U;
        const bool is_up = in_pair >= 8U;
        const std::uint32_t out_col = pair_id * 8U + (r % 8U);
        const std::uint32_t sr = is_up ? (half + out_col) : out_col;
        std::memcpy(w_out.data() + static_cast<std::size_t>(r) * k,
                    src.w.data() + static_cast<std::size_t>(sr) * k, k);
        ws_out[r] = src.ws[sr];
    }
}

void build_silu_table(std::vector<std::uint16_t>& tbl) {
    tbl.resize(65536);
    for (std::uint32_t i = 0; i < 65536; ++i) {
        const float x = gemm::bf16_to_f32(static_cast<std::uint16_t>(i));
        const float s = x / (1.0F + std::exp(-x));
        tbl[i] = gemm::f32_to_bf16(s);
    }
}

void rope_tables_bf16(const std::vector<float>& inv_freq, const std::vector<double>& pos,
                      std::uint32_t S, std::vector<std::uint16_t>& rc, std::vector<std::uint16_t>& rs) {
    const std::uint32_t nfreq = static_cast<std::uint32_t>(inv_freq.size());  // 16
    const std::uint32_t half = 3U * nfreq;                                    // 48
    rc.resize(static_cast<std::size_t>(S) * half);
    rs.resize(static_cast<std::size_t>(S) * half);
    for (std::uint32_t r = 0; r < S; ++r) {
        for (std::uint32_t ax = 0; ax < 3U; ++ax) {
            const float p = static_cast<float>(pos[static_cast<std::size_t>(r) * 3U + ax]);
            for (std::uint32_t f = 0; f < nfreq; ++f) {
                const float ang = p * inv_freq[f];
                const std::size_t idx = static_cast<std::size_t>(r) * half + ax * nfreq + f;
                rc[idx] = gemm::f32_to_bf16(std::cos(ang));
                rs[idx] = gemm::f32_to_bf16(std::sin(ang));
            }
        }
    }
}

}  // namespace

struct CudaDitEngine::Impl {
    const GlobalWeights& g;
    cudaStream_t stream = nullptr;
    std::uint64_t resident = 0;

    // Global weights
    DevBuf silu_table;
    DevBuf final_norm, final_ada_w, final_ada_b;
    DevBuf vproj_w, vproj_b;
    DevBuf vout_w, vout_b;
    DevBuf cond_w, cond_b, refiner_final_norm;
    std::vector<RefinerBlockDev> refiner_blocks;

    // PDD heads cache
    std::vector<DevBuf> pdd_w, pdd_b;

    // 50 DiT blocks
    std::vector<BlockDev> blocks;

    // Persistent activation & scratch workspace (zero per-step mallocs)
    std::uint32_t max_rows = 0;
    SparseOptions sparse_opts;
    SparseWorkspace sparse_ws;
    DevBuf d_x, d_h, d_o, d_qkv, d_q, d_k, d_ao, d_sw;
    DevBuf d_q_i8, d_q_scale, d_flushed;
    DevBuf d_ada, d_mod[6];
    DevBuf d_temb, d_mod_row, d_rc, d_rs;
    std::uint32_t cached_rope_s = 0;
    std::uint64_t cached_rope_hash = 0;
    DevBuf euler_state;
    block::ImageEulerCursor euler_cursor;
    DevBuf d_vrows, d_vdst;
    DevBuf d_fada, d_f, d_out_rows;
    // Refiner scratch
    DevBuf d_rx, d_rh, d_ro, d_rqkv, d_rq, d_rk, d_rao, d_rf1, d_rsw;

    // R10: adaLN cache keyed by exact (nt, mrows, t_vals bits)
    std::unordered_map<AdaCacheKey, AdaCacheEntry, AdaCacheKeyHash> ada_cache;
    std::uint64_t ada_cache_bytes = 0;

    // P0.1: opt-in CUDA event stage profiling (STRIX_H3_CUDA_PROF=1)
    bool fuse_residual = false;
    bool prof = false;
    cudaEvent_t prof_step_start = nullptr;
    cudaEvent_t prof_step_end = nullptr;
    std::vector<ProfSlot> prof_slots;
    std::size_t prof_used = 0;

    void prof_reset() {
        prof_used = 0;
    }

    ProfSlot& prof_next(int kind) {
        if (prof_used >= prof_slots.size()) {
            ProfSlot s{};
            s.kind = kind;
            cuda_check(cudaEventCreate(&s.a), "prof event create a");
            cuda_check(cudaEventCreate(&s.b), "prof event create b");
            prof_slots.push_back(s);
        }
        ProfSlot& slot = prof_slots[prof_used++];
        slot.kind = kind;
        return slot;
    }

    explicit Impl(const GlobalWeights& gw) : g(gw), prof(prof_enabled()) {
        cuda_check(cudaStreamCreate(&stream), "create stream");
        if (prof) {
            cuda_check(cudaEventCreate(&prof_step_start), "prof step start");
            cuda_check(cudaEventCreate(&prof_step_end), "prof step end");
            prof_slots.reserve(700);
        }

        std::vector<std::uint16_t> silu;
        build_silu_table(silu);
        silu_table = upload_vec(silu, stream);

        final_norm = upload_vec(g.final_norm, stream);
        final_ada_w = upload_vec(g.final_adaln.w, stream);
        final_ada_b = upload_vec(g.final_adaln.b, stream);
        vproj_w = upload_vec(g.video_patch_proj.w, stream);
        vproj_b = upload_vec(g.video_patch_proj.b, stream);

        if (g.pdd_fused && g.pdd_steps > 1) {
            pdd_w.resize(g.pdd_steps);
            pdd_b.resize(g.pdd_steps);
            const std::size_t step_w = static_cast<std::size_t>(kVideoPatch) * kHidden;
            for (std::uint32_t s = 0; s < g.pdd_steps; ++s) {
                std::vector<float> sw(g.video_out.w.begin() + s * step_w, g.video_out.w.begin() + (s + 1) * step_w);
                std::vector<float> sb(g.video_out.b.begin() + s * kVideoPatch, g.video_out.b.begin() + (s + 1) * kVideoPatch);
                pdd_w[s] = upload_vec(sw, stream);
                pdd_b[s] = upload_vec(sb, stream);
                resident += pdd_w[s].bytes + pdd_b[s].bytes;
            }
        } else {
            vout_w = upload_vec(g.video_out.w, stream);
            vout_b = upload_vec(g.video_out.b, stream);
            resident += vout_w.bytes + vout_b.bytes;
        }

        cond_w = upload_vec(g.condition_proj.w, stream);
        cond_b = upload_vec(g.condition_proj.b, stream);
        refiner_final_norm = upload_vec(g.refiner_final_norm, stream);

        resident += silu_table.bytes + final_norm.bytes + final_ada_w.bytes + final_ada_b.bytes +
                    vproj_w.bytes + vproj_b.bytes + cond_w.bytes + cond_b.bytes + refiner_final_norm.bytes;

        refiner_blocks.resize(g.refiner.size());
        for (std::size_t i = 0; i < g.refiner.size(); ++i) {
            const auto& r = g.refiner[i];
            auto& d = refiner_blocks[i];
            d.norm1 = upload_vec(r.norm1, stream);
            d.norm2 = upload_vec(r.norm2, stream);
            d.q_norm = upload_vec(r.q_norm, stream);
            d.k_norm = upload_vec(r.k_norm, stream);
            d.qkv_w = upload_vec(r.qkv.w, stream);
            d.qkv_b = upload_vec(r.qkv.b, stream);
            d.out_w = upload_vec(r.out.w, stream);
            d.out_b = upload_vec(r.out.b, stream);
            d.fc1_w = upload_vec(r.fc1.w, stream);
            d.fc1_b = upload_vec(r.fc1.b, stream);
            d.fc2_w = upload_vec(r.fc2.w, stream);
            d.fc2_b = upload_vec(r.fc2.b, stream);
            resident += d.norm1.bytes + d.norm2.bytes + d.q_norm.bytes + d.k_norm.bytes +
                        d.qkv_w.bytes + d.qkv_b.bytes + d.out_w.bytes + d.out_b.bytes +
                        d.fc1_w.bytes + d.fc1_b.bytes + d.fc2_w.bytes + d.fc2_b.bytes;
        }
        cuda_check(cudaStreamSynchronize(stream), "init sync");
    }

    ~Impl() {
        for (auto& s : prof_slots) {
            if (s.a) cudaEventDestroy(s.a);
            if (s.b) cudaEventDestroy(s.b);
        }
        if (prof_step_start) cudaEventDestroy(prof_step_start);
        if (prof_step_end) cudaEventDestroy(prof_step_end);
        if (stream) cudaStreamDestroy(stream);
    }

    void ensure_workspace(std::uint32_t S, std::uint32_t nt, std::uint32_t max_vrows) {
        if (S > max_rows) {
            max_rows = S;
            d_x.alloc(static_cast<std::size_t>(S) * kHidden * 2);
            d_h.alloc(static_cast<std::size_t>(S) * kHidden * 2);
            d_o.alloc(static_cast<std::size_t>(S) * kHidden * 2);
            d_qkv.alloc(static_cast<std::size_t>(S) * 3U * kInner * 2);
            d_q.alloc(static_cast<std::size_t>(S) * kInner * 2);
            d_k.alloc(static_cast<std::size_t>(S) * kInner * 2);
            d_ao.alloc(static_cast<std::size_t>(S) * kInner * 2);
            d_sw.alloc(static_cast<std::size_t>(S) * kFfn * 2);
            d_q_i8.alloc(static_cast<std::size_t>(S) * kFfn);  // max K = 14336
            d_q_scale.alloc(static_cast<std::size_t>(S) * 4);
            d_flushed.alloc(4);
            d_mod_row.alloc(static_cast<std::size_t>(S) * 4);
            d_rc.alloc(static_cast<std::size_t>(S) * 48 * 2);
            d_rs.alloc(static_cast<std::size_t>(S) * 48 * 2);
            cached_rope_s = 0;
            cached_rope_hash = 0;
            resident += d_x.bytes + d_h.bytes + d_o.bytes + d_qkv.bytes + d_q.bytes + d_k.bytes +
                        d_ao.bytes + d_sw.bytes + d_q_i8.bytes + d_q_scale.bytes +
                        d_flushed.bytes + d_mod_row.bytes + d_rc.bytes + d_rs.bytes;
        }
        const std::uint32_t mrows = nt * 3U;
        d_ada.alloc(static_cast<std::size_t>(mrows) * 6U * kHidden * 4);
        d_temb.alloc(static_cast<std::size_t>(nt) * g.basis * 4);
        d_fada.alloc(static_cast<std::size_t>(nt) * 2U * kHidden * 4);
        for (int i = 0; i < 6; ++i) d_mod[i].alloc(static_cast<std::size_t>(mrows) * kHidden * 2);
        d_vrows.alloc(static_cast<std::size_t>(max_vrows) * kVideoPatch * 4);
        d_vdst.alloc(static_cast<std::size_t>(max_vrows) * 4);
        d_f.alloc(static_cast<std::size_t>(max_vrows) * kHidden * 4);
        d_out_rows.alloc(static_cast<std::size_t>(max_vrows) * kVideoPatch * 4);
    }

    void run_linear(const LinearDev& lin, const std::uint16_t* d_in, std::uint32_t m,
                    std::uint16_t* d_out, bool fuse_swiglu, strix::core::GatedResidual residual = {}) {
        if (!prof) {
            launch_convrot_quantize(d_in, lin.k, m, lin.k,
                                    d_q_i8.as<std::int8_t>(), d_q_scale.as<float>(),
                                    d_flushed.as<unsigned>(), stream);
            launch_int8_imma_gemm(d_q_i8.as<std::int8_t>(), d_q_scale.as<float>(),
                                  lin.w.as<std::int8_t>(), lin.ws.as<float>(),
                                  m, lin.n, lin.k, d_out, fuse_swiglu,
                                  silu_table.as<std::uint16_t>(), stream, residual);
            return;
        }
        ProfSlot& sq = prof_next(1);
        cudaEventRecord(sq.a, stream);
        launch_convrot_quantize(d_in, lin.k, m, lin.k,
                                d_q_i8.as<std::int8_t>(), d_q_scale.as<float>(),
                                d_flushed.as<unsigned>(), stream);
        cudaEventRecord(sq.b, stream);

        ProfSlot& sg = prof_next(2);
        cudaEventRecord(sg.a, stream);
        launch_int8_imma_gemm(d_q_i8.as<std::int8_t>(), d_q_scale.as<float>(),
                              lin.w.as<std::int8_t>(), lin.ws.as<float>(),
                              m, lin.n, lin.k, d_out, fuse_swiglu,
                              silu_table.as<std::uint16_t>(), stream);
        cudaEventRecord(sg.b, stream);
    }
};

CudaDitEngine::CudaDitEngine(const GlobalWeights& g, bool fuse_residual) : impl_(std::make_unique<Impl>(g)) {
    impl_->fuse_residual = fuse_residual;
}
CudaDitEngine::~CudaDitEngine() = default;

std::uint64_t CudaDitEngine::resident_bytes() const { return impl_->resident + impl_->sparse_ws.bytes + impl_->ada_cache_bytes; }

void CudaDitEngine::set_sparse_options(const SparseOptions& opts) {
    impl_->sparse_opts = opts;
    if (opts.enabled && impl_->max_rows > 0) {
        impl_->sparse_ws.ensure(impl_->max_rows);
    }
}

void CudaDitEngine::load_blocks(BlockSource& source, std::uint32_t max_rows) {
    auto& I = *impl_;
    I.ada_cache.clear();
    I.ada_cache_bytes = 0;
    const std::uint32_t nblk = source.num_blocks();
    I.blocks.resize(nblk);

    // R9: 1-block-ahead async prefetch overlaps host block load with fc1 permute + PCIe upload.
    std::future<std::shared_ptr<const BlockWeights>> next_blk;
    if (nblk > 0) {
        next_blk = std::async(std::launch::async, [&source]() { return source.block(0); });
    }
    for (std::uint32_t i = 0; i < nblk; ++i) {
        std::shared_ptr<const BlockWeights> b;
        try {
            b = next_blk.get();
            if (i + 1U < nblk) {
                const std::uint32_t ni = i + 1U;
                next_blk = std::async(std::launch::async, [&source, ni]() { return source.block(ni); });
            }
        } catch (...) {
            if (next_blk.valid()) next_blk.wait();
            throw;
        }
        if (b->qkv.operand != gemm::Operand::int8_convrot) {
            if (next_blk.valid()) next_blk.wait();
            throw std::runtime_error("h3 cuda: currently supports int8_convrot checkpoints");
        }
        auto& bd = I.blocks[i];
        bd.norm1 = upload_vec(b->norm1, I.stream);
        bd.norm2 = upload_vec(b->norm2, I.stream);
        bd.q_norm = upload_vec(b->q_norm, I.stream);
        bd.k_norm = upload_vec(b->k_norm, I.stream);
        bd.ada_w = upload_vec(b->adaln.w, I.stream);
        bd.ada_b = upload_vec(b->adaln.b, I.stream);
        bd.ada_n = b->adaln.n;

        auto up_lin = [&](const QLinear& q, LinearDev& dst, bool permute_fc1) {
            dst.n = q.n;
            dst.k = q.k;
            if (permute_fc1) {
                std::vector<std::int8_t> wp;
                std::vector<float> wsp;
                permute_fc1_8pair(q, wp, wsp);
                dst.w = upload_vec(wp, I.stream);
                dst.ws = upload_vec(wsp, I.stream);
            } else {
                dst.w = upload_vec(q.w, I.stream);
                dst.ws = upload_vec(q.ws, I.stream);
            }
            I.resident += dst.w.bytes + dst.ws.bytes;
        };
        up_lin(b->qkv, bd.qkv, false);
        up_lin(b->out, bd.out, false);
        up_lin(b->fc1, bd.fc1, true);
        up_lin(b->fc2, bd.fc2, false);

        I.resident += bd.norm1.bytes + bd.norm2.bytes + bd.q_norm.bytes + bd.k_norm.bytes +
                      bd.ada_w.bytes + bd.ada_b.bytes;
    }
    if (max_rows > 0) I.ensure_workspace(max_rows, 2, max_rows);
    cuda_check(cudaStreamSynchronize(I.stream), "load_blocks sync");
}

std::vector<std::uint16_t> CudaDitEngine::refine_text(const std::uint16_t* text_bf16,
                                                      std::uint32_t L, double* out_ms) {
    auto& I = *impl_;
    if (L == 0) return {};
    const auto t0 = std::chrono::steady_clock::now();

    DevBuf d_in(static_cast<std::size_t>(L) * kTextDim * 2);
    cuda_check(cudaMemcpyAsync(d_in.p, text_bf16, d_in.bytes, cudaMemcpyHostToDevice, I.stream), "refiner text H2D");

    I.d_rx.alloc(static_cast<std::size_t>(L) * kHidden * 2);
    I.d_rh.alloc(static_cast<std::size_t>(L) * kHidden * 2);
    I.d_ro.alloc(static_cast<std::size_t>(L) * kHidden * 2);
    I.d_rqkv.alloc(static_cast<std::size_t>(L) * 3U * kInner * 2);
    I.d_rq.alloc(static_cast<std::size_t>(L) * kInner * 2);
    I.d_rk.alloc(static_cast<std::size_t>(L) * kInner * 2);
    I.d_rao.alloc(static_cast<std::size_t>(L) * kInner * 2);
    I.d_rf1.alloc(static_cast<std::size_t>(L) * 2U * kFfn * 2);
    I.d_rsw.alloc(static_cast<std::size_t>(L) * kFfn * 2);

    launch_bf16_mma_linear(d_in.as<std::uint16_t>(), L,
                           I.cond_w.as<std::uint16_t>(), I.cond_b.as<std::uint16_t>(),
                           kHidden, kTextDim, I.d_rx.as<std::uint16_t>(), I.stream);

    for (const auto& rb : I.refiner_blocks) {
        launch_rmsnorm_mod(I.d_rx.as<std::uint16_t>(), rb.norm1.as<std::uint16_t>(),
                           nullptr, nullptr, nullptr, L, kHidden, kNormEps,
                           I.d_rh.as<std::uint16_t>(), I.stream);
        launch_bf16_mma_linear(I.d_rh.as<std::uint16_t>(), L,
                               rb.qkv_w.as<std::uint16_t>(), rb.qkv_b.as<std::uint16_t>(),
                               3U * kInner, kHidden, I.d_rqkv.as<std::uint16_t>(), I.stream);
        launch_qk_norm_rope(I.d_rqkv.as<std::uint16_t>(), L,
                            rb.q_norm.as<std::uint16_t>(), rb.k_norm.as<std::uint16_t>(),
                            nullptr, nullptr, kNormEps,
                            I.d_rq.as<std::uint16_t>(), I.d_rk.as<std::uint16_t>(), I.stream);
        launch_flash_attn_bf16_d128(I.d_rq.as<std::uint16_t>(), I.d_rk.as<std::uint16_t>(),
                                    I.d_rqkv.as<std::uint16_t>() + 2U * kInner, 3U * kInner, L, L,
                                    I.d_rao.as<std::uint16_t>(), I.stream);
        launch_bf16_mma_linear(I.d_rao.as<std::uint16_t>(), L,
                               rb.out_w.as<std::uint16_t>(), rb.out_b.as<std::uint16_t>(),
                               kHidden, kInner, I.d_ro.as<std::uint16_t>(), I.stream);
        launch_add_residual(I.d_rx.as<std::uint16_t>(), I.d_ro.as<std::uint16_t>(),
                            static_cast<std::uint64_t>(L) * kHidden, I.stream);

        launch_rmsnorm_mod(I.d_rx.as<std::uint16_t>(), rb.norm2.as<std::uint16_t>(),
                           nullptr, nullptr, nullptr, L, kHidden, kNormEps,
                           I.d_rh.as<std::uint16_t>(), I.stream);
        launch_bf16_mma_linear(I.d_rh.as<std::uint16_t>(), L,
                               rb.fc1_w.as<std::uint16_t>(), rb.fc1_b.as<std::uint16_t>(),
                               2U * kFfn, kHidden, I.d_rf1.as<std::uint16_t>(), I.stream);
        launch_swiglu(I.d_rf1.as<std::uint16_t>(), L, kFfn,
                      I.silu_table.as<std::uint16_t>(), I.d_rsw.as<std::uint16_t>(), I.stream);
        launch_bf16_mma_linear(I.d_rsw.as<std::uint16_t>(), L,
                               rb.fc2_w.as<std::uint16_t>(), rb.fc2_b.as<std::uint16_t>(),
                               kHidden, kFfn, I.d_ro.as<std::uint16_t>(), I.stream);
        launch_add_residual(I.d_rx.as<std::uint16_t>(), I.d_ro.as<std::uint16_t>(),
                            static_cast<std::uint64_t>(L) * kHidden, I.stream);
    }

    launch_rmsnorm_mod(I.d_rx.as<std::uint16_t>(), I.refiner_final_norm.as<std::uint16_t>(),
                       nullptr, nullptr, nullptr, L, kHidden, kNormEps,
                       I.d_rh.as<std::uint16_t>(), I.stream);

    auto out = download_vec<std::uint16_t>(I.d_rh.p, static_cast<std::size_t>(L) * kHidden, I.stream);
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

StreamOutputs CudaDitEngine::forward_step(const PackedLayout& L,
                                          const ForwardPlan& p,
                                          const StreamInputs& in,
                                          const PddContext* pdd,
                                          DitTimings* timings,
                                          std::uint32_t model_call) {
    auto& I = *impl_;
    const std::uint32_t S = L.seq_len;
    const std::uint32_t nt = p.n_t();
    const std::uint32_t mrows = p.n_mod_rows();
    const Segment& vseg = L.find(SegKind::video);
    const std::uint32_t mv = vseg.stop - vseg.start;

    I.ensure_workspace(S, nt, mv);

    const auto t0 = std::chrono::steady_clock::now();

    // 1. Prepare host-side small inputs (patchify, rope table, t_emb, mod_row)
    auto* euler = pdd ? pdd->euler : nullptr;
    I.euler_cursor.begin(euler);
    if (euler) {
        euler->validate(L, in);
        if (euler->index == 0) {
            const auto bytes = euler->rows.size() * sizeof(float);
            I.euler_state.alloc(bytes);
            I.d_vrows.alloc(bytes);
            cuda_check(cudaMemcpyAsync(I.euler_state.as<float>(), euler->rows.data(), bytes, cudaMemcpyHostToDevice, I.stream), "Euler state");
            cuda_check(core::pointwise::elements(euler->rows.size(), block::ImageEuler{
                I.euler_state.as<float>(), I.d_vrows.as<float>(), nullptr, 0, 0}, I.stream), "Euler input");
        }
    }
    std::vector<float> vx_f32(euler ? 0 : in.video_x.size());
    for (std::size_t i = 0; i < vx_f32.size(); ++i) vx_f32[i] = gemm::bf16_to_f32(in.video_x[i]);
    std::vector<float> vrows = euler ? std::vector<float>{} : patchify_video(vx_f32.data(), in.T, in.H, in.W);
    std::vector<std::int32_t> vdst(mv);
    for (std::uint32_t i = 0; i < mv; ++i) vdst[i] = static_cast<std::int32_t>(vseg.start + i);

    std::vector<float> temb = curve_t_emb(I.g, p.t_vals);
    std::vector<std::uint32_t> mr_host = mod_row_of(p.mod_segments, S);

    // Cache RoPE cos/sin table on GPU across steps with identical layout
    std::uint64_t pos_hash = 14695981039346656037ULL;
    {
        const auto* pb = reinterpret_cast<const unsigned char*>(L.position_ids.data());
        const std::size_t nb = L.position_ids.size() * sizeof(double);
        for (std::size_t i = 0; i < nb; ++i) pos_hash = (pos_hash ^ pb[i]) * 1099511628211ULL;
    }
    if (I.cached_rope_s != S || I.cached_rope_hash != pos_hash) {
        std::vector<std::uint16_t> rc, rs;
        rope_tables_bf16(I.g.inv_freq, L.position_ids, S, rc, rs);
        cuda_check(cudaMemcpyAsync(I.d_rc.p, rc.data(), rc.size() * 2, cudaMemcpyHostToDevice, I.stream), "rc");
        cuda_check(cudaMemcpyAsync(I.d_rs.p, rs.data(), rs.size() * 2, cudaMemcpyHostToDevice, I.stream), "rs");
        I.cached_rope_s = S;
        I.cached_rope_hash = pos_hash;
    }

    cuda_check(cudaMemcpyAsync(I.d_temb.p, temb.data(), temb.size() * 4, cudaMemcpyHostToDevice, I.stream), "temb");
    cuda_check(cudaMemcpyAsync(I.d_mod_row.p, mr_host.data(), mr_host.size() * 4, cudaMemcpyHostToDevice, I.stream), "mod_row");
    cuda_check(cudaMemsetAsync(I.d_flushed.p, 0, 4, I.stream), "zero flushed");

    // Populate initial residual stream x: [text | video]
    const Segment& tseg = L.find(SegKind::text);
    const std::uint32_t mt = tseg.stop - tseg.start;
    if (mt > 0 && !in.text.empty()) {
        cuda_check(cudaMemcpyAsync(I.d_x.as<std::uint16_t>() + static_cast<std::size_t>(tseg.start) * kHidden,
                                   in.text.data(), static_cast<std::size_t>(mt) * kHidden * 2,
                                   cudaMemcpyHostToDevice, I.stream), "text copy");
    }
    if (!euler) cuda_check(cudaMemcpyAsync(I.d_vrows.p, vrows.data(), vrows.size() * 4, cudaMemcpyHostToDevice, I.stream), "vrows");
    cuda_check(cudaMemcpyAsync(I.d_vdst.p, vdst.data(), vdst.size() * 4, cudaMemcpyHostToDevice, I.stream), "vdst");
    launch_patch_proj(I.d_vrows.as<float>(), mv, kVideoPatch,
                      I.vproj_w.as<float>(), I.vproj_b.as<float>(),
                      I.d_vdst.as<std::int32_t>(), I.d_x.as<std::uint16_t>(), I.stream);

    std::uint16_t* mod_ptr[6];
    for (int j = 0; j < 6; ++j) mod_ptr[j] = I.d_mod[j].as<std::uint16_t>();
    auto* x = I.d_x.as<std::uint16_t>();
    auto* h = I.d_h.as<std::uint16_t>();
    auto* o = I.d_o.as<std::uint16_t>();
    auto* mr = I.d_mod_row.as<std::uint32_t>();

    // R10: look up or populate cached adaLN modulation vectors for exact (nt, mrows, t_vals).
    const AdaCacheKey ada_key = make_adaln_key(nt, mrows, p.t_vals);
    AdaCacheEntry* ada_entry = nullptr;
    bool ada_hit = false;
    {
        auto it = I.ada_cache.find(ada_key);
        if (it != I.ada_cache.end() && it->second.blocks.size() == I.blocks.size()) {
            ada_entry = &it->second;
            ada_hit = it->second.ready;
        } else if (I.ada_cache.size() < 16U) {
            AdaCacheEntry entry;
            entry.blocks.resize(I.blocks.size());
            const std::size_t mod_bytes = static_cast<std::size_t>(mrows) * kHidden * 2;
            for (auto& bm : entry.blocks) {
                for (int j = 0; j < 6; ++j) {
                    bm.mod[j].alloc(mod_bytes);
                    entry.bytes += mod_bytes;
                }
            }
            I.ada_cache_bytes += entry.bytes;
            auto [ins_it, _] = I.ada_cache.emplace(ada_key, std::move(entry));
            ada_entry = &ins_it->second;
        }
    }

    if (I.prof) {
        I.prof_reset();
        cudaEventRecord(I.prof_step_start, I.stream);
    }

    // 2. Run all 50 DiT blocks (zero host syncs inside loop!)
    for (std::size_t i = 0; i < I.blocks.size(); ++i) {
        const auto& bd = I.blocks[i];
        if (ada_entry) {
            for (int j = 0; j < 6; ++j) mod_ptr[j] = ada_entry->blocks[i].mod[j].as<std::uint16_t>();
        }
        if (!ada_hit) {
            if (I.prof) {
                ProfSlot& sa = I.prof_next(0);
                cudaEventRecord(sa.a, I.stream);
                launch_linear_f64(I.d_temb.as<float>(), I.g.basis, nt,
                                  bd.ada_w.as<float>(), bd.ada_b.as<float>(),
                                  bd.ada_n, I.g.basis, I.d_ada.as<float>(), I.stream);
                launch_mod_vectors(I.d_ada.as<float>(), mrows, mod_ptr, I.stream);
                cudaEventRecord(sa.b, I.stream);
            } else {
                launch_linear_f64(I.d_temb.as<float>(), I.g.basis, nt,
                                  bd.ada_w.as<float>(), bd.ada_b.as<float>(),
                                  bd.ada_n, I.g.basis, I.d_ada.as<float>(), I.stream);
                launch_mod_vectors(I.d_ada.as<float>(), mrows, mod_ptr, I.stream);
            }
        }

        // Attention sublayer
        if (I.prof) {
            ProfSlot& sg = I.prof_next(4);
            cudaEventRecord(sg.a, I.stream);
            launch_rmsnorm_mod(x, bd.norm1.as<std::uint16_t>(), mr, mod_ptr[1], mod_ptr[0],
                               S, kHidden, kNormEps, h, I.stream);
            cudaEventRecord(sg.b, I.stream);
        } else {
            launch_rmsnorm_mod(x, bd.norm1.as<std::uint16_t>(), mr, mod_ptr[1], mod_ptr[0],
                               S, kHidden, kNormEps, h, I.stream);
        }
        I.run_linear(bd.qkv, h, S, I.d_qkv.as<std::uint16_t>(), false);
        if (I.prof) {
            ProfSlot& sg = I.prof_next(4);
            cudaEventRecord(sg.a, I.stream);
            launch_qk_norm_rope(I.d_qkv.as<std::uint16_t>(), S,
                                bd.q_norm.as<std::uint16_t>(), bd.k_norm.as<std::uint16_t>(),
                                I.d_rc.as<std::uint16_t>(), I.d_rs.as<std::uint16_t>(),
                                kNormEps, I.d_q.as<std::uint16_t>(), I.d_k.as<std::uint16_t>(), I.stream);
            cudaEventRecord(sg.b, I.stream);
        } else {
            launch_qk_norm_rope(I.d_qkv.as<std::uint16_t>(), S,
                                bd.q_norm.as<std::uint16_t>(), bd.k_norm.as<std::uint16_t>(),
                                I.d_rc.as<std::uint16_t>(), I.d_rs.as<std::uint16_t>(),
                                kNormEps, I.d_q.as<std::uint16_t>(), I.d_k.as<std::uint16_t>(), I.stream);
        }
        const bool use_sparse = I.sparse_opts.enabled &&
                                S >= 256U && vseg.start < S &&
                                model_call >= I.sparse_opts.dense_calls &&
                                i >= I.sparse_opts.dense_layers &&
                                !(i < 64U && ((I.sparse_opts.dense_layer_mask >> i) & 1ULL));
        auto run_attn = [&]() {
            if (use_sparse) {
                launch_flash_attn_bf16_d128_sparse(I.d_q.as<std::uint16_t>(), I.d_k.as<std::uint16_t>(),
                                                   I.d_qkv.as<std::uint16_t>() + 2U * kInner, 3U * kInner,
                                                   S, vseg.start, I.sparse_opts, I.sparse_ws,
                                                   I.d_ao.as<std::uint16_t>(), I.stream);
            } else {
                launch_flash_attn_bf16_d128(I.d_q.as<std::uint16_t>(), I.d_k.as<std::uint16_t>(),
                                            I.d_qkv.as<std::uint16_t>() + 2U * kInner, 3U * kInner, S, S,
                                            I.d_ao.as<std::uint16_t>(), I.stream);
            }
        };
        if (I.prof) {
            ProfSlot& sat = I.prof_next(3);
            cudaEventRecord(sat.a, I.stream);
            run_attn();
            cudaEventRecord(sat.b, I.stream);
        } else {
            run_attn();
        }
        auto project_residual = [&](const auto& lin, const std::uint16_t* input, const std::uint16_t* gate) {
            if (I.fuse_residual && !I.prof && lin.n == kHidden && supports_gated_residual()) {
                I.run_linear(lin, input, S, x, false, {mr, gate});
                return;
            }
            I.run_linear(lin, input, S, o, false);
            if (I.prof) {
                ProfSlot& sg = I.prof_next(4);
                cudaEventRecord(sg.a, I.stream);
                launch_gate_residual(x, o, mr, gate, S, kHidden, I.stream);
                cudaEventRecord(sg.b, I.stream);
            } else {
                launch_gate_residual(x, o, mr, gate, S, kHidden, I.stream);
            }
        };
        project_residual(bd.out, I.d_ao.as<std::uint16_t>(), mod_ptr[2]);

        // MLP sublayer (fused fc1 + SwiGLU!)
        if (I.prof) {
            ProfSlot& sg = I.prof_next(4);
            cudaEventRecord(sg.a, I.stream);
            launch_rmsnorm_mod(x, bd.norm2.as<std::uint16_t>(), mr, mod_ptr[4], mod_ptr[3],
                               S, kHidden, kNormEps, h, I.stream);
            cudaEventRecord(sg.b, I.stream);
        } else {
            launch_rmsnorm_mod(x, bd.norm2.as<std::uint16_t>(), mr, mod_ptr[4], mod_ptr[3],
                               S, kHidden, kNormEps, h, I.stream);
        }
        I.run_linear(bd.fc1, h, S, I.d_sw.as<std::uint16_t>(), true);
        project_residual(bd.fc2, I.d_sw.as<std::uint16_t>(), mod_ptr[5]);
    }
    if (ada_entry && !ada_hit) ada_entry->ready = true;

    // 3. Final layer & PDD output head selection
    ProfSlot* head_slot = nullptr;
    if (I.prof) {
        head_slot = &I.prof_next(5);
        cudaEventRecord(head_slot->a, I.stream);
    }
    launch_linear_f64(I.d_temb.as<float>(), I.g.basis, nt,
                      I.final_ada_w.as<float>(), I.final_ada_b.as<float>(),
                      2U * kHidden, I.g.basis, I.d_fada.as<float>(), I.stream);
    const float* sh = I.d_fada.as<float>() + static_cast<std::size_t>(p.video_t_row) * 2U * kHidden;
    launch_final_mod(x, vseg.start, mv, I.final_norm.as<std::uint16_t>(),
                     sh, sh + kHidden, kNormEps, I.d_f.as<float>(), I.stream);

    // Reuse already-uploaded resident pdd_w/pdd_b instead of per-step cudaMalloc/cudaFree
    DevBuf d_vbw, d_vbb;
    const float* head_w = I.vout_w.as<float>();
    const float* head_b = I.vout_b.as<float>();
    if (I.g.pdd_fused && I.g.pdd_steps > 1) {
        if (!pdd || pdd->sample_sigmas.size() != I.g.pdd_steps + 1) {
            throw std::runtime_error("h3 cuda: fused PDD head schedule mismatch");
        }
        const auto& ss = pdd->sample_sigmas;
        std::size_t idx = 0;
        float best = std::fabs(ss[0] - p.sigma_v);
        for (std::size_t j = 1; j < ss.size(); ++j) {
            const float d = std::fabs(ss[j] - p.sigma_v);
            if (d < best) { best = d; idx = j; }
        }
        if (idx >= I.pdd_w.size()) throw std::runtime_error("h3 cuda: PDD head index out of range");
        head_w = I.pdd_w[idx].as<float>();
        head_b = I.pdd_b[idx].as<float>();
    } else if (I.g.pdd_steps > 1) {
        F32Linear vbank, abank;
        if (select_heads(I.g, p, pdd, vbank, abank)) {
            d_vbw = upload_vec(vbank.w, I.stream);
            d_vbb = upload_vec(vbank.b, I.stream);
            head_w = d_vbw.as<float>();
            head_b = d_vbb.as<float>();
        }
    }
    launch_linear_f64(I.d_f.as<float>(), kHidden, mv, head_w, head_b,
                      kVideoPatch, kHidden, I.d_out_rows.as<float>(), I.stream);
    if (I.prof && head_slot) {
        cudaEventRecord(head_slot->b, I.stream);
        cudaEventRecord(I.prof_step_end, I.stream);
    }

    if (euler) {
        const bool last = euler->index == 5;
        cuda_check(core::pointwise::elements(euler->rows.size(), block::ImageEuler{
            I.euler_state.as<float>(), last ? nullptr : I.d_vrows.as<float>(), I.d_out_rows.as<float>(),
            pdd->sigma, euler->dt}, I.stream), "Euler update");
        if (last) {
            euler->rows = download_vec<float>(I.euler_state.as<float>(), euler->rows.size(), I.stream);
            euler->complete = true;
        }
    }
    const auto out_rows = euler ? std::vector<float>{} : download_vec<float>(I.d_out_rows.p, static_cast<std::size_t>(mv) * kVideoPatch, I.stream);
    const auto fl_vec = download_vec<unsigned>(I.d_flushed.p, 1, I.stream);

    const double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (I.prof) {
        double kind_ms[6] = {};
        for (std::size_t k = 0; k < I.prof_used; ++k) {
            float dt = 0.0F;
            cuda_check(cudaEventElapsedTime(&dt, I.prof_slots[k].a, I.prof_slots[k].b), "prof slot elapsed");
            kind_ms[I.prof_slots[k].kind] += static_cast<double>(dt);
        }
        float total_gpu_ms = 0.0F;
        cuda_check(cudaEventElapsedTime(&total_gpu_ms, I.prof_step_start, I.prof_step_end), "prof step elapsed");
        std::cout << "{\"stage\":\"cuda_prof\",\"call\":" << model_call
                  << ",\"ada_hit\":" << (ada_hit ? "true" : "false")
                  << ",\"ada_ms\":" << kind_ms[0]
                  << ",\"quant_ms\":" << kind_ms[1]
                  << ",\"gemm_ms\":" << kind_ms[2]
                  << ",\"attn_ms\":" << kind_ms[3]
                  << ",\"glue_ms\":" << kind_ms[4]
                  << ",\"head_ms\":" << kind_ms[5]
                  << ",\"total_gpu_ms\":" << total_gpu_ms
                  << ",\"wall_ms\":" << step_ms << "}\n";
    }
    if (timings) {
        timings->step_ms = step_ms;
        timings->flushed_groups = fl_vec[0];
        timings->resident_gb = static_cast<double>(I.resident + I.ada_cache_bytes) / (1024.0 * 1024.0 * 1024.0);
    }

    if (euler) {
        I.euler_cursor.commit(*euler);
        return {};
    }
    StreamOutputs so;
    const std::vector<float> v = unpatchify_video(out_rows.data(), L.latent_t, L.latent_h, L.latent_w);
    so.video_neg_v.resize(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) so.video_neg_v[i] = gemm::f32_to_bf16(-v[i]);
    return so;
}

}  // namespace strix::h3::cuda
