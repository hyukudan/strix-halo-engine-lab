#pragma once
// Speculative MTP (Multi-Token Prediction, blk.40) drafter loader & hook for
// NemoChonk-Nano-95B-A7B-Preview.
//
// Exact verified schema of mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf (29 tensors):
//   - blk.40.nextn.{enorm, hnorm, shared_head_norm}.weight   F32  [3072]
//   - blk.40.nextn.eh_proj.weight                            BF16 [6144, 3072]
//   - blk.40.attn_norm.weight                                F32  [3072]
//   - blk.40.attn_{q,k,v,output}.weight                      BF16
//   - blk.40.indexer.{attn_k,attn_q_b,proj,k_norm,q_norm}.*
//   - blk.40.ffn_{norm,pre_exp_norm,routed_norm}.weight      F32
//   - blk.40.ffn_gate_inp.weight, blk.40.exp_probs_b.bias    F32
//   - blk.40.ffn_latent_{down,up}.weight                     BF16
//   - blk.40.ffn_{up,down}_exps.weight                       MXFP4 [768,4096,512]/[4096,768,512]
//   - blk.40.ffn_{up,down}_shexp.weight                      BF16
//   - token_embd.weight, output.weight                       BF16 (REUSED from main model!)
//
// Skipping token_embd.weight and output.weight saves ~3.2 GiB VRAM and load time:
// only ~1.89 GiB of blk.40.* tensors are uploaded onto GPU.

#include "nano_perf.cuh"

#include <algorithm>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define STRIX_MTP_API(x) hip##x
#else
#include <cuda_runtime.h>
#define STRIX_MTP_API(x) cuda##x
#endif

namespace strix::nemochonk::nano::mtp {
namespace gpu = exec::gpu_rows;

__global__ void mtp_add2_kernel(float *__restrict__ dst, const float *__restrict__ a,
                                const float *__restrict__ b, unsigned n) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n)
        dst[j] += a[j] + (b ? b[j] : 0.f);
}

template <class GgufSetT, class ResidentStoreT, class ConfigT>
struct MtpDrafter {
    GgufSetT mtp_set; // Owns TensorInfo metadata pointed to by store.map
    ResidentStoreT store;
    std::unique_ptr<perf::DeviceAttnCache> attn_cache;
    unsigned layer_idx = 40;
    ConfigT cfg;
    bool loaded = false;

    // Persistent scratch buffers for blk.40 forward step
    gpu::Buffer<float> eh_cat, h_buf, x_buf, y_buf, shortcut_buf;
    gpu::Buffer<float> attn_q, attn_k, attn_v, attn_out;
    gpu::Buffer<float> idx_k, idx_qn, idx_q, idx_w;
    gpu::Buffer<float> moe_z, moe_mixed, moe_up, moe_logits, moe_weights, moe_act, moe_slots;
    gpu::Buffer<float> shexp_act, shexp_out;
    gpu::Buffer<unsigned> moe_ids;

    MtpDrafter(const ConfigT &c, unsigned cap, unsigned lidx = 40)
        : layer_idx(lidx), cfg(c),
          eh_cat(size_t(c.hidden) * 2), h_buf(c.hidden), x_buf(c.hidden), y_buf(c.hidden),
          shortcut_buf(c.hidden),
          attn_q(size_t(c.attn_heads) * c.head_dim), attn_k(c.head_dim), attn_v(c.head_dim),
          attn_out(size_t(c.attn_heads) * c.head_dim),
          idx_k(c.idx_dim), idx_qn(c.hidden), idx_q(size_t(c.idx_heads) * c.idx_dim), idx_w(c.idx_heads),
          moe_z(c.latent), moe_mixed(c.latent), moe_up(c.hidden), moe_logits(c.experts),
          moe_weights(c.top_k), moe_act(size_t(c.top_k) * 4096), moe_slots(size_t(c.top_k) * c.latent),
          shexp_act(4096), shexp_out(c.hidden), moe_ids(c.top_k) {
        attn_cache = std::make_unique<perf::DeviceAttnCache>(cap, c.head_dim, c.idx_dim, c.idx_top_k);
    }

    // Parse & selectively upload only blk.<layer_idx>.* tensors from MTP GGUF.
    void load(const std::string &path) {
        mtp_set = GgufSetT{};
        mtp_set.parse_shard(path, false, true);
        if (!mtp_set.all_intact())
            throw std::runtime_error("MTP GGUF failed integrity bounds check: " + path);

        const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
        using TensorPtr = const typename decltype(mtp_set.tensors)::mapped_type *;
        std::vector<TensorPtr> keep;
        for (const auto &[name, ti] : mtp_set.tensors) {
            if (name.rfind(prefix, 0) == 0)
                keep.push_back(&ti);
        }
        std::sort(keep.begin(), keep.end(),
                  [](TensorPtr a, TensorPtr b) { return a->abs_offset < b->abs_offset; });

        if (keep.empty())
            throw std::runtime_error("MTP GGUF missing " + prefix + "* tensors: " + path);

        size_t uploaded = perf::load_shard_pinned_async(
            path, keep,
            [&](TensorPtr ti) -> gpu::Byte * {
                auto buf = std::make_unique<gpu::Buffer<gpu::Byte>>(ti->nbytes);
                gpu::Byte *p = buf->p;
                store.map.emplace(ti->name, typename decltype(store.map)::mapped_type{ti, std::move(buf)});
                return p;
            },
            false);
        store.total_bytes += uploaded;

        // Verify required NextN + attn + MoE tensors exist
        for (const char *req_s : {"nextn.enorm.weight", "nextn.hnorm.weight", "nextn.eh_proj.weight",
                                  "nextn.shared_head_norm.weight", "attn_norm.weight", "attn_q.weight",
                                  "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                  "ffn_norm.weight", "ffn_pre_exp_norm.weight", "ffn_routed_norm.weight",
                                  "ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_latent_down.weight",
                                  "ffn_latent_up.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
                                  "ffn_up_shexp.weight", "ffn_down_shexp.weight"}) {
            (void)store.req(prefix + req_s);
        }
        loaded = true;
        std::cout << "MTP loaded: " << keep.size() << " tensors ("
                  << (double(uploaded) / double(1ULL << 30))
                  << " GiB, reusing main token_embd/output)\n";
    }

    void matvec(const std::string &name, const float *x, float *y, unsigned k, unsigned rows,
                float clamp, STRIX_MTP_API(Stream_t) stream) const {
        const auto &t = store.req(name);
        if (t.info->type == decltype(t.info->type)::BF16)
            perf::launch_matvec_bf16(t.dev->p, x, y, k, rows, clamp, stream);
        else if (t.info->type == decltype(t.info->type)::F32)
            perf::launch_matvec_f32(t.dev->p, x, y, k, rows, clamp, stream);
        else
            throw std::runtime_error("unsupported MTP matvec dtype for " + name);
    }

    // Execute one speculative draft step (graph-safe via *d_pos):
    //   h = eh_proj([rms_norm(emb, enorm); rms_norm(prev_hidden, hnorm)])
    //   h = h + attn(rms_norm(h, attn_norm))
    //   h = h + moe(rms_norm(h, ffn_pre_exp_norm)) + shexp(rms_norm(h, ffn_norm))
    //   out_hidden = rms_norm(h, shared_head_norm)
    void draft_step(const float *emb, const float *prev_hidden, const unsigned *d_pos, float *out_hidden,
                    STRIX_MTP_API(Stream_t) stream = nullptr, bool h_first = false) {
        if (!loaded)
            throw std::runtime_error("MtpDrafter::draft_step called before load()");
        const std::string p = "blk." + std::to_string(layer_idx) + ".";
        const unsigned H = cfg.hidden;

        // 1. Concat normalized embedding and previous hidden state, project 2H -> H
        perf::mtp_concat_norm_kernel<<<1, 256, 0, stream>>>(
            emb, prev_hidden, store.f32(p + "nextn.enorm.weight"), store.f32(p + "nextn.hnorm.weight"),
            eh_cat.p, H, cfg.rms_eps, h_first);
        matvec(p + "nextn.eh_proj.weight", eh_cat.p, h_buf.p, H * 2, H, -1.f, stream);

        // 2. Attention sub-block (reuses GPU-resident DeviceAttnCache)
        perf::rmsnorm_fast_kernel<<<1, 256, 0, stream>>>(h_buf.p, x_buf.p, store.f32(p + "attn_norm.weight"),
                                                         H, cfg.rms_eps);
        matvec(p + "attn_q.weight", x_buf.p, attn_q.p, H, cfg.attn_heads * cfg.head_dim, -1.f, stream);
        matvec(p + "attn_k.weight", x_buf.p, attn_k.p, H, cfg.head_dim, -1.f, stream);
        matvec(p + "attn_v.weight", x_buf.p, attn_v.p, H, cfg.head_dim, -1.f, stream);
        matvec(p + "indexer.attn_k.weight", x_buf.p, idx_k.p, H, cfg.idx_dim, -1.f, stream);
        perf::layernorm_fast_kernel<<<1, 256, 0, stream>>>(
            idx_k.p, idx_k.p, store.f32(p + "indexer.k_norm.weight"), store.f32(p + "indexer.k_norm.bias"),
            cfg.idx_dim, cfg.ln_eps);
        attn_cache->step_device(attn_q.p, attn_k.p, attn_v.p, idx_k.p, idx_q.p, idx_w.p, attn_out.p,
                                cfg.attn_heads, d_pos, stream);
        matvec(p + "attn_output.weight", attn_out.p, y_buf.p, cfg.attn_heads * cfg.head_dim, H, -1.f, stream);
        mtp_add2_kernel<<<(H + 255) / 256, 256, 0, stream>>>(h_buf.p, y_buf.p, nullptr, H);

        // 3. MoE + shared expert sub-block (reuses fast grouped b17 kernels)
        perf::rmsnorm_fast_kernel<<<1, 256, 0, stream>>>(
            h_buf.p, shortcut_buf.p, store.f32(p + "ffn_pre_exp_norm.weight"), H, cfg.rms_eps);
        perf::rmsnorm_fast_kernel<<<1, 256, 0, stream>>>(h_buf.p, x_buf.p, store.f32(p + "ffn_norm.weight"),
                                                         H, cfg.rms_eps);
        matvec(p + "ffn_gate_inp.weight", shortcut_buf.p, moe_logits.p, H, cfg.experts, -1.f, stream);
        perf::route_fast_kernel<<<1, 32, 0, stream>>>(moe_logits.p, store.f32(p + "exp_probs_b.bias"),
                                                      cfg.experts, cfg.top_k, moe_ids.p, moe_weights.p);
        matvec(p + "ffn_latent_down.weight", shortcut_buf.p, moe_z.p, H, cfg.latent, -1.f, stream);
        const auto &up_exps = store.req(p + "ffn_up_exps.weight");
        const auto &dn_exps = store.req(p + "ffn_down_exps.weight");
        perf::launch_moe_b17_grouped(up_exps.dev->p, dn_exps.dev->p, moe_ids.p, moe_weights.p, moe_z.p,
                                     moe_act.p, moe_slots.p, moe_mixed.p,
                                     store.f32(p + "ffn_routed_norm.weight"), cfg.latent, 4096, cfg.top_k,
                                     cfg.expert_clamp, cfg.expert_scale, cfg.rms_eps, stream);
        matvec(p + "ffn_latent_up.weight", moe_mixed.p, moe_up.p, cfg.latent, H, -1.f, stream);
        matvec(p + "ffn_up_shexp.weight", x_buf.p, shexp_act.p, H, 4096, cfg.expert_clamp, stream);
        matvec(p + "ffn_down_shexp.weight", shexp_act.p, shexp_out.p, 4096, H, -1.f, stream);
        mtp_add2_kernel<<<(H + 255) / 256, 256, 0, stream>>>(h_buf.p, moe_up.p, shexp_out.p, H);

        // 4. Shared head norm -> logits input
        perf::rmsnorm_fast_kernel<<<1, 256, 0, stream>>>(
            h_buf.p, out_hidden, store.f32(p + "nextn.shared_head_norm.weight"), H, cfg.rms_eps);
    }
};

} // namespace strix::nemochonk::nano::mtp

#undef STRIX_MTP_API
