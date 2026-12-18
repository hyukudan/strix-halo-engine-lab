#include "batch_forward_impl.hpp"

#ifdef STRIX_HAVE_TIERSTREAM_HIP
namespace strix::deepseek41 {

// Advisory only. Borrow dead attention temporaries on the same stream
// between the completed attention and the next layer. All persistent
// caches, carry, FFN inputs, actual routes and HC counters stay intact.
void BatchForward::Impl::shadow_probe(unsigned next, unsigned slot, unsigned rows, unsigned position,
                                      const float* residual, bool attention, hipStream_t st) {
    namespace attn = ds41::attn;
    const auto& c = model.config;
    const unsigned hdim = c.hidden_size, k = c.num_experts_per_tok;
    const auto p = "blk." + std::to_string(next) + ".";
    const auto& live = slots[slot].layers;
    auto& w = shadow;
    for (unsigned half = 0; half < 2; ++half) {
        ds41::HalfSumView sum{raw.p, route_w.p, built.order.p, built.low_counts.p, rows, k, hdim, half,
                              half ? high.p : low.p};
        ds41::enqueue_half_sum(sum, st);
    }
    ds41::enqueue_hc_expand(shared.p, residual, mix_ffn.p, rows, hdim, w.residual.p, st, low.p, high.p);
    ds41::HcMixView hc_view;
    hc_view.stream = w.residual.p;
    hc_view.fn = devh(p + "hc_attn_fn.weight");
    hc_view.base = devf(p + "hc_attn_base.weight");
    hc_view.scale = devf(p + "hc_attn_scale.weight");
    hc_view.rows = rows;
    hc_view.hidden = hdim;
    hc_view.iters = c.hc_sinkhorn_iters;
    hc_view.hc_eps = static_cast<float>(c.hc_eps);
    hc_view.out = w.mix.p;
    hc_view.partial = mix_partial.p;
    ds41::enqueue_hc_mixes(hc_view, st);
    const float* ffn = w.residual.p;
    if (attention) {
        const auto& role = roles[next];
        const auto* rope = rope_rows.p + (role.rope == attn::RopeKind::window ? 0U : row_capacity);
        ds41::enqueue_hc_collapse(w.residual.p, mix_ffn.p, rows, hdim, w.x.p, st);
        ds41::enqueue_rms_norm(w.x.p, devf(p + "attn_norm.weight"), rows, hdim, hdim, 1e-20F, w.x.p, st);
        auto project = [&](const char* name, const float* in, unsigned width, float* out, unsigned count,
                           unsigned groups = 1U, unsigned parts = 1U) {
            ds41::enqueue_quantize_a8(in, width, rows, site_codes.p, site_deltas.p, site_sums.p, st);
            ds41::Q8A8View v;
            site_weight(v, p + name);
            v.rows = rows;
            v.count = count;
            v.per_group = count / groups;
            v.x_stride = width;
            v.out_stride = count;
            v.out = out;
            v.width = width / groups / parts;
            v.row_width = parts > 1 ? width : 0U;
            for (unsigned part = 0; part < parts; ++part) {
                v.k_offset = part * v.width;
                v.codes = site_codes.p + v.k_offset;
                v.deltas = site_deltas.p + v.k_offset / 32U;
                v.accumulate = part != 0;
                ds41::enqueue_q8_0_a8(v, st);
            }
        };
        const unsigned qdim = c.num_attention_heads * c.head_dim;
        const unsigned odim = c.o_groups * c.o_lora_rank;
        project("attn_q_a.weight", w.x.p, hdim, qr.p, c.q_lora_rank);
        ds41::enqueue_rms_norm(qr.p, devf(p + "attn_q_a_norm.weight"), rows, c.q_lora_rank,
                               c.q_lora_rank, 1e-20F, qr.p, st);
        project("attn_q_b.weight", qr.p, c.q_lora_rank, q.p, qdim);
        project("attn_kv.weight", w.x.p, hdim, kv.p, c.head_dim);
        check(hipMemcpyAsync(w.ring.p, live[next].ring.p, w.ring.bytes(), hipMemcpyDeviceToDevice, st), "probe ring");
        ds41::attn::hip::enqueue_window_write({kv.p, devf(p + "attn_kv_a_norm.weight"), rope,
            pos64.p, rows, AttentionHost::ring_capacity, w.ring.p}, st);
        attn::hip::AttentionView av{};
        av.rows = rows;
        av.capacity = AttentionHost::ring_capacity;
        av.topk = attn::kTopK;
        av.q = q.p;
        av.sink = devf(p + "attn_sinks.weight");
        av.rope = rope;
        av.pos = pos64.p;
        av.ring = w.ring.p;
        av.partial = attn_partial.p;
        av.o = o.p;
        if (role.ratio) {
            const auto source = static_cast<unsigned>(role.kv_source);
            // Only completed compressed entries from before this window.
            const auto available = position / roles[source].ratio;
            const auto count = std::min(available, attn::kTopK);
            check(hipMemsetD32Async(w.counts.p, static_cast<int>(count), rows, st), "probe counts");
            av.idx = w.index.p;
            av.idx_count = w.counts.p;
            av.kv_cache = live[source].kv;
        }
        attn::hip::enqueue_attention(av, st);
        project("attn_output_a.weight", o.p, qdim, o_low.p, odim, c.o_groups);
        project("attn_output_b.weight", o_low.p, odim, y.p, hdim, 1, 2);
        ds41::enqueue_hc_expand(y.p, w.residual.p, w.mix.p, rows, hdim, w.expanded.p, st);
        ffn = w.expanded.p;
    }
    ds41::enqueue_hc_collapse(ffn, w.mix.p, rows, hdim, w.x.p, st);
    ds41::enqueue_rms_norm(w.x.p, devf(p + "ffn_norm.weight"), rows, hdim, hdim, 1e-20F, w.x.p, st);
    ds41::RouterView router;
    router.x = w.x.p;
    const auto gate = p + "ffn_gate_inp.weight";
    if (router_bf16.contains(gate)) router.weight_bf16 = devh(gate);
    else router.weight = devf(gate);
    router.bias = devf(p + "exp_probs_b.bias");
    router.bias_image = devf(p + "exp_probs_b_vl.bias");
    router.image_rows = image_row.p;
    router.rows = rows;
    router.hidden = hdim;
    router.experts = c.n_routed_experts;
    router.top_k = k;
    router.route_scale = static_cast<float>(c.routed_scaling_factor);
    router.scores = w.scores.p;
    router.ids = w.ids.p;
    router.weights = w.weights.p;
    ds41::enqueue_router(router, st);
}
}
#endif
