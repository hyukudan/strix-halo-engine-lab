#include "strix/qwen35/hip_slot_policy.hpp"
#include "engine_impl.hpp"

#include "strix/qwen35/iu4_draft_head.hpp"
#include "strix/spec/draft/draft_rows.hpp"
#include "strix/vision/image_prompt.hpp"

#include "../../attn_core/dense_decode.hpp"
#include "../../attn_core/dense_decode_flash.hpp"
#include "../../attn_core/cache_shadow.hpp"
#include "../../attn_core/split_decode.hpp"
#include "decode_attn_core_hip.hpp"
#include "../../core/dense_linear.hpp"
#include "../../core/dense_linear_iu4.hpp"
#include "../../core/tp_join.hpp"
#include "../../xport/tp_join_map_hip.hpp"
#include "../../core/null_perturb.hpp"
#include "../../core/embedding_rows_hip.hpp"
#include "../../core/head_argmax_mapped_hip.hpp"
#include "../../core/pointwise.hpp"
#include "../../core/row_copy_device.hpp"
#include "../../core/loop_adapter_device.hpp"
#include "../../ops/glu/glu_device.hpp"

namespace strix::qwen35 {

namespace hip_engine_detail {

// Unpacks ResidentScreen replies into contiguous token ids and propagates any non-finite status
// using the exact argmax::pick_store rule (status == 0 leaves *status untouched; nonzero writes id 0).
struct UnpackScreenReply {
    const HipGreedyRowsReply* replies;
    int* out;
    unsigned* status;
    __device__ void operator()(unsigned i) const {
        const auto r = replies[i];
        out[i] = r.status ? 0 : static_cast<int>(r.token);
        if (r.status) {
            *status = r.status;
            __threadfence_system();
        }
    }
};

}  // namespace hip_engine_detail

// Exact TP joins / split argmax: shared HIP core (src/core/tp_join.hpp).
using core::tp_join::tp_join_kernel;
using core::tp_join::tp_join16_kernel;
using core::tp_join::tp_draft_map_kernel;
using core::tp_join::tp_select_kernel;
using core::tp_join::tp_select2_kernel;
using core::tp_join::tp_pick_kernel;
using core::tp_join::tp_pick_join_kernel;
using core::tp_join::tp_pick_join_draft_map_kernel;

void HipEngine::Impl::save_gdn_projections(GdnProjections projection, std::size_t layer,
                          unsigned qkv_elements, unsigned scalar_elements) const {
    STRIX_HIP_LAUNCH(Rdna3Layout, core::row_copy::copy_three_planes_kernel<<<64, 256, 0, stream>>>(
        projection.qkv, projection.beta, projection.gate, raw_qkv + layer * qkv_round_stride(),
        raw_beta + layer * scalar_round_stride(), raw_gate + layer * scalar_round_stride(),
        qkv_elements, scalar_elements));
}

void HipEngine::Impl::tp_gather(float* rank_slots, unsigned slot_floats, std::size_t bytes) {
    strix::xport::tp_join_exec::swap(tp.gather, stream, rank_slots, std::size_t(slot_floats) * 4U, bytes, tp.gathers);
}

std::size_t HipEngine::Impl::tp_join_bytes(const TpJoin& j, unsigned rows, bool f16_path) const noexcept {
    const std::size_t words = std::size_t(rows) * j.maxw;
    if (tp.int8_wire) return strix::pair::int8_g256_wire::wire_bytes(words);
    if (f16_path && tp.f16) return words * 2U;
    return words * 4U;
}

// All-gather of the slots' first rows x maxw words, then out[rows][cols] = the joined rows.
void HipEngine::Impl::tp_join(const TpJoin& j, unsigned rows, float* out, std::size_t next_bytes, bool allow_int8) {
    if (tp.int8_wire && allow_int8) {
        strix::xport::tp_join_exec::join_map_int8_g256(tp.gather, stream, tp_slot(), tp.wslots, tp.rank, tp.slot_floats,
                                                       j.base, j.stride, j.maxw, j.cols, rows, out, tp.gathers, next_bytes);
        return;
    }
    strix::xport::tp_join_exec::join_map(tp.gather, stream, tp.slots, tp.slot_floats, j.base, j.stride, j.maxw, j.cols, rows, out, tp.gathers, next_bytes);
}

// Columns [first, first + count) of IU4 w with the one-rank row sweeps and FP16 conversion (as linear16).
void HipEngine::Impl::tp_cols(const Tensor& w, const float* xin, unsigned first, unsigned count, float* out, unsigned out_stride, unsigned rows) {
    core::dense_row_sweeps(rows, [&](unsigned r, unsigned m) {
        core::dense_iu4::prepare(xin + std::size_t(r) * w.inputs, iu4.xh, w.inputs, m, stream);
        core::dense_iu4::run_cols(w.data, w.inputs, w.outputs, first, count, iu4.xh, out + std::size_t(r) * out_stride, out_stride,
                                  m, stream);
    });
}

// Join that feeds an IU4 GEMV only. FP16 mode: convert this rank's slot with prepare's elementwise kernel, gather
// halves (half the bytes), join into iu4.xh in prepare's placement; returns true (xh holds the rows, `out` untouched).
// Otherwise the FP32 join into `out`; returns false.
bool HipEngine::Impl::tp_join_x(const TpJoin& j, unsigned rows, float* out, bool need_float, std::size_t next_bytes) {
    // LoRA A reads the original FP32 values. An IU4-only consumer may gather prepared halves.
    if (!tp.f16 || need_float) {
        tp_join(j, rows, out, next_bytes, true);
        return false;
    }
    if (tp.int8_wire) {
        strix::xport::tp_join_exec::join_map_f16_int8_g256(tp.gather, stream, tp_slot(), tp.wslots, tp.rank, tp.slot_floats,
                                                           j.base, j.stride, j.maxw, j.cols, rows, iu4.xh, tp.gathers, next_bytes);
        return true;
    }
    strix::xport::tp_join_exec::join_map_f16(tp.gather, stream, tp_slot(), tp.hslots, tp.rank, tp.slot_floats, j.base, j.stride, j.maxw, j.cols, rows, iu4.xh,
                                      tp.gathers, next_bytes);
    return true;
}

// tp_cols, or (xh_ready) the same run_cols sweeps on the joined activation rows (sweep r reads xh + r * K: the
// prepare placement permutes inside aligned 8-word groups and K % 8 == 0, so the offset rows are prepare's rows).
void HipEngine::Impl::tp_cols_x(const Tensor& w, const float* xin, bool xh_ready, unsigned first, unsigned count, float* out, unsigned out_stride,
               unsigned rows) {
    if (!xh_ready) return tp_cols(w, xin, first, count, out, out_stride, rows);
    core::dense_row_sweeps(rows, [&](unsigned r, unsigned m) {
        core::dense_iu4::run_cols(w.data, w.inputs, w.outputs, first, count, iu4.xh + std::size_t(r) * w.inputs,
                                  out + std::size_t(r) * out_stride, out_stride, m, stream);
    });
}

// Keep the incumbent TP schedule until grouped column stores pass two-rank identity checks.
static bool tp_group_projections() {
    static const bool enabled = strix::envcfg::flag("STRIX_TP_GROUP_PROJECTIONS", false);
    return enabled && decode_fuse() && !core::dense_iu4::reference_flag();
}

// silu(gate) * up of the mlp share into out [rows][gun] (as glu16). xh_ready: xin's rows are already prepared in
// iu4.xh (the norm's epilogue, prepare's placement: sweep r reads xh + r * H), so no prepare runs.
void HipEngine::Impl::tp_gate_up(const Tensor& g, const Tensor& u, const float* xin, float* out, unsigned rows, bool xh_ready,
                                 const LoopLayer* ad, unsigned fold) {
    core::dense_row_sweeps(rows, [&](unsigned r, unsigned m) {
        const _Float16* xh = iu4.xh;
        if (xh_ready) xh += std::size_t(r) * H;
        else core::dense_iu4::prepare(xin + std::size_t(r) * H, iu4.xh, H, m, stream);
        if (tp_group_projections() && tp.gun && g.fmt == kIu4Fmt &&
            g.inputs == H && u.inputs == H && g.outputs == I && u.outputs == I && u.fmt == kIu4Fmt) {
            core::dense_iu4::run_column_group({{{g.data, I, iu4.g}, {tp.gu0, tp.gun}},
                                               {{u.data, I, iu4.u}, {tp.gu0, tp.gun}}}, H, xh, m, stream);
        } else {
            core::dense_iu4::run_cols(g.data, H, I, tp.gu0, tp.gun, xh, iu4.g, tp.gun, m, stream);
            core::dense_iu4::run_cols(u.data, H, I, tp.gu0, tp.gun, xh, iu4.u, tp.gun, m, stream);
        }
        if (ad) loop_lora(ad, core::AdapterSite::mlp_up, fold, xin + std::size_t(r) * H, iu4.u, m);
        STRIX_HIP_LAUNCH(Rdna3Layout, ops::glu::swiglu_grid_kernel<<<256, 256, 0, stream>>>(iu4.g, iu4.u, out + std::size_t(r) * tp.gun, std::size_t(m) * tp.gun, ops::glu::NoPreparedStore{}));
    });
}

void HipEngine::Impl::reset_state(LoopData& data) {
    deferred_trunk_head = {};
    deferred_mtp_head = {};
    HK(hipMemsetAsync(gdn_buf.committed(), 0, sb * n_gdn, stream));
    HK(hipMemsetAsync(conv_all, 0, cb * n_gdn, stream));
    // Every pass uses the same committed frontier as the trunk. Resetting it
    // invalidates all KV rows, including compact TP rows, without clearing capacity.
    data.think.inside = false;
    data.pending_think_mask = 0;
    committed = pending = 0;
    HK(hipStreamSynchronize(stream));
}

void HipEngine::Impl::begin_gdn_row_span(unsigned rows) {
    if (!n_gdn) return;
    if (!round_mode) {
        HK(hipMemcpyAsync(bak_conv, conv_all, cb * n_gdn, hipMemcpyDeviceToDevice, stream));
    } else if (round_mode == session::RollbackMode::tape && rows - 1U > checkpoint_rows) {
        if (checkpoints) {
            HK(hipStreamSynchronize(stream));
            HK(hipFree(checkpoints));
            checkpoints = nullptr;
            checkpoint_rows = 0;
        }
        // The last row uses the existing shadow bank. The other images are written by verify.
        HK(hipMalloc(&checkpoints, n_gdn * sb * (rows - 1U)));
        checkpoint_rows = rows - 1U;
    }
}

void HipEngine::Impl::replay_legacy(unsigned keep) {
    if (!n_gdn) return;
    HK(hipMemcpyAsync(conv_all, bak_conv, cb * n_gdn, hipMemcpyDeviceToDevice, stream));
    if (keep == 0U) return;
    for (unsigned l = 0; l < gdn_index.size(); ++l) {
        if (gdn_index[l] == ~0U) continue;
        const std::size_t gi = gdn_index[l];
        auto& y = state_layer(l);
        HipGdnDimsStep g{};
        g.qkv = raw_qkv + gi * qkv_round_stride();
        g.beta = raw_beta + gi * scalar_round_stride();
        g.gate = raw_gate + gi * scalar_round_stride();
        g.core = core_r; g.matrix = y.gdn_state; g.z = z;
        g.conv_state = y.conv_state; g.conv = y.conv.data; g.dt = y.dt.data; g.a = y.a.data; g.norm = y.snorm.data;
        g.small_type = 0; g.key_heads = cfg.gdn_key_heads; g.value_heads = GH; g.head_dim = cfg.gdn_key_dim;
        g.kernel = cfg.gdn_conv_kernel; g.rows = keep; g.qk_epsilon = 1e-6F; g.rms_epsilon = cfg.rms_eps;
        g.norm_kind = HipGdnGatedNorm::swish;
        if (tp.on) tp_dims(y, g);
        hip_gdn_decode_step_dims(g, stream);
    }
}

void HipEngine::Impl::commit_gdn_row_span(unsigned keep) {
    const auto commit = session::plan_recurrent_commit(
        round_mode.value_or(session::RollbackMode::replay), pending, keep);
    using Source = session::RecurrentCommitSource;
    if (!round_mode && commit.source != Source::final) {
        replay_legacy(keep);
        return;
    }
    if (commit.source == Source::base || !n_gdn) return;
    if (commit.source == Source::operands || commit.source == Source::checkpoint) {
        hip_gdn_commit_partial_dims({
            .qkv = raw_qkv, .beta = raw_beta, .gate = raw_gate,
            .matrix = gdn_buf.committed(),
            .checkpoint = commit.source == Source::checkpoint
                ? checkpoints + commit.checkpoint_row() * matrix_stride() : nullptr,
            .matrix_out = gdn_buf.window_target(),
            .conv = conv_all, .samples = conv_samples, .conv_out = bak_conv,
            .qkv_layer_stride = qkv_round_stride(), .scalar_layer_stride = scalar_round_stride(),
            .matrix_layer_stride = matrix_stride(), .checkpoint_layer_stride = checkpoint_stride(),
            .conv_layer_stride = conv_stride(), .sample_layer_stride = qkv_round_stride(),
            .layers = n_gdn, .key_heads = tp.on ? tp.nk : cfg.gdn_key_heads,
            .value_heads = tp.on ? tp.gh : GH, .head_dim = cfg.gdn_key_dim,
            .taps = cfg.gdn_conv_kernel, .keep = commit.keep,
        }, stream);
    }
    gdn_buf.accept_all();
    if (round_mode) std::swap(conv_all, bak_conv);
    point_gdn_layers();
}

HipRowsOut HipEngine::Impl::run_tp(const std::uint32_t* tokens, unsigned n, LogitRows want, bool defer) {
    deferred_trunk_head = {};
    if (n < 1U || n > kMaxRows) throw std::invalid_argument("tensor-parallel windows take 1..16 rows");
    if (pending) { commit_gdn_row_span(0U); pending = 0; }  // an uncommitted window is discarded
    core::require_capacity(committed, n, opt.max_positions);
    core::validate_token_ids(tokens, n, cfg.vocab);
    const unsigned pos = committed;
    if (defer) begin_gdn_row_span(n);
    HK(hipMemcpyAsync(d_ids, tokens, n * 4U, hipMemcpyHostToDevice, stream));
    STRIX_HIP_LAUNCH(Rdna3Layout, core::embedding::embedding_rows_kernel<<<n, 256, 0, stream>>>(embd.data, embd.fmt, embd.row_bytes, H, d_ids, x));
    // Decode launch fusion, as the one-rank pass (STRIX_DECODE_FUSE, default on; 0 = the separate launches): each
    // residual add folds into the next norm (src/ops/norm/norm_device.hpp: the same FP32 add, the same reduction) and
    // for rows <= 16 the norms store the prepared FP16 rows that the column shares of the IU4 projections read (one
    // prepare per input instead of one per projection). Same operands, same bits.
    const bool fuse = decode_fuse();
    const bool pre = fuse && n <= kMaxRows && iu4.xh && !core::dense_iu4::reference_flag();
    LoopWindow window{fuse, pre ? iu4.xh : nullptr, nullptr, nullptr, defer};
    for (unsigned l = 0; l < cfg.layers; ++l)
        tp_layer(L[l], gdn_index[l], n, pos, window, fuse && l + 1U < cfg.layers);
    auto out = tp_head(n, want);
    HK(hipGetLastError());
    if (defer) pending = n;
    else committed += n;
    return out;
}

void HipEngine::Impl::tp_layer(Layer& y, unsigned gi, unsigned n, unsigned pos, LoopWindow& window,
                               bool carry_out, const LoopLayer* ad, unsigned fold) {
    using S = core::AdapterSite;
    const bool fuse = window.fuse, pre = window.xh_pre != nullptr, defer = window.defer;
    auto* const xh_pre = window.xh_pre;
    const unsigned nb = (n * H + 255U) / 256U;
    float* slot = tp_slot();
    rmsnorm_fused(x, window.carry, y.attn_norm, H, cfg.rms_eps, xn, n, xh_pre, stream);
    window.carry = nullptr;
    if (gi != ~0U) {
        const auto operands = gdn_projections(gi, defer);
        if (pre && tp_group_projections() && y.tqkv.outputs == tp.gc && y.tz.outputs == tp.gv && tp.gc && tp.gv) {
            group_ready({{&y.tqkv, operands.qkv}, {&y.tz, z}}, xn, pre, n, stream, wide, iu4);
        } else {
            tp_cols_x(y.tqkv, xn, pre, 0U, tp.gc, operands.qkv, tp.gc, n);
            tp_cols_x(y.tz, xn, pre, 0U, tp.gv, z, tp.gv, n);
        }
        linear(y.beta, xn, tp.bfull, n, stream, wide, iu4);
        linear(y.alpha, xn, tp.afull, n, stream, wide, iu4);
        loop_lora_inputs(ad, true, fold, xn, {operands.qkv, tp.bfull, tp.afull}, n);
        STRIX_HIP_LAUNCH(Rdna3Layout, tp_select2_kernel<<<1, 256, 0, stream>>>(tp.bfull, tp.afull, tp.sel_vh, GH, tp.gh, n, operands.beta, operands.gate));
        auto g = gdn_step(y, n);
        g.qkv = operands.qkv; g.beta = operands.beta; g.gate = operands.gate; g.core = slot;
        tp_dims(y, g);
        if (defer) bind_gdn_row_span(g, gi);
        hip_gdn_decode_step_dims(g, stream);
        const bool xh = tp_join_x(tp.core, n, core, ad && ad->find(S::gdn_out), tp_join_bytes(tp.hid, n));
        tp_cols_x(y.out, core, xh, tp.oc0, tp.ocn, slot, tp.ocn, n);
        if (ad) loop_lora(ad, S::gdn_out, fold, core, slot, n);
    } else {
        if (pre && tp_group_projections() && tp.nq && tp.nkv && y.q.inputs == H && y.k.inputs == H && y.v.inputs == H &&
            y.q.fmt == kIu4Fmt && y.k.fmt == kIu4Fmt && y.v.fmt == kIu4Fmt) {
            const strix::decode::ColumnShare kv{D * tp.kv0, D * tp.nkv};
            core::dense_iu4::run_column_group({{{y.q.data, y.q.outputs, q_in}, {2U * D * tp.hq0, 2U * D * tp.nq}},
                                               {{y.k.data, y.k.outputs, kk}, kv},
                                               {{y.v.data, y.v.outputs, vv}, kv}}, H, iu4.xh, n, stream);
        } else {
            tp_cols_x(y.q, xn, pre, 2U * D * tp.hq0, 2U * D * tp.nq, q_in, 2U * D * tp.nq, n);
            tp_cols_x(y.k, xn, pre, D * tp.kv0, D * tp.nkv, kk, D * tp.nkv, n);
            tp_cols_x(y.v, xn, pre, D * tp.kv0, D * tp.nkv, vv, D * tp.nkv, n);
        }
        loop_lora_inputs(ad, false, fold, xn, {q_in, kk, vv}, n);
        attn_core::dense_decode::Params p{n, tp.nq, tp.nkv, 2U * D, cfg.rotary_dim, pos, cfg.rms_eps,
                                          1.0F / std::sqrt(float(D)), cfg.rope_theta, true};
        attn_core::dense_decode::launch<256>(p, q_in, kk, vv, reinterpret_cast<const float*>(y.qnorm.data),
                                             reinterpret_cast<const float*>(y.knorm.data), qn, y.k_cache, y.v_cache, slot, stream);
        const bool xh = tp_join_x(tp.ctx, n, ctx, ad && ad->find(S::attn_o), tp_join_bytes(tp.hid, n));
        tp_cols_x(y.o, ctx, xh, tp.oc0, tp.ocn, slot, tp.ocn, n);
        if (ad) loop_lora(ad, S::attn_o, fold, ctx, slot, n);
    }
    tp_join(tp.hid, n, proj, tp_join_bytes(tp.mlp, n, !(ad && ad->find(S::mlp_down))));
    if (fuse) {
        rmsnorm_fused(x, proj, y.post_norm, H, cfg.rms_eps, xn, n, xh_pre, stream);
    } else {
        STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<nb, 256, 0, stream>>>(n * H, core::pointwise::Add{x, proj, x}));
        rmsnorm(x, y.post_norm, H, cfg.rms_eps, xn, n, stream);
    }
    tp_gate_up(y.gate, y.up, xn, slot, n, pre, ad, fold);
    const bool xh = tp_join_x(tp.mlp, n, gu, ad && ad->find(S::mlp_down), tp_join_bytes(tp.hid, n));
    tp_cols_x(y.down, gu, xh, tp.oc0, tp.ocn, slot, tp.ocn, n);
    if (ad) loop_lora(ad, S::mlp_down, fold, gu, slot, n);
    tp_join(tp.hid, n, proj);
    if (carry_out) window.carry = proj;  // added by the next layer's input norm
    else STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<nb, 256, 0, stream>>>(n * H, core::pointwise::Add{x, proj, x}));
}

HipRowsOut HipEngine::Impl::trunk_hidden(unsigned n) {
    HipRowsOut out;
    if (mtp.ok) {  // trunk hidden of every row for the MTP chain (replicated: x is the one-rank x)
        rmsnorm(x, onorm, H, cfg.rms_eps, mtp.hpost, n, stream);
        out.hidden_post = mtp.hpost;
        out.hidden_pre = x;
    }
    return out;
}

const float* HipEngine::Impl::head_input(const HipRowsOut& out, unsigned first, unsigned rows) {
    // A looped predictor already requested the same normalized trunk rows.
    const auto offset = std::size_t(first) * H;
    if (lp.on && out.hidden_post) return out.hidden_post + offset;
    rmsnorm(x + offset, onorm, H, cfg.rms_eps, xn, rows, stream);
    return xn;
}

bool HipEngine::Impl::try_screen_head(const float* normalized, unsigned rows, int* out, unsigned* status) const {
    if (rot_screen && !tp.on && !tp.slots && !core::dense_iu4::reference_flag()) {
        if (qwen35::Qwen35RotHead::admits_rows(rows)) {
            namespace rot = core::screen_head_rot;
            hipError_t rc = hipErrorInvalidValue;
            switch (rows) {
            case 1U:
                rc = rot::launch_batch<1>(rot_screen->index, rot_screen->workspace, rot_screen->head,
                                          normalized, rot_screen->bad, rot_screen->part_val, rot_screen->part_id,
                                          rot_screen->sigma, stream);
                break;
            case 2U:
                rc = rot::launch_batch<2>(rot_screen->index, rot_screen->workspace, rot_screen->head,
                                          normalized, rot_screen->bad, rot_screen->part_val, rot_screen->part_id,
                                          rot_screen->sigma, stream);
                break;
            case 3U:
                rc = rot::launch_batch<3>(rot_screen->index, rot_screen->workspace, rot_screen->head,
                                          normalized, rot_screen->bad, rot_screen->part_val, rot_screen->part_id,
                                          rot_screen->sigma, stream);
                break;
            case 4U:
                rc = rot::launch_batch<4>(rot_screen->index, rot_screen->workspace, rot_screen->head,
                                          normalized, rot_screen->bad, rot_screen->part_val, rot_screen->part_id,
                                          rot_screen->sigma, stream);
                break;
            default:
                break;
            }
            if (rc != hipSuccess) return false;
            return rot::finalize_mapped(rows, rot_screen->part_val, rot_screen->part_id,
                                        rot_screen->bad, out, status, stream) == hipSuccess;
        }
        if (rows > qwen35::Qwen35RotHead::max_rows && !opt.quiet) {
            static bool logged_fallback = false;
            if (!logged_fallback) {
                logged_fallback = true;
                std::fprintf(stderr, "screened-head: rotated-sign-v1 fallback to full head for rows=%u (> %u)\n",
                             rows, qwen35::Qwen35RotHead::max_rows);
            }
        }
    }
    if (!screen || !screen->usable() || !screen_reply.dev || rows == 0U ||
        rows > screen->max_lanes() || rows > screen_reply.capacity)
        return false;
    const hipError_t rc = rows == 1U
        ? screen->enqueue(normalized, screen_reply.dev, stream)
        : screen->enqueue_lanes(normalized, rows, H, screen_reply.dev, stream, true);
    if (rc != hipSuccess) return false;
    STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<1, 64, 0, stream>>>(
        rows, UnpackScreenReply{screen_reply.dev, out, status}));
    return true;
}

void HipEngine::Impl::materialize_head(DeferredHead& d) {
    if (!d.rows) return;
    if (opt.wide_exact) {
        linear(head, d.input, d.output, d.rows, stream, wide, iu4);
    } else {
        for (unsigned r = 0; r < d.rows; r += kMaxRows)
            linear(head, d.input + std::size_t(r) * H, d.output + std::size_t(r) * V, std::min(kMaxRows, d.rows - r), stream, wide, iu4);
    }
    d = {};
}

void HipEngine::Impl::materialize_logits(const float* ptr) {
    if (deferred_trunk_head.contains(ptr, V)) materialize_head(deferred_trunk_head);
    else if (deferred_mtp_head.contains(ptr, V)) materialize_head(deferred_mtp_head);
}

HipRowsOut HipEngine::Impl::tp_head(unsigned n, LogitRows want) {
    deferred_trunk_head = {};
    float* slot = tp_slot();
    auto out = trunk_hidden(n);
    if (want != LogitRows::none) {
        const unsigned first = want == LogitRows::last ? n - 1U : 0U, m = want == LogitRows::last ? 1U : n;
        const auto* normalized = head_input(out, first, m);
        if (!tp.head_split) {
            if (!tp.full_logits && try_screen_head(normalized, m, d_arg, pick.dev)) {
                deferred_trunk_head = {normalized, logits, m};
            } else {
                linear(head, normalized, logits, m, stream, wide, iu4);
                STRIX_HIP_LAUNCH(Rdna3Layout, argmax::mapped_status_kernel<<<m, 1024, 0, stream>>>(logits, V, d_arg, pick.dev));
            }
            out.logits = logits;
        } else {
            tp_cols(head, normalized, tp.hd0, tp.hdn, slot, tp.hdn, m);
            if (tp.full_logits) {
                tp_join(tp.head, m, logits, 0U, false);  // keep vocabulary logits exact FP32
                STRIX_HIP_LAUNCH(Rdna3Layout, argmax::mapped_status_kernel<<<m, 1024, 0, stream>>>(logits, V, d_arg, pick.dev));
                out.logits = logits;
            } else {
                float* mine = tp.picks + std::size_t(tp.rank) * tp.pick_floats;
                STRIX_HIP_LAUNCH(Rdna3Layout, tp_pick_kernel<<<m, 1024, 0, stream>>>(slot, tp.hdn, tp.hdn, int(tp.hd0), mine));
                tp_gather(tp.picks, tp.pick_floats, std::size_t(m) * 8U);
                STRIX_HIP_LAUNCH(Rdna3Layout, tp_pick_join_kernel<<<1, 32, 0, stream>>>(tp.picks, tp.ranks, tp.pick_floats, m, d_arg));
            }
        }
        out.top = reinterpret_cast<const std::uint32_t*>(d_arg);
    }
    return out;
}

// Layers [first, last) of one window (run == run_range(0, layers)). first > 0: the input rows are already in x
// (import_hidden / a stream-ordered copy). Head only at the last layer; the window commits when `last` is the owned end.
// Gate null control (STRIX_DENSE_NULL): one FP16 ulp up on one residual element (eager windows only: host round trip).
void HipEngine::Impl::null_flip(float* at) {
    std::uint32_t bits = 0;
    HK(hipMemcpyAsync(&bits, at, 4, hipMemcpyDeviceToHost, stream));
    HK(hipStreamSynchronize(stream));
    bits = core::fp16_ulp_up_bits(bits);
    HK(hipMemcpyAsync(at, &bits, 4, hipMemcpyHostToDevice, stream));
    HK(hipStreamSynchronize(stream));
}

void HipEngine::Impl::configure_slots(unsigned count) {
    core::require_single_pass_state(lp.on, "configure_slots");
    const bool split = own_begin != 0U || own_end != cfg.layers;
    if (count == 0 || count > opt.packed_rows || count > HipEngine::max_packed_slots() ||
        !slots.empty() || tp.on || !slot_precision_allowed(opt, split)
        || dense_null_site(cfg.layers, H) || (split && (!opt.packed_paged_kv || opt.decode_kv != DecodeKv::exact)))
        throw std::invalid_argument("packed slots require exact windows or linear FAST 512 with exact 16-row decode; split stages require paged exact KV");
    if (opt.packed_paged_kv) slot_kv.set_capacity(std::size_t(count) * count_kv_blocks(opt.max_positions));
    book.configure(count, opt.max_positions, opt.packed_rows);
    slots.resize(count);
    if (mtp.ok) {  // each slot's MTP cache is allocated at its first reset_slot
        mtp_home_k = mtp.blk.k_cache;
        mtp_home_v = mtp.blk.v_cache;
        alloc0(&round_feed, HipEngine::kMtpRoundFeed * 4U);
        HK(hipHostMalloc(reinterpret_cast<void**>(&round_host), HipEngine::kMtpRoundFeed * 4U, hipHostMallocDefault));
        alloc0(&mtp_hin, std::size_t(kMaxRows) * H * 4U);
    }
}

void HipEngine::Impl::trim_slot(Slot& slot, unsigned length) noexcept {
    const auto count = count_kv_blocks(length);
    while (slot.blocks.size() > count) {
        slot_kv.release(slot.blocks.back());
        slot.blocks.pop_back();
        slot.block_ptrs.pop_back();
    }
}

void HipEngine::Impl::extend_slot(Slot& slot, unsigned length) {
    if (kv_pos_bytes == 0U) return;
    const auto count = count_kv_blocks(length);
    const auto before = slot.blocks.size();
    while (slot.blocks.size() < count) {
        const auto block = slot_kv.acquire([&] {
            std::byte* memory = nullptr;
            HK(hipMalloc(&memory, kKvBlockRows * kv_pos_bytes));
            return SlotStorage(memory);
        });
        slot.blocks.push_back(block);
        slot.block_ptrs.push_back(reinterpret_cast<std::uint16_t*>(slot_kv[block].get()));
    }
    if (count > before)
        HK(hipMemcpyAsync(slot.kv_table + before, slot.block_ptrs.data() + before,
                         (count - before) * sizeof(std::uint16_t*), hipMemcpyHostToDevice, stream));
}

const float* HipEngine::Impl::prepare_mrope(const attn_core::dense_decode::Params& p, const SlotImage& img) {
    const unsigned half = p.rot_dim / 2U;
    const std::size_t need = std::size_t(p.rows) * half * 2U;
    if (need > mrope_floats) {
        if (mrope_buf) { HK(hipStreamSynchronize(stream)); HK(hipFree(mrope_buf)); mrope_buf = nullptr; mrope_floats = 0; }
        HK(hipMalloc(&mrope_buf, need * sizeof(float)));
        mrope_floats = need;
    }
    attn_core::dense_decode::MropeAxisTable map{};
    for (unsigned j = 0; j < 32U; ++j) map.axis[j] = img.axis[j];
    const unsigned blocks = (p.rows * half + 255U) / 256U;
    STRIX_HIP_LAUNCH(Rdna3Layout, attn_core::dense_decode::mrope_table_kernel<<<blocks, 256, 0, stream>>>(p, img.positions, img.pos_extent, map, mrope_buf));
    return mrope_buf;
}

void HipEngine::Impl::clear_slot_image(unsigned index) {
    auto& slot = slots.at(index);
    if (!slot.image) return;
    HK(hipStreamSynchronize(stream));
    slot.image.reset();
}

void HipEngine::Impl::bind_slot_image(unsigned index, const vision::ImagePromptPlan& plan,
                                      const std::array<std::uint8_t, 32>& axis) {
    auto& slot = slots.at(index);
    clear_slot_image(index);
    if (plan.empty()) return;
    if (plan.width != H || plan.token >= cfg.vocab)
        throw std::invalid_argument("bind_slot_image: image plan width or token disagrees with model");
    if (cfg.rotary_dim != 64U)
        throw std::invalid_argument("bind_slot_image: M-RoPE binding expects rotary_dim 64");
    for (unsigned j = 0; j < 32U; ++j)
        if (axis[j] > 2U) throw std::invalid_argument("bind_slot_image: rotary axis out of range");
    const std::uint64_t until = plan.override_until(1U);
    if (until > opt.max_positions)
        throw std::invalid_argument("bind_slot_image: image prompt exceeds slot context");
    if (plan.positions.size() < until)
        throw std::invalid_argument("bind_slot_image: image plan lacks KV-aligned positions");
    const std::size_t total_rows = plan.rows.size() / plan.width;
    if (total_rows == 0U || plan.rows.size() != total_rows * plan.width)
        throw std::invalid_argument("bind_slot_image: invalid image row buffer");
    for (const auto& s : plan.spans)
        if (s.first + s.count > until || s.row + s.count > total_rows)
            throw std::invalid_argument("bind_slot_image: image span out of bounds");
    for (std::uint64_t p = 0; p < until; ++p)
        for (const auto v : plan.positions[static_cast<std::size_t>(p)])
            if (v < 0 || v > (std::int64_t{1} << 24))
                throw std::invalid_argument("bind_slot_image: M-RoPE position out of range");
    auto img = std::make_shared<SlotImage>();
    img->override_until = until;
    img->token = plan.token;
    img->pos_extent = static_cast<std::uint32_t>(until);
    img->axis = axis;
    img->spans.reserve(plan.spans.size());
    for (const auto& s : plan.spans) img->spans.push_back({s.first, s.count, s.row});
    const std::size_t row_bytes = plan.rows.size() * sizeof(std::uint16_t);
    const std::size_t pos_bytes = std::size_t(img->pos_extent) * 3U * sizeof(std::int64_t);
    HK(hipMalloc(&img->rows, row_bytes));
    HK(hipMalloc(&img->positions, pos_bytes));
    HK(hipMemcpyAsync(img->rows, plan.rows.data(), row_bytes, hipMemcpyHostToDevice, stream));
    HK(hipMemcpyAsync(img->positions, plan.positions.data(), pos_bytes, hipMemcpyHostToDevice, stream));
    HK(hipStreamSynchronize(stream));
    slot.image = std::move(img);
}

void HipEngine::Impl::release_slot(unsigned index) {
    auto& slot = slots.at(index);
    if (slot.image) {
        HK(hipStreamSynchronize(stream));
        slot.image.reset();
    }
    trim_slot(slot, 0);
    book.set_committed(index, 0);
}

// A staged group back to its committed state: conv history from the backup, KV pages past the length released.
// A deferred window never wrote the committed history, so it has nothing to restore.
void HipEngine::Impl::restore_staged(const SlotGroup& work) {
    auto& slot = slots[work.slot];
    if (n_gdn != 0U && !packed_deferred)
        HK(hipMemcpyAsync(slot.conv, slot.conv_backup, cb * n_gdn, hipMemcpyDeviceToDevice, stream));
    trim_slot(slot, book.committed(work.slot));
}

void HipEngine::Impl::reset_slot(unsigned index) {
    auto& slot = slots.at(index);
    clear_staged();
    score_rows = 0;
    release_slot(index);
    // The packed slot keeps its lazy allocation with KV. Reuse the recurrent piece extents of the lone lane.
    const auto& layout = lone_state.layout();
    const std::size_t matrix_bytes = layout.slot_bytes(session::RecurrentPiece::matrix);
    const std::size_t conv_bytes = layout.slot_bytes(session::RecurrentPiece::conv);
    if (!slot.storage) {
        std::byte* storage = nullptr;
        const auto max_blocks = opt.packed_paged_kv ? count_kv_blocks(opt.max_positions) : 0U;
        slot.blocks.reserve(max_blocks);
        slot.block_ptrs.reserve(max_blocks);
        const auto kv_bytes = opt.packed_paged_kv ? max_blocks * sizeof(std::uint16_t*)
            : std::size_t(opt.max_positions) * kv_pos_bytes;
        const std::size_t state_bytes = 2U * (matrix_bytes + conv_bytes);
        HK(hipMalloc(&storage, state_bytes + kv_bytes));
        slot.storage.reset(storage);
        slot.matrix = reinterpret_cast<float*>(storage);
        slot.spare = reinterpret_cast<float*>(storage + matrix_bytes);
        slot.conv = reinterpret_cast<std::uint16_t*>(storage + 2U * matrix_bytes);
        slot.conv_backup = slot.conv + conv_bytes / sizeof(std::uint16_t);
        if (opt.packed_paged_kv) slot.kv_table = reinterpret_cast<std::uint16_t**>(storage + state_bytes);
        else slot.linear_kv = reinterpret_cast<std::uint16_t*>(storage + state_bytes);
    }
    if (mtp.ok && !slot.mtp_kv) {  // written from position 0 by the slot's MTP chain before any read
        std::byte* memory = nullptr;
        HK(hipMalloc(&memory, 2U * std::size_t(opt.max_positions) * KW * 2U));
        slot.mtp_kv.reset(memory);
    }
    if (matrix_bytes != 0U) HK(hipMemsetAsync(slot.matrix, 0, matrix_bytes, stream));
    if (conv_bytes != 0U) HK(hipMemsetAsync(slot.conv, 0, conv_bytes, stream));
}

void HipEngine::Impl::gdn_slots(const Layer& y, std::size_t gi, GdnProjections operands, std::span<const SlotGroup> packed,
                                unsigned eager) {
    static const bool grouped = strix::envcfg::flag("STRIX_QWEN_PACKED_GDN_GROUPED", true);
    // The grouped step has no staged-convolution views (hip_gdn_decode_step_slots), so a deferred window runs per slot.
    if (grouped && !packed_deferred && packed.size() > 1U && packed.size() <= kHipGdnSlotGroups) {
        static_assert(kMaxRows <= kHipGdnSlotGroups);
        HipGdnSlotGroups groups{};
        groups.count = static_cast<unsigned>(packed.size());
        unsigned rows = 0;
        for (unsigned i = 0; i < groups.count; ++i) {
            const auto& item = packed[i];
            const auto& slot = slots[item.slot];
            groups.group[i] = {
                item.row0, item.rows,
                slot.conv + gi * cb / sizeof(std::uint16_t),
                slot.matrix + gi * sb / sizeof(float),
                i >= eager ? slot.spare + gi * sb / sizeof(float) : nullptr,
            };
            rows += item.rows;
        }
        auto g = gdn_step(y, rows);
        g.qkv = operands.qkv; g.beta = operands.beta; g.gate = operands.gate;
        hip_gdn_decode_step_slots(g, groups, stream);
        return;
    }
    for (std::size_t i = 0; i < packed.size(); ++i) {
        const auto& item = packed[i];
        const auto& slot = slots[item.slot];
        const std::size_t row = item.row0;
        auto g = gdn_step(y, item.rows);
        g.qkv = operands.qkv + row * GC;
        g.beta = operands.beta + row * GH;
        g.gate = operands.gate + row * GH;
        g.z += row * GV;
        g.core += row * GV;
        g.matrix = slot.matrix + gi * sb / sizeof(float);
        g.conv_state = slot.conv + gi * cb / sizeof(std::uint16_t);
        if (i >= eager) {
            g.matrix_out = slot.spare + gi * sb / sizeof(float);
            if (packed_deferred) {  // the window's history goes to the backup bank; its coded samples to the round bank
                g.conv_out = slot.conv_backup + gi * conv_stride();
                if (item.rows > 1U) g.conv_tape = conv_samples + gi * qkv_round_stride() + row * GC;
            }
        }
        hip_gdn_decode_step_dims(g, stream);
    }
}

bool HipEngine::Impl::attention_slots_one(const Layer& y, unsigned layer, std::span<const SlotGroup> packed) {
    namespace dd = attn_core::dense_decode;
    unsigned shift = 0;
    unsigned rows = 0;
    for (const auto& item : packed) rows += item.rows;
    if (packed.size() < 2U || packed.size() > session::kRowMapRows || rows > session::kRowMapRows ||
        !slot_shift(static_cast<unsigned>(packed.size()), shift))
        return false;
    session::RowSlotMap map;
    try {
        map = session::make_row_slot_map(packed.data(), packed.size(), unsigned(slots.size()), opt.max_positions);
    } catch (const std::invalid_argument&) {
        return false;
    }
    const dd::SlotKeys keys = dd::slot_keys(map, shift);
    const auto kv_rows = opt.packed_paged_kv ? kKvBlockRows : opt.max_positions;
    const std::size_t kv_stride = std::size_t(kv_rows) * KW, plane = 2U * layer * kv_stride;
    const dd::Params p{rows, cfg.heads, cfg.kv_heads, 2U * D, cfg.rotary_dim, 0U, cfg.rms_eps,
                       1.0F / std::sqrt(float(D)), cfg.rope_theta, true};
    const auto* qg = reinterpret_cast<const float*>(y.qnorm.data);
    const auto* kg = reinterpret_cast<const float*>(y.knorm.data);
    if (opt.packed_paged_kv) {
        dd::SlotPagedCache<std::uint16_t, kKvBlockRows> k{}, v{};
        k.plane = plane; v.plane = plane + kv_stride;
        k.shift = v.shift = shift;
        for (std::size_t g = 0; g < packed.size(); ++g) k.blocks[g] = v.blocks[g] = slots[packed[g].slot].kv_table;
        dd::launch_slots<256>(p, keys, q_in, kk, vv, qg, kg, qn, k, v, ctx, stream);
    } else {
        dd::SlotLinearCache<std::uint16_t> k{}, v{};
        k.shift = v.shift = shift;
        for (std::size_t g = 0; g < packed.size(); ++g) {
            k.base[g] = slots[packed[g].slot].linear_kv + plane;
            v.base[g] = k.base[g] + kv_stride;
        }
        dd::launch_slots<256>(p, keys, q_in, kk, vv, qg, kg, qn, k, v, ctx, stream);
    }
    return true;
}

namespace {
// The core route's buffers and the step's live requests (the split planner's fill input).
template <class Engine>
decode_attn_core::Resources core_resources(const Engine& m, unsigned live_requests) {
    attn::HipDecodeWmma fill{};
    fill.split_fill_cus = m.core_fill_cus;
    fill.live_requests = live_requests;
    return {m.core_zero, m.core_fail, {m.core_ws, m.core_ws_floats}, fill};
}
}  // namespace

void HipEngine::Impl::attend_core_linear(unsigned rows, unsigned pos0, const float* q_rows, const float* q_scratch,
                                         float* out, const std::uint16_t* k, const std::uint16_t* v, unsigned slots_cap,
                                         unsigned live_requests) {
    const decode_attn_core::Window w{q_scratch, q_rows, out, rows, cfg.heads, cfg.kv_heads, pos0};
    HK(decode_attn_core::attend_linear(core_on(), w, k, v, slots_cap, core_resources(*this, live_requests), stream));
}

// Packed slot groups on the shared prepared BF16 core: the group's prep (the same dense_decode prep kernel as the
// incumbent launch, over the group's linear plane or page table), then the core over that cache and the shared gate.
void HipEngine::Impl::attention_slots_core(const Layer& y, unsigned layer, std::span<const SlotGroup> packed) {
    const auto kv_rows = opt.packed_paged_kv ? kKvBlockRows : opt.max_positions;
    const auto planes = decode_attn_core::slot_planes(layer, kv_rows, KW);
    const auto* qg = reinterpret_cast<const float*>(y.qnorm.data);
    const auto* kg = reinterpret_cast<const float*>(y.knorm.data);
    for (const auto& item : packed) {
        const auto& slot = slots[item.slot];
        const std::size_t row = item.row0;
        const attn_core::dense_decode::Params p{item.rows, cfg.heads, cfg.kv_heads, 2U * D, cfg.rotary_dim,
                                               item.pos0, cfg.rms_eps, 1.0F / std::sqrt(float(D)),
                                               cfg.rope_theta, true};
        const float* q_rows = q_in + row * 2U * QW;
        float* q_scratch = qn + row * QW;
        float* out = ctx + row * QW;
        if (opt.packed_paged_kv) {
            using Cache = attn_core::dense_decode::PagedCache<std::uint16_t, kKvBlockRows>;
            attn_core::dense_decode::prep<256>(p, q_rows, kk + row * KW, vv + row * KW, qg, kg, q_scratch,
                                               Cache{slot.kv_table, planes.key}, Cache{slot.kv_table, planes.value}, stream);
            const decode_attn_core::Window w{q_scratch, q_rows, out, item.rows, cfg.heads, cfg.kv_heads, item.pos0};
            HK(decode_attn_core::attend_paged<kKvBlockRows>(core_on(), w, slot.kv_table, planes.key, planes.value,
                                                           opt.max_positions, core_resources(*this, unsigned(packed.size())),
                                                           stream));
        } else {
            std::uint16_t* k = slot.linear_kv + planes.key;
            std::uint16_t* v = slot.linear_kv + planes.value;
            attn_core::dense_decode::prep<256>(p, q_rows, kk + row * KW, vv + row * KW, qg, kg, q_scratch, k, v, stream);
            attend_core_linear(item.rows, item.pos0, q_rows, q_scratch, out, k, v, opt.max_positions,
                               unsigned(packed.size()));
        }
    }
}

void HipEngine::Impl::attention_slots(const Layer& y, unsigned layer, std::span<const SlotGroup> packed) {
    if (active_image != nullptr) {
        const auto kv_rows = opt.packed_paged_kv ? kKvBlockRows : opt.max_positions;
        const std::size_t kv_stride = std::size_t(kv_rows) * KW;
        for (const auto& item : packed) {
            const auto& slot = slots[item.slot];
            const std::size_t plane = 2U * layer * kv_stride;
            const std::size_t row = item.row0;
            const attn_core::dense_decode::Params p{item.rows, cfg.heads, cfg.kv_heads, 2U * D, cfg.rotary_dim,
                                                   item.pos0, cfg.rms_eps, 1.0F / std::sqrt(float(D)),
                                                   cfg.rope_theta, true};
            const float* rope = prepare_mrope(p, *active_image);
            const auto* qg = reinterpret_cast<const float*>(y.qnorm.data);
            const auto* kg = reinterpret_cast<const float*>(y.knorm.data);
            const dim3 pg(p.rows, p.heads + 2U * p.kv_heads);
            if (opt.packed_paged_kv) {
                using Cache = attn_core::dense_decode::PagedCache<std::uint16_t, kKvBlockRows>;
                Cache kc{slot.kv_table, plane}, vc{slot.kv_table, plane + kv_stride};
                STRIX_HIP_LAUNCH(Rdna3Layout, (attn_core::dense_decode::prep_kernel<256, true><<<pg, 256, 0, stream>>>(
                    p, q_in + row * 2U * QW, kk + row * KW, vv + row * KW, qg, kg, qn + row * QW, kc, vc, rope)));
                attn_core::dense_decode::attend<256>(p, qn + row * QW, q_in + row * 2U * QW, kc, vc, ctx + row * QW, stream);
            } else {
                std::uint16_t* kc = slot.linear_kv + plane;
                std::uint16_t* vc = kc + kv_stride;
                STRIX_HIP_LAUNCH(Rdna3Layout, (attn_core::dense_decode::prep_kernel<256, true><<<pg, 256, 0, stream>>>(
                    p, q_in + row * 2U * QW, kk + row * KW, vv + row * KW, qg, kg, qn + row * QW, kc, vc, rope)));
                attn_core::dense_decode::attend<256, const std::uint16_t*>(p, qn + row * QW, q_in + row * 2U * QW, kc, vc, ctx + row * QW, stream);
            }
        }
        return;
    }
    bool core_groups = core_on() != 0U;
    for (const auto& item : packed)
        core_groups = core_groups && decode_attn_core::slot_group(core_on(), item.rows) == decode_attn_core::Attend::core;
    if (core_groups) return attention_slots_core(y, layer, packed);
    if (attn_one_launch() && attention_slots_one(y, layer, packed)) return;
    const auto kv_rows = opt.packed_paged_kv ? kKvBlockRows : opt.max_positions;
    const std::size_t kv_stride = std::size_t(kv_rows) * KW;
    for (const auto& item : packed) {
        const auto& slot = slots[item.slot];
        const std::size_t plane = 2U * layer * kv_stride;
        const std::size_t row = item.row0;
        const attn_core::dense_decode::Params p{item.rows, cfg.heads, cfg.kv_heads, 2U * D, cfg.rotary_dim,
                                               item.pos0, cfg.rms_eps, 1.0F / std::sqrt(float(D)),
                                               cfg.rope_theta, true};
        const auto launch = [&](auto k_cache, auto v_cache) {
            attn_core::dense_decode::launch<256>(p, q_in + row * 2U * QW, kk + row * KW, vv + row * KW,
                reinterpret_cast<const float*>(y.qnorm.data), reinterpret_cast<const float*>(y.knorm.data),
                qn + row * QW, k_cache, v_cache, ctx + row * QW, stream);
        };
        if (opt.packed_paged_kv) {
            using Cache = attn_core::dense_decode::PagedCache<std::uint16_t, kKvBlockRows>;
            launch(Cache{slot.kv_table, plane}, Cache{slot.kv_table, plane + kv_stride});
        } else {
            launch(slot.linear_kv + plane, slot.linear_kv + plane + kv_stride);
        }
    }
}

// y += B (A x) of one adapter site (no-op when the layer has none); slot = pass - 1 (core) or 0 (coda).
void HipEngine::Impl::loop_lora(const LoopLayer* ad, core::AdapterSite s, unsigned slot, const float* in, float* out, unsigned n) {
    const LoopLora* q = ad ? ad->find(s) : nullptr;
    if (!q) return;
    const auto& folds = tp.on ? q->tp_b : q->b;
    const Tensor& b = folds[std::min<std::size_t>(slot, folds.size() - 1U)];
    linear(q->a, in, lp.t, n, stream, wide, iu4);
    linear_add(b, lp.t, out, n, stream);
}

// Multi-row B inputs are packed into the dead mixer delta, one member at a time.
bool HipEngine::Impl::loop_lora_grouped(const LoopLayer* ad, unsigned n) const {
    return ad != nullptr && (n == 1U || ad->group.rows <= H) &&
           core::lora_input_group_runs(ad->group, n, lp.t_floats, loop_lora_group(n));
}

// The LoRA terms of the sites that read the layer's input norm `in` (strix/core/loop_lora_group.hpp); outs[p] is the
// output of site lora_input_sites()[p]. Grouped: ONE launch of the stacked A into lp.t, then each B on its slice of
// that row. Otherwise the sites one after another, as loop_lora. The same operands per output, the same bits.
void HipEngine::Impl::loop_lora_inputs(const LoopLayer* ad, bool gdn, unsigned slot, const float* in,
                                       const std::array<float*, core::kLoraInputSites>& outs, unsigned n) {
    if (!ad) return;
    if (!loop_lora_grouped(ad, n)) {
        const auto& sites = core::lora_input_sites(gdn);
        for (unsigned i = 0; i < core::kLoraInputSites; ++i) loop_lora(ad, sites[i], slot, in, outs[i], n);
        return;
    }
    linear(ad->a_in, in, lp.t, n, stream, wide, iu4);
    for (unsigned i = 0; i < ad->group.count; ++i) {
        const auto& member = ad->group.members[i];
        const LoopLora* q = ad->find(member.site);
        const auto& folds = tp.on ? q->tp_b : q->b;
        const Tensor& b = folds[std::min<std::size_t>(slot, folds.size() - 1U)];
        const float* input = lp.t + member.first;
        if (n > 1U) {
            const auto pitch = sizeof(float) * member.rank;
            HK(hipMemcpy2DAsync(lp.delta, pitch, input, sizeof(float) * ad->group.rows,
                                pitch, n, hipMemcpyDeviceToDevice, stream));
            input = lp.delta;
        }
        linear_add(b, input, outs[member.position], n, stream);
    }
}

void HipEngine::Impl::loop_add(float* acc, const float* rhs, std::size_t count) {
    const auto blocks = unsigned(std::min<std::size_t>((count + 255U) / 256U, 4096U));
    STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<true><<<blocks, 256, 0, stream>>>(count, core::pointwise::Add{acc, rhs, acc}));
}

void HipEngine::Impl::finish_kv(Layer& y, unsigned n, unsigned pos, float scale, bool split) {
    // The shadow follows every cache write of the window, prefill and decode alike (one writer).
    if (y.k8 != nullptr && !tp.on) {
        namespace acs = attn_core::cache_shadow;
        using strix::attn::cache_shadow::Form;
        const unsigned from = win_kv8_from, rows = pos + n - win_kv8_from;
        auto* k4 = reinterpret_cast<std::uint8_t*>(y.k8);
        auto* v4 = reinterpret_cast<std::uint8_t*>(y.v8);
        if (opt.decode_kv == DecodeKv::kv4)
            acs::mirror_q4_bf16<Form::i4, 256>(y.k_cache, y.v_cache, from, rows, KW, k4, v4, y.k8_scale,
                                               y.v8_scale, kv8_fail, stream);
        else if (opt.decode_kv == DecodeKv::k8v4)
            acs::mirror_q4_bf16<Form::k8v4, 256>(y.k_cache, y.v_cache, from, rows, KW, k4, v4, y.k8_scale,
                                                  y.v8_scale, kv8_fail, stream);
        else if (opt.decode_kv == DecodeKv::fp4)
            acs::mirror_q4_bf16<Form::fp4, 256>(y.k_cache, y.v_cache, from, rows, KW, k4, v4, y.k8_scale,
                                                y.v8_scale, kv8_fail, stream);
        else if (opt.decode_kv == DecodeKv::fp4_rne)
            acs::mirror_q4_bf16<Form::fp4_rne, 256>(y.k_cache, y.v_cache, from, rows, KW, k4, v4, y.k8_scale,
                                                y.v8_scale, kv8_fail, stream);
        else
            acs::mirror_i8g16_bf16(y.k_cache, y.v_cache, from, rows, KW, y.k8, y.v8, y.k8_scale, y.v8_scale,
                                   kv8_fail, stream);
    }
    if (split) {
        namespace sd = attn_core::split_decode;
        sd::Kv kv;
        kv.k = y.k_cache;
        kv.v = y.v_cache;
        const auto read = decode_read(opt.decode_kv);
        kv.shadow = {y.k8, y.v8, y.k8_scale, y.v8_scale, pos + n, KW, std::uint32_t(sd::shadow_form(read))};
        sd::Args a{n, cfg.heads, cfg.kv_heads, pos, scale, q_in + D, 2U * D};
        const auto window = kv_shadow_window();
        a.bf16_head = window.head;
        a.bf16_tail = opt.kv_bf16_tail.value_or(window.tail);
        sd::attend<256, 6, kSplitTile>(a, qn, kv, read, split_ws, ctx, stream);
    }
}

// A visit has its own recurrent state and folded adapter slot. Only its position-independent FFN can replay.
void HipEngine::Impl::loop_layer(core::LayerVisit visit, unsigned n, unsigned pos, const LoopLayer* ad,
                                 LoopWindow& window, bool cache_only) {
    using S = core::AdapterSite;
    const unsigned l = visit.physical_layer, slot = visit.pass ? visit.pass - 1U : 0U;
    // Materialize x in the producing FFN before the anchor, every pass boundary (m_prev or loopcd),
    // every later-pass mixer and the head. Only an immediately following attention norm may consume carry.
    const auto& plan = lp.plan;
    const bool carry_out = window.fuse && visit.pass == 0U && l + 1U != plan.first &&
                           l + 1U != plan.end && l + 1U < plan.layers;
    const auto index = plan.trunk_first_slot(visit);
    auto& y = state_layer(index);
    const auto gi = gdn_index[index];
    if (tp.on) return tp_layer(y, gi, n, pos, window, carry_out, ad, slot);
    const bool pre = window.xh_pre != nullptr;
    rmsnorm_fused(x, window.carry, y.attn_norm, H, cfg.rms_eps, xn, n, window.xh_pre, stream);
    if (gi != ~0U) {
        const auto operands = gdn_projections(gi, window.defer);
        group_ready({{&y.qkv, operands.qkv}, {&y.z, z}}, xn, pre, n, stream, wide, iu4);
        if (loop_lora_grouped(ad, n)) {  // each output still takes its projection, then its LoRA term
            linear(y.beta, xn, operands.beta, n, stream, wide, iu4);
            linear(y.alpha, xn, operands.gate, n, stream, wide, iu4);
            loop_lora_inputs(ad, true, slot, xn, {operands.qkv, operands.beta, operands.gate}, n);
        } else {
            loop_lora(ad, S::gdn_qkv, slot, xn, operands.qkv, n);
            linear(y.beta, xn, operands.beta, n, stream, wide, iu4);
            loop_lora(ad, S::gdn_b, slot, xn, operands.beta, n);
            linear(y.alpha, xn, operands.gate, n, stream, wide, iu4);
            loop_lora(ad, S::gdn_a, slot, xn, operands.gate, n);
        }
        auto g = gdn_step(y, n);
        g.qkv = operands.qkv; g.beta = operands.beta; g.gate = operands.gate;
        if (window.defer) bind_gdn_row_span(g, gi);
        hip_gdn_decode_step_dims(g, stream);
        linear(y.out, core, proj, n, stream, wide, iu4);
        loop_lora(ad, S::gdn_out, slot, core, proj, n);
    } else {
        group_ready({{&y.q, q_in}, {&y.k, kk}, {&y.v, vv}}, xn, pre, n, stream, wide, iu4);
        loop_lora_inputs(ad, false, slot, xn, {q_in, kk, vv}, n);
        attn_core::dense_decode::Params p{n, cfg.heads, cfg.kv_heads, 2U * D, cfg.rotary_dim, pos, cfg.rms_eps,
                                          1.0F / std::sqrt(float(D)), cfg.rope_theta, true};
        const auto* qg = reinterpret_cast<const float*>(y.qnorm.data);
        const auto* kg = reinterpret_cast<const float*>(y.knorm.data);
        // Wide prompt windows populate all mirrors but exceed the decode scratch capacity.
        const bool split = !cache_only && n <= kMaxRows && split_on();
        if (cache_only)
            attn_core::dense_decode::launch_kv<256>(p, kk, vv, kg, y.k_cache, y.v_cache, stream);
        else if (split)
            attn_core::dense_decode::prep<256>(p, q_in, kk, vv, qg, kg, qn, y.k_cache, y.v_cache, stream);
        else
            attn_core::dense_decode::launch<256>(p, q_in, kk, vv, qg, kg, qn, y.k_cache, y.v_cache, ctx, stream);
        finish_kv(y, n, pos, p.scale, split);
        if (cache_only) return;
        linear(y.o, ctx, proj, n, stream, wide, iu4);
        loop_lora(ad, S::attn_o, slot, ctx, proj, n);
    }
    const auto residual = [&] {
        const unsigned nb = (n * H + 255U) / 256U;
        STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<nb, 256, 0, stream>>>(
            n * H, core::pointwise::Add{x, proj, x}));
    };
    const auto enqueue_ffn = [&] {
        if (window.fuse) {
            rmsnorm_fused(x, proj, y.post_norm, H, cfg.rms_eps, xn, n, window.xh_pre, stream);
        } else {
            residual();
            rmsnorm(x, y.post_norm, H, cfg.rms_eps, xn, n, stream);
        }
        if (ad && ad->mlp_lora()) {
            group_ready({{&y.gate, lp.g}, {&y.up, lp.u}}, xn, pre, n, stream, wide, iu4);
            loop_lora(ad, S::mlp_up, slot, xn, lp.u, n);
            const bool h16 = pre && y.down.fmt == kIu4Fmt;
            const auto swiglu = [&](auto store) {
                STRIX_HIP_LAUNCH(Rdna3Layout, ops::glu::swiglu_grid_kernel<<<1024, 256, 0, stream>>>(
                    lp.g, lp.u, gu, std::size_t(n) * I, store));
            };
            if (h16) swiglu(core::dense_iu4::prepared_store(iu4.xh));
            else swiglu(ops::glu::NoPreparedStore{});
            linear_ready(y.down, gu, h16, proj, n, stream, wide, iu4);
            loop_lora(ad, S::mlp_down, slot, gu, proj, n);
        } else if (pre) {
            mlp_ready(y.gate, y.up, y.down, xn, gu, proj, n, stream, wide, iu4);
        } else {
            mlp(y.gate, y.up, y.down, xn, gu, proj, n, stream, wide, iu4);
        }
        if (!carry_out) residual();
    };
    if (window.programs) ffn_graphs->run(window.programs, visit.logical_layer, stream, enqueue_ffn);
    else enqueue_ffn();
    // Replay skips the host lambda, so advance the carry here in both cases.
    window.carry = carry_out ? proj : nullptr;
}

// A committed or deferred window over the visits of the LoopPlan (strix/core/loop_plan.hpp LoopPlan::visit). Pass p >= 1 of the
// core range: entry from the stream m of the previous pass and the anchor a (stream after layer first-1), then
// before each core layer the mixer over rmsnorm(m), then the layer on its own state with the LoRA scale of the pass.
// After the last pass the extrapolation from m of the previous pass (thinking rows), then the coda and the head.
HipRowsOut HipEngine::Impl::run_looped(unsigned first, unsigned last, const std::uint32_t* tokens, unsigned n, LogitRows want, bool defer,
                      bool packed, bool last_kv_only) {
    deferred_trunk_head = {};
    if (packed || first != 0U || last != cfg.layers)
        throw std::invalid_argument("looped depth: one lane over the whole model only");
    static_assert(kMaxRows <= core::ThinkingRows::mask_rows);
    const auto limit = (defer || tp.on) ? kMaxRows : std::max(kMaxRows, opt.prefill_rows);
    if (!n || n > limit) throw std::invalid_argument("looped depth: rows outside the selected window");
    if (pending) { commit_gdn_row_span(0U); pending = 0; }
    core::require_capacity(committed, n, opt.max_positions);
    core::validate_token_ids(tokens, n, cfg.vocab);
    const unsigned pos = committed;
    if (defer) begin_gdn_row_span(n);
    // Every visit writes the same interval into its own bank. Clamp to the committed
    // frontier after partial speculative acceptance, including a complete rollback.
    win_vt_from = std::min(vt_valid, pos);
    vt_valid = win_vt_from;
    win_kv8_from = std::min(kv8_valid, pos);
    kv8_valid = decode_kv_shadow(opt.decode_kv) && !tp.on ? pos + n : win_kv8_from;
    std::uint64_t think_mask = 0;
    const std::uint8_t* think_rows = nullptr;
    bool inside_after;
    if (n <= core::ThinkingRows::mask_rows) {
        inside_after = lp.think.mark_mask(tokens, n, think_mask);
    } else {
        HK(hipStreamSynchronize(stream));  // finish the previous wide upload before reusing its pinned source
        inside_after = lp.think.mark(tokens, n, lp.think_host.get());
        HK(hipMemcpyAsync(lp.think_dev, lp.think_host.get(), n, hipMemcpyHostToDevice, stream));
        think_rows = lp.think_dev;
    }
    HK(hipMemcpyAsync(d_ids, tokens, n * 4U, hipMemcpyHostToDevice, stream));
    STRIX_HIP_LAUNCH(Rdna3Layout, core::embedding::embedding_rows_kernel<<<n, 256, 0, stream>>>(embd.data, embd.fmt, embd.row_bytes, H, d_ids, x));
    namespace lad = core::loop_adapter_device;
    const auto& P = lp.plan;
    const bool fuse = decode_fuse();
    const bool pre = fuse && n <= kMaxRows && iu4.xh && !core::dense_iu4::reference_flag();
    LoopWindow window{fuse, pre ? iu4.xh : nullptr, nullptr, nullptr, defer};
    // Per-visit FFN graph capture is intentionally omitted for looped depth: interleaved
    // gfx1151 ablation showed 112 per-visit hipGraphLaunch calls regressed +5.78 ms/tok warm.
    const std::size_t row_bytes = std::size_t(n) * H * 4U;
    for (unsigned v = 0; v < P.visits(); ++v) {
        const auto visit = P.visit(v);
        const unsigned l = visit.physical_layer, pass = visit.pass;
        const LoopLayer* ad = &lp.layers[l];
        if (P.is_core(l) && pass >= 1U) {
            if (l == P.first) {  // entry; m of the previous pass stays in m_prev for the mixers and the extrapolation
                HK(hipMemcpyAsync(lp.m_prev, x, row_bytes, hipMemcpyDeviceToDevice, stream));
                rmsnorm(lp.m_prev, lp.norm_s, H, core::kAdapterNormEps, lp.ns, n, stream);
                linear(lp.entry_as, lp.ns, lp.t, n, stream, wide, iu4);
                loop_add(lp.t, lp.ta, std::size_t(n) * lp.entry_as.outputs);
                linear(lp.entry_b, lp.t, lp.delta, n, stream, wide, iu4);
                STRIX_HIP_LAUNCH(Rdna3Layout, lad::entry_combine_rows<<<n, lad::kThreads, 0, stream>>>(
                                                  lad::EntryArgs{lp.anchor, lp.ns, lp.delta, lp.gate_state[pass - 1U],
                                                                 lp.gate_mix[pass - 1U], x, H}));
            }
            rmsnorm(lp.m_prev, ad->norm, H, core::kAdapterNormEps, lp.ns, n, stream);  // mixer: u = rmsnorm(m)
            linear(ad->mix_a, lp.ns, lp.t, n, stream, wide, iu4);
            linear(ad->mix_b, lp.t, lp.delta, n, stream, wide, iu4);
            const std::size_t count = std::size_t(n) * H;
            const auto blocks = unsigned(std::min<std::size_t>((count + 255U) / 256U, 4096U));
            STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<true><<<blocks, 256, 0, stream>>>(
                                              count, lad::MixerCombine{x, lp.delta, ad->gamma[pass - 1U], ad->kappa[pass - 1U], H}));
        } else if (P.is_core(l)) {
            ad = nullptr;  // pass 0 of the core range is stock
        }
        const bool cache_only = last_kv_only && v + 1U == P.visits() && l >= P.end;
        loop_layer(visit, n, pos, ad, window, cache_only);
        if (cache_only) {
            ++prefill_kv_windows;
            break;
        }
        if (l + 1U == P.first && pass == 0U) {  // anchor a and the anchor half of the entry projection (once per window)
            HK(hipMemcpyAsync(lp.anchor, x, row_bytes, hipMemcpyDeviceToDevice, stream));
            rmsnorm(lp.anchor, lp.norm_a, H, core::kAdapterNormEps, lp.na, n, stream);
            linear(lp.entry_aa, lp.na, lp.ta, n, stream, wide, iu4);
        }
        if (l + 1U == P.end && pass + 1U == P.passes)  // extrapolation from m of the previous pass (m_prev)
            STRIX_HIP_LAUNCH(Rdna3Layout, lad::loopcd_rows<<<n, lad::kThreads, 0, stream>>>(
                                              lad::LoopCdArgs{x, lp.m_prev, think_rows, lp.omega, H, think_mask}));
    }
    auto out = tp.on ? tp_head(n, want) : trunk_hidden(n);
    if (!tp.on && want != LogitRows::none) {  // the head of run_range (same final norm, 16-row slices, argmax of the last row)
        const unsigned f = want == LogitRows::last ? n - 1U : 0U, m = want == LogitRows::last ? 1U : n;
        float* lg = logits;
        const bool wide_diagnostic = m > kMaxRows;
        if (wide_diagnostic) {
            if (!wide_logits) alloc0(&wide_logits, std::size_t(V) * std::max(kMaxRows, opt.prefill_rows) * 4U);
            lg = wide_logits;
        }
        const auto* normalized = head_input(out, f, m);
        if (!wide_diagnostic && try_screen_head(normalized, m, d_arg, pick.dev)) {
            deferred_trunk_head = {normalized, lg, m};
        } else {
            if (!wide_diagnostic || opt.wide_exact) {
                linear(head, normalized, lg, m, stream, wide, iu4);
            } else {
                for (unsigned r = 0; r < m; r += kMaxRows)
                    linear(head, normalized + std::size_t(r) * H, lg + std::size_t(r) * V, std::min(kMaxRows, m - r), stream, wide, iu4);
            }
            if (wide_diagnostic)
                STRIX_HIP_LAUNCH(Rdna3Layout, argmax::mapped_status_kernel<<<1, 1024, 0, stream>>>(lg + std::size_t(m - 1U) * V, V, d_arg, pick.dev));
            else
                STRIX_HIP_LAUNCH(Rdna3Layout, argmax::mapped_status_kernel<<<m, 1024, 0, stream>>>(lg, V, d_arg, pick.dev));
        }
        out.logits = lg;
        out.top = reinterpret_cast<const std::uint32_t*>(d_arg);
    }
    HK(hipGetLastError());
    if (defer) {
        lp.pending_think_mask = think_mask;
        pending = n;
    } else {
        lp.think.inside = inside_after;
        committed += n;
    }
    return out;
}

HipRowsOut HipEngine::Impl::run_range(unsigned first, unsigned last, const std::uint32_t* tokens, unsigned n, LogitRows want, bool defer,
                     std::span<const SlotGroup> packed, unsigned eager,
                     const ResidentDecodeRow* resident, bool last_kv_only) {
    if (decode_failed) throw std::logic_error("Qwen decode state requires reset");
    if (tp.on) throw std::logic_error("tensor-parallel windows run the whole model (forward_rows / forward_commit)");
    if (lp.on) return run_looped(first, last, tokens, n, want, defer, !packed.empty(), last_kv_only);
    deferred_trunk_head = {};
    if (first >= last || first < own_begin || last > own_end)
        throw std::invalid_argument("layer range must be non-empty and inside the owned range");
    if (defer && (own_begin != 0U || own_end != cfg.layers || first != 0U || last != cfg.layers))
        throw std::invalid_argument("deferred windows (forward_rows / commit) need the whole model on this rank");
    if (want != LogitRows::none && last != cfg.layers) throw std::invalid_argument("logits need the range to end at the last layer");
    const bool grouped = !packed.empty() && n > opt.packed_rows;
    const unsigned limit = packed.empty() ? (defer ? kMaxRows : std::max(kMaxRows, opt.prefill_rows))
        : grouped && eager == packed.size() ? slot_group_rows() : opt.packed_rows;
    if (n == 0U || n > limit)
        throw std::invalid_argument("rows exceed the Qwen forward window");
    if (packed.empty()) {
        if (pending) { commit_gdn_row_span(0U); pending = 0; }  // an uncommitted window is discarded
        core::require_capacity(committed, n, opt.max_positions);
        if (first == 0U && !resident) core::validate_token_ids(tokens, n, cfg.vocab);
    }
    const unsigned pos = committed;
    // GDN matrices: a deferred window reads the committed buffer and writes the spare (gdn_buf), no snapshot copy.
    if (defer) begin_gdn_row_span(n);
    if (first == 0U) {
        if (!resident) HK(hipMemcpyAsync(d_ids, tokens, n * 4U, hipMemcpyHostToDevice, stream));
        const auto* ids = resident ? reinterpret_cast<const int*>(resident->input) : d_ids;
        STRIX_HIP_LAUNCH(Rdna3Layout, core::embedding::embedding_rows_kernel<<<n, 256, 0, stream>>>(embd.data, embd.fmt, embd.row_bytes, H, ids, x));
        if (active_image != nullptr) {
            const unsigned win_base = packed.empty() ? pos : packed.front().pos0;
            for (const auto& s : active_image->spans) {
                const std::uint64_t s_end = s.first + s.count;
                const std::uint64_t w_end = std::uint64_t(win_base) + n;
                const std::uint64_t lo = std::max<std::uint64_t>(s.first, win_base);
                const std::uint64_t hi = std::min<std::uint64_t>(s_end, w_end);
                if (lo >= hi) continue;
                const unsigned cnt = static_cast<unsigned>(hi - lo);
                const unsigned win_row0 = static_cast<unsigned>(lo - win_base);
                const std::uint64_t src_row0 = s.row + (lo - s.first);
                STRIX_HIP_LAUNCH(Rdna3Layout, core::embedding::image_embed_splice_kernel<<<cnt, 256, 0, stream>>>(
                    active_image->rows, H, win_row0, cnt, src_row0, x));
            }
        }
    }
    const unsigned nb = (n * H + 255U) / 256U;
    const bool flash = packed.empty() && !active_image && wide_flash(n);
    if (packed.empty() && first == stage_begin) {  // once per window: a later range of the same window (one-process cut) reuses it
        win_vt_from = std::min(vt_valid, pos);
        vt_valid = flash ? pos + n : win_vt_from;
        win_kv8_from = std::min(kv8_valid, pos);
        kv8_valid = decode_kv_shadow(opt.decode_kv) && !tp.on ? pos + n : win_kv8_from;
    }
    const unsigned vt_from = win_vt_from;
    // Decode launch fusion (STRIX_DECODE_FUSE, default on; 0 = the separate launches): each residual add folds into the
    // next norm, and for rows <= 16 the norms / the SiLU pass store the prepared FP16 rows of the next IU4 projections
    // (one prepare per input instead of one per projection). Same arithmetic, same bits.
    const bool fuse = decode_fuse();
    const bool pre = fuse && n <= kMaxRows && iu4.xh && !core::dense_iu4::reference_flag();
    _Float16* const xh_pre = pre ? iu4.xh : nullptr;
    const float* carry = nullptr;  // the previous MLP output, not yet added to x
    const core::NullSite* null_site = packed.empty() ? dense_null_site(cfg.layers, H) : nullptr;
    static const int graph_override = envcfg::boolean_value(envcfg::lookup_unrecorded("STRIX_SERVE_FORWARD_GRAPHS"));
    const bool use_programs = !active_image &&
        use_decode_programs(graph_arch, static_cast<unsigned>(packed.size()), mtp.ok, graph_override) && ::strix::serve::capture_eligible({
        .route_supported = n <= kMaxRows && !last_kv_only && (!packed.empty() || defer || n == 1U),
        .null_site = null_site != nullptr});
    if (use_programs && !ffn_graphs) ffn_graphs.emplace(cfg.layers);
    auto* programs = use_programs ? ffn_graphs->programs({
        ffn_workspace_generation, x, xn, gu, proj, xh_pre,
        {wide.codes, wide.deltas, wide.g, wide.u, wide.xt, wide.a4.codes, wide.a4.u, wide.a4.base},
        iu4.xh, iu4.g, iu4.u, iu4.rows, n, last, fuse, core::dense_iu4::reference_flag(),
    }) : nullptr;
    unsigned attn_layer = 0;
    for (unsigned l = first; l < last; ++l) {
        auto& y = L[l];
        if (null_site != nullptr && null_site->layer == l && null_site->pos >= pos && null_site->pos < std::uint64_t(pos) + n)
            null_flip(x + std::size_t(null_site->pos - pos) * H + null_site->elem);
        rmsnorm_fused(x, carry, y.attn_norm, H, cfg.rms_eps, xn, n, xh_pre, stream);
        carry = nullptr;
        if (gdn_index[l] != ~0U) {
            const std::size_t gi = gdn_index[l];
            // A deferred packed window projects straight into the round banks (n <= packed_rows), as the single-stream
            // replay window does: the step prepares them in place for commit_deferred_slot.
            const bool bank = packed_deferred && !packed.empty();
            const auto operands = bank
                ? GdnProjections{raw_qkv + gi * qkv_round_stride(), raw_beta + gi * scalar_round_stride(),
                                 raw_gate + gi * scalar_round_stride()}
                : gdn_projections(gi, defer);
            group_ready({{&y.qkv, operands.qkv}, {&y.z, z}}, xn, pre, n, stream, wide, iu4);
            linear(y.beta, xn, operands.beta, n, stream, wide, iu4);
            linear(y.alpha, xn, operands.gate, n, stream, wide, iu4);
            if (packed.empty()) {
                auto g = gdn_step(y, n);
                g.qkv = operands.qkv; g.beta = operands.beta; g.gate = operands.gate;
                if (defer) bind_gdn_row_span(g, gi);
                hip_gdn_decode_step_dims(g, stream);
            } else {
                if (!bank && eager < packed.size())
                    save_gdn_projections(operands, gi, n * GC, n * GH);
                gdn_slots(y, gi, operands, packed, grouped ? 0U : eager);
            }
            linear(y.out, core, proj, n, stream, wide, iu4);
        } else {
            const bool cache_only = last_kv_only && l + 1U == last;
            if (cache_only)
                group_ready({{&y.k, kk}, {&y.v, vv}}, xn, pre, n, stream, wide, iu4);
            else
                group_ready({{&y.q, q_in}, {&y.k, kk}, {&y.v, vv}}, xn, pre, n, stream, wide, iu4);
            attn_core::dense_decode::Params p{n, cfg.heads, cfg.kv_heads, 2U * D, cfg.rotary_dim, pos, cfg.rms_eps,
                                              1.0F / std::sqrt(float(D)), cfg.rope_theta, true};
            const auto* qg = reinterpret_cast<const float*>(y.qnorm.data);
            const auto* kg = reinterpret_cast<const float*>(y.knorm.data);
            // Packed slots attend over their paged KV; the single-session cache, its shadow and the split walk are not touched.
            const bool packed_slots = !packed.empty();
            const bool split = !packed_slots && !flash && !active_image && split_on();
            const bool core_attend = !packed_slots && !active_image && decode_attn_core::single_session(core_on(), n, cache_only, flash, split) ==
                                                   decode_attn_core::Attend::core;
            if (cache_only && flash)
                attn_core::dense_decode_flash::launch_kv<256>(p, kk, vv, kg, y.k_cache, y.v_cache,
                                                              y.v_t, vt_stride, vt_from, fws, fws_floats, stream);
            else if (cache_only)
                attn_core::dense_decode::launch_kv<256>(p, kk, vv, kg, y.k_cache, y.v_cache, stream);
            else if (packed_slots)
                attention_slots(y, attn_layer++, packed);
            else if (active_image != nullptr) {
                const float* rope = prepare_mrope(p, *active_image);
                const dim3 pg(p.rows, p.heads + 2U * p.kv_heads);
                STRIX_HIP_LAUNCH(Rdna3Layout, (attn_core::dense_decode::prep_kernel<256, true><<<pg, 256, 0, stream>>>(
                    p, q_in, kk, vv, qg, kg, qn, y.k_cache, y.v_cache, rope)));
                attn_core::dense_decode::attend<256, const std::uint16_t*>(p, qn, q_in, y.k_cache, y.v_cache, ctx, stream);
            }
            else if (flash)
                attn_core::dense_decode_flash::launch<256, 6>(p, q_in, kk, vv, qg, kg, qn, y.k_cache, y.v_cache,
                                                              y.v_t, vt_stride, vt_from, ffail, fws, fws_floats, ctx, stream);
            else if (split)
                attn_core::dense_decode::prep<256>(p, q_in, kk, vv, qg, kg, qn, y.k_cache, y.v_cache, stream);
            else if (core_attend) {
                attn_core::dense_decode::prep<256>(p, q_in, kk, vv, qg, kg, qn, y.k_cache, y.v_cache, stream);
                attend_core_linear(n, pos, q_in, qn, ctx, y.k_cache, y.v_cache, opt.max_positions, 1U);
            } else
                attn_core::dense_decode::launch<256>(p, q_in, kk, vv, qg, kg, qn, y.k_cache, y.v_cache, ctx, stream);
            if (!packed_slots) finish_kv(y, n, pos, p.scale, split && !cache_only);
            if (cache_only) break;
            linear(y.o, ctx, proj, n, stream, wide, iu4);
        }
        const auto enqueue_ffn = [&] {
            if (fuse) {
                rmsnorm_fused(x, proj, y.post_norm, H, cfg.rms_eps, xn, n, xh_pre, stream);
            } else {
                STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<nb, 256, 0, stream>>>(n * H, core::pointwise::Add{x, proj, x}));
                rmsnorm(x, y.post_norm, H, cfg.rms_eps, xn, n, stream);
            }
            if (pre) mlp_ready(y.gate, y.up, y.down, xn, gu, proj, n, stream, wide, iu4);
            else mlp(y.gate, y.up, y.down, xn, gu, proj, n, stream, wide, iu4);
            if (!(fuse && l + 1U < last)) STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<nb, 256, 0, stream>>>(n * H, core::pointwise::Add{x, proj, x}));
        };
        if (programs) ffn_graphs->run(programs, l, stream, enqueue_ffn);
        else enqueue_ffn();
        if (fuse && l + 1U < last) carry = proj;

    }
    HipRowsOut out;
    if (mtp.ok && last == cfg.layers) {  // trunk hidden of every row for the MTP chain (same final norm as the logits path)
        rmsnorm(x, onorm, H, cfg.rms_eps, mtp.hpost, n, stream);
        out.hidden_post = mtp.hpost;
        out.hidden_pre = x;
    }
    if (want != LogitRows::none) {
        const unsigned score_start = want == LogitRows::last ? n - 1U : 0U;
        const unsigned m = grouped ? static_cast<unsigned>(packed.size()) : want == LogitRows::last ? 1U : n;
        // All rows of a wide window (quality-gate dumps): in FAST mode keep 16-row exact slices (the arithmetic of the
        // last-row path); in EXACT mode and packed batches dispatch linear() directly so wide IU4 takes one Grid2 pass.
        float* lg = logits;
        const bool wide_diagnostic = packed.empty() && m > kMaxRows;
        if (wide_diagnostic) {
            if (!wide_logits) alloc0(&wide_logits, std::size_t(V) * std::max(kMaxRows, opt.prefill_rows) * 4U);
            lg = wide_logits;
        }
        if (grouped) {
            for (std::size_t i = 0; i < packed.size(); ++i) {
                const auto& item = packed[i];
                const auto row = std::size_t(item.row0) + item.rows - 1U;
                rmsnorm(x + row * H, onorm, H, cfg.rms_eps, xn + i * H, 1U, stream);
            }
        } else {
            rmsnorm(x + std::size_t(score_start) * H, onorm, H, cfg.rms_eps, xn, m, stream);
        }
        auto* output = resident ? reinterpret_cast<int*>(resident->output) : d_arg;
        auto* status = resident ? resident->status : pick.dev;
        if (!wide_diagnostic && try_screen_head(xn, m, output, status)) {
            if (!resident) deferred_trunk_head = {xn, lg, m};
        } else {
            if (!wide_diagnostic || opt.wide_exact) {
                linear(head, xn, lg, m, stream, wide, iu4);
            } else {
                for (unsigned r = 0; r < m; r += kMaxRows)
                    linear(head, xn + std::size_t(r) * H, lg + std::size_t(r) * V, std::min(kMaxRows, m - r), stream, wide, iu4);
            }
            if (wide_diagnostic) STRIX_HIP_LAUNCH(Rdna3Layout, argmax::mapped_status_kernel<<<1, 1024, 0, stream>>>(lg + std::size_t(m - 1U) * V, V, output, status));
            else STRIX_HIP_LAUNCH(Rdna3Layout, argmax::mapped_status_kernel<<<m, 1024, 0, stream>>>(lg, V, output, status));
        }
        out.logits = lg;
        out.top = reinterpret_cast<const std::uint32_t*>(output);
    }
    HK(hipGetLastError());
    if (defer) pending = n;
    else if (packed.empty() && last == stage_end) committed += n;
    if (last_kv_only) ++prefill_kv_windows;
    return out;
}

// Same math as the CUDA MTP layer: cat(enorm(embed(tok)), hnorm(hidden)) -> eh_proj -> one full-attention block (own KV) ->
// shared_head_norm -> trunk lm_head. Scratch of the trunk window (q_in, kk, vv, qn, ctx, gu, proj) is reused: calls are
// stream-ordered between passes.
// mtp_run split like a trunk attention layer (enable_tp with STRIX_TP_SPLIT_DRAFT): eh / o / down by the hidden
// shares, q / k / v by kv heads (the MTP cache holds this rank's heads), gate / up by the mlp share, then the draft
// head (subset or full) by column shares and the split argmax. 6 FP32 gathers per call (the q8_0 / bf16 consumers
// read F32 rows). Every column / head / candidate is computed by one rank with the one-rank kernel; norms, adds,
// embedding and concat are replicated: the drafts are the one-rank drafts.
HipMtpOut HipEngine::Impl::mtp_run_tp(const int* ids, const float* hidden_dev, unsigned n, unsigned pos0, bool want_top, int* top) {
    deferred_mtp_head = {};
    auto& y = mtp.blk;
    float* slot = tp_slot();
    const unsigned nb = (n * H + 255U) / 256U;
    STRIX_HIP_LAUNCH(Rdna3Layout, core::embedding::embedding_rows_kernel<<<n, 256, 0, stream>>>(embd.data, embd.fmt, embd.row_bytes, H, ids, mtp.tA));
    rmsnorm(mtp.tA, mtp.enorm, H, cfg.rms_eps, mtp.mxn, n, stream);
    rmsnorm(hidden_dev, mtp.hnorm, H, cfg.rms_eps, mtp.tB, n, stream);
    STRIX_HIP_LAUNCH(Rdna3Layout, core::row_copy::concat_equal_rows_kernel<<<(n * H + 255U) / 256U, 256, 0, stream>>>(mtp.mxn, mtp.tB, mtp.cat, n, H));
    tp_part(mtp.eh, mtp.cat, tp.oc0, tp.ocn, slot, n);
    tp_join(tp.hid, n, mtp.mx);
    rmsnorm(mtp.mx, y.attn_norm, H, cfg.rms_eps, mtp.mxn, n, stream);
    tp_part(y.q, mtp.mxn, 2U * D * tp.hq0, 2U * D * tp.nq, q_in, n);
    tp_part(y.k, mtp.mxn, D * tp.kv0, D * tp.nkv, kk, n);
    tp_part(y.v, mtp.mxn, D * tp.kv0, D * tp.nkv, vv, n);
    attn_core::dense_decode::Params p{n, tp.nq, tp.nkv, 2U * D, cfg.rotary_dim, pos0, cfg.rms_eps,
                                      1.0F / std::sqrt(float(D)), cfg.rope_theta, true};
    attn_core::dense_decode::launch<256>(p, q_in, kk, vv, reinterpret_cast<const float*>(y.qnorm.data),
                                         reinterpret_cast<const float*>(y.knorm.data), qn, y.k_cache, y.v_cache, slot, stream);
    tp_join(tp.ctx, n, ctx, tp_join_bytes(tp.hid, n));
    tp_part(y.o, ctx, tp.oc0, tp.ocn, slot, n);
    tp_join(tp.hid, n, proj, tp_join_bytes(tp.mlp, n));
    STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<nb, 256, 0, stream>>>(n * H, core::pointwise::Add{mtp.mx, proj, mtp.mx}));
    rmsnorm(mtp.mx, y.post_norm, H, cfg.rms_eps, mtp.mxn, n, stream);
    tp_part_gate_up(y.gate, y.up, mtp.mxn, slot, n);
    tp_join(tp.mlp, n, gu, tp_join_bytes(tp.hid, n));
    tp_part(y.down, gu, tp.oc0, tp.ocn, slot, n);
    tp_join(tp.hid, n, proj);
    STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<nb, 256, 0, stream>>>(n * H, core::pointwise::Add{mtp.mx, proj, mtp.mx}));
    rmsnorm(mtp.mx, mtp.shnorm, H, cfg.rms_eps, mtp.mxn, n, stream);
    HipMtpOut o;
    if (want_top) {
        float* mine = tp.picks + std::size_t(tp.rank) * tp.pick_floats;
        if (drows) {  // subset head: this rank's 64-column blocks of the compact pack, argmax over the live rows only
            draft_rows_sync();
            Tensor w = head;
            w.data = dhead;
            w.outputs = dcols;
            w.bytes = iu4_head_bytes(dcols, head.inputs);
            const auto share = strix::pair::tp::split_units(dcols / 64U, tp.rates)[tp.rank];
            const unsigned c0 = share.begin * 64U, cn = share.size() * 64U, live = drows->rows();
            if (std::size_t(n) * cn > tp.slot_floats) throw std::runtime_error("mtp tp: draft share exceeds the slot");
            tp_cols(w, mtp.mxn, c0, cn, slot, cn, n);
            STRIX_HIP_LAUNCH(Rdna3Layout, tp_pick_kernel<<<n, 1024, 0, stream>>>(slot, live > c0 ? std::min(cn, live - c0) : 0U, cn, int(c0), mine));
            tp_gather(tp.picks, tp.pick_floats, std::size_t(n) * 8U);
            STRIX_HIP_LAUNCH(Rdna3Layout, tp_pick_join_draft_map_kernel<<<1, 32, 0, stream>>>(tp.picks, tp.ranks, tp.pick_floats, live, d_dmap, kIu4DraftGroup, n, top));
        } else if (!tp.head_split) {  // full head not splittable (non-IU4 or V % 64 != 0): the one-rank head on every
            // rank, as the target does (a split share would cover one 64-column unit only)
            if (!try_screen_head(mtp.mxn, n, top, pick.dev)) {
                linear(head, mtp.mxn, mtp.mlogits, n, stream, wide, iu4);
                STRIX_HIP_LAUNCH(Rdna3Layout, argmax::mapped_status_kernel<<<n, 1024, 0, stream>>>(mtp.mlogits, V, top, pick.dev));
            }
        } else {  // full head: the trunk head's vocab shares
            tp_part(head, mtp.mxn, tp.hd0, tp.hdn, slot, n);
            STRIX_HIP_LAUNCH(Rdna3Layout, tp_pick_kernel<<<n, 1024, 0, stream>>>(slot, tp.hdn, tp.hdn, int(tp.hd0), mine));
            tp_gather(tp.picks, tp.pick_floats, std::size_t(n) * 8U);
            STRIX_HIP_LAUNCH(Rdna3Layout, tp_pick_join_kernel<<<1, 32, 0, stream>>>(tp.picks, tp.ranks, tp.pick_floats, n, top));
        }
        o.top = reinterpret_cast<const std::uint32_t*>(top);  // logits stay rank-local shares (not returned)
    }
    HK(hipGetLastError());
    o.hidden_pre = mtp.mx;
    o.hidden_post = mtp.mxn;
    return o;
}

}  // namespace strix::qwen35
