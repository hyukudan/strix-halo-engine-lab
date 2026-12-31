#include "engine_impl.hpp"
#include "xport/pair_exchange_adapter_hip.hpp"
#include "strix/pair/tp_binding.hpp"
#include "strix/serve/cohort_passes.hpp"

namespace strix::minimax::engine {

void Engine::Impl::DecodeJoinDelete::operator()(strix::xport::hip::PackedPairJoin* join) const noexcept { delete join; }

// f32 binds nothing: the incumbent module path runs and no counter is allocated.
void Engine::Impl::bind_decode_join(strix::xport::ExchangeFormat format) {
    decode_fmt = format;
    decode_join.reset(format == strix::xport::ExchangeFormat::f32 ? nullptr
                                                                   : new strix::xport::hip::PackedPairJoin("minimax decode", format));
}

// The verdict of the decode join's invalid counter (shared PackedPairJoin::settle, host-coherent: no readback). Call
// once the step's exchanges are complete. `agree`: the step has no head (a grouped TP stage that returns its seam), so
// no argmax of non-finite logits would stop the peer; both ranks then exchange their verdicts and discard together. A
// head step needs no round trip: a finite value the format cannot carry travels as an infinity, both ranks sum the same
// operands and both stop at the shared argmax ("non-finite logits") before this backstop.
void Engine::Impl::settle_decode_join(bool agree) {
    if (!decode_join) return;
    if (!agree) {
        decode_join->settle(calls);
        return;
    }
    std::string failure;
    try {
        decode_join->settle(calls);
    } catch (const std::runtime_error& e) {
        failure = e.what();
    }
    const std::byte local{static_cast<unsigned char>(!failure.empty())};
    std::byte peer{};
    const dist::Tag tag{static_cast<std::uint32_t>(dist::TagKind::control), 0x44424631U, controls++};
    comm.exchange_host({&local, 1U}, {&peer, 1U}, tag);
    if (!failure.empty()) throw std::runtime_error(failure);
    if (peer != std::byte{}) throw std::runtime_error("minimax decode exchange bf16: the peer discarded the step");
}

// Every post-exchange launch of the engine (STRIX_MM_XB_POSTILP selects the loads-first form, same bits).
// full_rows: the rows of the whole message when `view` is one consumer slab of it (the router form is chosen by the
// message, not the slab; 0 = view is the message).
void Engine::Impl::enqueue_post(moe::hip::PostExchangeView view, hipStream_t stream, std::size_t full_rows) {
    const std::size_t router_rows = full_rows != 0 ? full_rows : view.rows;
    view.ilp = xb_postilp ? xb_postilp_mode : 0U;
    if (xb_postilp) ++xb_count[5];
    if (pf_router_batch && router_rows > 8 && view.router_w != nullptr) {
        const float* router_w = view.router_w;
        view.router_w = nullptr;
        moe::hip::enqueue_post_exchange(view, stream);
        const std::uint16_t* w16 = router_f16(router_w);
        // Tiled scores only on the measured piece sizes (1024..4096 rows); other piece sizes keep the 8-row form.
        if (!gemv && w16 != nullptr && router_scratch != nullptr && router_flags != nullptr) {  // FAST mm-pf-router-wmma-v1 layer
            moe::hip::enqueue_router_wmma(view.rows, view.y, router_w, w16, view.bias, view.ids, view.weights, router_scratch,
                                          router_flags.get(), stream);
            strix::route::launched(strix::route::Product::router, strix::route::Family::f16_wmma, view.rows);
        } else if (pf_router_rows == 32 && router_scratch != nullptr && router_rows >= 1024 && router_rows <= 4096)
            moe::hip::enqueue_router_tiled(view.rows, view.y, router_w, view.bias, view.ids, view.weights, router_scratch, stream);
        else
            moe::hip::enqueue_router_batch(view.rows, view.y, router_w, view.bias, view.ids, view.weights, pf_router_rows == 4 ? 4U : 8U, stream);
    } else {
        moe::hip::enqueue_post_exchange(view, stream);
    }
}

// The post-exchange kernel on a prefill module view: rank 0's / rank 1's partials read in place from the TX / RX slots.
void Engine::Impl::post_view(std::size_t n, const strix::minimax::pfx::Exchanger::View& x, const float* norm_w, const float* router_w,
               const float* bias) {
    const auto* local = static_cast<const float*>(x.local);
    const auto* peer = static_cast<const float*>(x.peer);
    wts4_d = reinterpret_cast<float*>(route_d + n * kTopE);
    if (pf_active && x.slab_flags != nullptr && pf_slab_bytes(n) != 0) {
        // One post-exchange launch per slab, each behind that slab's flag wait (slab 0's wait was enqueued by the
        // receive, ahead of the post span). Rows are independent in the post kernel: the bits are the whole-message ones.
        // The FAST WMMA router's flag/scratch state is per message: with it the router runs once after the last slab.
        const std::size_t slab_rows = pf_slab_bytes(n) / (kHidden * sizeof(float));
        const std::uint16_t* const w16 = router_w != nullptr ? router_f16(router_w) : nullptr;
        const bool defer_router = pf_router_batch && n > 8 && w16 != nullptr && router_scratch != nullptr && router_flags != nullptr;
        const unsigned slab_count = pf->slabs();
        for (unsigned slab = 0; slab < slab_count; ++slab) {
            const std::size_t first = slab * slab_rows;
            const std::size_t count = std::min(slab_rows, n - first), offset = first * kHidden;
            if (slab != 0) pf->wait_slab(slab);
            if (tl) tl->slab_post(x.timing, slab);
            enqueue_post({static_cast<std::uint32_t>(count), h + offset,
                          (opt.rank == 0 ? local : peer) + offset, (opt.rank == 0 ? peer : local) + offset,
                          norm_w, hn + offset, defer_router ? nullptr : router_w, bias, ids_d + first * kTopE, wts4_d + first * kTopE},
                         nullptr, n);
        }
        if (defer_router) {
            moe::hip::enqueue_router_wmma(static_cast<std::uint32_t>(n), hn, router_w, w16, bias, ids_d, wts4_d, router_scratch,
                                          router_flags.get(), nullptr);
            strix::route::launched(strix::route::Product::router, strix::route::Family::f16_wmma, n);
        }
        pf->retire();  // the only consumer of both slots is enqueued
        return;
    }
    moe::hip::PostExchangeView pv{static_cast<std::uint32_t>(n), h, opt.rank == 0 ? local : peer, opt.rank == 0 ? peer : local,
                                  norm_w, hn, router_w, bias, ids_d, wts4_d};
    pv.block_bits = pf_packed() ? strix::xport::exchange_block_bits(pf_fmt) : 0;
    pv.half_parts = pf_packed() && pv.block_bits == 0;
    pv.bf16_parts = pv.half_parts && pf_fmt == strix::xport::ExchangeFormat::bf16;
    enqueue_post(pv, nullptr);
    if (pf_active) pf->retire();  // the only consumer of both slots is enqueued
}

void Engine::Impl::exchange_post(std::size_t n, std::uint32_t layer, std::uint32_t which, const float* local, const float* norm_w,
                   const float* router_w, const float* bias) {
    mark();
    const std::size_t bytes = pf_packed() ? strix::xport::exchange_payload_bytes(pf_fmt, n, kHidden)
                                        : strix::minimax::pfx::PrefillTraits::payload_bytes(n, kHidden);
    if (pf_active) {  // prefill module: the copy kernel (or a publish kernel after an in-place producer), then the RX wait
        // STRIX_MM_PF_TIMELINE: the send span (copy / publish), then the post span; the stream gap before the post
        // span is this message's exposed exchange wait (producer done -> RX flag), reported per message.
        if (tl) tl->mark("exchange-send", true);
        strix::minimax::pfx::Route<strix::minimax::pfx::Exchanger, strix::minimax::pfx::Tag> pf_route(*pf);
        strix::minimax::pfx::Tag pf_tag{which + 1, layer, calls, pf_slab_bytes(n)};
        if (tl) pf_tag.timing = tl->slab_message(pf->sent() + 1, bytes, pf_tag.slab_bytes);
        // A slab tag makes Route::wait() take recv_slabs() + wait_slab(0); post_view() waits for the later slabs.
        const auto pf_post_ticket = pf_packed() ? pf_route.post_packed(local, n * kHidden, pf_tag, pf_fmt)
                                              : pf_route.post(local, bytes, pf_tag);
        if (tl) tl->mark("exchange-send", false);
        const auto x = pf_route.wait(pf_post_ticket);
        lap(prof.exchange);
        if (tl) tl->exchange_received(bytes);
        if (tl) tl->mark(which == 0 ? "attn-post" : "ffn-post", true);
        post_view(n, x, norm_w, router_w, bias);
        pf_route.release(pf_post_ticket);
        if (tl) tl->mark(which == 0 ? "attn-post" : "ffn-post", false);
        lap(prof.post);
        return;
    }
    if (gemv && decode_join) {  // the decode join in the wire format (shared pair adapter); prefill returned above
        if (!use_xfer()) throw std::invalid_argument("decode BF16 requires active decode exchanger");
        // The pack kernel reads the FP32 partial and publishes the message (no in-place producer: xb_inplace_now() is
        // off on a packed wire). Both operands are the wire images, our own one the packed TX slot, in rank order.
        // Kept from the default exchange-boundary set (same bits): XB_WARM, XB_WAIT (in-kernel RX wait) and POSTILP.
        const mx::Tag tag{which == 0 ? mx::Kind::attn_sum : mx::Kind::ffn_sum, layer, calls};
        const auto plan = decode_join->plan(*xf, n, kHidden);
        const auto warm_pt = xf->producer_target();  // this message's TX flag and sequence (STRIX_MM_XB_WARM gate)
        // Publish from the pack kernels. The FP32 producers cannot write a packed slot.
        decode_join->send(*xf, plan, local, tag, xb_fold, split_on(static_cast<unsigned>(n)) ? n : 0);
        if (xb_warm_mb != 0) xb_warm(layer, which, warm_pt.flag, warm_pt.sequence);
        const auto o = decode_join->receive(*xf, plan, xb_wait);
        if (xb_wait) ++xb_count[0];
        lap(prof.exchange);
        wts4_d = reinterpret_cast<float*>(route_d + n * kTopE);
        moe::hip::PostExchangeView pv{static_cast<std::uint32_t>(n), h, static_cast<const float*>(o.rank0),
                                      static_cast<const float*>(o.rank1), norm_w, hn, router_w, bias, ids_d, wts4_d};
        pv.rx_flag = o.view.flag;  // nullptr when the stream waited (XB_WAIT off)
        pv.rx_seq = o.view.sequence;
        pv.block_bits = strix::xport::exchange_block_bits(o.format);
        pv.half_parts = o.format == strix::xport::ExchangeFormat::bf16 || o.format == strix::xport::ExchangeFormat::f16;
        pv.bf16_parts = o.format == strix::xport::ExchangeFormat::bf16;
        xb_prepped = false;
        enqueue_post(pv, nullptr);
        lap(prof.post);
        return;
    }
    if (use_xfer()) {  // the module: device partial copied into its TX slot (publishing), the stream waits for RX
        strix::xport::TransportBackend<mx::Exchanger> backend(*xf);
        static_assert(strix::xport::Backend<decltype(backend)>);
        const mx::Tag tag{which == 0 ? mx::Kind::attn_sum : mx::Kind::ffn_sum, layer, calls};
        const auto warm_pt = xf->producer_target();  // this message's TX flag and sequence (STRIX_MM_XB_WARM gate)
        const bool inplace = xb_tx != nullptr && local == xb_tx;  // produced in the TX slot: publish only
        const bool self_pub = inplace && xb_published;          // ... by the producer itself (nothing to enqueue)
        const bool split = inplace && self_pub && xb_split;     // the producers split the message (head, then tail)
        xb_tx = nullptr;
        xb_pt = {};
        xb_published = false;
        xb_split = false;
        xb_split_ask = false;
        xb_head_pt = {};
        // The head producer has published through head_target(); the host side of the protocol (Channel::split_head)
        // must precede send(). Both ranks split the same messages (same rows, same layer kinds, same config).
        if (split) xf->split_head(std::size_t{n} * kSplitHead * sizeof(float), mx::Publish::producer);
        // STRIX_MMX_FOLD=N (xport row fold): for at most N rows the pair sum p0 + p1 is computed by the exchange
        // progress thread before the RX flag; post_exchange reads one folded slot (x = h + folded, same bits).
        if (xb_fold && xf->can_fold(bytes)) xf->fold_next(strix::xport::RowFold::sum_f32);
        const auto xticket = backend.post_half_sum(tag, bytes, local, inplace,
                                                    self_pub ? mx::Publish::producer : mx::Publish::kernel);
        if (inplace) {
            ++xb_count[1];
            if (self_pub) ++xb_count[3];
        }
        if (xb_warm_mb != 0) xb_warm(layer, which, warm_pt.flag, warm_pt.sequence);
        moe::hip::PostExchangeView pv{static_cast<std::uint32_t>(n), h, nullptr, nullptr, norm_w, hn, router_w, bias, ids_d, nullptr};
        const float* peer = nullptr;
        if (xb_wait) {  // gated in-kernel wait (module recv_view): no stream wait packet before post_exchange
            const auto rv = backend.wait_view(xticket, xf->options().stream);
            peer = static_cast<const float*>(rv.payload);
            pv.rx_flag = rv.flag;
            pv.rx_seq = rv.sequence;
            ++xb_count[0];
        } else {
            peer = static_cast<const float*>(backend.wait(xticket, xf->options().stream).remote);
        }
        wts4_d = reinterpret_cast<float*>(route_d + n * kTopE);
        if (split) pv.split_head = kSplitHead;  // the local TX part, the peer's RX payload and the folded slot are chunk-major
        pv.part0 = opt.rank == 0 ? local : peer;
        pv.part1 = opt.rank == 0 ? peer : local;
        if (const void* folded = xf->last_folded()) {
            pv.part0 = static_cast<const float*>(folded);
            pv.part1 = nullptr;
        }
        pv.weights = wts4_d;
        xb_prepped = false;
        if (xb_prep && which == 1 && layer + 1 < xb_layers && linears_opt && !sp4_attn_on) {  // fold the next layer's q/k/v prepare
            const Layer& nx = layers[layer + 1];
            const mmoe::LinearJob j[3] = {{nx.rq, hn, kHidden, q, kQLocal}, {nx.rk, hn, kHidden, k, kKVLocal},
                                          {nx.rv, hn, kHidden, v, kKVLocal}};
            std::size_t offs[3];
            mmoe::linear_xt_offsets(j, 3, offs);
            pv.prep_jobs = 3;
            for (unsigned i = 0; i < 3; ++i) {
                pv.prep_suh[i] = j[i].w.suh;
                pv.prep_xt[i] = static_cast<std::uint16_t*>(lin_ws) + offs[i];
            }
            xb_prepped = true;
            ++xb_count[2];
        }
        enqueue_post(pv, nullptr);
        backend.release(xticket, xf->options().stream);
        lap(prof.exchange);
        return;
    }
    dist::Tag tag;
    tag.kind = static_cast<std::uint32_t>(dist::TagKind::half_sum);
    tag.layer = layer;
    tag.request = calls * 2 + which;
    const bool staged = local != part;
    const float* peer_part = remote;
    if (staged) {
        comm.start_staged(nullptr, bytes, tag);
        peer_part = static_cast<const float*>(comm.finish_staged(nullptr));
    } else {
        comm.exchange(nullptr, part, remote, bytes, tag);
    }
    const float* p0 = opt.rank == 0 ? local : peer_part;
    const float* p1 = opt.rank == 0 ? peer_part : local;
    // ids then weights, contiguous for this call's n rows (one copy to the host)
    wts4_d = reinterpret_cast<float*>(route_d + n * kTopE);
    lap(prof.exchange);
    enqueue_post({static_cast<std::uint32_t>(n), h, p0, p1, norm_w, hn, router_w, bias, ids_d, wts4_d}, nullptr);
    if (staged) comm.release_staged(nullptr);
    lap(prof.post);
}

void Engine::Impl::layers_forward(std::size_t n, std::span<const Row> rows, std::uint32_t slot, std::uint64_t pos0, unsigned n_layers) {
    layers_range(n, rows, slot, pos0, 0, n_layers);
}

// Layers [L0, L1) of the call; L0 > 0 resumes a prefill chunk paused after layer L0 - 1 (h / hn hold its rows).
void Engine::Impl::layers_range(std::size_t n, std::span<const Row> rows, std::uint32_t slot, std::uint64_t pos0, unsigned L0, unsigned L1) {
    if (L0 < resident.layer_begin || L1 > resident.layer_end)
        throw std::logic_error("MiniMax layer range exceeds resident weights");
    mark();
    if (rows.empty() && attn_prefill_fused) prefill_table(slot);
    if (L0 == 0) {
        tmark(0);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, rmsnorm_gemma_kernel, dim3(static_cast<unsigned>(n)), dim3(256), 0, nullptr, h, w_in0, hn, kHidden);
        f32_jobs_used = 0;
    }
    xb_layers = L1;
    xb_prepped = false;
    const bool i4_on = !gemv && model_fast_i4 && task.i4.on && mmoe::prefill_iu4();
    const bool wide_decode = gemv && !decode_tiles.empty();
    // Wide decode (C16/C64, n > 8): under FAST/TURBO run the router once in exchange_post and dispatch FFN (grouped
    // MoE on pf_ws and dense prefix layers 0..2) once across all n rows instead of re-reading expert weights per
    // 8-row tile. Under EXACT/quality/baseline stay on <= 8-row decode tiles for bitwise single-request identity.
    const bool wide_batched_ffn = wide_decode && wide_batched_decode_allowed && moe_opt && pf_ws != nullptr &&
                                  !strix::moe_core::route_tap_active() &&
                                  mmoe::prefill_moe_device_plan(static_cast<std::uint32_t>(n));
    const auto run_tiles = [&](float* output, const auto& stage) {
        float* const base = hn;
        struct Restore { float*& dst; float* base; ~Restore() { dst = base; } } restore{hn, base};
        for (std::size_t i = 0; i < decode_tiles.size(); ++i) {
            const auto& tile = decode_tiles[i];
            step_tile = i;
            step_row = tile.first;
            step_seqs = tile.layout.seqs;
            step_rows_per_seq = tile.layout.rows_per_seq;
            const auto offset = tile.first * kHidden;
            hn = base + offset;
            stage(tile.rows, rows.subspan(tile.first, tile.rows), output + offset);
        }
        step_tile = step_row = 0U;
    };
    const bool pf_stats = !gemv && task.open;  // STATS are the prefill task's: decode steps and probes stay out
    if (i4_on) jit_begin();
    else if (pf_stats) jit_collect();
    for (unsigned L = L0; L < L1; ++L) {
        const Layer& y = layers[L];
        float* out = send_buffer(n);
        if (wide_decode)
            run_tiles(out, [&](auto count, auto tile, auto* dst) { stage_attn(L, count, tile, slot, pos0, dst); });
        else
            stage_attn(L, n, rows, slot, pos0, out);
        const bool own_router = moe_opt && gemv && !wide_batched_ffn;  // enqueue_moe routes itself (same route_row bits)
        exchange_post(n, L, 0, out, y.w_post, own_router ? nullptr : y.wr, y.wb);
        // FAST gate v2 route tap (shared STRIX_MOE_ROUTES_OUT / _IN / _ROUTE_NULL / _ROUTE_STATS; inactive: no copy)
        if (y.moe && !own_router) strix::moe_core::route_tap(L, static_cast<std::uint32_t>(n), kTopE, kExperts, ids_d, wts4_d, nullptr);
        tmark(tmark_at(L, 3));
        if (tracing() && y.moe && !own_router)  // the post-exchange router's ids (G4 chain)
            hip_ok(hipMemcpyAsync(trace_ids_d + std::size_t{L} * opt.step_rows * kTopE, ids_d, n * kTopE * 4,
                                  hipMemcpyDeviceToDevice, nullptr), "trace ids");
        out = send_buffer(n);
        const auto* i4 = i4_on && i4_jit_layer(L) ? jit_acquire(L, L1) : nullptr;
        const strix::route::LayerScope route_layer(gemv || L < kFirstMoe ? ~0U : L, route_i4_reason(L, i4 != nullptr));
        if (i4 == nullptr && pf_stats && y.moe) jit_moe_begin(L);  // EXL3 timing does not depend on the row gate
        if (wide_decode && !wide_batched_ffn)
            run_tiles(out, [&](auto count, auto, auto* dst) { stage_ffn(L, count, dst); });
        else
            stage_ffn(L, n, out, i4);
        if (y.moe && pf_stats) jit_count(L, i4 != nullptr);
        if (i4 != nullptr) jit_release(L); else jit_moe_end(L);
        if (L + 1 == L1 && !use_xfer()) comm.set_next_direct_hint(0);
        exchange_post(n, L, 1, out, y.w_next, nullptr, nullptr);
        tmark(tmark_at(L, 5));
        if (taps_on) capture_tap(L, n);
    }
}

// Layer L up to the attention partial: q/k/v + index projections, MSA, o_proj -> out (n rows; h / hn: the rows').
// cache_only (headless chunk, prefill_group): returns true when the batched prefill stage ran its cache prep only
// (no attention output, no o_proj: `out` is not written); any other route runs the full stage and returns false.
bool Engine::Impl::stage_attn(unsigned L, std::size_t n, std::span<const Row> rows, std::uint32_t slot, std::uint64_t pos0, float* out,
                bool cache_only) {
    if (tl) tl->context(task.c + pf_idx_member, L);
    bool did_cache_only = false;
    {
        const bool f32 = fp32_prefill && !gemv;  // FP32 prefill identity
        const Layer& y = layers[L];
        const auto index_route = route::index_projection_route({index_attn, index_tiled, index_decode}, n);
        route::require_index_layouts(index_layouts_loaded, route::index_layout_bit(index_route));
        const bool lin_opt = gemv && linears_opt && n <= kMaxStepRows;  // decode linears on enqueue_linears (strix_gemv bits)
        const bool conc = index_route == route::IndexLayout::packed && (gemv ? index_conc && !f32 : pf_idx_conc != 0);
        // A fused decode step whose rows all select every block (shared short-context rule) takes the dense attend
        // launch, which reads ik only: the packed decode projection then skips the iq outputs (same ik bits).
        const bool dense_step = !rows.empty() && attn_fused && step_seqs != 0 &&
                                strix::sparse_select::step_selection_is_identity(kMsaSelect, rows, [](const Row& step_row) { return step_row.pos; });
        strix::minimax::attn::IndexProjView ipv{hn, y.wip, iq, ik, static_cast<std::uint32_t>(n)};
        if (dense_step && select_short_skip && gemv && index_route == route::IndexLayout::packed) ipv.first_out = strix::minimax::attn::kProjQ;
        const std::size_t ie = pf_idx_member * kLayers + L;
        // FAST index projections (STRIX_MM_PF_IDX_WMMA): prefill rows > 8 of the selected layers, exact prefill base.
        const bool idx_fast = pf_idx_wmma && !gemv && !f32 && n > 8 && index_route == route::IndexLayout::packed &&
                              pf_idx_wmma_layers.test(L);
        // x16 workspace for chunks up to max_rows; a longer call takes the direct WMMA form (same bits).
        _Float16* const idx_xt = idx_fast && n <= pf_idx_xt_rows ? pf_idx_xt : nullptr;
        // hn belongs to this chunk; q/k/v only read it. Join below precedes
        // prep (the first iq/ik reader), every hn write and the next chunk.
        if (conc && idx_fast && idx_xt == nullptr) throw std::logic_error("minimax index proj: FAST side-stream call beyond max_rows");
        if (conc) strix::minimax::attn::index_proj_fork(ipv, nullptr, idx_side,
            gemv ? idx_fork[L] : pf_idx_conc == 2 ? pf_idx_fork_device[ie] : pf_idx_fork[ie], idx_fast ? idx_xt : nullptr);
        if (mom_on) mom_capture_attention(L, n);  // STRIX_MM_MOMENTS_OUT: the normed attention input of this chunk
        if (tl && lin_opt) tl->mark("qkv-projections", true);
        std::size_t q16_rows = 0;  // > 0: q holds the BF16 image (and lo) of these rows, not FP32 (dense q finish)
        if (f32) {
            if (tl) tl->mark("q-projection", true);
            f32_linear(y.rq, hn, kHidden, q, kQLocal, n);
            if (tl) tl->mark("q-projection", false);
            if (tl) tl->mark("k-projection", true);
            f32_linear(y.rk, hn, kHidden, k, kKVLocal, n);
            if (tl) tl->mark("k-projection", false);
            if (tl) tl->mark("v-projection", true);
            f32_linear(y.rv, hn, kHidden, v, kKVLocal, n);
            if (tl) tl->mark("v-projection", false);
        } else if (lin_opt && sp4_attn_on) {
            // STRIX_MM_DECODE_SP4: q/k/v of this rank as one grouped SP4 launch (the trellis prepare transform is not run)
            sp4_qkv(sp4_layers[L], hn, static_cast<unsigned>(n), q, k, v);
            xb_prepped = false;
        } else if (lin_opt) {
            const mmoe::LinearJob j[3] = {{y.rq, hn, kHidden, q, kQLocal}, {y.rk, hn, kHidden, k, kKVLocal},
                                          {y.rv, hn, kHidden, v, kKVLocal}};
            if (xb_prepped) mmoe::enqueue_linears_prepared(j, 3, static_cast<unsigned>(n), lin_ws, nullptr);  // STRIX_MM_XB_PREP
            else if (lin_sched_safe) mmoe::enqueue_linears_scheduled(j, 3, static_cast<unsigned>(n), lin_ws, nullptr);
            else mmoe::enqueue_linears(j, 3, static_cast<unsigned>(n), lin_ws, nullptr);
            xb_prepped = false;
        } else if (mmoe::PrefillDenseJob qkv[3] = {{y.rq, q}, {y.rk, k}, {y.rv, v}}; dense_qkv(n, qkv)) {
            // STRIX_MM_PF_DENSE_QKV: one v4-core call, one timeline interval (compare with q + k + v of the library).
            // MSA FAST flash layers (the mode 11 / 12 branch of the attention below, same predicate): q's BF16 image
            // in q's own memory (u16; mode 12's lo image in its second half), read through query_op.
            // Mode 3's row-group core reads FP32 q (no query_op), so no image is written for it.
            if (pf_msa_q16 && rows.empty() && attn_prefill_fused && n > 8 && (pf_msa_flash == 1 || pf_msa_flash == 2) && pf_msa_rework != 0 &&
                pf_msa_flash_layers.test(L)) {
                qkv[0].image = reinterpret_cast<std::uint16_t*>(q);
                qkv[0].image_lo = pf_msa_flash == 2 ? qkv[0].image + n * kQLocal : nullptr;
                qkv[0].image_w = y.norm[0];
                qkv[0].image_rope = d_rope + pos0;
                q16_rows = n;
            }
            if (tl) tl->mark("qkv-projections", true);
            mmoe::enqueue_prefill_dense(qkv, 3, hn, static_cast<unsigned>(n), pf_ws, pf_ws_bytes, nullptr);
            if (tl) tl->mark("qkv-projections", false);
        } else {
            if (tl) tl->mark("q-projection", true);
            lib.mm(y.q, hn, q, n, gemv);
            if (tl) tl->mark("q-projection", false);
            if (tl) tl->mark("k-projection", true);
            const bool tile_override = !gemv && n > 8 && pf_kv_tile != -1 && kv_tile_available();
            const int cfg = core::trellis_tile::select(n, pf_kv_tile);
            const bool receipt = tile_override && pf_kv_receipts.emplace(n, cfg).second;
            int kt = -1, vt = -1;
            auto kv_mm = [&](const Lin& weights, float* dst, int& used) {
                const core::trellis_tile::WmmaTileScope tile(tile_override ? cfg : core::trellis_tile::kOff);
                lib.mm(weights, hn, dst, n, gemv);
                used = tile.applied();
            };
            kv_mm(y.k, k, kt);
            if (tl) tl->mark("k-projection", false);
            if (tl) tl->mark("v-projection", true);
            kv_mm(y.v, v, vt);
            if (tl) tl->mark("v-projection", false);
            if (tile_override) pf_kv_witness.observe(cfg, kt, vt);
            if (receipt) std::printf("rank %u pfkvtile rows=%zu requested=%d used K=%d V=%d\n",
                opt.rank, n, cfg, kt, vt);
        }
        if (tl && lin_opt) tl->mark("qkv-projections", false);
        if (tl) tl->mark(conc ? "index-join" : "index-projection", true);
        if (conc) {
            strix::minimax::attn::index_proj_join(nullptr, idx_side,
                gemv ? idx_join[L] : pf_idx_conc == 2 ? pf_idx_join_device[ie] : pf_idx_join[ie]);
        } else if (idx_fast) {  // FAST minimax-index-proj-wmma-v1 (x16 tiles from kFastTilesRows rows; forms same bits)
            if (idx_xt != nullptr) strix::minimax::attn::enqueue_index_proj_fast(ipv, idx_xt, nullptr);
            else strix::minimax::attn::enqueue_index_proj_wmma(ipv, nullptr);
        } else if (index_route == route::IndexLayout::packed) {  // decode register ring / prefill tiles, same bits
            strix::minimax::attn::enqueue_index_proj(ipv, nullptr);
        } else if (index_route == route::IndexLayout::fp16_block) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, index_proj_decode_kernel, dim3(kIdxLocal / kDecOut + 128 / kDecOut), dim3(256), 0, nullptr, hn, y.wiq16b, iq,
                               kIdxLocal, y.wik16b, ik, 128U, kHidden, static_cast<unsigned>(n));
        } else if (index_route == route::IndexLayout::fp16_transposed && n <= 8) {
            const auto nn = static_cast<unsigned>(n);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, dense_t16_kernel<8>, dim3(1, kIdxLocal / 128), dim3(128), 0, nullptr, hn, y.wiq16, iq, kHidden, kIdxLocal, nn);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, dense_t16_kernel<8>, dim3(1, 1), dim3(128), 0, nullptr, hn, y.wik16, ik, kHidden, 128U, nn);
        } else if (index_route == route::IndexLayout::fp16_transposed) {
            const auto nn = static_cast<unsigned>(n), gx = (nn + 15) / 16;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, dense_t16_kernel<16>, dim3(gx, kIdxLocal / 128), dim3(128), 0, nullptr, hn, y.wiq16, iq, kHidden, kIdxLocal, nn);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, dense_t16_kernel<16>, dim3(gx, 1), dim3(128), 0, nullptr, hn, y.wik16, ik, kHidden, 128U, nn);
        } else {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, dense_t_kernel, dim3(static_cast<unsigned>(n), kIdxLocal / 128), dim3(128), 0, nullptr, hn, y.wiq, iq, kHidden, kIdxLocal);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, dense_t_kernel, dim3(static_cast<unsigned>(n), 1), dim3(128), 0, nullptr, hn, y.wik, ik, kHidden, 128U);
        }
        if (idx_fast && task.open) task.idx_wmma_executed.set(L);
        if (tl) tl->mark(conc ? "index-join" : "index-projection", false);
        lap(prof.attn_proj);
        tmark(tmark_at(L, 0));
        if (lin_opt && xb_warm_o_mb != 0 && use_xfer() && !pf_active) xb_warm_o(L);  // STRIX_MM_XB_WARM_O
        const bool traced_batch = rows.empty() && attn_prefill_fused &&
            (pf_msa_batch || (pf_idx_tile && n > 8) || (pf_msa_rework != 0 && n > 8));
        if (tl && !traced_batch) tl->mark("msa", true);
        if (rows.empty() && attn_prefill_fused) {  // one sequence, windows of <= 16 consecutive rows (causal)
            std::uint16_t* const* tab = pf_tab_d + (pf_tab_member * kLayers + L) * 3;
            for (std::size_t r0 = 0; r0 < n; r0 += 16) {
                const auto m = static_cast<std::uint32_t>(std::min<std::size_t>(16, n - r0));
                mfused::DecodeView dv{};
                dv.seqs = 1;
                dv.rows_per_seq = m;
                dv.q_heads = 32;
                dv.kv_heads = 2;
                dv.idx_heads = 2;
                dv.max_blocks = static_cast<std::uint32_t>(msa::block_count(opt.capacity));
                dv.q = q + r0 * kQLocal;
                dv.k = k + r0 * kKVLocal;
                dv.v = v + r0 * kKVLocal;
                dv.iq = iq + r0 * kIdxLocal;
                dv.ik = ik + r0 * 128;
                dv.q_w = y.norm[0];
                dv.k_w = y.norm[1];
                dv.iq_w = y.norm[2];
                dv.ik_w = y.norm[3];
                dv.rope = d_rope + pos0 + r0;
                dv.pos = d_pos + pos0 + r0;
                dv.k_cache = tab;
                dv.v_cache = tab + 1;
                dv.ik_cache = tab + 2;
                dv.scores = scores;
                dv.idx = idx;
                dv.idx_count = cnt;
                dv.partial = partial;
                dv.ticket = ticket;
                dv.o = attn + r0 * kQLocal;
                dv.dense = pos0 + r0 + m - 1 < msa::kTopK * msa::kBlock;
                if (pf_attend4) {
                    dv.attend_version = 4;
                    dv.heads_per_wave = 2;
                }
                if (pf_msa_batch || (pf_idx_tile && n > 8) || (pf_msa_rework != 0 && n > 8)) {
                    dv.scores = pf_scores;
                    dv.idx = pf_idx;
                    dv.idx_count = pf_cnt;
                    dv.partial = pf_partial;
                    if (q16_rows == n) {  // the dense q finish wrote the image (this r0 is 0: one call covers n rows)
                        dv.q16 = reinterpret_cast<const std::uint16_t*>(q) + r0 * kQLocal;
                        dv.q16_lo = pf_msa_flash == 2 ? reinterpret_cast<const std::uint16_t*>(q) + n * kQLocal + r0 * kQLocal : nullptr;
                    }
                    dv.ticket = pf_ticket;
                    const mfused::PrefillView pfv{dv, static_cast<std::uint32_t>(n), pos0, pf_msa_windows, 0, pf_idx_tile && n > 8, pf_idx_rows, n > 8 ? (pf_msa_flash != 0 && pf_msa_rework != 0 && pf_msa_flash_layers.test(L) ? 10U + pf_msa_flash : pf_msa_rework) : 0U, pf_flash_keys, pf_rg_rows};
                    if (cache_only) {
                        mfused::enqueue_prefill_cache_only(pfv, nullptr, tl ? PrefillTimeline::msa_mark : nullptr, tl);
                        did_cache_only = true;
                    } else {
                        mfused::enqueue_prefill(pfv, nullptr, tl ? PrefillTimeline::msa_mark : nullptr, tl, &pf_flash_launches);
                    }
                    break;
                }
                mfused::enqueue_decode(dv, nullptr);
            }
        } else if (rows.empty()) {
            std::uint16_t *kcl = cache_rows(kv::key, slot, L), *vcl = cache_rows(kv::value, slot, L),
                          *ikl = cache_rows(kv::index_key, slot, L);
            const auto max_blocks = static_cast<std::uint32_t>(msa::block_count(pos0 + n));
            mh::PrepView pv{static_cast<std::uint32_t>(n), 32, 2, 2, q, k, v, iq, ik, y.norm[0], y.norm[1], y.norm[2], y.norm[3],
                            d_rope + pos0, d_pos + pos0, kcl, vcl, ikl};
            mh::enqueue_prep(pv, nullptr);
            for (std::size_t r0 = 0; r0 < n; r0 += 8) {
                const auto m = static_cast<std::uint32_t>(std::min<std::size_t>(8, n - r0));
                const std::uint64_t* pp = d_pos + pos0 + r0;
                mh::enqueue_scores({m, 2, max_blocks, iq + r0 * kIdxLocal, ikl, pp, scores}, nullptr);
                mh::enqueue_select({m, 2, max_blocks, pp, scores, idx, cnt}, nullptr);
                mh::enqueue_attention({m, 2, q + r0 * kQLocal, kcl, vcl, pp, idx, cnt, partial, attn + r0 * kQLocal}, nullptr);
            }
        } else if (attn_fused && step_seqs != 0) {  // all rows in two launches (one dense launch below 2048 positions)
            std::uint16_t* const* tab = cache_tab_d + cache_table_offset(step_tile, L);
            const bool dense = dense_step;  // every row's pos < kTopK * kBlock
            mfused::DecodeView dv{};
            dv.seqs = step_seqs;
            dv.rows_per_seq = step_rows_per_seq;
            dv.q_heads = 32;
            dv.kv_heads = 2;
            dv.idx_heads = 2;
            dv.max_blocks = static_cast<std::uint32_t>(msa::block_count(opt.capacity));
            dv.q = q;
            dv.k = k;
            dv.v = v;
            dv.iq = iq;
            dv.ik = ik;
            dv.q_w = y.norm[0];
            dv.k_w = y.norm[1];
            dv.iq_w = y.norm[2];
            dv.ik_w = y.norm[3];
            dv.rope = step_rope + step_row;
            dv.pos = step_pos + step_row;
            dv.k_cache = tab;
            dv.v_cache = tab + kMaxStepRows;
            dv.ik_cache = tab + 2 * kMaxStepRows;
            dv.scores = scores;
            dv.idx = idx;
            dv.idx_count = cnt;
            dv.partial = partial;
            dv.ticket = ticket;
            dv.o = attn;
            dv.dense = dense;
            std::uint64_t min_pos = ~std::uint64_t{0};
            for (const Row& w : rows) min_pos = std::min<std::uint64_t>(min_pos, w.pos);
            // Measured winning grids only (two single-row sparse sequences at >= 8K): same bits, scheduling/LDS.
            // The v3 32 KB LDS diet first (same-binary bench, 8K/32K/128K us v3 74.4/133.2/343.7, diet 69.9/130.1/340.3,
            // v4 one head per wave 71.0/130.9/341.6); v4 one head per wave when the diet is off.
            if (route::attend_n2_sparse(step_seqs, step_rows_per_seq, dense, min_pos)) {
                if (attend_diet) {
                    dv.lds_diet = true;
                } else if (attend4_decode) {
                    dv.attend_version = 4;
                    dv.heads_per_wave = 1;
                }
            }
            dv.select_once = route::select_once(select_once, static_cast<unsigned>(rows.size()), dense, min_pos);
            if (dv.select_once) ++select_once_calls;
            mfused::enqueue_decode(dv, nullptr);
        } else {
            for (std::size_t r = 0; r < n; ++r) {  // each row in its own slot: one-row K1-K4 on that slot's caches
                const Row& w = rows[r];
                std::uint16_t *kcl = cache_rows(kv::key, w.slot, L), *vcl = cache_rows(kv::value, w.slot, L),
                              *ikl = cache_rows(kv::index_key, w.slot, L);
                const auto max_blocks = static_cast<std::uint32_t>(msa::block_count(w.pos + 1));
                const std::uint64_t* pp = d_pos + w.pos;
                mh::PrepView pv{1, 32, 2, 2, q + r * kQLocal, k + r * kKVLocal, v + r * kKVLocal, iq + r * kIdxLocal, ik + r * 128,
                                y.norm[0], y.norm[1], y.norm[2], y.norm[3], d_rope + w.pos, pp, kcl, vcl, ikl};
                mh::enqueue_prep(pv, nullptr);
                mh::enqueue_scores({1, 2, max_blocks, iq + r * kIdxLocal, ikl, pp, scores}, nullptr);
                mh::enqueue_select({1, 2, max_blocks, pp, scores, idx, cnt}, nullptr);
                mh::enqueue_attention({1, 2, q + r * kQLocal, kcl, vcl, pp, idx, cnt, partial, attn + r * kQLocal}, nullptr);
            }
        }
        if (tl && !traced_batch) tl->mark("msa", false);
        lap(prof.msa);
        tmark(tmark_at(L, 1));
        if (did_cache_only) return true;  // headless chunk: nothing reads its attention output
        if (tl) tl->mark("o-projection", true);
        if (f32) {
            f32_linear(y.ro, attn, kQLocal, out, kHidden, n);
        } else if (lin_opt && sp4_attn_on) {
            // STRIX_MM_DECODE_SP4: this rank's 4096 input columns of o_proj on SP4 rows. A plain output: the lean
            // producer-publish forms of the trellis kernel are not used (xb_published stays false: the message is sent
            // by the exchange as for any producer that does not publish).
            sp4_one(sp4_layers[L].o, kHidden, attn, static_cast<unsigned>(n), out);
        } else if (lin_opt) {
            const mmoe::LinearJob j{y.ro, attn, kQLocal, out, kHidden};
            if (xb_split_ask && xb_pt.flag != nullptr && out == xb_tx) {
                // Split frame: o_proj twice on output columns [0, 3072) then [3072, 6144) (linear v4, weights read once in
                // total, one prepare). Head part = first n * 3072 floats of the TX slot, tail part right after it.
                const mmoe::LinearJob jh{y.ro, attn, kQLocal, out, kSplitHead, 0, kSplitHead};
                const mmoe::LinearJob jt{y.ro, attn, kQLocal, out + n * kSplitHead, kSplitHead, kSplitHead, kHidden - kSplitHead};
                mmoe::enqueue_linears_publish(&jh, 1, static_cast<unsigned>(n), lin_ws, nullptr, xb_head_pt, false);
                mmoe::enqueue_linears_publish(&jt, 1, static_cast<unsigned>(n), lin_ws, nullptr, xb_pt, true);
                xb_published = true;
                xb_split = true;
            } else if (xb_pt.flag != nullptr && out == xb_tx) {  // STRIX_MM_XB_PUBLISH: o_proj publishes its TX message
                mmoe::enqueue_linears_publish(&j, 1, static_cast<unsigned>(n), lin_ws, nullptr, xb_pt, false);
                xb_published = true;
            } else if (lin_sched_safe) {
                mmoe::enqueue_linears_scheduled(&j, 1, static_cast<unsigned>(n), lin_ws, nullptr);
            } else {
                mmoe::enqueue_linears(&j, 1, static_cast<unsigned>(n), lin_ws, nullptr);
            }
        } else if (const mmoe::PrefillDenseJob o1[1] = {{y.ro, out}}; dense_o(n, o1)) {
            mmoe::enqueue_prefill_dense(o1, 1, attn, static_cast<unsigned>(n), pf_ws, pf_ws_bytes, nullptr);  // STRIX_MM_PF_DENSE_O
        } else {
            lib.mm(y.o, attn, out, n, gemv);
        }
        if (tl) tl->mark("o-projection", false);
        lap(prof.o_proj);
        tmark(tmark_at(L, 2));
    }
    return false;
}

// Layer L's FFN on hn (after the attention exchange): dense MLP or router-routed experts + shared -> out.
void Engine::Impl::stage_ffn(unsigned L, std::size_t n, float* out, const mmoe::I4Layer* prefill_i4) {
    stage_ffn_impl(L, n, out, prefill_i4);
    if (!i4_shadow || prefill_i4 == nullptr || !prefill_i4->on()) return;
    // hn and route_d are read-only. Each enqueue rebuilds its tables and joins
    // tail-stream work before the next call reuses pf_ws. out is a pure MoE
    // contribution, before rank exchange / residual add, and stays INT4.
    float* exact = i4_shadow_outputs;
    float* fakeq = exact + std::size_t{opt.max_rows} * kHidden;
    stage_ffn_impl(L, n, exact, nullptr, mmoe::PrefillFakeq::off);
    hip_ok(strix::core::i4_shadow::reduce(out, exact, n * kHidden, i4_shadow_sums, nullptr), "i4 shadow W4A4");
    stage_ffn_impl(L, n, fakeq, nullptr, mmoe::PrefillFakeq::on);
    hip_ok(strix::core::i4_shadow::reduce(fakeq, exact, n * kHidden, i4_shadow_sums + 2, nullptr), "i4 shadow A4");
    std::array<float, 4> sums{};
    hip_ok(hipMemcpyAsync(sums.data(), i4_shadow_sums, sizeof(sums), hipMemcpyDeviceToHost, nullptr), "i4 shadow sums");
    hip_ok(hipStreamSynchronize(nullptr), "i4 shadow sums");
    if (!task.shadow) throw std::logic_error("i4 shadow: no active prefill task");
    task.shadow->add(L, n, sums);
}

void Engine::Impl::stage_ffn_impl(unsigned L, std::size_t n, float* out, const mmoe::I4Layer* prefill_i4,
                    mmoe::PrefillFakeq fakeq_a4) {
    {
        const bool f32 = fp32_prefill && !gemv;  // FP32 prefill identity
        const Layer& y = layers[L];
        const bool lin_opt = gemv && linears_opt && n <= kMaxStepRows;
        // W4A8 layers run the unfused IU4 path (two A4 planes per GEMM); every other layer keeps the prompt's chain.
        const unsigned a8 = prefill_i4 != nullptr && i4_a8_layers.test(L) ? i4_a8 : 0U;
        const bool i4_chain = pf_i4_chain && a8 == 0U;
        const bool moe_marks = y.moe && moe_opt && !gemv && !f32;
        if (tl && !moe_marks) tl->mark(y.moe ? "moe" : "dense-mlp", true);
        if (!y.moe) {
            if (f32) {
                f32_mlp(y.rdense, hn, n, kDenseLocal, out);
            } else if (lin_opt) {
                const mmoe::LinearJob gu[2] = {{y.rdense.gate, hn, kHidden, big1, kDenseLocal},
                                               {y.rdense.up, hn, kHidden, big2, kDenseLocal}};
                if (lin_sched_safe) mmoe::enqueue_linears_scheduled(gu, 2, static_cast<unsigned>(n), lin_ws, nullptr);
                else mmoe::enqueue_linears(gu, 2, static_cast<unsigned>(n), lin_ws, nullptr);
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, swiglu_kernel, dim3(grid(n * kDenseLocal)), dim3(256), 0, nullptr, big1, big2, big1, n * kDenseLocal);
                const mmoe::LinearJob dn{y.rdense.down, big1, kDenseLocal, out, kHidden};
                if (xb_pt.flag != nullptr && out == xb_tx) {  // STRIX_MM_XB_PUBLISH
                    mmoe::enqueue_linears_publish(&dn, 1, static_cast<unsigned>(n), lin_ws, nullptr, xb_pt, false);
                    xb_published = true;
                } else if (lin_sched_safe) {
                    mmoe::enqueue_linears_scheduled(&dn, 1, static_cast<unsigned>(n), lin_ws, nullptr);
                } else {
                    mmoe::enqueue_linears(&dn, 1, static_cast<unsigned>(n), lin_ws, nullptr);
                }
            } else if (const mmoe::PrefillDenseJob gu[2] = {{y.rdense.gate, big1}, {y.rdense.up, big2}},
                       dn[1] = {{y.rdense.down, out}};
                       (!gemv && dense_mlp(n, gu, dn)) ||
                       (gemv && wide_batched_decode_allowed && n > kMaxStepRows && pf_ws != nullptr && dense_available(n, gu) && dense_available(n, dn))) {  // STRIX_MM_PF_DENSE_MLP / wide decode
                mmoe::enqueue_prefill_dense(gu, 2, hn, static_cast<unsigned>(n), pf_ws, pf_ws_bytes, nullptr);
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, swiglu_kernel, dim3(grid(n * kDenseLocal)), dim3(256), 0, nullptr, big1, big2, big1, n * kDenseLocal);
                mmoe::enqueue_prefill_dense(dn, 1, big1, static_cast<unsigned>(n), pf_ws, pf_ws_bytes, nullptr);
                if (!gemv && pf_dense_mlp && n == kDenseORows) ++pf_dense_mlp_calls;
            } else {
                run_mlp(y.dense, hn, n, kDenseLocal, out);
            }
        } else if (moe_opt && gemv && n <= kMaxStepRows) {  // decode <= 8 rows: router + experts + shared + combine, 4 launches, no host sync
            mmoe::MoeView mv;
            mv.rows = static_cast<std::uint32_t>(n);
            mv.y = hn;
            mv.router_w = y.wr;
            mv.bias = y.wb;
            mv.experts = y.experts_raw_d;
            mv.shared = y.shared_raw;
            mv.out = out;
            mv.ws = moe_ws;
            if (tracing()) mv.ids = trace_ids_d + (std::size_t{L} * opt.step_rows + step_row) * kTopE;  // optional output only
            if (xb_pt.flag != nullptr && out == xb_tx) {  // STRIX_MM_XB_PUBLISH: the down/combine launch publishes
                mv.pub = xb_pt;
                xb_published = true;
                if (xb_split_ask && mmoe::moe_split_supported(static_cast<unsigned>(n))) {  // split frame: down + combine per half
                    mv.split = true;
                    mv.pub_head = xb_head_pt;
                    xb_split = true;
                }
            }
            if (strix::moe_core::route_tap_active()) {
                // Route tap (opt-in diagnostic): the fused decode router has no hook, so a first pass writes this call's
                // ids and weights to scratch (no publish, same router bits), the tap records / replays / nudges them,
                // and the real pass runs on them as controlled routes. Pass 1's out is fully overwritten by pass 2.
                if (route_tap_ids_d == nullptr) {
                    route_tap_ids_d = dalloc<std::uint32_t>(std::size_t{kMaxStepRows} * kTopE);
                    route_tap_w_d = dalloc<float>(std::size_t{kMaxStepRows} * kTopE);
                }
                mmoe::MoeView probe = mv;
                probe.pub = {};
                probe.pub_head = {};
                probe.split = false;
                probe.ids = route_tap_ids_d;
                probe.weights = route_tap_w_d;
                mmoe::enqueue_moe(probe, nullptr);
                strix::moe_core::route_tap(L, static_cast<std::uint32_t>(n), kTopE, kExperts, route_tap_ids_d, route_tap_w_d, nullptr);
                mv.controlled_ids = route_tap_ids_d;
                mv.controlled_weights = route_tap_w_d;
            }
            mmoe::enqueue_moe(mv, nullptr);
        } else if (f32) {  // prefill in the FP32 identity: host routes, grouped experts + shared, fixed-order combine
            hip_ok(hipMemcpyAsync(route_h, route_d, n * kTopE * 8, hipMemcpyDeviceToHost, nullptr), "routes");
            hip_ok(hipStreamSynchronize(nullptr), "routes");
            f32_jobs_used = 0;
            lap(prof.route_host);
            f32_moe(y, n, out);
        } else if (w4a4.runs(L, n) && moe_opt && !gemv && !f32 && prefill_i4 == nullptr &&
                   fakeq_a4 == mmoe::PrefillFakeq::environment) {
            // STRIX_MOE_EXPERT_GEMM=w4a4: routed + shared experts on the rotated W4A4 body, the model's combine order (ascending id,
            // fma, + shared). The incumbent prefill call cannot run the shared expert alone (its planner always plans the four
            // routed pairs of a row), so the shared expert is a one-expert bank of the same body, as in the FAST_I4 chain.
            // Steps are built at load (setup_w4a4); the codes are encoded once per layer and reused by the next chunk of a
            // layer-major group (exl3_rot::CodesResidency, same bytes). The timeline records the encode and the pass as
            // their own spans (before, their GPU time fell between recorded intervals and read as gpu-idle).
            auto& st = w4a4_state;
            if (!st.pass.ready()) hip_ok(st.pass.create(opt.max_rows, kExpertLocal), "w4a4 buffers");
            const auto& routed_l = w4a4_layer(st.routed, L, y.experts_raw.data(), kExperts);
            const auto& shared_l = w4a4_layer(st.shared, L, &y.shared_raw, 1U);
            if (tl) tl->mark("moe-w4a4-encode", true);
            bool encoded = false;
            hip_ok(st.pass.encode(routed_l, shared_l, nullptr, &encoded), "w4a4 layer codes");
            if (tl) tl->mark("moe-w4a4-encode", false);
            ++(encoded ? w4a4_encodes : w4a4_reuses);
            if (tl) tl->mark("moe", true);
            hip_ok(st.pass.run(routed_l, shared_l, route_d, static_cast<unsigned>(n), strix::moe_core::routed_iu4a4::F32Rows{hn, kHidden},
                               W4a4Swiglu{}, nullptr, 0U, out, nullptr),
                   "w4a4 routed pass");
            if (tl) tl->mark("moe", false);
            strix::route::launched(strix::route::Product::moe, strix::route::Family::iu4, n);
        } else if (moe_opt && !pf_table_stats && (prefill_i4 == nullptr || (i4_scope == fast_i4::Scope::all && i4_chain)) && mmoe::prefill_moe_device_plan(static_cast<std::uint32_t>(n))) {
            // prefill, device plan (default): routes stay on the device, the shared moe_core planner builds the
            // tables on the stream; no host sync per MoE layer. Same bits as the host plan below
            // (STRIX_MMX_PF_PLAN=host, or profiling / STRIX_MM_PF_TABLE_STATS, which measure the host plan).
            mmoe::PrefillMoeDeviceView pv;
            pv.rows = static_cast<std::uint32_t>(n);
            pv.y = hn;
            pv.routes = route_d;
            pv.i4 = prefill_i4;
            pv.i4_all = i4_scope == fast_i4::Scope::all;
            pv.i4_chain = pf_i4_chain;
            pv.fakeq_a4 = fakeq_a4;
            pv.experts = y.experts_raw_d;
            pv.shared = y.shared_raw;
            pv.out = out;
            struct TimelineMoe {
                bool on;
                ~TimelineMoe() { if (on) mmoe::set_prefill_marker(nullptr, nullptr); }
            } timeline_moe{tl != nullptr};
            if (tl) mmoe::set_prefill_marker(PrefillTimeline::moe_mark, tl);
            mmoe::enqueue_prefill_moe_device(pv, pf_ws, pf_ws_bytes, nullptr);
        } else if (moe_opt) {  // prefill / gate: grouped launches with the G4 strix_gemm identity
            hip_ok(hipMemcpyAsync(route_h, route_d, n * kTopE * 8, hipMemcpyDeviceToHost, nullptr), "routes");
            hip_ok(hipStreamSynchronize(nullptr), "routes");
            const auto table_host_start = pf_table_stats ? Clock::now() : Clock::time_point{};
            if (pf_active) pf->check();  // a failed exchange released the stream with garbage: never plan from it
            lap(prof.route_host);
            if (profiling) {
                std::array<std::uint32_t, kExperts> cnt_e{};
                for (std::size_t i = 0; i < n * kTopE; ++i) ++cnt_e[route_h[i] % kExperts];
                for (const auto c : cnt_e)
                    ++prof.rows_per_expert[c == 0 ? 0U : c <= 8 ? 1U : c <= 16 ? 2U : c <= 32 ? 3U : c <= 64 ? 4U : c <= 128 ? 5U : c <= 256 ? 6U : 7U];
            }
            mmoe::PrefillMoeView pv;
            pv.rows = static_cast<std::uint32_t>(n);
            pv.y = hn;
            pv.ids = route_h;
            pv.weights = reinterpret_cast<const float*>(route_h + n * kTopE);
            pv.experts = y.experts_raw.data();
            pv.shared = y.shared_raw;
            pv.out = out;
            pv.i4 = prefill_i4;
            pv.i4_all = i4_scope == fast_i4::Scope::all;
            pv.i4_chain = i4_chain;
            pv.i4_a8 = a8;
            pv.fakeq_a4 = fakeq_a4;
            // The module markers are host callbacks: record one interval
            // from its first launch to combine, excluding host planning.
            struct TimelineMoe {
                bool on;
                ~TimelineMoe() { if (on) mmoe::set_prefill_marker(nullptr, nullptr); }
            } timeline_moe{tl != nullptr};
            if (tl) mmoe::set_prefill_marker(PrefillTimeline::moe_mark, tl);
            mmoe::enqueue_prefill_moe(pv, pf_ws, pf_ws_bytes, nullptr);
            if (pf_table_stats) {
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - table_host_start).count();
                ++pf_table_calls;
                pf_table_host_ms += ms;
                std::printf("rank %u pf-table-host: call %llu rows %zu route-sync-to-last-launch %.3f ms total %.3f ms\n",
                            opt.rank, static_cast<unsigned long long>(pf_table_calls), n, ms, pf_table_host_ms);
            }
        } else {
            if (shared_first) {  // the shared expert runs while the host waits for the routes and packs them
                hip_ok(hipEventRecord(routes_ready, nullptr), "routes event");
                run_mlp(y.shared, hn, n, kExpertLocal, xs);
                hip_ok(hipStreamWaitEvent(route_stream, routes_ready, 0), "routes wait");
                hip_ok(hipMemcpyAsync(route_h, route_d, n * kTopE * 8, hipMemcpyDeviceToHost, route_stream), "routes");
                hip_ok(hipStreamSynchronize(route_stream), "routes");
            } else {
                hip_ok(hipMemcpyAsync(route_h, route_d, n * kTopE * 8, hipMemcpyDeviceToHost, nullptr), "routes");
                hip_ok(hipStreamSynchronize(nullptr), "routes");
            }
            if (pf_active) pf->check();  // never plan from routes of a failed exchange
            const std::uint32_t* ids = route_h;
            const std::uint32_t* w4 = route_h + n * kTopE;  // float bits
            std::array<std::uint32_t, kExperts + 1> first{};
            for (std::size_t i = 0; i < n * kTopE; ++i) ++first[ids[i] + 1];
            for (unsigned e = 0; e < kExperts; ++e) first[e + 1] += first[e];
            std::array<std::uint32_t, kExperts> fill = {};
            for (std::size_t t = 0; t < n; ++t)  // rows of each expert in ascending row order, as G4
                for (unsigned i = 0; i < kTopE; ++i) {
                    const std::uint32_t e = ids[t * kTopE + i], at = first[e] + fill[e]++;
                    pack_h[at] = static_cast<std::uint32_t>(t);
                    pack_h[n * kTopE + at] = w4[t * kTopE + i];
                }
            hip_ok(hipMemcpyAsync(pack_d, pack_h, n * kTopE * 8, hipMemcpyHostToDevice, nullptr), "route pack");
            lap(prof.route_host);
            hip_ok(hipMemsetAsync(out, 0, n * kHidden * 4, nullptr), "zero part");
            for (unsigned e = 0; e < kExperts; ++e) {  // ascending expert id per token (batch invariance)
                const std::size_t m = first[e + 1] - first[e];
                if (m == 0) continue;
                const std::uint32_t* rows_e = pack_d + first[e];
                const float* wts_e = reinterpret_cast<const float*>(pack_d + n * kTopE + first[e]);
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gather_kernel, dim3(static_cast<unsigned>(m)), dim3(256), 0, nullptr, hn, rows_e, xe, kHidden);
                run_mlp(y.experts[e], xe, m, kExpertLocal, ye);
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, scatter_add_kernel, dim3(static_cast<unsigned>(m)), dim3(256), 0, nullptr, ye, rows_e, wts_e, out, kHidden);
            }
            if (!shared_first) run_mlp(y.shared, hn, n, kExpertLocal, xs);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, add_kernel, dim3(grid(n * kHidden)), dim3(256), 0, nullptr, out, xs, n * kHidden);
        }
        if (tl && !moe_marks) tl->mark(y.moe ? "moe" : "dense-mlp", false);
        lap(y.moe ? prof.ffn : prof.dense);
        tmark(tmark_at(L, 4));
    }
}

// One grouped small-M SP4 launch over `count` projections of the same input (<= 8 rows, FP16 group-scale form).
void Engine::Impl::sp4_launch(const float* x, unsigned width, unsigned rows, std::span<const strix::core::ResidentRowProjection> pr,
                hipStream_t stream) {
    const auto st = strix::core::enqueue_resident_q8_weight_projections<4>(x, width, rows, pr, stream,
                                                                    strix::core::LowBitArithmetic::f16_group_scale);
    if (st != hipSuccess) throw std::runtime_error("decode sp4: launch refused (geometry or alignment)");
}

void Engine::Impl::sp4_qkv(const Sp4Layer& s, const float* x, unsigned rows, float* qo, float* ko, float* vo) {
    const strix::core::ResidentRowProjection pr[3] = {{s.q, kQLocal, qo}, {s.k, kKVLocal, ko}, {s.v, kKVLocal, vo}};
    sp4_launch(x, kHidden, rows, pr);
}

void Engine::Impl::sp4_one(const strix::weight::ResidentMatrixView& m, unsigned outputs, const float* x, unsigned rows, float* out,
             hipStream_t stream) {
    const strix::core::ResidentRowProjection pr[1] = {{m, outputs, out}};
    sp4_launch(x, static_cast<unsigned>(m.columns), rows, pr, stream);
}

// The same head tiles write the target's scratch or the drafter's block-major logits.
void Engine::Impl::enqueue_head_tiles(const float* rows_in, std::size_t n, float* out,
                                      std::size_t tile_rows, hipStream_t stream,
                                      ::strix::weight::hybrid_rot_lut::Pass pass) {
    // Wide decode (C16/C64, n > 8): under FAST/TURBO execute the LM head once across all n rows instead of re-reading
    // weights per 8-row tile. Under EXACT/quality/baseline stay on <= 8-row decode GEMV tiles.
    if (!sp4_head_on && wide_batched_decode_allowed && n > kMaxStepRows && tile_rows >= n) {
        if (hybrid_head_rows(rows_in, n, out, pass, stream)) return;
        lib.mm(head, rows_in, out, n, false, stream);
        return;
    }
    strix::serve::for_each_row_tile(static_cast<unsigned>(n), static_cast<unsigned>(tile_rows),
                                    [&](unsigned first, unsigned count) {
        const auto* x = rows_in + std::size_t{first} * kHidden;
        auto* y = out + std::size_t{first} * vn;
        if (hybrid_head_rows(x, count, y, pass, stream)) return;
        if (sp4_head_on) sp4_one(sp4_head, static_cast<unsigned>(vn), x, count, y, stream);
        else lib.mm(head, x, y, count, true, stream);
    });
}

void Engine::Impl::head_decode(const float* rows_in, std::size_t n, ::strix::weight::hybrid_rot_lut::Pass pass) {
    const auto enqueue = [&](hipStream_t stream) {
        const std::size_t tile = (!sp4_head_on && wide_batched_decode_allowed && n > kMaxStepRows) ? n : kMaxStepRows;
        enqueue_head_tiles(rows_in, n, logits, tile, stream, pass);
    };
    // One graph per head call of at most one step of rows; a wider call runs its slices eagerly.
    if (gemv && !profiling && !tracing() && !mom_on && n <= kMaxStepRows && ::strix::serve::forward_graphs_enabled()) {
        if (!head_capture_stream) {
            try { head_capture_stream.emplace(); }
            catch (const std::runtime_error&) { (void)hipGetLastError(); }
        }
        if (head_capture_stream) {
            const HeadBinding key{rows_in, lib.workspace_generation(), n, sp4_head_on, pass};
            const auto recording = head_capture_stream->get();
            if (head_graphs.try_launch_on(key, recording, nullptr, [&] { enqueue(recording); })) return;
        }
    }
    enqueue(nullptr);
}

// Head on `n` rows of hn (this rank's vocabulary half), then the global argmax of each row through the shared
// split-vocabulary pair contract (strix/head_argmax.hpp: first max, rank 0 wins ties): one exchange of one PairWord
// per row. A non-finite logit on either rank fails the row on BOTH ranks after the exchange (the rank that saw it no
// longer throws first and leaves the peer waiting in the exchange).
std::vector<std::uint32_t> Engine::Impl::head_argmax(const float* rows_in, std::size_t n) {
    namespace ha = strix::head_argmax;
    mark();
    head_decode(rows_in, n, ::strix::weight::hybrid_rot_lut::Pass::decode);
    std::vector<float> lg(n * vn);
    hip_ok(hipMemcpy(lg.data(), logits, lg.size() * 4, hipMemcpyDeviceToHost), "logits");
    std::vector<ha::PairWord> mine(n), theirs(n);
    const std::uint32_t id0 = opt.rank == 0 ? 0U : static_cast<std::uint32_t>(kVocabPad);
    for (std::size_t r = 0; r < n; ++r)
        mine[r] = ha::pair_word(ha::reference(std::span<const float>(lg.data() + r * vn, vn), id0));
    hip_ok(hipMemcpy(am_local, mine.data(), n * sizeof(ha::PairWord), hipMemcpyHostToDevice), "am");
    dist::Tag tag;
    tag.kind = static_cast<std::uint32_t>(dist::TagKind::argmax);
    tag.layer = kLayers;
    tag.request = calls;
    comm.set_next_direct_hint(0);
    comm.exchange(nullptr, am_local, am_remote, n * sizeof(ha::PairWord), tag);
    hip_ok(hipMemcpy(theirs.data(), am_remote, n * sizeof(ha::PairWord), hipMemcpyDeviceToHost), "am r");
    std::vector<std::uint32_t> out(n);
    for (std::size_t r = 0; r < n; ++r) {
        out[r] = opt.rank == 0 ? ha::pair_pick(mine[r], theirs[r]) : ha::pair_pick(theirs[r], mine[r]);
        if (out[r] == ha::kNone) throw std::runtime_error("non-finite logits");
    }
    lap(prof.head);
    return out;
}

// The same pick over n <= kMaxStepRows contiguous rows (the decode step's head form): the members of a multi-slot
// prefill; `logits` then holds their score rows in order (sampling reads them like a step's rows).
std::vector<std::uint32_t> Engine::Impl::head_pick_rows(const float* rows_in, std::size_t n) {
    if (n == 0 || n > kMaxStepRows) throw std::invalid_argument("head pick: 1..8 rows");
    if (xf == nullptr || !xfer_on) return head_argmax(rows_in, n);
    if (comm.device_exchange()) comm.release_transport(nullptr);
    mark();
    head_decode(rows_in, n, ::strix::weight::hybrid_rot_lut::Pass::decode);
    mx::argmax_exchange(*xf, logits, static_cast<unsigned>(n), static_cast<unsigned>(vn), static_cast<unsigned>(vn),
                        opt.rank == 0 ? 0U : static_cast<std::uint32_t>(kVocabPad), calls, out_ids_d);
    std::vector<std::uint32_t> ids(n);
    hip_ok(hipMemcpy(ids.data(), out_ids_d, n * sizeof(std::uint32_t), hipMemcpyDeviceToHost), "id");
    xf->drain();
    for (const auto id : ids)
        if (id == mx::kNonFinite) throw std::runtime_error("non-finite logits");
    lap(prof.head);
    return ids;
}

void Engine::Impl::update_step_tables(std::span<const Row> rows) {
    const auto n = rows.size();
    if (n <= kMaxStepRows) {
        const auto layout = route::step_layout(rows);
        step_seqs = layout.seqs;
        step_rows_per_seq = layout.rows_per_seq;
        if (!attn_fused || step_seqs == 0U) return;
        bool same = tab_valid && tab_seqs == step_seqs;
        for (std::size_t i = 0; same && i < step_seqs; ++i) same = tab_slots[i] == rows[i].slot;
        if (!same) {
            tab_valid = false;
            hip_ok(hipEventSynchronize(tab_free), "cache table free");
            fill_step_table(0U, rows, step_seqs);
            upload_step_tables(1U);
            for (std::size_t i = 0; i < step_seqs; ++i) tab_slots[i] = rows[i].slot;
            tab_seqs = step_seqs;
            tab_valid = true;
        }
    } else {
        // A single causal window can use successive tiles. Attention writes each tile's KV before the next tile reads it.
        // Multi-slot passes keep their existing slot boundaries.
        if (opt.slots == 1U) {
            for (std::size_t offset = 0; offset < n; offset += kMaxStepRows) {
                const auto count = std::min<std::size_t>(kMaxStepRows, n - offset);
                decode_tiles.push_back({offset, count, route::step_layout(rows.subspan(offset, count))});
            }
        } else {
            std::vector<strix::session::SlotRows> windows;
            windows.reserve(std::min<std::size_t>(n, opt.slots));
            for (const auto& row : rows) {
                if (windows.empty() || windows.back().slot != row.slot) windows.push_back({row.slot, 0U});
                ++windows.back().rows;
            }
            if (windows.size() > opt.slots) throw std::invalid_argument("MiniMax wide step requires grouped slot rows");
            strix::serve::for_each_slot_pass(windows, kMaxStepRows, [&](std::size_t, std::size_t,
                                                                       std::size_t offset, std::size_t count) {
                decode_tiles.push_back({offset, count, route::step_layout(rows.subspan(offset, count))});
            });
        }
        if (decode_tiles.size() > decode_table_tiles()) throw std::logic_error("MiniMax decode tiles exceed table capacity");
        if (!attn_fused) return;
        tab_valid = false;
        hip_ok(hipEventSynchronize(tab_free), "cache table free");
        for (std::size_t i = 0; i < decode_tiles.size(); ++i) {
            const auto& tile = decode_tiles[i];
            fill_step_table(i, rows.subspan(tile.first, tile.rows), tile.layout.seqs);
        }
        upload_step_tables(decode_tiles.size());
    }
    for (std::size_t i = 0; i < n; ++i) {
        hip_ok(hipMemcpyAsync(step_rope + i, d_rope + rows[i].pos, sizeof(msa::RopeRow), hipMemcpyDeviceToDevice, nullptr), "rope");
        hip_ok(hipMemcpyAsync(step_pos + i, d_pos + rows[i].pos, sizeof(std::uint64_t), hipMemcpyDeviceToDevice, nullptr), "pos");
    }
}

void Engine::Impl::fill_step_table(std::size_t tile, std::span<const Row> rows, unsigned seqs) {
    for (unsigned layer = 0; layer < kLayers; ++layer)
        for (std::size_t i = 0; i < seqs; ++i) {
            auto** t = cache_tab_h + cache_table_offset(tile, layer);
            t[i] = cache_rows(kv::key, rows[i].slot, layer);
            t[kMaxStepRows + i] = cache_rows(kv::value, rows[i].slot, layer);
            t[2U * kMaxStepRows + i] = cache_rows(kv::index_key, rows[i].slot, layer);
        }
}

void Engine::Impl::upload_step_tables(std::size_t tiles) {
    hip_ok(hipMemcpyAsync(cache_tab_d, cache_tab_h, cache_table_offset(tiles) * sizeof(void*),
                          hipMemcpyHostToDevice, nullptr), "cache table");
    hip_ok(hipEventRecord(tab_free, nullptr), "cache table event");
}

std::vector<std::uint32_t> Engine::Impl::step(std::span<const Row> rows, const pair::TpBinding* stage, std::span<float> seam) {
    if (parked.open && !child_bank) throw std::logic_error("step: parked bank must remain frozen");
    const std::size_t n = rows.size();
    if (n == 0 || n > opt.step_rows) throw std::invalid_argument("step: target row capacity");
    pair::check_tp_step(stage, resident, n, 2U * kHidden, seam.size());
    if (stage) {
        no_task("grouped step");
        if (tracing() || taps_on) throw std::invalid_argument("grouped step needs tracing and draft taps off");
    }
    if (n > kMaxStepRows && (!linears_opt || !moe_opt || strix::moe_core::route_tap_active()))
        throw std::invalid_argument("MiniMax wide step requires the packed decode bodies");
    std::vector<std::uint32_t> toks(n);
    for (std::size_t r = 0; r < n; ++r) {
        if (rows[r].slot >= opt.slots || rows[r].pos >= opt.capacity) throw std::invalid_argument("step: bad row");
        if ((task.open && rows[r].slot == task.slot) || (parked.open && rows[r].slot == parked.slot)) throw std::logic_error("step: the slot of the open prefill");
        // Rows of one slot: consecutive ascending positions (verify window). The per-row K1-K4 loop below writes row
        // r's KV before its attention and after the earlier rows', so each row sees exactly its causal prefix.
        for (std::size_t s = r; s-- > 0;)
            if (rows[s].slot == rows[r].slot) {
                if (rows[r].pos != rows[s].pos + 1) throw std::invalid_argument("step: rows of one slot must be consecutive");
                break;
            }
        toks[r] = rows[r].token;
    }
    gemv = true;
    // Decide from this step, not gemv left by the preceding prefill.
    if (use_xfer() && comm.device_exchange()) comm.release_transport(nullptr);
    struct RetireTiles {
        Impl& self;
        ~RetireTiles() {
            self.decode_tiles.clear();
            self.step_tile = self.step_row = 0U;
        }
    } tile_owner{*this};
    update_step_tables(rows);
    const bool ahead = !stage && n <= kMaxStepRows && use_xfer() && xf->options().run_ahead_jobs != 0U && moe_opt && !pf_active &&
                       !profiling && !tracing() && !mom_on && !strix::moe_core::route_tap_active();
    auto enqueue_embed = [&] { embed_rows(toks.data(), n, ahead); };
    auto enqueue_layers = [&] { layers_forward(n, rows, 0, 0, kLayers); };
    auto enqueue_head = [&] {
        mark();
        head_decode(hn, n, ::strix::weight::hybrid_rot_lut::Pass::decode);
        mx::argmax_exchange(*xf, logits, static_cast<unsigned>(n), static_cast<unsigned>(vn), static_cast<unsigned>(vn),
                            opt.rank == 0 ? 0U : static_cast<std::uint32_t>(kVocabPad), calls, out_ids_d);
    };
    if (stage) {
        if (stage->layer_begin == 0U) {
            enqueue_embed();
        } else {
            const auto residual = seam.first(n * kHidden);
            const auto normalized = seam.subspan(residual.size());
            hip_ok(hipMemcpy(h, residual.data(), residual.size_bytes(), hipMemcpyHostToDevice), "grouped residual in");
            hip_ok(hipMemcpy(hn, normalized.data(), normalized.size_bytes(), hipMemcpyHostToDevice), "grouped norm in");
        }
        layers_range(n, rows, 0, 0, stage->layer_begin, stage->layer_end);
        if (!stage->head) {
            const auto residual = seam.first(n * kHidden);
            const auto normalized = seam.subspan(residual.size());
            hip_ok(hipMemcpy(residual.data(), h, residual.size_bytes(), hipMemcpyDeviceToHost), "grouped residual out");
            hip_ok(hipMemcpy(normalized.data(), hn, normalized.size_bytes(), hipMemcpyDeviceToHost), "grouped norm out");
            if (use_xfer()) xf->drain();
            settle_decode_join(true);  // no head on this stage: agree the verdict explicitly
            ++calls;
            ++prof.calls;
            return {};
        }
    } else if (ahead) {
        // Retire host staging before handing the launch array to its worker.
        hip_ok(hipEventSynchronize(tok_free), "token staging free");
        const bool first = !run_ahead;
        if (first) run_ahead.emplace();
        run_ahead->submit_and_retire(enqueue_embed, enqueue_layers, enqueue_head);
        if (first) std::fprintf(stderr, "minimax hip run-ahead active rank=%u\n", opt.rank);
    } else {
        enqueue_embed();
        enqueue_layers();
    }
    std::vector<std::uint32_t> out;
    // Run-ahead has retired its enqueue workers. Index and JIT producers
    // are joined by their consumers. The independent warm stream needs a wait.
    const bool event_step = ahead && step_event && xf->options().stream == nullptr;
    if (use_xfer()) {  // head + GPU argmax candidates + pick through the module; retire the reply here
        if (!ahead) enqueue_head();
        out.resize(n);
        tmark(tmark_at(kLayers, 0));
        if (event_step) {
            if (xb_warm_stream) {
                hip_ok(hipEventRecord(warm_done, xb_warm_stream), "warm done");
                hip_ok(hipStreamWaitEvent(nullptr, warm_done, 0), "step wait warm");
            }
            // Reuse pinned input staging only after its H2D on this stream.
            // Re-record its lifetime guard before any fallible transport drain.
            hip_ok(hipMemcpyAsync(tok_h, out_ids_d, n * sizeof(*tok_h), hipMemcpyDeviceToHost, nullptr), "ids");
            const auto recorded = hipEventRecord(tok_free, nullptr);
            if (recorded != hipSuccess) {
                hip_ok(hipStreamSynchronize(nullptr), "retire ids staging");
                hip_ok(recorded, "step event");
            }
            hip_ok(hipEventSynchronize(tok_free), "step");
            std::memcpy(out.data(), tok_h, n * sizeof(*tok_h));
        } else {
            hip_ok(hipMemcpy(out.data(), out_ids_d, n * 4, hipMemcpyDeviceToHost), "ids");
        }
        xf->drain();
        for (auto t : out)
            if (t == mx::kNonFinite) throw std::runtime_error("non-finite logits");
        lap(prof.head);
    } else {
        out = head_argmax(hn, n);
        tmark(tmark_at(kLayers, 0));
    }
    if (!event_step) hip_ok(hipDeviceSynchronize(), "step");
    settle_decode_join(false);  // the shared argmax already stopped both ranks on a non-finite join
    if (tracing()) read_trace(n);
    ++calls;
    ++prof.calls;
    return out;
}

std::vector<std::uint32_t> Engine::step_group(std::span<const Row> rows, const pair::TpBinding& stage, std::span<float> seam) {
    return impl_->step(rows, &stage, seam);
}

std::vector<float> Engine::Impl::gate_residual(std::span<const std::uint32_t> toks, unsigned n_layers) {
    no_task("gate");
    const std::size_t T = toks.size();
    if (T > opt.max_rows || T > opt.capacity || n_layers == 0 || n_layers > kLayers) throw std::invalid_argument("gate: bad size");
    gemv = false;
    embed_rows(toks.data(), T);
    layers_forward(T, {}, 0, 0, n_layers);
    ++calls;
    std::vector<float> out(T * kHidden);
    hip_ok(hipMemcpy(out.data(), h, out.size() * 4, hipMemcpyDeviceToHost), "gate residual");
    return out;
}

}  // namespace strix::minimax::engine
