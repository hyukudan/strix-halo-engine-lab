#include "engine_impl.hpp"

namespace strix::glm::engine {

// Prefill router logits of `rows` rows starting at engine row `row0`: the exact R1 chains (dense_rows), or the FAST
// product on the shared WMMA core (glm-pf-router-wmma-v1, opt-in; D::route after it is unchanged).
void Engine::Impl::pf_router(const float* x, const MoeLayerWeights& w, float* log, unsigned rows, std::size_t row0, hipStream_t s) {
    if (rflags != nullptr && glm::pf::router_wmma::supported(rows))
        glm::pf::router_wmma::logits(x, w.router, log, rows, rflags + row0, s);
    else
        glm::pf::dense_rows(x, w.router, D::WType::F16, kHidden, 0, kExperts, log, rows, s);
}

// TP2 SP island: residual/mHC/norm are owner-local, column/head/K-half work
// still consumes every row. Pipeline halves each contain both owners, so
// their independently queued RS/AG can overlap the other half's column work.
// [l0, l1): a layer range of the piece (prefill units). Every range drains tile B's deferred reduce-scatter
// before it returns (no collective in flight) and starts as layer 0 does; the fused-norm carry (normed, hrr) and
// the residual X persist between ranges; the last row's residual is materialized after the piece's last layer.
// Same kernels on the same rows in the same per-tile order as the unbroken pass: bits independent of the cut.
void Engine::Impl::layers_forward_seqpar(std::span<const Row> rows, unsigned n_layers, unsigned l0, unsigned l1) {
    const unsigned R = static_cast<unsigned>(rows.size());
    const unsigned tiles = xfer::seqpar_tiles(R, opt.pf_pipeline);
    const unsigned block = opt.pf_pipeline == 2 ? R / 2U : R;
    std::array<float*, 2> tile_x{X, X}, tile_out{X2, X2};
    if (!pf->supports_pipeline() || layer_dump != nullptr || null_layer >= 0)
        throw std::logic_error("glm seqpar: requires row-invariant chunked prefill without diagnostic mutation hooks");
    // No two progress owners may borrow the transport at once. CRC/seal and
    // device consumers retire before entry and before the unchanged head.
    xch->complete(stream);
    hip_ok(hipStreamSynchronize(stream), "seqpar entry");
    if (!seqpar_xch) throw std::logic_error("glm seqpar: channel must be admitted by set_prefill before execution");
    if (comm && comm->device_exchange()) comm->release_transport(stream);
    seqpar_xch->begin_wire();  // clears any count a failed earlier range left (serving keeps the engine)
    const bool fuse = opt.pf_pipeline == 2 && glm::pf::hc_expand_norm_enabled();
    const bool joint_moe = tiles == 2 && glm::pf::aux::enabled("STRIX_GLM_PF_JOINT_MOE") &&
                           !pf->moe_by_row();
    float* const sp_xn = seqpar_xch->normalized(); // coherent direct AG consumer
    const bool mixnorm = glm::pf::hc_mix_norm_enabled();
    std::array<bool, 2>& normed = seqpar_normed;
    if (l0 == 0) normed = {};
    auto pre = [&](unsigned i, const HcSite& site, const std::uint16_t* norm) {
        const auto half_stream = seqpar_xch->compute(i);
        const auto tile = xfer::seqpar_tile(R, opt.pf_pipeline, i);
        const auto own = xfer::seqpar_owner(tile, opt.rank);
        const std::size_t q = own.first, hidden_offset = own.elements(), residual_offset = own.elements(kHc * kHidden);
        float* local = tile_x[i] + residual_offset;
        if (normed[i]) {
            if (mixnorm)
                glm::pf::hc_pre_rows_normed(local, site.fn, site.base, site.scale, hrr + q, hz + q * kHcMix,
                                            mix + q * kHcMix, norm, sp_xn + hidden_offset, own.count, half_stream, hc_projection(site));
            else
                glm::pf::hc_pre_rows_normed(local, site.fn, site.base, site.scale, hrr + q, hz + q * kHcMix,
                                            mix + q * kHcMix, xc + hidden_offset, own.count, half_stream, hc_projection(site));
        } else if (mixnorm) {
            glm::pf::hc_pre_rows_v2(local, site.fn, site.base, site.scale, F + residual_offset, hz + q * kHcMix,
                                   mix + q * kHcMix, norm, sp_xn + hidden_offset, own.count, half_stream, hc_projection(site));
        } else {
            glm::pf::hc_pre_rows(local, site.fn, site.base, site.scale, F + residual_offset, hz + q * kHcMix,
                                mix + q * kHcMix, xc + hidden_offset, own.count, half_stream, hc_projection(site));
        }
        if (!mixnorm)
            D::GlmNorm::run(xc + hidden_offset, norm, D::WType::BF16, kHidden, kEps, sp_xn + hidden_offset, own.count, half_stream);
        normed[i] = false;
        // Restore all rows before KDA recurrence, MLA/KV writes, router or
        // any TP column projection. Absolute positions/cache layouts stay intact.
        seqpar_xch->start_gather(sp_xn, tile, i, half_stream, seqpar_xch->layer_format());
    };
    auto post = [&](unsigned i) {
        const auto half_stream = seqpar_xch->compute(i);
        const float* peer = seqpar_xch->finish_reduce_scatter(i, half_stream);
        const auto own = xfer::seqpar_owner(xfer::seqpar_tile(R, opt.pf_pipeline, i), opt.rank);
        const std::size_t q = own.first, hidden_offset = own.elements(), residual_offset = own.elements(kHc * kHidden);
        if (fuse && !glm::pf::hc_expand_norm_split()) {
            const float* local = part + hidden_offset;
            // Reuse the existing mHC input path: rank-ordered FP32 sum on
            // load, followed by the unchanged expand/norm expressions.
            glm::pf::hc_sum_expand_norm_rows(tile_x[i] + residual_offset, mix + q * kHcMix,
                                             opt.rank == 0 ? local : peer, opt.rank == 0 ? peer : local,
                                             tile_out[i] + residual_offset, hrr + q, flag, own.count, half_stream);
        } else {
            xfer::post_expand(tile_x[i] + residual_offset, mix + q * kHcMix, part + hidden_offset,
                              peer, xfer::RxView{}, opt.rank, tile_out[i] + residual_offset, flag, own.count, half_stream);
            if (fuse) glm::pf::hc_norm_factor_rows(tile_out[i] + residual_offset, hrr + q, own.count, half_stream);
        }
        seqpar_xch->release_reduce_scatter(i, half_stream);
        normed[i] = fuse;
        std::swap(tile_x[i], tile_out[i]);
    };
    auto column_range = [&](unsigned i, LayerW& w, bool ffn, xfer::SeqparRows tile, unsigned piece_rows) {
        const auto half_stream = seqpar_xch->compute(i);
        seqpar_xch->column_begin(i);
        for (unsigned first = tile.first; first < tile.first + tile.count; first += piece_rows) {
            const unsigned count = std::min(piece_rows, tile.first + tile.count - first);
            const CallCtx c{&lib, rows.subspan(first, count), slot_d + first, pos_d + first, flag, half_stream, false, nullptr};
            const auto off = std::size_t{first} * kHidden;
            const float* x = sp_xn + off;
            if (!ffn) {
                // Attention per slot run (a grouped prompt pass): each run is its member's own call (rows, origin,
                // R) as in its solo prefill; one run (every solo piece) is the unchanged single call.
                for_slot_runs(c.rows, [&](unsigned r0, unsigned n) {
                    CallCtx cs = n == count ? c : CallCtx{&lib, c.rows.subspan(r0, n), c.slot_d + r0, c.pos_d + r0, flag, half_stream, false, nullptr};
                    cs.index_rank = opt.rank;
                    cs.index_lane = i;
                    cs.index_context = seqpar_xch.get();
                    cs.index_finish = [](void* context, unsigned lane, hipStream_t consumer) {
                        static_cast<xfer::SeqparExchange*>(context)->finish(lane, consumer);
                    };
                    cs.index_gather = n != count ? nullptr : +[](void* context, unsigned lane, std::uint32_t* tokens, std::uint32_t* counts,
                                         unsigned nr, unsigned width, unsigned origin, unsigned capacity, hipStream_t producer) {
                        static_cast<xfer::SeqparExchange*>(context)->gather_index_rows(lane, tokens, counts, nr, width, origin, capacity, producer);
                    };
                    const auto o = off + std::size_t{r0} * kHidden;
                    if (w.kda) pf->kda(w.kdaw, w.kst, cs, x + std::size_t{r0} * kHidden, part + o);
                    else pf->dsa(w.dsaw, w.dst, cs, x + std::size_t{r0} * kHidden, part + o);
                });
            } else if (w.moe) {
                auto* id = ids + std::size_t{first} * kTopE;
                auto* wt = wts + std::size_t{first} * kTopE;
                auto* log = rlog + std::size_t{first} * kExperts;
                // Router and matrix-specific MoE input transforms stay replicated.
                pf_router(x, w.moew, log, count, first, half_stream);
                D::route(log, w.moew.bias, id, wt, count, half_stream);
                strix::moe_core::route_tap(w.index, count, kTopE, kExperts, id, wt, half_stream);
                if (moe_rows_by_seam(w)) {
                    const unsigned B = moe_seam_block(w);
                    for (unsigned r = 0; r < count; r += B) {
                        const CallCtx cr{&lib, c.rows.subspan(r, std::min(B, count - r)), slot_d + first + r,
                                         pos_d + first + r, flag, half_stream, false, nullptr};
                        moe->forward(w.moew, cr, x + std::size_t{r} * kHidden, id + std::size_t{r} * kTopE,
                                     wt + std::size_t{r} * kTopE, part + off + std::size_t{r} * kHidden);
                    }
                } else pf->moe(w.moew, c, x, id, wt, part + off);
            } else pf->dense(w.dense, c, x, dense_i, part + off);
        }
        seqpar_xch->column_end(i);
    };
    auto column = [&](unsigned i, LayerW& w, bool ffn) {
        column_range(i, w, ffn, xfer::seqpar_tile(R, opt.pf_pipeline, i), block);
    };
    auto consume_column = [&](unsigned i, LayerW& w, bool ffn) {
        seqpar_xch->finish(i, seqpar_xch->compute(i));  // only this half's xn must be present
        column(i, w, ffn);
    };
    auto start_rs = [&](unsigned i) {
        seqpar_xch->start_reduce_scatter(part, xfer::seqpar_tile(R, opt.pf_pipeline, i), i, seqpar_xch->compute(i));
    };
    try {
        for (unsigned li = l0; li < l1; ++li) {
            LayerW& w = layers[li];
            cur_layer = li;
            if (pf_streams == 1) {
                pair::run_row_shard_layer(tiles, [&](pair::RowShardStep step, unsigned i) {
                    switch (step) {
                    case pair::RowShardStep::pre_attn: pre(i, w.hc_attn, w.in_norm); break;
                    case pair::RowShardStep::attn: consume_column(i, w, false); break;
                    case pair::RowShardStep::reduce_attn:
                    case pair::RowShardStep::reduce_ffn: start_rs(i); break;
                    case pair::RowShardStep::post_attn:
                    case pair::RowShardStep::post_ffn: post(i); break;
                    case pair::RowShardStep::pre_ffn: pre(i, w.hc_ffn, w.post_norm); break;
                    case pair::RowShardStep::ffn:
                        // Both normalized halves must arrive before the one grouped call.
                        // Attention/dense call sizes and recurrence order stay legacy.
                        for (unsigned lane = 0; lane < tiles; ++lane)
                            seqpar_xch->finish(lane, seqpar_xch->compute(lane));
                        if (w.moe)
                            column_range(0, w, true, {0, R}, xfer::seqpar_moe_piece(R, 0).count);
                        else
                            for (unsigned lane = 0; lane < tiles; ++lane) column(lane, w, true);
                        break;
                    }
                });
                continue;
            }
            pre(0, w.hc_attn, w.in_norm);
            if (tiles == 1) {
                consume_column(0, w, false);
                start_rs(0);
                post(0);
                pre(0, w.hc_ffn, w.post_norm);
                consume_column(0, w, true);
                start_rs(0);
                post(0);
                continue;
            }
            if (li == l0) pre(1, w.hc_attn, w.in_norm);  // a range starts as layer 0: nothing of B is pending
            else start_rs(1); // previous FFN B; AG A precedes it on the wire
            consume_column(0, w, false);
            if (li != l0) {
                post(1);
                pre(1, w.hc_attn, w.in_norm);
            }
            start_rs(0); // attention A overlaps attention B
            consume_column(1, w, false);
            post(0);
            pre(0, w.hc_ffn, w.post_norm);
            start_rs(1); // attention B overlaps FFN A, after its AG
            if (joint_moe && w.moe) {
                post(1);
                pre(1, w.hc_ffn, w.post_norm);
                const auto compute = seqpar_xch->compute(0);
                seqpar_xch->finish(0, compute);
                seqpar_xch->finish(1, compute);
                column_range(0, w, true, {0, R}, xfer::seqpar_moe_piece(R, 0).count);
                // B's next producer is on queue 1. Join the grouped column
                // write before publishing its half; A is already on queue 0.
                seqpar_xch->column_begin(1);
                start_rs(0);
            } else {
                consume_column(0, w, true);
                post(1);
                pre(1, w.hc_ffn, w.post_norm);
                start_rs(0); // FFN A overlaps FFN B, after its AG
                consume_column(1, w, true);
            }
            post(0);
            // Defer B's RS until AFTER next-layer AG A, so that a side
            // stream RX wait cannot sit in front of A's next column call.
        }
        if (pf_streams == 2 && tiles == 2 && l1 != l0) {  // drain B's deferred RS: nothing in flight on return
            start_rs(1);
            post(1);
        }
        seqpar_xch->join();
        if (l1 == n_layers) seqpar_xch->materialize_last(X, R);
        seqpar_xch->complete();
        hip_ok(hipStreamSynchronize(stream), "seqpar exit");
        seqpar_xch->wire_verdict();  // BF16 wire: after the exit sync, no extra side-queue synchronization
    } catch (...) {
        try { seqpar_xch->complete(); } catch (...) {}
        throw;
    }
    // Legacy segment events are single-stream intervals. Attribute this
    // multi-queue island as one exchange interval; use a queue trace for
    // per-kernel/overlap accounting, never sum cross-stream intervals.
    mark(segXch);
    check_flag("seqpar layers");
}

// Provided rows of a chunk (run rows relative to the chunk) replace the table rows an embed kernel wrote into
// dst, in each of its `copies` stream copies per row. With sequence parallelism a rank embeds only the rows it
// owns, so it splices only those. The host rows stay alive in the caller's splice until the stream has synchronized.
void Engine::Impl::splice_embed_rows(const strix::session::EmbedSplice& chunk, float* dst, unsigned copies, unsigned R, bool seqpar) {
    chunk.validate(R, kHidden);
    if (chunk.rows() > embed_stage_rows) throw std::logic_error("embed rows: the staging is smaller than the chunk's rows");
    std::size_t at = 0;  // first staged row of the segment: segments lie back to back in the staging
    for (const auto& seg : chunk.segments) {
        hip_ok(hipMemcpyAsync(embed_stage + at * kHidden, seg.data, static_cast<std::size_t>(seg.rows) * kHidden * 2, hipMemcpyHostToDevice, stream),
               "embed rows");
        at += seg.rows;
    }
    for (const EmbedPiece& piece : embed_pieces(chunk, R, seqpar, opt.pf_pipeline, opt.rank))
        strix::session::enqueue_embed_splice(dst, copies, embed_stage + piece.staged_row * kHidden, kHidden, chunk.format, piece.run_row,
                                             piece.rows, stream);
}

Engine::Impl::PrefillScoreDump Engine::Impl::prefill_score_dump(std::size_t rows, unsigned call) const {
    const char* last = ::strix::envcfg::lookup_unrecorded("STRIX_GLM_PF_SCORE_LAST");
    if (last == nullptr || *last == '\0') return {};
    const char* prefix = ::strix::envcfg::lookup_unrecorded("STRIX_GLM_PF_SCORE_OUT");
    if (prefix == nullptr || *prefix == '\0')
        throw std::invalid_argument("STRIX_GLM_PF_SCORE_LAST needs STRIX_GLM_PF_SCORE_OUT");
    const char* block = ::strix::envcfg::lookup_unrecorded("STRIX_GLM_PF_SCORE_BLOCK");
    const std::size_t batch = block != nullptr && *block != '\0' ? std::stoul(block) : 1U;
    if (batch < 1U || batch > 8U) throw std::invalid_argument("STRIX_GLM_PF_SCORE_BLOCK must be 1..8");
    const auto count = std::min<std::size_t>(std::stoul(last), rows);
    const char* sequence = ::strix::envcfg::lookup_unrecorded("STRIX_GLM_PF_SCORE_SEQ");
    std::string path(prefix);
    if (sequence != nullptr && std::string_view(sequence) == "1")
        path += "-c" + std::to_string(call);
    path += "-r" + std::to_string(opt.rank) + ".f32";
    return {rows - count, batch, std::move(path), std::vector<float>(count * vocab_n)};
}

void Engine::Impl::write_prefill_scores(const PrefillScoreDump& dump, std::size_t rows, const char* source) const {
    std::ofstream out(dump.path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(dump.logits.data()),
              static_cast<std::streamsize>(dump.logits.size() * sizeof(float)));
    out.close();
    if (!out) throw std::runtime_error("cannot write prefill scores: " + dump.path);
    std::printf("rank %u prefill score: last %zu rows of %zu (%s), vocab slice %zu -> %s\n", opt.rank,
                rows - dump.first, rows, source, static_cast<std::size_t>(vocab_n), dump.path.c_str());
}

std::uint32_t Engine::Impl::prefill_chunked(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0,
                              const strix::session::EmbedSplice& embeds) {
    if (tokens.empty()) throw std::invalid_argument("prefill: no tokens");
    embeds.validate(tokens.size(), kHidden);
    struct ChunkSplice {  // no forward after this call sees a stale chunk splice
        strix::session::EmbedSplice& chunk;
        ~ChunkSplice() { chunk = {}; }
    } chunk_splice{embed_chunk};
    ++score_calls_;
    if (opt.layers != kLayers && !smoke_head) throw std::logic_error("prefill needs all 45 layers (G3 uses gate_residual)");
    if (slot >= opt.slots) throw std::out_of_range("prefill slot");
    if (opt.spec && pending.at(slot) > 0) flush(slot);
    const std::size_t C = std::max<std::size_t>(1, opt.max_rows);
    no_mtp.at(slot) = 1;  // before the first chunk mutates the slot (an exception mid-prefill keeps MTP refused)
    std::vector<Row> rows;
    for (std::size_t c0 = 0, n = 0; c0 < tokens.size(); c0 += n) {
        n = xfer::seqpar_piece_rows(static_cast<unsigned>(tokens.size() - c0), static_cast<unsigned>(C), pf_seqpar);
        rows.resize(n);
        for (std::size_t i = 0; i < n; ++i) rows[i] = Row{slot, tokens[c0 + i], pos0 + c0 + i};
        embed_chunk = embeds.empty() ? strix::session::EmbedSplice{} : embeds.slice(c0, c0 + n);
        strix::trace_prefill_piece(piece_log, "glm", opt.rank, score_calls_, n, pos0 + c0,
            [&] { layers_forward(rows, opt.layers, ForwardKind::Prefill); },
            [&] { hip_ok(hipStreamSynchronize(stream), "piece log sync"); });
    }
    const unsigned last = static_cast<unsigned>(rows.size() - 1);
    D::hc_final(X + static_cast<std::size_t>(last) * kHc * kHidden, hfin, 1, stream);
    D::GlmNorm::run(hfin, final_norm, D::WType::BF16, kHidden, kEps, hidden, 1, stream);
    run_head(hidden, logits, 1, stream, ::strix::weight::hybrid_rot_lut::Pass::prefill);
    D::argmax(logits, vocab_n, vocab0, amv, ami, flag, 1, stream);
    xch->argmax(amv, ami, flag, 1, stream);
    check_flag("head");
    std::uint32_t out = 0;
    read_decisions({&out, 1U}, ami, "token out", "prefill sync");
    check_peer_finite({&out, 1U}, "prefill head");
    // Quality harness (any identity): STRIX_GLM_PF_SCORE_LAST=N STRIX_GLM_PF_SCORE_OUT=PREFIX writes the head logits of the
    // last N rows of the final chunk (real-text teacher forcing through the prefill path) to PREFIX-r<rank>.f32 [N][slice].
    // Row i is prompt position T-N+i (T = prompt length): it predicts token T-N+i+1 (the last row: the first new token).
    // Sequence-parallel prefill leaves each rank only its own rows of X (plus the materialized last row), so the final
    // hidden rows are normalized by their owner and all-gathered first (as prefill_mtp does); else every rank's vocab
    // slice would score the peer's rows from stale residuals.
    if (auto dump = prefill_score_dump(rows.size(), score_calls_ - 1U); !dump.path.empty()) {
        const auto R = static_cast<unsigned>(rows.size());
        const float* gathered = nullptr;
        if (pf_seqpar && xfer::seqpar_admits(R)) {
            if (!seqpar_xch) throw std::logic_error("glm seqpar: score dump needs the seqpar channel");
            float* const g = seqpar_xch->normalized();
            const unsigned tiles = xfer::seqpar_tiles(R, opt.pf_pipeline);
            for (unsigned i = 0; i < tiles; ++i) {
                const auto tile = xfer::seqpar_tile(R, opt.pf_pipeline, i);
                const auto own = xfer::seqpar_owner(tile, opt.rank);
                D::hc_final(X + own.elements(kHc * kHidden), hfin + own.elements(), own.count, stream);
                D::GlmNorm::run(hfin + own.elements(), final_norm, D::WType::BF16, kHidden, kEps, g + own.elements(), own.count, stream);
                seqpar_xch->start_gather(g, tile, i, stream, pair::NormImage::fp32);  // final hidden: FP32
            }
            for (unsigned i = 0; i < tiles; ++i) seqpar_xch->finish(i, stream);
            seqpar_xch->complete();
            gathered = g;
        }
        score_prefill_piece(dump, 0, rows.size(), [&](std::size_t row, unsigned count) {
            if (gathered != nullptr) {
                hip_ok(hipMemcpyAsync(hidden, gathered + row * kHidden, std::size_t{count} * kHidden * sizeof(float),
                                      hipMemcpyDeviceToDevice, stream), "score hidden row");
            } else {
                D::hc_final(X + row * kHc * kHidden, hfin, count, stream);
                D::GlmNorm::run(hfin, final_norm, D::WType::BF16, kHidden, kEps, hidden, count, stream);
            }
            return hidden;
        });
        write_prefill_scores(dump, rows.size(), gathered != nullptr ? "seqpar rows gathered" : "local rows");
    }
    ++prof.calls;
    return out;
}

void Engine::Impl::unit_pause() {
    xch->complete(stream);  // nothing of the piece in flight when decode takes the exchange
    hip_ok(hipStreamSynchronize(stream), "prefill unit pause");
    units.saved = row_set();
    set_rows(window_of(units.saved));
    units.paused = true;
}

void Engine::Impl::unit_resume() {
    if (!units.paused) return;
    set_rows(units.saved);
    units.paused = false;
}

void Engine::Impl::prefill_mtp_cancel() {
    unit_resume();
    if (!units.embeds.empty()) (void)hipStreamSynchronize(stream);  // pending uploads read the splice's host rows
    units = UnitSession{};  // the slot stays poisoned (no_mtp) until its next prefill resets it
}

void Engine::Impl::prefill_mtp_begin(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0) {
    // The splice of this session: taken first, so a refused call does not leave it for a later one.
    strix::session::EmbedSplice embeds = std::exchange(embed_next, {});
    embeds.validate(tokens.size(), kHidden);
    if (units.active) throw std::logic_error("prefill_mtp: another prompt's prefill units are in progress");
    if (load_test) throw std::logic_error("STRIX_GLM_LOAD_TEST: load only");
    if (!opt.mtp || layers.empty() || !layers.back().mtp || opt.layers != kLayers || final_norm == nullptr)
        throw std::logic_error("prefill_mtp needs all 45 trunk layers and MTP");
    if (!pf->exact_linears() || reference_prefill_installed())
        throw std::logic_error("prefill_mtp requires an exact chunked PrefillPath (gemv)");
    if (tokens.empty()) throw std::invalid_argument("prefill_mtp: no tokens");
    if (slot >= opt.slots || pos0 > opt.capacity || tokens.size() > opt.capacity - pos0)
        throw std::out_of_range("prefill_mtp: slot / capacity");
    for (auto t : tokens)
        if (t >= kVocab) throw std::out_of_range("token id");
    auto scores = prefill_score_dump(tokens.size(), score_calls_);
    if (!scores.path.empty()) ++score_calls_;
    if (opt.spec && pending.at(slot) > 0) flush(slot);
    no_mtp.at(slot) = 1;  // stays poisoned until the final single-row seed also succeeds
    units = UnitSession{};
    units.active = true;
    units.slot = slot;
    units.pos0 = pos0;
    units.tokens.assign(tokens.begin(), tokens.end());
    units.embeds = std::move(embeds);
    units.scores = std::move(scores);
    const strix::session::LayerUnits lu{tokens.size(), static_cast<std::uint32_t>(std::max<std::size_t>(1, opt.max_rows)), opt.layers, pf_seqpar};
    units.total = static_cast<std::uint32_t>(lu.total());
}

// At most `n` layer units (~0U: the rest). true: the prompt is complete, `out` as prefill_mtp's (`ctl` is used
// only by that call); false: paused at a layer boundary (decode rows then run in the reserved window) or between
// pieces. Returns with no collective in flight.
bool Engine::Impl::prefill_mtp_advance(std::uint32_t n, Exchange::MergeCtl& ctl, Engine::MtpPrefillOut& out, bool seed_needed) {
    if (!units.active) throw std::logic_error("prefill_mtp_advance: no prefill in progress");
    if (n == 0) throw std::invalid_argument("prefill_mtp_advance: zero units");
    if (n < units.total - units.done && !opt.prefill_units)
        throw std::logic_error("prefill units need Options::prefill_units (the reserved decode row window)");
    if (n < units.total - units.done && !prefill_units_admit(units.tokens.size()))
        throw std::logic_error("prefill units need pausable geometry for every piece");
    unit_resume();
    try {
        const std::span<const std::uint32_t> tokens(units.tokens);
        const std::uint32_t slot = units.slot;
        const std::uint64_t pos0 = units.pos0;
        unsigned& interior_flag = units.interior_flag;
        const std::size_t C = std::max<std::size_t>(1, opt.max_rows);
        std::uint32_t budget = n;
        while (budget != 0 && units.c0 < tokens.size()) {
            const std::size_t c0 = units.c0;
            const auto R = xfer::seqpar_piece_rows(static_cast<unsigned>(tokens.size() - c0), static_cast<unsigned>(C), pf_seqpar);
            std::vector<Row>& rows = units.rows;
            if (units.layer == 0) {
                rows.resize(R);
                for (unsigned j = 0; j < R; ++j) rows[j] = Row{slot, tokens[c0 + j], pos0 + c0 + j};
            }
            const unsigned l0 = units.layer;
            const unsigned l1 = unit_pausable(R) ? l0 + std::min<std::uint32_t>(budget, opt.layers - l0) : opt.layers;
            // The embed stage runs in the piece's first layer range only: the chunk splice lives for that call.
            if (l0 == 0 && !units.embeds.empty()) embed_chunk = units.embeds.slice(c0, c0 + R);
            try {
                layers_forward(rows, opt.layers, ForwardKind::Prefill, nullptr, l0, l1);
            } catch (...) {
                embed_chunk = {};
                throw;
            }
            embed_chunk = {};
            units.done += l1 - l0;
            units.layer = l1;
            budget = l1 - l0 >= budget ? 0U : budget - (l1 - l0);
            if (units.layer < opt.layers) break;  // paused inside the piece
            const float* mtp_hidden = hidden;
            if (pf_seqpar && xfer::seqpar_admits(R)) {
                if (!seqpar_xch) throw std::logic_error("glm seqpar: channel must be admitted before final gather");
                // MTP teacher forcing consumes all trunk hidden rows. Residual
                // streams remain local; gather only the final normalized hidden.
                float* const gathered = seqpar_xch->normalized();
                const unsigned tiles = xfer::seqpar_tiles(R, opt.pf_pipeline);
                for (unsigned i = 0; i < tiles; ++i) {
                    const auto tile = xfer::seqpar_tile(R, opt.pf_pipeline, i);
                    const auto own = xfer::seqpar_owner(tile, opt.rank);
                    D::hc_final(X + own.elements(kHc * kHidden), hfin + own.elements(), own.count, stream);
                    D::GlmNorm::run(hfin + own.elements(), final_norm, D::WType::BF16, kHidden, kEps,
                                   gathered + own.elements(), own.count, stream);
                    // Final hidden (MTP prompt cache, LM head, drafter seed): FP32 under every wire policy.
                    seqpar_xch->start_gather(gathered, tile, i, stream, pair::NormImage::fp32);
                }
                for (unsigned i = 0; i < tiles; ++i) seqpar_xch->finish(i, stream);
                seqpar_xch->complete();
                static const bool direct = strix::envcfg::flag("STRIX_GLM_MTP_DIRECT_HANDOFF", false, strix::EnvFlagMatch::exact);
                if (direct) {
                    // finish() orders the coherent gather on this stream, and complete()
                    // checks the transport before the rows are consumed. The MTP cache
                    // reads the same full row span, before the next chunk can reuse it.
                    mtp_hidden = gathered;
                } else {
                    hip_ok(hipMemcpyAsync(hidden, gathered, xfer::GlmSchedule::row_bytes(R),
                                          hipMemcpyDeviceToDevice, stream), "seqpar MTP hidden copy");
                    hip_ok(hipStreamSynchronize(stream), "seqpar MTP hidden handoff");
                }
            } else {
                D::hc_final(X, hfin, R, stream);
                D::GlmNorm::run(hfin, final_norm, D::WType::BF16, kHidden, kEps, hidden, R, stream);
            }
            // An opt-in quality capture scores the normalized trunk rows before either buffer is reused.
            // The requested tail can cross a piece boundary (e.g. 8,193 tokens with an 8,192-row chunk).
            if (!units.scores.path.empty())
                score_prefill_piece(units.scores, c0, R, [mtp_hidden](std::size_t row, unsigned) {
                    return mtp_hidden + row * kHidden;
                });
            // Like the plain chunked prefill, interior rows normally run no vocabulary head (trunk or MTP): their ids are
            // discarded and drafts are always verified, so only the final row's head (y0) and the seed drafter
            // below need logits. Per-row vocabulary heads cost ~15 % of the prefill at 8K/32K.
            // Look ahead in the full prompt: a chunk's last hidden pairs with the next chunk's first token.
            // Only the final prompt row waits for the trunk head's y0.
            const auto pairs = static_cast<unsigned>(std::min<std::size_t>(R, tokens.size() - c0 - 1));
            if (pairs != 0) {
                // The drafter embeds the NEXT prompt row: its provided rows are the run's, one row later.
                const strix::session::EmbedSplice next_rows = mtp_pair_splice(units.embeds, c0, pairs);
                // Prompt rows run only the layer-45 cache producers unless STRIX_GLM_PF_MTP_TRIM=0 (glm_mtp_trim.hpp);
                // the flag readback and synchronization per piece are those of the full pass.
                mtp_prompt_cache(slot, mtp_hidden, tokens.subspan(c0 + 1, pairs), pos0 + c0, &next_rows);
                unsigned f = 0;
                hip_ok(hipGetLastError(), "MTP prefill kernels");
                hip_ok(hipMemcpyAsync(&f, mtp_flag, 4, hipMemcpyDeviceToHost, stream), "MTP prefill flag");
                hip_ok(hipStreamSynchronize(stream), "MTP prefill sync");
                xch->complete(stream);
                interior_flag |= f;  // propagated through the final seed merge on both ranks
            }
            if (mtp_hidden != hidden && c0 + R == tokens.size()) {
                // last_hidden() and the bootstrap still own a device-local copy
                // of the last row. No earlier row is read after teacher forcing.
                hip_ok(hipMemcpyAsync(hidden + std::size_t{R - 1} * kHidden,
                                      mtp_hidden + std::size_t{R - 1} * kHidden, kHidden * sizeof(float),
                                      hipMemcpyDeviceToDevice, stream), "seqpar MTP final hidden row");
            }
            units.last = R - 1;
            units.c0 += R;
            units.layer = 0;
        }
        if (units.c0 < tokens.size()) {
            if (units.layer != 0) unit_pause();
            return false;
        }
        const unsigned last = units.last;
        // Preserve last_hidden()'s single final-row contract before the existing head and MTP seed paths.
        if (last != 0)
            hip_ok(hipMemcpyAsync(hidden, hidden + static_cast<std::size_t>(last) * kHidden, kHidden * 4,
                                  hipMemcpyDeviceToDevice, stream), "MTP prefill last hidden");
        run_head(hidden, logits, 1, stream, ::strix::weight::hybrid_rot_lut::Pass::prefill);
        D::argmax(logits, vocab_n, vocab0, amv, ami, flag, 1, stream);
        xch->argmax(amv, ami, flag, 1, stream);
        check_flag("head");
        hip_ok(hipMemcpyAsync(&out.y0, ami, 4, hipMemcpyDeviceToHost, stream), "MTP prefill y0");
        hip_ok(hipStreamSynchronize(stream), "MTP prefill head sync");
        check_peer_finite({&out.y0, 1U}, "MTP prefill head");
        if (seed_needed) {
            hip_ok(hipMemcpyAsync(trunk_logits, logits, std::size_t{vocab_n} * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream), "save trunk logits");
            out.mtp = mtp(slot, hidden, {&out.y0, 1}, pos0 + tokens.size() - 1, ctl, true, interior_flag);
            hip_ok(hipMemcpyAsync(logits, trunk_logits, std::size_t{vocab_n} * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream), "restore trunk logits");
            hip_ok(hipStreamSynchronize(stream), "trunk logits sync");
            out.hp = m_h;
        } else {
            // The next chunk starts one position later. Preserve the seed's decode-form KV
            // and predicted successor at this boundary, skipping only the unread output.
            mtp_cache(slot, hidden, {&out.y0, 1}, pos0 + tokens.size() - 1, false);
            hip_ok(hipGetLastError(), "MTP boundary kernels");
            hip_ok(hipStreamSynchronize(stream), "MTP boundary sync");
            xch->complete(stream);
        }
        if (!units.scores.path.empty()) write_prefill_scores(units.scores, tokens.size(), "MTP trunk");
        no_mtp.at(slot) = 0;
        ++prof.calls;
        units = UnitSession{};
        return true;
    } catch (...) {
        prefill_mtp_cancel();
        throw;
    }
}

Engine::MtpPrefillOut Engine::Impl::prefill_mtp(std::uint32_t slot, std::span<const std::uint32_t> tokens,
                                 std::uint64_t pos0, Exchange::MergeCtl& ctl, bool seed_needed) {
    prefill_mtp_begin(slot, tokens, pos0);
    Engine::MtpPrefillOut out;
    if (!prefill_mtp_advance(~0U, ctl, out, seed_needed)) throw std::logic_error("prefill_mtp: the whole call stopped early");
    return out;
}

// Final normalized hidden of every row of the last forward into `hidden` [R] (as prefill_mtp_advance after a piece).
void Engine::Impl::final_hidden_rows(unsigned R, bool seqpar_forward) {
    if (seqpar_forward) {
        if (!seqpar_xch) throw std::logic_error("glm seqpar: channel must be admitted before final gather");
        float* const gathered = seqpar_xch->normalized();
        const unsigned tiles = xfer::seqpar_tiles(R, opt.pf_pipeline);
        for (unsigned i = 0; i < tiles; ++i) {
            const auto tile = xfer::seqpar_tile(R, opt.pf_pipeline, i);
            const auto own = xfer::seqpar_owner(tile, opt.rank);
            D::hc_final(X + own.elements(kHc * kHidden), hfin + own.elements(), own.count, stream);
            D::GlmNorm::run(hfin + own.elements(), final_norm, D::WType::BF16, kHidden, kEps,
                           gathered + own.elements(), own.count, stream);
            seqpar_xch->start_gather(gathered, tile, i, stream, pair::NormImage::fp32);  // final hidden: FP32
        }
        for (unsigned i = 0; i < tiles; ++i) seqpar_xch->finish(i, stream);
        seqpar_xch->complete();
        hip_ok(hipMemcpyAsync(hidden, gathered, xfer::GlmSchedule::row_bytes(R), hipMemcpyDeviceToDevice, stream),
               "group MTP hidden copy");
        hip_ok(hipStreamSynchronize(stream), "group MTP hidden handoff");
    } else {
        D::hc_final(X, hfin, R, stream);
        D::GlmNorm::run(hfin, final_norm, D::WType::BF16, kHidden, kEps, hidden, R, stream);
    }
}

std::vector<Engine::MtpPrefillOut> Engine::Impl::prefill_mtp_group(std::span<const Engine::GroupPrompt> members, Exchange::MergeCtl& ctl) {
    if (members.empty()) throw std::invalid_argument("prefill_mtp_group: no members");
    if (!embed_next.empty()) throw std::logic_error("prefill_mtp_group: embedding rows run alone");
    if (units.active) throw std::logic_error("prefill_mtp_group: another prompt's prefill units are in progress");
    if (!prefill_mtp_group_supported())
        throw std::logic_error("prefill_mtp_group needs the exact chunked MTP prefill, pipeline 1, no KV sharding");
    const auto C = static_cast<unsigned>(std::max<std::size_t>(1, opt.max_rows));
    std::vector<std::uint32_t> lens(members.size());
    std::uint64_t seen = 0;  // opt.slots is at most the decode rows
    for (std::size_t i = 0; i < members.size(); ++i) {
        const auto& m = members[i];
        if (m.slot >= opt.slots || m.slot >= 64U || m.tokens.empty() || m.tokens.size() > opt.capacity)
            throw std::out_of_range("prefill_mtp_group: slot / capacity");
        if (((seen >> m.slot) & 1U) != 0U) throw std::invalid_argument("prefill_mtp_group: a slot appears twice");
        seen |= std::uint64_t{1} << m.slot;
        for (auto t : m.tokens)
            if (t >= kVocab) throw std::out_of_range("token id");
        lens[i] = static_cast<std::uint32_t>(m.tokens.size());
    }
    const xfer::GroupPieces g = xfer::group_pieces(lens, C, pf_seqpar);
    for (const auto& m : members) {
        if (opt.spec && pending.at(m.slot) > 0) flush(m.slot);
        no_mtp.at(m.slot) = 1;  // stays poisoned until the member's seed succeeds
    }
    const Exchange::MergeCtl fresh = ctl;
    std::vector<unsigned> interior(members.size(), 0U);
    std::vector<Engine::MtpPrefillOut> out(members.size());
    std::vector<Row> rows;
    const auto forward = [&](const std::vector<xfer::GroupRun>& runs, bool legacy) {
        if (runs.empty()) return;
        rows.clear();
        for (const auto& r : runs)
            for (unsigned j = 0; j < r.count; ++j)
                rows.push_back(Row{members[r.member].slot, members[r.member].tokens[r.first + j], std::uint64_t{r.first} + j});
        const auto R = static_cast<unsigned>(rows.size());
        pf_force_legacy = legacy;
        try {
            layers_forward(rows, opt.layers, ForwardKind::Prefill);
        } catch (...) {
            pf_force_legacy = false;
            throw;
        }
        pf_force_legacy = false;
        final_hidden_rows(R, !legacy && pf_seqpar && xfer::seqpar_admits(R));
        // MTP teacher forcing of each run, as prefill_mtp_advance after the member's solo piece.
        unsigned o = 0;
        for (const auto& r : runs) {
            const auto& m = members[r.member];
            const auto pairs = static_cast<unsigned>(std::min<std::size_t>(r.count, m.tokens.size() - r.first - 1U));
            if (pairs != 0) {
                mtp_prompt_cache(m.slot, hidden + std::size_t{o} * kHidden, m.tokens.subspan(r.first + 1U, pairs), r.first,
                                 nullptr);
                unsigned f = 0;
                hip_ok(hipGetLastError(), "MTP group kernels");
                hip_ok(hipMemcpyAsync(&f, mtp_flag, 4, hipMemcpyDeviceToHost, stream), "MTP group flag");
                hip_ok(hipStreamSynchronize(stream), "MTP group sync");
                xch->complete(stream);
                interior[r.member] |= f;
            }
            o += r.count;
        }
        // Members whose final row is in this forward: the head and the drafter seed of prefill_mtp_advance. Row 0 of
        // `hidden` takes the final row; later members' rows sit above row 0, and no seed writes `hidden`.
        o = 0;
        for (const auto& r : runs) {
            const auto& m = members[r.member];
            const unsigned last = o + r.count - 1U;
            o += r.count;
            if (r.first + r.count != m.tokens.size()) continue;
            Engine::MtpPrefillOut& b = out[r.member];
            if (last != 0)
                hip_ok(hipMemcpyAsync(hidden, hidden + static_cast<std::size_t>(last) * kHidden, kHidden * 4,
                                      hipMemcpyDeviceToDevice, stream), "MTP group last hidden");
            run_head(hidden, logits, 1, stream, ::strix::weight::hybrid_rot_lut::Pass::prefill);
            D::argmax(logits, vocab_n, vocab0, amv, ami, flag, 1, stream);
            xch->argmax(amv, ami, flag, 1, stream);
            check_flag("head");
            hip_ok(hipMemcpyAsync(&b.y0, ami, 4, hipMemcpyDeviceToHost, stream), "MTP group y0");
            hip_ok(hipStreamSynchronize(stream), "MTP group head sync");
            check_peer_finite({&b.y0, 1U}, "MTP group head");
            hip_ok(hipMemcpyAsync(trunk_logits, logits, std::size_t{vocab_n} * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream), "save trunk logits");
            Exchange::MergeCtl c = fresh;
            b.mtp = mtp(m.slot, hidden, {&b.y0, 1}, m.tokens.size() - 1U, c, true, interior[r.member]);
            ctl = c;
            hip_ok(hipMemcpyAsync(logits, trunk_logits, std::size_t{vocab_n} * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream), "restore trunk logits");
            hip_ok(hipStreamSynchronize(stream), "trunk logits sync");
            b.hp = m_h;
            no_mtp.at(m.slot) = 0;
            ++prof.calls;
        }
    };
    forward(g.a, false);
    forward(g.b, true);
    return out;
}

std::uint32_t Engine::prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0) {
    // Cover every forward issued by either path, including prompt-time MTP work.
    struct PromptIdentityScope {
        bool& current;
        bool saved, saved_active;
        PromptIdentityScope(bool& value, bool prompt_r1)
            : current(value), saved(value), saved_active(strix::glm::r1b::active()) {
            if (prompt_r1) {
                current = false;
                strix::glm::r1b::set_active(false);
            }
        }
        ~PromptIdentityScope() {
            current = saved;
            strix::glm::r1b::set_active(saved_active);
        }
    } scope(impl_->r1b, impl_->identity == IdentityMode::kR1b);
    // The splice of this call: taken here so a refused or failed call does not leave it for a later one. It owns the
    // host rows until prefill_chunked has synchronized the stream.
    const strix::session::EmbedSplice embeds = std::exchange(impl_->embed_next, {});
    if (!impl_->reference_prefill_installed()) return impl_->prefill_chunked(slot, tokens, pos0, embeds);
    if (!embeds.empty()) throw std::logic_error("embedding rows need a chunked prefill path (the reference prefill runs decode steps)");
    if (impl_->kv_shard) throw std::logic_error("kvshard: install the bounded chunked prefill path");
    // Reference identity (arithmetic contract 6.2): prefill = decode, one row at a time; returns the greedy token after the last.
    std::uint32_t next = 0;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const Row r{slot, tokens[i], pos0 + i};
        next = impl_->step({&r, 1})[0];
    }
    return next;
}
namespace {
// prefill_mtp runs R1 prompts: the generated identity (r1b) is off for the call and restored on every exit.
template <class Impl, class F>
decltype(auto) with_r1_prompt(Impl& impl, F&& f) {
    if (impl.identity == IdentityMode::kR1bAll) throw std::logic_error("prefill_mtp requires R1 prompts (r1 or r1b)");
    struct Scope {
        Impl& impl;
        bool saved, active;
        explicit Scope(Impl& i) : impl(i), saved(i.r1b), active(strix::glm::r1b::active()) {
            impl.r1b = false;
            strix::glm::r1b::set_active(false);
        }
        ~Scope() {
            impl.r1b = saved;
            strix::glm::r1b::set_active(active);
        }
    } scope(impl);
    return f();
}
}  // namespace
Engine::MtpPrefillOut Engine::prefill_mtp(std::uint32_t slot, std::span<const std::uint32_t> tokens,
                                        std::uint64_t pos0, Exchange::MergeCtl& ctl, bool seed_needed) {
    return with_r1_prompt(*impl_, [&] { return impl_->prefill_mtp(slot, tokens, pos0, ctl, seed_needed); });
}
std::vector<Engine::MtpPrefillOut> Engine::prefill_mtp_group(std::span<const GroupPrompt> members, Exchange::MergeCtl& ctl) {
    return with_r1_prompt(*impl_, [&] { return impl_->prefill_mtp_group(members, ctl); });
}
bool Engine::prefill_mtp_group_supported() const { return impl_->prefill_mtp_group_supported(); }
std::uint32_t Engine::prefill_max_rows() const { return static_cast<std::uint32_t>(std::max<std::size_t>(1, impl_->opt.max_rows)); }
void Engine::prefill_mtp_begin(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0) {
    if (impl_->identity == IdentityMode::kR1bAll) throw std::logic_error("prefill_mtp requires R1 prompts (r1 or r1b)");
    impl_->prefill_mtp_begin(slot, tokens, pos0);
}
bool Engine::prefill_mtp_advance(std::uint32_t units, Exchange::MergeCtl& ctl, MtpPrefillOut& out) {
    return with_r1_prompt(*impl_, [&] { return impl_->prefill_mtp_advance(units, ctl, out); });
}
void Engine::prefill_mtp_cancel() { impl_->prefill_mtp_cancel(); }
std::uint32_t Engine::prefill_units_done() const { return impl_->units.done; }
bool Engine::prefill_units_admit(std::uint64_t rows) const { return impl_->prefill_units_admit(rows); }
bool Engine::prefill_pieces_even() const { return impl_->pf_seqpar; }
std::uint32_t Engine::prefill_units_total() const { return impl_->units.total; }
bool Engine::prefill_units_active() const { return impl_->units.active; }

}  // namespace strix::glm::engine
