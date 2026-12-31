#include "engine_impl.hpp"

namespace strix::glm::engine {

void Engine::Impl::enqueue_pair_verify(xfer::XferExchange& exchange, unsigned rows, const SpecRows& spec) {
    const auto frame = exchange.verify_frame(stream);
    pair_verify.enqueue(frame.local, amv, ami, spec.row_flag, spec.replay_flag, rows, opt.rank, stream,
                        ::strix::serve::PairVerifyPublish{frame.publish},
                        [&](std::size_t bytes) { return exchange.exchange_verify(bytes, stream); });
}

// Shared layer-45 body: chunked teacher forcing and the single-row drafter use the same weights/state.
// Only the caller runs the LM head; no chunk-sized vocabulary scratch is needed.
// embeds (prefill only): provided rows among `tokens` (run row j = tokens[j]); they replace the table rows in m_e.
void Engine::Impl::mtp_cache(std::uint32_t slot, const float* h, std::span<const std::uint32_t> tokens,
               std::uint64_t pos0, bool pfc, const strix::session::EmbedSplice* embeds) {
    const auto R = static_cast<unsigned>(tokens.size());
    select_exchange(pfc ? ForwardKind::Prefill : ForwardKind::Mtp, R);
    // Keep asynchronous metadata uploads alive through the caller's head/flag synchronization.
    mtp_slots.assign(R, slot);
    mtp_positions.resize(R);
    mtp_rows.resize(R);
    auto& ps = mtp_positions;
    auto& rows = mtp_rows;
    for (unsigned j = 0; j < R; ++j) {
        if (tokens[j] >= kVocab) throw std::out_of_range("token id");
        ps[j] = pos0 + j;
        rows[j] = Row{slot, tokens[j], pos0 + j};
    }
    mtp_cache_rows(h, tokens, pfc, embeds);
}

// Layer-45 input of R rows (tok_d already holds their ids): embed -> enorm | hnorm(h) -> eh_proj -> in_norm -> xn.
// Shared by the full pass and the prompt cache-only pass, so both feed the DSA producers the same bits.
void Engine::Impl::mtp_input_rows(const float* h, unsigned R, bool pfc, const strix::session::EmbedSplice* embeds,
                                  const CallCtx& c) {
    LayerW& w = layers.back();
    STRIX_HIP_LAUNCH(Rdna3Layout, core::bf16_embedding_device_rows_kernel<kHidden, 1><<<dim3(kHidden / 256, R), 256, 0, stream>>>(embed, tok_d, m_e));
    if (embeds != nullptr && !embeds->empty()) splice_embed_rows(*embeds, m_e, 1U, R, false);  // every rank holds all drafter rows
    D::GlmNorm::run(m_e, w.enorm, D::WType::BF16, kHidden, kEps, m_en, R, stream);
    D::GlmNorm::run(h, w.hnorm, D::WType::BF16, kHidden, kEps, m_hn, R, stream);
    enqueue_mtp_concat(R);
    if (pfc) pf->linear_exact(w.eh_proj, c, m_cat, m_z, 2 * kHidden, kHidden);
    else lib.run(w.eh_proj, m_cat, m_z, R, stream);  // [enorm(e) | hnorm(h)] -> z
    D::GlmNorm::run(m_z, w.in_norm, D::WType::BF16, kHidden, kEps, xn, R, stream);
}

// Prompt teacher forcing of layer 45 (glm_mtp_trim.hpp). The full pass is mtp_cache(); the trimmed pass runs the
// same input stages and only the DSA cache producers: no row output (m_h is left as it was), no all-reduce. Its
// flags go to mtp_flag as the full pass's, and the caller reads them and synchronizes exactly as after the full pass.
// Slot / position ids are not uploaded: the cache-only form reads the host rows only (c.rows).
::strix::glm::mtp_trim::Plan Engine::Impl::mtp_prompt_cache(std::uint32_t slot, const float* h,
                                                            std::span<const std::uint32_t> tokens, std::uint64_t pos0,
                                                            const strix::session::EmbedSplice* embeds) {
    namespace mt = ::strix::glm::mtp_trim;
    mt::Inputs in;
    in.requested = mt::requested();
    in.prompt = true;
    in.consumed_rows = 0;  // prompt drafter rows: no head, the terminal row is recomputed by the seed mtp()
    in.cache_form = pf != nullptr && pf->supports_dsa_cache(layers.back().dst);
    const mt::Plan trim = mt::plan(in);
    if (!trim.cache_only) {
        mtp_cache(slot, h, tokens, pos0, true, embeds);
        return trim;
    }
    const auto R = static_cast<unsigned>(tokens.size());
    select_exchange(ForwardKind::Prefill, R);
    mtp_rows.resize(R);
    for (unsigned j = 0; j < R; ++j) {
        if (tokens[j] >= kVocab) throw std::out_of_range("token id");
        mtp_rows[j] = Row{slot, tokens[j], pos0 + j};
    }
    chained_buffer = nullptr;
    hip_ok(hipMemsetAsync(mtp_flag, 0, sizeof(unsigned), stream), "mtp flag");
    hip_ok(hipMemcpyAsync(tok_d, tokens.data(), R * 4, hipMemcpyHostToDevice, stream), "mtp tokens");
    const CallCtx c{&lib, mtp_rows, slot_d, pos_d, mtp_flag, stream, false, nullptr};
    mtp_input_rows(h, R, true, embeds, c);
    LayerW& w = layers.back();
    pf->dsa_cache(w.dsaw, w.dst, c, xn);
    return trim;
}

void Engine::Impl::mtp_cache_rows(const float* h, std::span<const std::uint32_t> tokens, bool pfc,
                    const strix::session::EmbedSplice* embeds, bool per_row_flags) {
    const auto R = static_cast<unsigned>(tokens.size());
    LayerW& w = layers.back();
    chained_buffer = nullptr;
    hip_ok(hipMemsetAsync(mtp_flag, 0, (per_row_flags ? R : 1U) * sizeof(unsigned), stream), "mtp flag");
    hip_ok(hipMemcpyAsync(tok_d, tokens.data(), R * 4, hipMemcpyHostToDevice, stream), "mtp tokens");
    hip_ok(hipMemcpyAsync(slot_d, mtp_slots.data(), R * 4, hipMemcpyHostToDevice, stream), "mtp slots");
    hip_ok(hipMemcpyAsync(pos_d, mtp_positions.data(), R * 8, hipMemcpyHostToDevice, stream), "mtp pos");
    CallCtx c{&lib, mtp_rows, slot_d, pos_d, mtp_flag, stream, !pfc, nullptr};
    c.flag_stride = per_row_flags ? 1U : 0U;
    mtp_input_rows(h, R, pfc, embeds, c);
    if (pfc) pf->dsa(w.dsaw, w.dst, c, xn, part);
    else attn->dsa(w.dsaw, w.dst, c, xn, part);
    xch->reduce(part, R, stream);
    const std::size_t n = static_cast<std::size_t>(R) * kHidden;
    STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::contiguous_kernel<256><<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(n, core::pointwise::NativeAdd{m_z, part, m_r}));  // r = z + attn
    D::GlmNorm::run(m_r, w.post_norm, D::WType::BF16, kHidden, kEps, xn, R, stream);
    if (pfc) {
        pf_router(xn, w.moew, rlog, R, 0, stream);
        D::route(rlog, w.moew.bias, ids, wts, R, stream);
        if (moe_rows_by_seam(w)) {
            const unsigned B = moe_seam_block(w);
            for (unsigned q = 0; q < R; q += B) {
                const CallCtx cq{&lib, c.rows.subspan(q, std::min(B, R - q)), slot_d + q, pos_d + q,
                                 mtp_flag, stream, false, nullptr};
                moe->forward(w.moew, cq, xn + static_cast<std::size_t>(q) * kHidden,
                             ids + static_cast<std::size_t>(q) * kTopE, wts + static_cast<std::size_t>(q) * kTopE,
                             part + static_cast<std::size_t>(q) * kHidden);
            }
        } else {
            pf->moe(w.moew, c, xn, ids, wts, part);
        }
    } else {
        router_route(xn, w.moew, R);
        moe->forward(w.moew, c, xn, ids, wts, part);
    }
    xch->reduce(part, R, stream);
    STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::contiguous_kernel<256><<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(n, core::pointwise::NativeAdd{m_r, part, m_y}));  // y = r + MoE
    D::GlmNorm::run(m_y, w.head_norm, D::WType::BF16, kHidden, kEps, m_h, R, stream);  // h' = shared_head.norm(y)
}

// Read all proposal/keep results after the packed pass. Each confidence
// kernel retains its original reduction and stores to its own two words.
void Engine::Impl::read_mtp_reply(std::span<float> value, std::span<std::uint32_t> id,
                                std::span<unsigned> flags, std::span<std::array<float, 2>> confidence) {
    const auto rows = value.size(), controls = confidence.size();
    mtp_readback.submit(stream, 2U * rows + flags.size() + 2U * controls,
        [&](auto reply, auto copy) {
            copy(reply.first(rows), amv);
            copy(reply.subspan(rows, rows), ami);
            copy(reply.subspan(2U * rows, flags.size()), mtp_flag);
            copy(reply.last(2U * controls), m_mz);
        }, ::strix::serve::DeviceDecodeReadback::NoMainWork{});
    const auto reply = mtp_readback.receive();
    for (std::size_t row = 0; row < rows; ++row) value[row] = std::bit_cast<float>(reply[row]);
    std::ranges::copy(reply.subspan(rows, rows), id.begin());
    std::ranges::copy(reply.subspan(2U * rows, flags.size()), flags.begin());
    const auto moments = reply.last(2U * controls);
    for (std::size_t i = 0; i < controls; ++i)
        confidence[i] = {std::bit_cast<float>(moments[2U * i]), std::bit_cast<float>(moments[2U * i + 1U])};
}

// ---- MTP drafter (MTP arithmetic consensus; design notes section 3)
Engine::MtpOut Engine::Impl::mtp(std::uint32_t slot, const float* h, std::span<const std::uint32_t> tokens, std::uint64_t pos0,
                   Exchange::MergeCtl& ctl, bool bootstrap, unsigned inherited_flag) {
    if (!opt.mtp || layers.empty() || !layers.back().mtp) throw std::logic_error("mtp needs Options::mtp (layer 45 loaded)");
    if (final_norm == nullptr) throw std::logic_error("mtp needs the head");
    const auto R = static_cast<unsigned>(tokens.size());
    if (R == 0 || R > 8) throw std::invalid_argument("mtp: 1..8 rows");
    if (slot >= opt.slots || pos0 + R > opt.capacity) throw std::out_of_range("mtp: slot / MTP capacity (clamp first)");
    if (no_mtp.at(slot) && !bootstrap) throw std::logic_error("mtp: the slot was chunk-prefilled (MTP cache not filled; reset first)");
    mtp_cache(slot, h, tokens, pos0, false);
    hip_ok(hipMemcpyAsync(m_hs + static_cast<std::size_t>(slot) * 8 * kHidden, m_h, std::size_t{R} * kHidden * sizeof(float),
                          hipMemcpyDeviceToDevice, stream), "mtp hidden per slot");
    enqueue_head(R, mtp_flag, 0U, true);
    enqueue_mtp_confidence(logits + static_cast<std::size_t>(R - 1) * vocab_n);
    hip_ok(hipGetLastError(), "mtp kernels");
    std::vector<float> v(R);
    std::vector<std::uint32_t> id(R);
    std::array<float, 2> mz{};
    unsigned f = 0;
    if (mtp_pinned_reply) {
        read_mtp_reply(v, id, {&f, 1U}, {&mz, 1U});
    } else {
        hip_ok(hipMemcpyAsync(v.data(), amv, R * 4, hipMemcpyDeviceToHost, stream), "mtp v");
        hip_ok(hipMemcpyAsync(id.data(), ami, R * 4, hipMemcpyDeviceToHost, stream), "mtp id");
        hip_ok(hipMemcpyAsync(mz.data(), m_mz, sizeof(mz), hipMemcpyDeviceToHost, stream), "mtp mz");
        hip_ok(hipMemcpyAsync(&f, mtp_flag, 4, hipMemcpyDeviceToHost, stream), "mtp flag");
        hip_ok(hipStreamSynchronize(stream), "mtp sync");
    }
    std::vector<Exchange::MergeRow> m(R);
    for (unsigned j = 0; j < R; ++j) m[j] = Exchange::MergeRow{v[j], id[j], f | inherited_flag};
    ctl.replay_flag = 0;
    ctl.mtp_max = mz[0];
    ctl.mtp_sum = mz[1];
    xch->merge(m.data(), R, ctl, stream);
    Engine::MtpOut out;
    for (unsigned j = 0; j < R; ++j) {
        out.id.push_back(m[j].id);
        out.flagged = out.flagged || m[j].flag != 0;
    }
    // the argmax logit equals the merged max M, so its probability is exp(M - M) / Z = 1 / Z
    out.confidence = ctl.mtp_sum > 0.0F ? 1.0F / ctl.mtp_sum : 0.0F;
    return out;
}

std::vector<Engine::MtpOut> Engine::Impl::mtp_batch(std::span<const Engine::MtpWindow> windows,
                                     std::span<Exchange::MergeCtl> controls) {
    if (!opt.mtp || layers.empty() || !layers.back().mtp || final_norm == nullptr)
        throw std::logic_error("mtp batch requires the drafter layer and head");
    if (windows.size() < 2 || windows.size() != controls.size())
        throw std::invalid_argument("mtp batch: windows / controls");
    constexpr unsigned max_rows = Engine::kMtpRows;
    std::array<std::uint32_t, max_rows> tokens{}, id{};
    std::array<float, max_rows> v{};
    std::array<std::array<float, 2>, max_rows> mz{};
    std::array<unsigned, max_rows> ends{};
    unsigned R = 0;
    for (std::size_t i = 0; i < windows.size(); ++i) {
        const auto& w = windows[i];
        if (w.tokens.empty() || w.tokens.size() > max_rows - R || !w.hidden ||
            w.slot >= opt.slots || (i && w.slot <= windows[i - 1].slot) ||
            w.pos >= opt.capacity || w.tokens.size() > opt.capacity - w.pos || no_mtp.at(w.slot))
            throw std::invalid_argument("mtp batch: invalid slot, position or width");
        for (const auto t : w.tokens) {
            if (t >= kVocab) throw std::out_of_range("token id");
            tokens[R++] = t;
        }
        ends[i] = R;
    }
    select_exchange(ForwardKind::Mtp, R);
    mtp_slots.resize(R);
    mtp_positions.resize(R);
    mtp_rows.resize(R);
    unsigned begin = 0;
    for (std::size_t i = 0; i < windows.size(); ++i) {
        const auto& w = windows[i];
        const auto n = ends[i] - begin;
        // m_h is free at entry. Its gathered input is consumed by hnorm
        // before the same arena receives the drafter's output.
        hip_ok(hipMemcpyAsync(m_h + std::size_t{begin} * kHidden, w.hidden,
                              std::size_t{n} * kHidden * sizeof(float), hipMemcpyDeviceToDevice, stream), "mtp gather hidden");
        for (unsigned j = 0; j < n; ++j) {
            const unsigned r = begin + j;
            mtp_slots[r] = w.slot;
            mtp_positions[r] = w.pos + j;
            mtp_rows[r] = Row{w.slot, tokens[r], w.pos + j};
        }
        begin = ends[i];
    }
    mtp_cache_rows(m_h, std::span(tokens).first(R), false, nullptr, true);
    enqueue_head(R, mtp_flag, 1U, true);
    begin = 0;
    for (std::size_t i = 0; i < windows.size(); ++i) {
        const auto n = ends[i] - begin;
        hip_ok(hipMemcpyAsync(m_hs + std::size_t{windows[i].slot} * max_rows * kHidden,
                              m_h + std::size_t{begin} * kHidden, std::size_t{n} * kHidden * sizeof(float),
                              hipMemcpyDeviceToDevice, stream), "mtp scatter hidden");
        enqueue_mtp_confidence(logits + std::size_t{ends[i] - 1} * vocab_n,
                               mtp_pinned_reply ? static_cast<unsigned>(i) : 0U);
        hip_ok(hipGetLastError(), "mtp batch lse");
        if (!mtp_pinned_reply)
            hip_ok(hipMemcpyAsync(mz[i].data(), m_mz, sizeof(mz[i]), hipMemcpyDeviceToHost, stream), "mtp batch mz");
        begin = ends[i];
    }
    std::array<unsigned, max_rows> flags{};
    if (mtp_pinned_reply) {
        read_mtp_reply(std::span(v).first(R), std::span(id).first(R), std::span(flags).first(R),
                       std::span(mz).first(windows.size()));
    } else {
        hip_ok(hipMemcpyAsync(v.data(), amv, R * 4, hipMemcpyDeviceToHost, stream), "mtp batch v");
        hip_ok(hipMemcpyAsync(id.data(), ami, R * 4, hipMemcpyDeviceToHost, stream), "mtp batch id");
        hip_ok(hipMemcpyAsync(flags.data(), mtp_flag, R * sizeof(unsigned), hipMemcpyDeviceToHost, stream), "mtp batch flags");
        hip_ok(hipStreamSynchronize(stream), "mtp batch sync");
    }
    std::array<Exchange::MergeRow, max_rows> merged{};
    for (unsigned r = 0; r < R; ++r) merged[r] = {v[r], id[r], flags[r]};
    for (std::size_t i = 0; i < controls.size(); ++i) {
        controls[i].replay_flag = 0;
        controls[i].mtp_max = mz[i][0];
        controls[i].mtp_sum = mz[i][1];
    }
    xch->merge_batch(std::span(merged).first(R), controls, std::span(ends).first(windows.size()), stream);
    std::vector<Engine::MtpOut> out(windows.size());
    begin = 0;
    for (std::size_t i = 0; i < windows.size(); ++i) {
        for (unsigned r = begin; r < ends[i]; ++r) {
            out[i].id.push_back(merged[r].id);
            // A drafter fault suppresses offers. Every emitted token still comes from target verification.
            out[i].flagged = out[i].flagged || merged[r].flag != 0;
        }
        const auto sum = controls[i].mtp_sum;
        out[i].confidence = sum > 0.0F ? 1.0F / sum : 0.0F;
        begin = ends[i];
    }
    return out;
}

// ---- speculative verify (design notes v3, approved arithmetic contract)
Engine::VerifyOut Engine::Impl::verify(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t p, Exchange::MergeCtl& ctl) {
    if (!opt.spec) throw std::logic_error("verify needs Options::spec");
    if (opt.layers != kLayers && !smoke_head) throw std::logic_error("verify needs all 45 layers");
    const auto R = static_cast<unsigned>(tokens.size());
    if (R == 0 || R > 8) throw std::invalid_argument("verify: 1..8 rows");
    if (slot >= opt.slots || p + R > opt.capacity) throw std::out_of_range("verify: slot / capacity (clamp K first)");
    hip_ok(hipMemsetAsync(row_flag, 0, R * 4, stream), "row flags");
    hip_ok(hipMemsetAsync(replay_flag, 0, 4, stream), "replay flag");
    const SpecRows sp{slot, pending[slot], cur[slot], row_flag, replay_flag};
    pending[slot] = 0;  // consumed by this call whatever the outcome (stored by the replay); commit sets it again
    std::vector<Row> rows(R);
    for (unsigned j = 0; j < R; ++j) rows[j] = Row{slot, tokens[j], p + j};
    return verify_rows(rows, sp, ctl);
}

Engine::VerifyOut Engine::Impl::verify_multi(std::span<const Row> rows, Exchange::MergeCtl& ctl) {
    if (!opt.spec) throw std::logic_error("verify needs Options::spec");
    if (opt.layers != kLayers && !smoke_head) throw std::logic_error("verify needs all 45 layers");
    const auto R = static_cast<unsigned>(rows.size());
    if (R == 0 || R > opt.step_rows) throw std::invalid_argument("verify_multi: target row capacity");
    std::vector<SpecSeg> seg;
    for (unsigned r = 0; r < R; ++r) {
        if (rows[r].slot >= opt.slots || rows[r].pos >= opt.capacity) throw std::out_of_range("verify_multi: slot / capacity");
        if (r > 0 && rows[r].slot == rows[r - 1].slot) {
            if (rows[r].pos != rows[r - 1].pos + 1) throw std::invalid_argument("verify_multi: a slot's rows need consecutive positions");
            if (++seg.back().n > decode_rows)
                throw std::invalid_argument("verify_multi: window exceeds its slot replay capacity");
            continue;
        }
        if (r > 0 && rows[r].slot < rows[r - 1].slot) throw std::invalid_argument("verify_multi: rows not sorted by slot");
        seg.push_back(SpecSeg{rows[r].slot, 0, 0, r, 1});
    }
    if (seg.size() == 1) {
        std::vector<std::uint32_t> t(R);
        for (unsigned r = 0; r < R; ++r) t[r] = rows[r].token;
        return verify(seg[0].slot, t, rows[0].pos, ctl);
    }
    if (!verify_multi_supported()) throw std::logic_error("verify_multi: the attention seam verifies one slot per call");
    hip_ok(hipMemsetAsync(row_flag, 0, R * 4, stream), "row flags");
    hip_ok(hipMemsetAsync(replay_flag, 0, 4, stream), "replay flag");
    for (auto& g : seg) {
        g.n_rep = pending[g.slot];
        g.cur = cur[g.slot];
        pending[g.slot] = 0;  // consumed whatever the outcome; each slot's commit sets it again
    }
    SpecRows sp{seg[0].slot, seg[0].n_rep, seg[0].cur, row_flag, replay_flag};
    sp.seg = seg.data();
    sp.nseg = static_cast<unsigned>(seg.size());
    return verify_rows(rows, sp, ctl);
}

// The verify forward + head + merge (rows prepared by verify / verify_multi, flags cleared).
Engine::VerifyOut Engine::Impl::verify_rows(std::span<const Row> rows, const SpecRows& sp, Exchange::MergeCtl& ctl) {
    const auto R = static_cast<unsigned>(rows.size());
    if (layers_forward(rows, opt.layers, ForwardKind::Verify, &sp, 0U, ~0U, nullptr, true, &ctl)) {
        if (decode_overlap) decode_overlap->prepare_next();
        try {
            static_cast<xfer::XferExchange&>(*xch).retire_forward();
        } catch (...) {
            // Transport failure releases the device wait. Retire the
            // captured host reply buffer before unwinding the round.
            (void)hipStreamSynchronize(stream);
            throw;
        }
        hip_ok(hipStreamSynchronize(stream), "pair verify reply");
        auto out = ::strix::serve::reply_to_verify<Engine::VerifyOut>(pair_verify.reply(), R, ctl);
        ++prof.calls;
        return out;
    }
    enqueue_head(R, row_flag, 1U);
    std::vector<Exchange::MergeRow> m(R);
    if (decode_overlap && R <= decode_rows) {
        decode_readback.submit(stream, 3U * R + 1U,
            [&](auto staging, auto copy) {
                copy(staging.first(R), amv);
                copy(staging.subspan(R, R), ami);
                copy(staging.subspan(2U * R, R), row_flag);
                copy(staging.last(1U), replay_flag);
            }, ::strix::serve::DeviceDecodeReadback::NoMainWork{});
        decode_overlap->prepare_next();
        const auto reply = decode_readback.receive();
        for (unsigned j = 0; j < R; ++j)
            m[j] = Exchange::MergeRow{std::bit_cast<float>(reply[j]), reply[R + j], reply[2U * R + j]};
        ctl.replay_flag = reply.back();
    } else {
        std::vector<float> v(R);
        std::vector<std::uint32_t> id(R), fl(R);
        unsigned rf = 0;
        hip_ok(hipMemcpyAsync(v.data(), amv, R * 4, hipMemcpyDeviceToHost, stream), "verify v");
        hip_ok(hipMemcpyAsync(id.data(), ami, R * 4, hipMemcpyDeviceToHost, stream), "verify id");
        hip_ok(hipMemcpyAsync(fl.data(), row_flag, R * 4, hipMemcpyDeviceToHost, stream), "verify flags");
        hip_ok(hipMemcpyAsync(&rf, replay_flag, 4, hipMemcpyDeviceToHost, stream), "verify replay flag");
        hip_ok(hipStreamSynchronize(stream), "verify sync");
        for (unsigned j = 0; j < R; ++j) m[j] = Exchange::MergeRow{v[j], id[j], fl[j]};
        ctl.replay_flag = rf;
    }
    xch->merge(m.data(), R, ctl, stream);
    Engine::VerifyOut out;
    out.replay_flag = ctl.replay_flag != 0;
    for (unsigned j = 0; j < R; ++j) {
        out.id.push_back(m[j].id);
        out.flag.push_back(m[j].flag);
    }
    ++prof.calls;
    return out;
}

void Engine::Impl::commit(std::uint32_t slot, unsigned rows, std::uint64_t) {
    if (!opt.spec) throw std::logic_error("commit needs Options::spec");
    if (rows == 0 || rows > 8) throw std::invalid_argument("commit: 1..8 rows");
    cur.at(slot) = 1 - cur.at(slot);  // the verify's new rows (set 1 - cur) become the replay set
    pending.at(slot) = rows;
    // DSA: frontier only (positions >= p + rows are overwritten by later appends); MTP truncation lands with mtp.
}

void Engine::Impl::flush(std::uint32_t slot) {
    if (!opt.spec || pending.at(slot) == 0) return;
    const unsigned C = kda_heads * kKdaDim, n = pending[slot], cs = cur[slot];
    const std::size_t SZ = static_cast<std::size_t>(kda_heads) * kKdaDim * kKdaDim, CZ = 3ULL * C * 3;
    hip_ok(hipMemsetAsync(replay_flag, 0, 4, stream), "flush flag");
    for (LayerW& w : layers) {
        if (!w.kda) continue;
        const D::KdaDev kd{kda_heads, w.kdaw.conv, w.kdaw.A_log, w.kdaw.dt_bias, w.kdaw.o_norm};
        const std::size_t set = (static_cast<std::size_t>(slot) * 2 + cs) * 8;
        const std::size_t nxt = (static_cast<std::size_t>(slot) * 2 + 1 - cs) * 8;
        D::kda_verify(kd, w.kst.rep_qkv + set * 3 * C, w.kst.rep_scr + set * kda_heads * 4 * kKdaDim,
                      w.kst.rep_beta + set * kda_heads, n, nullptr, nullptr, nullptr, nullptr, 0, w.kst.S + slot * SZ,
                      w.kst.conv + slot * CZ, w.kst.rep_scr + nxt * kda_heads * 4 * kKdaDim, w.kst.rep_beta + nxt * kda_heads,
                      part, part, replay_flag, row_flag, stream);
    }
    pending[slot] = 0;
    unsigned rf = 0;
    hip_ok(hipMemcpyAsync(&rf, replay_flag, 4, hipMemcpyDeviceToHost, stream), "flush flag");
    hip_ok(hipStreamSynchronize(stream), "flush sync");
    if (rf) throw std::runtime_error("non-finite value in a committed KDA row (C2) at flush");
}

Engine::VerifyOut Engine::verify(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t p, Exchange::MergeCtl& ctl) {
    return impl_->verify(slot, tokens, p, ctl);
}
void Engine::commit(std::uint32_t slot, unsigned rows, std::uint64_t p) { impl_->commit(slot, rows, p); }
void Engine::flush(std::uint32_t slot) { impl_->flush(slot); }
Engine::MtpOut Engine::mtp(std::uint32_t slot, const float* h, std::span<const std::uint32_t> tokens, std::uint64_t mtp_pos0,
                           Exchange::MergeCtl& ctl) {
    return impl_->mtp(slot, h, tokens, mtp_pos0, ctl);
}
const float* Engine::mtp_hidden() const { return impl_->m_h; }
const float* Engine::mtp_hidden(std::uint32_t slot) const {
    if (slot >= impl_->opt.slots || impl_->m_hs == nullptr) throw std::out_of_range("mtp_hidden: slot / MTP not loaded");
    return impl_->m_hs + static_cast<std::size_t>(slot) * 8 * kHidden;
}
Engine::VerifyOut Engine::verify_multi(std::span<const Row> rows, Exchange::MergeCtl& ctl) { return impl_->verify_multi(rows, ctl); }
bool Engine::verify_multi_supported() const { return impl_->verify_multi_supported(); }
std::vector<Engine::MtpOut> Engine::mtp_batch(std::span<const MtpWindow> windows, std::span<Exchange::MergeCtl> controls) {
    return impl_->mtp_batch(windows, controls);
}

}  // namespace strix::glm::engine
