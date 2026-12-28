#include "engine_impl.cuh"
#include "strix/spec/mtp/mtp_logits.hpp"

#include "../../cuda/core/head_emit.cuh"
namespace cuda_head = strix::cuda::core::head;

namespace strix::qwen35 {

// Verify pre-launch: the scatter gathers draft IDs from feed slots on device, then runs the same linear graph.
RowsOut CudaEngine::Impl::forward_fed(const std::uint32_t* host_ids, std::uint32_t nhost, const std::uint32_t* slot, const std::uint32_t* host_vals,
                    std::uint32_t k, LogitRows want) {
    const std::uint32_t rows = nhost + k;
    if (!mtp_ok) throw std::runtime_error("forward_rows_fed: no MTP feed (no MTP tensors loaded)");
    if (rows == 0 || rows > cc::kMaxShortRows || nhost > rows) throw std::runtime_error("forward_rows_fed: rows must be 1..32");
    core::validate_token_ids(host_ids, nhost, c.vocab);
    StepUpload in{};
    in.step = linear_inputs(nullptr, rows, committed);
    for (std::uint32_t i = 0; i < rows; ++i) in.feed_indices[i] = spec::DraftFeed::kHost;
    for (std::uint32_t i = 0; i < nhost; ++i) in.step.row[i].token = host_ids[i];
    for (std::uint32_t j = 0; j < k; ++j) {
        if (slot[j] == spec::DraftFeed::kHost) {
            core::validate_token_ids(&host_vals[j], 1, c.vocab);
            in.step.row[nhost + j].token = host_vals[j];
        } else {
            if (slot[j] >= CudaEngine::kMtpFeedSlots) throw std::runtime_error("forward_rows_fed: feed slot out of range");
            in.feed_indices[nhost + j] = slot[j];
        }
    }
    window_prologue(rows);
    upload_step(d_step, in, offsetof(StepUpload, feed_indices) + rows * sizeof(in.feed_indices[0]));
    CK(si::enqueue(&d_step->step, si::FedRows{{d_pos, d_ids.data(), d_ids.size()}, {d_feed, d_step->feed_indices}},
                  in.step.h.rows, s));
    tree_mode = false;  // a fed verify is a linear window
    last_tree = false;
    return run_rows(rows, want);
}

void CudaEngine::Impl::mtp_feed_read_async(std::uint32_t n) {
    if (!mtp_ok || n > CudaEngine::kMtpFeedSlots) throw std::runtime_error("mtp_feed_read_async: no MTP tensors or bad count");
    CK(cudaMemcpyAsync(h_feed, d_feed, static_cast<std::size_t>(n) * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaEventRecord(feed_ev.get(), s));
}

void CudaEngine::Impl::mtp_feed_wait(std::uint32_t n, std::uint32_t* host) {
    if (!mtp_ok || n > CudaEngine::kMtpFeedSlots) throw std::runtime_error("mtp_feed_wait: no MTP tensors or bad count");
    CK(cudaEventSynchronize(feed_ev.get()));
    std::copy(h_feed, h_feed + n, host);
}

void CudaEngine::Impl::set_draft_rows(strix::spec::DraftRows* r) {
    if (r) {
        if (!mtp_ok) throw std::runtime_error("set_draft_rows: no MTP tensors loaded");
        if (head.format != cc::WeightFormat::nvfp4 || r->group() != 16 || head.out != c.vocab || r->vocab() != c.vocab ||
            r->rows() == 0)
            throw std::runtime_error("set_draft_rows: needs an NVFP4 lm_head and 16-row groups over the model vocabulary");
        if (r != drows && r->capacity() <= dhead_slots) r->invalidate();  // another subset may have filled the buffer
        if (r->capacity() > dhead_slots) {  // grow-only; the old buffers stay owned by `allocations`
            dhead = alloc<unsigned char>(static_cast<std::size_t>(r->capacity()) * cc::nvfp4_bytes(16, head.in));
            d_dmap = alloc<std::uint32_t>(r->capacity());
            dhead_slots = r->capacity();
            r->invalidate();  // a new buffer holds nothing yet
        }
    }
    drows = r;
}

// Copies the subset's new tiles (runs of consecutive source tiles in one copy) and their table entries, in stream order.
void CudaEngine::Impl::draft_rows_sync() {
    const auto& g = drows->groups();
    const std::uint32_t from = drows->materialised(), to = drows->slots();
    if (from >= to) return;
    const std::size_t tile = cc::nvfp4_bytes(16, head.in);
    const auto* src = static_cast<const unsigned char*>(head.data);
    for (std::uint32_t a = from; a < to;) {
        std::uint32_t b = a + 1;
        while (b < to && g[b] == g[b - 1] + 1) ++b;
        CK(cudaMemcpyAsync(dhead + a * tile, src + static_cast<std::size_t>(g[a]) * tile, (b - a) * tile, cudaMemcpyDeviceToDevice, s));
        a = b;
    }
    CK(cudaMemcpyAsync(d_dmap + from, g.data() + from, (to - from) * sizeof(std::uint32_t), cudaMemcpyHostToDevice, s));
    drows->mark_materialised();
}

// K/V-only MTP rows: the same inputs and kernels as mtp() up to the MTP layer's kv_store; nothing else is computed and no
// output is produced (the chain's catch-up chunks whose block output and draft are never read). Eager (no graph).
void CudaEngine::Impl::mtp_linear_inputs(const std::uint32_t* tokens, std::uint32_t rows, std::uint32_t pos0) {
    StepUpload in{};
    in.step = linear_inputs(tokens, rows, pos0);
    upload_step(d_mstep, in);
    CK(si::enqueue(&d_mstep->step, si::Linear{{d_mpos, d_mids.data(), d_mids.size()}}, in.step.h.rows, s));
}

void CudaEngine::Impl::mtp_kv(const std::uint32_t* next_tokens, const float* hidden_dev, std::uint32_t rows, std::uint32_t pos0) {
    if (!mtp_ok) throw std::runtime_error("mtp_kv: no MTP tensors loaded");
    if (rows == 0 || rows > cc::kMaxShortRows) throw std::runtime_error("mtp_kv: bad rows/pos0");
    core::require_capacity(pos0, rows, opt.max_positions);
    core::validate_token_ids(next_tokens, rows, c.vocab);
    mtp_linear_inputs(next_tokens, rows, pos0);
    mtp_body(hidden_dev, rows, true);
}

// MTP K/V rows [pos0, pos0 + rows) to the host, head-major (cache layout [kv_heads][max_positions][head_dim]).
void CudaEngine::Impl::mtp_kv_read(std::uint32_t pos0, std::uint32_t rows, std::uint16_t* k_host, std::uint16_t* v_host) {
    if (!mtp_ok) throw std::runtime_error("mtp_kv_read: no MTP tensors loaded");
    if (rows == 0 || pos0 > opt.max_positions || rows > opt.max_positions - pos0)
        throw std::runtime_error("mtp_kv_read: rows outside the cache");
    const std::size_t D = c.head_dim, row_bytes = D * sizeof(__nv_bfloat16);
    const std::size_t width = static_cast<std::size_t>(rows) * row_bytes, pitch = opt.max_positions * row_bytes;
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy2DAsync(k_host, width, mkc + pos0 * D, pitch, width, c.kv_heads, cudaMemcpyDeviceToHost, s));
    CK(cudaMemcpy2DAsync(v_host, width, mvc + pos0 * D, pitch, width, c.kv_heads, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
}

CudaEngine::MtpOut CudaEngine::Impl::mtp(const std::uint32_t* next_tokens, const float* hidden_dev, std::uint32_t rows, std::uint32_t pos0, bool want_top) {
    if (!mtp_ok) throw std::runtime_error("mtp_forward: no MTP tensors loaded");
    if (rows == 0 || rows > cc::kMaxShortRows) throw std::runtime_error("mtp_forward: bad rows/pos0");
    core::require_capacity(pos0, rows, opt.max_positions);
    core::validate_token_ids(next_tokens, rows, c.vocab);
    mtp_linear_inputs(next_tokens, rows, pos0);
    mtp_body_launch(hidden_dev, rows);
    CudaEngine::MtpOut o;
    if (want_top) mtp_head(rows, nullptr, o);
    o.hidden_pre = mx;
    o.hidden_post = mxn;
    return o;
}

// Device-fed chain step (one row): input id by value (in_host) or from feed slot in_slot; the draft goes to slot out_slot.
CudaEngine::MtpOut CudaEngine::Impl::mtp_fed(const std::uint32_t* in_host, std::uint32_t in_slot, std::uint32_t out_slot, const float* hidden_dev,
                           std::uint32_t pos, bool want_top) {
    if (!mtp_ok) throw std::runtime_error("mtp_step_fed: no MTP tensors loaded");
    if (in_slot >= CudaEngine::kMtpFeedSlots || out_slot >= CudaEngine::kMtpFeedSlots)
        throw std::runtime_error("mtp_step_fed: feed slot out of range");
    core::require_capacity(pos, 1, opt.max_positions);
    if (in_host) {
        core::validate_token_ids(in_host, 1, c.vocab);
        mtp_linear_inputs(in_host, 1, pos);
    } else {  // the slot holds an argmax id of an earlier step (< vocab by construction)
        StepUpload in{};
        in.step = linear_inputs(nullptr, 1, pos);
        in.feed_indices[0] = in_slot;
        upload_step(d_mstep, in, offsetof(StepUpload, feed_indices) + sizeof(in_slot));
        CK(si::enqueue(&d_mstep->step, si::FedRow{{d_mpos, d_mids.data(), d_mids.size()}, {d_feed, d_mstep->feed_indices}},
                       in.step.h.rows, s));
    }
    mtp_body_launch(hidden_dev, 1);
    CudaEngine::MtpOut o;
    if (want_top) mtp_head(1, d_feed + out_slot, o);
    o.hidden_pre = mx;
    o.hidden_post = mxn;
    return o;
}

// MTP round (CudaEngine::mtp_slot_rows): rows of several slots in ONE MTP pass, each at its own slot and position
// (slot MTP caches, RowMap as forward_slots). The rows' hidden inputs are gathered before the pass, so a row may write
// its hidden output over its own input. Rows of one slot are causal inside the call, in order.
void CudaEngine::Impl::mtp_slot_rows(const CudaEngine::MtpSlotRow* rows, std::uint32_t n, bool post) {
    if (!mtp_ok || !ss.mtp_k) throw std::runtime_error("mtp_slot_rows: no slot MTP caches");
    if (n == 0 || n > cc::kMaxShortRows) throw std::runtime_error("mtp_slot_rows: short MTP capacity exceeded");
    const std::uint32_t H = c.hidden;
    std::uint32_t ids[cc::kMaxShortRows], pos[cc::kMaxShortRows], slot[cc::kMaxShortRows];
    for (std::uint32_t r = 0; r < n; ++r) {
        const auto& row = rows[r];
        if (row.slot >= ss.n) throw std::runtime_error("mtp_slot_rows: slot out of range");
        core::require_capacity(row.pos, 1, opt.max_positions);
        ids[r] = row.dev_id ? 0U : row.host_id;
        pos[r] = row.pos;
        slot[r] = row.slot;
        CK(cudaMemcpyAsync(d_rgather + std::size_t(r) * H, row.hidden, H * sizeof(float), cudaMemcpyDeviceToDevice, s));
    }
    for (std::uint32_t r = 0; r < n; ++r)
        if (!rows[r].dev_id) core::validate_token_ids(&ids[r], 1, c.vocab);
    CK(cudaMemcpyAsync(d_mids.data(), ids, n * 4, cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(d_rpos, pos, n * 4, cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(d_rslot, slot, n * 4, cudaMemcpyHostToDevice, s));
    for (std::uint32_t r = 0; r < n; ++r)
        if (rows[r].dev_id) CK(cudaMemcpyAsync(d_mids.data() + r, rows[r].dev_id, 4, cudaMemcpyDeviceToDevice, s));
    const cc::RowMap rm{d_rpos, d_rslot, ss.kv_stride};
    mtp_body(d_rgather, n, false, &rm);
    CudaEngine::MtpOut o;
    bool want = false;
    for (std::uint32_t r = 0; r < n; ++r) want = want || rows[r].top_out;
    if (want) mtp_head(n, nullptr, o);
    for (std::uint32_t r = 0; r < n; ++r) {
        if (rows[r].top_out) CK(cudaMemcpyAsync(rows[r].top_out, d_mtop + r, 4, cudaMemcpyDeviceToDevice, s));
        if (rows[r].hidden_out)
            CK(cudaMemcpyAsync(rows[r].hidden_out, (post ? mxn : mx) + std::size_t(r) * H, H * sizeof(float),
                               cudaMemcpyDeviceToDevice, s));
    }
}

void CudaEngine::Impl::mtp_round_read(std::uint32_t n, std::uint32_t* host) {
    if (!d_rfeed || n > CudaEngine::kMtpRoundFeed) throw std::runtime_error("mtp_round_read: bad count");
    CK(cudaMemcpyAsync(host, d_rfeed, std::size_t(n) * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
}

void CudaEngine::Impl::mtp_feed_put(std::uint32_t slot, const std::uint32_t* top_dev) {
    if (!mtp_ok || slot >= CudaEngine::kMtpFeedSlots) throw std::runtime_error("mtp_feed_put: no MTP tensors or bad slot");
    CK(cudaMemcpyAsync(d_feed + slot, top_dev, 4, cudaMemcpyDeviceToDevice, s));
    if (!ru_on) return;  // no runner-ups: the read returns none without touching these slots
    // runner-up (and its gap) of a draft-head row travels with its id (the flush puts the last chunk row's prediction in
    // slot 0); any other source has no runner-up: the slots are cleared (0xFF..: none / NaN) so a stale one is never read
    const auto a = reinterpret_cast<std::uintptr_t>(top_dev), b0 = reinterpret_cast<std::uintptr_t>(d_mtop);
    std::uint32_t* const ru_slot = d_feed + CudaEngine::kMtpFeedSlots + slot;
    std::uint32_t* const gap_slot = d_feed + 2 * CudaEngine::kMtpFeedSlots + slot;
    if (a >= b0 && a < b0 + static_cast<std::uintptr_t>(RM) * 4) {
        CK(cudaMemcpyAsync(ru_slot, d_mtop2 + (top_dev - d_mtop), 4, cudaMemcpyDeviceToDevice, s));
        CK(cudaMemcpyAsync(gap_slot, d_mgap + (top_dev - d_mtop), 4, cudaMemcpyDeviceToDevice, s));
    } else {
        CK(cudaMemsetAsync(ru_slot, 0xFF, 4, s));
        CK(cudaMemsetAsync(gap_slot, 0xFF, 4, s));
    }
}

// ids + runner-ups (+ gaps) of n feed slots in one synchronization. Runner-ups off: host2 = none, gaps = NaN, and only
// the ids are copied (the same device work as mtp_feed_read).
void CudaEngine::Impl::mtp_feed_read2(std::uint32_t n, std::uint32_t* host, std::uint32_t* host2, float* gaps) {
    if (!mtp_ok || n > CudaEngine::kMtpFeedSlots) throw std::runtime_error("mtp_feed_read2: no MTP tensors or bad count");
    CK(cudaMemcpyAsync(host, d_feed, static_cast<std::size_t>(n) * 4, cudaMemcpyDeviceToHost, s));
    if (ru_on) {
        CK(cudaMemcpyAsync(host2, d_feed + CudaEngine::kMtpFeedSlots, static_cast<std::size_t>(n) * 4, cudaMemcpyDeviceToHost, s));
        if (gaps)
            CK(cudaMemcpyAsync(gaps, d_feed + 2 * CudaEngine::kMtpFeedSlots, static_cast<std::size_t>(n) * 4, cudaMemcpyDeviceToHost,
                               s));
    } else {
        std::fill(host2, host2 + n, 0xFFFFFFFFu);
        if (gaps) std::fill(gaps, gaps + n, std::numeric_limits<float>::quiet_NaN());
    }
    CK(cudaStreamSynchronize(s));
}

void CudaEngine::Impl::mtp_feed_read(std::uint32_t n, std::uint32_t* host) {
    if (!mtp_ok || n > CudaEngine::kMtpFeedSlots) throw std::runtime_error("mtp_feed_read: no MTP tensors or bad count");
    CK(cudaMemcpyAsync(host, d_feed, static_cast<std::size_t>(n) * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
}

// MTP block body on rows whose ids / positions are in d_mids / d_mpos: mx = block output, mxn = shared-head norm of mx.
void CudaEngine::Impl::mtp_body(const float* hidden_dev, std::uint32_t rows, bool kv_only, const cc::RowMap* slots) {
    const std::uint32_t H = c.hidden;
    const cc::GroupedView src{rows, 1, H, H, H}, dst{rows, 1, H, 2 * H, H};
    CK(cc::embedding_rows(embd, d_mids.data(), mtmp, rows, s));
    CK(cc::rmsnorm(mtmp, src, m_enorm, mcat, dst, c.rms_eps, s));
    CK(cc::rmsnorm(hidden_dev, src, m_hnorm, mcat + H, dst, c.rms_eps, s));
    CK(cc::dense_rows(m_eh, mcat, mx, rows, nullptr, s, opt.dense_arithmetic));
    const cc::GroupedView hv{rows, 1, H, H, H};
    CK(cc::rmsnorm(mx, hv, M.attn_norm, mxn, hv, c.rms_eps, s));
    const Bufs b = slots ? Bufs{mx, mxn, nullptr, ss.mtp_k, ss.mtp_v, *slots} : Bufs{mx, mxn, d_mpos, mkc, mvc};
    attn_mixer(M, b, rows, kv_only);
    if (kv_only) return;  // K/V written; block output, mtp.norm and the head are not wanted
    mlp(M, b, rows);
    // mx holds the block output (pre mtp.norm); the hidden export needs it intact, so normalise into mxn.
    CK(cc::rmsnorm(mx, hv, m_shnorm, mxn, hv, c.rms_eps, s));
}

// A chain step (rows 1, stable hidden pointer = the chain's carry) replays one captured graph of the body: ids and position
// are device-side, as in the verify graph, so the same operands run without ~24 stream-ordered launch gaps. The first call
// per pointer runs eagerly (any lazy workspace growth happens outside a capture); flush chunks (rows > 1) stay eager.
void CudaEngine::Impl::mtp_body_launch(const float* hidden_dev, std::uint32_t rows) {
    if (!graphs_on || rows != 1U) {
        mtp_body(hidden_dev, rows);
        return;
    }
    const MtpGraphKey key{hidden_dev, mkc};
    const auto sessions = std::size_t{ss.n} + 1U;
    for (auto& [p, g] : mtp_graphs)
        if (p == key) {
            if (g.installed()) g.launch(s);
            else mtp_body(hidden_dev, rows);
            return;
        }
    if (std::find(mtp_eager.begin(), mtp_eager.end(), key) == mtp_eager.end()) {
        if (mtp_eager.size() >= 8U * sessions) mtp_eager.erase(mtp_eager.begin());
        mtp_eager.push_back(key);
        mtp_body(hidden_dev, rows);
        return;
    }
    ::strix::serve::ForwardGraph graph;
    bool capturing = false;
    const auto enqueue = [&] { mtp_body(hidden_dev, rows); };
    const bool recorded = graph.record(s, capturing, enqueue, true);
    if (mtp_graphs.size() >= 4U * sessions) mtp_graphs.erase(mtp_graphs.begin());
    mtp_graphs.emplace_back(key, std::move(graph));
    if (recorded) mtp_graphs.back().second.launch(s);
    else {
        (void)cudaGetLastError();
        enqueue();
    }
}

// Draft head on mxn rows -> o.logits / o.top (token ids); feed_out (device-fed chain) also receives the last row's id.
// With runner-ups on (ru_on), the runner-up and the logit gap of every row (d_mtop2 / d_mgap, and the feed slot's) come
// from the same argmax launches; off, the plain argmax launches run (top-1 ids are the same comparisons either way).
void CudaEngine::Impl::mtp_head(std::uint32_t rows, std::uint32_t* feed_out, CudaEngine::MtpOut& o) {
    std::uint32_t* const feed_gap = feed_out ? feed_out + 2 * CudaEngine::kMtpFeedSlots : nullptr;
    if (drows) {  // draft-only subset head: same tiles, compact out; ids mapped back on the device
        draft_rows_sync();
        cc::DenseWeight w = head;
        w.data = dhead;
        w.out = drows->rows();
        CK(cc::dense_rows(w, mxn, mlogits, rows, nullptr, s, opt.dense_arithmetic));
        if (ru_on) {
            CK(cc::argmax2_rows(mlogits, w.out, rows, d_mtop, d_mtop2, d_argws, s, d_mgap));
            CK(cuda_head::enqueue_draft_remap<true>(d_mtop, d_dmap, rows, 16U, feed_out, s,
                                                    d_mtop2, feed2(feed_out), d_mgap, feed_gap));
        } else {
            CK(cc::argmax_rows(mlogits, w.out, rows, d_mtop, d_argws, s));
            CK(cuda_head::enqueue_draft_remap(d_mtop, d_dmap, rows, 16U, feed_out, s));
        }
    } else {
        CK(cc::dense_rows(head, mxn, mlogits, rows, nullptr, s, opt.dense_arithmetic));
        if (ru_on) CK(cc::argmax2_rows(mlogits, c.vocab, rows, d_mtop, d_mtop2, d_argws, s, d_mgap));
        else CK(cc::argmax_rows(mlogits, c.vocab, rows, d_mtop, d_argws, s));
        if (feed_out) {
            if (ru_on)
                CK(cuda_head::enqueue_draft_remap<true>(d_mtop, nullptr, rows, 16U, feed_out, s,
                                                        d_mtop2, feed2(feed_out), d_mgap, feed_gap));
            else
                CK(cuda_head::enqueue_draft_remap(d_mtop, nullptr, rows, 16U, feed_out, s));
        }
    }
    o.logits_rows = rows;
    o.logits = mlogits;
    o.top = d_mtop;
}

void CudaEngine::set_draft_rows(strix::spec::DraftRows* rows) { p_->set_draft_rows(rows); }

void CudaEngine::read_mtp_logits(const MtpOut& out, std::uint32_t row, std::vector<float>& logits,
                                 std::vector<std::uint32_t>& ids) const {
    const auto pitch = p_->drows ? p_->drows->rows() : p_->c.vocab;
    spec::read_mtp_row(out.logits, out.logits_rows, row, pitch, p_->drows, logits, ids,
                       [&](const float* src, float* dst, std::size_t count) {
        CK(cudaMemcpyAsync(dst, src, count * sizeof(float), cudaMemcpyDeviceToHost, p_->s));
        CK(cudaStreamSynchronize(p_->s));
    });
}

CudaEngine::MtpOut CudaEngine::mtp_forward(const std::uint32_t* next_tokens, const float* hidden_dev, std::uint32_t rows,
                                           std::uint32_t pos0, bool want_top) {
    return p_->mtp(next_tokens, hidden_dev, rows, pos0, want_top);
}
void CudaEngine::mtp_kv(const std::uint32_t* next_tokens, const float* hidden_dev, std::uint32_t rows, std::uint32_t pos0) {
    p_->mtp_kv(next_tokens, hidden_dev, rows, pos0);
}
void CudaEngine::mtp_kv_read(std::uint32_t pos0, std::uint32_t rows, std::uint16_t* k_host, std::uint16_t* v_host) const {
    p_->mtp_kv_read(pos0, rows, k_host, v_host);
}
CudaEngine::MtpOut CudaEngine::mtp_step_fed(const std::uint32_t* in_host, std::uint32_t in_slot, std::uint32_t out_slot,
                                            const float* hidden_dev, std::uint32_t pos, bool want_top) {
    return p_->mtp_fed(in_host, in_slot, out_slot, hidden_dev, pos, want_top);
}
void CudaEngine::mtp_feed_put(std::uint32_t slot, const std::uint32_t* top_dev) { p_->mtp_feed_put(slot, top_dev); }
void CudaEngine::mtp_feed_read(std::uint32_t n, std::uint32_t* host) const { p_->mtp_feed_read(n, host); }
void CudaEngine::mtp_slot_rows(const MtpSlotRow* rows, std::uint32_t n, bool post) { p_->mtp_slot_rows(rows, n, post); }
std::uint32_t* CudaEngine::mtp_round_feed() { return p_->d_rfeed; }
void CudaEngine::mtp_round_read(std::uint32_t n, std::uint32_t* host) { p_->mtp_round_read(n, host); }
void CudaEngine::mtp_feed_read_async(std::uint32_t n) { p_->mtp_feed_read_async(n); }
void CudaEngine::mtp_feed_wait(std::uint32_t n, std::uint32_t* host) { p_->mtp_feed_wait(n, host); }
RowsOut CudaEngine::forward_rows_fed(const std::uint32_t* host_ids, std::uint32_t nhost, const std::uint32_t* slot,
                                     const std::uint32_t* host_vals, std::uint32_t k, LogitRows want) {
    return p_->forward_fed(host_ids, nhost, slot, host_vals, k, want);
}
void CudaEngine::mtp_feed_read2(std::uint32_t n, std::uint32_t* host, std::uint32_t* host2, float* gaps) const {
    p_->mtp_feed_read2(n, host, host2, gaps);
}

}  // namespace strix::qwen35
