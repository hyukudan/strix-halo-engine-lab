#include "engine_impl.hpp"

#include "../../attn_core/dense_decode.hpp"
#include "../../core/dense_linear.hpp"
#include "../../core/embedding_rows_hip.hpp"
#include "../../core/head_argmax_mapped_hip.hpp"
#include "../../core/row_copy_device.hpp"
#include "../../core/pointwise.hpp"
#include "strix/qwen35/iu4_draft_head.hpp"
#include "strix/session/embed_rows.hpp"
#include "strix/spec/draft/draft_rows.hpp"
#include "strix/spec/mtp/mtp_logits.hpp"

namespace strix::qwen35 {

// The one-launch form of an MTP slot pass (attn_core dense_decode launch_slots): row keys and the slots' MTP K/V planes.
struct HipEngine::Impl::MtpOneLaunch {
    attn_core::dense_decode::SlotKeys keys{};
    attn_core::dense_decode::SlotLinearCache<std::uint16_t> k{}, v{};
};

void HipEngine::Impl::forward_slots(std::span<const session::SlotRows> groups, std::span<const std::uint32_t> tokens,
                   unsigned eager, std::span<std::uint32_t> top) {
    const bool scores = own_end == cfg.layers;
    // A lone paged prompt above the packed width is a grouped pass of one member (resolve_slot_forward).
    const auto route = qwen35::resolve_slot_forward(tokens.size(), opt.packed_rows, groups.size(), eager, opt.packed_paged_kv);
    const bool lone = route == SlotForward::lone;
    const bool grouped = route == SlotForward::grouped;
    const auto limit = lone || (grouped && groups.size() == 1U) ? slot_prompt_rows()
        : grouped ? slot_group_rows() : opt.packed_rows;
    if (groups.empty() || groups.size() > slots.size() || eager > groups.size()
        || tokens.empty() || tokens.size() > limit || top.size() != tokens.size())
        throw std::invalid_argument("invalid packed Qwen forward");
    for (const auto& group : groups)
        if (group.slot >= slots.size() || !slots[group.slot].storage)
            throw std::invalid_argument("invalid packed Qwen slot group");
    const auto packed = std::span<const SlotGroup>(book.plan(groups, limit));
    const unsigned rows = book.planned_rows();
    if (rows != tokens.size()) throw std::invalid_argument("packed Qwen groups do not cover the tokens");
    const SlotImage* img = nullptr;
    for (const auto& group : packed) {
        const auto& candidate = slots[group.slot].image;
        if (candidate && group.pos0 < candidate->override_until) {
            if (packed.size() != 1U)
                throw std::logic_error("packed Qwen: image prefix rows must execute alone");
            img = candidate.get();
        }
    }
    std::vector<std::uint32_t> resolved_tokens;
    std::span<const std::uint32_t> run_tokens = tokens;
    if (img != nullptr) {
        resolved_tokens.assign(tokens.begin(), tokens.end());
        const unsigned base = packed.front().pos0;
        for (const auto& s : img->spans) {
            const std::uint64_t lo = std::max<std::uint64_t>(s.first, base);
            const std::uint64_t hi = std::min<std::uint64_t>(s.first + s.count, std::uint64_t(base) + rows);
            for (std::uint64_t p = lo; p < hi; ++p) {
                auto& id = resolved_tokens[static_cast<std::size_t>(p - base)];
                if (session::is_embed_id(id)) id = img->token;
                else if (id != img->token)
                    throw std::invalid_argument("packed Qwen: image span token disagrees with image binding");
            }
        }
        run_tokens = resolved_tokens;
    }
    core::validate_token_ids(run_tokens.data(), rows, cfg.vocab);
    struct ActiveImageScope {
        const SlotImage*& slot;
        const SlotImage* prev;
        ActiveImageScope(const SlotImage*& s, const SlotImage* next) : slot(s), prev(s) { slot = next; }
        ~ActiveImageScope() { slot = prev; }
    } img_scope(active_image, img);
    clear_staged();
    // STRIX_Q35_GDN_ROLLBACK=replay|tape: a packed window that stages slots keeps its prepared operands and coded
    // convolution samples in the round banks, so commit_slots publishes a partial prefix with one shared launch.
    packed_deferred = round_mode.has_value() && !grouped && eager < packed.size();
    score_rows = 0;
    score_prompt_count = 0;
    if (lone) {
        prefill_slot(packed.front(), run_tokens, top);
    } else {
        // The grouped prompt pass stages every lane's state and publishes it only after scoring succeeds.
        const unsigned in_place = grouped ? 0U : eager;
        std::array<std::uint32_t, HipEngine::max_packed_slots()> group_top{};
        bool backed = false;
        try {
            stage_slots(packed, in_place);
            backed = true;
            slot_out = run_range(own_begin, own_end, run_tokens.data(), rows,
                                 scores ? LogitRows::all : LogitRows::none, false, packed, eager);
            if (scores)
                HK(hipMemcpyAsync(grouped ? group_top.data() : top.data(), slot_out.top,
                                  (grouped ? packed.size() : rows) * sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream));
            HK(hipStreamSynchronize(stream));
            if (scores) pick.check("Qwen packed head");
        } catch (...) {
            (void)hipStreamSynchronize(stream);
            if (backed) {
                for (const auto& item : packed.subspan(in_place)) restore_staged(item);
            } else if (grouped) {
                for (const auto& item : packed) trim_slot(slots[item.slot], item.pos0);
            }
            throw;
        }
        if (grouped) {
            for (std::size_t i = 0; i < packed.size(); ++i) {
                const auto& item = packed[i];
                auto& slot = slots[item.slot];
                std::swap(slot.matrix, slot.spare);
                const auto row = item.row0 + item.rows - 1U;
                score_prompt_ends[i] = row;
                if (scores) top[row] = group_top[i];
            }
        }
    }
    book.finish_eager(eager);
    score_first = lone ? rows - 1U : 0U;
    score_rows = rows;
    if (grouped) score_prompt_count = static_cast<unsigned>(packed.size());
}

void HipEngine::Impl::stage_slots(std::span<const SlotGroup> packed, unsigned eager) {
    if (opt.packed_paged_kv) {
        for (const auto& item : packed) extend_slot(slots[item.slot], item.pos0 + item.rows);
    }
    if (n_gdn != 0U && !packed_deferred) {  // deferred windows leave the committed history intact
        for (const auto& item : packed.subspan(eager)) {
            auto& slot = slots[item.slot];
            HK(hipMemcpyAsync(slot.conv_backup, slot.conv, cb * n_gdn, hipMemcpyDeviceToDevice, stream));
        }
    }
}

void HipEngine::Impl::commit_slots(std::span<const std::uint32_t> keep) {
    book.check_accept(keep);  // a staged window, one count per group, each <= its rows
    const auto& staged = book.pending();
    for (std::size_t i = 0; i < staged.size(); ++i) {
        const auto& item = staged[i];
        auto& slot = slots[item.slot];
        const unsigned kept = keep[i];
        if (packed_deferred) {
            commit_deferred_slot(slot, item, kept);
        } else if (kept == item.rows) {
            std::swap(slot.matrix, slot.spare);
        } else {
            if (n_gdn != 0U)
                HK(hipMemcpyAsync(slot.conv, slot.conv_backup, cb * n_gdn, hipMemcpyDeviceToDevice, stream));
            if (kept != 0) {
                for (unsigned l = 0; l < cfg.layers; ++l) {
                    if (gdn_index[l] == ~0U) continue;
                    const std::size_t gi = gdn_index[l];
                    const std::size_t raw_row = gi * opt.packed_rows + item.row0;
                    auto g = gdn_step(L[l], kept);
                    g.qkv = raw_qkv + raw_row * GC;
                    g.beta = raw_beta + raw_row * GH;
                    g.gate = raw_gate + raw_row * GH;
                    g.core = core_r;
                    g.z += std::size_t(item.row0) * GV;
                    g.matrix = slot.matrix + gi * sb / sizeof(float);
                    g.conv_state = slot.conv + gi * cb / sizeof(std::uint16_t);
                    hip_gdn_decode_step_dims(g, stream);
                }
            }
        }
        trim_slot(slot, item.pos0 + kept);
    }
    book.commit(keep);
    score_rows = 0;
}

// A slot of a deferred packed window: verify left its matrix and conv history intact and wrote the final images to
// spare / conv_backup. The shared commit plan picks the source: none kept keeps the base, all kept publishes the final
// images, a partial prefix is recomputed from the prepared operands and coded samples in one launch over every GDN
// layer (hip_gdn_commit_partial_dims, the single-stream replay commit) instead of a full decode step per layer.
void HipEngine::Impl::commit_deferred_slot(Slot& slot, const SlotGroup& item, unsigned kept) {
    if (n_gdn == 0U) return;
    const auto plan = session::plan_recurrent_commit(session::RollbackMode::replay, item.rows, kept);
    using Source = session::RecurrentCommitSource;
    if (plan.source == Source::base) return;
    if (plan.source == Source::operands) {
        const std::size_t row = item.row0;
        hip_gdn_commit_partial_dims({
            .qkv = raw_qkv + row * GC, .beta = raw_beta + row * GH, .gate = raw_gate + row * GH,
            .matrix = slot.matrix, .checkpoint = nullptr, .matrix_out = slot.spare,
            .conv = slot.conv, .samples = conv_samples + row * GC, .conv_out = slot.conv_backup,
            .qkv_layer_stride = qkv_round_stride(), .scalar_layer_stride = scalar_round_stride(),
            .matrix_layer_stride = matrix_stride(), .checkpoint_layer_stride = 0,
            .conv_layer_stride = conv_stride(), .sample_layer_stride = qkv_round_stride(),
            .layers = n_gdn, .key_heads = cfg.gdn_key_heads, .value_heads = GH, .head_dim = cfg.gdn_key_dim,
            .taps = cfg.gdn_conv_kernel, .keep = plan.keep,
        }, stream);
    }
    std::swap(slot.matrix, slot.spare);
    std::swap(slot.conv, slot.conv_backup);
}

// Inputs are staged first (ids on the device, hidden rows into mtp_hin), so a row may write the hidden another row
// reads; attention runs per slot stretch (same slot, consecutive positions) on that slot's cache. Every other launch
// is mtp_layer's on n rows.
void HipEngine::Impl::mtp_slot_rows(const HipEngine::MtpSlotRow* rows, unsigned n, bool post) {
    if (!mtp.ok || !mtp_hin) throw std::logic_error("mtp_slot_rows: load_mtp, then configure_slots");
    if (n < 1U || n > kMaxRows) throw std::invalid_argument("mtp_slot_rows: rows must be 1..16");
    std::array<std::uint32_t, kMaxRows> host_ids{};
    std::array<AttnRun, kMaxRows> runs{};
    unsigned run_count = 0;
    for (unsigned r = 0; r < n; ++r) {
        if (!rows[r].hidden) throw std::invalid_argument("mtp_slot_rows: hidden input required");
        core::require_capacity(rows[r].pos, 1U, opt.max_positions);
        if (!rows[r].dev_id) {
            if (rows[r].host_id >= cfg.vocab) throw std::invalid_argument("mtp_slot_rows: token id out of range");
            host_ids[r] = rows[r].host_id;
        }
    }
    for (unsigned r = 0; r < n;) {
        auto& slot = mtp_slot(rows[r].slot, "mtp_slot_rows");
        unsigned e = r + 1U;
        while (e < n && rows[e].slot == rows[r].slot && rows[e].pos == rows[e - 1U].pos + 1U) ++e;
        runs[run_count++] = {r, e - r, rows[r].pos, mtp_k_of(slot), mtp_v_of(slot)};
        r = e;
    }
    HK(hipMemcpyAsync(mtp.ids, host_ids.data(), n * 4U, hipMemcpyHostToDevice, stream));
    for (unsigned r = 0; r < n; ++r)
        if (rows[r].dev_id) HK(hipMemcpyAsync(mtp.ids + r, rows[r].dev_id, 4U, hipMemcpyDeviceToDevice, stream));
    for (unsigned r = 0; r < n;) {  // hidden rows, contiguous sources in one copy
        unsigned e = r + 1U;
        while (e < n && rows[e].hidden == rows[e - 1U].hidden + H) ++e;
        HK(hipMemcpyAsync(mtp_hin + std::size_t(r) * H, rows[r].hidden, std::size_t(e - r) * H * 4U,
                          hipMemcpyDeviceToDevice, stream));
        r = e;
    }
    bool want_top = false;
    for (unsigned r = 0; r < n; ++r) want_top = want_top || rows[r].top_out;
    // STRIX_QWEN_PACKED_ATTN_ONE_LAUNCH: one attention launch over all rows when every slot's rows come in increasing
    // positions (no row then reads an MTP K/V row a later row of the pass writes, as with the stretches in row order).
    MtpOneLaunch one;
    bool one_launch = attn_one_launch() && n >= 2U;
    unsigned shift = 0;
    one_launch = one_launch && slot_shift(n, shift);
    std::array<unsigned, kMaxRows> group_slot{};
    std::array<std::int64_t, kMaxRows> last_pos{};
    unsigned groups = 0;
    for (unsigned r = 0; one_launch && r < n; ++r) {
        unsigned g = 0;
        while (g < groups && group_slot[g] != rows[r].slot) ++g;
        if (g == groups) {
            group_slot[groups] = rows[r].slot;
            last_pos[groups++] = -1;
        }
        one_launch = std::int64_t(rows[r].pos) > last_pos[g];
        last_pos[g] = rows[r].pos;
        one.keys.pos[r] = rows[r].pos;
        one.keys.base[r] = g << shift;
    }
    if (one_launch) {
        one.k.shift = one.v.shift = shift;
        for (unsigned g = 0; g < groups; ++g) {
            auto& slot = mtp_slot(group_slot[g], "mtp_slot_rows");
            one.k.base[g] = mtp_k_of(slot);
            one.v.base[g] = mtp_v_of(slot);
        }
    }
    const HipMtpOut o = mtp_layer(mtp.ids, mtp_hin, n, 0U, want_top, mtp.top, std::span<const AttnRun>(runs.data(), run_count),
                                  one_launch ? &one : nullptr);
    const float* hsrc = post ? o.hidden_post : o.hidden_pre;
    for (unsigned r = 0; r < n; ++r) {
        if (rows[r].top_out) HK(hipMemcpyAsync(rows[r].top_out, mtp.top + r, 4U, hipMemcpyDeviceToDevice, stream));
        if (rows[r].hidden_out)
            HK(hipMemcpyAsync(rows[r].hidden_out, hsrc + std::size_t(r) * H, std::size_t(H) * 4U, hipMemcpyDeviceToDevice, stream));
    }
    HK(hipGetLastError());
}

std::uint32_t* HipEngine::Impl::mtp_round_feed() {
    if (!round_feed) throw std::logic_error("mtp_round_feed: load_mtp, then configure_slots");
    return reinterpret_cast<std::uint32_t*>(round_feed);
}

void HipEngine::Impl::mtp_round_read(unsigned n, std::uint32_t* host) {
    if (!round_feed || n > HipEngine::kMtpRoundFeed) throw std::invalid_argument("mtp_round_read: no round feed or bad count");
    HK(hipMemcpyAsync(round_host, round_feed, std::size_t(n) * 4U, hipMemcpyDeviceToHost, stream));
    HK(hipStreamSynchronize(stream));
    pick.check("mtp_round_read");
    std::memcpy(host, round_host, std::size_t(n) * 4U);
}

void HipEngine::Impl::set_draft_rows(strix::spec::DraftRows* r) {
    if (r) {
        if (!mtp.ok) throw std::runtime_error("set_draft_rows: no MTP tensors loaded");
        if (head.fmt != kIu4Fmt || r->group() != kIu4DraftGroup || head.outputs != V || r->vocab() != V || r->rows() == 0)
            throw std::runtime_error("set_draft_rows: needs an IU4 lm_head and 16-row groups over the model vocabulary");
        if (r->capacity() > dmap_cap) {  // grow-only slot table
            if (d_dmap) { HK(hipStreamSynchronize(stream)); HK(hipFree(d_dmap)); d_dmap = nullptr; }
            alloc0(&d_dmap, std::size_t(r->capacity()) * 4U);
            dmap_cap = r->capacity();
        }
        if (r != drows) dcols = 0;  // another subset (or none) owned the compact head: lay it out again
    }
    drows = r;
}

// Gathers the subset's new slots (stream order). A subset that outgrows the compact layout gets a new column count and
// every slot is gathered again (iu4_draft_head.hpp).
void HipEngine::Impl::draft_rows_sync() {
    const auto& g = drows->groups();
    const std::uint32_t draft_slots = drows->slots();
    std::uint32_t from = drows->materialised();
    if (dcols == 0 || std::size_t(draft_slots) * kIu4DraftGroup > dcols) {
        dcols = iu4_draft_columns(drows->rows(), head.outputs);
        const std::size_t bytes = iu4_head_bytes(dcols, head.inputs);
        if (bytes > dhead_cap) {
            if (dhead) { HK(hipStreamSynchronize(stream)); HK(hipFree(dhead)); dhead = nullptr; }
            alloc0(&dhead, bytes);
            dhead_cap = bytes;
        }
        from = 0;
    }
    if (from < draft_slots) {
        for (const Iu4Copy& c : iu4_group_gather(head.inputs, head.outputs, dcols, g, from, draft_slots))
            HK(hipMemcpy2DAsync(dhead + c.dst, c.height > 1U ? c.dpitch : c.width, head.data + c.src, c.height > 1U ? c.spitch : c.width,
                                c.width, c.height, hipMemcpyDeviceToDevice, stream));
        HK(hipMemcpyAsync(d_dmap + from, g.data() + from, std::size_t(draft_slots - from) * 4U, hipMemcpyHostToDevice, stream));
    }
    drows->mark_materialised();
}

bool HipEngine::mtp_logits_available() const {
    // Split draft ranks exchange picks only.
    return !(p_->tp.on && p_->tp.split_draft);
}

void HipEngine::read_mtp_logits(const MtpOut& out, std::uint32_t row, std::vector<float>& logits,
                                std::vector<std::uint32_t>& ids) const {
    const auto pitch = p_->drows ? p_->dcols : p_->V;
    spec::read_mtp_row(out.logits, out.logits_rows, row, pitch, p_->drows, logits, ids,
                       [&](const float* src, float* dst, std::size_t count) {
        p_->materialize_logits(out.logits);
        HK(hipMemcpyAsync(dst, src, count * sizeof(float), hipMemcpyDeviceToHost, p_->stream));
        HK(hipStreamSynchronize(p_->stream));
        p_->pick.check("read_mtp_logits");
    });
}

HipMtpOut HipEngine::Impl::mtp_run(const std::uint32_t* next_tokens, const float* hidden_dev, unsigned n, unsigned pos0, bool want_top) {
    if (!mtp.ok) throw std::runtime_error("mtp_forward: no MTP tensors loaded");
    if (n < 1U || n > kMaxRows) throw std::invalid_argument("mtp_forward: rows must be 1..16");
    core::require_capacity(pos0, n, opt.max_positions);
    core::validate_token_ids(next_tokens, n, cfg.vocab);
    HK(hipMemcpyAsync(mtp.ids, next_tokens, n * 4U, hipMemcpyHostToDevice, stream));
    return mtp_layer(mtp.ids, hidden_dev, n, pos0, want_top, mtp.top);
}

// K/V-only MTP rows (MtpKvEngine): the layer of mtp_layer up to the K/V projections, then the shared prep kernel's k / v
// blocks only (attn_core::dense_decode::launch_kv). Same projection calls on the same operands as mtp_layer, so the cache
// bytes are the full step's. Nothing is read back and no output is produced.
void HipEngine::Impl::mtp_kv(const std::uint32_t* next_tokens, const float* hidden_dev, unsigned n, unsigned pos0) {
    deferred_mtp_head = {};
    if (!mtp.ok) throw std::runtime_error("mtp_kv: no MTP tensors loaded");
    if (n < 1U || n > kMaxRows) throw std::invalid_argument("mtp_kv: rows must be 1..16");
    core::require_capacity(pos0, n, opt.max_positions);
    core::validate_token_ids(next_tokens, n, cfg.vocab);
    HK(hipMemcpyAsync(mtp.ids, next_tokens, n * 4U, hipMemcpyHostToDevice, stream));
    if (tp.on && tp.split_draft) {  // the K/V of a split layer live in rank-local heads: the full call, no head
        (void)mtp_run_tp(mtp.ids, hidden_dev, n, pos0, false, mtp.top);
        return;
    }
    auto& y = mtp.blk;
    STRIX_HIP_LAUNCH(Rdna3Layout, core::embedding::embedding_rows_kernel<<<n, 256, 0, stream>>>(embd.data, embd.fmt, embd.row_bytes, H, mtp.ids, mtp.tA));
    rmsnorm(mtp.tA, mtp.enorm, H, cfg.rms_eps, mtp.mxn, n, stream);
    rmsnorm(hidden_dev, mtp.hnorm, H, cfg.rms_eps, mtp.tB, n, stream);
    STRIX_HIP_LAUNCH(Rdna3Layout, core::row_copy::concat_equal_rows_kernel<<<(n * H + 255U) / 256U, 256, 0, stream>>>(mtp.mxn, mtp.tB, mtp.cat, n, H));
    linear(mtp.eh, mtp.cat, mtp.mx, n, stream, wide, iu4);
    rmsnorm(mtp.mx, y.attn_norm, H, cfg.rms_eps, mtp.mxn, n, stream);
    linear(y.k, mtp.mxn, kk, n, stream, wide, iu4);
    linear(y.v, mtp.mxn, vv, n, stream, wide, iu4);
    attn_core::dense_decode::Params p{n, cfg.heads, cfg.kv_heads, 2U * D, cfg.rotary_dim, pos0, cfg.rms_eps,
                                      1.0F / std::sqrt(float(D)), cfg.rope_theta, true};
    attn_core::dense_decode::launch_kv<256>(p, kk, vv, reinterpret_cast<const float*>(y.knorm.data), y.k_cache, y.v_cache, stream);
    HK(hipGetLastError());
}

// Device-fed chain step (one row, strix/spec/mtp_chain.hpp MtpFeedEngine): input id by value (in_host, passed as a kernel
// argument: no host copy) or from feed slot in_slot (an earlier step's pick: < vocab, a failed pick wrote 0); the pick
// goes to feed slot out_slot. Same layer launches and operands as mtp_run on that id.
HipMtpOut HipEngine::Impl::mtp_fed(const std::uint32_t* in_host, unsigned in_slot, unsigned out_slot, const float* hidden_dev, unsigned pos,
                  bool want_top) {
    if (!mtp.ok) throw std::runtime_error("mtp_step_fed: no MTP tensors loaded");
    if (in_slot >= HipEngine::kMtpFeedSlots || out_slot >= HipEngine::kMtpFeedSlots)
        throw std::invalid_argument("mtp_step_fed: feed slot out of range");
    core::require_capacity(pos, 1U, opt.max_positions);
    const int* ids = mtp.feed + in_slot;
    if (in_host) {
        core::validate_token_ids(in_host, 1U, cfg.vocab);
        STRIX_HIP_LAUNCH(Rdna3Layout, core::row_copy::store_scalar_kernel<<<1, 1, 0, stream>>>(mtp.ids, int(*in_host)));
        ids = mtp.ids;
    }
    return mtp_layer(ids, hidden_dev, 1U, pos, want_top, mtp.feed + out_slot);
}

void HipEngine::Impl::mtp_feed_put(unsigned slot, const std::uint32_t* top_dev) {
    if (!mtp.ok || slot >= HipEngine::kMtpFeedSlots) throw std::invalid_argument("mtp_feed_put: no MTP tensors or bad slot");
    HK(hipMemcpyAsync(mtp.feed + slot, top_dev, 4U, hipMemcpyDeviceToDevice, stream));
}

void HipEngine::Impl::mtp_feed_read(unsigned n, std::uint32_t* host) {
    if (!mtp.ok || n > HipEngine::kMtpFeedSlots) throw std::invalid_argument("mtp_feed_read: no MTP tensors or bad count");
    HK(hipMemcpyAsync(mtp.feed_host, mtp.feed, std::size_t(n) * 4U, hipMemcpyDeviceToHost, stream));
    HK(hipStreamSynchronize(stream));
    pick.check("mtp_feed_read");
    std::memcpy(host, mtp.feed_host, std::size_t(n) * 4U);
}

// The MTP layer on n rows whose input ids are on the device (ids[n]); the pick of each row goes to top[n].
// runs (mtp_slot_rows): attention of rows [row0, row0 + rows) at positions pos.. on that cache, one launch per run;
// empty = one run of all n rows at pos0 on the selected cache.
HipMtpOut HipEngine::Impl::mtp_layer(const int* ids, const float* hidden_dev, unsigned n, unsigned pos0, bool want_top, int* top,
                    std::span<const AttnRun> runs, const MtpOneLaunch* one) {
    deferred_mtp_head = {};
    if (tp.on && tp.split_draft) return mtp_run_tp(ids, hidden_dev, n, pos0, want_top, top);
    auto& y = mtp.blk;
    STRIX_HIP_LAUNCH(Rdna3Layout, core::embedding::embedding_rows_kernel<<<n, 256, 0, stream>>>(embd.data, embd.fmt, embd.row_bytes, H, ids, mtp.tA));
    rmsnorm(mtp.tA, mtp.enorm, H, cfg.rms_eps, mtp.mxn, n, stream);
    rmsnorm(hidden_dev, mtp.hnorm, H, cfg.rms_eps, mtp.tB, n, stream);
    STRIX_HIP_LAUNCH(Rdna3Layout, core::row_copy::concat_equal_rows_kernel<<<(n * H + 255U) / 256U, 256, 0, stream>>>(mtp.mxn, mtp.tB, mtp.cat, n, H));
    linear(mtp.eh, mtp.cat, mtp.mx, n, stream, wide, iu4);
    const unsigned nb = (n * H + 255U) / 256U;
    rmsnorm(mtp.mx, y.attn_norm, H, cfg.rms_eps, mtp.mxn, n, stream);
    linear(y.q, mtp.mxn, q_in, n, stream, wide, iu4);
    linear(y.k, mtp.mxn, kk, n, stream, wide, iu4);
    linear(y.v, mtp.mxn, vv, n, stream, wide, iu4);
    const AttnRun single[1] = {{0U, n, pos0, y.k_cache, y.v_cache}};
    if (one != nullptr) {  // mtp_slot_rows with STRIX_QWEN_PACKED_ATTN_ONE_LAUNCH: every slot's rows in one launch
        const attn_core::dense_decode::Params p{n, cfg.heads, cfg.kv_heads, 2U * D, cfg.rotary_dim, 0U, cfg.rms_eps,
                                                1.0F / std::sqrt(float(D)), cfg.rope_theta, true};
        attn_core::dense_decode::launch_slots<256>(p, one->keys, q_in, kk, vv, reinterpret_cast<const float*>(y.qnorm.data),
                                                   reinterpret_cast<const float*>(y.knorm.data), qn, one->k, one->v, ctx, stream);
    } else for (const AttnRun& r : runs.empty() ? std::span<const AttnRun>(single) : runs) {
        const attn_core::dense_decode::Params p{r.rows, cfg.heads, cfg.kv_heads, 2U * D, cfg.rotary_dim, r.pos,
                                                cfg.rms_eps, 1.0F / std::sqrt(float(D)), cfg.rope_theta, true};
        attn_core::dense_decode::launch<256>(p, q_in + std::size_t(r.row0) * 2U * QW, kk + std::size_t(r.row0) * KW,
                                             vv + std::size_t(r.row0) * KW, reinterpret_cast<const float*>(y.qnorm.data),
                                             reinterpret_cast<const float*>(y.knorm.data), qn + std::size_t(r.row0) * QW,
                                             r.k, r.v, ctx + std::size_t(r.row0) * QW, stream);
    }
    linear(y.o, ctx, proj, n, stream, wide, iu4);
    STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<nb, 256, 0, stream>>>(n * H, core::pointwise::Add{mtp.mx, proj, mtp.mx}));
    rmsnorm(mtp.mx, y.post_norm, H, cfg.rms_eps, mtp.mxn, n, stream);
    mlp(y.gate, y.up, y.down, mtp.mxn, gu, proj, n, stream, wide, iu4);
    STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<nb, 256, 0, stream>>>(n * H, core::pointwise::Add{mtp.mx, proj, mtp.mx}));
    rmsnorm(mtp.mx, mtp.shnorm, H, cfg.rms_eps, mtp.mxn, n, stream);  // mx (pre-norm block output) stays intact for 'pre'
    HipMtpOut o;
    o.logits_rows = want_top ? n : 0U;
    if (want_top && drows) {  // draft-only subset head: the same IU4 bytes per column, compact out, ids mapped on the device
        draft_rows_sync();
        Tensor w = head;
        w.data = dhead;
        w.outputs = dcols;
        w.bytes = iu4_head_bytes(dcols, head.inputs);
        linear(w, mtp.mxn, mtp.mlogits, n, stream, wide, iu4);
        STRIX_HIP_LAUNCH(Rdna3Layout, argmax::subset_mapped_status_kernel<<<n, 1024, 0, stream>>>(mtp.mlogits, drows->rows(), dcols, d_dmap, kIu4DraftGroup, top, pick.dev));
        o.logits = mtp.mlogits;
        o.top = reinterpret_cast<const std::uint32_t*>(top);
    } else if (want_top) {
        if (try_screen_head(mtp.mxn, n, top, pick.dev)) {
            deferred_mtp_head = {mtp.mxn, mtp.mlogits, n};
        } else {
            linear(head, mtp.mxn, mtp.mlogits, n, stream, wide, iu4);
            STRIX_HIP_LAUNCH(Rdna3Layout, argmax::mapped_status_kernel<<<n, 1024, 0, stream>>>(mtp.mlogits, V, top, pick.dev));
        }
        o.logits = mtp.mlogits;
        o.top = reinterpret_cast<const std::uint32_t*>(top);
    }
    HK(hipGetLastError());
    o.hidden_pre = mtp.mx;
    o.hidden_post = mtp.mxn;
    return o;
}

}  // namespace strix::qwen35
