#include "engine_impl.hpp"

namespace strix::minimax::engine {

void Engine::Impl::check_prefill_pack(bool packed) {
    const auto overflow = pf->pack_overflows() - pf_pack_overflow0;
    bool failed = overflow != 0;
    const bool block_format = strix::xport::exchange_block_bits(pf_fmt) != 0;
    if (packed && (pf_fmt == strix::xport::ExchangeFormat::bf16 || block_format)) {
        // Both sides reject an invalid packed image. PFX is already drained.
        const std::byte local{static_cast<unsigned char>(failed)};
        std::byte peer_failed{};
        const dist::Tag tag{static_cast<std::uint32_t>(dist::TagKind::control), block_format ? 0x42363446U : 0x42313646U, controls++};
        comm.exchange_host({&local, 1U}, {&peer_failed, 1U}, tag);
        failed = failed || peer_failed != std::byte{};
    }
    if (failed) throw std::runtime_error(std::string("STRIX_TP2_EXCHANGE_FMT=") +
        strix::xport::exchange_format_name(pf_fmt) +
        (block_format ? ": a partial was not finite" : ": a finite partial rounded to infinity"));
}

// FP32 identity: one grouped call (matrices of one size), job table through the pinned ring (reset after every stream
// sync: layers_forward start, MoE route copies).
void Engine::Impl::f32_grouped(std::vector<rtxpf::F32Job>& jobs, const float* x, std::uint32_t x_stride, const std::uint32_t* xmap, float* y,
                 std::uint32_t y_stride) {
    std::uint64_t total = 0;
    for (const auto& j : jobs) total += j.rows;
    const std::uint32_t tr = rtxpf::tile_rows_for(total, jobs.size());
    const auto ext = rtxpf::layout_jobs(jobs, tr);
    if (ext.entries == 0) return;
    if (f32_jobs_used + jobs.size() > kF32JobRing) throw std::runtime_error("fp32 identity: job ring overflow");
    rtxpf::F32Job* jh = f32_jobs_h + f32_jobs_used;
    rtxpf::F32Job* jd = f32_jobs_d + f32_jobs_used;
    std::copy(jobs.begin(), jobs.end(), jh);
    hip_ok(hipMemcpyAsync(jd, jh, jobs.size() * sizeof(rtxpf::F32Job), hipMemcpyHostToDevice, nullptr), "fp32 jobs");
    f32_jobs_used += static_cast<std::uint32_t>(jobs.size());
    rtxpf::GroupedCall c;
    c.jobs_d = jd;
    c.jobs = static_cast<std::uint32_t>(jobs.size());
    c.tiles = ext.tiles;
    c.tile_rows = tr;
    c.input = jobs[0].input;
    c.output = jobs[0].output;
    c.entries = ext.entries;
    c.x = x;
    c.x_stride = x_stride;
    c.xmap = xmap;
    c.y = y;
    c.y_stride = y_stride;
    rtxpf::enqueue_grouped(c, f32_xt, f32_raw, nullptr);
}

void Engine::Impl::f32_linear(const mmoe::Exl3& w, const float* x, std::uint32_t x_stride, float* y, std::uint32_t y_stride, std::size_t n) {
    std::vector<rtxpf::F32Job> j{rtxpf::job_of(w, static_cast<std::uint32_t>(n))};
    f32_grouped(j, x, x_stride, nullptr, y, y_stride);
}

void Engine::Impl::f32_mlp(const mmoe::ExpertSlices& m, const float* xin, std::size_t n, unsigned inter_local, float* out) {
    f32_linear(m.gate, xin, kHidden, big1, inter_local, n);
    f32_linear(m.up, xin, kHidden, big2, inter_local, n);
    rtxpf::enqueue_swiglu(big1, big2, big1, n * inter_local, nullptr);
    f32_linear(m.down, big1, inter_local, out, kHidden, n);
}

// FP32 identity MoE of one rank (routes already in route_h): routed pairs grouped per expert (ascending id, rows
// ascending), SwiGLU, down, the shared expert on all rows, then the fixed-order combine into `out`.
void Engine::Impl::f32_moe(const Layer& y, std::size_t n, float* out) {
    const std::uint32_t* ids = route_h;
    const float* w4 = reinterpret_cast<const float*>(route_h + n * kTopE);
    const std::size_t pairs = n * kTopE;
    std::array<std::uint32_t, kExperts + 1> first{};
    for (std::size_t i = 0; i < pairs; ++i) ++first[ids[i] + 1];
    for (unsigned e = 0; e < kExperts; ++e) first[e + 1] += first[e];
    std::array<std::uint32_t, kExperts> fill{};
    std::uint32_t* xmap = f32_map_h;
    std::uint32_t* slot = f32_map_h + pairs;
    float* wt = reinterpret_cast<float*>(f32_map_h + 2 * pairs);
    for (std::size_t t = 0; t < n; ++t) {
        std::array<std::pair<std::uint32_t, float>, kTopE> r;
        for (unsigned i = 0; i < kTopE; ++i) r[i] = {ids[t * kTopE + i], w4[t * kTopE + i]};
        std::sort(r.begin(), r.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (unsigned i = 0; i < kTopE; ++i) {
            const std::uint32_t at = first[r[i].first] + fill[r[i].first]++;
            xmap[at] = static_cast<std::uint32_t>(t);
            slot[t * kTopE + i] = at;
            wt[t * kTopE + i] = r[i].second;
        }
    }
    hip_ok(hipMemcpyAsync(f32_map_d, f32_map_h, 3 * pairs * 4, hipMemcpyHostToDevice, nullptr), "fp32 maps");
    std::vector<rtxpf::F32Job> jg, ju, jd;
    for (unsigned e = 0; e < kExperts; ++e) {
        const std::uint32_t m = first[e + 1] - first[e];
        if (m == 0) continue;
        jg.push_back(rtxpf::job_of(y.experts_raw[e].gate, m));
        ju.push_back(rtxpf::job_of(y.experts_raw[e].up, m));
        jd.push_back(rtxpf::job_of(y.experts_raw[e].down, m));
    }
    f32_grouped(jg, hn, kHidden, f32_map_d, f32_g, kExpertLocal);
    f32_grouped(ju, hn, kHidden, f32_map_d, f32_u, kExpertLocal);
    rtxpf::enqueue_swiglu(f32_g, f32_u, f32_g, pairs * kExpertLocal, nullptr);
    f32_grouped(jd, f32_g, kExpertLocal, nullptr, f32_ye, kHidden);
    f32_mlp(y.shared_raw, hn, n, kExpertLocal, xs);
    rtxpf::enqueue_combine(f32_ye, xs, f32_map_d + pairs, reinterpret_cast<const float*>(f32_map_d + 2 * pairs), static_cast<std::uint32_t>(n),
                           out, nullptr);
}

// h (n rows) already holds the embeddings. `rows` describes each row's slot / position (decode), or is empty for a
// contiguous chunk of `slot` at positions [pos0, pos0 + n).
// Cache the slot's pointers across resumes. Positions/rows do not affect this table.
void Engine::Impl::prefill_table(std::uint32_t slot) {
    if (pf_tab_slot == slot) return;
    for (unsigned L = 0; L < kLayers; ++L) {
        pf_tab_h[L * 3 + 0] = cache_rows(kv::key, slot, L);
        pf_tab_h[L * 3 + 1] = cache_rows(kv::value, slot, L);
        pf_tab_h[L * 3 + 2] = cache_rows(kv::index_key, slot, L);
    }
    hip_ok(hipMemcpyAsync(pf_tab_d, pf_tab_h, std::size_t{kLayers} * 3 * sizeof(void*), hipMemcpyHostToDevice, nullptr), "prefill table");
    hip_ok(hipStreamSynchronize(nullptr), "prefill table");
    pf_tab_slot = slot;
}

// The tables of a multi-slot prefill unit: member c's [layer][3] cache pointers at entry c (entry 0 = member 0's
// single-slot table, so the single-slot cache stays valid for that slot).
void Engine::Impl::prefill_tables(std::span<const std::uint32_t> slots) {
    for (std::size_t c = 0; c < slots.size(); ++c)
        for (unsigned L = 0; L < kLayers; ++L) {
            std::uint16_t** e = pf_tab_h + (c * kLayers + L) * 3;
            e[0] = cache_rows(kv::key, slots[c], L);
            e[1] = cache_rows(kv::value, slots[c], L);
            e[2] = cache_rows(kv::index_key, slots[c], L);
        }
    hip_ok(hipMemcpyAsync(pf_tab_d, pf_tab_h, slots.size() * kLayers * 3 * sizeof(void*), hipMemcpyHostToDevice, nullptr), "prefill tables");
    hip_ok(hipStreamSynchronize(nullptr), "prefill tables");
    pf_tab_slot = slots.front();
}

// One group-wide MoE call (gv: the chunks' normed rows, router tables and outputs).
void Engine::Impl::stage_ffn_group(unsigned L, mmoe::PrefillMoeGroupView& gv, bool slots) {
    const Layer& y = layers[L];
    gv.experts = y.experts_raw_d;
    gv.shared = y.shared_raw;
    struct TimelineMoe {
        bool on;
        ~TimelineMoe() { if (on) mmoe::set_prefill_marker(nullptr, nullptr); }
    } timeline_moe{tl != nullptr};
    if (tl) mmoe::set_prefill_marker(PrefillTimeline::moe_mark, tl);
    if (slots) mmoe::enqueue_prefill_moe_group(gv, pf_sws, pf_sws_bytes, nullptr);
    else mmoe::enqueue_prefill_moe_group(gv, pf_gws, pf_gws_bytes, nullptr);
}

// h holds the residual after layer L (updated in place by the post-exchange kernel).
void Engine::Impl::capture_tap(unsigned L, std::size_t n) {
    static constexpr unsigned kTapLayers[5] = {3, 17, 31, 45, 59};
    for (unsigned t = 0; t < 5; ++t)
        if (kTapLayers[t] == L)
            hip_ok(hipMemcpy2DAsync(taps_d + static_cast<std::size_t>(t) * kHidden, 5 * kHidden * sizeof(float), h, kHidden * sizeof(float),
                                    kHidden * sizeof(float), n, hipMemcpyDeviceToDevice, nullptr), "tap");
}

void Engine::Impl::embed_rows(const std::uint32_t* toks, std::size_t n, bool staging_retired) {
    if (resident.layer_begin != 0U) throw std::logic_error("MiniMax tail expects an activation seam");
    mark();
    // Pinned staging + async copy, in order on the null stream: the host goes on to enqueue the layers instead of
    // waiting for the copy (and for the step tables queued before it). The previous copy from tok_h has retired
    // before the rewrite (tok_free; immediate on the success path, which ends in a device sync).
    if (!staging_retired) hip_ok(hipEventSynchronize(tok_free), "token staging free");
    std::memcpy(tok_h, toks, n * sizeof(std::uint32_t));
    hip_ok(hipMemcpyAsync(tok_d, tok_h, n * sizeof(std::uint32_t), hipMemcpyHostToDevice, nullptr), "tokens");
    hip_ok(hipEventRecord(tok_free, nullptr), "token staging event");
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, embed_kernel, dim3(static_cast<unsigned>(n)), dim3(256), 0, nullptr, embed, tok_d, h, kHidden);
    lap(prof.embed);
}

void Engine::Impl::mom_capture_attention(unsigned L, std::size_t n) {
    hip_ok(hipDeviceSynchronize(), "moment tap sync");
    std::vector<float> rows(n * kHidden);
    hip_ok(hipMemcpy(rows.data(), hn, rows.size() * sizeof(float), hipMemcpyDeviceToHost), "moment tap copy");
    mom_tap->add_attention(L, rows.data(), n);
}

void Engine::Impl::mom_capture_head(const float* dev_rows, std::size_t n) {
    std::vector<float> rows(n * kHidden);
    hip_ok(hipMemcpy(rows.data(), dev_rows, rows.size() * sizeof(float), hipMemcpyDeviceToHost), "moment tap head copy");
    mom_tap->add_head(rows.data(), n);
}

void Engine::Impl::no_task(const char* what) {
    if (task.open || parked.open) throw std::logic_error(std::string(what) + ": a resumable prefill is open");
    // A completed orphan child keeps its result bank until the next operation consumes that lifetime.
    if (child_bank) { retire_prefill(); bind_bank(false); }
}

void Engine::Impl::prefill_begin(std::uint32_t slot, std::span<const std::uint32_t> toks, std::uint64_t pos0) {
    if (resident.grouped) throw std::logic_error("MiniMax grouped weights require grouped decode");
    if (task.open) throw std::logic_error("prefill: active task");
    if (slot >= opt.slots || toks.empty() || pos0 + toks.size() > opt.capacity) throw std::invalid_argument("prefill: bad slot / range");
    jit_settle(false);
    task = PfTask{};
    if (i4_shadow) task.shadow = std::make_unique<strix::core::i4_shadow::Accumulator<kLayers>>();
    last_out = {};
    last_result = {};
    task.slot = slot;
    task.toks.assign(toks.begin(), toks.end());
    task.pos0 = pos0;
    pf_i4_chain = mmoe::prefill_i4_chain(toks.size());
    // The kernel route is a property of the whole prompt, not of the suffix a resident restart leaves to compute.
    task.i4.begin(pos0 + toks.size(), i4_min_rows);
    task.chunks = (toks.size() + opt.max_rows - 1) / opt.max_rows;
    const bool module = pf != nullptr && pf_on && !pf_force_comm;
    // Options::unit_chunks caps a unit (layer-cut: one unit per block); 1 = chunk-serial. Bit-neutral either way.
    // Interleaving runs in run_unit(), which has no per-member taps_d buffers and does not call capture_tap/tap_sink;
    // keep streaming prefill taps on the m == 1 chunk-serial path to preserve tap bits and order.
    const bool streaming_taps = taps_on && static_cast<bool>(tap_sink);
    task.grouped = pf_interleave && (module || pf_comm_interleave) && !profiling && !streaming_taps && task.chunks >= 2 &&
                   opt.unit_chunks != 1;
    task.m = task.grouped ? std::min<std::size_t>(unit_width(), task.chunks) : 1;  // the first unit (as prefill_resume sets it)
    if (task.chunks > 1)
        std::fprintf(stderr, "rank %u: MiniMax prefill rows=%zu chunks=%zu first_unit_chunks=%zu exchange=%s tap_sink=%u grouped=%u\n",
                     opt.rank, toks.size(), task.chunks, task.m, module ? "pfx" : "comm", streaming_taps ? 1U : 0U,
                     task.grouped ? 1U : 0U);
    task.rows = route::unit_rows(task.m, opt.max_rows, toks.size());
    task.open = true;
    if (pf != nullptr) {  // TP2 exchange receipt (STRIX_TP2_EXCHANGE_FMT): this prefill's module messages
        pf_stats0 = pf->stats();
        pf_pack_overflow0 = pf->pack_overflows();
    }
    if (auto* t = child_bank ? child_timeline.get() : timeline.get()) t->begin();
}

void Engine::Impl::prefill_begin_cut(std::uint32_t slot, std::span<const std::uint32_t> toks, std::uint64_t pos0,
                       unsigned first_layer, Engine::CutFetch fetch, bool link_relay) {
    if (first_layer == 0 || first_layer >= kLayers || !fetch)
        throw std::invalid_argument("prefill_begin_cut: first_layer / fetch");
    prefill_begin(slot, toks, pos0);
    task.first_layer = first_layer;
    task.cut_fetch = std::move(fetch);
    task.cut_link = link_relay;
}

void Engine::Impl::fetch_cut(std::uint64_t row0, std::size_t rows) {
    if (!task.cut_link || opt.rank == 0) task.cut_fetch(row0, rows, h, nullptr);
    if (task.cut_link) {
        // Rank 0's rows to rank 1 on the null stream, after rank 0's H2D and before the norm below; the reverse
        // direction of the symmetric exchange carries hn, which that norm rewrites on both ranks.
        dist::Tag tag;
        tag.kind = static_cast<std::uint32_t>(dist::TagKind::control);
        tag.request = controls++;
        comm.exchange(nullptr, opt.rank == 0 ? static_cast<const void*>(h) : static_cast<const void*>(hn),
                      opt.rank == 0 ? static_cast<void*>(hn) : static_cast<void*>(h), rows * kHidden * sizeof(float), tag);
    }
    // Exactly post_exchange's norm: 256 strided fmaf chains, tree 128..1, IEEE sqrt/div,
    // (h*r)*(1+w). No residual addition: h already contains both producer partials.
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, rmsnorm_gemma_kernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, nullptr,
                       h, layers[task.first_layer - 1].w_next, hn, kHidden);
}

// Runs at most `layers` more layers of the open prefill (a chunk's tap sink and the head run in the unit of its last
// layer). Returns true with *next = the greedy token after the last row once the prefill is complete.
bool Engine::Impl::prefill_resume(unsigned budget, std::uint32_t* next) {
    if (!task.open) throw std::logic_error("prefill_resume: no open prefill");
    if (budget == 0) throw std::invalid_argument("prefill_resume: 0 layers");
    if (profiling || fp32_prefill) budget = ~0U;  // synchronised laps / the FP32 job ring: one resume runs it all
    gemv = false;
    tl = child_bank ? child_timeline.get() : timeline.get();
    // The prefill module carries this call's layer exchanges; it is drained before the head's argmax exchange
    // (communicator, same transport), at a pause and on every exit.
    struct Active {
        Impl& m;
        ~Active() {
            if (m.pf_active) {
                m.pf_active = false;
                try {
                    m.pf->drain();
                } catch (...) {
                }
            }
        }
    } active{*this};
    pf_active = pf != nullptr && pf_on;
    if (pf_force_comm) pf_active = false;
    // Modules share the host transport with the routed communicator. A
    // previous direct collective may still own preposted receives/readers.
    if (pf_active && comm.device_exchange()) comm.release_transport(nullptr);
    try {
        const std::span<const std::uint32_t> toks(task.toks);
        if (task.saved) restore_rows();
        unsigned left = budget;
        while (task.c0 < toks.size()) {
            if (task.layer == 0) {
                task.m = task.grouped ? std::min<std::size_t>(unit_width(), task.chunks - task.c) : 1;
                task.rows = route::unit_rows(task.m, opt.max_rows, toks.size() - task.c0);
            }
            if (left == 0) break;
            if (task.layer == 0 && task.first_layer > 0 && fp32_prefill) {
                hip_ok(hipStreamSynchronize(nullptr), "cut FP32 job ring");
                f32_jobs_used = 0;
            }
            const unsigned L0 = task.layer == 0 ? task.first_layer : task.layer, L1 = route::layer_end(L0, left, kLayers);
            left -= L1 - L0;
            const std::size_t c0 = task.c0, rows = task.rows, m = task.m;
            const bool last = c0 + rows == toks.size();
            if (m >= 2) {
                const float* last_hn = prefill_group(task.slot, toks.subspan(c0, rows), task.pos0 + c0, L0, L1);
                if (L1 < kLayers) {
                    task.layer = L1;
                    continue;
                }
                if (check_prompt_outputs) {
                    for (std::size_t member = 0; member < m; ++member)
                        check_output(member == 0 ? hn : grp_hn[member - 1],
                            std::min<std::size_t>(opt.max_rows, rows - member * opt.max_rows));
                }
                calls += m - 1;  // the head's tag is the last chunk's, as in the chunk-serial order
                if (last) {
                    if (pf_active) pf->drain();
                    const std::size_t n_last = rows - (m - 1) * opt.max_rows;
                    last_out = {last_hn, n_last};
                    task.next = head_pick_last(last_hn + (n_last - 1) * kHidden);
                }
                ++calls;
                task.c += m;
            } else {
                if (task.layer == 0 && task.first_layer > 0) fetch_cut(task.pos0 + c0, rows);
                else if (L0 == 0) embed_rows(toks.data() + c0, rows);
                layers_range(rows, {}, task.slot, task.pos0 + c0, L0, L1);
                if (L1 < kLayers) {
                    task.layer = L1;
                    continue;
                }
                if (check_prompt_outputs) check_output(hn, rows);
                if (taps_on && tap_sink) tap_sink(taps_d, rows, task.slot, task.pos0 + c0);
                if (last) {
                    if (pf_active) pf->drain();
                    last_out = {hn, rows};
                    task.next = head_pick_last(hn + (rows - 1) * kHidden);
                }
                ++calls;
                ++task.c;
            }
            task.c0 += rows;
            task.layer = 0;
        }
        if (task.c0 == toks.size()) {
            if (pf_active) pf->drain();
            const bool packed = pf_packed();
            pf_active = false;
            if (pf != nullptr) {
                const auto st = pf->stats();
                if (st.exchanges > pf_stats0.exchanges)
                    strix::xport::print_exchange_receipt(opt.rank, packed ? pf_fmt : strix::xport::ExchangeFormat::f32,
                                                         st.exchanges - pf_stats0.exchanges, st.bytes - pf_stats0.bytes,
                                                         st.wire - pf_stats0.wire);
                check_prefill_pack(packed);
            }
            hip_ok(hipDeviceSynchronize(), "prefill");
            if (task.idx_wmma_executed.count() != 0) {
                std::uint64_t token_fnv = 14695981039346656037ULL;
                for (const auto token : task.toks)
                    for (unsigned byte = 0; byte < 4; ++byte)
                        token_fnv = (token_fnv ^ ((token >> (8U * byte)) & 255U)) * 1099511628211ULL;
                std::string executed;
                for (unsigned l = 0; l < kLayers; ++l) executed += task.idx_wmma_executed.test(l) ? '1' : '0';
                std::fprintf(stderr, "minimax-index-proj-executed rank %u tokens %zu token_fnv %016llx layers %s\n",
                             opt.rank, task.toks.size(), static_cast<unsigned long long>(token_fnv), executed.c_str());
            }
            if (model_fast_i4) jit_collect(true);
            mmoe::prefill_moe_device_check();  // invalid routes met by a device-planned MoE call (failed exchange)
            if (task.shadow) task.shadow->print("mm", opt.rank);
            if (tl) tl->report(opt.rank);
            if (tl) w4a4_report();
            tl = nullptr;
            ++prof.calls;
            task.open = false;
            last_result = {task.id, task.c0 - last_out.second, last_out.second,
                           child_bank ? 1U : 0U, static_cast<std::uint32_t>(task.m - 1), task.next};
            if (next != nullptr) *next = task.next;
            return true;
        }
        if (task.layer > 0) save_rows();
        if (pf_active) pf->drain();
        pf_active = false;
        tl = nullptr;
        return false;
    } catch (...) {
        comm.cancel_pending("prefill failure");
        pf_comm_inflight = false;
        (void)hipDeviceSynchronize(); // joins above close host submission before device retirement
        tl = nullptr;
        task.open = false;
        task.saved = false;
        throw;
    }
}

void Engine::Impl::prefill_cancel() {
    retire_prefill();
    tl = nullptr;
    task.open = false;
    task.saved = false;
}

// No scratch, route reader, side stream or final post may survive a switch.
// Transport counters and table-ring cursors deliberately remain global.
void Engine::Impl::retire_prefill() {
    try {
        if (pf_active) { pf->drain(); pf_active = false; }
        if (pf != nullptr && pf_on) pf->drain();
        hip_ok(hipDeviceSynchronize(), "prefill retire");
        comm.check_exchanges();
    } catch (...) {
        comm.transport().abort("prefill retirement failure");
        throw;
    }
}

void Engine::Impl::bind_bank(bool child) {
    const auto& b = child ? nest_bank : base_bank;
    h = b.h; hn = b.hn; taps_d = b.taps;
    child_bank = child;
    pf_tab_slot = ~0U;
    last_out = {};
    last_result = {};
    if (task.open && attn_prefill_fused) prefill_table(task.slot);
}

void Engine::Impl::park_task(Engine::PfTaskId id) {
    if (!task.open || task.id != id || parked.open || child_bank)
        throw std::logic_error("prefill park: task identity / nesting level");
    retire_prefill();
    if (task.saved) restore_rows();
    hip_ok(hipDeviceSynchronize(), "prefill freeze");
    jit_settle(true);  // the parent's pending samples, before the child runs
    base_bank = {h, hn, taps_d};
    parked = std::move(task);
    task = PfTask{};
    parked_sink = std::move(tap_sink);
}

void Engine::Impl::resume_parked(Engine::PfTaskId id) {
    if (task.open || !parked.open || parked.id != id)
        throw std::logic_error("prefill unpark: task identity");
    retire_prefill();
    jit_settle(false);
    task = std::move(parked);
    parked = PfTask{};
    tap_sink = std::move(parked_sink);
    bind_bank(false);
    if (task.layer > 0) save_rows();
}

void Engine::Impl::cancel_task(Engine::PfTaskId id) {
    if (task.open && task.id == id) {
        prefill_cancel();
        tap_sink = {};
    } else if (parked.open && parked.id == id) {
        retire_prefill();
        parked = PfTask{};
        parked_sink = {};
    } else throw std::logic_error("prefill cancel: stale task ID");
}

void Engine::Impl::save_rows() {
    const std::size_t r = saved_rows();
    hip_ok(hipMemcpyAsync(sav_h, h, r * kHidden * 4, hipMemcpyDeviceToDevice, nullptr), "prefill pause");
    hip_ok(hipMemcpyAsync(sav_hn, hn, r * kHidden * 4, hipMemcpyDeviceToDevice, nullptr), "prefill pause");
    if (taps_on) hip_ok(hipMemcpyAsync(sav_taps, taps_d, r * 5 * kHidden * 4, hipMemcpyDeviceToDevice, nullptr), "prefill pause");
    task.saved = true;
}

void Engine::Impl::restore_rows() {
    const std::size_t r = saved_rows();
    hip_ok(hipMemcpyAsync(h, sav_h, r * kHidden * 4, hipMemcpyDeviceToDevice, nullptr), "prefill resume");
    hip_ok(hipMemcpyAsync(hn, sav_hn, r * kHidden * 4, hipMemcpyDeviceToDevice, nullptr), "prefill resume");
    if (taps_on) hip_ok(hipMemcpyAsync(taps_d, sav_taps, r * 5 * kHidden * 4, hipMemcpyDeviceToDevice, nullptr), "prefill resume");
    task.saved = false;
}

std::uint32_t Engine::Impl::prefill(std::uint32_t slot, std::span<const std::uint32_t> toks, std::uint64_t pos0) {
    no_task("prefill");
    prefill_begin(slot, toks, pos0);
    std::uint32_t next = 0;
    (void)prefill_resume(~0U, &next);
    return next;
}

// Multi-slot prompt prefill (Engine::prefill_slots): the interleaved unit of prefill_group with whole prompts of
// different slots as its members. Usable where a long prompt's chunks interleave (the same exchanges, buffers and
// group-wide MoE call); 0 where they would not (prefill_resume's task.grouped conditions plus FP32 prefill and the
// prompt-output digest, which are per prompt).
unsigned Engine::Impl::prefill_slots_width() const {
    const bool module = pf != nullptr && pf_on && !pf_force_comm;
    if (!pf_interleave || !(module || pf_comm_interleave) || profiling || fp32_prefill || check_prompt_outputs ||
        opt.unit_chunks == 1)
        return 0U;
    const std::size_t width = std::min<std::size_t>({unit_width(), grp_h.size() + 1U, std::size_t{kPfGroupMax}});
    return width >= 2U ? static_cast<unsigned>(width) : 0U;
}

std::vector<std::uint32_t> Engine::Impl::prefill_slots(std::span<const Engine::PrefillMember> members) {
    if (resident.grouped) throw std::logic_error("MiniMax grouped weights require grouped decode");
    no_task("prefill_slots");
    const std::size_t count = members.size();
    const std::size_t width = prefill_slots_width();
    if (width < 2U || count < 2U || count > kMaxStepRows) throw std::logic_error("prefill_slots: no multi-slot unit / 2..8 members");
    std::vector<bool> seen(opt.slots, false);
    for (const auto& mb : members) {
        const std::uint64_t end = mb.pos0 + mb.tokens.size();
        if (mb.slot >= opt.slots || seen[mb.slot] || mb.tokens.empty() || mb.tokens.size() > opt.max_rows ||
            end > opt.capacity || (model_fast_i4 && end >= i4_min_rows && mmoe::prefill_iu4()))
            throw std::invalid_argument("prefill_slots: member slot / rows / INT4 regime");
        seen[mb.slot] = true;
    }
    // The per-prompt state prefill_begin sets, identical for every member (EXL3 regime, one chunk each).
    const bool chain = mmoe::prefill_i4_chain(members[0].tokens.size());
    for (const auto& mb : members)
        if (mmoe::prefill_i4_chain(mb.tokens.size()) != chain) throw std::invalid_argument("prefill_slots: member chain");
    jit_settle(false);
    task = PfTask{};
    task.slot = members[0].slot;
    task.pos0 = members[0].pos0;
    task.i4.begin(members[0].pos0 + members[0].tokens.size(), i4_min_rows);
    task.chunks = count;
    task.open = true;
    pf_i4_chain = chain;
    last_out = {};
    last_result = {};
    tap_sink = {};
    if (pf != nullptr) {
        pf_stats0 = pf->stats();
        pf_pack_overflow0 = pf->pack_overflows();
    }
    gemv = false;
    tl = timeline.get();
    if (tl) tl->begin();
    struct Active {
        Impl& m;
        ~Active() {
            if (m.pf_active) {
                m.pf_active = false;
                try {
                    m.pf->drain();
                } catch (...) {
                }
            }
        }
    } active{*this};
    pf_active = pf != nullptr && pf_on && !pf_force_comm;
    if (pf_active && comm.device_exchange()) comm.release_transport(nullptr);
    try {
        for (std::size_t u0 = 0; u0 < count; u0 += width) {
            const std::size_t m = std::min(width, count - u0);
            std::array<UnitMember, kPfGroupMax> unit{};
            for (std::size_t c = 0; c < m; ++c) {
                const auto& mb = members[u0 + c];
                unit[c] = {mb.slot, mb.pos0, mb.tokens.data(), mb.tokens.size()};
            }
            (void)run_unit(std::span<const UnitMember>(unit.data(), m), true, 0, kLayers);
            // Each member's last final-normed row (member 0 in hn, member c in grp_hn[c - 1]) to the head rows,
            // in order on the stream, before the next unit reuses the member buffers.
            for (std::size_t c = 0; c < m; ++c) {
                const float* src = (c == 0 ? hn : grp_hn[c - 1]) + (unit[c].rows - 1) * kHidden;
                hip_ok(hipMemcpyAsync(pf_heads_d + (u0 + c) * kHidden, src, kHidden * sizeof(float),
                                      hipMemcpyDeviceToDevice, nullptr), "prefill head rows");
            }
            calls += m;  // one call per member, as the chunk-serial order counts each prompt's call
            task.c += m;
        }
        if (pf_active) pf->drain();
        auto next = head_pick_rows(pf_heads_d, count);
        ++calls;
        const bool packed = pf_packed();
        pf_active = false;
        if (pf != nullptr) {
            const auto st = pf->stats();
            if (st.exchanges > pf_stats0.exchanges)
                strix::xport::print_exchange_receipt(opt.rank, packed ? pf_fmt : strix::xport::ExchangeFormat::f32,
                                                     st.exchanges - pf_stats0.exchanges, st.bytes - pf_stats0.bytes,
                                                     st.wire - pf_stats0.wire);
            check_prefill_pack(packed);
        }
        hip_ok(hipDeviceSynchronize(), "prefill slots");
        if (model_fast_i4) jit_collect(true);
        mmoe::prefill_moe_device_check();
        if (tl) tl->report(opt.rank);
        if (tl) w4a4_report();
        tl = nullptr;
        ++prof.calls;
        task.open = false;
        return next;
    } catch (...) {
        comm.cancel_pending("prefill failure");
        pf_comm_inflight = false;
        (void)hipDeviceSynchronize();
        tl = nullptr;
        task.open = false;
        task.saved = false;
        throw;
    }
}

// m = ceil(rows / max_rows) consecutive chunks of one prompt, layer-interleaved on the one stream (design notes):
// per layer S1 (post of layer L-1, attention, o_proj, send) for every chunk in order, then S2 (post, FFN, send) for
// every chunk in order. Each chunk's kernels get exactly the arguments of the chunk-serial order; the exchanges of
// one chunk run while the GPU computes the next one. Returns the last chunk's normed rows (final norm applied).
// Layers [L0, L1) (resumable prefill): a unit ending before the last layer completes every member's receive and post
// of layer L1 - 1 before it returns (nullptr; nothing in flight), which the uninterrupted order runs at the start of
// layer L1 (independent kernels on per-member buffers, the same arguments); the resumed unit skips them.
const float* Engine::Impl::prefill_group(std::uint32_t slot, std::span<const std::uint32_t> toks, std::uint64_t pos0, unsigned L0,
                           unsigned L1) {
    const std::size_t m = (toks.size() + opt.max_rows - 1) / opt.max_rows;
    if (m > kPfGroupMax) throw std::logic_error("prefill_group: unit wider than kPfGroupMax");
    std::array<UnitMember, kPfGroupMax> members{};
    for (std::size_t c = 0; c < m; ++c) {
        const std::size_t r0 = c * opt.max_rows;
        members[c] = {slot, pos0 + r0, toks.data() + r0, std::min<std::size_t>(opt.max_rows, toks.size() - r0)};
    }
    return run_unit(std::span<const UnitMember>(members.data(), m), false, L0, L1);
}

// slots: a multi-slot unit (every member's last row is needed: no headless chunks; one attention table per member).
const float* Engine::Impl::run_unit(std::span<const UnitMember> unit, bool slots, unsigned L0, unsigned L1) {
    namespace px = strix::minimax::pfx;
    const std::size_t m = unit.size();
    float* const h0 = h;
    float* const hn0 = hn;
    std::array<float*, kPfGroupMax> H{}, HN{}, P{}, R{};
    std::array<std::uint32_t*, kPfGroupMax> RT{};  // router tables (per member when group-wide MoE calls are on)
    std::array<std::size_t, kPfGroupMax> N{};
    std::uint32_t* const route0 = route_d;
    auto& fences = pf_fences[child_bank ? 1U : 0U];
    const double pipeline_reuse_before = comm.stats().pipeline_reuse_wait;
    const double host_reuse_before = comm.stats().host_reuse_wait;
    const bool via_comm = !pf_active;  // STRIX_MM_PF_INTERLEAVE=comm (pf_active is off then)
    for (std::size_t c = 0; c < m; ++c) {
        H[c] = c == 0 ? h0 : grp_h[c - 1];
        HN[c] = c == 0 ? hn0 : grp_hn[c - 1];
        RT[c] = c == 0 || grp_route.empty() ? route0 : grp_route[c - 1];
        P[c] = !via_comm ? part : c == 0 ? part : grp_part[c - 1];  // the module copies `part` into its TX slot at once
        R[c] = !via_comm ? nullptr : c == 0 ? remote : grp_remote[c - 1];
        N[c] = unit[c].rows;
    }
    // One deterministic decision for the whole unit, identical on both ranks.
    // Rejected groups take exactly the ordinary off-switch scheduling path.
    const bool async_group = defaults::pf_async_group(pf_async_start, {N.data(), m}, pf_async_min_rows);
    // A rejected unit records no events. If this bank later returns to async,
    // capture its intervening ordinary posts before publishing destinations.
    for (std::size_t c = 0; via_comm && async_group && c < m; ++c) {
        if (fences.destination_untracked[c]) {
            hip_ok(hipEventRecord(fences.last_r_use[c], nullptr), "prefill destination route transition");
            fences.destination_untracked[c] = false;
        }
    }
    const auto use = [&](std::size_t c) {
        h = H[c];
        hn = HN[c];
        route_d = ids_d = RT[c];
        pf_idx_member = c;
        pf_tab_member = slots ? c : 0U;
        if (tl) tl->context(task.c + c, tl->layer);
    };
    struct Restore {
        Impl& e;
        float *saved_h, *saved_hn;
        std::uint32_t* saved_route;
        ~Restore() {
            e.h = saved_h;
            e.hn = saved_hn;
            e.route_d = e.ids_d = saved_route;
            e.pf_idx_member = 0;
            e.pf_tab_member = 0;
        }
    } restore{*this, h0, hn0, route0};
    // Communicator backend: one exchange in flight (its start() / finish() contract). Sends are finished in FIFO
    // order; a receive finishes its exchange if it is the one in flight (the CPU waits while the GPU computes the
    // other chunk's stage, enqueued before).
    struct Pending {
        std::size_t c;
        bool done;
    };
    std::array<Pending, 8> fifo{};
    std::size_t f_head = 0, f_tail = 0;
    bool inflight = false;
    const auto finish_inflight = [&] {
        if (!inflight) return;
        Pending& e = fifo[(f_tail - 1) % fifo.size()];
        const auto ht = tl ? tl->host_begin("recv", task.c + e.c) : 0;
        comm.finish(nullptr, R[e.c]);
        pf_comm_inflight = false;
        if (tl) tl->host_end(ht, true);
        e.done = true;
        inflight = false;
    };
    // Where chunk c's next partial is produced: its own buffer (communicator), `part` (module, copied at once), or the
    // module's next TX slot (in place).
    const auto wait_source = [&](std::size_t c) {
        if (via_comm && fences.source_pending[c]) {
            hip_ok(hipStreamWaitEvent(nullptr, fences.p_free[c], 0), "prefill source lifetime");
            fences.source_pending[c] = false;
        }
    };
    const auto last_read = [&](std::size_t c) {
        if (via_comm && async_group)
            hip_ok(hipEventRecord(fences.last_r_use[c], nullptr), "prefill destination last reader");
        else if (via_comm) fences.destination_untracked[c] = true;
    };
    // All compute and shared scratch remain on main. Only copies overlap.
    const bool packed = pf_packed();
    const auto out_of = [&](std::size_t c) { wait_source(c); return !via_comm && !packed && (pf_inplace || (pf_tx_uncached && N[c] > kMaxStepRows)) ? static_cast<float*>(pf->tx()) : P[c]; };
    const auto send = [&](std::size_t c, std::uint32_t which, unsigned L, const float* produced, std::size_t next_bytes) {
        const std::size_t bytes = strix::xport::exchange_payload_bytes(
            packed ? pf_fmt : strix::xport::ExchangeFormat::f32, N[c], kHidden);
        if (!via_comm) {
            if (tl) tl->mark("exchange-send", true);
            const auto ht = tl ? tl->host_begin("send") : 0;
            px::Tag tag{which + 1, L, calls + c, pf_slab_bytes(N[c])};
            if (tl) tag.timing = tl->slab_message(pf->sent() + 1, bytes, tag.slab_bytes);
            if (packed) pf->send_packed(produced, N[c] * kHidden, tag, pf_fmt);
            else if (produced == pf->tx()) pf->send(bytes, tag);
            else pf->send_copy(produced, bytes, tag);
            if (tl) tl->host_end(ht, false);
            if (tl) tl->mark("exchange-send", false);
            return;
        }
        finish_inflight();
        if (tl) tl->mark("exchange-send", true);
        dist::Tag tag;
        tag.kind = static_cast<std::uint32_t>(dist::TagKind::half_sum);
        tag.layer = L;
        tag.request = (calls + c) * 2 + which;
        const auto ht = tl ? tl->host_begin("send") : 0;
        comm.set_next_direct_hint(next_bytes);
        pf_comm_inflight = true; // also cover a partially submitted start throwing
        if (async_group) {
            fences.source_pending[c] = comm.start_async(nullptr, P[c], R[c], bytes, tag,
                                                        fences.last_r_use[c], fences.p_free[c]);
            if (!pf_late_src_fence) wait_source(c); // Fix A alone retains the all-D2H main fence
        } else comm.start(nullptr, P[c], bytes, tag);
        if (tl) tl->host_end(ht, false);
        fifo[f_tail++ % fifo.size()] = Pending{c, false};
        inflight = true;
        if (tl) tl->mark("exchange-send", false);
    };
    const auto recv = [&](std::size_t c) {
        if (!via_comm) {
            const auto ht = tl ? tl->host_begin("recv") : 0;
            const bool slabbed = pf_slab_bytes(N[c]) != 0;
            const auto view = slabbed ? pf->recv_slabs() : pf->recv();
            if (slabbed) pf->wait_slab(0);
            if (tl) tl->host_end(ht, true);
            return view;
        }
        Pending& e = fifo[f_head % fifo.size()];
        if (e.c != c) throw std::logic_error("prefill_group: receive order");
        if (!e.done) finish_inflight();
        ++f_head;
        return px::Exchanger::View{P[c], R[c]};
    };
    if (attn_prefill_fused && slots) {
        std::array<std::uint32_t, kPfGroupMax> member_slots{};
        for (std::size_t c = 0; c < m; ++c) member_slots[c] = unit[c].slot;
        prefill_tables(std::span<const std::uint32_t>(member_slots.data(), m));
    } else if (attn_prefill_fused) {
        prefill_table(unit[0].slot);
    }
    for (std::size_t c = 0; task.layer == 0 && task.first_layer > 0 && c < m; ++c) {
        use(c);
        fetch_cut(unit[c].pos0, N[c]);
    }
    for (std::size_t c = 0; L0 == 0 && c < m; ++c) {
        use(c);
        embed_rows(unit[c].toks, N[c]);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, rmsnorm_gemma_kernel, dim3(static_cast<unsigned>(N[c])), dim3(256), 0, nullptr, h, w_in0, hn, kHidden);
    }
    const bool i4_on = model_fast_i4 && task.i4.on && mmoe::prefill_iu4();
    const bool pf_stats = task.open;
    if (i4_on) jit_begin();
    else if (pf_stats) jit_collect();
    // Prompt-chunk units have m >= 2; a multi-slot unit's tail may have m == 1 (slots: never headless).
    // run_unit() never calls capture_tap/tap_sink; taps_on alone (e.g. set for another live drafter context while this
    // prefill has no tap_sink) does not observe leading chunks' rows.
    const bool unit_observed = (taps_on && static_cast<bool>(tap_sink)) || check_prompt_outputs;
    std::size_t last_skip0 = 0;  // headless chunks of the last layer (their final post is not run)
    for (unsigned L = L0; L < L1; ++L) {
        const Layer& y = layers[L];
        if (tl) tl->context(task.c, L);
        // Headless chunks (strix/prefill_headless.hpp): at the last layer every chunk but the last runs cache-only;
        // skip0 = the leading chunks that did, whose exchanges, post, router, FFN and final post are not run (both
        // ranks decide from the same inputs). Rows of other chunks are observed with an active tap sink or output digests.
        const unsigned headless = pf_headless && !slots ? strix::prefill_headless::headless_chunks(L, kLayers, static_cast<unsigned>(m),
                                                                                          L1 == kLayers, unit_observed)
                                              : 0U;
        std::size_t skip0 = 0;
        for (std::size_t c = 0; c < m; ++c) {
            use(c);
            if (L > L0) {
                const auto view = recv(c);
                if (tl) tl->mark("ffn-post", true);
                post_view(N[c], view, layers[L - 1].w_next, nullptr, nullptr);
                last_read(c);
                if (tl) tl->mark("ffn-post", false);
            }  // L0 > 0: done at the pause
            float* o = out_of(c);
            if (stage_attn(L, N[c], {}, unit[c].slot, unit[c].pos0, o, c < headless)) {
                if (skip0 != c) throw std::logic_error("prefill_group: headless chunks must lead the unit");
                skip0 = c + 1;
                ++pf_headless_chunks;
                continue;
            }
            const auto next_fmt = packed ? pf_fmt : strix::xport::ExchangeFormat::f32;
            const std::size_t next_c = c + 1 < m ? c + 1 : skip0;
            const std::size_t next_bytes =
                next_c < m ? strix::xport::exchange_payload_bytes(next_fmt, N[next_c], kHidden) : 0;
            send(c, 0, L, o, next_bytes);
        }
        last_skip0 = skip0;
        if (skip0 != 0 && !pf_headless_logged) {
            pf_headless_logged = true;
            std::fprintf(stderr, "strix-minimax: prefill headless chunks: last layer cache-only for %zu of %zu chunks (STRIX_MM_PF_HEADLESS=0 runs them full)\n",
                         skip0, m);
        }
        const auto* i4 = i4_on && i4_jit_layer(L) ? jit_acquire(L, L1) : nullptr;
        const strix::route::LayerScope route_layer(gemv || L < kFirstMoe ? ~0U : L, route_i4_reason(L, i4 != nullptr));
        const auto post_router = [&](std::size_t c) {
            use(c);
            const auto view = recv(c);
            if (tl) tl->mark("attention-post-router", true);
            post_view(N[c], view, y.w_post, y.wr, y.wb);
            if (y.moe) strix::moe_core::route_tap(L, static_cast<std::uint32_t>(N[c]), kTopE, kExperts, ids_d, wts4_d, nullptr);
            last_read(c);
            if (tl) tl->mark("attention-post-router", false);
        };
        const std::size_t moe_w = slots ? pf_slots_moe_width(L, i4 != nullptr, std::span<const std::size_t>(N.data(), m))
                                        : pf_moe_width(L, i4 != nullptr, m);
        if (i4 == nullptr && pf_stats && y.moe) jit_moe_begin(L);  // EXL3 timing does not depend on the row gate
        for (std::size_t c0 = skip0; c0 < m;) {
            // A sub-group runs as one group-wide MoE call when every member writes its own output buffer (the
            // module's TX slots in place, or the communicator's per-member partials) and has the rows the
            // group-wide plan needs (any member length: the view carries each member's first row); any other span
            // keeps one call per chunk.
            const std::size_t span = std::min<std::size_t>(moe_w, m - c0);
            bool grouped = span >= 2;
            for (std::size_t c = c0; grouped && c < c0 + span; ++c)
                grouped = N[c] >= mmoe::prefill_moe_group_min_rows() &&
                          (via_comm || (packed ? pf_packed_ready : pf_inplace || (pf_tx_uncached && N[c] > kMaxStepRows)));
            if (!grouped) {
                for (std::size_t c = c0; c < c0 + span; ++c) {
                    post_router(c);
                    float* o = out_of(c);
                    stage_ffn(L, N[c], o, i4);
                    if (y.moe) jit_count(L, i4 != nullptr);
                    const auto next_fmt = packed ? pf_fmt : strix::xport::ExchangeFormat::f32;
                    std::size_t next_bytes = 0;
                    if (c + 1 < m) {
                        next_bytes = strix::xport::exchange_payload_bytes(next_fmt, N[c + 1], kHidden);
                    } else if (L + 1 < L1) {
                        const std::size_t next_headless =
                            pf_headless && !slots ? strix::prefill_headless::headless_chunks(
                                                        L + 1, kLayers, static_cast<unsigned>(m), L1 == kLayers,
                                                        unit_observed)
                                                  : 0U;
                        if (next_headless < m)
                            next_bytes = strix::xport::exchange_payload_bytes(next_fmt, N[next_headless], kHidden);
                    }
                    send(c, 1, L, o, next_bytes);
                }
                c0 += span;
                continue;
            }
            mmoe::PrefillMoeGroupView gv;
            gv.segments = static_cast<std::uint32_t>(span);
            std::array<float*, kPfGroupMax> O{};
            for (std::size_t sm = 0; sm < span; ++sm) {
                const std::size_t c = c0 + sm;
                post_router(c);
                gv.rows += static_cast<std::uint32_t>(N[c]);
                gv.row0[sm + 1] = gv.rows;
                gv.y[sm] = HN[c];
                gv.routes[sm] = RT[c];
            }
            for (std::size_t sm = 0; sm < span; ++sm) {
                wait_source(c0 + sm);
                O[sm] = via_comm ? P[c0 + sm]
                      : packed ? (sm == 0 ? part : grp_part[sm - 1])  // each member's FP32 device partial, packed at send
                             : static_cast<float*>(pf->tx(static_cast<unsigned>(sm)));
                gv.out[sm] = O[sm];
            }
            use(c0);
            stage_ffn_group(L, gv, slots);
            jit_count(L, false);
            for (std::size_t sm = 0; sm < span; ++sm) {
                use(c0 + sm);
                const std::size_t c = c0 + sm;
                const auto next_fmt = packed ? pf_fmt : strix::xport::ExchangeFormat::f32;
                std::size_t next_bytes = 0;
                if (c + 1 < m) {
                    next_bytes = strix::xport::exchange_payload_bytes(next_fmt, N[c + 1], kHidden);
                } else if (L + 1 < L1) {
                    const std::size_t next_headless =
                        pf_headless && !slots ? strix::prefill_headless::headless_chunks(
                                                    L + 1, kLayers, static_cast<unsigned>(m), L1 == kLayers,
                                                    unit_observed)
                                              : 0U;
                    if (next_headless < m)
                        next_bytes = strix::xport::exchange_payload_bytes(next_fmt, N[next_headless], kHidden);
                }
                send(c, 1, L, O[sm], next_bytes);
            }
            c0 += span;
        }
        if (i4 != nullptr) jit_release(L); else jit_moe_end(L);
    }
    for (std::size_t c = L1 == kLayers ? last_skip0 : 0; c < m; ++c) {
        use(c);
        const auto view = recv(c);
        if (tl) tl->mark("ffn-post", true);
        post_view(N[c], view, layers[L1 - 1].w_next, nullptr, nullptr);
        last_read(c);
        if (tl) tl->mark("ffn-post", false);
    }
    // A unit may pause, run decode on part/remote, park, or start an
    // ungrouped tail next. Close every outstanding source read on main.
    for (std::size_t c = 0; c < m; ++c) wait_source(c);
    if (tl) {
        tl->pipeline_reuse_wait += comm.stats().pipeline_reuse_wait - pipeline_reuse_before;
        tl->host_reuse_wait += comm.stats().host_reuse_wait - host_reuse_before;
    }
    return L1 == kLayers ? HN[m - 1] : nullptr;
}

std::vector<float> Engine::Impl::prefill_out_rows() {
    if (last_out.first == nullptr) return {};
    hip_ok(hipDeviceSynchronize(), "out rows");
    std::vector<float> rows(last_out.second * kHidden);
    hip_ok(hipMemcpy(rows.data(), last_out.first, rows.size() * 4, hipMemcpyDeviceToHost), "out rows copy");
    return rows;
}

// This rank's vocabulary slice of the head logits of the last `want` final normed rows ([rows][vn]; teacher-forced
// per-token quality comparisons). The G4 gather path's head gemm, 256 rows per chunk.
std::vector<float> Engine::Impl::prefill_out_logits(std::size_t want) {
    if (last_out.first == nullptr || want == 0) return {};
    hip_ok(hipDeviceSynchronize(), "out logits");
    const std::size_t nr = std::min<std::size_t>(want, last_out.second);
    const float* src = last_out.first + (last_out.second - nr) * kHidden;
    std::vector<float> out(nr * vn);
    for (std::size_t r0 = 0; r0 < nr; r0 += kGatherRows) {
        const std::size_t n = std::min(kGatherRows, nr - r0);
        if (!hybrid_head_rows(src + r0 * kHidden, n, logits, ::strix::weight::hybrid_rot_lut::Pass::prefill, nullptr))
            lib.mm(head, src + r0 * kHidden, logits, n, false);
        hip_ok(hipMemcpy(out.data() + r0 * vn, logits, n * vn * 4, hipMemcpyDeviceToHost), "out logits copy");
    }
    return out;
}

std::uint64_t Engine::Impl::prefill_out_fnv() {
    if (last_out.first == nullptr) return 0;
    hip_ok(hipDeviceSynchronize(), "out fnv");
    std::vector<float> rows(last_out.second * kHidden);
    hip_ok(hipMemcpy(rows.data(), last_out.first, rows.size() * 4, hipMemcpyDeviceToHost), "out fnv copy");
    return strix::session::state_image::fnv64(std::as_bytes(std::span(rows)));
}

std::uint64_t Engine::Impl::activation_fnv(Engine::PfTaskId id) {
    const bool is_parked = parked.open && parked.id == id;
    if (!is_parked && (!task.open || task.id != id)) throw std::logic_error("activation fnv: task ID");
    retire_prefill();
    const bool saved = !is_parked && task.saved;
    if (saved) restore_rows();
    hip_ok(hipDeviceSynchronize(), "activation fnv");
    const auto& t = is_parked ? parked : task;
    const float* h0 = is_parked ? base_bank.h : h;
    const float* hn0 = is_parked ? base_bank.hn : hn;
    const float* taps = is_parked ? base_bank.taps : taps_d;
    std::uint64_t f = 14695981039346656037ULL;
    const auto mix = [&](const float* src, std::size_t count) {
        std::vector<float> host_values(count);
        hip_ok(hipMemcpy(host_values.data(), src, count * sizeof(float), hipMemcpyDeviceToHost), "activation fnv copy");
        f = strix::session::state_image::fnv64(std::as_bytes(std::span(host_values)), f);
    };
    if (t.layer > 0) {
        for (std::size_t member = 0; member < t.m; ++member) {
            const auto rows = std::min<std::size_t>(opt.max_rows, t.rows - member * opt.max_rows);
            mix(member == 0 ? h0 : grp_h[member - 1], rows * kHidden);
            mix(member == 0 ? hn0 : grp_hn[member - 1], rows * kHidden);
        }
        if (taps_on && !t.grouped) {
            constexpr unsigned tap_layers[] = {3, 17, 31, 45, 59};
            for (std::size_t row = 0; row < t.rows; ++row)
                for (unsigned tap = 0; tap < 5; ++tap)
                    if (tap_layers[tap] < t.layer) mix(taps + (row * 5 + tap) * kHidden, kHidden);
        }
    }
    if (saved) save_rows();
    return f;
}

}  // namespace strix::minimax::engine
