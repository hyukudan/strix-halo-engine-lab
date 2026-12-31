#include "engine_impl.hpp"
#include "glm/prefill/glm_pf_wmma.hpp"
#include "strix/pair/tp_binding.hpp"
#include "strix/profile/decline.hpp"

namespace strix::glm::engine {

void Engine::Impl::check_flag(const char* where) {
    unsigned f = 0;
    read_decisions({&f, 1U}, flag, "flag", "flag sync");
    check_flag_value(f, where);
}

void Engine::Impl::check_flag_value(unsigned value, const char* where) {
    if (!value) return;
    const std::string error = std::string("non-finite value (checkpoints C1-C5) at ") + where;
    if (comm != nullptr) comm->cancel_pending(error);
    throw std::runtime_error(error);
}

// After the head collective (G12): this rank's flag is clear (check_flag ran) but a merged row carries the shared
// non-finite sentinel, so the peer flagged in the same step. Fail here, before the ids are consumed or committed.
void Engine::Impl::check_peer_finite(std::span<const std::uint32_t> peer_ids, const char* where) {
    if (!strix::pair::argmax_any_nonfinite(peer_ids.data(), peer_ids.size())) return;
    const std::string error = std::string("non-finite value on the peer rank (checkpoints C1-C5) at ") + where;
    if (comm != nullptr) comm->cancel_pending(error);
    throw std::runtime_error(error);
}

void Engine::Impl::read_decisions(std::span<std::uint32_t> out, const std::uint32_t* source, const char* operation, const char* fence) {
    if (id_reply && out.size() <= decode_rows) {
        const auto reply = id_reply->receive(stream, [&](auto& staging, auto copy) {
            copy(std::span(staging).first(out.size()), source, operation);
        }, fence);
        std::copy_n(reply.begin(), out.size(), out.begin());
    } else {
        hip_ok(hipMemcpyAsync(out.data(), source, out.size_bytes(), hipMemcpyDeviceToHost, stream), operation);
        hip_ok(hipStreamSynchronize(stream), fence);
    }
}

// One forward of R <= 8 rows through layers [0, n_layers); X holds the 4-stream residual afterwards.
// Post-exchange consumers: the exact fast forms (glm_post_fast, gated bitwise vs Tier A) by
// default; STRIX_GLM_POST=ref keeps the Tier A kernels (dev::hc_pre / dense / route).
void Engine::Impl::hc_pre(const float* x, const float* fn, const float* hc_base, const float* scale, float* f, float* m, float* c, unsigned R) {
    if (r1b) strix::glm::r1b::hc_pre(x, fn, hc_base, scale, f, m, c, R, stream);  // default generated identity (blocked fn chains; prompts use R1)
    else if (post_ref) D::hc_pre(x, fn, hc_base, scale, f, m, c, R, stream);
    else xfer::hc_pre_v3(x, fn, hc_base, scale, f, m, c, R, stream, hc_pre_variant);
}

void Engine::Impl::router_route(const float* x, const MoeLayerWeights& w, unsigned R) {
    router_route_impl(x, w, R);
    if (route_log && route_log_d != nullptr && cur_layer < kLayers + 1)
        hip_ok(hipMemcpyAsync(route_log_d + static_cast<std::size_t>(cur_layer) * kTopE, ids, kTopE * 4, hipMemcpyDeviceToDevice, stream), "route log");
}

void Engine::Impl::router_route_impl(const float* x, const MoeLayerWeights& w, unsigned R, std::size_t row_offset) {
    float* const layer_rlog = rlog + row_offset * kExperts;
    std::uint32_t* const layer_ids = ids + row_offset * kTopE;
    float* const layer_wts = wts + row_offset * kTopE;
    if (r1b) {  // default generated identity: blocked router logits; selection / weights (R5 / R14) unchanged
        const int variant = strix::glm::r1b::dense_variant();
        const bool packed = (variant == 7 || variant == 6 || (variant == 5 && R == 1)) && w.router_packed != nullptr;
        strix::glm::r1b::router_dense(x, packed ? w.router_packed : w.router, layer_rlog, R, stream,
                                     variant == 5 || variant == 6 || variant == 7 ? (packed ? variant : 2) : variant);
        xfer::route_v2(layer_rlog, w.bias, layer_ids, layer_wts, R, stream);
    } else if (post_ref) {
        D::dense(x, w.router, D::WType::F16, kHidden, 0, kExperts, layer_rlog, R, stream);
        D::route(layer_rlog, w.bias, layer_ids, layer_wts, R, stream);
    } else {
        xfer::router_dense(x, w.router, layer_rlog, R, stream, -1);
        xfer::route_v2(layer_rlog, w.bias, layer_ids, layer_wts, R, stream);
    }
}

// Sublayer boundary: TP reduce of `part` + R7 expand into X. The exchange's fused form when it has one and the call
// supports per-row flags when the exchange provides them (STRIX_GLM_BOUNDARY=0 forces the split form).
// pfc (chunked prefill rows, up to max_rows): always the split form (the fused kernels take decode rows only).
// `produced`: the partial already written to (and published from) the exchange's TX slot by its producer.
void Engine::Impl::boundary(unsigned* c1, unsigned c1_stride, unsigned R, bool pfc, const float* produced) {
    if (!pfc && boundary_fused && xch->fused_boundary_rows(produced != nullptr ? produced : part, X, mix, X2, c1, R, c1_stride, stream)) {
        mark(segXch);  // the fused kernel: exchange wait + R17 + R7
    } else {
        xch->reduce(part, R, stream);
        mark(segXch);
        D::hc_expand(X, mix, part, X2, c1, R, stream, c1_stride);
        mark(segHc);
    }
    std::swap(X, X2);
}

bool Engine::Impl::bind_pair_forward_key(PairGraphBinding& key, unsigned phase, std::span<const Row> rows,
                           const SpecRows* spec) {
    const auto width = static_cast<unsigned>(rows.size());
    const bool narrow = width <= decode_rows;
    key.shape = {.workspace = forward_workspace_generation(), .width = width,
                 .ring_phase = phase, .verify = spec != nullptr, .r1b = strix::glm::r1b::active(),
                 .producer = narrow && xb_publish_on(),
                 .split = narrow && width >= 2 && split_policy().on(width),
                 .fold = xfer::XferExchange::fold_enabled()};
    bool valid_shape = true;
    ::strix::serve::for_each_row_tile(width, decode_rows, spec, [&](unsigned first, unsigned count, const SpecRows* window) {
        const auto shape = attn->pair_graph_shape(rows.subspan(first, count), window != nullptr);
        if (shape) key.attention[key.tiles++] = *shape;
        else valid_shape = false;
    });
    if (!valid_shape) return false;
    key.layout.bind(rows, spec);
    return true;
}

[[nodiscard]] ::strix::serve::ForwardGraphDiagnostics Engine::Impl::forward_diagnostics(bool route_supported) const {
    return {.route_supported = route_supported, .capturing = pair_graphs.capturing(), .profiling = profiling,
            .layer_dump = layer_dump != nullptr, .null_site = null_layer >= 0, .route_log = route_log,
            .route_tap = strix::moe_core::route_tap_active()};
}

template <class Enqueue>
bool Engine::Impl::try_pair_forward(xfer::XferExchange& exchange, std::span<const Row> rows, unsigned layers_count,
                      const SpecRows* spec, Enqueue&& enqueue) {
    const auto width = static_cast<unsigned>(rows.size());
    // GlmPfPath::moe allocates/updates pinned expert tables lazily (hipHostMalloc / hipStreamSynchronize)
    // when wide_decode runs single_pass_exact; keep those wide rounds eager so stream capture cannot poison.
    const bool wide_pf_exact = width > decode_rows && pf_installed && pf && pf->exact_linears();
    auto diagnostics = forward_diagnostics(native_step_paths && moe_fast && boundary_fused && !units.active && !kv_shard && !wide_pf_exact);
    diagnostics.workspace_guard = strix::envcfg::lookup_unrecorded("STRIX_GLM_WS_GUARD") != nullptr;
    const ::strix::serve::PairForwardStep step{width, layers_count, spec != nullptr, defer_layer_flag};
    const ::strix::serve::PairForwardState state{X, X2, cur_layer, xb_publish_count};
    const auto ready = [&] {
        if (!pair_moe_warm)
            pair_moe_warm = std::ranges::none_of(layers, [&](const LayerW& w) {
                return !w.mtp && w.moe && moe->warm_bytes(w.moew) != 0;
            });
        return pair_moe_warm;
    };
    const auto bind_key = [&](PairGraphBinding& key, unsigned phase) { return bind_pair_forward_key(key, phase, rows, spec); };
    const auto recording = [&](bool active) { lib.recording_forward(active); };
    const auto head_work = [&] {
        enqueue_head(width, spec ? spec->row_flag : flag, spec ? 1U : 0U);
        if (spec) enqueue_pair_verify(exchange, width, *spec);
        else exchange.enqueue_argmax(amv, ami, flag, width, stream);
    };
    // STRIX_GLM_PAIR_RUN_AHEAD=1: a plain decode round is launched while the previous one is still unverified and
    // enters the exchange's ledger; step() verifies the older round during this one. Verify rounds retire as before:
    // verify_rows() consumes pair_verify's reply and checkpoint buffers before commit/drafter catch-up. Extending
    // this lifetime needs a verify-specific retirement owner and its rejection/state gates, not just removal of
    // spec == nullptr here. Keep the explicit switch and incumbent default until those gates exist.
    if (exchange.pair_run_ahead() && spec == nullptr)
        return ::strix::serve::run_pair_forward_ahead(pair_graphs, exchange, stream, diagnostics, step, state, decode_graph_stats,
            exchange.forward_epochs(), exchange.forward_step(), ready, bind_key, recording, enqueue, head_work,
            [&](const xfer::XferExchange::ForwardEpochs::Epoch& epoch) { exchange.harvest_forward(epoch); });
    return ::strix::serve::run_pair_forward(pair_graphs, exchange, stream, diagnostics, step, state, decode_graph_stats,
                                            ready, bind_key, recording, enqueue, head_work);
}

// sp != nullptr: speculative verify rows (one slot): checkpoints go to sp->row_flag[r], nothing throws here.
// pfc: a chunk of a chunked prefill (rows of one slot, any count <= max_rows): attention, MoE and the dense FFN go
// through the PrefillPath seam; the row-batched Tier A sites use pf::hc_pre_rows / pf::dense_rows (== decode bits).
// [l0, l1) (prefill units): one layer range of a prefill piece; the residual X and the rows' slot / position
// arrays stay in the piece's row buffers between ranges (embedding only at l0 == 0). Default: all n_layers.
bool Engine::Impl::layers_forward(std::span<const Row> rows, unsigned n_layers, ForwardKind kind, const SpecRows* sp,
                    unsigned l0, unsigned l1, DecodeInputs* pinned, bool pair_head,
                    const Exchange::MergeCtl* verify_control, bool grouped) {
    const bool pfc = kind == ForwardKind::Prefill;
    if (rows.empty()) throw std::invalid_argument("layers_forward: rows must be nonempty");
    if (!pfc && rows.size() > opt.step_rows)
        throw std::invalid_argument("layers_forward: decode rows exceed the target workspace");
    if (rows.size() > std::max(opt.step_rows, opt.max_rows))
        throw std::invalid_argument("layers_forward: rows > max_rows");
    const auto R = static_cast<unsigned>(rows.size());
    const bool seqpar = pfc && pf_seqpar && !pf_force_legacy && xfer::seqpar_admits(R);
    l1 = std::min(l1, n_layers);
    if (resident.grouped && (!grouped || l0 != resident.layer_begin || l1 != resident.layer_end))
        throw std::logic_error("GLM grouped weights require grouped decode");
    if (l0 != 0 || l1 != n_layers) {
        if (!(grouped || (pfc && unit_pausable(R))) || sp != nullptr || layer_dump != nullptr || null_layer >= 0 || l0 >= l1)
            throw std::logic_error("layers_forward: a layer range needs a pausable prefill piece");
    }
    if (units.paused && R > opt.step_rows)
        throw std::logic_error("layers_forward: a prefill piece is paused; only the target row window is free");
    if (pfc && pf_seqpar && !seqpar && l0 == 0) {
        profile::record_decline({"pf-seqpar", "on", "legacy", profile::DeclineOrigin::backend,
            "phase=prefill rows=" + std::to_string(R) + " rank=" + std::to_string(opt.rank),
            pf_force_legacy ? "grouped prefill piece uses legacy layout" : "requires even rows >= 2"}, std::cerr);
    }
    if (pfc && opt.pf_pipeline == 2) {
        if (sp != nullptr || layer_dump != nullptr || null_layer >= 0)
            throw std::logic_error("prefill pipeline 2 does not support spec / layer_dump / null_layer hooks");
        if (!pf->supports_pipeline()) throw std::logic_error("prefill pipeline 2 needs an exact half-row PrefillPath");
        for (unsigned r = 1; r < R; ++r)
            if (rows[r].slot != rows[0].slot || rows[r].pos != rows[0].pos + r)
                throw std::invalid_argument("prefill pipeline 2 needs consecutive positions of one slot");
    }
    std::array<std::uint32_t, decode_rows> small_tk, small_sl;
    std::array<std::uint64_t, decode_rows> small_ps;
    std::vector<std::uint32_t> large_tk, large_sl;
    std::vector<std::uint64_t> large_ps;
    auto* tk = pinned ? pinned->tokens.data() : small_tk.data();
    auto* sl = pinned ? pinned->slots.data() : small_sl.data();
    auto* ps = pinned ? pinned->positions.data() : small_ps.data();
    if (R > decode_rows) {
        large_tk.resize(R);
        large_sl.resize(R);
        large_ps.resize(R);
        tk = large_tk.data();
        sl = large_sl.data();
        ps = large_ps.data();
    }
    for (unsigned r = 0; r < R; ++r) {
        tk[r] = rows[r].token;
        sl[r] = rows[r].slot;
        ps[r] = rows[r].pos;
        if (rows[r].slot >= opt.slots || rows[r].pos >= opt.capacity) throw std::out_of_range("row slot / position");
        if (rows[r].token >= kVocab) throw std::out_of_range("token id");
        // Rows of one slot: consecutive ascending positions in row order (the seams append before they read).
        for (unsigned q = r; q-- > 0;)
            if (rows[q].slot == rows[r].slot) {
                if (rows[r].pos != rows[q].pos + 1) throw std::invalid_argument("rows of one slot need consecutive ascending positions");
                break;
            }
    }
    const bool reuse = chained_buffer == tok_d && kind == ForwardKind::Plain && !grouped && R == 1U &&
                       tk[0] == chained_token && sl[0] == chained_slot && ps[0] == chained_pos;
    chained_buffer = nullptr;
    if (!reuse) hip_ok(hipMemcpyAsync(tok_d, tk, R * 4, hipMemcpyHostToDevice, stream), "tokens");
    hip_ok(hipMemcpyAsync(slot_d, sl, R * 4, hipMemcpyHostToDevice, stream), "slots");
    hip_ok(hipMemcpyAsync(pos_d, ps, R * 8, hipMemcpyHostToDevice, stream), "pos");
    const bool pair_candidate = pair_head && l0 == 0 && l1 == n_layers && n_layers == kLayers &&
                                (kind == ForwardKind::Plain || kind == ForwardKind::Verify) && opt.world == 2 &&
                                ::strix::serve::pair_forward_graph_enabled();
    if (pair_candidate) select_exchange(kind, R, true);
    auto* exchange = pair_candidate ? dynamic_cast<xfer::XferExchange*>(xch.get()) : nullptr;
    bool device_verify = exchange && verify_control;
    if (device_verify) {
        try {
            pair_verify.stage(*verify_control);
        } catch (const std::runtime_error&) {
            // Both paths speak the same control frame, including on an
            // asymmetric resource refusal or rejected capture.
            (void)hipGetLastError();
            device_verify = false;
        }
    }
    const auto enqueue = [&] { enqueue_layer_body(rows, n_layers, kind, sp, l0, l1, seqpar, pair_candidate); };
    if (exchange && (kind == ForwardKind::Plain || device_verify) &&
        try_pair_forward(*exchange, rows, n_layers, sp, enqueue))
        return true;
    enqueue();
    if (!device_verify) return false;
    enqueue_head(R, sp->row_flag, 1U);
    enqueue_pair_verify(*exchange, R, *sp);
    return true;
}

void Engine::Impl::enqueue_layer_body(std::span<const Row> rows, unsigned n_layers, ForwardKind kind, const SpecRows* sp,
                        unsigned l0, unsigned l1, bool seqpar, bool exchange_selected) {
    const bool pfc = kind == ForwardKind::Prefill;
    const auto R = static_cast<unsigned>(rows.size());
    seg_n = 0;  // only step() collects; a verify / gate forward's marks are dropped here
    mark(segStart);
    if (l0 != 0) {
        // a resumed range: the piece's residual is already in X
    } else if (seqpar) {
        for (unsigned i = 0; i < xfer::seqpar_tiles(R, opt.pf_pipeline); ++i) {
            const auto embed_rows = xfer::seqpar_owner(xfer::seqpar_tile(R, opt.pf_pipeline, i), opt.rank);
            STRIX_HIP_LAUNCH(Rdna3Layout, core::bf16_embedding_device_rows_kernel<kHidden, kHc><<<dim3(kHidden / 256, embed_rows.count), 256, 0, stream>>>(
                embed, tok_d + embed_rows.first, X + embed_rows.elements(kHc * kHidden)));
        }
    } else {
        STRIX_HIP_LAUNCH(Rdna3Layout, core::bf16_embedding_device_rows_kernel<kHidden, kHc><<<dim3(kHidden / 256, R), 256, 0, stream>>>(embed, tok_d, X));
    }
    hip_ok(hipGetLastError(), "embed");
    if (pfc && l0 == 0 && !embed_chunk.empty()) splice_embed_rows(embed_chunk, X, kHc, R, seqpar);
    mark(segEmbed);
    if (pfc && r1b) throw std::logic_error("r1b-all needs the reference prefill; the chunked prefill implements R1 prompts");
    if (!exchange_selected) select_exchange(kind, R);
    if (seqpar) {
        layers_forward_seqpar(rows, n_layers, l0, l1);
        return;
    }
    if (pfc && opt.pf_pipeline == 2) {
        layers_forward_pipeline(rows, n_layers);
        return;
    }
    CallCtx c{&lib, rows, slot_d, pos_d, flag, stream, !pfc, sp};
    const bool capture = ::strix::serve::capture_eligible(
        forward_diagnostics((kind == ForwardKind::Plain || kind == ForwardKind::Verify) && native_step_paths && !kv_shard));
    const bool producer_publish = boundary_fused && xb_publish_on() && xch == decode_xch;
    const float* const step_residual = X;
    const auto select_programs = [&] {
        return capture ? layer_graphs.programs(
            {step_residual, xn, forward_workspace_generation(), R, r1b, sp != nullptr, producer_publish}) : nullptr;
    };
    auto workspace = forward_workspace_generation();
    auto* programs = select_programs();
    const auto refresh_programs = [&] {
        if (workspace != forward_workspace_generation()) {
            workspace = forward_workspace_generation();
            programs = select_programs();
        }
    };
    const auto captures_before = layer_graphs.instantiations();
    unsigned* const c1 = sp ? sp->row_flag : flag;  // C1 per row in spec mode
    const unsigned c1_stride = sp ? 1U : 0U;
    const bool mixnorm = pfc && glm::pf::hc_mix_norm_enabled();
    // Split frames only on the default producers (Tier B o projection, FastMoe down_kernel) and the kernel-wait consumer; any
    // other combination (comm exchange, pipe / core / fast_i4 MoE, prepared o) stays unsplit: the seams' splits_o /
    // publishes_split and Exchange::producer_slot_split decide it per layer, identically on both ranks.
    // R >= 2: the 1-row MoE launch (launch_rows_sg MaxR 1) has no split down form.
    const bool wide_decode = !pfc && R > decode_rows;
    const bool split_on = !wide_decode && !pfc && boundary_fused && xb_publish_on() && decode_xch != nullptr && R >= 2 && split_policy().on(R);
    if (opt.decode_wire_format != 0U && xch == decode_xch) {
        if (auto* packed = dynamic_cast<xfer::XferExchange*>(xch.get())) packed->set_packed_split(split_on);
    }
    SplitMid split_ctx{xch.get(), R, kSplitHead};
    const auto norm_site = [&](const HcSite& site, const std::uint16_t* norm) {
        if (mixnorm) {
            glm::pf::hc_pre_rows_v2(X, site.fn, site.base, site.scale, F, hz, mix, norm, xn, R, stream, hc_projection(site));
            return;
        }
        if (pfc) {
            glm::pf::hc_pre_rows(X, site.fn, site.base, site.scale, F, hz, mix, xc, R, stream, hc_projection(site));
            D::GlmNorm::run(xc, norm, D::WType::BF16, kHidden, kEps, xn, R, stream);
            return;
        }
        // The decode HC kernels reuse one tile of scratch. Keep each
        // launch on that reduction and write its result into the wide image.
        ::strix::serve::for_each_row_tile(R, decode_rows, [&](unsigned row, unsigned n) {
            const auto hidden_offset = std::size_t{row} * kHidden;
            const auto mix_offset = std::size_t{row} * kHcMix;
            const auto* x = X + hidden_offset * kHc;
            auto* f = F + hidden_offset * kHc;
            if (r1b && strix::glm::r1b::hc_norm_enabled()) {
                strix::glm::r1b::hc_pre_norm(x, site.fn, site.base, site.scale, f, mix + mix_offset,
                                          xc + hidden_offset, norm, xn + hidden_offset, n, stream);
            } else {
                hc_pre(x, site.fn, site.base, site.scale, f, mix + mix_offset, xc + hidden_offset, n);
                D::GlmNorm::run(xc + hidden_offset, norm, D::WType::BF16, kHidden, kEps,
                                xn + hidden_offset, n, stream);
            }
        });
    };
    for (unsigned li = l0; li < l1; ++li) {
        LayerW& w = layers[li];
        cur_layer = li;
        c.graph_stage = capture ? li : ~0U;
        const float* attn_produced = nullptr;  // the attention partial when its producer wrote the TX slot
        refresh_programs();
        layer_graphs.run(programs, 2U * li, stream, [&] {
            norm_site(w.hc_attn, w.in_norm);
            mark(segHc);
        });
        if (pfc) {
            for_slot_runs(c.rows, [&](unsigned r0, unsigned n) {  // per slot run, as in the seqpar column calls
                const CallCtx cs = n == R ? c : CallCtx{&lib, c.rows.subspan(r0, n), slot_d + r0, pos_d + r0, flag, stream, false, nullptr};
                const float* xs = xn + std::size_t{r0} * kHidden;
                float* ys = part + std::size_t{r0} * kHidden;
                if (w.kda) pf->kda(w.kdaw, w.kst, cs, xs, ys);
                else if (kv_shard) kv_shard->prefill(*pf, w.dsaw, w.dst, cs, xs, ys);
                else pf->dsa(w.dsaw, w.dst, cs, xs, ys);
            });
        } else if (wide_decode) {
            const auto attend = [&](unsigned first, unsigned count, const SpecRows* window) {
                const auto offset = std::size_t{first} * kHidden;
                const CallCtx tile{&lib, c.rows.subspan(first, count), slot_d + first, pos_d + first,
                                   flag, stream, true, window};
                if (w.kda) attn->kda(w.kdaw, w.kst, tile, xn + offset, part + offset);
                else attn->dsa(w.dsaw, w.dst, tile, xn + offset, part + offset);
            };
            ::strix::serve::for_each_row_tile(R, decode_rows, sp, attend);
        } else {
            CallCtx ca = c;
            float* out = part;
            if (boundary_fused && xb_publish_on() && attn->publishes()) {  // the o projection writes and publishes the TX slot
                if (split_on && (w.kda ? attn->splits_o(w.kdaw) : attn->splits_o(w.dsaw))) {  // head + tail parts, two launches
                    const auto split_slot = xch->producer_slot_split(R, kSplitHead, stream);
                    if (split_slot.data != nullptr) {
                        ca.publish = split_slot.head;
                        ca.publish_tail = split_slot.tail;
                        ca.split_cols = kSplitHead;
                        ca.split_mid = &split_mid;
                        ca.split_mid_ctx = &split_ctx;
                        out = split_slot.data;
                        attn_produced = split_slot.data;
                        ++xb_publish_count;
                    }
                }
                const auto slot = attn_produced == nullptr ? xch->producer_slot(R, stream) : Exchange::ProducerSlot{};
                if (slot.data != nullptr) {
                    ca.publish = slot.publish;
                    out = slot.data;
                    attn_produced = slot.data;
                    ++xb_publish_count;
                }
            }
            if (w.kda) attn->kda(w.kdaw, w.kst, ca, xn, out);
            else attn->dsa(w.dsaw, w.dst, ca, xn, out);
        }
        mark(w.kda ? segKda : segDsa);
        boundary(c1, c1_stride, R, pfc, attn_produced);
        refresh_programs();
        layer_graphs.run(programs, 2U * li + 1U, stream, [&] {
            norm_site(w.hc_ffn, w.post_norm);
            mark(segHc);
            // A wide decode routes per decode_rows slice in its MoE branch below.
            if (!pfc && w.moe && !wide_decode) router_route(xn, w.moew, R);
            if (!pfc && !w.moe) {
                ::strix::serve::for_each_row_tile(R, decode_rows, [&](unsigned first, unsigned n) {
                    const auto offset = std::size_t{first} * kHidden;
                    lib.run(w.dense.gate, xn + offset, dg, n, stream);
                    lib.run(w.dense.up, xn + offset, du, n, stream);
                    D::swiglu(dg, du, da, std::size_t{n} * dense_i, stream);
                    lib.run(w.dense.down, da, part + offset, n, stream);
                });
            }
        });
        const float* produced = nullptr;  // the FFN partial when its producer wrote the TX slot
        if (w.moe) {
            if (pfc) {  // chunk rows: the row-tiled router chain (== decode bits) + R14 route
                pf_router(xn, w.moew, rlog, R, 0, stream);
                D::route(rlog, w.moew.bias, ids, wts, R, stream);
                strix::moe_core::route_tap(w.index, R, kTopE, kExperts, ids, wts, stream);
                if (moe_rows_by_seam(w)) {  // the engine's MoE seam, blocks of <= 8 rows: the decode identity (batch invariant)
                    const unsigned B = moe_seam_block(w);
                    ::strix::serve::for_each_row_tile(R, B, [&](unsigned q, unsigned n) {
                        const CallCtx cq{&lib, c.rows.subspan(q, n), slot_d + q, pos_d + q, flag, stream, false, nullptr};
                        moe->forward(w.moew, cq, xn + static_cast<std::size_t>(q) * kHidden, ids + static_cast<std::size_t>(q) * kTopE,
                                     wts + static_cast<std::size_t>(q) * kTopE, part + static_cast<std::size_t>(q) * kHidden);
                    });
                } else {
                    pf->moe(w.moew, c, xn, ids, wts, part);
                }
            } else if (wide_decode) {
                const unsigned exact_v = pf::exact_moe::selected_variant(R);
                const bool wmma_moe = pf::wmma_x::enabled() && (exact_v == 11U || exact_v == 14U);
                const bool single_pass_exact = pf_installed && pf && pf->exact_linears() && !w.moew.i4.on() &&
                                               !wmma_moe && !moe_rows_by_seam(w) && R <= opt.max_rows;
                const bool single_pass_seam = w.moew.r325.on() && R <= moe_seam_block(w);
                if (single_pass_exact || single_pass_seam) {
                    // Route each decode_rows tile into its own rlog/ids/wts slice (identical router
                    // bits), then execute all R rows in one expert-grouped pass so each active
                    // expert's weights are read once instead of once per 8-row tile.
                    ::strix::serve::for_each_row_tile(R, decode_rows, [&](unsigned first, unsigned n) {
                        const auto offset = std::size_t{first} * kHidden;
                        if (first == 0U) router_route(xn + offset, w.moew, n);
                        else router_route_impl(xn + offset, w.moew, n, first);
                    });
                    // Clear spec so GlmPfPath::moe -> rows_any accepts wide speculative verify batches.
                    const CallCtx mc{&lib, c.rows, slot_d, pos_d, flag, stream, true, nullptr};
                    if (single_pass_seam) moe->forward(w.moew, mc, xn, ids, wts, part);
                    else pf->moe(w.moew, mc, xn, ids, wts, part);
                } else {
                    ::strix::serve::for_each_row_tile(R, decode_rows, [&](unsigned first, unsigned n) {
                        const auto offset = std::size_t{first} * kHidden;
                        const CallCtx tile{&lib, c.rows.subspan(first, n), slot_d + first, pos_d + first,
                                           flag, stream, true, nullptr};
                        if (first == 0U) router_route(xn + offset, w.moew, n);
                        else router_route_impl(xn + offset, w.moew, n);
                        moe->forward(w.moew, tile, xn + offset, ids, wts, part + offset);
                    });
                }
            } else {
                if (boundary_fused && xb_publish_on() && moe->publishes(w.moew)) {  // per layer: a rot-lut325 layer does not publish
                    // The down kernel writes the partial into the TX slot and publishes it (pair/producer_publish).
                    if (split_on && moe->publishes_split(w.moew)) {  // head + tail parts, down_kernel on the group halves
                        const auto split_slot = xch->producer_slot_split(R, kSplitHead, stream);
                        if (split_slot.data != nullptr) {
                            CallCtx cp = c;
                            cp.publish = split_slot.head;
                            cp.publish_tail = split_slot.tail;
                            cp.split_cols = kSplitHead;
                            cp.split_mid = &split_mid;
                            cp.split_mid_ctx = &split_ctx;
                            moe->forward(w.moew, cp, xn, ids, wts, split_slot.data);
                            produced = split_slot.data;
                            ++xb_publish_count;
                        }
                    }
                    const auto slot = produced == nullptr ? xch->producer_slot(R, stream) : Exchange::ProducerSlot{};
                    if (slot.data != nullptr) {
                        CallCtx cp = c;
                        cp.publish = slot.publish;
                        moe->forward(w.moew, cp, xn, ids, wts, slot.data);
                        produced = slot.data;
                        ++xb_publish_count;
                    }
                }
                if (produced == nullptr) moe->forward(w.moew, c, xn, ids, wts, part);
            }
        } else if (pfc) {
            pf->dense(w.dense, c, xn, dense_i, part);
        }
        mark(w.moe ? segMoe : segDense);
        boundary(c1, c1_stride, R, pfc, produced);
        if (layer_dump != nullptr)
            hip_ok(hipMemcpyAsync(layer_dump->data() + static_cast<std::size_t>(li) * kHc * kHidden, X, kHc * kHidden * 4,
                                  hipMemcpyDeviceToHost, stream), "layer dump");
        // Test hook (gate null): one FP16 ulp on stream 0 of the row at null_pos. Every consumer stages its input as
        // FP16, so a one-f32-ulp flip was absorbed and the null equalled the reference bitwise (core/null_perturb.hpp).
        if (null_layer == static_cast<int>(li))
            for (unsigned q = 0; q < R; ++q)
                if (rows[q].pos == null_pos) {
                    float* at = X + (static_cast<std::size_t>(q) * kHc) * kHidden + null_elem;
                    std::uint32_t bits = 0;
                    hip_ok(hipMemcpyAsync(&bits, at, 4, hipMemcpyDeviceToHost, stream), "null flip read");
                    hip_ok(hipStreamSynchronize(stream), "null flip sync");
                    bits = strix::core::fp16_ulp_up_bits(bits);
                    hip_ok(hipMemcpyAsync(at, &bits, 4, hipMemcpyHostToDevice, stream), "null flip write");
                    hip_ok(hipStreamSynchronize(stream), "null flip sync");
                }
    }
    decode_graph_stats.capture(sp ? "verify-trunk" : "decode-trunk", R, captures_before, layer_graphs.instantiations());
    // Plain steps check the layers' checkpoints together with the head's (step), without a host round trip mid-step:
    // the flag is sticky and travels inside the head's argmax exchange, so a layer checkpoint on either rank throws on
    // both ranks after that one exchange and before any token is returned.
    if (sp == nullptr && !(kind == ForwardKind::Plain && defer_layer_flag)) check_flag("layers");
}

// The rank-local head consumes stable row images. A paired forward
// binds this work and its vocabulary exchange to the same executable.
void Engine::Impl::enqueue_head(unsigned rows, unsigned* flags, unsigned flag_stride, bool draft) {
    const HeadGraphBinding key{draft ? nullptr : X, draft ? nullptr : hfin, draft ? m_h : hidden,
                               flags, rows, flag_stride, lib.workspace_generation()};
    const auto work = [&] {
        if (key.residual) {
            D::hc_final(key.residual, key.final, rows, stream);
            D::GlmNorm::run(key.final, final_norm, D::WType::BF16, kHidden, kEps, key.input, rows, stream);
        }
        // The head workspace holds decode_rows rows; a wider verify runs it in row slices.
        ::strix::serve::for_each_row_tile(rows, decode_rows, [&](unsigned first, unsigned count) {
            run_head(key.input + std::size_t{first} * kHidden, logits + std::size_t{first} * vocab_n, count, stream,
                     draft ? ::strix::weight::hybrid_rot_lut::Pass::draft : ::strix::weight::hybrid_rot_lut::Pass::decode);
        });
        D::argmax(logits, vocab_n, vocab0, amv, ami, flags, rows, stream, flag_stride);
    };
    const auto captures = head_graphs.instantiations();
    if (!::strix::serve::capture_eligible({.capturing = pair_graphs.capturing(), .profiling = profiling}) ||
        !head_graphs.try_launch(key, stream, work)) {
        work();
        return;
    }
    decode_graph_stats.capture(draft ? "draft-head" : "target-head", rows, captures, head_graphs.instantiations());
}

std::vector<std::uint32_t> Engine::Impl::step(std::span<const Row> rows, const pair::TpBinding* stage, std::span<float> seam) {
    if (kv_shard && (rows.size() != 1 || rows[0].slot != 0))
        throw std::invalid_argument("kvshard: one committed decode row in slot zero required");
    if (load_test) throw std::logic_error("STRIX_GLM_LOAD_TEST: load only");
    if (rows.empty() || rows.size() > opt.step_rows) throw std::invalid_argument("step: target row capacity");
    if (opt.layers != kLayers && !smoke_head) throw std::logic_error("step needs all 45 layers (G3 uses gate_residual)");
    const auto R = static_cast<unsigned>(rows.size());
    pair::check_tp_step(stage, resident, R, kSeamFloatsPerRow, seam.size());  // == partition seam_bytes_per_row / 4
    if (stage) {
        if (units.paused || layer_dump || null_layer >= 0)
            throw std::invalid_argument("grouped step needs reference TP, plain decode and an idle engine");
        if (stage->layer_begin != 0U)
            hip_ok(hipMemcpyAsync(X, seam.data(), seam.size_bytes(), hipMemcpyHostToDevice, stream), "grouped residual in");
    }
    if (opt.spec)  // mode change spec -> plain: apply the slots' pending KDA rows first (design notes section 1)
        for (const Row& r : rows)
            if (pending.at(r.slot) > 0) flush(r.slot);
    xfer::XferExchange* ahead_xch = nullptr;
    xfer::XferExchange* ahead_round = nullptr;  // this step's round was launched with late retirement
    if (!stage && R <= decode_rows && run_ahead_requested && decode_xch && native_step_paths && moe_fast && attn->publishes() && defer_layer_flag &&
        !profiling && !kv_shard && !layer_dump && null_layer < 0 && !strix::moe_core::route_tap_active() &&
        strix::envcfg::lookup_unrecorded("STRIX_GLM_KVSHARD_DUMP") == nullptr) {
        select_exchange(ForwardKind::Plain, R);  // hand off the preceding transport at the boundary
        auto& channel = static_cast<xfer::XferExchange&>(*decode_xch);
        if (channel.prepare_run_ahead(stream)) ahead_xch = &channel;
    }
    bool paired_graph = false;
    auto enqueue_layers = [&] {
        if (stage) {
            layers_forward(rows, opt.layers, ForwardKind::Plain, nullptr, stage->layer_begin, stage->layer_end,
                           nullptr, false, nullptr, true);
        } else {
            paired_graph = layers_forward(rows, opt.layers, ForwardKind::Plain, nullptr, 0U, ~0U,
                                          ahead_xch ? run_ahead_inputs->get() : nullptr, ahead_xch == nullptr);
        }
    };
    auto enqueue_local_head = [&] {
        enqueue_head(R, flag, 0U);
        if (ahead_xch) ahead_xch->enqueue_argmax(amv, ami, flag, R, stream);
    };
    if (ahead_xch) {
        const bool first = !run_ahead;
        if (first) {
            run_ahead_inputs.emplace();
            run_ahead.emplace();
        }
        run_ahead->submit_and_retire(enqueue_layers, enqueue_local_head);
        if (decode_overlap) decode_overlap->prepare_next();
        ahead_xch->retire_forward();
        if (first) std::fprintf(stderr, "glm hip run-ahead active rank=%u\n", opt.rank);
    } else {
        enqueue_layers();
        if (stage && !stage->head) {
            check_flag("grouped layers");
            hip_ok(hipMemcpyAsync(seam.data(), X, seam.size_bytes(), hipMemcpyDeviceToHost, stream), "grouped residual out");
            hip_ok(hipStreamSynchronize(stream), "grouped residual sync");
            collect();
            ++prof.calls;
            return {};
        }
        if (!paired_graph) enqueue_local_head();
        if (decode_overlap) decode_overlap->prepare_next();
        if (paired_graph) {
            auto& paired = static_cast<xfer::XferExchange&>(*xch);
            if (paired.pair_run_ahead()) {
                // The round is in the exchange's ledger: its step advances now, the round before it is verified
                // while this one runs, and this one by the next step (or by the exchange's complete()).
                paired.launch_forward();
                paired.settle_forward();
                ahead_round = &paired;
            } else {
                paired.retire_forward();
            }
        } else {
            xch->argmax(amv, ami, flag, R, stream);  // the sticky flag travels with the head exchange
        }
    }
    // Only fully retired single-row greedy rounds may seed the next
    // embedding. Never bypass host verification, a late CRC or a grouped seam.
    const bool seed = chain_winner && opt.world == 2 && (ahead_xch || paired_graph) && !ahead_round &&
                      !stage && !opt.spec && !kv_shard &&
                      !profiling && !layer_dump && null_layer < 0 && R == 1U && opt.layers == kLayers;
    if (seed) hip_ok(hipMemcpyAsync(tok_d, ami, sizeof(*ami), hipMemcpyDeviceToDevice, stream), "chain winner");
    std::vector<std::uint32_t> out(R);
    const char* where = defer_layer_flag ? "layers / head" : "head";
    if (decode_overlap && !profiling && R <= decode_rows) {
        decode_readback.submit(stream, R + 1U,
            [&](auto staging, auto copy) {
                copy(staging.first(1U), flag);
                copy(staging.subspan(1U), ami);
            }, ::strix::serve::DeviceDecodeReadback::NoMainWork{});
        decode_overlap->prepare_next();
        const auto reply = decode_readback.receive();
        check_flag_value(reply.front(), where);
        std::ranges::copy(reply.subspan(1U), out.begin());
    } else {
        check_flag(where);
        mark(segHead);
        read_decisions(out, ami, "tokens out", "step sync");
    }
    // The round's stream work is complete: an exchange that failed so far, or a pack that could not carry a value,
    // throws here, before the tokens leave. Its CRC seal is checked by the next step.
    if (ahead_round) ahead_round->check_forward();
    check_peer_finite(out, "head");
    collect();
    if (seed) {
        chained_token = out.front();
        chained_slot = rows.front().slot;
        chained_pos = rows.front().pos + 1U;
        chained_buffer = tok_d;
    }
    ++prof.calls;
    return out;
}

std::vector<std::uint32_t> Engine::step_group(std::span<const Row> rows, const pair::TpBinding& stage, std::span<float> seam) {
    return impl_->step(rows, &stage, seam);
}

std::vector<float> Engine::Impl::gate_residual_layers(std::span<const std::uint32_t> tokens, unsigned n_layers) {
    if (resident.grouped) throw std::logic_error("GLM grouped weights require grouped decode");
    if (n_layers > opt.layers) throw std::invalid_argument("gate: more layers than loaded");
    const std::size_t per = static_cast<std::size_t>(n_layers) * kHc * kHidden;
    std::vector<float> out(tokens.size() * per), one(per);
    layer_dump = &one;
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        const Row r{0, tokens[t], t};
        layers_forward({&r, 1}, n_layers, ForwardKind::Gate);
        hip_ok(hipStreamSynchronize(stream), "gate sync");
        xch->complete(stream);
        std::copy(one.begin(), one.end(), out.begin() + static_cast<std::ptrdiff_t>(t * per));
    }
    layer_dump = nullptr;
    return out;
}

std::vector<float> Engine::Impl::gate_residual(std::span<const std::uint32_t> tokens, unsigned n_layers) {
    if (n_layers > opt.layers) throw std::invalid_argument("gate: more layers than loaded");
    std::vector<float> out(tokens.size() * kHc * kHidden);
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        const Row r{0, tokens[t], t};
        layers_forward({&r, 1}, n_layers, ForwardKind::Gate);
        hip_ok(hipMemcpyAsync(out.data() + t * kHc * kHidden, X, kHc * kHidden * 4, hipMemcpyDeviceToHost, stream), "residual");
        hip_ok(hipStreamSynchronize(stream), "gate sync");
        xch->complete(stream);  // every exchange of this forward verified before its residual is trusted
    }
    return out;
}

void Engine::Impl::reset(std::uint32_t slot) {
    const auto resident_layers = std::span(layers).subspan(resident.layer_begin);
    for (const LayerW& w : resident_layers)
        if (!w.kda && w.dst.dump_epoch == std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("kvshard: dump epoch exhausted");
    if (kv_shard) kv_shard->reset();
    for (LayerW& w : resident_layers) {
        if (w.kda) {
            const std::size_t s = static_cast<std::size_t>(kda_heads) * kKdaDim * kKdaDim, c = 3ULL * kda_heads * kKdaDim * 3;
            hip_ok(hipMemsetAsync(w.kst.S + slot * s, 0, s * 4, stream), "reset S");
            hip_ok(hipMemsetAsync(w.kst.conv + slot * c, 0, c * 4, stream), "reset conv");
        } else {
            ++w.dst.dump_epoch;
            const std::size_t cap = static_cast<std::size_t>(w.dst.shard ? kvshard::storage_tokens(w.dst.cap) : w.dst.cap);
            hip_ok(hipMemsetAsync(w.dst.latent + slot * cap * kKvLora, 0, cap * kKvLora * 2, stream), "reset latent");
            hip_ok(hipMemsetAsync(w.dst.ikey + slot * cap * kIdxDim, 0, cap * kIdxDim * 2, stream), "reset key");
            hip_ok(hipMemsetAsync(w.dst.igate + slot * cap * kIdxDim, 0, cap * kIdxDim * 2, stream), "reset gate");
            hip_ok(hipMemsetAsync(w.dst.pooled + slot * (cap / kKpool) * kIdxDim, 0, (cap / kKpool) * kIdxDim * 4, stream), "reset pooled");
        }
    }
    hip_ok(hipStreamSynchronize(stream), "reset");
    if (opt.spec) pending.at(slot) = 0;  // the zeroed state needs no replay
    if (slot < no_mtp.size()) no_mtp[slot] = 0;
}

}  // namespace strix::glm::engine
