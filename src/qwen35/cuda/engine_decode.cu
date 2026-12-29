#include "engine_impl.cuh"

namespace strix::qwen35 {

void CudaEngine::Impl::reset() {
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        if (L[l].attn) continue;
        CK(cudaMemsetAsync(conv[l], 0, static_cast<std::size_t>(gd.conv_channels()) * 3 * 4, s));
        CK(cudaMemsetAsync(delta[l], 0, 2 * static_cast<std::size_t>(gd.value_heads) * gd.key_dim * gd.value_dim * 4, s));
    }
    CK(cudaMemsetAsync(d_parity, 0, 4, s));
    CK(cudaStreamSynchronize(s));
    committed = 0;
    last_rows = 0;
    top_valid = 0;
    e4m3_valid_end = q4_valid_end = 0;
}

void CudaEngine::Impl::upload_step(StepUpload* dst, const StepUpload& in, std::size_t bytes) {
    const auto done = step_uploaded[step_upload_next].get();
    CK(cudaEventSynchronize(done));  // an event with no previous record is already complete
    auto* src = static_cast<unsigned char*>(h_step_uploads.get()) + step_upload_next * sizeof(StepUpload);
    std::memcpy(src, &in, bytes);
    CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s));
    const auto recorded = cudaEventRecord(done, s);
    if (recorded != cudaSuccess) (void)cudaStreamSynchronize(s);
    CK(recorded);
    step_upload_next = (step_upload_next + 1) % step_uploaded.size();
}

// GEMVs that share x: one launch when format and in agree (bitwise equal either way), else separate launches.
void CudaEngine::Impl::multi(const cc::DenseWeight* ws, float* const* ys, int n, const float* xin, std::uint32_t rows) {
    bool ok = true;
    for (int j = 1; j < n; ++j) ok = ok && ws[j].format == ws[0].format && ws[j].in == ws[0].in;
    if (ok && opt.multi_gemv) {
        CK(cc::dense_rows_multi(ws, ys, n, xin, rows, nullptr, s, opt.dense_arithmetic));
    } else {
        for (int j = 0; j < n; ++j) CK(cc::dense_rows(ws[j], xin, ys[j], rows, nullptr, s, opt.dense_arithmetic));
    }
}

// kv_only: only the K/V cache write of these rows (k/v GEMVs, k norm, rope, kv_store: the same kernels and operands as the
// full mixer, dense_rows_multi of {k, v} = the {q, k, v} launch bit for bit); no q path, attention or o_proj. For rows
// whose output nobody reads (MTP catch-up chunks, strix/spec/mtp_chain.hpp MtpKvEngine).
bool CudaEngine::Impl::attn_mixer(const LayerW& w, const Bufs& b, std::uint32_t rows, bool kv_only, const float* post_gain) {
    const std::uint32_t D = c.head_dim;
    const std::uint32_t qgw = c.heads * D * 2;
    if (kv_only) {
        const cc::DenseWeight ws[2] = {w.k, w.v};
        float* const ys[2] = {k, v};
        multi(ws, ys, 2, b.xn, rows);
        const cc::GroupedView kvv{rows, c.kv_heads, D, c.kv_heads * D, D};
        const auto fused = cc::qk_norm_rope_kv_store(ad, nullptr, {}, nullptr, nullptr, {}, k, w.kn, v, c.rotary_dim, cos_t,
                                                     sin_t, c.rms_eps, b.kc, b.vc, b.pos, rows, s, b.rm);
        if (fused != cudaErrorNotSupported) {
            CK(fused);
            return false;
        }
        CK(cc::rmsnorm(k, kvv, w.kn, k, kvv, c.rms_eps, s));
        CK(cc::rope_apply(k, kvv, c.rotary_dim, cos_t, sin_t, b.pos, s, b.rm));
        CK(cc::kv_store(ad, k, v, b.kc, b.vc, b.pos, rows, s, b.rm));
        return false;
    }
    {
        const cc::DenseWeight ws[3] = {w.q, w.k, w.v};
        float* const ys[3] = {qg, k, v};
        multi(ws, ys, 3, b.xn, rows);
    }
    const cc::GroupedView qsrc{rows, c.heads, D, qgw, 2 * D}, qdst{rows, c.heads, D, c.heads * D, D};
    const cc::GroupedView kvv{rows, c.kv_heads, D, c.kv_heads * D, D};
    // q/k norm, rope and the K/V store: one launch when admitted (bitwise the five, qk_norm_rope_kv_store).
    const auto fused = cc::qk_norm_rope_kv_store(ad, qg, qsrc, w.qn, q, qdst, k, w.kn, v, c.rotary_dim, cos_t, sin_t, c.rms_eps,
                                                 b.kc, b.vc, b.pos, rows, s, b.rm);
    if (fused != cudaErrorNotSupported) {
        CK(fused);
    } else {
        CK(cc::rmsnorm(qg, qsrc, w.qn, q, qdst, c.rms_eps, s));
        CK(cc::rmsnorm(k, kvv, w.kn, k, kvv, c.rms_eps, s));
        CK(cc::rope_apply(q, qdst, c.rotary_dim, cos_t, sin_t, b.pos, s, b.rm));
        CK(cc::rope_apply(k, kvv, c.rotary_dim, cos_t, sin_t, b.pos, s, b.rm));
        CK(cc::kv_store(ad, k, v, b.kc, b.vc, b.pos, rows, s, b.rm));
    }
    if (b.sh4) CK(cc::attention_decode_kv(ad, q, qdst, qg + D, qsrc, b.kc, b.vc, b.sh4, b.pos, rows, ao, scratch, s, b.rm));
    else CK(cc::attention_decode_kv(ad, q, qdst, qg + D, qsrc, b.kc, b.vc, b.sh8, b.pos, rows, ao, scratch, s, b.rm));
    return project_norm(w.o, attn_output_activation, b.trunk_projection, ao, b.x, rows, b.x, post_gain, b.xn);
}

bool CudaEngine::Impl::mlp(const LayerW& w, const Bufs& b, std::uint32_t rows, bool normed, const float* next_gain) {
    const cc::GroupedView hv{rows, 1, c.hidden, c.hidden, c.hidden};
    if (!normed) CK(cc::rmsnorm(b.x, hv, w.post_norm, b.xn, hv, c.rms_eps, s));
    CK(cc::dense_gate_up_silu_rows(w.ffn_gate, w.ffn_up, b.xn, hid, rows, s, opt.dense_arithmetic));
    return project_norm(w.ffn_down, ffn_down_activation, b.trunk_projection, hid, b.x, rows, b.x, next_gain, b.xn);
}

template<bool Capture>
void CudaEngine::Impl::trunk(std::uint32_t rows, LogitRows want) {
    const std::uint32_t H = c.hidden;
    const cc::GroupedView hv{rows, 1, H, H, H};
    CK(cc::embedding_rows(embd, d_ids.data(), x, rows, s));
    std::uint32_t gi = 0;
    // Norm tails (project_norm): the residual projection that ends a mixer carries post_norm, the one that ends an MLP
    // carries the next layer's attn_norm; each standalone rmsnorm runs only where its projection could not carry it.
    bool normed = false;  // xn already holds attn_norm(x) of layer l
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        const LayerW& w = L[l];
        if (!normed) CK(cc::rmsnorm(x, hv, w.attn_norm, xn, hv, c.rms_eps, s));
        bool post = false;
        if (!w.attn) {
            {
                const cc::DenseWeight ws[4] = {w.qkv, w.gate, w.beta, w.alpha};
                float* const ys[4] = {raw[l], z, br[l], ar[l]};
                multi(ws, ys, 4, xn, rows);
            }
            const auto& cl = commit_layers[gi++];
            CK(cc::gdn_row_span(gd, cl.layer, cl.state, cl.win, z, gout, rows, c.rms_eps, d_parity, s, tree_mode ? d_tree.data() : nullptr));
            post = project_norm(w.out, recur_output_activation, true, gout, x, rows, x, w.post_norm, xn);
        } else {
            Bufs ab{x, xn, d_pos, kc[l], vc[l], {}, decode8_on() ? &pf.sh[l] : nullptr, true};
            if (q4_on()) ab.sh4 = &q4[l];
            if (tree_mode) ab.rm = cc::RowMap{d_tree.data() + 1, nullptr, 0, d_tree.data() + si::kTreeSelfOffset};
            post = attn_mixer(w, ab, rows, false, w.post_norm);
        }
        normed = mlp(w, Bufs{x, xn, d_pos, nullptr, nullptr, {}, nullptr, true}, rows, post,
                     l + 1 < c.layers ? L[l + 1].attn_norm : nullptr);
        if constexpr (Capture) {
            if (l == static_cast<std::uint32_t>(opt.capture_layer_index)) copy_capture(capture.window, x, rows, s);
        }
    }
    output_norm(x, hv, xn, hv, s);
    if (want == LogitRows::all) {
        CK(cc::dense_rows(head, xn, logits, rows, nullptr, s, opt.dense_arithmetic));
        CK(cc::argmax_rows(logits, c.vocab, rows, d_top, d_argws, s));
    } else if (want == LogitRows::last) {
        CK(cc::dense_rows(head, xn + static_cast<std::size_t>(rows - 1) * H, logits, 1, nullptr, s, opt.dense_arithmetic));
        CK(cc::argmax_rows(logits, c.vocab, 1, d_top, d_argws, s));
    }
}

// Input prologue of every main-session window entry (forward, forward_fed), after its argument checks and before its input
// kernel and run_rows; outside graph capture (the catch-up launches are not part of a trunk graph). decode_attn8: the e4m3
// shadow must mirror the committed prefix before the window reads it (prefill() advances committed without it), and the
// shadow is allocated on first use. run_rows refuses a window whose entry skipped this.
void CudaEngine::Impl::window_prologue(std::uint32_t rows) {
    core::require_capacity(committed, rows, opt.max_positions);
    if (shadow_on()) decode8_catch_up();
}

RowsOut CudaEngine::Impl::forward(const std::uint32_t* tokens, std::uint32_t rows, LogitRows want, const strix::spec::TreeWindow* tree) {
    if (rows == 0 || rows > cc::kMaxShortRows) throw std::runtime_error("forward_rows: rows must be 1..32");
    if (tree && tree->rows != rows) throw std::runtime_error("forward_tree: descriptor rows != rows");
    if (tree && !supports_tree_kv()) throw std::runtime_error("forward_tree: selected KV reader cannot read indexed leaf keys");
    core::validate_token_ids(tokens, rows, c.vocab);
    window_prologue(rows);
    StepUpload in{};
    in.step = linear_inputs(tokens, rows, committed);
    if (tree) {
        in.tree = {};
        in.tree.leaf = tree->leaf;
        std::uint32_t parent = exec::kStepNoParent, ancestors = 0;
        for (std::uint32_t i = 0; i < rows; ++i) {
            auto& row = in.step.row[i];
            const auto bit = 1U << i;
            row.position = committed + tree->pos[i];
            row.parent = parent;
            row.ancestors = ancestors | bit;
            in.tree.self_kv[i] = committed + tree->index[i];
            if ((tree->leaf & bit) == 0) {
                parent = i;
                ancestors = row.ancestors;
            }
        }
        upload_step(d_step, in, offsetof(StepUpload, tree) + sizeof(in.tree));
        CK(si::enqueue(&d_step->step, si::Tree{{d_pos, d_ids.data(), d_ids.size()}, &d_step->tree, d_tree.data(), d_tree.size()},
                       in.step.h.rows, s));
    } else {
        upload_step(d_step, in);
        CK(si::enqueue(&d_step->step, si::Linear{{d_pos, d_ids.data(), d_ids.size()}}, in.step.h.rows, s));
    }
    tree_mode = tree != nullptr;
    last_tree = tree_mode;
    return run_rows(rows, want);
}

// One-step-ahead greedy feed: the one-row linear window of forward(&id, 1, want) with id = d_top[src_row] gathered on the
// device. The FedRows scatter writes the Linear view's bytes (ids, position and zero padding) with row 0's id taken from
// the feed, so the trunk graph (same key) reads the same inputs as the host-fed window. Stream order: the previous
// window's argmax (and its queued top copy) precede this scatter; this window's argmax overwrites d_top after it.
RowsOut CudaEngine::Impl::forward_top_fed(std::uint32_t src_row, LogitRows want) {
    if (src_row >= top_valid) throw std::runtime_error("forward_top_fed: the last window left no argmax at src_row");
    window_prologue(1);
    StepUpload in{};
    in.step = linear_inputs(nullptr, 1, committed);
    in.feed_indices[0] = src_row;
    upload_step(d_step, in, offsetof(StepUpload, feed_indices) + sizeof(in.feed_indices[0]));
    CK(si::enqueue(&d_step->step, si::FedRows{{d_pos, d_ids.data(), d_ids.size()}, {d_top, d_step->feed_indices}},
                   in.step.h.rows, s));
    tree_mode = false;
    last_tree = false;
    return run_rows(1, want);
}

void CudaEngine::Impl::read_top_async(const RowsOut& o, std::uint32_t rows, std::uint32_t stage) {
    if (!o.top || rows == 0 || rows > RM || stage >= CudaEngine::kTopStages) throw std::runtime_error("read_top_async: bad rows / stage");
    CK(cudaMemcpyAsync(h_top + std::size_t{stage} * RM, o.top, std::size_t{rows} * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaEventRecord(top_ev[stage].get(), s));
}

void CudaEngine::Impl::read_top_wait(std::uint32_t stage, std::uint32_t rows, std::uint32_t* host) {
    if (rows == 0 || rows > RM || stage >= CudaEngine::kTopStages) throw std::runtime_error("read_top_wait: bad rows / stage");
    CK(cudaEventSynchronize(top_ev[stage].get()));
    std::copy(h_top + std::size_t{stage} * RM, h_top + std::size_t{stage} * RM + rows, host);
}

#ifdef STRIX_QWEN27_STEP_PROGRAM
void CudaEngine::Impl::prepare_step_program() {
    if (capture.window) throw std::invalid_argument("step program does not support layer capture");
    if (step_program) return;
    if (!graphs_on || !opt.multi_gemv || opt.pdl || shadow_on() || opt.dense_activation || opt.qual_null_order ||
        opt.dense_arithmetic != cc::DenseArith::mma3 || opt.turbo_weights != TurboWeights::off)
        throw std::invalid_argument("--step-program requires graphs, grouped MMA3, BF16 KV, and PDL off");

    namespace cp = cuda_program;
    namespace leaf = cp::leaf;
    const auto matrix = [](const cc::DenseWeight& w) {
        const auto format = w.format == cc::WeightFormat::q8_0 ? leaf::Format::q8 :
            w.format == cc::WeightFormat::bf16 ? leaf::Format::bf16 : leaf::Format::unsupported;
        if (format == leaf::Format::unsupported)
            throw std::invalid_argument("--step-program requires Q8_0 or BF16 matrices");
        return leaf::Matrix{w.data, w.in, w.out, format};
    };
    const auto check_group = [](auto const& group, std::uint32_t layer) {
        if (!std::ranges::all_of(group, [&](const leaf::Matrix& w) {
                return w.format == group.front().format && w.in == group.front().in;
            })) throw std::invalid_argument("--step-program requires a uniform projection group at layer " +
                                            std::to_string(layer));
    };

    const cp::DecodeStorage storage{
        c.hidden, c.vocab, c.rotary_dim, c.rms_eps, {ad.heads, ad.kv_heads, ad.head_dim, ad.max_positions, ad.scale},
        matrix(embd), matrix(head), out_norm, d_ids.data(), d_pos, cos_t, sin_t,
        x, xn, qg, q, k, v, ao, scratch, hid, logits, d_top, d_argws
    };
    std::vector<cp::Visit> visits;
    visits.reserve(L.size());
    std::size_t gi = 0;
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        const auto& w = L[l];
        cp::Visit visit{w.attn_norm, w.post_norm, cp::AttentionVisit{},
                        matrix(w.ffn_gate), matrix(w.ffn_up), matrix(w.ffn_down)};
        if (w.attn) {
            const std::array weights{matrix(w.q), matrix(w.k), matrix(w.v)};
            check_group(weights, l);
            visit.mixer = cp::AttentionVisit{weights, w.qn, w.kn, kc[l], vc[l], matrix(w.o)};
        } else {
            const auto& cl = commit_layers[gi++];
            const std::array weights{matrix(w.qkv), matrix(w.gate), matrix(w.beta), matrix(w.alpha)};
            check_group(weights, l);
            const leaf::Gdn window{
                gd.key_heads, gd.key_dim, gd.value_heads, gd.value_dim, gd.conv_kernel,
                cl.layer.conv_w, cl.layer.ssm_a, cl.layer.dt_bias, cl.layer.norm_gain,
                cl.state.conv, cl.state.delta_base, cl.win.raw, cl.win.qkv_c, cl.win.a_raw, cl.win.b_raw,
                z, gout, d_parity, c.rms_eps
            };
            visit.mixer = cp::GdnVisit{weights, {raw[l], z, br[l], ar[l]}, window, matrix(w.out)};
        }
        visits.push_back(visit);
    }
    const leaf::Bindings bind(leaf::native_thunks());
    const exec::ProgramKey key{.phase = exec::Phase::decode, .rows = 1};
    auto compiled = std::unique_ptr<StepProgram>(
        new StepProgram{cp::lower(storage, visits, bind, true).compile(key, exec::CudaReadback::resident)});
    compiled->executor.prepare_resident(compiled->recipe.program, compiled->recipe.binding);
    step_program = std::move(compiled);
}

RowsOut CudaEngine::Impl::forward_step_program(std::uint32_t token) {
    if (!step_program || !graphs_on) throw std::logic_error("step program has not been prepared for graph replay");
    core::validate_token_ids(&token, 1, c.vocab);
    window_prologue(1);
    auto& [recipe, executor, receipt_emitted] = *step_program;
    const auto& program = recipe.program;
    executor.submit_resident(program, recipe.binding, s, [&] {
        StepUpload in{};
        in.step = linear_inputs(&token, 1, committed);
        upload_step(d_step, in);
        CK(si::enqueue(&d_step->step, si::Linear{{d_pos, d_ids.data(), d_ids.size()}}, in.step.h.rows, s));
    });
    const auto stats = executor.graph_stats(program.key);
    last_nodes = stats.nodes;
    last_rows = 1;
    top_valid = 1;
    tree_mode = last_tree = false;
    if (!receipt_emitted) {
        std::fprintf(stderr, "qwen27 step graph route=program captures=%llu nodes=%zu launches=%zu\n",
                     static_cast<unsigned long long>(stats.captures), stats.nodes, program.launches.size());
        receipt_emitted = true;
    }
    return {.logits = logits, .top = d_top, .hidden_post = xn, .hidden_pre = x};
}
#endif

// The window after its inputs are on the device (d_pos, d_ids): replay (or capture) the trunk graph of (rows, want).
RowsOut CudaEngine::Impl::run_rows(std::uint32_t rows, LogitRows want) {
    if (shadow_on() && decode_valid_end() != committed) throw std::logic_error("forward_rows: decode shadow behind the committed prefix (window_prologue not run)");
    const std::uint32_t key = rows * 4 + static_cast<std::uint32_t>(want) + (tree_mode ? 1u << 16 : 0u);  // tree graphs keyed apart
    if (capture.window) captured = capture.window;
    const auto enqueue = [&] {
        if (capture.window) trunk<true>(rows, want);
        else trunk<false>(rows, want);
    };
    const bool replay = graphs_on &&
        graphs.try_launch(key, s, enqueue);
    if (!replay) enqueue();
    last_nodes = replay ? graphs.nodes([&](auto candidate) { return candidate == key; }) : 0U;
    last_rows = rows;
    top_valid = want == LogitRows::all ? rows : want == LogitRows::last ? 1U : 0U;
    RowsOut o;
    o.logits = want == LogitRows::none ? nullptr : logits;
    o.top = want == LogitRows::none ? nullptr : d_top;
    o.hidden_post = xn;
    o.hidden_pre = x;
    return o;
}

void CudaEngine::Impl::commit_rows(std::uint32_t kk) {
    if (kk > last_rows) throw std::runtime_error("commit: k exceeds the last window");
    if (last_tree && kk > 0) throw std::runtime_error("commit: the last window was a token tree (use commit_path)");
    if (kk > 0) {
        CK(cc::gdn_commit(gd, commit_layers.data(), static_cast<std::uint32_t>(commit_layers.size()), last_rows, kk, d_parity, s));
    }
    // The window's rows were quantised into the decode shadow right after kv_store (attn_mixer), so the committed
    // prefix stays mirrored when the shadow was current at the window start (window_prologue catches up first).
    if (shadow_on() && decode_valid_end() == committed) decode_valid_end() += kk;
    committed += kk;
    last_rows = 0;
}

// Token tree (strix/spec/tree_window.hpp): accept the root path described by pc of the last forward_tree window. GDN: replay
// the path rows (or keep the window state when the path is every chain row), conv taps over the path; attention: a final
// leaf's K/V moves from its index to its position (chain rows are already at their positions; rejected leaves stay past
// the committed length, never read).
void CudaEngine::Impl::commit_path(const strix::spec::PathCommit& pc) {
    if (!last_tree) throw std::runtime_error("commit_path: the last window was not a token tree");
    if (pc.end == 0 || pc.end > last_rows || pc.accepted == 0 || pc.accepted > pc.end)
        throw std::runtime_error("commit_path: path outside the last window");
    if (kv_layer_n > cc::kMaxKvMoveLayers) throw std::runtime_error("commit_path: more attention layers than the K/V move table");
    CK(cc::gdn_commit_path(gd, commit_layers.data(), static_cast<std::uint32_t>(commit_layers.size()), last_rows, pc.end, pc.skip,
                           pc.replay, d_parity, s));
    if (pc.move) {
        const auto to = committed + pc.to;
        CK(cc::kv_move_row(ad, kv_layers, kv_layer_n, committed + pc.from, to, s));
        if (decode8_on())
            for (std::uint32_t l = 0; l < c.layers; ++l)
                if (L[l].attn) CK(cc::kv_shadow_e4m3(ad, kc[l], vc[l], pf.sh[l], to, 1, s));
    }
    if (decode8_on() && e4m3_valid_end == committed) e4m3_valid_end += pc.accepted;
    committed += pc.accepted;
    last_rows = 0;
    last_tree = false;
}

void CudaEngine::Impl::configure_slots(std::uint32_t n, bool mtp) {
    if (opt.dense_activation || opt.decode_attn8 || opt.decode_nvfp4 || opt.decode_int4 || opt.qual_null_order)
        throw std::invalid_argument("configure_slots: narrow activations, FP8 decode and the qualification null require a single session");
    if (n == 0) throw std::runtime_error("configure_slots: n must be >= 1");
    if (ss.n != 0) throw std::runtime_error("configure_slots: already configured");
    const auto mark = allocations.size();
    try {
    ss.n = n;
    ss.kv_stride = static_cast<std::size_t>(c.kv_heads) * opt.max_positions * c.head_dim;
    if (mtp && mtp_ok) {
        ss.mtp_k = alloc<__nv_bfloat16>(core::checked_product({ss.kv_stride, n}), true);
        ss.mtp_v = alloc<__nv_bfloat16>(core::checked_product({ss.kv_stride, n}), true);
    }
    std::uint32_t recurrent_layers = 0;
    for (std::uint32_t l = 0; l < c.layers; ++l) recurrent_layers += L[l].attn ? 0U : 1U;
    const session::RecurrentStateShape shape{recurrent_layers,
        static_cast<std::uint64_t>(gd.value_heads) * gd.key_dim * gd.value_dim,
        gd.conv_channels(), gd.conv_kernel, gd.value_heads};
    const session::RecurrentStateFormat format{.matrix_copies = 2U,
        .conv_history = session::ConvHistory::kernel_minus_one};
    const session::RecurrentSlotLayout layout(shape, format, n, session::SlotPlacement::layer_major);
    constexpr auto conv = session::RecurrentPiece::conv;
    constexpr auto matrix = session::RecurrentPiece::matrix;
    ss.conv_stride = layout.slot_stride_elems(conv);
    ss.delta_stride = layout.slot_stride_elems(matrix);
    if (recurrent_layers != 0U && ss.conv_stride != static_cast<std::size_t>(gd.conv_channels()) * 3U)
        throw std::runtime_error("configure_slots: the GDN slot kernels hold 3 conv taps");
    float* conv_base = recurrent_layers != 0U ? alloc<float>(layout.bytes(conv) / sizeof(float), true) : nullptr;
    float* delta_base = recurrent_layers != 0U ? alloc<float>(layout.bytes(matrix) / sizeof(float), true) : nullptr;
    std::uint32_t recurrent_layer = 0;
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        if (L[l].attn) {
            ss.kc.push_back(alloc<__nv_bfloat16>(core::checked_product({ss.kv_stride, n}), true));
            ss.vc.push_back(alloc<__nv_bfloat16>(core::checked_product({ss.kv_stride, n}), true));
            ss.conv.push_back(nullptr);
            ss.delta.push_back(nullptr);
        } else {
            ss.kc.push_back(nullptr);
            ss.vc.push_back(nullptr);
            ss.conv.push_back(layout.element(conv_base, conv, 0U, recurrent_layer));
            ss.delta.push_back(layout.element(delta_base, matrix, 0U, recurrent_layer));
            ++recurrent_layer;
        }
    }
    std::uint32_t gi = 0;
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        if (L[l].attn) continue;
        auto cl = commit_layers[gi++];
        cl.state = {ss.conv[l], ss.delta[l]};
        ss.cl.push_back(cl);
    }
    ss.parity = alloc<std::uint32_t>(n, true);
    const auto row_capacity = static_cast<std::uint32_t>(d_ids.size());
    ss.accept = alloc<std::uint32_t>(row_capacity, true);
    CK(cudaMallocHost(ss.h_accept_owner.put(), core::checked_product({std::size_t{row_capacity}, sizeof(std::uint32_t)})));
    ss.h_accept = static_cast<std::uint32_t*>(ss.h_accept_owner.get());
    CK(cudaEventCreateWithFlags(ss.accept_ev.put(), cudaEventDisableTiming));
    ss.dev.ids = d_ids.data();
    ss.dev.pos = alloc<std::uint32_t>(row_capacity);
    ss.dev.slot = alloc<std::uint32_t>(row_capacity);
    ss.dev.g_row0 = alloc<std::uint32_t>(row_capacity, true);
    ss.dev.g_rows = alloc<std::uint32_t>(row_capacity, true);
    ss.dev.g_slot = alloc<std::uint32_t>(row_capacity, true);
    ss.book.configure(n, opt.max_positions, row_capacity);
    CK(cudaDeviceSynchronize());
    } catch (...) {
        (void)cudaStreamSynchronize(s);
        ss = SlotState{};
        allocations.resize(mark);
        throw;
    }
}

void CudaEngine::Impl::copy_slot(std::uint32_t dst, std::uint32_t src) {
    check_slot(dst);
    check_slot(src);
    if (dst == src) return;
    const std::size_t pitch = static_cast<std::size_t>(opt.max_positions) * c.head_dim * sizeof(__nv_bfloat16);
    const std::size_t width = static_cast<std::size_t>(ss.book.committed(src)) * c.head_dim * sizeof(__nv_bfloat16);
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        if (L[l].attn) {
            if (width) {
                CK(cudaMemcpy2DAsync(ss.kc[l] + dst * ss.kv_stride, pitch, ss.kc[l] + src * ss.kv_stride, pitch, width, c.kv_heads,
                                     cudaMemcpyDeviceToDevice, s));
                CK(cudaMemcpy2DAsync(ss.vc[l] + dst * ss.kv_stride, pitch, ss.vc[l] + src * ss.kv_stride, pitch, width, c.kv_heads,
                                     cudaMemcpyDeviceToDevice, s));
            }
        } else {
            CK(cudaMemcpyAsync(ss.conv[l] + dst * ss.conv_stride, ss.conv[l] + src * ss.conv_stride, ss.conv_stride * 4,
                               cudaMemcpyDeviceToDevice, s));
            CK(cudaMemcpyAsync(ss.delta[l] + dst * ss.delta_stride, ss.delta[l] + src * ss.delta_stride, ss.delta_stride * 4,
                               cudaMemcpyDeviceToDevice, s));
        }
    }
    CK(cudaMemcpyAsync(ss.parity + dst, ss.parity + src, 4, cudaMemcpyDeviceToDevice, s));
    CK(cudaStreamSynchronize(s));
    ss.book.set_committed(dst, ss.book.committed(src));
}

template<bool Capture>
void CudaEngine::Impl::trunk_slots(std::uint32_t rows, std::uint32_t groups, LogitRows want, bool auto_commit,
                                   std::uint32_t score_row0) {
    const std::uint32_t H = c.hidden;
    const cc::GroupedView hv{rows, 1, H, H, H};
    const cc::RowMap rm{ss.dev.pos, ss.dev.slot, ss.kv_stride};
    const cc::GdnSlotTable tab = slot_table();
    CK(cc::embedding_rows(embd, d_ids.data(), x, rows, s));
    std::uint32_t gi = 0;
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        const LayerW& w = L[l];
        CK(cc::rmsnorm(x, hv, w.attn_norm, xn, hv, c.rms_eps, s));
        if (!w.attn) {
            {
                const cc::DenseWeight ws[4] = {w.qkv, w.gate, w.beta, w.alpha};
                float* const ys[4] = {raw[l], z, br[l], ar[l]};
                multi(ws, ys, 4, xn, rows);
            }
            const auto& cl = ss.cl[gi++];
            CK(cc::gdn_row_span_slots(gd, cl.layer, cl.state, cl.win, z, gout, groups, tab, c.rms_eps, s));
            CK(cc::dense_rows(w.out, gout, x, rows, x, s, opt.dense_arithmetic));
        } else {
            attn_mixer(w, Bufs{x, xn, nullptr, ss.kc[l], ss.vc[l], rm}, rows);
        }
        mlp(w, Bufs{x, xn, nullptr, nullptr, nullptr}, rows);
        if constexpr (Capture) {
            if (l == static_cast<std::uint32_t>(opt.capture_layer_index)) copy_capture(capture.window, x, rows, s);
        }
    }
    CK(cc::rmsnorm(x, hv, out_norm, xn, hv, c.rms_eps, s));
    if (want != LogitRows::none && score_row0 < rows) {
        const std::uint32_t score_rows = rows - score_row0;
        const float* const score_xn = xn + static_cast<std::size_t>(score_row0) * H;
        float* const score_logits = logits + static_cast<std::size_t>(score_row0) * c.vocab;
        std::uint32_t* const score_top = d_top + score_row0;
        CK(cc::dense_rows(head, score_xn, score_logits, score_rows, nullptr, s, opt.dense_arithmetic));
        CK(cc::argmax_rows(score_logits, c.vocab, score_rows, score_top, d_argws, s));
    }
    if (auto_commit) CK(cc::gdn_commit_slots(gd, ss.cl.data(), static_cast<std::uint32_t>(ss.cl.size()), groups, tab, nullptr, false, s));
}

RowsOut CudaEngine::Impl::forward_slots(const SlotRows* g, std::uint32_t n, const std::uint32_t* tokens, LogitRows want,
                      bool auto_commit, std::uint32_t eager_groups, std::uint32_t score_row0) {
    if (ss.n == 0) throw std::runtime_error("forward_slots: configure_slots first");
    if (n == 0 || n > ss.book.max_rows()) throw std::runtime_error("forward_slots: group capacity exceeded");
    if (eager_groups > n || (auto_commit && eager_groups != 0U))
        throw std::invalid_argument("forward_slots: invalid eager groups");
    StepUpload in{};
    in.groups = {};
    std::vector<strix::session::SlotRows> want_groups(n);
    for (std::uint32_t i = 0; i < n; ++i) want_groups[i] = {g[i].slot, g[i].rows};
    const auto& plan = ss.book.plan(want_groups.data(), n);  // validates slot range, unique groups and row/position capacity
    std::uint32_t rows = 0;
    for (std::uint32_t i = 0; i < n; ++i) {
        core::validate_token_ids(tokens ? tokens + rows : nullptr, plan[i].rows, c.vocab);
        in.groups.row0[i] = plan[i].row0;
        in.groups.rows[i] = plan[i].rows;
        in.groups.slot[i] = plan[i].slot;
        std::uint32_t ancestors = 0;
        for (std::uint32_t r = 0; r < plan[i].rows; ++r, ++rows) {
            ancestors |= exec::step_mask_bit(rows);
            in.step.row[rows] = {tokens[rows], plan[i].pos0 + r, plan[i].slot,
                                 r == 0 ? exec::kStepNoParent : rows - 1, ancestors, exec::step_valid, 0U, 0U};
        }
    }
    if (score_row0 > rows) throw std::invalid_argument("forward_slots: score_row0 exceeds batch rows");
    const LogitRows effective_want = (want != LogitRows::none && score_row0 < rows) ? want : LogitRows::none;
    const std::uint32_t effective_score_row0 = effective_want == LogitRows::none ? 0U : score_row0;
    set_step_width(in.step, rows);
    top_valid = 0;  // slot windows reuse d_top under their own row order: no main-session feed across them
    upload_step(d_step, in, offsetof(StepUpload, groups) + sizeof(in.groups));
    CK(si::enqueue(&d_step->step, si::Slots{&d_step->groups, ss.dev.ids, ss.dev.pos, ss.dev.slot,
                                            ss.dev.g_row0, ss.dev.g_rows, ss.dev.g_slot, ss.book.max_rows()},
                  in.step.h.rows, s));
    constexpr auto row_bits = std::bit_width(RM);
    static_assert(3U * row_bits + 3U <= 64U);
    const std::uint64_t key = static_cast<std::uint64_t>(rows) |
        (static_cast<std::uint64_t>(n) << row_bits) |
        (static_cast<std::uint64_t>(effective_score_row0) << (2U * row_bits)) |
        (static_cast<std::uint64_t>(effective_want) << (3U * row_bits)) |
        (static_cast<std::uint64_t>(auto_commit) << (3U * row_bits + 2U));
    if (capture.window) captured = capture.window;
    const auto enqueue = [&] {
        if (capture.window) trunk_slots<true>(rows, n, effective_want, auto_commit, effective_score_row0);
        else trunk_slots<false>(rows, n, effective_want, auto_commit, effective_score_row0);
    };
    const bool replay = graphs_on && ss.graphs.try_launch(key, s, [&] {
        // The slot graph's existing organization uses the same no-read-ahead binding.
        const cc::Nvfp4ReadaheadScope no_readahead(0);
        enqueue();
    });
    if (!replay) enqueue();
    last_nodes = replay ? ss.graphs.nodes([&](auto candidate) { return candidate == key; }) : 0U;
    if (eager_groups != 0U) {
        std::array<std::uint32_t, RM> keep{};
        for (std::uint32_t i = 0; i < eager_groups; ++i) keep[i] = plan[i].rows;
        // Stream-ordered async commit via pinned staging + event: avoids a redundant stream sync
        // right before the caller's read_top / read_logits on the same stream.
        enqueue_commit_slot_state(std::span(keep).first(n), false);
    }
    ss.eager_groups = eager_groups;
    ss.book.finish_eager(auto_commit ? n : eager_groups);
    RowsOut o;
    o.logits = effective_want == LogitRows::none ? nullptr : logits;
    o.top = effective_want == LogitRows::none ? nullptr : d_top;
    o.hidden_post = xn;
    o.hidden_pre = x;
    return o;
}

void CudaEngine::Impl::enqueue_commit_slot_state(std::span<const std::uint32_t> keep, bool partial) {
    const auto groups = static_cast<std::uint32_t>(keep.size());
    CK(cudaEventSynchronize(ss.accept_ev.get()));
    std::memcpy(ss.h_accept, keep.data(), keep.size_bytes());
    CK(cudaMemcpyAsync(ss.accept, ss.h_accept, keep.size_bytes(), cudaMemcpyHostToDevice, s));
    const auto recorded = cudaEventRecord(ss.accept_ev.get(), s);
    if (recorded != cudaSuccess) (void)cudaStreamSynchronize(s);
    CK(recorded);
    CK(cc::gdn_commit_slots(gd, ss.cl.data(), static_cast<std::uint32_t>(ss.cl.size()), groups, slot_table(), ss.accept,
                            partial, s));
}

void CudaEngine::Impl::commit_slot_state(std::span<const std::uint32_t> keep, bool partial) {
    enqueue_commit_slot_state(keep, partial);
    CK(cudaStreamSynchronize(s));
}

void CudaEngine::Impl::commit_slots(const std::uint32_t* accept) {
    ss.book.check_accept(accept);
    const auto& last = ss.book.pending();
    bool partial = false, any = false;
    std::array<std::uint32_t, RM> keep{};
    for (std::size_t i = 0; i < last.size(); ++i) {
        partial = partial || (accept[i] > 0 && accept[i] < last[i].rows);
        any = any || accept[i] != 0U;
        keep[ss.eager_groups + i] = accept[i];
    }
    if (any) commit_slot_state(std::span(keep).first(ss.eager_groups + last.size()), partial);
    ss.book.commit(accept);
    ss.eager_groups = 0;
}

void CudaEngine::Impl::decode8_catch_up() {
    if (q4_on()) q4_init();
    else pf_shadow_init();
    auto& valid_end = decode_valid_end();
    if (valid_end >= committed) return;
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        if (!L[l].attn) continue;
        if (q4_on()) CK(cc::kv_shadow_nvfp4(ad, kc[l], vc[l], q4[l], valid_end, committed - valid_end, s));
        else CK(cc::kv_shadow_e4m3(ad, kc[l], vc[l], pf.sh[l], valid_end, committed - valid_end, s));
    }
    valid_end = committed;
}

const Config& CudaEngine::config() const { return p_->c; }
const EngineOptions& CudaEngine::options() const { return p_->opt; }
std::string CudaEngine::identity() const {
    return engine_identity(p_->opt);
}
std::uint32_t CudaEngine::nvfp4_tensors() const {
    std::uint32_t n = 0;
    for (const auto& [k, t] : p_->W.spec) n += t.fp4 ? 1u : 0u;
    return n;
}
bool CudaEngine::has_mtp() const { return p_->mtp_ok; }
cudaStream_t CudaEngine::stream() const { return p_->s; }
std::uint32_t CudaEngine::committed() const { return p_->committed; }
std::uint64_t CudaEngine::weight_bytes() const { return p_->W.trunk_bytes; }
std::uint64_t CudaEngine::state_bytes_per_pass() const {
    return static_cast<std::uint64_t>(p_->commit_layers.size()) * p_->gd.value_heads * p_->gd.key_dim * p_->gd.value_dim * 4 * 2;
}
void CudaEngine::reset() { p_->reset(); }
RowsOut CudaEngine::forward_rows(const std::uint32_t* tokens, std::uint32_t rows, LogitRows want) {
    return p_->forward(tokens, rows, want);
}
RowsOut CudaEngine::forward_top_fed(std::uint32_t src_row, LogitRows want) { return p_->forward_top_fed(src_row, want); }
void CudaEngine::read_top_async(const RowsOut& o, std::uint32_t rows, std::uint32_t stage) { p_->read_top_async(o, rows, stage); }
void CudaEngine::read_top_wait(std::uint32_t stage, std::uint32_t rows, std::uint32_t* host) { p_->read_top_wait(stage, rows, host); }
void CudaEngine::prepare_step_program() {
#ifdef STRIX_QWEN27_STEP_PROGRAM
    p_->prepare_step_program();
#else
    throw std::runtime_error("--step-program requires STRIX_EXEC_CUDA=ON");
#endif
}
RowsOut CudaEngine::forward_step_program(std::uint32_t token) {
#ifdef STRIX_QWEN27_STEP_PROGRAM
    return p_->forward_step_program(token);
#else
    (void)token;
    throw std::runtime_error("--step-program requires STRIX_EXEC_CUDA=ON");
#endif
}
void CudaEngine::commit(std::uint32_t k) { p_->commit_rows(k); }
bool CudaEngine::supports_tree_kv() const { return p_->supports_tree_kv(); }
RowsOut CudaEngine::forward_tree(const std::uint32_t* tokens, const strix::spec::TreeWindow& tree, LogitRows want) {
    return p_->forward(tokens, tree.rows, want, &tree);
}
void CudaEngine::commit_path(const strix::spec::PathCommit& pc) { p_->commit_path(pc); }
void CudaEngine::set_runner_ups(bool on) { p_->ru_on = on; }
void CudaEngine::read_logits(const RowsOut& o, std::uint32_t row, float* host) const {
    CK(cudaMemcpyAsync(host, o.logits + static_cast<std::size_t>(row) * p_->c.vocab, static_cast<std::size_t>(p_->c.vocab) * 4,
                       cudaMemcpyDeviceToHost, p_->s));
    CK(cudaStreamSynchronize(p_->s));
}
void CudaEngine::read_top(const RowsOut& o, std::uint32_t rows, std::uint32_t* host, std::uint32_t row0) const {
    CK(cudaMemcpyAsync(host, o.top + row0, static_cast<std::size_t>(rows) * sizeof(std::uint32_t),
                       cudaMemcpyDeviceToHost, p_->s));
    CK(cudaStreamSynchronize(p_->s));
}
const float* CudaEngine::captured_hidden() const { return p_->captured; }

void CudaEngine::read_hidden(const float* dev, std::uint32_t rows, float* host) const {
    CK(cudaMemcpyAsync(host, dev, static_cast<std::size_t>(rows) * p_->c.hidden * 4, cudaMemcpyDeviceToHost, p_->s));
    CK(cudaStreamSynchronize(p_->s));
}
void CudaEngine::configure_slots(std::uint32_t n, bool mtp) { p_->configure_slots(n, mtp); }
void CudaEngine::select_mtp_slot(std::uint32_t slot) { p_->select_mtp_slot(slot); }
std::uint32_t CudaEngine::slot_count() const { return p_->ss.n; }
std::uint32_t CudaEngine::slot_committed(std::uint32_t slot) const {
    p_->check_slot(slot);
    return p_->ss.book.committed(slot);
}
void CudaEngine::reset_slot(std::uint32_t slot) { p_->reset_slot(slot); }
void CudaEngine::copy_slot(std::uint32_t dst, std::uint32_t src) { p_->copy_slot(dst, src); }
RowsOut CudaEngine::forward_slots(const SlotRows* groups, std::uint32_t n, const std::uint32_t* tokens, LogitRows want,
                                bool auto_commit, std::uint32_t eager_groups, std::uint32_t score_row0) {
    return p_->forward_slots(groups, n, tokens, want, auto_commit, eager_groups, score_row0);
}
void CudaEngine::commit_slots(const std::uint32_t* accept) { p_->commit_slots(accept); }
void CudaEngine::sync() const { CK(cudaStreamSynchronize(p_->s)); }
void CudaEngine::set_graphs(bool on) { p_->graphs_on = on; }
std::uint64_t CudaEngine::launches_last_forward() const { return p_->last_nodes; }

}  // namespace strix::qwen35
