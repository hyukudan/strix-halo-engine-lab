#include "engine_impl.cuh"

namespace strix::qwen35 {

void CudaEngine::Impl::pf_shadow_init() {
    if (!pf.sh.empty()) return;
    const std::size_t bytes = cc::kv_shadow_e4m3_bytes(ad), p8 = cc::attn8_capacity(ad), kvd = static_cast<std::size_t>(c.kv_heads) * p8 * c.head_dim;
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        cc::KvShadowE4m3 s8;
        if (L[l].attn) {
            auto* base = alloc<std::uint8_t>(bytes, true);
            s8.k8 = base;
            s8.v8t = base + kvd;
            s8.ks = reinterpret_cast<float*>(base + 2 * kvd);
            s8.vs = s8.ks + static_cast<std::size_t>(c.kv_heads) * p8;
        }
        pf.sh.push_back(s8);
    }
}

[[nodiscard]] const char* CudaEngine::Impl::big_fallback() const {
    if (!opt.prefill_big) return "disabled";
    if (opt.dense_arithmetic == cc::DenseArith::fp32) return "fp32 policy";
    if (opt.prefill_chunk == 0 || opt.prefill_chunk % 128 != 0 || opt.prefill_chunk > 8192) return "chunk shape";
    for (const LayerW& w : L) {
        const cc::DenseWeight all[] = {w.qkv, w.gate, w.beta, w.alpha, w.out, w.q, w.k, w.v, w.o, w.ffn_gate, w.ffn_up, w.ffn_down};
        for (const auto& d : all)
            if (d.data != nullptr && !cc::dense_big_supported(d)) return "weight shape/format";
    }
    return c.head_dim == 256 && gd.key_dim == 128 && gd.value_dim == 128 ? nullptr : "attention/GDN shape";
}

void CudaEngine::Impl::pf_make_slot(Slot& sl, std::uint32_t C) {
    const std::uint32_t H = c.hidden;
    CK(cudaStreamCreateWithFlags(&sl.st, cudaStreamNonBlocking));
    sl.bc = cc::dense_big_ctx_create();
    cc::dense_big_ctx_set_tile_feed(sl.bc, opt.prefill_tile_feed);  // FAST4 tile GEMM stage feed (scheduling only, bitwise)
    sl.x = sl.alloc<float>(static_cast<std::size_t>(C) * H);
    sl.xn = sl.alloc<float>(static_cast<std::size_t>(C) * H);
    sl.z = sl.alloc<float>(static_cast<std::size_t>(C) * gd.v_width());
    sl.gout = sl.alloc<float>(static_cast<std::size_t>(C) * gd.v_width());
    sl.raw = sl.alloc<float>(static_cast<std::size_t>(C) * gd.conv_channels());
    sl.qkvc = sl.alloc<float>(static_cast<std::size_t>(C) * gd.conv_channels());
    sl.ar = sl.alloc<float>(static_cast<std::size_t>(C) * gd.value_heads);
    sl.br = sl.alloc<float>(static_cast<std::size_t>(C) * gd.value_heads);
    if (opt.prefill_gdn != PrefillGdn::serial && opt.prefill_arith != PrefillArith::exact) {  // 215 MB per slot at C = 4096
        sl.gdn_ws.floats = cc::gdn_chunk_workspace_floats(gd, C);
        sl.gdn_ws.ws = sl.alloc<float>(sl.gdn_ws.floats);
        sl.gdn_ws.scan = static_cast<std::uint8_t>(opt.prefill_gdn == PrefillGdn::chunk16tc ? cc::gdn_chunk::Scan::tf32
                                                                                             : cc::gdn_chunk::Scan::f32);
    }
    sl.qg = sl.alloc<float>(static_cast<std::size_t>(C) * c.q_gate_width());
    sl.q = sl.alloc<float>(static_cast<std::size_t>(C) * c.heads * c.head_dim);
    sl.k = sl.alloc<float>(static_cast<std::size_t>(C) * c.kv_width());
    sl.v = sl.alloc<float>(static_cast<std::size_t>(C) * c.kv_width());
    sl.ao = sl.alloc<float>(static_cast<std::size_t>(C) * c.heads * c.head_dim);
    sl.hid = sl.alloc<float>(static_cast<std::size_t>(C) * c.intermediate);
    sl.ids = sl.alloc<std::uint32_t>(C);
    sl.wpos = sl.alloc<std::uint32_t>(C / cc::kMaxShortRows + 1U);
    sl.pos = sl.alloc<std::uint32_t>(1);
    sl.cpar = sl.alloc<std::uint32_t>(1);
    if (opt.prefill_arith == PrefillArith::exact)
        sl.scr = sl.alloc<float>(cc::attention_scratch_floats(ad, cc::kMaxShortRows));
    CK(cc::dense_big_reserve(C, std::max(c.intermediate, H), static_cast<std::uint64_t>(c.intermediate) * H, 3, sl.bc));
}

std::uint32_t CudaEngine::Impl::pf_step_rows(std::uint32_t n) {
    const std::uint32_t C = opt.prefill_chunk;
    if (opt.prefill_wave_min_tokens == 0 || n < opt.prefill_wave_min_tokens) return C;
    if (pf_wave_rows == 0) {
        cc::AttentionDims d{};
        d.heads = c.heads;
        cc::FlashGrid g{};
        int dev = 0;
        CK(cudaGetDevice(&dev));
        CK(cc::attention_prefill_flash_grid(d, opt.flash_pipe, dev, &g));
        pf_wave_rows = strix::wave_fit::rows({g.tile_rows, g.ctas_per_tile, g.sms, g.ctas_per_sm}, C, std::min<std::uint32_t>(C, 1024U), 128U);
    }
    return pf_wave_rows;
}

void CudaEngine::Impl::pf_init(std::uint32_t nslots) {
    if (pf.C != opt.prefill_chunk && !pf.sl.empty()) throw std::runtime_error("prefill: prefill_chunk cannot change after the first prefill");
    pf.C = opt.prefill_chunk;
    while (pf.sl.size() < nslots) {
        auto slot = std::make_unique<Slot>();
        pf_make_slot(*slot, pf.C);
        pf.sl.push_back(std::move(slot));
    }
    pf_cache_init();
    for (const auto& slot : pf.sl) cc::dense_big_ctx_attach_cache(slot->bc, pf.cache.get());
}

// Resident expanded operands (cuda_engine.hpp prefill_operand_cache): planned once, after the slot scratch exists, over every
// projection in use order; filled lazily by the first GEMM of each weight. Bitwise neutral; admission is reported once.
void CudaEngine::Impl::pf_cache_init() {
    if (pf.cache_tried) return;
    pf.cache_tried = true;
    if (opt.prefill_operand_cache == cc::operand_cache::Mode::off) return;
    if (opt.prefill_operand_cache == cc::operand_cache::Mode::automatic && opt.prefill_arith != PrefillArith::fast8 &&
        opt.prefill_arith != PrefillArith::fast4)
        return;
    std::vector<cc::DenseWeight> ws;
    for (const LayerW& w : L)
        for (const cc::DenseWeight* d : {&w.qkv, &w.gate, &w.beta, &w.alpha, &w.out, &w.q, &w.k, &w.v, &w.o, &w.ffn_gate, &w.ffn_up, &w.ffn_down})
            if (d->data != nullptr) ws.push_back(*d);
    pf.cache.reset(cc::dense_big_cache_create());
    cc::BigCacheReport r;
    CK(cc::dense_big_cache_reserve(pf.cache.get(), ws.data(), ws.size(), pf_class(), opt.prefill_operand_cache,
                                   static_cast<std::uint64_t>(opt.prefill_operand_cache_cap_mib) << 20, &r));
    if (!opt.quiet)
        std::fprintf(stderr, "prefill operand cache: %s; class %s; %u resident, %u not admitted; %.2f of %.2f GiB wanted (budget %.2f GiB); bitwise neutral\n",
                     cc::operand_cache::mode_name(opt.prefill_operand_cache), r.f4 ? "e2m1 tile (FAST4)" : r.f8 ? "e4m3 (FAST8)" : "exact (f16/q8)", r.admitted, r.rejected,
                     r.arena_bytes / 1073741824.0, r.wanted_bytes / 1073741824.0, r.budget_bytes / 1073741824.0);
}

// the activation planes of x for weight w (split lazily, cached until x changes)
const cc::BigAct& CudaEngine::Impl::pf_act(Slot& sl, const float* x, std::uint32_t rows, const cc::DenseWeight& w, PrefillArith arith) {
    if (sl.act_x != x || sl.act_in != w.in || sl.act_rows != rows) {
        sl.have[0] = sl.have[1] = false;
        sl.act_x = x;
        sl.act_in = w.in;
        sl.act_rows = rows;
    }
    const int cls = w.format == cc::WeightFormat::nvfp4 ? 1 : 0;
    if (sl.act_arith[cls] != arith) {
        sl.have[cls] = false;
        sl.act_arith[cls] = arith;
    }
    if (x == sl.xn && sl.xn_dead) throw std::logic_error("prefill: normalised rows read after their residual source was overwritten");
    if (x == sl.gout && sl.gout_gain != nullptr && !sl.have[cls]) {
        if (cls == 1 && arith == PrefillArith::fast4 && w.in == gd.v_width()) {
            CK(cc::dense_big_gated_norm_split4(sl.gout, sl.z, sl.gout_gain, c.rms_eps, rows, w.in, &sl.act[1], sl.st, sl.bc));
            sl.have[1] = true;
        } else {  // any other consumer: apply the norm in place first (the unfolded chunked path)
            CK(cc::gdn_chunk_norm(gd, sl.gout_gain, sl.z, sl.gout, rows, c.rms_eps, sl.st));
            sl.gout_gain = nullptr;
        }
    }
    if (x == sl.xn && sl.norm_gain != nullptr && !sl.have[cls]) {
        if (cls == 1 && arith == PrefillArith::fast4 && w.in == c.hidden) {
            CK(cc::dense_big_norm_split4(sl.x, sl.norm_gain, c.rms_eps, rows, w.in, &sl.act[1], sl.st, sl.bc));
            sl.have[1] = true;
        } else {
            pf_norm_materialise(sl, rows);
        }
    }
    if (!sl.have[cls] && cls == 1 && arith == PrefillArith::fast4) {
        CK(cc::dense_big_split4(x, rows, w.in, &sl.act[cls], sl.st, sl.bc));
        sl.have[cls] = true;
    } else if (!sl.have[cls]) {
        const auto exact = opt.dense_arithmetic;
        const auto terms = allocation ? (exact == cc::DenseArith::mma3 ? 3 : exact == cc::DenseArith::mma2 ? 2 : 1) : pf_terms();
        CK(cc::dense_big_split(x, rows, w.in, w.format, terms, &sl.act[cls], sl.st, sl.bc, arith == PrefillArith::fast8));
        sl.have[cls] = true;
    }
    return sl.act[cls];
}

void CudaEngine::Impl::pf_dirty(Slot& sl) {
    sl.act_x = nullptr;
    sl.have[0] = sl.have[1] = false;
}

// xn = rmsnorm(x, gain) ahead of its GEMM consumers. FAST4 + prefill_norm_fold: left pending, so each consumer's A operand is
// quantised straight from x (cuda_core dense_big_norm_split4, bitwise equal to rmsnorm + dense_big_split4) and the f32 rows are
// neither written nor re-read; any other consumer gets them materialised first (pf_act).
void CudaEngine::Impl::pf_norm(Slot& sl, const float* gain, std::uint32_t rows) {
    pf_dirty(sl);
    sl.xn_dead = false;
    if (!allocation && opt.prefill_norm_fold && opt.prefill_arith == PrefillArith::fast4 && cc::dense_big_norm_split4_fits(c.hidden)) {
        sl.norm_gain = gain;
        return;
    }
    sl.norm_gain = nullptr;
    const cc::GroupedView hv{rows, 1, c.hidden, c.hidden, c.hidden};
    CK(cc::rmsnorm(sl.x, hv, gain, sl.xn, hv, c.rms_eps, sl.st));
}

void CudaEngine::Impl::pf_norm_materialise(Slot& sl, std::uint32_t rows) {
    const cc::GroupedView hv{rows, 1, c.hidden, c.hidden, c.hidden};
    CK(cc::rmsnorm(sl.x, hv, sl.norm_gain, sl.xn, hv, c.rms_eps, sl.st));
    sl.norm_gain = nullptr;
}

void CudaEngine::Impl::pf_gemm(Slot& sl, const cc::DenseWeight& w, const float* x, std::uint32_t rows, float* y, const float* aux, cc::BigEpi epi) {
    const auto* compact = compact_projection(w, rows);
    const auto& weight = compact ? *compact : w;
    const auto arith = compact ? PrefillArith::fast4 : allocation ? PrefillArith::exact : opt.prefill_arith;
    const cc::BigAct& a = pf_act(sl, x, rows, weight, arith);
    if (y == sl.x && sl.norm_gain != nullptr) {  // x is overwritten: a still pending xn can no longer be produced
        sl.norm_gain = nullptr;
        sl.xn_dead = true;
    }
    CK(cc::dense_big_gemm(weight, a, y, aux, epi, sl.st, sl.bc));
}

void CudaEngine::Impl::pf_mlp(Slot& sl, const LayerW& w, std::uint32_t rows) {
    pf_norm(sl, w.post_norm, rows);
    if (projection_arith(w.ffn_gate, rows) == PrefillArith::fast4 && projection_arith(w.ffn_up, rows) == PrefillArith::fast4 &&
        w.ffn_gate.format == cc::WeightFormat::nvfp4 && w.ffn_up.format == cc::WeightFormat::nvfp4) {
        // FAST4: gate and up in ONE GEMM, SwiGLU in registers (no f32 gate round trip through hid)
        if (opt.prefill_hid == PrefillHid::bf16 && projection_arith(w.ffn_down, rows) == PrefillArith::fast4 &&
            w.ffn_down.format == cc::WeightFormat::nvfp4) {
            // FAST nvfp4-tile-h16-v1: H stored as BF16 rows (first half of hid) and the down operand quantised from them: half
            // the H bytes written by the epilogue and read by the quantiser. The f32 rows of hid are never formed.
            auto* const h16 = reinterpret_cast<std::uint16_t*>(sl.hid);
            CK(cc::dense_big_glu4(w.ffn_gate, w.ffn_up, pf_act(sl, sl.xn, rows, w.ffn_gate, PrefillArith::fast4), h16, sl.st, sl.bc));
            pf_dirty(sl);
            sl.act_x = sl.hid;  // pf_act of the down GEMM finds this operand (keyed by hid, the rows' storage)
            sl.act_in = w.ffn_down.in;
            sl.act_rows = rows;
            CK(cc::dense_big_split4(static_cast<const std::uint16_t*>(h16), rows, w.ffn_down.in, &sl.act[1], sl.st, sl.bc));
            sl.have[1] = true;
            sl.act_arith[1] = PrefillArith::fast4;
            pf_gemm(sl, w.ffn_down, sl.hid, rows, sl.x, sl.x, cc::BigEpi::residual);
            pf_dirty(sl);
            return;
        }
        CK(cc::dense_big_glu4(w.ffn_gate, w.ffn_up, pf_act(sl, sl.xn, rows, w.ffn_gate, PrefillArith::fast4), sl.hid, sl.st, sl.bc));
    } else {
        pf_gemm(sl, w.ffn_gate, sl.xn, rows, sl.hid, nullptr, cc::BigEpi::none);
        pf_gemm(sl, w.ffn_up, sl.xn, rows, sl.hid, sl.hid, cc::BigEpi::silu_mul);  // y = silu(gate) * up, in place
    }
    pf_dirty(sl);
    pf_gemm(sl, w.ffn_down, sl.hid, rows, sl.x, sl.x, cc::BigEpi::residual);
    pf_dirty(sl);
}

void CudaEngine::Impl::pf_attn(Slot& sl, std::uint32_t l, const LayerW& w, std::uint32_t rows, std::uint32_t pos0) {
    const std::uint32_t D = c.head_dim, qgw = c.heads * D * 2;
    pf_gemm(sl, w.q, sl.xn, rows, sl.qg, nullptr, cc::BigEpi::none);
    pf_gemm(sl, w.k, sl.xn, rows, sl.k, nullptr, cc::BigEpi::none);
    pf_gemm(sl, w.v, sl.xn, rows, sl.v, nullptr, cc::BigEpi::none);
    const cc::GroupedView qsrc{rows, c.heads, D, qgw, 2 * D}, qdst{rows, c.heads, D, c.heads * D, D};
    const cc::GroupedView kvv{rows, c.kv_heads, D, c.kv_heads * D, D};
    CK(cc::rmsnorm(sl.qg, qsrc, w.qn, sl.q, qdst, c.rms_eps, sl.st));
    CK(cc::rmsnorm(sl.k, kvv, w.kn, sl.k, kvv, c.rms_eps, sl.st));
    CK(cc::rope_apply(sl.q, qdst, c.rotary_dim, cos_t, sin_t, sl.pos, sl.st));
    CK(cc::rope_apply(sl.k, kvv, c.rotary_dim, cos_t, sin_t, sl.pos, sl.st));
    CK(cc::kv_store(ad, sl.k, sl.v, kc[l], vc[l], sl.pos, rows, sl.st));
    if (opt.prefill_arith == PrefillArith::exact) {
        for (std::uint32_t r0 = 0, wi = 0; r0 < rows; r0 += cc::kMaxShortRows, ++wi) {
            const auto rw = std::min(cc::kMaxShortRows, rows - r0);
            const cc::GroupedView qs{rw, c.heads, D, qgw, 2 * D}, qd{rw, c.heads, D, c.heads * D, D};
            CK(cc::attention_decode(ad, sl.q + static_cast<std::size_t>(r0) * c.heads * D, qd,
                                    sl.qg + static_cast<std::size_t>(r0) * qgw + D, qs, kc[l], vc[l], sl.wpos + wi, rw,
                                    sl.ao + static_cast<std::size_t>(r0) * c.heads * D, sl.scr, sl.st));
        }
    } else {
        if (attn8_on()) {
            // the first chunk also re-quantises positions written since the shadow was last in sync (decode commits, truncation)
            const std::uint32_t from = pos0 == pf.start ? pf.sh_from : pos0;
            CK(cc::kv_shadow_e4m3(ad, kc[l], vc[l], pf.sh[l], from, pos0 + rows - from, sl.st));
            CK(cc::attention_prefill_flash8(ad, sl.q, qdst, sl.qg + D, qsrc, pf.sh[l], pos0, rows, sl.ao, sl.st));
        } else {
            CK(cc::attention_prefill_flash(ad, sl.q, qdst, sl.qg + D, qsrc, kc[l], vc[l], pos0, rows, sl.ao, sl.st, opt.flash_pipe, opt.flash_tail));
        }
    }
    pf_dirty(sl);
    pf_gemm(sl, w.o, sl.ao, rows, sl.x, sl.x, cc::BigEpi::residual);
    pf_dirty(sl);
}

// one chunk of `rows` tokens at positions pos0.. through all layers on slot sl; x ends in sl.x. prev[l] = event of the previous chunk's
// layer l (null for the first chunk); mine[l] is recorded after this chunk's layer l.
template<bool Capture>
void CudaEngine::Impl::pf_chunk(Slot& sl, const std::uint32_t* tokens, std::uint32_t rows, std::uint32_t pos0, std::uint32_t read_side,
              const cudaEvent_t* prev, cudaEvent_t* mine) {
    CK(cudaMemcpyAsync(sl.ids, tokens, static_cast<std::size_t>(rows) * 4, cudaMemcpyHostToDevice, sl.st));
    CK(cudaMemcpyAsync(sl.pos, &pos0, 4, cudaMemcpyHostToDevice, sl.st));
    CK(cudaMemcpyAsync(sl.cpar, &read_side, 4, cudaMemcpyHostToDevice, sl.st));
    CK(cc::iota_u32(sl.wpos, (rows - 1U) / cc::kMaxShortRows + 1U, pos0, cc::kMaxShortRows, sl.st));
    CK(cc::embedding_rows(embd, sl.ids, sl.x, rows, sl.st));
    std::uint32_t gi = 0;
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        const LayerW& w = L[l];
        if (prev != nullptr) CK(cudaStreamWaitEvent(sl.st, prev[l], 0));
        pf_norm(sl, w.attn_norm, rows);
        if (!w.attn) {
            pf_gemm(sl, w.qkv, sl.xn, rows, sl.raw, nullptr, cc::BigEpi::none);
            pf_gemm(sl, w.gate, sl.xn, rows, sl.z, nullptr, cc::BigEpi::none);
            pf_gemm(sl, w.beta, sl.xn, rows, sl.br, nullptr, cc::BigEpi::none);
            pf_gemm(sl, w.alpha, sl.xn, rows, sl.ar, nullptr, cc::BigEpi::none);
            const auto& cl = commit_layers[gi++];
            // FAST4 norm fold on the chunked path: the gated RMSNorm is left pending and folded into the ssm_out A operand (bitwise)
            cc::GdnChunkWork gw = sl.gdn_ws;
            gw.defer_norm = opt.prefill_norm_fold && projection_arith(w.out, rows) == PrefillArith::fast4 && gw.ws != nullptr &&
                            w.out.format == cc::WeightFormat::nvfp4 && cc::dense_big_norm_split4_fits(gd.v_width());
            CK(cc::gdn_prefill_layer(gd, cl.layer, cl.state, cc::GdnRowSpan{sl.raw, sl.qkvc, sl.ar, sl.br}, sl.z, sl.gout, rows, c.rms_eps,
                                     sl.cpar, gw, sl.st));
            sl.gout_gain = gw.defer_norm ? cl.layer.norm_gain : nullptr;
            pf_gemm(sl, w.out, sl.gout, rows, sl.x, sl.x, cc::BigEpi::residual);
            pf_dirty(sl);
        } else {
            pf_attn(sl, l, w, rows, pos0);
        }
        pf_mlp(sl, w, rows);
        if constexpr (Capture) {
            if (l == static_cast<std::uint32_t>(opt.capture_layer_index))
                copy_capture(capture.prompt + static_cast<std::size_t>(pos0 - committed) * c.hidden, sl.x, rows, sl.st);
        }
        CK(cudaEventRecord(mine[l], sl.st));
    }
}

// cuda_engine.hpp admit_prefill: the shape checks, then the slot workspace allocated now (before any prompt state changes)
// under the device-memory budget: two slots, else one, else declined with everything it took released.
CudaEngine::PrefillAdmission CudaEngine::Impl::admit_prefill(std::uint32_t n, std::uint64_t headroom) {
    if (n == 0) throw std::runtime_error("admit_prefill: n must be >= 1");
    CudaEngine::PrefillAdmission a;
    a.fallback_rows = cc::kMaxShortRows;
    pf.declined = false;
    pf.slot_cap = UINT32_MAX;
    if (const char* fb = big_fallback()) {
        a.reason = fb;
        return a;
    }
    if (!pf.sl.empty() && pf.C != opt.prefill_chunk) {
        a.reason = "prefill_chunk changed after the first prefill";
        pf.declined = true;
        return a;
    }
    const auto plan = cc::plan_chunks(n, pf_step_rows(n), opt.prefill_ramp, 128);
    a.slots_wanted = std::min(std::max<std::uint32_t>(1, opt.prefill_slots), static_cast<std::uint32_t>(plan.size()));
    auto free_now = [] {
        std::size_t f = 0, t = 0;
        CK(cudaMemGetInfo(&f, &t));
        return static_cast<std::uint64_t>(f);
    };
    const std::uint64_t free0 = free_now();
    pf.C = opt.prefill_chunk;
    while (pf.sl.size() < a.slots_wanted) {
        auto slot = std::make_unique<Slot>();
        try {
            pf_make_slot(*slot, pf.C);
        } catch (const std::runtime_error& e) {
            // an allocation the device cannot serve declines (the partial slot is released by its destructor); any other
            // failure is a real error
            if (cudaGetLastError() != cudaErrorMemoryAllocation && std::string(e.what()).find("out of memory") == std::string::npos) throw;
            break;
        }
        pf.sl.push_back(std::move(slot));
    }
    std::uint64_t f = free_now();
    while (!pf.sl.empty() && f < headroom) {  // the budget: headroom must stay free after the workspace
        pf.sl.pop_back();
        f = free_now();
    }
    a.free_bytes = f;
    a.workspace_bytes = free0 > f ? free0 - f : 0;
    if (pf.sl.empty()) {
        pf.declined = true;
        a.reason = "workspace does not fit: " + std::to_string(free0 >> 20U) + " MiB free before, headroom " +
                   std::to_string(headroom >> 20U) + " MiB";
        a.workspace_bytes = 0;
        return a;
    }
    a.admitted = true;
    a.slots = static_cast<std::uint32_t>(std::min<std::size_t>(pf.sl.size(), a.slots_wanted));
    pf.slot_cap = a.slots;
    return a;
}

RowsOut CudaEngine::Impl::prefill(const std::uint32_t* tokens, std::uint32_t n, LogitRows want, float* rows_out, bool rows_pre) {
    if (n == 0) throw std::runtime_error("prefill: n must be >= 1");
    core::require_capacity(committed, n, opt.max_positions);
    core::validate_token_ids(tokens, n, c.vocab);
    if (opt.prefill_arith == PrefillArith::fast8 && !cc::dense_big_fast8_supported())
        throw std::invalid_argument("prefill: FAST8 implementation unavailable for this build/device");
    if (opt.prefill_arith == PrefillArith::fast4 && !cc::dense_big_fast4_supported())
        throw std::invalid_argument("prefill: FAST4 implementation unavailable for this build/device");
    const char* fallback = big_fallback();
    if (fallback == nullptr && pf.declined) fallback = "workspace not admitted";
    if (!opt.quiet) std::fprintf(stderr, "prefill route: %s; reason: %s; chunk: %u; requested slots: %u\n",
                                fallback ? "windows" : "large", fallback ? fallback : "admitted", opt.prefill_chunk, opt.prefill_slots);
    last_rows = 0;
    if (fallback != nullptr) {  // windows + commit
        RowsOut o;
        for (std::uint32_t p = 0; p < n; p += cc::kMaxShortRows) {
            const auto r = std::min(cc::kMaxShortRows, n - p);
            o = forward(tokens + p, r, p + r == n ? want : LogitRows::none);
            if (rows_out != nullptr)
                CK(cudaMemcpyAsync(rows_out + static_cast<std::size_t>(p) * c.hidden, rows_pre ? o.hidden_pre : o.hidden_post,
                                   static_cast<std::size_t>(r) * c.hidden * 4, cudaMemcpyDeviceToDevice, s));
            if (capture.prompt)
                copy_capture(capture.prompt + static_cast<std::size_t>(p) * c.hidden, capture.window, r, s);
            commit_rows(r);
        }
        if (rows_out || capture.prompt) CK(cudaStreamSynchronize(s));
        if (capture.prompt) captured = capture.prompt;
        return o;
    }
    const std::uint32_t C = pf_step_rows(n), H = c.hidden;  // C <= opt.prefill_chunk (buffers)
    // chunk plan (optional ramp from idle) + bounded submission: cuda_core/submit_window.hpp
    const auto plan = cc::plan_chunks(n, C, opt.prefill_ramp, 128);
    const std::uint32_t nchunks = static_cast<std::uint32_t>(plan.size());
    pf_init(std::min({std::max<std::uint32_t>(1, opt.prefill_slots), nchunks, pf.slot_cap}));
    if (attn8_on()) {
        pf_shadow_init();
        pf.start = committed;
        pf.sh_from = std::min(e4m3_valid_end, committed);
    }
    const std::uint32_t nslots = static_cast<std::uint32_t>(pf.sl.size());
    if (!opt.quiet)
        std::fprintf(stderr, "prefill effective slots: %u; chunks: %u (first %u rows, ramp %u); inflight: %u%s\n", std::min(nslots, nchunks),
                     nchunks, plan.front().rows, opt.prefill_ramp, opt.prefill_inflight, opt.prefill_inflight ? " chunks" : " (unbounded)");
    CK(cudaStreamSynchronize(s));
    std::uint32_t par0 = 0;
    CK(cudaMemcpy(&par0, d_parity, 4, cudaMemcpyDeviceToHost));
    struct Events {
        Pf& pf;
        cudaStream_t stream;
        cudaEvent_t start = nullptr;
        std::vector<cudaEvent_t> ev;
        ~Events() {
            for (const auto& slot : pf.sl) (void)cudaStreamSynchronize(slot->st);
            (void)cudaStreamSynchronize(stream);
            for (auto e : ev) if (e) (void)cudaEventDestroy(e);
            if (start) (void)cudaEventDestroy(start);
        }
    } events{pf, s, nullptr, {}};
    auto& start = events.start;
    auto& ev = events.ev;
    CK(cudaEventCreateWithFlags(&start, cudaEventDisableTiming));
    CK(cudaEventRecord(start, s));
    ev.resize(static_cast<std::size_t>(nchunks) * c.layers);
    for (auto& e : ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    cc::SubmitWindow window{opt.prefill_inflight};
    last_chunk_ends.clear();
    for (std::uint32_t ci = 0; ci < nchunks; ++ci) {
        Slot& sl = *pf.sl[ci % nslots];
        // at most prefill_inflight chunks queued ahead of the GPU: wait for chunk ci - N's last layer (scheduling only)
        if (ci > 0) last_chunk_ends.push_back(ev[static_cast<std::size_t>(ci) * c.layers - 1]);
        CK(window.admit(last_chunk_ends.data(), ci));
        if (ci < nslots) CK(cudaStreamWaitEvent(sl.st, start, 0));
        const std::uint32_t p = plan[ci].pos, r = plan[ci].rows;
        auto* mine = &ev[static_cast<std::size_t>(ci) * c.layers];
        const auto* prev = ci ? mine - c.layers : nullptr;
        if (capture.prompt) pf_chunk<true>(sl, tokens + p, r, committed + p, (par0 + ci) & 1u, prev, mine);
        else pf_chunk<false>(sl, tokens + p, r, committed + p, (par0 + ci) & 1u, prev, mine);
        if (rows_out != nullptr) {  // every row's final residual (pre) or final-norm output (post), in order on the slot
            float* dst = rows_out + static_cast<std::size_t>(p) * H;  // stream before the slot's next chunk overwrites sl.x;
            const cc::GroupedView rv{r, 1, H, H, H};                    // the Events destructor drains the slots on return
            if (rows_pre) CK(cudaMemcpyAsync(dst, sl.x, static_cast<std::size_t>(r) * H * 4, cudaMemcpyDeviceToDevice, sl.st));
            else output_norm(sl.x, rv, dst, rv, sl.st);
        }
    }
    Slot& last = *pf.sl[(nchunks - 1) % nslots];
    CK(cudaStreamWaitEvent(s, ev[static_cast<std::size_t>(nchunks) * c.layers - 1], 0));
    const std::uint32_t rl = plan.back().rows;
    last_window_waits = window.waits;
    // last token: final norm + lm_head on its row, exported through the decode buffers (row 0)
    CK(cudaMemcpyAsync(x, last.x + static_cast<std::size_t>(rl - 1) * H, static_cast<std::size_t>(H) * 4, cudaMemcpyDeviceToDevice, s));
    const cc::GroupedView h1{1, 1, H, H, H};
    output_norm(x, h1, xn, h1, s);
    if (want != LogitRows::none) {
        CK(cc::dense_rows(head, xn, logits, 1, nullptr, s, opt.dense_arithmetic));
        CK(cc::argmax_rows(logits, c.vocab, 1, d_top, d_argws, s));
    }
    const std::uint32_t par_end = (par0 + nchunks) & 1u;
    CK(cudaMemcpyAsync(d_parity, &par_end, 4, cudaMemcpyHostToDevice, s));
    CK(cudaStreamSynchronize(s));  // the staging copy above and the event pool are released after this point
    if (capture.prompt) captured = capture.prompt;
    committed += n;
    if (attn8_on()) e4m3_valid_end = committed;
    RowsOut o;
    o.logits = want == LogitRows::none ? nullptr : logits;
    o.top = want == LogitRows::none ? nullptr : d_top;
    o.hidden_post = xn;
    o.hidden_pre = x;
    top_valid = o.top ? 1U : 0U;  // forward_top_fed may chain on the last prompt row's argmax
    return o;
}

RowsOut CudaEngine::prefill(const std::uint32_t* tokens, std::uint32_t n, LogitRows want, float* rows_out, bool rows_pre) {
    return p_->prefill(tokens, n, want, rows_out, rows_pre);
}
bool CudaEngine::prefill_is_big() const { return p_->big_supported(); }
CudaEngine::PrefillAdmission CudaEngine::admit_prefill(std::uint32_t n, std::uint64_t headroom_bytes) {
    return p_->admit_prefill(n, headroom_bytes);
}
const char* prefill_arith_name(PrefillArith a) {
    static const char* n[] = {"exact", "flash", "fast", "fast2", "fast8", "fast4"};
    return n[static_cast<int>(a)];
}

}  // namespace strix::qwen35
