#include "engine_impl.hpp"
#include "strix/serve/cohort_passes.hpp"

namespace strix::minimax::engine {

void Engine::Impl::draft_head_tile(const float* rows_in, std::size_t n, float* out) {
    const auto& d = dheads[static_cast<std::size_t>(dhead_sel)];
    if (d.ws) {
        const mmoe::LinearJob j{d.raw, rows_in, static_cast<std::uint32_t>(kHidden), out, static_cast<std::uint32_t>(vn)};
        if (d.version != 0) mmoe::enqueue_linears_version(&j, 1, static_cast<unsigned>(n), d.ws.get(), nullptr, d.version);
        else mmoe::enqueue_linears_scheduled(&j, 1, static_cast<unsigned>(n), d.ws.get(), nullptr);
    } else {
        lib.mm(d.lin, rows_in, out, n, true);
    }
}

const float* Engine::Impl::head_logits(const float* rows_in, std::size_t n) {
    if (n == 0 || n > kMaxStepRows) throw std::invalid_argument("head_logits: 1..8 rows");
    if (dhead_sel >= 0) draft_head_tile(rows_in, n, logits);
    else head_decode(rows_in, n, ::strix::weight::hybrid_rot_lut::Pass::draft);
    return logits;
}

void Engine::Impl::head_logits_blocks(const float* rows_in, std::size_t n, std::size_t block_rows, float* out) {
    if (n == 0U || n > kGatherRows || block_rows == 0U || block_rows > kMaxStepRows || n % block_rows != 0U)
        throw std::invalid_argument("head_logits_blocks: invalid block geometry");
    if (dhead_sel < 0) {
        enqueue_head_tiles(rows_in, n, out, block_rows, nullptr, ::strix::weight::hybrid_rot_lut::Pass::draft);
        return;
    }
    // The shared row tiler drives both heads; the geometry check above keeps every draft tile a full block.
    strix::serve::for_each_row_tile(static_cast<unsigned>(n), static_cast<unsigned>(block_rows),
                                    [&](unsigned first, unsigned count) {
        draft_head_tile(rows_in + std::size_t{first} * kHidden, count, out + std::size_t{first} * vn);
    });
}

std::vector<float> Engine::Impl::gate_logits(std::span<const std::uint32_t> toks, std::span<const std::uint32_t> rows) {
    no_task("gate");
    const std::size_t T = toks.size(), S = rows.size();
    if (T > opt.max_rows || T > opt.capacity) throw std::invalid_argument("gate: bad size");
    gemv = false;
    embed_rows(toks.data(), T);
    if (mom_tap) {
        mom_tap->begin_window(toks);
        mom_on = true;
    }
    try {
        layers_forward(T, {}, 0, 0, kLayers);
    } catch (...) {
        mom_on = false;
        throw;
    }
    mom_on = false;
    // As G4: gather the scored rows of hn (final norm), gemm the vocabulary half in 256-row chunks, exchange.
    hip_ok(hipMemcpy(rows_d, rows.data(), S * 4, hipMemcpyHostToDevice), "scored rows");
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gather_kernel, dim3(static_cast<unsigned>(S)), dim3(256), 0, nullptr, hn, rows_d, ye, kHidden);
    if (mom_tap) {
        hip_ok(hipDeviceSynchronize(), "moment tap sync");
        mom_capture_head(ye, S);
        mom_tap->write();
    }
    std::vector<float> full(opt.rank == 0 ? S * kVocab : 0);
    float* lg_local = dalloc<float>(kGatherRows * kVocabPad);
    float* lg_remote = dalloc<float>(kGatherRows * kVocabPad);
    for (std::size_t r0 = 0; r0 < S; r0 += kGatherRows) {
        const std::size_t n = std::min(kGatherRows, S - r0);
        hip_ok(hipMemset(lg_local, 0, kGatherRows * kVocabPad * 4), "zero");
        if (!hybrid_head_rows(ye + r0 * kHidden, n, logits, ::strix::weight::hybrid_rot_lut::Pass::prefill, nullptr))
            lib.mm(head, ye + r0 * kHidden, logits, n, false);
        hip_ok(hipMemcpy2D(lg_local, kVocabPad * 4, logits, vn * 4, vn * 4, n, hipMemcpyDeviceToDevice), "pad");
        dist::Tag tag;
        tag.kind = static_cast<std::uint32_t>(dist::TagKind::raw_slots);
        tag.layer = kLayers;
        tag.request = r0;
        comm.exchange(nullptr, lg_local, lg_remote, kGatherRows * kVocabPad * 4, tag);
        if (opt.rank == 0) {
            std::vector<float> a(n * kVocabPad), b(n * kVocabPad);
            hip_ok(hipMemcpy(a.data(), lg_local, a.size() * 4, hipMemcpyDeviceToHost), "a");
            hip_ok(hipMemcpy(b.data(), lg_remote, b.size() * 4, hipMemcpyDeviceToHost), "b");
            for (std::size_t i = 0; i < n; ++i) {
                std::memcpy(&full[(r0 + i) * kVocab], &a[i * kVocabPad], kVocabPad * 4);
                std::memcpy(&full[(r0 + i) * kVocab + kVocabPad], &b[i * kVocabPad], (kVocab - kVocabPad) * 4);
            }
        }
    }
    hip_ok(hipFree(lg_local), "free");
    hip_ok(hipFree(lg_remote), "free");
    ++calls;
    return full;
}

void Engine::Impl::attach_draft_head(const std::string& dir) {
    no_task("attach_draft_head");
    const auto t0 = Clock::now();
    const char* e = ::strix::envcfg::lookup_unrecorded("STRIX_MM_DRAFT_HEAD");
    const std::string spec = e != nullptr ? e : "lib";
    const std::string mode = spec.substr(0, spec.find(':'));
    int version = 0;
    if (mode == "sched" && spec.size() > 5) {
        const std::string vs = spec.substr(6);
        version = vs == "4" ? 4 : vs == "8" ? 8 : vs == "9" ? 9 : vs == "10" ? 10 : -1;
    }
    if ((mode != "lib" && mode != "sched") || version < 0 || (mode == "lib" && spec != "lib"))
        throw std::invalid_argument("STRIX_MM_DRAFT_HEAD must be lib, sched or sched:4|8|9|10");
    PackReader pk(dir);
    const std::string nm = "language_model.lm_head";
    {  // the same shape as the target's head, MUL1 trellis (the library and the kernels assume it) of 3..8 bits
        const TensorInfo &tr = pk.info(nm + ".trellis"), &suh = pk.info(nm + ".suh"), &svh = pk.info(nm + ".svh");
        const bool ok = tr.shape.size() == 3 && suh.shape.size() == 1 && svh.shape.size() == 1 && suh.shape[0] == kHidden &&
                        svh.shape[0] == kVocab && tr.shape[0] == kHidden / 16 && tr.shape[1] == kVocab / 16 &&
                        tr.shape[2] % 16 == 0 && tr.shape[2] / 16 >= 3 && tr.shape[2] / 16 <= 8 &&
                        (mode == "lib" || tr.shape[2] / 16 != 7);
        if (!ok) throw std::invalid_argument("attach_draft_head: " + dir + " lm_head is not a 3..8-bit " + std::to_string(kVocab) + " x " +
                                             std::to_string(kHidden) + " EXL3 tensor" + (mode == "sched" ? " (sched: not 7 bits)" : ""));
        const TensorInfo& mul1 = pk.info(nm + ".mul1");
        const bool types = tr.dtype == "I16" && tr.bytes == tr.shape[0] * tr.shape[1] * tr.shape[2] * 2 && suh.dtype == "F16" &&
                           suh.bytes == kHidden * 2 && svh.dtype == "F16" && svh.bytes == kVocab * 2 && mul1.dtype == "I32" &&
                           mul1.bytes == 4;
        if (!types) throw std::invalid_argument("attach_draft_head: " + dir + " lm_head dtypes / sizes differ from the target pack's");
        if (version == 10 && (kVocabPad % 256 != 0 || (kVocab - kVocabPad) % 256 != 0))  // both ranks refuse together
            throw std::invalid_argument("attach_draft_head: v10 needs a multiple of 256 outputs on both ranks (slices " +
                                        std::to_string(kVocabPad) + ", " + std::to_string(kVocab - kVocabPad) + ")");
    }
    struct Release {  // the pinned staging buffer and the whole-trellis host copy go on every exit
        Lib& l;
        ~Release() { l.drop_staging(); }  // a failed attach: no publication here, a destructor must not throw
    } release{lib};
    const std::uint64_t v0 = opt.rank == 0 ? 0 : kVocabPad;
    std::uint64_t bits = 0;
    if (mode == "sched") {
        const mmoe::Exl3 r = lib.raw_out(pk, nm, v0, vn);
        const mmoe::LinearJob j{r, nullptr, 0, nullptr, 0};
        const std::size_t wb = mmoe::linear_workspace_bytes(&j, 1);
        std::unique_ptr<void, HipFree> ws(dalloc<std::uint8_t>(wb));
        hip_ok(hipMemset(ws.get(), 0, wb), "draft head workspace");  // block counters start at 0 (plan_linears)
        hip_ok(hipDeviceSynchronize(), "load draft head");
        DraftHead dh;
        dh.raw = r;
        dh.ws = std::move(ws);
        dh.version = version;
        dheads.push_back(std::move(dh));
        bits = r.bits;
    } else {
        const Lin l = lib.out_slice(pk, nm, v0, vn);
        lib.reserve_workspace(std::max(lib.workspace_bytes(), lib.workspace_bound(l, hn, logits, kMaxStepRows)));
        hip_ok(hipDeviceSynchronize(), "load draft head");
        DraftHead dh;
        dh.lin = l;
        dheads.push_back(std::move(dh));
        bits = l.bits;
    }
    lib.release_staging();  // success path: the fallible publication happens here, not in ~Release
    dhead_sel = static_cast<int>(dheads.size()) - 1;
    std::printf("rank %u: DSpark draft-only head #%d %s (K%llu, %s, vocabulary [%llu, %llu)), %.1f ms\n", opt.rank, dhead_sel, dir.c_str(),
                static_cast<unsigned long long>(bits), spec.c_str(), static_cast<unsigned long long>(v0),
                static_cast<unsigned long long>(v0 + vn), std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
}

void Engine::Impl::attach_draft_exl3(const std::string& dir, dspark::DeviceDrafter& dd) {
    const auto w0 = std::chrono::steady_clock::now();
    auto mode = DraftLinears::mode_from_env();
    if (dd.packed_blocks() && mode == DraftLinears::Mode::opt) mode = DraftLinears::Mode::load;
    dlin = std::make_unique<DraftLinears>(dir, mode);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
    // Warm-up at load, one call per shape the drafter uses (7-row block linears, 32-row fc / k / v appends): the
    // draft's library context paid ~2.5 s at its first gemm inside the first spec TTFT (measurement).
    const auto w1 = std::chrono::steady_clock::now();
    dlin->warm_up(dd.packed_blocks());
    static const char* const kModes[3] = {"lib", "opt", "load"};
    std::printf("rank %u: DSpark EXL3 drafter %s, %u linears%s, linears %s (%.2f GB device), load %.1f ms, warm-up %.1f ms\n", opt.rank,
                dir.c_str(), DraftLinears::kBlock + (dlin->has_fc() ? 1U : 0U), dlin->has_fc() ? " (fc included)" : "",
                kModes[static_cast<int>(dlin->mode())], static_cast<double>(dlin->device_bytes()) / 1e9, load_ms,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w1).count());
    const bool has_fc = dlin->has_fc();
    dd.set_linear_hook([this, has_fc](std::uint32_t L, std::uint32_t kind, const float* x, std::size_t rows, float* out, hipStream_t st) {
        if (kind == dspark::DeviceDrafter::lin_fc && !has_fc) return false;
        dlin->run(L, kind, x, rows, out, st);
        return true;
    });
    dd.set_linear_group_hook([this](std::uint32_t L, const std::uint32_t* kinds, std::uint32_t count, const float* x, std::size_t rows,
                                    float* const* outs, hipStream_t st) {
        dlin->run_group(L, kinds, count, x, rows, outs, st);
        return true;
    });
}

}  // namespace strix::minimax::engine
