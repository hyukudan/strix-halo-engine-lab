#include "engine_impl.hpp"
#include "minimax/engine/mm_profile_table.hpp"
#include "strix/levers.hpp"

namespace strix::minimax::engine {

namespace {

// decode STRIX_MM_XB_WARM: streams up to 4 byte ranges through the memory-side cache with plain cached loads (the
// following phase's weights, read during an exchange wait; mb2: L3 re-reads 580-860 GB/s vs 210-235 GB/s from DRAM).
// Cache state only: no output except a sink store that a value test makes practically unreachable.
struct WarmRanges {
    const uint4* p[4] = {nullptr, nullptr, nullptr, nullptr};
    std::size_t n16[4] = {0, 0, 0, 0};
    unsigned* sink = nullptr;
};
__global__ __launch_bounds__(256) void xb_warm_kernel(WarmRanges w) {
    __shared__ unsigned wave_sum[8];
    unsigned acc = 0;
    for (int r = 0; r < 4; ++r)
        for (std::size_t i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x; i < w.n16[r]; i += std::size_t{gridDim.x} * blockDim.x) {
            const uint4 v = w.p[r][i];
            acc += v.x ^ v.y ^ v.z ^ v.w;
        }
    // every lane's loads feed one value per CTA, stored by one thread at its own address (no race)
    for (int d = 16; d >= 1; d >>= 1) acc += static_cast<unsigned>(__shfl_xor(static_cast<int>(acc), d, 32));
    if ((threadIdx.x & 31U) == 0) wave_sum[threadIdx.x >> 5U] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned s = 0;
        for (unsigned q = 0; q < blockDim.x / 32U; ++q) s += wave_sum[q];
        w.sink[blockIdx.x] = s;
    }
}

}  // namespace

// STRIX_MM_XB_WARM: once the message `seq` is published (its TX flag), the side stream reads up to xb_warm_mb MB of
// the weights the phase after this exchange streams first: after the attention exchange of layer L the router and
// the shared gate / up of L (MoE layers) or the dense gate / up (L0-2); after the FFN exchange the next layer's
// q / k / v. Cache state only (no data dependency, the main stream never waits for it).
void Engine::Impl::xb_warm(unsigned layer, unsigned which, const std::uint64_t* flag, std::uint64_t seq) {
    WarmRanges w;
    w.sink = xb_warm_sink;
    std::size_t left = std::size_t{xb_warm_mb} << 20;
    int nr = 0;
    auto add = [&](const void* p, std::size_t bytes) {
        if (p == nullptr || left == 0 || nr >= 4) return;
        const std::size_t b = std::min(bytes, left) & ~std::size_t{15};
        w.p[nr] = static_cast<const uint4*>(p);
        w.n16[nr] = b / 16;
        left -= b;
        ++nr;
    };
    auto tr = [](const mmoe::Exl3& e) { return std::size_t{e.input} * e.output * e.bits / 8; };
    if (which == 0) {
        const Layer& y = layers[layer];
        if (y.moe) {
            add(y.wr, std::size_t{kExperts} * kHidden * sizeof(float));
            add(y.shared_raw.gate.trellis, tr(y.shared_raw.gate));
            add(y.shared_raw.up.trellis, tr(y.shared_raw.up));
        } else {
            add(y.rdense.gate.trellis, tr(y.rdense.gate));
            add(y.rdense.up.trellis, tr(y.rdense.up));
        }
    } else if (layer + 1 < xb_layers) {
        const Layer& y = layers[layer + 1];
        add(y.rq.trellis, tr(y.rq));
        add(y.rk.trellis, tr(y.rk));
        add(y.rv.trellis, tr(y.rv));
    }
    if (nr == 0) return;
    hip_ok(hipStreamWaitValue64(xb_warm_stream, const_cast<std::uint64_t*>(flag), seq, hipStreamWaitValueGte, ~std::uint64_t{0}),
           "warm gate");
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, xb_warm_kernel, dim3(160), dim3(256), 0, xb_warm_stream, w);
    hip_ok(hipGetLastError(), "warm kernel");
    ++xb_count[4];
}

// STRIX_MM_XB_WARM_O: the MSA kernels of a decode layer leave memory nearly idle (latency-bound, ~2-4 MB of cache
// reads); the warm stream reads the first MB of the layer's o_proj trellis meanwhile, gated on the end of the q/k/v
// and index projections (so it does not compete with them). Cache state only, as xb_warm.
void Engine::Impl::xb_warm_o(unsigned layer) {
    const mmoe::Exl3& o = layers[layer].ro;
    const std::size_t bytes = std::min(std::size_t{o.input} * o.output * o.bits / 8, std::size_t{xb_warm_o_mb} << 20) & ~std::size_t{15};
    if (o.trellis == nullptr || bytes == 0) return;
    WarmRanges w;
    w.sink = xb_warm_sink;
    w.p[0] = reinterpret_cast<const uint4*>(o.trellis);
    w.n16[0] = bytes / 16;
    hip_ok(hipEventRecord(xb_attn_ev[layer], nullptr), "warm o record");
    hip_ok(hipStreamWaitEvent(xb_warm_stream, xb_attn_ev[layer], 0), "warm o gate");
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, xb_warm_kernel, dim3(160), dim3(256), 0, xb_warm_stream, w);
    hip_ok(hipGetLastError(), "warm o kernel");
    ++xb_warm_o_count;
}

Engine::Impl::Impl(Options o, dist::Communicator& c, const pair::TpBinding* stage)
    : opt([&] {
          if (stage) {
              pair::check_tp_stage(*stage, kLayers, pair::state::decl::minimax.world);
              o.rank = stage->rank;
              o.world = stage->world;
          }
          if (o.world != pair::state::decl::minimax.world || o.rank >= o.world ||
              c.group().rank != o.rank || c.group().world != o.world)
              throw std::invalid_argument("MiniMax needs a matching reference TP group");
          return std::move(o);
      }()),
      resident(stage ? *stage : pair::TpBinding{opt.rank, opt.world, 0, kLayers, false, true}),
      kQLocal(kQ / opt.world), kKVLocal(kKV / opt.world), kIdxLocal(kIdxQ / opt.world), kDenseLocal(kDense / opt.world),
      kExpertLocal(strix::plan::uniform_rank_cut(kExpertI, opt.world)), comm(c), pack(opt.model_dir), lib(pack) {
    // Defaults-on resolver first (mm_defaults.hpp): every default-ON item's value (or its off value under
    // STRIX_MM_BASELINE=1) is in the environment before any switch below is read. The apps call it at start-up.
    defaults::apply();
    pf_msa_q16 = strix::envcfg::flag("STRIX_MM_PF_MSA_Q16", true, strix::EnvFlagMatch::exact);
    // Per-site linear schedule (v8/v9/v10) is opt-in via STRIX_MMX_LINEAR_SCHED=1 (when STRIX_MMX_LINEAR_V is not
    // explicitly set) until an engine-level ABA confirms it is never slower than pinned v4.
    // Exported defaults are noted so later reads record them as default (receipt "set" = user values only).
    const bool linear_v_explicit = strix::envcfg::lookup_unrecorded("STRIX_MMX_LINEAR_V") != nullptr;
    for (const auto& [sw, dv] : {std::pair{"STRIX_MMX_LINEAR_V", "4"}, std::pair{"STRIX_MMX_MOE_WIDE", "2"}})
        if (strix::envcfg::lookup_unrecorded(sw) == nullptr && ::setenv(sw, dv, 0) == 0) strix::envcfg::note_default_export(sw, dv);
    lin_sched_safe = !linear_v_explicit && strix::envcfg::flag("STRIX_MMX_LINEAR_SCHED", false, strix::EnvFlagMatch::exact);
    if (opt.max_rows < kMaxStepRows) throw std::invalid_argument("max_rows < 8");
    if (opt.step_rows < kMaxStepRows || opt.step_rows > std::min(opt.max_rows, exec::kCohortTableMaxRows))
        throw std::invalid_argument("MiniMax step rows exceed the resident workspace");
    moe::opt::set_prefill_mtfit(-1);
    moe::opt::set_prefill_core8(-1);
    moe::opt::set_prefill_pipe(-1);
    moe::opt::set_prefill_pipe_pair(-1);
    moe::opt::set_prefill_tail_stream(-1);
    moe::opt::set_prefill_table_ring(-1);
    moe::opt::set_prefill_gufuse(-1);
    profiling = env_flag("STRIX_MM_PROFILE", false);
    pf_table_stats = profiling || env_flag("STRIX_MM_PF_TABLE_STATS", false);
    const char* staging = ::strix::levers::raw("STRIX_MM_STAGING");
    fused = staging != nullptr && std::string(staging) == "fused";
    shared_first = env_flag("STRIX_MM_SHARED_FIRST", false);
    const char* at = ::strix::levers::raw("STRIX_MM_ATTN");
    attn_fused = at == nullptr || std::string(at) != "off";  // ON by default (measurement: bitwise, ABA x3 never slower); =off
    const auto index_policy = route::resolve_index_projection(strix::envcfg::text("STRIX_MM_INDEX_PROJ"),
                                                             env_flag("STRIX_MM_INDEX_DECODE", true));
    index_attn = index_policy.attn;
    index_tiled = index_policy.tiled;
    index_decode = index_policy.decode;
    index_conc = env_flag("STRIX_MM_INDEX_CONC", true);  // ON (measurement: ids identical, 17/18 in-process block pairs faster, ~-0.2 ms/token); =0
    attend_diet = env_flag("STRIX_MM_ATTEND_DIET", true);  // ON on the N2/W1 sparse >= 8K grids only (t9: exact, 8K 83.9 -> 76.2 us); =0
    attend4_decode = env_flag("STRIX_MM_ATTEND4_DECODE", true);  // ON on the same grids (t12: exact, 8K 78.6 -> 75.2 us); =0
    select_once = env_flag("STRIX_MM_SELECT_ONCE", true);  // ON on sparse calls of >= route::kSelectOnceRows rows (exact, same IDs); =0
    select_short_skip = strix::sparse_select::query_skip_enabled();
    xb_wait = env_flag("STRIX_MM_XB_WAIT", true);         // ON (exchange boundary 0f1d0818: exact, 1K 48.56 -> 44.40 ms/token with the set); =0 disables
    xb_inplace = env_flag("STRIX_MM_XB_INPLACE", true);   // ON (exchange boundary 0f1d0818: exact, 1K 48.56 -> 44.40 ms/token with the set); =0 disables
    xb_prep = env_flag("STRIX_MM_XB_PREP", false);        // OFF (decode: not part of the measured default set)
    xb_pub = env_flag("STRIX_MM_XB_PUBLISH", true);       // ON (exchange boundary 0f1d0818: exact, 1K 48.56 -> 44.40 ms/token with the set); =0 disables; needs XB_INPLACE
    xb_postilp = true;  // mode 2 (LDS-staged partials) ON by default (exchange boundary set); STRIX_MM_XB_POSTILP=0 disables
    if (const char* pi = ::strix::levers::raw("STRIX_MM_XB_POSTILP")) {  // value = mode
        const unsigned m = static_cast<unsigned>(std::strtoul(pi, nullptr, 10));
        xb_postilp = m != 0;
        if (m == 1 || m == 2) xb_postilp_mode = m;
    }
    if (const char* pm = ::strix::levers::raw("STRIX_MM_XB_POSTILP_MODE")) xb_postilp_mode = std::strtoul(pm, nullptr, 10) == 1 ? 1U : 2U;
    if (xb_pub && !mmoe::producer_publish_supported()) {  // default ON falls back with other cores; explicit =1 fails
        if (!defaults::from_defaults("STRIX_MM_XB_PUBLISH"))
            throw std::invalid_argument("STRIX_MM_XB_PUBLISH=1 needs the v4 linear core and the decode MoE overlap form (STRIX_MMX_LINEAR_V=4, MOE defaults)");
        std::printf("STRIX_MM_XB_PUBLISH: default ON needs the v4 linear core and the decode MoE overlap form; off\n");
        xb_pub = false;
    }
    split_policy = defaults::split_frame_policy();  // the one resolution shared with the CLI / serve entry points
    if (const char* wm = ::strix::levers::raw("STRIX_MM_XB_WARM")) xb_warm_mb = static_cast<unsigned>(std::strtoul(wm, nullptr, 10));
    if (const char* wo = ::strix::levers::raw("STRIX_MM_XB_WARM_O")) xb_warm_o_mb = static_cast<unsigned>(std::strtoul(wo, nullptr, 10));
    const char* apf = ::strix::levers::raw("STRIX_MM_ATTN_PREFILL");
    attn_prefill_fused = apf == nullptr || std::string(apf) != "off";  // ON by default (measurement: bitwise, TTFT -5.5 %); =off
    if (const char* rework = ::strix::levers::raw("STRIX_MM_PF_MSA_REWORK")) {
        const std::string mode = rework;
        if (mode != "10" && (mode.size() != 1 || mode[0] < '0' || mode[0] > '9'))
            throw std::invalid_argument("STRIX_MM_PF_MSA_REWORK must be 0..10");
        set_prefill_msa_rework(mode == "10" ? 10U : mode == "9" ? 9U : mode == "8" ? 8U : mode == "7" ? 7U : mode == "6" ? 6U : mode == "5" ? 5U : mode == "4" ? 4U : mode == "3" ? 3U : mode == "2" ? 2U : mode == "1" ? 1U : 0U);
    }
    pf_attend4 = env_flag("STRIX_MM_PF_ATTEND4", true);
    pf_msa_batch = env_flag("STRIX_MM_PF_MSA_BATCH", true);
    pf_headless = env_flag("STRIX_MM_PF_HEADLESS", true);
    if (const char* value = strix::envcfg::text("STRIX_MM_PF_FLASH_KEYS")) {
        const std::string mode(value);
        if (mode != "0" && mode != "1" && mode != "2") throw std::invalid_argument("STRIX_MM_PF_FLASH_KEYS must be 0, 1 or 2");
        pf_flash_keys = static_cast<unsigned>(mode[0] - '0');
    }
    if (const char* value = strix::envcfg::text("STRIX_MM_PF_MSA_RG_ROWS")) {
        const std::string mode(value);
        if (mode != "0" && mode != "auto" && mode != "4" && mode != "8")
            throw std::invalid_argument("STRIX_MM_PF_MSA_RG_ROWS must be auto, 0, 4 or 8");
        pf_rg_rows = mode == "4" ? 4U : mode == "8" ? 8U : 0U;
    }
    pf_dense_mlp = env_flag("STRIX_MM_PF_DENSE_MLP", true);
    pf_dense_tail_fixed = defaults::dense_tail_fixed(strix::envcfg::text);
    if (const char* value = ::strix::levers::raw("STRIX_MM_PF_IDX_CONC")) {
        const std::string mode(value);
        if (mode != "0" && mode != "1" && mode != "2")
            throw std::invalid_argument("STRIX_MM_PF_IDX_CONC must be 0, 1 or 2");
        pf_idx_conc = mode == "2" ? 2 : mode == "1" ? 1 : 0;
    }
    if (const char* value = ::strix::levers::raw("STRIX_MM_PF_KV_TILE"))
        pf_kv_tile = core::trellis_tile::parse(value, "STRIX_MM_PF_KV_TILE");
    if (pf_kv_tile != -1) (void)kv_tile_available();
    pf_idx_tile = env_flag("STRIX_MM_PF_IDX_TILE", false);
    pf_dense_qkv = env_flag("STRIX_MM_PF_DENSE_QKV", true);
    pf_dense_o = env_flag("STRIX_MM_PF_DENSE_O", true);
    if (const char* sm = ::strix::levers::raw("STRIX_MM_PF_MSA_SCRATCH_MB"); sm != nullptr && *sm != '\0') {
        const unsigned long mb = std::strtoul(sm, nullptr, 10);
        if (mb < 64 || mb > 8192) throw std::invalid_argument("STRIX_MM_PF_MSA_SCRATCH_MB must be 64..8192");
        pf_msa_scratch_mb = static_cast<unsigned>(mb);
    }
    if (const char* ir = ::strix::levers::raw("STRIX_MM_PF_IDX_ROWS")) {
        const std::string value(ir);
        if (value != "16" && value != "32" && value != "64")
            throw std::invalid_argument("STRIX_MM_PF_IDX_ROWS must be 16, 32 or 64");
        pf_idx_rows = static_cast<unsigned>(std::strtoul(ir, nullptr, 10));
    }
    const char* lin = ::strix::levers::raw("STRIX_MM_LINEARS");
    linears_loaded = lin == nullptr || std::string(lin) != "off";  // default ON (measurement: bitwise, ABA x3 never slower); =off
    linears_opt = lin == nullptr || std::string(lin) == "opt" || std::string(lin) == "on";  // =load: loaded, switched off
    const char* moe = ::strix::levers::raw("STRIX_MM_MOE");
    moe_opt = moe == nullptr || std::string(moe) != "off";  // default ON (measurement: bitwise, decode -15.5 %, TTFT -10.5 %); =off
    dense_raw_only = linears_loaded && linears_opt && moe_opt && pf_dense_qkv && pf_dense_o && pf_dense_mlp && pf_kv_tile == -1;
    if (!linears_opt || !moe_opt || strix::moe_core::route_tap_active())
        opt.step_rows = kMaxStepRows;
    if (const char* async_mode = ::strix::levers::raw("STRIX_MM_PF_ASYNC_START")) pf_async_start = std::string(async_mode) != "0";
    if (const char* late_fence = ::strix::levers::raw("STRIX_MM_PF_LATE_SRC_FENCE")) pf_late_src_fence = std::string(late_fence) != "0";
    pf_async_min_rows = defaults::pf_async_min_rows(::strix::levers::raw("STRIX_MM_PF_ASYNC_MIN_ROWS"));
    if (pf_async_start) comm.enable_async_start();
    // STRIX_MM_PF_INTERLEAVE: unset / 1 / on = chunk interleave over the module when it is on, else over the
    // communicator (default; measurement: tokens + K/V/IK state + final rows identical, 8K TTFT 40.0 -> 35.4 s, 1K inert);
    // comm = the communicator even with the module loaded; 0 / off = chunk-serial.
    if (const char* il = ::strix::levers::raw("STRIX_MM_PF_INTERLEAVE"); il != nullptr && *il != '\0') {
        const std::string mode(il);
        if (mode == "0" || mode == "off") pf_interleave = false;
        else if (mode != "1" && mode != "on" && mode != "comm") throw std::invalid_argument("STRIX_MM_PF_INTERLEAVE must be 0|off|1|on|comm");
        pf_force_comm = mode == "comm";
    }
    pf_router_batch = env_flag("STRIX_MM_PF_ROUTER_BATCH", true);
    pf_slabs = strix::env_number<unsigned>("STRIX_MM_PFX_SLABS", 0U, 0U, strix::xport::kMaxRowSlabs);
    if (const char* rr = ::strix::levers::raw("STRIX_MM_PF_ROUTER_ROWS"); rr != nullptr && *rr != '\0') {
        const std::string mode(rr);
        if (mode != "4" && mode != "8" && mode != "32") throw std::invalid_argument("STRIX_MM_PF_ROUTER_ROWS must be 4, 8 or 32");
        pf_router_rows = mode == "4" ? 4U : mode == "8" ? 8U : 32U;
    }
    pf_inplace = env_flag("STRIX_MM_PFX_INPLACE", false);
    pf_tx_uncached = env_flag("STRIX_MM_PF_TX_UNCACHED", true);  // ON (measurement: exact, send 0.23 -> 0.002 s); =0
    // Default 4 (was 2): the FAST_I4 slots convert a layer once per group, so a 32K prompt pays 2 instead of
    // 4 conversion episodes per layer (group 4 vs 2: 32K TTFT -5.1 %, bitwise; 8 is not better than 4). The
    // width is clamped to the prompt's chunk count at run time; an explicit value is honoured as given.
    pf_group_explicit = ::strix::levers::raw("STRIX_MM_PF_GROUP") != nullptr && *::strix::levers::raw("STRIX_MM_PF_GROUP") != '\0';
    pf_group = strix::pair::prefill_group::width_from_env(::strix::levers::raw("STRIX_MM_PF_GROUP"), "STRIX_MM_PF_GROUP");
    pf_moe_group = strix::pair::prefill_group::moe_width_from_env(::strix::levers::raw("STRIX_MM_PF_MOE_GROUP"), "STRIX_MM_PF_MOE_GROUP");
    const char* pid = ::strix::levers::raw("STRIX_MM_PREFILL_IDENTITY");
    bind_decode_join(defaults::decode_wire(strix::envcfg::text).format);
    fp32_prefill = route::fp32_profile(pid);
    {
        const auto tier = defaults::profile_resolution(strix::envcfg::text).profile;
        const bool is_baseline = defaults::baseline(strix::envcfg::text) ||
                                 strix::envcfg::parse_flag(strix::envcfg::text("STRIX_BASELINE"), false, strix::EnvFlagMatch::exact);
        wide_batched_decode_allowed = !is_baseline &&
                                      (tier == strix::profile::Name::fast || tier == strix::profile::Name::turbo);
    }
    if (fp32_prefill && (!linears_loaded || !moe_opt)) throw std::invalid_argument("STRIX_MM_PREFILL_IDENTITY=fp32 needs STRIX_MM_LINEARS and STRIX_MM_MOE on");
    // FAST_I4 is opt-in and lossy: EXL3 stays resident, with per-layer conversion into two
    // reusable IU4 buffers during prefill. Decode, including MTP, always reads EXL3.
    i4_shadow = env_flag("STRIX_MMX_FAST_I4_SHADOW", false);
    // FAST identity (lossy): 1 = one-term BF16 operands, 2 = two-term (hi + lo) queries and probabilities, 0 = the
    // exact in-block kernel (default: opt-in, also with the FAST_I4 format, whose INT4 layers amplify the change
    // past the gate). The layer set defaults to the deepest layers (kMsaFlashLayers): the quality gate fails
    // when shallower layers use it, because every later block selection sees the changed activations.
    // One resolver (mm_defaults.cpp prefill_policy): the same values as the effective config, the session-cache
    // identity and the rank agreement; STRIX_MM_FAST_PREFILL=1 selects mode 1 unless the format is fast_i4.
    {
        const auto policy = defaults::prefill_policy(strix::envcfg::text);
        model_fast_i4 = policy.fast_i4;
        w4a4.enabled = policy.rotated_w4a4;
        iu4_layers = policy.iu4_layers;
        // Keep the selection for runtime rework controls; dispatch applies the same guards.
        pf_msa_flash = policy.msa_flash_requested;
        pf_msa_flash_asked = policy.msa_flash_asked;
        pf_msa_flash_layers = strix::core::parse_layer_set(policy.msa_flash_layers.c_str(), 0, kLayers, "STRIX_MM_PF_MSA_FLASH_LAYERS");
        pf_idx_wmma = policy.idx_wmma;
        pf_idx_wmma_asked = policy.idx_wmma_asked;
        pf_idx_wmma_layers = strix::core::parse_layer_set(policy.idx_wmma_layers.c_str(), 0, kLayers, "STRIX_MM_PF_IDX_WMMA_LAYERS");
        if (!policy.note.empty()) std::fprintf(stderr, "minimax fast prefill: %s\n", policy.note.c_str());
        pf_fmt = policy.exchange_fmt;
        if (strix::xport::exchange_block_bits(pf_fmt) != 0)
            std::fprintf(stderr, "TP2 block-scaled prefill exchange: %s\n", policy.exchange_fmt_reason.c_str());
        else if (pf_fmt != strix::xport::ExchangeFormat::f32)
            std::fprintf(stderr, "prefill identity tp2-xchg-%s FAST (TP2 prefill exchange with 16-bit partials: %s)\n",
                         strix::xport::exchange_format_name(pf_fmt), policy.exchange_fmt_reason.c_str());
    }
    if (pf_msa_flash != 0 && defaults::msa_flash_decline_reason(pf_msa_rework != 0, attn_prefill_fused,
                                                              pf_msa_flash_layers.count()) == nullptr)
        std::fprintf(stderr, "prefill identity mm-pf-msa-flash FAST (bf16 WMMA key-split MSA attend, %u-term operands%s, %u layers)\n",
                     pf_msa_flash == 2 ? 2U : 1U, pf_msa_flash == 3 ? ", row groups of 4" : "", pf_msa_flash_layers.count());
    if (pf_idx_wmma)
        std::fprintf(stderr, "prefill identity %s FAST (index projections on the shared FP16 WMMA core, %u layers)\n",
                     defaults::idx_wmma_policy(defaults::prefill_policy(strix::envcfg::text).idx_wmma_layers).c_str(), pf_idx_wmma_layers.count());
    if (i4_shadow && !model_fast_i4)
        throw std::invalid_argument("STRIX_MMX_FAST_I4_SHADOW needs STRIX_MMX_MODEL_FORMAT=fast_i4");
    if (model_fast_i4) {
        const char* base0 = ::strix::levers::raw("STRIX_MM_BASELINE");
        const char* why = nullptr;
        if (!moe_opt) why = "needs the MoE kernels (STRIX_MM_MOE=off refused)";
        else if (fp32_prefill) why = "is a FAST identity (STRIX_MM_PREFILL_IDENTITY=fp32 refused)";
        else if (base0 != nullptr && *base0 != '\0' && std::strcmp(base0, "0") != 0) why = "is a FAST identity (STRIX_MM_BASELINE refused)";
        else if (!mmoe::iu4_built()) why = "needs a build with the IU4 core (strix_tiled_core)";
        if (why != nullptr) throw std::invalid_argument(std::string("STRIX_MMX_MODEL_FORMAT=fast_i4 ") + why);
        i4_scope = fast_i4::scope(::strix::levers::raw("STRIX_MMX_FAST_I4_SCOPE"));
        {
            const char* a8 = ::strix::levers::raw("STRIX_MMX_FAST_I4_A8");
            const std::string_view s = a8 == nullptr ? "" : a8;
            if (s.empty() || s == "0") i4_a8 = 0U;
            else if (s == "gate_up") i4_a8 = 1U;
            else if (s == "down") i4_a8 = 2U;
            else if (s == "all") i4_a8 = 3U;
            else throw std::invalid_argument("STRIX_MMX_FAST_I4_A8 must be 0, gate_up, down or all");
            if (i4_scope != fast_i4::Scope::all) i4_a8 &= 1U;
            const char* al = ::strix::levers::raw("STRIX_MMX_FAST_I4_A8_LAYERS");
            i4_a8_layers = strix::core::parse_layer_set(al == nullptr || al[0] == 0 ? "!" : al, kFirstMoe, kLayers,
                                                        "STRIX_MMX_FAST_I4_A8_LAYERS");
        }
        i4_min_rows = fast_i4::min_rows(::strix::levers::raw("STRIX_MMX_FAST_I4_MIN_ROWS"));
        jit_prefetch = env_flag("STRIX_MMX_FAST_I4_PREFETCH", false);
        jit_stats = env_flag("STRIX_MMX_FAST_I4_STATS", false);
    }
}

LoadReport Engine::Impl::load() {
    const auto t0 = Clock::now();
    const unsigned layouts = route::index_projection_layouts({index_attn, index_tiled, index_decode});
    const auto needs = [layouts](route::IndexLayout layout) { return (layouts & route::index_layout_bit(layout)) != 0; };
    const auto resident_layers = resident.layer_end - resident.layer_begin;
    const auto index_bytes = route::index_weight_bytes(layouts, kHidden, kIdxLocal, 128, resident_layers);
    const auto index_saved = route::index_weight_bytes(route::kAllIndexLayouts, kHidden, kIdxLocal, 128, resident_layers) - index_bytes;
    std::size_t index_free = 0, index_total = 0;
    hip_ok(hipMemGetInfo(&index_free, &index_total), "index weight admission");
    route::admit_index_weights(index_free, index_bytes);
    std::printf("mm rank %u: index weight layouts 0x%x, %llu bytes, saved %.6f GiB\n", opt.rank, layouts,
                static_cast<unsigned long long>(index_bytes), static_cast<double>(index_saved) / 1073741824.0);
    static const char* const kMlp[3] = {"gate_proj", "up_proj", "down_proj"};
    static const char* const kExp[3] = {"w1", "w3", "w2"};
    const std::uint32_t rank = opt.rank;
    auto mlp = [&](Mlp& to, const std::string& pre, const char* const* nm, unsigned inter_local) {
        lib.out_slice_later(to.g, pre + nm[0], rank * inter_local, inter_local);
        lib.out_slice_later(to.u, pre + nm[1], rank * inter_local, inter_local);
        lib.in_slice_later(to.d, pre + nm[2], rank * inter_local, inter_local);
    };
    if (resident.layer_begin == 0U) {
        w_in0 = dupload(pack.floats(kP + "layers.0.input_layernorm.weight"));
        const TensorInfo& e = pack.info(kP + "embed_tokens.weight");
        if (e.dtype != "BF16" || e.bytes != kVocab * kHidden * 2) throw std::runtime_error("unexpected embedding tensor");
        embed = dalloc<std::uint16_t>(kVocab * kHidden);
        lib.upload_raw(kP + "embed_tokens.weight", embed);
    }
    layers.resize(kLayers);
    {   // FAST router product (opt-in): the one resolver's switch and layer set; its layers get FP16 weights below
        const auto rp = defaults::prefill_policy(strix::envcfg::text);
        pf_router_wmma = rp.router_wmma;
        if (pf_router_wmma) {
            pf_router_wmma_layers = strix::core::parse_layer_set(rp.router_wmma_layers.c_str(), 0, kLayers, "STRIX_MM_PF_ROUTER_WMMA_LAYERS");
            std::fprintf(stderr, "prefill identity mm-pf-router-wmma-v1 FAST (router product on the FP16 WMMA core, form %s, layers %s)\n",
                         moe::hip::router_wmma_form(), rp.router_wmma_layers.c_str());
        }
    }
    for (unsigned L = resident.layer_begin; L < resident.layer_end; ++L) {
        Layer& y = layers[L];
        const std::string lp = kP + "layers." + std::to_string(L) + ".", a = lp + "self_attn.", b = lp + "block_sparse_moe.";
        if (!dense_raw_only) {
            lib.out_slice_later(y.q, a + "q_proj", rank * kQLocal, kQLocal);
            lib.out_slice_later(y.k, a + "k_proj", rank * kKVLocal, kKVLocal);
            lib.out_slice_later(y.v, a + "v_proj", rank * kKVLocal, kKVLocal);
            lib.in_slice_later(y.o, a + "o_proj", rank * kQLocal, kQLocal);
        }
        if (linears_loaded) {
            y.rq = lib.raw_out(a + "q_proj", rank * kQLocal, kQLocal);
            y.rk = lib.raw_out(a + "k_proj", rank * kKVLocal, kKVLocal);
            y.rv = lib.raw_out(a + "v_proj", rank * kKVLocal, kKVLocal);
            y.ro = lib.raw_in(a + "o_proj", rank * kQLocal, kQLocal);
        }
        const auto wiq_all = pack.floats(a + "index_q_proj.weight");  // [512][6144]
        const std::vector<float> wiq_mine(wiq_all.begin() + rank * kIdxLocal * kHidden,
                                          wiq_all.begin() + (rank + 1) * kIdxLocal * kHidden);
        const auto wik_rows = pack.floats(a + "index_k_proj.weight");  // [128][6144]
        if (needs(route::IndexLayout::packed))
            y.wip = dupload(strix::minimax::attn::pack_index_proj(wiq_mine.data(), wik_rows.data()));
        if (needs(route::IndexLayout::fp32_transposed) || needs(route::IndexLayout::fp16_transposed) ||
            needs(route::IndexLayout::fp16_block)) {
            const auto wiq_t = transpose_f(wiq_mine, kIdxLocal, kHidden);
            const auto wik_t = transpose_f(wik_rows, 128, kHidden);
            if (needs(route::IndexLayout::fp32_transposed)) {
                y.wiq = dupload(wiq_t);
                y.wik = dupload(wik_t);
            }
            auto to16 = [](const std::vector<float>& f) {  // exact: the values are F16 in the file
                std::vector<_Float16> h16(f.size());
                for (std::size_t i = 0; i < f.size(); ++i) h16[i] = static_cast<_Float16>(f[i]);
                return h16;
            };
            if (needs(route::IndexLayout::fp16_transposed)) {
                y.wiq16 = dupload(to16(wiq_t));
                y.wik16 = dupload(to16(wik_t));
            }
            auto block_major = [](const std::vector<float>& t, std::size_t d, std::size_t n) {  // [d][n] -> [n/32][d][32]
                std::vector<_Float16> b(t.size());
                for (std::size_t ob = 0; ob < n / kDecOut; ++ob)
                    for (std::size_t i = 0; i < d; ++i)
                        for (std::size_t j = 0; j < kDecOut; ++j)
                            b[(ob * d + i) * kDecOut + j] = static_cast<_Float16>(t[i * n + ob * kDecOut + j]);
                return b;
            };
            if (needs(route::IndexLayout::fp16_block)) {
                y.wiq16b = dupload(block_major(wiq_t, kHidden, kIdxLocal));
                y.wik16b = dupload(block_major(wik_t, kHidden, 128));
            }
        }
        const char* names[4] = {"q_norm", "k_norm", "index_q_norm", "index_k_norm"};
        for (int i = 0; i < 4; ++i) y.norm[i] = dupload(pack.floats(a + names[i] + ".weight"));
        y.w_post = dupload(pack.floats(lp + "post_attention_layernorm.weight"));
        y.w_next = dupload(pack.floats(L + 1 < kLayers ? kP + "layers." + std::to_string(L + 1) + ".input_layernorm.weight"
                                                       : kP + "norm.weight"));
        y.moe = L >= kFirstMoe;
        if (!y.moe) {
            if (!dense_raw_only) mlp(y.dense, lp + "mlp.", kMlp, kDenseLocal);
            if (linears_loaded)
                y.rdense = mmoe::ExpertSlices{lib.raw_out(lp + "mlp." + kMlp[0], rank * kDenseLocal, kDenseLocal),
                                              lib.raw_out(lp + "mlp." + kMlp[1], rank * kDenseLocal, kDenseLocal),
                                              lib.raw_in(lp + "mlp." + kMlp[2], rank * kDenseLocal, kDenseLocal)};
        } else {
            y.wr = dupload(pack.floats(b + "gate.weight"));
            y.wb = dupload(pack.floats(b + "e_score_correction_bias"));
            if (pf_router_wmma && pf_router_wmma_layers.test(L)) {  // converted once; the FP32 copy stays (fallback)
                y.wr16.reset(dalloc<std::uint16_t>(std::size_t{kExperts} * kHidden));
                moe::hip::convert_router_f16(y.wr, y.wr16.get(), nullptr);
                hip_ok(hipStreamSynchronize(nullptr), "router f16");
            }
            if (moe_opt) {
                auto raw = [&](const std::string& pre, const char* const* nm) {
                    return mmoe::ExpertSlices{lib.raw_out(pre + nm[0], rank * kExpertLocal, kExpertLocal),
                                              lib.raw_out(pre + nm[1], rank * kExpertLocal, kExpertLocal),
                                              lib.raw_in(pre + nm[2], rank * kExpertLocal, kExpertLocal)};
                };
                y.experts_raw.reserve(kExperts);
                for (unsigned e = 0; e < kExperts; ++e) y.experts_raw.push_back(raw(b + "experts." + std::to_string(e) + ".", kExp));
                y.experts_raw_d = dupload(y.experts_raw);
                y.shared_raw = raw(b + "shared_experts.", kMlp);
            } else {
                y.experts.resize(kExperts);  // sized first: the queued slices fill these elements later
                for (unsigned e = 0; e < kExperts; ++e) mlp(y.experts[e], b + "experts." + std::to_string(e) + ".", kExp, kExpertLocal);
                mlp(y.shared, b + "shared_experts.", kMlp, kExpertLocal);
            }
        }
        // No wait per layer: the next layer's slices are read while this one's are prepared and uploaded.
        if (L % 10 == 9) {
            std::printf("mm rank %u: queued layers 0-%u, %.1f s, %.1f GiB to read, device used %.1f GiB\n", rank, L,
                        secs(t0, Clock::now()), pack.gib_read(), static_cast<double>(device_used_bytes()) / 1073741824.0);
            std::fflush(stdout);
        }
    }
    const std::uint64_t v0 = rank == 0 ? 0 : kVocabPad;
    vn = rank == 0 ? kVocabPad : kVocab - kVocabPad;
    load_sp4_decode();
    load_hybrid_rot_lut(v0);
    const bool head_superseded = hybrid_head && ::strix::weight::hybrid_rot_lut::supersedes(hybrid_head.role);
    if (resident.head && !head_superseded) lib.out_slice_later(head, "language_model.lm_head", v0, vn);
    lib.publish();  // every linear prepared, every raw slice uploaded: the one wait of the load
    hip_ok(hipDeviceSynchronize(), "load head");
    lib.release_staging();
    alloc();
    if (const char* mo = strix::envcfg::text("STRIX_MM_MOMENTS_OUT"); mo != nullptr && *mo != '\0' && opt.rank == 0)
        mom_tap = std::make_unique<sp4attn::MomentTap>(mo, kP, kLayers, kHidden);
    require_invariant_dense();  // reject an unexecutable identity before receipts or inference
    if (model_fast_i4 && !resident.grouped) setup_fast_i4();
    if (w4a4.enabled && moe_opt) setup_w4a4();
    route_levers();  // shared route receipt: requested vs effective, part of the rank fingerprint
    LoadReport r;
    r.seconds = secs(t0, Clock::now());
    r.gib_read = pack.gib_read();
    r.device_gib = static_cast<double>(device_used_bytes()) / 1073741824.0;
    r.direct_io = env_flag("STRIX_MM_LOAD_DIRECT", true);
    r.index_weight_bytes = index_bytes;
    r.index_weight_saved_bytes = index_saved;
    index_layouts_loaded = layouts;
    index_weights_ready = true;
    return r;
}

// STRIX_MOE_EXPERT_GEMM=w4a4: the resident step tables of every layer the model's [moe.a4_policy] keeps at A4, and the
// pass buffers, at load. Same tables and bits as the former first-use build inside the prefill (one build per layer and
// bank, the same rule); the first prompt no longer runs the step search (a synchronous device search) in its prefill.
void Engine::Impl::setup_w4a4() {
    const auto t0 = Clock::now();
    auto& st = w4a4_state;
    if (!st.pass.ready()) hip_ok(st.pass.create(opt.max_rows, kExpertLocal), "w4a4 buffers");
    unsigned built = 0;
    for (unsigned L = kFirstMoe; L < kLayers; ++L) {
        const Layer& y = layers[L];
        if (!w4a4.layer(L) || !y.moe) continue;
        (void)w4a4_layer(st.routed, L, y.experts_raw.data(), kExperts);
        (void)w4a4_layer(st.shared, L, &y.shared_raw, 1U);
        ++built;
    }
    std::printf("mm rank %u: w4a4 (identity %s): step tables of %u layers built at load in %.2f s\n", opt.rank,
                defaults::kRotatedW4a4Identity, built, secs(t0, Clock::now()));
    setup_w4a4_cache(built);
}

// STRIX_MM_W4A4_CACHE_LAYERS (opt-in, default 0 = off; N or auto): keep the encoded codes of up to N A4 layers resident
// (exl3_rot::Pass slots, routed + shared bank), primed here in ascending layer order, so their passes never encode again
// (every prompt and turn after load). Bounded by the free device memory less a reserve (STRIX_MM_W4A4_CACHE_RESERVE, bytes;
// default exl3_rot::cache_reserve_default: an eighth of the device memory, at least 4 GiB). Fail closed: an allocation
// failure frees every slot and the passes keep the one layer scratch. Same bits: a slot holds the bytes the scratch would.
void Engine::Impl::setup_w4a4_cache(unsigned candidates) {
    namespace er = strix::moe_core::exl3_rot;
    const char* raw = strix::envcfg::text("STRIX_MM_W4A4_CACHE_LAYERS");
    const er::CacheRequest req = er::parse_cache_layers(raw);
    if (!req.ok) throw std::invalid_argument("STRIX_MM_W4A4_CACHE_LAYERS must be 0, a layer count up to 4096, or auto");
    if (req.layers == 0U || candidates == 0U) return;
    auto& st = w4a4_state;
    const auto t0 = Clock::now();
    std::size_t free_b = 0, total_b = 0;
    hip_ok(hipMemGetInfo(&free_b, &total_b), "w4a4 code cache memory");
    const std::uint64_t reserve = strix::env_bytes("STRIX_MM_W4A4_CACHE_RESERVE", er::cache_reserve_default(total_b));
    const std::size_t per_layer = st.pass.slot_bytes();
    const unsigned slots = er::cache_slots(req.layers, candidates, per_layer, free_b, reserve);
    const char* state = slots == 0U ? "no headroom: single-layer scratch" : "resident";
    if (slots != 0U && st.pass.reserve_slots(slots) != hipSuccess) {
        state = "allocation failed: single-layer scratch";
    } else if (slots != 0U) {
        unsigned primed = 0;
        for (unsigned L = kFirstMoe; L < kLayers && primed < slots; ++L) {
            const Layer& y = layers[L];
            if (!w4a4.layer(L) || !y.moe) continue;
            const auto& routed_l = w4a4_layer(st.routed, L, y.experts_raw.data(), kExperts);
            const auto& shared_l = w4a4_layer(st.shared, L, &y.shared_raw, 1U);
            hip_ok(st.pass.encode(routed_l, shared_l, nullptr), "w4a4 code cache prime");
            ++primed;
        }
        hip_ok(hipStreamSynchronize(nullptr), "w4a4 code cache prime");
    }
    const double gib = 1073741824.0;
    std::printf("mm rank %u: w4a4 code cache: requested %s, %u of %u A4 layers resident (%.3f GiB per layer, free %.1f GiB, "
                "reserve %.1f GiB), primed in %.2f s: %s\n",
                opt.rank, req.layers == er::kCacheAuto ? "auto" : raw, st.pass.slots_used(), candidates,
                static_cast<double>(per_layer) / gib, static_cast<double>(free_b) / gib, static_cast<double>(reserve) / gib,
                secs(t0, Clock::now()), state);
}

// Allocate once, after the ordinary context/slots/workspace. Allocation failure is fatal;
// FAST_I4 never reduces context, slots or the EXL3 model to fit its two reusable packs.
void Engine::Impl::setup_fast_i4() {
    for (unsigned L = kFirstMoe; L < kLayers; ++L) {
        Layer& y = layers[L];
        hip_ok(hipMalloc(&y.i4src_base, mmoe::i4_source_bytes()), "fast_i4 source tables");
        y.i4src = mmoe::i4_source_build(y.experts_raw.data(), y.shared_raw, y.i4src_base);
        if (jit_stats) {
            auto& t = jit_timing[L];
            for (hipEvent_t* ev : {&t.convert0, &t.convert1, &t.moe0, &t.moe1})
                hip_ok(hipEventCreate(ev), "fast_i4 timing event");
        }
    }
    const std::size_t pk = mmoe::i4_slot_bytes();
    for (auto& j : jit) {
        hip_ok(hipMalloc(&j.pack, pk), "fast_i4 layer slot");
        j.weights = mmoe::i4_slot_view(j.pack);
        for (hipEvent_t* ev : {&j.ready, &j.free})
            hip_ok(hipEventCreateWithFlags(ev, hipEventDisableTiming), "fast_i4 slot event");
        hip_ok(hipEventRecord(j.free, nullptr), "fast_i4 initial slot free");
    }
    if (jit_prefetch) hip_ok(hipStreamCreateWithFlags(&jit_stream, hipStreamNonBlocking), "fast_i4 prefetch stream");
    std::printf("mm rank %u: fast_i4 (identity minimax-fast-i4, lossy): %zu reusable IU4 layer slots, "
                "%.3f GiB (%zu bytes) including slot tables; source tables %.3f MiB; prefill workspace %.3f GiB; "
                "scope %s, prefetch %u, EXL3 layers %u, min rows %zu; context %zu x %zu slots unchanged; decode EXL3\n", opt.rank,
                jit.size(), static_cast<double>(jit.size() * pk) / 1073741824.0, jit.size() * pk,
                static_cast<double>((kLayers - kFirstMoe) * mmoe::i4_source_bytes()) / 1048576.0,
                static_cast<double>(pf_ws_bytes) / 1073741824.0,
                i4_scope == fast_i4::Scope::all ? "all" : "gate_up", jit_prefetch ? 1U : 0U,
                kLayers - kFirstMoe - iu4_layers.count(), i4_min_rows,
                static_cast<std::size_t>(opt.capacity), static_cast<std::size_t>(opt.slots));
    std::printf("mm rank %u: %s\n", opt.rank, strix::lowprec::iu4::describe(defaults::kIu4ModelFormat).c_str());
    std::fflush(stdout);
}

void Engine::Impl::route_levers() const {
    namespace rr = strix::route;
    rr::set_engine("minimax");
    rr::set_rank(static_cast<int>(opt.rank));
    const char* order_asked = strix::envcfg::text("STRIX_MMX_PF_ORDER");
    const bool invariant = mmoe::prefill_moe_order().invariant();
    rr::numerical_variant("minimax.moe_prefill_order", order_asked ? order_asked : "default",
                          invariant ? "invariant" : "adaptive", "adaptive");
    const char* asked = strix::envcfg::text("STRIX_MMX_MODEL_FORMAT");
    if (asked == nullptr || *asked == 0) asked = strix::envcfg::text("STRIX_MM_IU4_LAYERS");
    // Use the same resolved policies as the dispatch sites (including the IU4 override).
    const bool iu4 = model_fast_i4 && mmoe::prefill_iu4();
    const auto mask = [](const auto& layers, unsigned first) {
        std::string value;
        for (unsigned L = first; L < kLayers; ++L) value += layers.test(L) ? '1' : '0';
        return value;
    };
    std::string effective = "exl3";
    if (w4a4.enabled) {
        asked = "w4a4";
        effective = defaults::kRotatedW4a4Identity;
    } else if (iu4) {
        effective = std::string("iu4:") + (i4_scope == fast_i4::Scope::all ? "all" : "gate_up") + ":min_rows=" + std::to_string(i4_min_rows) +
                    ":a8=" + std::to_string(i4_a8) + ":exl3_layers=";
        for (unsigned L = kFirstMoe; L < kLayers; ++L) effective += iu4_layers.test(L) ? '0' : '1';
        if (i4_a8) effective += ":a8_layers=" + mask(i4_a8_layers, kFirstMoe);
    }
    rr::lever("minimax.moe_prefill_format", asked != nullptr && *asked != 0 ? asked : "default", effective,
              iu4 || w4a4.enabled ? rr::Reason::selected : rr::Reason::disabled);
    const unsigned flash = defaults::msa_flash_decline_reason(pf_msa_rework != 0, attn_prefill_fused,
                                                             pf_msa_flash_layers.count()) == nullptr ? pf_msa_flash : 0U;
    rr::lever("minimax.msa_flash", pf_msa_flash_asked,
              std::to_string(flash) + (flash ? ":layers=" + mask(pf_msa_flash_layers, 0) : ""),
              flash ? rr::Reason::selected : rr::Reason::disabled);
    const bool index_wmma = pf_idx_wmma && !fp32_prefill &&
        route::index_projection_route({index_attn, index_tiled, index_decode}, 9) == route::IndexLayout::packed;
    rr::lever("minimax.index_proj_wmma", pf_idx_wmma_asked,
              index_wmma ? "1:layers=" + mask(pf_idx_wmma_layers, 0) : std::string("0"),
              index_wmma ? rr::Reason::selected : rr::Reason::disabled);
    rr::lever("minimax.prefill_identity", fp32_prefill ? "fp32" : "default", fp32_prefill ? "fp32" : "default");
    {  // requested 0 | 1 (validated at startup by defaults::decode_wire); effective: the bound join format
        const int wire_asked = strix::envcfg::choice("STRIX_MM_DECODE_WIRE_BF16", {"0", "1"}, -1);
        const std::string wire_id = decode_fmt == strix::xport::ExchangeFormat::f32
                                        ? std::string("f32")
                                        : decode_fmt == strix::xport::ExchangeFormat::i8b64
                                              ? std::string(defaults::kDecodeWireInt8Identity)
                                              : std::string(defaults::kDecodeWireIdentity);
        rr::numerical_variant("minimax.decode_wire_bf16", wire_asked < 0 ? "default" : wire_asked == 0 ? "0" : "1",
                              wire_id, "f32");
    }
    {  // shared TP2 exchange format (one resolver: defaults::prefill_policy)
        const char* xfmt = defaults::prefill_wire_request(strix::envcfg::text);  // either switch, as resolved
        rr::lever("minimax.tp2_exchange_fmt", xfmt != nullptr && *xfmt != 0 ? xfmt : "default", strix::xport::exchange_format_name(pf_fmt),
                  pf_fmt != strix::xport::ExchangeFormat::f32 ? rr::Reason::selected : rr::Reason::disabled);
    }
    {   // Linear K order of the prefill MoE + dense v4 linears (STRIX_MMX_PF_ORDER): a bit-changing contract, so the
        // gate witnesses it as a FAST layer set over every layer (onset 0).
        const char* order = strix::envcfg::text("STRIX_MMX_PF_ORDER");
        const bool inv = mmoe::prefill_order_invariant();
        rr::lever("minimax.linear_order", order != nullptr && *order != 0 ? order : "default",
                  inv ? std::string("invariant:") + defaults::invariant_order_id(strix::envcfg::text) : "adaptive:not-batch-invariant",
                  inv ? rr::Reason::selected : rr::Reason::disabled);
    }
    rr::lever("minimax.moe_kernels", moe_opt ? "1" : "0", moe_opt ? "1" : "0");
    if (const auto& hy_req = ::strix::weight::hybrid_rot_lut::process_request();
        (resident.head && hy_req.on()) || static_cast<bool>(hybrid_head)) {
        rr::lever("minimax.hybrid_rot_lut_head", hy_req.on() ? "pack" : "off", hybrid_head_identity(),
                  hybrid_head ? rr::Reason::selected : rr::Reason::assets);
    }
}

void Engine::Impl::alloc() {
    const std::size_t T = opt.max_rows, C = opt.capacity;
    h = dalloc<float>(T * kHidden);
    hn = dalloc<float>(T * kHidden);
    q = dalloc<float>(T * kQLocal);
    k = dalloc<float>(T * kKVLocal);
    v = dalloc<float>(T * kKVLocal);
    iq = dalloc<float>(T * kIdxLocal);
    ik = dalloc<float>(T * 128);
    attn = dalloc<float>(T * kQLocal);
    big1 = dalloc<float>(T * kDenseLocal);
    big2 = dalloc<float>(T * kDenseLocal);
    xe = dalloc<float>(T * kHidden);
    xs = dalloc<float>(T * kHidden);
    hip_ok(hipStreamCreateWithFlags(&route_stream, hipStreamNonBlocking), "route stream");
    hip_ok(hipStreamCreateWithFlags(&idx_side, hipStreamNonBlocking), "index stream");
    hip_ok(hipStreamCreateWithFlags(&xb_warm_stream, hipStreamNonBlocking), "warm stream");  // STRIX_MM_XB_WARM
    if (const char* pq = ::strix::envcfg::lookup_unrecorded("STRIX_MM_PROBE_HW_QUEUES"); pq != nullptr && std::atoi(pq) != 0) {
        const auto probe = strix::hip::core::probe_streams_concurrent(route_stream, idx_side);
        std::fprintf(stderr, "minimax %s\n", probe.summary().c_str());
    }
    hip_ok(hipMalloc(&xb_warm_sink, 4096 * sizeof(unsigned)), "warm sink");
    // one fork/join pair per layer: re-recorded only in the next step, after its host synchronization
    idx_fork.resize(kLayers);
    idx_join.resize(kLayers);
    for (unsigned l = 0; l < kLayers; ++l) {
        hip_ok(hipEventCreateWithFlags(&idx_fork[l], hipEventDisableTiming), "index fork event");
        hip_ok(hipEventCreateWithFlags(&idx_join[l], hipEventDisableTiming), "index join event");
    }
    xb_attn_ev.resize(kLayers);  // STRIX_MM_XB_WARM_O: same lifetime rule as the index fork/join pairs
    for (unsigned l = 0; l < kLayers; ++l) hip_ok(hipEventCreateWithFlags(&xb_attn_ev[l], hipEventDisableTiming), "warm o event");
    // Distinct events for every pending chunk/layer. A later group can reuse
    // these slots: each call joins before any shared iq/ik scratch is reused.
    pf_idx_fork.resize(std::size_t{pf_group} * kLayers);
    pf_idx_join.resize(pf_idx_fork.size());
    for (std::size_t i = 0; i < pf_idx_fork.size(); ++i) {
        hip_ok(hipEventCreateWithFlags(&pf_idx_fork[i], hipEventDisableTiming), "prefill index fork");
        hip_ok(hipEventCreateWithFlags(&pf_idx_join[i], hipEventDisableTiming), "prefill index join");
    }
    pf_idx_fork_device.resize(pf_idx_fork.size());
    pf_idx_join_device.resize(pf_idx_fork.size());
    for (std::size_t i = 0; i < pf_idx_fork_device.size(); ++i) {
        const unsigned flags = hipEventDisableTiming | hipEventDisableSystemFence;
        hip_ok(hipEventCreateWithFlags(&pf_idx_fork_device[i], flags), "prefill index device fork");
        hip_ok(hipEventCreateWithFlags(&pf_idx_join_device[i], flags), "prefill index device join");
    }
    {
        const std::size_t tab = std::size_t{kLayers} * 3 * kMaxStepRows * decode_table_tiles();
        hip_ok(hipHostMalloc(reinterpret_cast<void**>(&cache_tab_h), tab * sizeof(void*), hipHostMallocDefault), "cache table");
        cache_tab_d = dalloc<std::uint16_t*>(tab);
        ticket = dalloc<std::uint32_t>(16 * 2 * 4);
        hip_ok(hipMemset(ticket, 0, 16 * 2 * 4 * 4), "ticket");
        // one [layer][3] table per member of a multi-slot prefill unit (member 0: the single-slot table)
        hip_ok(hipHostMalloc(reinterpret_cast<void**>(&pf_tab_h), std::size_t{kPfGroupMax} * kLayers * 3 * sizeof(void*), hipHostMallocDefault), "prefill table");
        pf_tab_d = dalloc<std::uint16_t*>(std::size_t{kPfGroupMax} * kLayers * 3);
        pf_heads_d = dalloc<float>(std::size_t{kMaxStepRows} * kHidden);
        step_rope = dalloc<msa::RopeRow>(opt.step_rows);
        out_ids_d = dalloc<std::uint32_t>(opt.step_rows);
        step_pos = dalloc<std::uint64_t>(opt.step_rows);
        trace_ids_d = dalloc<std::uint32_t>(std::size_t{kLayers} * opt.step_rows * kTopE);
        hip_ok(hipMemset(trace_ids_d, 0, std::size_t{kLayers} * opt.step_rows * kTopE * 4), "trace ids");
        hip_ok(hipHostMalloc(reinterpret_cast<void**>(&trace_ids_h), std::size_t{kLayers} * opt.step_rows * kTopE * 4,
                             hipHostMallocDefault), "trace ids host");
    }
    if (linears_loaded) {  // the largest call shape of each site (q+k+v, o, dense gate+up, dense down)
        const Layer& y0 = layers[resident.layer_begin];
        const mmoe::LinearJob qkv[3] = {{y0.rq, hn, kHidden, q, kQLocal}, {y0.rk, hn, kHidden, k, kKVLocal},
                                        {y0.rv, hn, kHidden, v, kKVLocal}};
        const mmoe::LinearJob o1{y0.ro, attn, kQLocal, part, kHidden};
        const mmoe::LinearJob gu[2] = {{y0.rdense.gate, hn, kHidden, big1, kDenseLocal}, {y0.rdense.up, hn, kHidden, big2, kDenseLocal}};
        const mmoe::LinearJob dn{y0.rdense.down, big1, kDenseLocal, part, kHidden};
        std::size_t wb = std::max(mmoe::linear_workspace_bytes(qkv, 3), mmoe::linear_workspace_bytes(&o1, 1));
        if (!y0.moe) wb = std::max({wb, mmoe::linear_workspace_bytes(gu, 2), mmoe::linear_workspace_bytes(&dn, 1)});
        hip_ok(hipMalloc(&lin_ws, wb), "linear workspace");
        hip_ok(hipMemset(lin_ws, 0, wb), "linear workspace");
    }
    if (pf != nullptr && pf->options().depth < pf_group) {
        if (pf_group_explicit)
            throw std::invalid_argument("STRIX_MM_PFX_DEPTH must be >= STRIX_MM_PF_GROUP (slot reuse of the interleaved schedule)");
        // The default width follows a narrower explicit exchange depth (one TX / RX slot per interleaved chunk).
        pf_group = strix::pair::prefill_group::width_for_depth(pf_group, pf->options().depth);
        std::fprintf(stderr, "mm rank %u: prefill group width %u (STRIX_MM_PFX_DEPTH)\n", static_cast<unsigned>(opt.rank), pf_group);
    }
    const bool have_pf_group = pf != nullptr || pf_comm_interleave;
    strix::pair::prefill_group::MoeWorkspaces pf_workspaces{};
    if (have_pf_group) {
        pf_slots_rows = strix::envcfg::number<std::uint32_t>("STRIX_MM_PF_SLOTS_ROWS", pf_slots_rows);
        pf_workspaces = strix::pair::prefill_group::moe_workspaces(
            moe_opt, opt.slots, pf_group, pf_moe_group, pf_slots_rows, opt.max_rows);
        pf_moe_cap = pf_workspaces.prompt_width;
        pf_sws_rows = pf_workspaces.slot_rows;
    }
    if (moe_opt) {
        const std::size_t wb = mmoe::moe_workspace_bytes();
        hip_ok(hipMalloc(&moe_ws.base, wb), "moe workspace");
        hip_ok(hipMemset(moe_ws.base, 0, wb), "moe workspace");
        pf_ws_bytes = mmoe::prefill_moe_workspace_bound(opt.max_rows);
        if (model_fast_i4) pf_ws_bytes += mmoe::kI4GroupTableBytes;  // IU4 groups beside gate_up EXL3 down items
        // When no long-prompt group workspace is allocated, size pf_ws to cover multi-slot pf_sws so both alias one
        // single device buffer (same default stream, never concurrent; saves ~2.10 GiB/rank).
        if (have_pf_group && pf_moe_cap <= 1 && pf_sws_rows != 0)
            pf_ws_bytes = std::max(pf_ws_bytes, mmoe::prefill_moe_group_workspace_bound(pf_sws_rows));
        hip_ok(hipMalloc(&pf_ws, pf_ws_bytes), "prefill moe workspace");
        if (i4_shadow) {
            i4_shadow_outputs = dalloc<float>(2U * T * kHidden);
            i4_shadow_sums = dalloc<float>(4);
        }
    }
    if (pf_idx_wmma) {  // x16 tiles of the FAST index projections: one chunk (max_rows rows) at a time
        pf_idx_xt_rows = opt.max_rows;
        pf_idx_xt = dalloc<_Float16>(pf_idx_xt_rows * kHidden);
    }
    hip_ok(hipEventCreateWithFlags(&routes_ready, hipEventDisableTiming), "route event");
    hip_ok(hipEventCreateWithFlags(&tab_free, hipEventDisableTiming), "cache table event");
    if (step_event) hip_ok(hipEventCreateWithFlags(&warm_done, hipEventDisableTiming), "warm completion");
    hip_ok(hipEventCreateWithFlags(&tok_free, hipEventDisableTiming), "token staging event");
    if (fp32_prefill) {  // FP32 identity workspaces: expert pairs (T x 4 rows) at the widest site
        const std::size_t pairs = T * kTopE;
        f32_xt = dalloc<float>(pairs * kHidden);
        f32_raw = dalloc<float>(pairs * kHidden);
        f32_g = dalloc<float>(pairs * kExpertLocal);
        f32_u = dalloc<float>(pairs * kExpertLocal);
        f32_ye = dalloc<float>(pairs * kHidden);
        hip_ok(hipHostMalloc(reinterpret_cast<void**>(&f32_jobs_h), kF32JobRing * sizeof(rtxpf::F32Job), hipHostMallocDefault), "fp32 jobs");
        f32_jobs_d = dalloc<rtxpf::F32Job>(kF32JobRing);
        hip_ok(hipHostMalloc(reinterpret_cast<void**>(&f32_map_h), 3 * pairs * 4, hipHostMallocDefault), "fp32 maps");
        f32_map_d = dalloc<std::uint32_t>(3 * pairs);
    }
    ye = dalloc<float>(T * kHidden);
    sav_h = dalloc<float>(std::size_t{opt.step_rows} * kHidden);
    sav_hn = dalloc<float>(std::size_t{opt.step_rows} * kHidden);
    sav_taps = dalloc<float>(std::size_t{opt.step_rows} * 5 * kHidden);
    route_d = dalloc<std::uint32_t>(2 * T * kTopE);
    pack_d = dalloc<std::uint32_t>(2 * T * kTopE);
    hip_ok(hipHostMalloc(reinterpret_cast<void**>(&route_h), 2 * T * kTopE * 4, hipHostMallocDefault), "route host");
    hip_ok(hipHostMalloc(reinterpret_cast<void**>(&pack_h), 2 * T * kTopE * 4, hipHostMallocDefault), "pack host");
    ids_d = route_d;
    wts4_d = reinterpret_cast<float*>(route_d + T * kTopE);
    router_scratch = dalloc<float>(moe::hip::router_tiled_scratch_floats(static_cast<std::uint32_t>(T)));  // any router form can be selected later
    if (pf_router_wmma) {
        router_flags.reset(dalloc<std::uint32_t>(T));
        hip_ok(hipMemset(router_flags.get(), 0, T * sizeof(std::uint32_t)), "router flags");
    }
    part = dalloc<float>(T * kHidden);
    remote = dalloc<float>(T * kHidden);
    if (have_pf_group) {  // at start-up: no multi-GB allocation inside a prefill (KFD queue eviction)
        if (pf_moe_cap > 1) {
            pf_gws_bytes = mmoe::prefill_moe_group_workspace_bound(static_cast<std::uint32_t>(pf_moe_cap * T));
            hip_ok(hipMalloc(&pf_gws, pf_gws_bytes), "prefill group moe workspace");
            std::fprintf(stderr, "mm rank %u: prefill MoE sub-group width up to %u (workspace %.2f GiB)\n",
                         static_cast<unsigned>(opt.rank), pf_moe_cap, static_cast<double>(pf_gws_bytes) / 1073741824.0);
        }
        if (pf_sws_rows) {
            pf_sws_bytes = mmoe::prefill_moe_group_workspace_bound(pf_sws_rows);
            const char* alias_note = "";
            if (pf_gws != nullptr && pf_gws_bytes >= pf_sws_bytes) {
                pf_sws = pf_gws;  // the long-prompt workspace already covers it (same stream, never concurrent)
                pf_sws_bytes = pf_gws_bytes;
                alias_note = ", aliased with pf_gws";
            } else if (pf_ws != nullptr && pf_ws_bytes >= pf_sws_bytes) {
                pf_sws = pf_ws;  // single-chunk prefill workspace already covers it (same stream, never concurrent)
                pf_sws_bytes = pf_ws_bytes;
                alias_note = ", aliased with pf_ws";
            } else {
                hip_ok(hipMalloc(&pf_sws, pf_sws_bytes), "prefill multi-slot moe workspace");
            }
            std::fprintf(stderr, "mm rank %u: multi-slot prefill MoE group up to %u rows (workspace %.2f GiB%s)\n",
                         static_cast<unsigned>(opt.rank), pf_sws_rows, static_cast<double>(pf_sws_bytes) / 1073741824.0, alias_note);
        }
        for (unsigned g = 1; g < pf_group; ++g) {
            if (pf_workspaces.separate_routes()) grp_route.push_back(dalloc<std::uint32_t>(2 * T * kTopE));
            grp_h.push_back(dalloc<float>(T * kHidden));
            grp_hn.push_back(dalloc<float>(T * kHidden));
            if (pf_comm_interleave) {
                grp_part.push_back(dalloc<float>(T * kHidden));
                grp_remote.push_back(dalloc<float>(T * kHidden));
            } else if (pf_fmt != strix::xport::ExchangeFormat::f32) {  // packed exchange: each member's FP32 partial
                grp_part.push_back(dalloc<float>(T * kHidden));
            }
        }
        // f16 exchange on the module path: the communicator backend's member partials (allocated by default) or
        // the ones above are the grouped producers' FP32 outputs; the module path never reads them otherwise.
        pf_packed_ready = pf_fmt != strix::xport::ExchangeFormat::f32 && grp_part.size() + 1 >= pf_group;
    }
    for (auto& bank : pf_fences) {
        for (unsigned c = 0; c < pf_group; ++c) {
            hip_ok(hipEventCreateWithFlags(&bank.last_r_use[c], hipEventDisableTiming), "prefill destination event");
            hip_ok(hipEventCreateWithFlags(&bank.p_free[c], hipEventDisableTiming), "prefill source event");
            hip_ok(hipEventRecord(bank.last_r_use[c], nullptr), "prefill initial destination lifetime");
        }
    }
    for (unsigned plane = 0; plane < cache.size(); ++plane)
        cache[plane] = dalloc<std::uint16_t>(kv::plane_offset(plane, opt.slots, 0, opt.capacity));
    const auto max_blocks = msa::block_count(C);
    // MSA scratch for up to 16 rows per call (fused prefill windows; decode uses <= 8)
    scores = dalloc<float>(16ULL * 2 * max_blocks);
    idx = dalloc<std::uint32_t>(16ULL * 2 * msa::kTopK);
    cnt = dalloc<std::uint32_t>(16ULL * 2);
    partial = dalloc<float>(16ULL * 32 * msa::kMaxChunks * 130);
    {
        const std::size_t per_window = mfused::prefill_window_bytes(static_cast<std::uint32_t>(max_blocks));
        // STRIX_MM_PF_MSA_SCRATCH_MB (default 1152: every window of a 4096-row piece in one batch; =512 the former cap).
        // Windows are independent, so the batch size changes only launches, never bits. Below 4 GiB of headroom
        // after the request the former 512 MiB cap is kept.
        constexpr std::size_t former = 512ULL * 1024 * 1024;
        std::size_t limit = std::size_t{pf_msa_scratch_mb} * 1024 * 1024;
        if (limit > former) {
            std::size_t free_b = 0, total_b = 0;
            if (hipMemGetInfo(&free_b, &total_b) != hipSuccess || free_b < limit + (4ULL << 30)) {
                std::fprintf(stderr, "prefill MSA scratch: %u MiB requested, keeping 512 MiB (device headroom)\n", pf_msa_scratch_mb);
                limit = former;
            }
        }
        const std::size_t wanted = (std::size_t{opt.max_rows} + 15) / 16;
        if (per_window > limit) throw std::invalid_argument("prefill MSA scratch window exceeds the scratch cap");
        pf_msa_windows = static_cast<unsigned>(std::min(wanted, limit / per_window));
        const std::size_t scratch_rows = std::size_t{pf_msa_windows} * 16;
        pf_scores = dalloc<float>(scratch_rows * 2 * max_blocks);
        pf_idx = dalloc<std::uint32_t>(scratch_rows * 2 * msa::kTopK);
        pf_cnt = dalloc<std::uint32_t>(scratch_rows * 2);
        pf_partial = dalloc<float>(scratch_rows * 32 * msa::kMaxChunks * 130);
        pf_ticket = dalloc<std::uint32_t>(scratch_rows * 2 * 4);
        hip_ok(hipMemset(pf_ticket, 0, scratch_rows * 2 * 4 * sizeof(std::uint32_t)), "prefill MSA tickets");
        std::fprintf(stderr, "prefill MSA scratch: %zu bytes, %u windows (%zu requested)\n",
                     per_window * pf_msa_windows, pf_msa_windows, wanted);
    }
    if (env_flag("STRIX_MM_PF_TIMELINE", false))
        timeline = std::make_unique<PrefillTimeline>(opt.capacity, opt.max_rows, kLayers, pf_msa_windows, pf_slabs);
    logits = dalloc<float>(std::max<std::size_t>(kGatherRows, opt.step_rows) * kVocabPad);
    rows_d = dalloc<std::uint32_t>(T);
    tok_d = dalloc<std::uint32_t>(T);
    hip_ok(hipHostMalloc(reinterpret_cast<void**>(&tok_h), T * sizeof(std::uint32_t), hipHostMallocDefault), "token staging");
    am_local = dalloc<std::uint32_t>(2U * opt.step_rows);
    am_remote = dalloc<std::uint32_t>(2U * opt.step_rows);
    ctl_local = dalloc<std::uint8_t>(kControlBytes);
    ctl_remote = dalloc<std::uint8_t>(kControlBytes);
    std::vector<msa::RopeRow> rope(C);
    std::vector<std::uint64_t> pos(C);
    for (std::size_t t = 0; t < C; ++t) {
        pos[t] = t;
        rope[t] = msa::rope_row(t, msa::kRopeTheta);
    }
    d_rope = dupload(rope);
    d_pos = dupload(pos);
    hip_ok(hipDeviceSynchronize(), "alloc");
    reserve_workspace();
}

// Lib::mm's workspace for every distinct linear shape (outputs, inputs, bits) at every row count a call can have
// (1..max_rows; the head up to G4's gather chunk), queried on the real activation buffers (review finding: the first
// long prompt after start-up no longer synchronises the device to free / allocate a larger workspace).
void Engine::Impl::reserve_workspace(unsigned bound_rows) {
    const auto t0 = Clock::now();
    const std::uint64_t T = bound_rows == 0 ? opt.max_rows : bound_rows;
    const auto in_of = [&](std::uint64_t cols) -> float* {
        return cols == kHidden ? hn : cols == kQLocal ? attn : cols <= kDenseLocal ? big1 : nullptr;
    };
    const auto out_of = [&](std::uint64_t rows) -> float* {
        return rows == kHidden ? part : rows == kQLocal ? q : rows == kKVLocal ? k : rows <= kDenseLocal ? big2 : nullptr;
    };
    std::vector<std::array<std::uint64_t, 3>> seen;
    std::uint64_t most = 0;
    std::size_t shapes = 0;
    const auto add = [&](const Lin& l, float* in, float* out, std::uint64_t t_max) {
        if (l.w == nullptr || in == nullptr || out == nullptr || t_max == 0) return;
        const std::array<std::uint64_t, 3> key{l.rows, l.cols, l.bits};
        if (std::find(seen.begin(), seen.end(), key) != seen.end()) return;
        seen.push_back(key);
        ++shapes;
        most = std::max(most, lib.workspace_bound(l, in, out, t_max));
    };
    const auto add_mlp = [&](const Mlp& m) {
        add(m.g, in_of(m.g.cols), out_of(m.g.rows), T);
        add(m.u, in_of(m.u.cols), out_of(m.u.rows), T);
        add(m.d, in_of(m.d.cols), out_of(m.d.rows), T);
    };
    for (unsigned layer = resident.layer_begin; layer < resident.layer_end; ++layer) {
        const Layer& y = layers[layer];
        for (const Lin* l : {&y.q, &y.k, &y.v, &y.o}) add(*l, in_of(l->cols), out_of(l->rows), T);
        add_mlp(y.dense);
        add_mlp(y.shared);
        for (const Mlp& e : y.experts) add_mlp(e);
    }
    add(head, hn, logits, std::min<std::uint64_t>(T, std::max<std::size_t>(kGatherRows, opt.step_rows)));
    if (bound_rows != 0 && most > lib.workspace_bytes())
        throw std::runtime_error("nested bank needs a larger matmul workspace");
    lib.reserve_workspace(std::max(lib.workspace_bytes(), most));
    std::printf("rank %u: matmul workspace reserved %.1f MiB (%zu linear shapes x 1..%llu rows, %.0f ms)\n", opt.rank,
                static_cast<double>(most) / 1048576.0, shapes, static_cast<unsigned long long>(T),
                std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
}

// ---- STRIX_MM_DECODE_SP4: load (this rank's slices of the pack next to the model) and launch (shared SP4 rows) ----
// Declines to the trellis incumbent, with a receipt line, whenever the pack is absent, not the pinned one, or does not
// carry every needed tensor in the expected geometry; nothing is half bound.
void Engine::Impl::load_sp4_decode() {
    namespace sa = sp4attn;
    namespace w = strix::weight;
    auto want = sa::parse_request(defaults::prefill_policy(strix::envcfg::text).decode_sp4);
    want.head = want.head && resident.head;
    if (!want.any()) return;
    const sa::Dims d{kHidden, kQ, kKV, kVocab, kVocabPad, kLayers, opt.world};
    const char* pe = strix::envcfg::text("STRIX_MM_SP4_PACK");
    const std::string path = pe != nullptr && *pe != '\0' ? std::string(pe) : opt.model_dir + "/minimax-attn-head.sp4t.pack";
    const char* pin_env = strix::envcfg::text("STRIX_MM_SP4_PACK_ID");
    const std::string pin = pin_env != nullptr ? pin_env : "";
    // The shared rank-pack rule (strix/weight/sp4_rank_pack.hpp): this rank's needs, the pack facts, one decision.
    const auto needs = sa::needs(want, opt.rank, d, kP, resident.layer_begin, resident.layer_end);
    w::LowbitPack pk;
    std::error_code ec;
    const bool exists = std::filesystem::exists(path, ec);
    const bool opened = exists && static_cast<bool>(w::LowbitPack::inspect(path, pk));
    const sa::PackFacts f = w::sp4_rank::pack_facts(exists, opened, pk, pin, needs, w::kSP4TWeightStorage);
    const std::string id_hex = opened ? sa::hex(pk.identity()) : std::string{};
    const sa::Outcome outcome = sa::decide(want, linears_opt, f);
    if (outcome != sa::Outcome::on) {
        std::printf("mm rank %u: decode-sp4 %s (pack %s)\n", opt.rank, sa::outcome_text(outcome), path.c_str());
        std::fflush(stdout);
        return;
    }
    hip_ok(hipMalloc(&sp4_arena, w::sp4_rank::arena_bytes(needs)), "decode sp4 arena");
    std::uint64_t at = 0;
    std::size_t next = 0;  // needs are placed in their order (layer by layer q, k, v, o; then the head)
    const auto place = [&](unsigned layer, sa::Site s) {
        const auto& need = needs.at(next++);
        if (need.tensor != sa::tensor_name(kP, layer, s)) throw std::logic_error("decode sp4: placement order differs from the needs");
        const auto* e = pk.entry(need.tensor);
        w::MappedBytes mb;
        if (const auto st = pk.map_tensor(need.tensor, mb); !st)
            throw std::runtime_error("decode sp4: cannot read " + need.tensor + ": " + st.detail);
        const std::span<const std::uint8_t> whole(reinterpret_cast<const std::uint8_t*>(mb.bytes.data()), mb.bytes.size());
        std::vector<std::uint8_t> gathered;
        const auto slice_bytes = w::sp4_rank::materialize(need.cut, whole, gathered);
        auto* dst = static_cast<std::uint8_t*>(sp4_arena) + at;
        hip_ok(hipMemcpy(dst, slice_bytes.data(), slice_bytes.size(), hipMemcpyHostToDevice), "decode sp4 upload");
        at += (slice_bytes.size() + 255U) & ~std::uint64_t{255};
        return w::ResidentMatrixView{std::span<const std::uint8_t>(dst, slice_bytes.size()), w::kSP4TWeightStorage, need.cut.slice_rows(),
                                     need.cut.slice_columns(), w::sp4_slice::row_bytes(need.cut.slice_columns()), false,
                                     static_cast<std::int32_t>(e->sp_header->base)};
    };
    if (want.attention) {
        sp4_layers.resize(kLayers);
        for (unsigned L = resident.layer_begin; L < resident.layer_end; ++L) {
            sp4_layers[L].q = place(L, sa::Site::q);
            sp4_layers[L].k = place(L, sa::Site::k);
            sp4_layers[L].v = place(L, sa::Site::v);
            sp4_layers[L].o = place(L, sa::Site::o);
        }
        sp4_attn_on = true;
    }
    if (want.head) {
        sp4_head = place(0, sa::Site::head);
        sp4_head_on = true;
    }
    std::printf("mm rank %u: decode-sp4 on (attention %s, head %s; pack %s, identity %s, +%.3f GiB resident next to the trellis image)\n",
                opt.rank, sp4_attn_on ? "yes" : "no", sp4_head_on ? "yes" : "no", path.c_str(), id_hex.c_str(),
                static_cast<double>(at) / 1073741824.0);
    std::fflush(stdout);
}

// ---- STRIX_HYBRID_ROT_LUT_PACK: this rank's vocabulary slice of the overlay's head (shared contract and launch) --------
// Every refusal is a strix-decline/v1 record of the shared contract; the incumbent head then serves every pass.
void Engine::Impl::load_hybrid_rot_lut(std::uint64_t vocab_first) {
    namespace hy = ::strix::weight::hybrid_rot_lut;
    const hy::Request& request = hy::process_request();
    if (!request.on() || !resident.head) return;
    const std::string regime = ::strix::profile::decline_regime("load", 0U, 0U, {}, opt.rank);
    if (sp4_head_on) {  // one decode image of the head at a time: the SP4 head was bound first
        (void)::strix::profile::record_decline(hy::decline_of(request.pack, ::strix::profile::DeclineOrigin::conflict, regime,
            "STRIX_MM_DECODE_SP4 already serves the head on this rank"), std::cerr);
        return;
    }
    hybrid = ::strix::hip_rot_lut::HybridDevice::open(minimax::hybrid_rot_lut::kFamily, request, regime,
                                                      static_cast<unsigned>(kGatherRows), std::cerr,
                                                      hy::RowWindow{static_cast<std::uint32_t>(vocab_first),
                                                                    static_cast<std::uint32_t>(vn)});
    hybrid_head = hybrid.head_window(kVocab, kHidden, vocab_first, vn, std::cerr);
    if (!hybrid_head) {
        hybrid = {};
        return;
    }
    const bool replaces = hy::supersedes(hybrid_head.role);
    std::printf("mm rank %u: hybrid rot-lut head on (%s, vocabulary [%llu, +%llu), serves %s, %.3f GiB %s; routed experts unchanged)\n",
                opt.rank, hybrid.tag().c_str(),
                static_cast<unsigned long long>(vocab_first), static_cast<unsigned long long>(vn),
                std::string(hy::role_name(hybrid_head.role)).c_str(), static_cast<double>(hybrid.device_bytes()) / 1073741824.0,
                replaces ? "replaces the trellis head" : "resident next to the trellis image");
    std::fflush(stdout);
}

Engine::Engine(Options options, dist::Communicator& comm) : impl_(std::make_unique<Impl>(std::move(options), comm)) {}
Engine::Engine(Options options, dist::Communicator& comm, const pair::TpBinding& stage)
    : impl_(std::make_unique<Impl>(std::move(options), comm, &stage)) {}
Engine::~Engine() = default;
LoadReport Engine::load() {
    try {
        return impl_->load();
    } catch (...) {
        impl_->comm.cancel_pending("MiniMax load failed");
        throw;
    }
}
std::uint32_t Engine::prefill(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0) {
    return impl_->prefill(slot, tokens, pos0);
}
std::vector<std::uint32_t> Engine::step(std::span<const Row> rows) { return impl_->step(rows); }
void Engine::set_split_frame(int mode) { impl_->split_override = mode < 0 ? -1 : mode ? 1 : 0; }
int Engine::split_frame() const { return impl_->split_override; }
void Engine::set_taps(bool on) { impl_->set_taps(on); }
const float* Engine::last_taps() const { return impl_->taps_d; }
void Engine::set_prefill_tap_sink(PrefillTapSink sink) {
    impl_->no_task("set_prefill_tap_sink");
    impl_->tap_sink = std::move(sink);
}
bool Engine::reserve_nested(bool taps) {
    impl_->no_task("reserve_nested");
    auto& m = *impl_;
    if (m.nest_rows != 0) throw std::logic_error("reserve_nested: already reserved");
    const unsigned rows = std::min(512U, m.opt.max_rows);
    const std::size_t physical = std::max(rows, kMaxStepRows);
    const std::size_t bytes = physical * kHidden * sizeof(float) * (taps ? 7 : 2);
    std::size_t free = 0, total = 0;
    hip_ok(hipMemGetInfo(&free, &total), "nested memory");
    std::ifstream mem("/proc/meminfo");
    std::string key, line;
    std::uint64_t available = 0;
    while (mem >> key) {
        if (key == "MemAvailable:") { mem >> available; available *= 1024; break; }
        std::getline(mem, line);
    }
    bool ready = m.opt.slots > 1 && !m.fp32_prefill && !m.profiling && !m.pf_on &&
                 free >= bytes + (4ULL << 30) && available >= bytes + (4ULL << 30);
    if (ready) {
        try {
            m.nest_bank.h = dalloc<float>(physical * kHidden);
            m.nest_bank.hn = dalloc<float>(physical * kHidden);
            if (taps) m.nest_bank.taps = dalloc<float>(physical * 5 * kHidden);
            if (m.timeline) m.child_timeline = std::make_unique<PrefillTimeline>(rows, rows, kLayers, m.pf_msa_windows, m.pf_slabs);
            // Query the actual aligned child inputs before READY; scratch/output shapes stay unchanged.
            float* original = m.hn;
            m.hn = m.nest_bank.hn;
            try { m.reserve_workspace(rows); }
            catch (...) { m.hn = original; throw; }
            m.hn = original;
            // The resource margin also covers timeline events and any additional workspace.
            hip_ok(hipMemGetInfo(&free, &total), "nested reserved memory");
            std::ifstream after("/proc/meminfo");
            available = 0;
            while (after >> key) {
                if (key == "MemAvailable:") { after >> available; available *= 1024; break; }
                std::getline(after, line);
            }
            ready = free >= (4ULL << 30) && available >= (4ULL << 30);
        } catch (...) { ready = false; }
    }
    ready = peer(ready ? 1U : 0U) != 0 && ready;
    if (!ready) {
        for (auto* ptr : {m.nest_bank.h, m.nest_bank.hn, m.nest_bank.taps}) if (ptr) (void)hipFree(ptr);
        m.nest_bank = {};
        m.child_timeline.reset();
        m.nest_reason = "resources_or_mode";
        return false;
    }
    m.base_bank = {m.h, m.hn, m.taps_d};
    m.nest_rows = rows;
    m.nest_reason.clear();
    return true;
}
void Engine::set_prefill_check_outputs(bool on) { impl_->no_task("check outputs"); impl_->check_prompt_outputs = on; }
std::uint64_t Engine::prefill_check_output_fnv() const { return impl_->task.output_fnv; }
std::uint64_t Engine::prefill_activation_fnv(PfTaskId id) { return impl_->activation_fnv(id); }
unsigned Engine::nested_rows() const { return impl_->nest_rows; }
const char* Engine::nested_reason() const { return impl_->nest_reason.c_str(); }
Engine::PfResult Engine::prefill_result() const { return impl_->last_result; }
Engine::PfProgress Engine::prefill_progress(bool parked) const {
    const auto& t = parked ? impl_->parked : impl_->task;
    return {t.id, t.parent, t.generation, t.c0, t.c, t.rows, t.slot, parked ? 0U : impl_->child_bank ? 1U : 0U, t.layer, t.next, t.open};
}
void Engine::prefill_begin_task(PfTaskId id, PfTaskId parent, std::uint64_t generation,
                               std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t resident,
                               PrefillTapSink sink) {
    auto& m = *impl_;
    if (id == 0 || m.task.open) throw std::logic_error("prefill begin: task identity");
    if (resident > m.opt.capacity || tokens.size() > m.opt.capacity - resident ||
        (resident != 0 && !m.unaligned_resume && resident % prefill_reuse_rows() != 0))
        throw std::invalid_argument("prefill begin: prefix range / alignment");
    if (parent != 0) {
        if (!m.parked.open || m.parked.id != parent || id == parent || slot == m.parked.slot ||
            tokens.empty() || tokens.size() > m.nest_rows || (m.taps_on && m.nest_bank.taps == nullptr) || resident != 0)
            throw std::logic_error("prefill nest: parent / shape / slot");
        m.bind_bank(true);
    } else {
        m.no_task("prefill begin");
        if (m.child_bank) m.bind_bank(false);
    }
    m.tap_sink = std::move(sink);
    m.prefill_begin(slot, tokens, resident);  // reused prefix of `resident` positions already resident in the slot
    m.task.id = id; m.task.parent = parent; m.task.generation = generation;
}
void Engine::prefill_park(PfTaskId id) { impl_->park_task(id); }
void Engine::prefill_resume_parked(PfTaskId id) { impl_->resume_parked(id); }
void Engine::prefill_cancel(PfTaskId id) { impl_->cancel_task(id); }
bool Engine::prefill_active() const { return impl_->task.open; }
void Engine::prefill_begin(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0) {
    impl_->no_task("prefill");
    impl_->prefill_begin(slot, tokens, pos0);
}
void Engine::prefill_begin_cut(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0,
                               unsigned first_layer, CutFetch fetch, bool link_relay) {
    impl_->no_task("prefill_begin_cut");
    impl_->prefill_begin_cut(slot, tokens, pos0, first_layer, std::move(fetch), link_relay);
}
bool Engine::prefill_resume(unsigned layers, std::uint32_t* next) { return impl_->prefill_resume(layers, next); }
void Engine::prefill_cancel() { impl_->prefill_cancel(); }
const char* Engine::prefill_unlimited_reason() const {
    return impl_->profiling ? "profiling" : impl_->fp32_prefill ? "fp32_prefill" : "";
}
bool Engine::prefill_open() const { return impl_->task.open || impl_->parked.open; }
LoaderSnapshot Engine::loader_snapshot() const { return impl_->pack.loader_snapshot(); }
LoaderSnapshot Engine::draft_loader_snapshot() const {
    return impl_->dlin ? impl_->dlin->loader_snapshot() : LoaderSnapshot{};
}
unsigned Engine::prefill_layer() const { return impl_->task.layer; }
std::uint64_t Engine::prefill_unit_rows() const { return impl_->task.open ? impl_->task.rows : 0; }
std::uint64_t Engine::prefill_reuse_rows() const {
    // One chunk: a restart at a multiple of max_rows tiles exactly like the cold prefill. A wider group changes the
    // schedule, not the chunk bits (group 2 and 4 give identical state hashes), and a resumed prefill's first group
    // is already narrower, so the group width does not enter the alignment (kReuseChunks bounds it at one chunk).
    return std::uint64_t{impl_->opt.max_rows} * std::min(impl_->pf_group, strix::pair::prefill_group::kReuseChunks);
}
std::vector<std::uint32_t> Engine::prefill_slots(std::span<const PrefillMember> members) {
    return impl_->prefill_slots(members);
}
unsigned Engine::prefill_slots_width() const { return impl_->prefill_slots_width(); }
std::uint64_t Engine::prefill_slots_member_rows() const { return impl_->opt.max_rows; }
bool Engine::prefill_int4_regime(std::uint64_t prompt_rows) const {
    return impl_->model_fast_i4 && prompt_rows >= impl_->i4_min_rows && mmoe::prefill_iu4();
}
void Engine::set_unaligned_resume(bool on) { impl_->unaligned_resume = on; }
bool Engine::unaligned_resume() const { return impl_->unaligned_resume; }
std::uint64_t Engine::prefill_rows_left() const { return impl_->task.open ? impl_->task.toks.size() - impl_->task.c0 : 0; }
const std::uint16_t* Engine::embed_row(std::uint32_t token) const {
    if (token >= kVocab) throw std::out_of_range("embed_row");
    return impl_->embed + static_cast<std::size_t>(token) * kHidden;
}
std::pair<std::uint32_t, std::uint32_t> Engine::vocab_range() const {
    return {impl_->opt.rank == 0 ? 0U : static_cast<std::uint32_t>(kVocabPad), static_cast<std::uint32_t>(impl_->vn)};
}
const float* Engine::head_logits(const float* rows, std::size_t n) { return impl_->head_logits(rows, n); }
void Engine::head_logits_blocks(const float* rows, std::size_t n, std::size_t block_rows, float* out) {
    impl_->head_logits_blocks(rows, n, block_rows, out);
}
std::array<std::uint32_t, 2> Engine::peer2(std::uint32_t a, std::uint32_t b) { return impl_->peer2(a, b); }
void Engine::attach_draft_exl3(const std::string& dir, dspark::DeviceDrafter& drafter) { impl_->attach_draft_exl3(dir, drafter); }
void Engine::attach_draft_head(const std::string& dir) { impl_->attach_draft_head(dir); }
int Engine::draft_heads() const { return static_cast<int>(impl_->dheads.size()); }
void Engine::set_draft_head(int index) {
    if (index < -1 || index >= static_cast<int>(impl_->dheads.size())) throw std::out_of_range("set_draft_head: no such draft head");
    impl_->dhead_sel = index;
}
void Engine::set_draft_linears_opt(bool on) {
    if (!impl_->dlin) throw std::logic_error("set_draft_linears_opt: no EXL3 drafter attached");
    impl_->dlin->set_opt(on);
}
std::vector<float> Engine::gate_residual(std::span<const std::uint32_t> tokens, unsigned layers) {
    return impl_->gate_residual(tokens, layers);
}
std::vector<float> Engine::gate_logits(std::span<const std::uint32_t> tokens, std::span<const std::uint32_t> rows) {
    return impl_->gate_logits(tokens, rows);
}
std::uint32_t Engine::agree(std::uint32_t value) { return impl_->agree(value); }
std::uint32_t Engine::peer(std::uint32_t value) { return impl_->peer(value); }
std::vector<float> Engine::last_logits(std::size_t rows) const { return last_logits_range(0, rows); }
std::vector<float> Engine::last_logits_range(std::size_t first, std::size_t rows) const {
    if (!impl_->resident.head) throw std::logic_error("MiniMax front has no logits");
    if (!rows || first >= impl_->opt.step_rows || rows > impl_->opt.step_rows - first)
        throw std::invalid_argument("last_logits: target row capacity");
    std::vector<float> out(rows * impl_->vn);
    hip_ok(hipMemcpy(out.data(), impl_->logits + first * impl_->vn, out.size() * sizeof(float), hipMemcpyDeviceToHost),
           "last logits");
    return out;
}
std::vector<strix::serve::PairTopkRow> Engine::last_logits_topk(
    std::span<const std::size_t> rows, std::span<const std::uint32_t> top_ks, std::size_t vocabulary) const {
    if (!impl_->resident.head) throw std::logic_error("MiniMax front has no logits");
    for (const auto row : rows)
        if (row >= impl_->opt.step_rows) throw std::invalid_argument("last_logits_topk: target row capacity");
    const std::uint32_t v0 = impl_->opt.rank == 0U ? 0U : static_cast<std::uint32_t>(kVocabPad);
    const std::size_t valid_avail = vocabulary > v0 ? vocabulary - v0 : 0U;
    const std::uint32_t valid_count = static_cast<std::uint32_t>(std::min<std::size_t>(impl_->vn, valid_avail));
    return impl_->pair_topk_scratch.extract(impl_->logits, impl_->vn, v0, valid_count, rows, top_ks, nullptr);
}
void Engine::abort(const std::string& reason) { impl_->comm.transport().abort(reason); }
void Engine::exchange_bytes(const void* out, void* in, std::size_t bytes) { impl_->exchange_bytes(out, in, bytes); }
ModelContentIdentity Engine::pair_model_identity(const std::string& model_dir) {
    std::vector<strix::ModelContentFile> files;
    for (const auto& path : assets::pack_files(model_dir)) files.push_back({path.filename().string(), path});
    return strix::build_model_content_identity(files);
}

void Engine::agree_pair(const ModelContentIdentity& model, bool serving, std::uint32_t draft_protocol) {
    auto& m = *impl_;
    try {
        auto hello = strix::pair::native_hello(serving ? 0x32534d4dU : 0x32524d4dU, m.opt.rank);  // "MMS2" / "MMR2"
        hello.model_sha256 = model.bytes;
        hello.profile = defaults::profile_resolution(strix::envcfg::text).fingerprint();
        hello.route = strix::route::fingerprint();
        hello.context = m.opt.capacity;
        hello.slots = m.opt.slots;
        hello.max_rows = m.opt.max_rows;
        hello.transport_capabilities = m.comm.group().transport_capabilities;
        std::uint64_t decode_wire = 0U, prefill_wire = 0U, prefill_chunk = 0U;
        if (m.xfer_on) {
            const auto& wire = m.xf->options();
            decode_wire = (std::uint64_t{wire.fold_capacity} << 2U) |
                (wire.crc ? 1U : 0U) | (wire.crc && wire.crc_deferred ? 2U : 0U);
        }
        decode_wire |= static_cast<std::uint64_t>(m.decode_fmt) << 56U;
        if (m.pf_on) {
            const auto& wire = m.pf->options();
            prefill_wire = (wire.joined ? 1U : 0U) | (wire.crc ? 2U : 0U);
            prefill_chunk = wire.chunk;
        }
        hello.contract = {m.comm.group().plan, draft_protocol,
            (std::uint64_t{static_cast<unsigned>(m.split_policy.mode)} << 32U) | m.split_policy.crossover,
            (m.xfer_on ? 1U : 0U) | (m.pf_on ? 2U : 0U) | (m.pf_interleave ? 4U : 0U) |
                (m.pf_force_comm ? 8U : 0U) | (m.comm.device_exchange() != nullptr ? 16U : 0U),
            static_cast<std::uint64_t>(m.pf_fmt), m.opt.unit_chunks, decode_wire, prefill_wire, prefill_chunk};
        if (serving) strix::serve::bind_pair_step_rows(hello, m.opt.step_rows);
        constexpr std::array<std::string_view, 10> fields{"group or deployment", "DSpark protocol", "split frame policy",
            "decode or prefill exchange route", "prefill wire format", "prefill unit size", "decode CRC, row fold or wire format",
            "prefill framing or CRC", "prefill message chunk", strix::serve::kPairStepRowsField};
        const strix::dist::Tag tag{static_cast<std::uint32_t>(strix::dist::TagKind::control), 0x4d4d484cU, 0U};
        (void)strix::pair::exchange_hello(hello, [&](auto out, auto in) { m.comm.exchange_host(out, in, tag); }, fields);
        ::strix::weight::hybrid_rot_lut::agree_head_identity(
            "minimax", m.opt.rank, m.hybrid_head_identity(),
            [&](std::span<const std::byte> out, std::span<std::byte> in) {
                m.comm.exchange_host(
                    out, in, strix::dist::Tag{static_cast<std::uint32_t>(strix::dist::TagKind::control), 0x4d4d4859U, 0U});
            });
        if ((m.pf_fmt == strix::xport::ExchangeFormat::bf16 || strix::xport::exchange_block_bits(m.pf_fmt) != 0) &&
            (!m.pf_on || m.pf_force_comm))
            throw std::invalid_argument(std::string("STRIX_TP2_EXCHANGE_FMT=") + strix::xport::exchange_format_name(m.pf_fmt) +
                                        " requires active PFX prefill on both ranks");
        if (m.decode_fmt != strix::xport::ExchangeFormat::f32 && !m.xfer_on)
            throw std::invalid_argument(std::string("decode wire ") + strix::xport::exchange_format_name(m.decode_fmt) +
                                        " requires active decode exchanger on both ranks");
        std::printf("rank %u: route fingerprint %016llx agreed with the peer\n", m.opt.rank, static_cast<unsigned long long>(hello.route));
    } catch (...) {
        m.comm.cancel_pending("MiniMax pair hello failed");
        throw;
    }
}
void Engine::exchange_device(const void* local, void* remote, std::size_t bytes, void* stream) {
    impl_->exchange_device(local, remote, bytes, static_cast<hipStream_t>(stream));
}
std::uint64_t Engine::capacity() const { return impl_->opt.capacity; }
std::uint32_t Engine::slots() const { return impl_->opt.slots; }
std::uint32_t Engine::max_step_rows() const { return impl_->opt.step_rows; }
void Engine::copy_slot(std::uint32_t dst, std::uint32_t src, std::uint64_t positions) { impl_->copy_slot(dst, src, positions); }
void Engine::export_rows(std::uint32_t slot, std::uint64_t pos0, std::uint64_t n, void* host) const {
    impl_->state_rows(slot, pos0, n, static_cast<std::uint8_t*>(host), true);
}
void Engine::export_rows_layers(std::uint32_t slot, std::uint64_t pos0, std::uint64_t n,
                                unsigned first_layer, unsigned end_layer, void* host) const {
    if (first_layer >= end_layer || end_layer > kLayers) throw std::invalid_argument("export_rows_layers: layer range");
    impl_->state_rows(slot, pos0, n, static_cast<std::uint8_t*>(host), true, first_layer, end_layer);
}
void Engine::import_rows(std::uint32_t slot, std::uint64_t pos0, std::uint64_t n, const void* host) {
    impl_->state_rows(slot, pos0, n, static_cast<std::uint8_t*>(const_cast<void*>(host)), false);
}
void Engine::import_prefix(std::uint32_t slot, std::uint64_t rows, std::uint64_t captured, const void* host) {
    if (!host || !rows || rows > captured || captured > impl_->opt.capacity)
        throw std::invalid_argument("import_prefix: invalid saved image");
    impl_->state_rows(slot, 0, rows, static_cast<std::uint8_t*>(const_cast<void*>(host)), false, 0, kLayers, captured);
}
void Engine::import_layer(std::uint32_t slot, unsigned layer, std::uint64_t pos0, std::uint64_t n, const void* host) {
    impl_->state_rows(slot, pos0, n, static_cast<std::uint8_t*>(const_cast<void*>(host)), false, layer, layer + 1);
}
const dist::CommunicatorStats& Engine::comm_stats() const { return impl_->comm.stats(); }
const Profile& Engine::profile() const { return impl_->prof; }
std::uint32_t Engine::rank() const { return impl_->opt.rank; }
void Engine::set_fused_staging(bool on) {
    impl_->no_task("set_fused_staging");
    impl_->fused = on;
}
bool Engine::fused_staging() const { return impl_->fused; }
void Engine::set_fused_attention(bool on) { impl_->attn_fused = on; }
void Engine::set_fused_prefill_attention(bool on) {
    impl_->no_task("set_fused_prefill_attention");
    impl_->attn_prefill_fused = on;
}
void Engine::set_prefill_index_tile(bool on) {
    impl_->no_task("set_prefill_index_tile");
    impl_->pf_idx_tile = on;
}
bool Engine::prefill_index_tile() const { return impl_->pf_idx_tile; }
void Engine::set_prefill_msa_batch(bool on) {
    impl_->no_task("set_prefill_msa_batch");
    impl_->pf_msa_batch = on;
}
bool Engine::prefill_msa_batch() const { return impl_->pf_msa_batch; }
void Engine::set_prefill_headless(bool on) {
    impl_->no_task("set_prefill_headless");
    impl_->pf_headless = on;
}
bool Engine::prefill_headless() const { return impl_->pf_headless; }
void Engine::set_prefill_exchange_f16(bool on) {
    impl_->no_task("set_prefill_exchange_f16");
    if (impl_->pf_fmt == strix::xport::ExchangeFormat::bf16 || strix::xport::exchange_block_bits(impl_->pf_fmt) != 0)
        throw std::invalid_argument("x16fmt A/B requires the f16 route");
    if (on && !impl_->pf_packed_ready && impl_->pf_fmt != strix::xport::ExchangeFormat::f16)
        throw std::invalid_argument("set_prefill_exchange_f16: start the process with STRIX_TP2_EXCHANGE_FMT=f16 (FAST)");
    impl_->pf_fmt = on ? strix::xport::ExchangeFormat::f16 : strix::xport::ExchangeFormat::f32;
}
bool Engine::prefill_exchange_f16() const { return impl_->pf_fmt == strix::xport::ExchangeFormat::f16; }
void Engine::set_prefill_dense_mlp(bool on) {
    impl_->no_task("set_prefill_dense_mlp");
    impl_->pf_dense_mlp = on;
}
bool Engine::prefill_dense_mlp() const { return impl_->pf_dense_mlp; }
void Engine::set_prefill_flash_keys(unsigned mode) {
    impl_->no_task("set_prefill_flash_keys");
    if (mode > 2) throw std::invalid_argument("prefill flash keys must be 0, 1 or 2");
    impl_->pf_flash_keys = mode;
}
unsigned Engine::prefill_flash_keys() const { return impl_->pf_flash_keys; }
void Engine::set_prefill_rg_rows(unsigned rows) {
    impl_->no_task("set_prefill_rg_rows");
    if (rows != 0 && rows != 4 && rows != 8) throw std::invalid_argument("prefill row-group rows must be 0 (auto), 4 or 8");
    impl_->pf_rg_rows = rows;
}
unsigned Engine::prefill_rg_rows() const { return impl_->pf_rg_rows; }
void Engine::set_prefill_msa_flash(unsigned mode) {
    impl_->no_task("set_prefill_msa_flash");
    if (mode > 3) throw std::invalid_argument("prefill MSA flash must be 0..3");
    impl_->pf_msa_flash = mode;
}
unsigned Engine::prefill_msa_flash() const { return impl_->pf_msa_flash; }
unsigned Engine::prefill_flash_mode() const {
    return defaults::msa_flash_decline_reason(impl_->pf_msa_rework != 0, impl_->attn_prefill_fused,
                                             impl_->pf_msa_flash_layers.count()) == nullptr ? impl_->pf_msa_flash : 0U;
}
std::array<std::uint64_t, 7> Engine::prefill_flash_launches() const { return impl_->pf_flash_launches; }
std::uint64_t Engine::prefill_dense_mlp_count() const { return impl_->pf_dense_mlp_calls; }
std::uint64_t Engine::prefill_headless_chunks() const { return impl_->pf_headless_chunks; }
std::size_t Engine::prefill_headless_expected(std::size_t rows) const {
    return strix::prefill_headless::expected_chunks(rows, impl_->opt.max_rows, impl_->pf_group);
}
void Engine::set_prefill_msa_rework(unsigned mode) {
    impl_->no_task("set_prefill_msa_rework");
    impl_->set_prefill_msa_rework(mode);
}
unsigned Engine::prefill_msa_rework() const { return impl_->pf_msa_rework; }
void Engine::set_prefill_attend4(bool on) {
    impl_->no_task("set_prefill_attend4");
    impl_->pf_attend4 = on;
}
bool Engine::prefill_attend4() const { return impl_->pf_attend4; }
void Engine::set_index_tiled(bool on) {
    impl_->no_task("set_index_tiled");
    impl_->require_index_policy({impl_->index_attn, on, impl_->index_decode});
    impl_->index_tiled = on;
}
void Engine::set_index_decode(bool on) {
    impl_->no_task("set_index_decode");
    impl_->require_index_policy({impl_->index_attn, impl_->index_tiled, on});
    impl_->index_decode = on;
}
void Engine::set_index_attn(bool on) {
    impl_->no_task("set_index_attn");
    impl_->require_index_policy({on, impl_->index_tiled, impl_->index_decode});
    impl_->index_attn = on;
}
void Engine::set_prefill_index_concurrent(int mode) {
    impl_->no_task("set_prefill_index_concurrent");
    if (mode < 0 || mode > 2) throw std::invalid_argument("prefill index concurrency must be 0, 1 or 2");
    impl_->pf_idx_conc = mode;
}
int Engine::prefill_index_concurrent() const { return impl_->pf_idx_conc; }
void Engine::set_prefill_kv_tile(int cfg) {
    impl_->no_task("set_prefill_kv_tile");
    if (cfg < -2) throw std::invalid_argument("prefill KV tile must be -2 (auto), -1 (off) or a config index");
    impl_->pf_kv_tile = cfg;
    if (cfg != -1) (void)kv_tile_available();
}
int Engine::prefill_kv_tile() const { return impl_->pf_kv_tile; }
std::array<std::uint64_t, 2> Engine::prefill_kv_tile_counts() const {
    return {impl_->pf_kv_witness.requested, impl_->pf_kv_witness.applied};
}
void Engine::set_index_concurrent(bool on) { impl_->index_conc = on; }  // decode only: no prefill task state
void Engine::set_attend_diet(bool on) { impl_->attend_diet = on; }  // decode only
bool Engine::attend_diet() const { return impl_->attend_diet; }
void Engine::set_attend4_decode(bool on) { impl_->attend4_decode = on; }  // decode only
bool Engine::attend4_decode() const { return impl_->attend4_decode; }
void Engine::set_select_once(bool on) { impl_->select_once = on; }  // decode only
bool Engine::select_once() const { return impl_->select_once; }
std::uint64_t Engine::select_once_count() const { return impl_->select_once_calls; }
void Engine::set_xb_wait(bool on) { impl_->xb_wait = on; }
bool Engine::xb_wait() const { return impl_->xb_wait; }
void Engine::set_xb_inplace(bool on) { impl_->xb_inplace = on; }
bool Engine::xb_inplace() const { return impl_->xb_inplace; }
std::pair<std::uint64_t, std::uint64_t> Engine::xb_counts() const { return {impl_->xb_count[0], impl_->xb_count[1]}; }
void Engine::set_xb_prep(bool on) { impl_->xb_prep = on; }
void Engine::set_xb_fold(bool on) { impl_->xb_fold = on; }
bool Engine::xb_fold() const { return impl_->xb_fold; }
bool Engine::xb_prep() const { return impl_->xb_prep; }
std::uint64_t Engine::xb_prep_count() const { return impl_->xb_count[2]; }
void Engine::set_xb_publish(bool on) {
    if (on && !mmoe::producer_publish_supported())
        throw std::invalid_argument("set_xb_publish: needs the v4 linear core and the decode MoE overlap form");
    impl_->xb_pub = on;
}
bool Engine::xb_publish() const { return impl_->xb_pub; }
std::uint64_t Engine::xb_publish_count() const { return impl_->xb_count[3]; }
void Engine::set_xb_warm(unsigned mb) { impl_->xb_warm_mb = mb; }
unsigned Engine::xb_warm() const { return impl_->xb_warm_mb; }
std::uint64_t Engine::xb_warm_count() const { return impl_->xb_count[4]; }
void Engine::set_xb_warm_o(unsigned mb) { impl_->xb_warm_o_mb = mb; }
unsigned Engine::xb_warm_o() const { return impl_->xb_warm_o_mb; }
std::uint64_t Engine::xb_warm_o_count() const { return impl_->xb_warm_o_count; }
void Engine::set_xb_postilp(bool on) { impl_->xb_postilp = on; }
bool Engine::xb_postilp() const { return impl_->xb_postilp; }
std::uint64_t Engine::xb_postilp_count() const { return impl_->xb_count[5]; }
bool Engine::index_concurrent() const { return impl_->index_conc; }
bool Engine::index_attn() const { return impl_->index_attn; }
bool Engine::index_decode() const { return impl_->index_decode; }
bool Engine::index_tiled() const { return impl_->index_tiled; }
bool Engine::fused_prefill_attention() const { return impl_->attn_prefill_fused; }
void Engine::set_exchanger(xfer::Exchanger* x, bool on) {
    impl_->xf = x;
    impl_->xfer_on = x != nullptr && on;
}
void Engine::set_xfer(bool on) {
    if (on && impl_->xf == nullptr) throw std::logic_error("set_xfer: no exchanger (STRIX_MM_XFER)");
    impl_->xfer_on = on;
}
bool Engine::xfer() const { return impl_->xfer_on; }
void Engine::set_linears_opt(bool on) {
    if (on && !impl_->linears_loaded) throw std::logic_error("set_linears_opt: load with STRIX_MM_LINEARS=load|opt");
    if (!on && impl_->dense_raw_only)
        throw std::logic_error("set_linears_opt(false): load with STRIX_MM_LINEARS=load to retain fallback trellis copies");
    impl_->linears_opt = on;
}
bool Engine::linears_opt() const { return impl_->linears_opt; }
bool Engine::fused_attention() const { return impl_->attn_fused; }
void Engine::set_shared_first(bool on) {
    impl_->no_task("set_shared_first");
    impl_->shared_first = on;
}
bool Engine::shared_first() const { return impl_->shared_first; }
void Engine::set_profiling(bool on) {
    impl_->no_task("set_profiling");
    impl_->profiling = on;
}
void Engine::set_trace(bool on) { impl_->set_trace(on); }
const StepTrace& Engine::last_trace() const { return impl_->trace; }
void Engine::set_prefill_exchanger(pfx::Exchanger* x, bool on) {
    if (!impl_->layers.empty()) throw std::logic_error("set_prefill_exchanger: before load()");
    if (x != nullptr && !x->set_tx_uncached(impl_->pf_tx_uncached)) impl_->pf_tx_uncached = false;  // no uncached memory: notice
    impl_->pf = x;
    impl_->pf_on = on && x != nullptr;
}
void Engine::set_prefill_xchg(bool on) {
    impl_->no_task("set_prefill_xchg");
    if (!on && strix::xport::exchange_block_bits(impl_->pf_fmt) != 0)
        throw std::invalid_argument("block-scaled TP2 exchange requires PFX prefill");
    if (on && impl_->pf == nullptr) throw std::logic_error("set_prefill_xchg: no prefill exchange module (STRIX_MM_PFX)");
    impl_->pf_on = on;
}
bool Engine::prefill_xchg() const { return impl_->pf_on; }
void Engine::set_prefill_mtfit(int on) {
    impl_->no_task("set_prefill_mtfit");
    moe::opt::set_prefill_mtfit(on);
}
void Engine::set_prefill_table_ring(int on) {
    impl_->no_task("set_prefill_table_ring");
    moe::opt::set_prefill_table_ring(on);
}
void Engine::set_prefill_gufuse(int on) {
    impl_->no_task("set_prefill_gufuse");
    moe::opt::set_prefill_gufuse(on);
}
void Engine::set_prefill_pipe(int value) {
    impl_->no_task("set_prefill_pipe");
    moe::opt::set_prefill_pipe(value);
}
void Engine::set_prefill_core8(int value) {
    impl_->no_task("set_prefill_core8");
    moe::opt::set_prefill_core8(value);
}

void Engine::set_prefill_router_batch(bool on) {
    impl_->no_task("set_prefill_router_batch");
    impl_->pf_router_batch = on;
}
bool Engine::prefill_router_batch() const { return impl_->pf_router_batch; }
void Engine::set_prefill_router_rows(unsigned rows) {
    impl_->no_task("set_prefill_router_rows");
    if (rows != 4 && rows != 8 && rows != 32) throw std::invalid_argument("set_prefill_router_rows: 4, 8 or 32");
    impl_->pf_router_rows = rows;
}
unsigned Engine::prefill_router_rows() const { return impl_->pf_router_rows; }
void Engine::set_prefill_interleave(bool on) {
    impl_->no_task("set_prefill_interleave");
    impl_->pf_interleave = on;
}
void Engine::set_prefill_inplace(bool on) {
    impl_->no_task("set_prefill_inplace");
    impl_->pf_inplace = on;
}
bool Engine::prefill_inplace() const { return impl_->pf_inplace; }
void Engine::set_prefill_tx_uncached(bool on) {
    impl_->no_task("set_prefill_tx_uncached");
    if (impl_->pf != nullptr && !impl_->pf->set_tx_uncached(on)) on = false;  // no uncached memory: notice, stays coherent
    impl_->pf_tx_uncached = on;
}
bool Engine::prefill_tx_uncached() const { return impl_->pf_tx_uncached; }
bool Engine::prefill_interleave() const { return impl_->pf_interleave; }
std::uint64_t Engine::state_fnv(std::uint32_t slot, std::uint64_t positions) { return impl_->state_fnv(slot, positions); }
std::uint64_t Engine::prefill_out_fnv() { return impl_->prefill_out_fnv(); }
std::vector<float> Engine::prefill_out_rows() { return impl_->prefill_out_rows(); }
std::vector<float> Engine::prefill_out_logits(std::size_t rows) { return impl_->prefill_out_logits(rows); }

}  // namespace strix::minimax::engine
