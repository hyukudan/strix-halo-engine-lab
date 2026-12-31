// strix-glm5-rank defaults: optimizations are ON by default in code and switched OFF per item, or all at
// once with the baseline master switch). Host-only, no HIP: the rank app resolves its route here, --print-effective-config
// prints the resolution without touching a GPU or a peer, and tests/glm_rank_defaults_cpu_tests.cpp diffs the plain
// default invocation against the measured decode, batch, and host-path prefill configuration. Eligible normal decode
// enables self-speculation when the model has a complete MTP inventory; explicit-off retains the plain route.
//
// Rules: explicit flags and environment values have the per-item precedence below;
// --baseline / STRIX_GLM_BASELINE=1 restores the old path of every item (except where noted) unless that item is set
// explicitly; a default whose precondition fails falls back with one notice line (prefill auto at world 1, see the app).
#pragma once
#include "strix/model_data/glm_5_3_flash.hpp"
#include <strix/weight/family.hpp>

#include "glm_model_facts.hpp"
#include "glm_hybrid_rot_lut.hpp"
#include "strix/weight/hybrid_rot_lut_agreement.hpp"
#include <iostream>
#include "glm/engine/glm_kvshard_layout.hpp"
#include "glm/prefill/glm_pf_variants.hpp"
#include "glm/prefill/glm_pf_capacity_policy.hpp"
#include "strix/engine_profile.hpp"
#include "strix/family_unbound_levers.hpp"
#include "strix/profile/promotion_scope.hpp"
#include "strix/env_flags.hpp"
#include "strix/hc/hc_coeff_bank.hpp"
#include "strix/session/kv_precision.hpp"
#include <concepts>
#include <iterator>
#include <string>
#include "strix/glm_pair_profile_table.hpp"
#include "strix/glm/pair_collectives.hpp"
#include "strix/pair/replicated_state.hpp"
#include "strix/spec/draft/speculation_default.hpp"
#include "strix/token_sampling.hpp"
#include "xport/pair_exchange_adapter.hpp"
#include "xport/split_frame.hpp"

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace strix::glm::rank_defaults {
// KV precision (--kv, strix/session/kv_precision.hpp): the BF16 MLA latent cache is the only KV path of this engine.
inline constexpr ::strix::session::kv_precision::Caps kKvCaps{"glm-pair", ::strix::session::kv_precision::Precision::bf16, 0U, "bf16 (MLA latent)", {}, {}};
// This engine binds none of the shared family multipliers: its rot-lut matrices come from the hybrid overlay.
inline constexpr ::strix::family_unbound::Route kUnboundLevers{"glm", "rank engine", false, false, false, false,
                                                             ::strix::weight::hybrid_rot_lut::kPackEnv};

using EnvGet = std::function<const char*(const char*)>;

inline EnvGet process_env() {
    return [](const char* k) -> const char* { return envcfg::lookup_unrecorded(k); };
}

// One environment-switched item. on = what the default resolves to, off = the old path. app_sets: the app applies `on`
// (setenv if unset) because the code's own default is the old path; otherwise `on` is the engine's built-in default and is
// only reported. in_baseline: the baseline switch sets `off` (if unset).
using EnvItem = strix::profile::DefaultItem;

// MoE: STRIX_GLM_MOE=ref (DefaultMoe) stays a per-item switch but is not in the baseline: its prepared experts do not
// fit the TP2 rank's GTT on the real model (measured OOM: 36,288 x 4 MiB granules), so it is no runnable old path.
inline const std::vector<EnvItem>& env_items() {
    static const std::vector<EnvItem> items = {
        {"hp-crc-parallel", "STRIX_DIST_CRC_PARALLEL", "1", "0",
         "Measurement: hp host path, exact TTFT 1K -8.5 %, 8K -3.1 %, logits fnv matches reference 16/16", true, true},
        {"hp-crc-overlap", "STRIX_DIST_HOST_CRC_OVERLAP", "1", "0",
         "Measurement: hp host path, exact TTFT 1K -8.5 %, 8K -3.1 %, logits fnv matches reference 16/16", true, true},
        {"hp-chunk-bytes", "STRIX_DIST_HOST_CHUNK_BYTES", "1048576", "0",
         "Measurement: hp host path, exact TTFT 1K -8.5 %, 8K -3.1 %, logits fnv matches reference 16/16", true, true},
        {"pf-pipeline-2", "STRIX_GLM_PF_PIPELINE", "2", "1",
         "Measurement: N=2 whole-layer prefill pipeline + async start, prefill gate bitwise, 8K -4.0 % (needs dist-async-start)", true, true},
        {"pf-joint-moe", "STRIX_GLM_PF_JOINT_MOE", "0", "0",
         "Candidate: joint grouped MoE across both sequence-parallel tiles on the two-stream pipeline", false, false},
        {"pf-idx-split", "STRIX_GLM_PF_IDX_SPLIT", "1", "0",
         "Measurement: exact TP2 index row split and ordered list gather, OFF/ON bitwise on 2x gfx1151; prefill +0.76 % EXL3, +1.09 % fast_i4", false, true},
        {"pf-short-index-query", "STRIX_GLM_PF_SHORT_INDEX_QUERY", "0", "0",
         "Candidate: skip prefill index query projections when every visible pool is retained", false, false},
        kOwnerNorm,
        {"pf-aux-combine", "STRIX_GLM_PF_AUX_COMBINE", "1", "0",
         "Guard: exact MoE epilogue; off restores the separate auxiliary combine", false, true},
        {"pf-in-token", "STRIX_GLM_PF_IN_TOKEN", "1", "0",
         "Measurement: token-ordered MoE gate/up input transform (device plan; each x row read once, not 18x), logits and state bitwise on both ranks at 8K / 32K exact and FAST; 8K FAST TTFT 10.55 -> 10.21 s (median of 4 pairs) (=0 restores the tile-ordered transform)", false, true},
        {"pf-scratch", "STRIX_GLM_PF_SCRATCH", "auto", "full",
         "Guard: joint capacity admission; auto tries routed scratch after the original full layout", false, true},
        {"pf-attn-qwin", "STRIX_GLM_PF_ATTN_QWIN", "auto", "0",
         "Guard: joint capacity admission; auto tries a 2048-row query window after full-chunk candidates", false, true},
        {"dist-async-start", "STRIX_DIST_ASYNC_START", "1", "0",
         "Measurement: async exchange start (full-host chunked path; only the pipeline uses it)", true, true},
        {"hsa-no-fragment-allocator", "HSA_DISABLE_FRAGMENT_ALLOCATOR", "1", "0",
         "Measurement: production decode and prefill configuration; allocator granules fit GTT", true, true},
        {"r1b-dense-auto", "STRIX_GLM_R1B_DENSE", "7", "2",
         "Measurement: R1b-fast kernels -7.8 % R1 / -5.4 % R8, same tokens", false, true},
        {"r1b-hc-v4", "STRIX_GLM_R1B_HC", "4", "1",
         "Measurement: with r1b-dense-auto, R1b-fast kernels -7.8 % R1 / -5.4 % R8, same tokens", false, true},
        {"hc-pre-v7", "STRIX_GLM_HC_PRE_V", "7", "4",
         "Measurement: hc_pre 77.4-77.9 vs 102.1-102.8 us, gates 0-7 bitwise; tokens match reference", false, true},
        {"post-exchange-fast", "STRIX_GLM_POST", "fast", "ref",
         "Measurement: fast post-exchange consumers match STRIX_GLM_POST=ref and reference (real model, 6 layers)", false, true},
        {"attn-fast", "STRIX_GLM_ATTN", "fast", "ref",
         "Measurement: FastAttn matches STRIX_GLM_ATTN=ref (G3), Tier A 12-40x", false, true},
        {"attn-tierb-fused", "STRIX_GLM_TIERB", "fused", "lib",
         "Measurement: fused Tier B -2.46 ms/token vs strix_gemv, tokens match reference", false, true},
        {"spec-xfer", "STRIX_GLM_SPEC_XCH", "xfer", "comm",
         "Measurement: verify + MTP drafter on XferExchange, token vectors match --mtp 0, SP1a PASS", false, true},
        {"hc-norm-fused", "STRIX_GLM_HC_NORM", "1", "0",
         "Measurement: R1b decode hc_fin + RMSNorm fused, tokens and R8 match reference; pair ABA x2 -2.3 % C1 MTP, -3.1 % R8", true, true},
        {"hc-site-launch", "STRIX_GLM_HC_SITE", "1", "0",
         "Measurement: one launch per one-row decode mHC site, same bits; pair ABBA C1 -1.45 %, R8 unchanged (G-02)", false, true},
        {"pf-mtp-trim", "STRIX_GLM_PF_MTP_TRIM", "1", "0",
         "Measurement: prompt MTP rows run only the layer-45 cache producers (no q path, indexer weights, attention, o-proj, all-reduces or MoE), same bits; pair 32.5K + 128 decode exact, logits / state (layer 45 included) / 128-token hashes equal; prefill 37.265 -> 36.098 s (+3.23 %) (=0 restores the full teacher-forced pass)", false, true},
        {"step-flag-deferred", "STRIX_GLM_STEP_FLAG", "1", "0",
         "Measurement: plain decode checks the layers' checkpoints with the head's (one host sync less per step), same bits (G-02)", false, true},
        {"spec-kda-tree-2", "STRIX_GLM_SPEC_KDA_TREE", "2", "1",
         "Measurement: two-barrier KDA verify tree, bitwise == 9-barrier tree, token vectors match --mtp 0, +2.8 %", true, true},
        {"xfer-boundary-fused", "STRIX_GLM_BOUNDARY", "1", "0",
         "Measurement: Xfer reduce +1.41 -> fused boundary ~+1.10 ms/token over local, bitwise", false, true},
        {"xfer-producer-publish", "STRIX_GLM_XB_PUBLISH", "1", "0",
         "Measurement: decode producers publish the exchanged partial (no copy + publish launch), tokens/logits/state identical; "
         "needs the fused boundary", false, true},
        {"moe-fast", "STRIX_GLM_MOE", "fast", "ref",
         "Measurement: FastMoe matches DefaultMoe bitwise (real TP2 slices); raw-only experts (fits GTT)", false, false},
        // =7 restores the previous large-call core (X2), =3 v3 for every call; the baseline restores v1.
        {"pf-exact-moe-auto", "STRIX_GLM_PF_EXACTMOE_V", "auto", "1",
         "Measurement: exact MoE auto (v14 through the X3 core with row-bucketed tiles and folded remainders for calls >= 128 rows, v3 with row buckets below), outputs bitwise; 8K TTFT -19.5 % and 1K -15 % vs the X2 core; MoE call -3..-6 % vs v11", true, true},
        {"pf-exact-moe-plan", "STRIX_GLM_PF_EXACTMOE_PLAN", "device", "host",
         "Measurement: exact MoE device plan (pairs/tiles/groups built on the GPU, byte-equal to the host plan; no route download or host sync per MoE call)", false, true},
        {.name = "pf-exact-x",
         .env = "STRIX_GLM_PF_EXACT_X",
         .on = "auto",
         .off = "0",
         .receipt = "Measurement: exact X3 prefill linear core (scalar activations, eight rows per wave) for calls >= 64 rows (TM16 below; the former floor was 2048: X3 is 0.44-0.62 of TM16 at 256-1024 rows), bitwise; 8K TTFT -14.3 % vs X2",
         .app_sets = true,
         .in_baseline = true},
        {"pf-obar-v10", "STRIX_GLM_PF_OBAR", "10", "2",
         "Measurement: MLA o-bar v10 (v7 staging 2 k per batch, 18 KB LDS: 4 CTAs per WGP) bitwise == v7 / v5, 7.1 / 8.5 / 8.5 / 9.5 vs v7 7.9 / 9.3 / 9.3 / 10.3 us/row per DSA layer at t0 0 / 4096 / 12288 / 28672 (=7 restores v7, =5 v5)", false, true},
        {"pf-scores-v7", "STRIX_GLM_PF_SCORES", "7", "2",
         "Measurement: MLA scores v7 (v6 in 256-row grid groups) bitwise == v6 / v5, 4.90 / 6.08 / 7.87 / 9.89 vs v6 4.96 / 8.42 / 9.41 / 10.46 us/row per DSA layer at t0 0 / 4096 / 12288 / 28672 (=6 restores v6)", false, true},
        {"pf-mla-gemm-v3", "STRIX_GLM_PF_MLA_GEMM", "3", "2",
         "Measurement: MLA absorb / out GEMM v3 (128x128 VALU tiles, same ascending-k FMA chains) bitwise == v2 on the pair at 8K / 32K, MLA GEMM 0.715 -> 0.425 s (8K) and 2.853 -> 1.628 s (32K) per rank (=2 restores v2, =1 legacy)", false, true},
        {"pf-kda-scan-v6", "STRIX_GLM_PF_KDA_SCAN", "6", "1",
         "Measurement: KDA scan v6 (v5 with the prep fused into the scan through LDS, non-finite test on the final state) bitwise == v5 / v3 / v1 and decode, prep + conv + scan 2.02 -> 1.82 us/row per KDA layer at C=4096 (2.00 -> 1.82 at C=2048; v5 0.83 + 0.00 + 1.19; =5 restores v5, =3 v3)", false, true},
        {"pf-indexer-v3", "STRIX_GLM_PF_IDX", "3", "1",
         "Measurement: indexer scores v3 same keys as v2, 5.3 vs 9.6 us/row per DSA layer at t0 28672 (=2 restores v2)", false, true},
        {"pf-select-v2", "STRIX_GLM_PF_SELECT", "2", "1",
         "Measurement: indexer select v2 same token lists as v1, 0.38 vs 0.99 us/row at t0 28672, 0.08 vs 0.50 at t0 4096", false, true},
        {"pf-merge-v2", "STRIX_GLM_PF_MERGE", "1", "1",
         "Candidate: wave-scan cross-window indexer merge (select v2 schedule on the retained + window view, same lists as v1 by construction; =2 opt-in pending the device A/B)", false, false},
        {"pf-dense-rows-v4", "STRIX_GLM_PF_DENSE_ROWS", "4", "1",
         "Measurement: prefill dense rows v4 runs the exact projections on the shared FMA-rows core, same ascending fmaf chain, bitwise == v3; exact two-node prefill 12.68 / 12.69 s vs 12.81 s at 8,192 tokens, logits / state / token hashes equal (=3 restores v3). Dense rows v3 groups the projections of one input (KDA f_a / g_a / b, DSA wk / gate / weights_proj) in one 128 x 64 launch, same ascending fmaf chain, bitwise == v2; grouped calls 6.77 vs 9.33 ms (KDA) and 6.62 vs 8.98 ms (DSA) at 8192 rows; TTFT 14.34 -> 14.29 s at 8,192 tokens (=2 restores v2, =1 v1)", false, true},
        {"pf-dense-form-auto", "STRIX_GLM_PF_DENSE_FORM", "0", "0",
         "Guard: physical form of dense rows v4 (shared FMA-rows core), read only with STRIX_GLM_PF_DENSE_ROWS=4: 0 selects the form per shape, 1..7 force one form where the shape admits it (diagnostic; every form gives the same bytes)", false, true},
        {"spec-arbiter", "STRIX_SPEC_ARBITER", model_data::glm_5_3_flash::drafter::policy::hip::lookup ? "1" : "0", "0",
         "The shared arm selector compares MTP, one-row verify and context lookup using the replicated cost table (=0 keeps the MTP chain alone)", false, true},
        {"max-rows-auto", "STRIX_GLM_MAX_ROWS_AUTO", "1", "0",
         "Measurement: exact 8192 vs 4096 rows, 8K TTFT -4 %, 32K 116.3 -> 109.9 s (-5.5 %); +7.3 GiB per rank", false, true},
        {"pf-staged", "STRIX_GLM_PF_STAGED", "1", "0",
         "Measurement: pipelined prefill exchanges through the coherent staging views; pair ABBA -0.8 % 1K / -0.9 % 8K TTFT, logits bitwise", false, true},
        {"pf-hc-fuse", "STRIX_GLM_PF_HC_FUSE", "1", "0",
         "Measurement: mHC expand + next-site norm fused (F not materialised), logits bitwise; pair ABBA x2 -1.1 % 1K / -1.3 % 8K TTFT", false, true},
        {"pf-mixnorm", "STRIX_GLM_PF_MIXNORM", "1", "0",
         "Measurement: mHC mix collapse + RMSNorm in one kernel (same operation order), logits bitwise on the pair at 1K / 8K / 32K; 8K TTFT 15.07 -> 14.95 s, 32K 63.23 -> 62.23 s (=0 restores the two-kernel path)", false, true},
        {"pf-sumexp", "STRIX_GLM_PF_SUMEXP", "1", "0",
         "Measurement: TP2 partial sum formed on load by the fused mHC expand (rank order, the sum2 expression; summed rows not stored), logits bitwise on the pair; seam sum + fused expand 4.26 -> 3.91 ms per call, 8,192-token TTFT 14.55 -> 14.17 s with dense rows v3 and the output-bar v10 (=0 restores sum2 + expand)", false, true},
        {"pf-hc-hoist", "STRIX_GLM_PF_HC_HOIST", "1", "0",
         "Measurement: the fused mHC expand issues its loads (y, or y0 + y1 with the partial sum on load) ahead of its 16 dependent steps, bitwise on the device stress set (47 checks, 0 failures) (=0 keeps the loads inside each step)", false, true},
        {"pf-hc-expand-bw", "STRIX_GLM_PF_HC_EXPAND_BW", "1", "0",
         "Measurement: fused mHC expand + norm on the shared row expansion (src/core/hc_expand_rows.hpp; mix in registers, X / y loaded once, streaming stores), same bits (device fixture vs the original one-row kernel; pair logits / state / tokens fnv equal); replaces the two-row kernel (removed). Pair 8K exact, ABAB, two runs per arm: prefill cold / warm 13.84 / 14.56 s (two-row) vs 13.81 / 14.50 s, no change beyond the spread; the traced 10.8 -> 2.2 ms per call was the GPU share each kernel got beside the other prefill stream, isolated the shared kernel costs the same as the one-row kernel (=0 restores the one-row kernel)", false, true},
    };
    return items;
}

// Options with no value (everything else the rank app accepts takes exactly one value).
inline bool is_value_free(const std::string& a) {
    return a == "--g3-sweep" || a == "--pf-install-before-load" || a == "--pf-swap-moe" || a == "--mem-plan" ||
           a == "--profile" || a == "--tf-check" || a == "--baseline" || a == "--print-effective-config" ||
           strix::session::speculation_opt_out_argument(a);
}

// Gate / measurement modes that install their own prefill path (prefill auto -> ref under them).
inline bool is_reference_gate(const std::string& a) {
    return a == "--ab" || a == "--aba" || a == "--g3-sweep" || a == "--aba-attn3" || a == "--aba-xch" || a == "--g4" ||
           a == "--tf" || a == "--spec-oracle" || a == "--spec-run" || a == "--state-in" || a == "--state-out" ||
           a == "--mtp-prefill-gate" || a == "--pf-gate" || a == "--pf-ttft" || a == "--pf-null-study";
}

// The part of the command line the defaults depend on (args = argv[2..], i.e. without program and MODEL_DIR).
struct Request {
    strix::profile::Inputs product;
    std::uint32_t world = 2;
    std::optional<std::string> identity, prefill, decode_xch;
    std::optional<bool> mtp, mtp_spec;
    std::optional<unsigned> max_rows;
    bool decode = false;
    unsigned mtp_k = 3;
    bool adaptive = true;
    bool spec = false, g3 = false, decode_or_batch = false, mem_plan = false, reference_gate = false;
    unsigned idcheck = 0;
    std::string xch = "comm";
    bool baseline_flag = false, print = false, no_mtp = false;  // no_mtp: shared speculation opt-out
    // Architecture of the device this process bound ("gfx1151"), named by the app from the device binding: the startup
    // scope of the pair rows (pf_wire_bf16). Empty (no device bound: inspection, host checks): the adapter resolves
    // for the measured pair device.
    std::string startup_device{};
    // True when a direct DeviceExchange (usb4gpu / RDMA GPU-direct) is open on the communicator: auto seqpar and
    // default Xfer decode decline in favor of DeviceExchange unless explicitly forced.
    bool direct_available = false;
};

inline Request scan(std::vector<std::string> args) {
    Request r;
    strix::profile::take_options(product_profile_engine, args, r.product);
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (is_reference_gate(a)) r.reference_gate = true;
        if (a == "--deploy-check") continue;
        if (is_value_free(a)) {
            if (a == "--mem-plan") r.mem_plan = true;
            else if (a == "--baseline") r.baseline_flag = true;
            else if (a == "--print-effective-config") r.print = true;
            else if (strix::session::speculation_opt_out_argument(a)) r.no_mtp = true;
            continue;
        }
        if (i + 1 >= args.size()) break;  // the app's own parser reports the missing value
        const std::string& v = args[++i];
        if (a == "--world") r.world = static_cast<std::uint32_t>(std::stoul(v));
        else if (a == "--identity") r.identity = v;
        else if (a == "--prefill") r.prefill = v;
        else if (a == "--mtp") r.mtp = std::stoul(v) != 0;
        else if (a == "--max-rows") r.max_rows = static_cast<unsigned>(std::stoul(v));
        else if (a == "--mtp-spec") {
            if (v != "0" && v != "1") throw std::invalid_argument("--mtp-spec 0|1");
            r.mtp_spec = v == "1";
        }
        else if (a == "--mtp-k") {
            const auto k = std::stoul(v);
            if (k > 7) throw std::invalid_argument("--mtp-k 0..7");
            r.mtp_k = static_cast<unsigned>(k);
        }
        else if (a == "--mtp-adaptive") {
            if (v != "0" && v != "1") throw std::invalid_argument("--mtp-adaptive 0|1");
            r.adaptive = v == "1";
        }
        else if (a == "--spec") r.spec = std::stoul(v) != 0;
        else if (a == "--decode-xch") r.decode_xch = v;
        else if (a == "--xch") r.xch = v;
        else if (a == "--idcheck") r.idcheck = static_cast<unsigned>(std::stoul(v));
        else if (a == "--g3") r.g3 = !v.empty();
        else if (a == "--decode" || a == "--batch") {
            const bool on = std::stoul(v) != 0;
            r.decode_or_batch = r.decode_or_batch || on;
            if (a == "--decode") r.decode = on;
        }
    }
    return r;
}

inline bool env_is(const EnvGet& env, const char* k, const char* v) {
    const char* e = env(k);
    return e != nullptr && std::string(e) == v;
}

inline bool baseline_requested(const Request& r, const EnvGet& env) {
    return r.baseline_flag || env_is(env, "STRIX_GLM_BASELINE", "1");
}

// The tier of a product launch that names none: the model preset (models/glm-5.3-flash.toml presets.default), as
// `strix run` resolves it. strix-glm5-rank and strix-glm5-serve apply it at their argument boundary, before scan();
// scan() and the shared resolver keep their own default column, so a request built in code resolves as written.
// Kept as written: an explicit tier word (a bare --profile is the kernel-timing switch, not a tier), --baseline /
// STRIX_GLM_BASELINE=1 (the old path of every item) and the gate / measurement modes, which own their reference path.
inline constexpr std::string_view kImplicitProfile = "turbo";
inline std::vector<std::string> with_model_preset(std::vector<std::string> args, const EnvGet& env) {
    if (env_is(env, "STRIX_GLM_BASELINE", "1")) return args;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view a = args[i];
        if (a == "--baseline" || a == "--g3" || a == "--idcheck" || is_reference_gate(args[i])) return args;
        if (a == "--profile" && i + 1 < args.size() && strix::profile::is_name(args[i + 1])) return args;
        if (a.starts_with("--profile=") && strix::profile::is_name(a.substr(10U))) return args;
    }
    args.emplace_back("--profile");
    args.emplace_back(kImplicitProfile);
    return args;
}

// Exact chunked prefill is also available with MTP fill for normal self-speculation. Gate and legacy MTP-only modes
// keep reference prefill; r1b-all, G3/smoke and --idcheck retain their existing exclusions.
inline std::string resolve_prefill_auto(bool mtp, bool spec, bool g3_only, bool smoke_head, bool /*mem_plan*/, bool r1b_all,
                                        unsigned idcheck, bool reference_gate, bool mtp_spec = false) {
    return (mtp_spec || (!mtp && !spec)) && !g3_only && !smoke_head && !r1b_all && idcheck == 0 && !reference_gate ? "gemv" : "ref";
}

struct Value {
    std::string value;
    std::string source;  // default | explicit | baseline | auto-8192 | auto-4096-memory
};

// Coupled shares the target draw with plain decoding. Rejection preserves the distribution and is explicit.
enum class SampledMtp { off, coupled, rejection };
struct SampledMtpPolicy {
    SampledMtp route = SampledMtp::coupled;
    std::string source = "builtin";  // builtin | explicit
    [[nodiscard]] bool on() const noexcept { return route != SampledMtp::off; }
    [[nodiscard]] const char* name() const noexcept {
        return route == SampledMtp::coupled ? "coupled" : route == SampledMtp::rejection ? "rejection" : "off";
    }
    // Versioned identity of the decode route (printed in the effective receipt, hashed into the pair's hello).
    [[nodiscard]] const char* identity() const noexcept {
        return route == SampledMtp::coupled     ? kSampledMtpCoupledIdentity
               : route == SampledMtp::rejection ? kSampledMtpRejectionIdentity
                                                : "none";
    }
    // Acceptance rule of the sampler options (off: the shared default, as before this row existed).
    [[nodiscard]] strix::SampledAcceptance acceptance() const noexcept {
        return route == SampledMtp::coupled ? strix::SampledAcceptance::coupled : strix::SampledAcceptance::rejection;
    }
};

// The all-on record of the row (all_on_engaged.hpp): why a resolved sampled-MTP route does not run in this server
// (nullptr: it runs, or the row is off). Sampled requests reach MTP only with MTP self-speculation on and sampling served.
[[nodiscard]] inline const char* sampled_mtp_decline(const SampledMtpPolicy& policy, bool mtp_on, bool sampling) noexcept {
    if (!policy.on()) return nullptr;
    if (!mtp_on) return "MTP self-speculation is off in this run";
    if (!sampling) return "this server does not serve sampled requests";
    return nullptr;
}

inline constexpr std::string_view kHcWmmaIdentity = "glm-pf-hc-proj-f16-v1";

struct Effective {
    std::optional<strix::profile::Resolution> product;
    bool baseline = false;
    bool direct_available = false;
    // BF16 prefill wire (glm-pf-wire-bf16-v1): the FAST / TURBO default of the pair, or an explicit
    // STRIX_GLM_PF_WIRE_BF16=1 on the same route. wire_bf16_profile: the tier selected it (apply_env then exports
    // the switch for the exchange). wire_bf16_source is the
    // receipt source of the effective value: default, profile, explicit, baseline or route-declined.
    bool wire_bf16_on = false, wire_bf16_profile = false;
    bool wire_int8_on = false, wire_int8_profile = false;
    std::string wire_bf16_source = "default";
    // Qualification of the effective wire, derived from the pair table (glm_pair_profile_table.hpp kFastGatePfWireBf16
    // and its startup row): "none" with FP32 messages, "fast-gate-v2-pass" on the measured pair (two ranks of the
    // row's device), "unmeasured-device" for an explicit 1 elsewhere. Receipts and the engine's wire line print it.
    std::string wire_bf16_qualification = "none";
    std::uint32_t world = 2;
    bool kv_shard = false, kv_shard_auto = false;
    // The sharded KV layout is a FAST identity (kvshard::numerical_identity: the rank merge changes the reduction
    // order). kv_shard_fast: the request's tier admits it (--profile fast or turbo, baseline off). Under EXACT and
    // QUALITY an explicit 1 is refused and `auto` only chooses among the replicated (contract-preserving) layouts.
    bool kv_shard_fast = false;
    Value identity, prefill_requested, mtp, mtp_spec, spec, decode_xch, max_rows;
    Value prefill_units;  // STRIX_GLM_SERVE_PREFILL_UNITS (serving-only)
    // Split-producer chunk frames of the decode exchanges (xport/split_frame.hpp; STRIX_XPORT_SPLIT_ROWS = 0 | 1 | unset).
    // Resolved here once for CLI and serve (one resolver); the engine decides per step with split_policy.on(rows).
    strix::xport::SplitFramePolicy split_policy;
    Value split_frame;
    // Decode-join wire format (STRIX_GLM_XPORT_FMT = f32 | bf16 | i8b64 | i4b64, default f32) and late retirement of
    // recorded rounds (STRIX_GLM_PAIR_RUN_AHEAD = 0 | 1, default 0), resolved by xport/pair_exchange_adapter.hpp once
    // for CLI and serve. Both defaults are the incumbent path; the wire identity is empty at f32.
    strix::xport::PairWire decode_wire;
    strix::xport::PairRunAhead pair_run_ahead;
    // Hybrid sidecar overlay (STRIX_HYBRID_ROT_LUT_PACK, strix/weight/hybrid_rot_lut_overlay.hpp): opt-in, off when
    // unset. The shared resolver applies the tier rule for one rank and for the pair alike; the engine opens the pack.
    strix::weight::hybrid_rot_lut::Resolution hybrid_rot_lut;
    // The shared family multipliers this engine does not bind (strix/family_unbound_levers.hpp): a set
    // STRIX_PAGED_KV_MODE or STRIX_ROT_LUT_PACK is refused by name in resolve(); a set STRIX_BLOCK_DRAFT_BURST or
    // STRIX_PAGED_TRIGRAM_LOOKUP is a decline record here. Empty when none is set.
    strix::family_unbound::Resolution unbound_levers;
    ModelFacts head;
    bool mtp_spec_candidate = false;
    unsigned kmax = 3;
    bool adaptive = true;
    bool spec_arbiter = false;  // STRIX_SPEC_ARBITER (env_items row; MTP decode only)
    SampledMtpPolicy sampled_mtp;  // row serve_sampled_mtp (resolve_sampled_mtp)
    bool prefill_hc_wmma = false;
    bool prefill_hc_bank = false;  // STRIX_GLM_PF_HC_BANK=1: resident FP16 fn for that projection (residency, same bits)
    std::string prefill;  // resolved: gemv | ref | wmma
    std::string xch;
    std::map<std::string, Value> env;  // env name -> effective value
    std::shared_ptr<const strix::weight::FamilyPlans> weight_plans{};
};

// The row's value comes from the shared profile resolution of the pair table: the request's own resolution when it has
// one (a profile, --allow-pending or a weight request), else the same table resolved for the default column (which
// exports nothing: only an explicit STRIX_GLM_SERVE_SAMPLED_MTP sets the row). Values: unset or 0 (off), coupled,
// rejection; anything else is refused. A set STRIX_MTP_SAMPLED_ACCEPT (shared sampler switch) must name the same rule.
inline void resolve_sampled_mtp(Effective& e, const EnvGet& env) {
    std::optional<strix::profile::Resolution> own;
    if (!e.product) {
        strix::profile::Inputs inputs;
        inputs.env = env;
        own = strix::profile::resolve(product_profile_engine, inputs);
    }
    const auto* row = (e.product ? *e.product : *own).find("serve_sampled_mtp");
    if (row == nullptr) throw std::logic_error("pair profile table: row serve_sampled_mtp missing");
    const bool set = row->status == strix::profile::Status::explicit_env || row->status == strix::profile::Status::off;
    const std::string& v = row->value;
    SampledMtpPolicy p;
    p.source = set ? "explicit" : "builtin";
    if (set && v == "0") p.route = SampledMtp::off;
    else if (!set) p.route = SampledMtp::coupled;
    else if (v == "coupled") p.route = SampledMtp::coupled;
    else if (v == "rejection") p.route = SampledMtp::rejection;
    else throw std::invalid_argument("STRIX_GLM_SERVE_SAMPLED_MTP must be 0, coupled or rejection (got '" + v + "')");
    if (p.on()) {
        if (const char* a = env("STRIX_MTP_SAMPLED_ACCEPT"); a != nullptr && *a != '\0' && std::string(a) != p.name())
            throw std::invalid_argument(std::string("STRIX_MTP_SAMPLED_ACCEPT=") + a + " conflicts with STRIX_GLM_SERVE_SAMPLED_MTP=" +
                                        p.name() + ": the GLM row names the acceptance rule (unset the shared switch)");
    }
    if (p.route == SampledMtp::rejection) {
        const auto profile = e.product ? e.product->profile : strix::profile::Name::standard;
        if (profile != strix::profile::Name::fast && profile != strix::profile::Name::turbo)
            throw std::invalid_argument("STRIX_GLM_SERVE_SAMPLED_MTP=rejection changes per-seed tokens: only --profile fast or "
                                        "turbo admits it (coupled keeps plain sampling's tokens)");
        e.product->engine_overrides.push_back("STRIX_GLM_SERVE_SAMPLED_MTP=rejection");
    }
    e.sampled_mtp = p;
}

// Device/link/layout eligibility is voted on both ranks before resolving a live request.
struct PrefillWork {
    bool pair_ready = false;
    std::uint64_t prompt = 0, capacity = 0;
    unsigned rows = 0, lanes = 0, generated = 0;
    // Scratch storage of the admitted layout (routed or the original full arena): no arithmetic change, but part of the
    // execution key, so a receipt measured on one storage (the TURBO literal rows: routed) decides only that storage.
    bool routed_scratch = true;
    // The pair link layout of the run (strix::dist::LinkLayout::key(), one of kMeasuredPrefillLayouts): part of the
    // execution key, so a literal row timed on one layout decides only that layout.
    std::string_view link = kMeasuredPrefillLayouts[0];
    // The promotion scope of the run (profile::PromotionScope, read once per process when promotion_key_wanted()):
    // the full device product and the pack / route / rank scope of the promotion key. Empty: no promotion row decides.
    std::string_view product{};
    strix::profile::LadderScope scope{};
    bool promotion_only = false;
    bool mtp = true;
};

// Whether a GLM run spells the promotion key: a sealed pf_wmma promotion row, or STRIX_PROMOTION_KEY=1 (the captures
// of a promotion). Only then the rank reads its promotion scope (profile::promotion_scope()).
inline bool promotion_key_wanted(const EnvGet& env) {
    const char* request = env(std::string(strix::profile::kPromotionKeySwitch).c_str());
    return strix::profile::promotion_key_wanted(product_ladder_rows, request != nullptr ? request : "");
}
inline void apply_promotion_scope(PrefillWork& work, const strix::profile::PromotionScope& scope) {
    if (!scope.known()) return;
    work.product = scope.product;
    work.scope = scope.scope();
}

// One prompt's prefill lane; reserved slot capacity is not a workload lane.
inline PrefillWork single_lane_prefill(bool ready, std::uint64_t prompt, std::uint64_t capacity,
                                       unsigned rows, unsigned generated, bool routed_scratch = true,
                                       std::string_view link = kMeasuredPrefillLayouts[0]) {
    return {ready, prompt, capacity, rows, 1U, generated, routed_scratch, link};
}

// Serve uses the same unscoped bands for a fresh whole prompt. Beyond them it can capture or match a scoped
// receipt for this served execution, while the ordinary CLI literal remains unavailable.
inline PrefillWork serve_prefill_work(bool pair_ready, bool fresh, std::uint64_t prompt, std::uint64_t capacity,
                                      unsigned rows, unsigned generated, bool routed_scratch,
                                      std::string_view link = kMeasuredPrefillLayouts[0],
                                      const strix::profile::PromotionScope& promotion = {}, unsigned lanes = 1U) {
    const bool promotion_only = prompt > kPrefillBandMaxPrompt || lanes != 1U || rows != kTurboPrefillRows;
    auto work = single_lane_prefill(pair_ready && fresh,
                                    prompt, capacity, rows, generated, routed_scratch, link);
    work.lanes = lanes;
    apply_promotion_scope(work, promotion);
    work.promotion_only = promotion_only;
    return work;
}

inline strix::profile::JointWorkload prefill_workload(const PrefillWork& work) {
    return {work.prompt, work.capacity, work.lanes, work.rows, work.rows, 1, 0, work.generated};
}

// The slot capacity is storage this adapter reserves for the request (the prompt and its generation budget): it
// changes no prefill arithmetic, and the scratch layout it admits is part of `settings`. The promotion key therefore
// spells it `context=request`, and a sealed band decides every capacity that holds the prompt.
inline std::string prefill_promotion_execution(const PrefillWork& work, std::string_view settings) {
    return strix::profile::ladder_promotion_execution(
        {"hip", work.product, prefill_workload(work), settings, work.scope},
        strix::profile::PromotionCapacity::request_sized);
}

// The pair has already admitted its layout and storage. Keep the actual chunk
// and lane count in the key even when benchmarking an unsealed shape.
inline bool provisional_prefill_band(const Request& r, const PrefillWork& work) {
    return r.product.allow_pending &&
        (r.product.profile == strix::profile::Name::fast || r.product.profile == strix::profile::Name::turbo) &&
        work.pair_ready && prefill_benchmark_shape(work.prompt, work.rows, work.lanes);
}

inline std::optional<strix::profile::Resolution> resolve_product(const Request& r, const EnvGet& env, bool baseline,
                                                                const PrefillWork& work = {}) {
    const auto profile_env = [&](const char* key) -> const char* {
        const char* value = env(key);
        // GLM uses exact WMMA rescoring for an empty switch. Explicit 0 is the exact VALU route.
        if (value != nullptr && *value == '\0' && std::string_view(key) == "STRIX_IDX_WMMA") return "exact";
        return value;
    };
    namespace p = strix::profile;
    if (!r.product.profile && !r.product.allow_pending && !p::turbo::has_weight_request(r.product.weights, env))
        return std::nullopt;
    auto inputs = r.product;
    inputs.env = profile_env;
    // Startup scope of the pair rows (pf_wire_bf16): this adapter runs on HIP; the device is the one the app bound
    // (Request::startup_device), and a two-rank run is the pair the row was measured on.
    if (inputs.backend.empty()) inputs.backend = std::string(kWireStartupBackend);
    if (inputs.startup_device.empty() && r.world == 2)
        inputs.startup_device = r.startup_device.empty() ? std::string(kWireStartupDevice) : r.startup_device;
    const auto settings = prefill_settings(work.link, work.routed_scratch, work.mtp);
    const auto workload = prefill_workload(work);
    // Historical band receipts bind a compatibility key for this execution. Only supply that key for the measured
    // chunk; otherwise binding it would qualify an unmeasured chunk merely because its prompt lies in the band.
    // Scoped promotions keep their own execution key, and explicit/provisional admission is resolved separately.
    const auto execution = work.pair_ready && !work.promotion_only && work.rows == kTurboPrefillRows
        ? p::ladder_execution({"hip", kTurboPrefillDevice, workload, settings}) : std::string{};
    const auto promotion = work.pair_ready
        ? prefill_promotion_execution(work, settings) : std::string{};
    inputs.regime = {p::Phase::prefill, work.prompt, work.lanes,
                     execution.empty() && promotion.empty() ? std::string_view{} : kTurboPrefillDevice, execution};
    inputs.regime.promotion_execution = promotion;
    // The BF16 wire (pf_wire_bf16) is additive and startup-scoped: its own row decides it once per process, on the
    // backend and device, with no execution key. The request-band receipts of the other rows (pf_wmma: the FAST bands,
    // the recorded TURBO execution, sealed promotions) were captured without it and are keyed as recorded: those cells
    // resolve with the wire at its builtin, which ladder keys omit, and the wire's own cell is resolved beside them.
    // The switch the tier exports at startup (apply_env) therefore never enters a key either.
    constexpr std::string_view kWireRow = "pf_wire_bf16";
    auto keyed = inputs;
    keyed.env = [&profile_env](const char* key) -> const char* {
        return std::string_view(key) == "STRIX_GLM_PF_WIRE_BF16" ? "0" : profile_env(key);
    };
    auto product = p::resolve(product_profile_engine, keyed);
    {
        const auto wire = p::resolve(product_profile_engine, inputs);
        for (auto& entry : product.entries)
            if (entry.lever->name == kWireRow) entry = *wire.find(kWireRow);
    }
    // Baseline vetoes profile additions; explicit environment values still win.
    if (baseline) for (auto& entry : product.entries) {
        if (strix::profile::applied(entry.status) ||
            (entry.lever->name == "pf_wmma" && entry.ladder_lowered)) {
            entry.value = std::string(entry.lever->off);
            entry.status = strix::profile::Status::off;
            entry.reason = "baseline";
            entry.ladder.clear();
            entry.ladder_lowered = false;
        }
    }
    // pf_wmma is profile-owned per prompt (select_prefill_wmma opens the bundle in a ProfileScope; the switch is never
    // exported). The shared benchmark opt-in does not know the regime, so it opens the cell only inside the declared
    // provisional band, where the bundle then runs stamped unqualified. Anywhere else it would only rename the cell in
    // the receipt: report the exact cores that run. STRIX_GLM_PF_WMMA=1 forces the bundle.
    const bool provisional = provisional_prefill_band(r, work);
    for (auto& entry : product.entries) {
        if (entry.lever->name != "pf_wmma" || entry.status != strix::profile::Status::unqualified || provisional) continue;
        entry.value = std::string(entry.lever->builtin);
        entry.status = strix::profile::Status::builtin;
        entry.reason = "per-prompt cell: outside the admitted benchmark shapes";
        entry.ladder.clear();
        entry.ladder_lowered = false;
    }
    // These GLM routes inherit the umbrella after the baseline veto. Only report the inherited
    // value: the runtime owns the fallback and must still see the original environment.
    const bool wmma = product.find("pf_wmma")->value == "1";
    for (auto& entry : product.entries) {
        using strix::profile::Status;
        const auto name = entry.lever->name;
        if (name != "mla_wmma" && name != "kda_wmma" && name != "attn_wmma") continue;
        if (entry.status == Status::builtin || (entry.status == Status::pending && wmma) ||
            (entry.status == Status::explicit_env && entry.value.empty())) {
            entry.value = wmma ? "1" : "0";
            entry.status = Status::builtin;
            entry.target.clear();
            if (wmma) {
                entry.reason = "inherits pf_wmma";
                entry.ladder.clear();
                entry.ladder_lowered = false;
            }
        } else if (name == "mla_wmma" &&
                   (entry.status == Status::explicit_env ||
                    (entry.status == Status::off && entry.requested == "off"))) {
            // MLA uses the legacy first-character parser with the umbrella as its default.
            const bool matches = strix::detail::env_flag_matches(
                entry.value.c_str(), wmma ? "0" : "1", EnvFlagMatch::first_character);
            entry.value = (wmma != matches) ? "1" : "0";
            entry.status = entry.value == "1" ? Status::explicit_env : Status::off;
        }
    }
    return product;
}

// The ordinary pair workload of a lossy profile (FAST or TURBO): the only requests whose prefill the ladder rows of
// pf_wmma can decide per prompt. Anything else keeps the startup resolution (the exact cores unless switched explicitly).
// --allow-pending keeps that workload: the shared benchmark arm opens FAST cells only, and the FAST column proposes no
// other prefill arithmetic (fast_column_prefill_is_bundle), so the rows still decide each prompt and the provisional
// long band opens the same bundle (resolve_product keeps the benchmark cell there and nowhere else).
inline bool plain_lossy_prefill(const Effective& e) noexcept {
    return e.mtp_spec.value == "0" && e.mtp.value == "0" && e.spec.value == "0";
}

inline PrefillWork key_prefill_work(const Effective& e, PrefillWork work) noexcept {
    if (plain_lossy_prefill(e)) work.mtp = false;
    return work;
}

// CLI admission for the measured pair prefill regime: MTP runs require mtp_spec_on; plain runs require
// !mtp_spec_on with the resolved plain-only state (so a post-resolve fallback of mtp_spec_on never keys as -mtp-).
inline bool cli_measured_prefill_admitted(bool startup_handshake, bool mtp_spec_on, const Effective& e,
                                          bool measured_layout, bool embeds_empty, bool bitcalc_empty) noexcept {
    const bool mode_ok = mtp_spec_on ? e.mtp_spec.value == "1" : plain_lossy_prefill(e);
    return startup_handshake && mode_ok && measured_layout && embeds_empty && bitcalc_empty;
}

inline bool ordinary_lossy_prefill(const Request& r, const Effective& e) {
    return (r.product.profile == strix::profile::Name::fast || r.product.profile == strix::profile::Name::turbo) &&
        !e.baseline && r.world == 2 && r.xch == "comm" && r.decode && !r.reference_gate &&
        !r.mem_plan && r.idcheck == 0 && e.prefill == "gemv" && e.identity.value == "r1b" &&
        (e.mtp_spec.value == "1" || plain_lossy_prefill(e)) && e.decode_xch.value == "xfer" &&
        e.kmax == 3 && e.adaptive && !e.kv_shard && !e.kv_shard_auto;
}

inline bool measured_prefill_switches(const Effective& e, const EnvGet& env) {
    if (e.prefill_hc_wmma) return false;  // different numerical composition from the qualified rows
    for (const auto& row : env_items()) {
        const std::string_view name = row.name;
        // These three controls are priced by the admitted layout/row count, not the request.
        if (name == "pf-scratch" || name == "pf-attn-qwin" || name == "max-rows-auto") continue;
        if (e.env.at(row.env).value != row.on) return false;
    }
    for (const auto& [key, value] : std::initializer_list<std::pair<const char*, const char*>>{
            {"STRIX_GLM_PF_EXACT_X_MIN_ROWS", "32"}, {"STRIX_GLM_PF_EXACT_LIN", "1"},
            {"STRIX_GLM_PF_KDA_PACK", "0"}, {"STRIX_GLM_PF_ATTN_WMMA_T", "16"},
            {"STRIX_GLM_PF_MLA_QT16", "1"}, {"STRIX_GLM_PF_MLA_GEMM_HEADS", "1"},
            {"STRIX_GLM_PF_X16", "1"}, {"STRIX_GLM_PF_STREAMS", "2"},
            {"STRIX_GLM_PF_IU4", "0"}, {"STRIX_GLM_PF_WMMA", "1"},
            {"STRIX_GLM_PF_MLA_WMMA", ""}, {"STRIX_GLM_PF_KDA_WMMA", ""}, {"STRIX_GLM_PF_ATTN_WMMA", ""},
            {"STRIX_GLM_PF_EXACT_MOE", ""}, {"STRIX_GLM_PF_EXACTMOE_X_MIN_ROWS", ""},
            {"STRIX_GLM_PF_WMMA_CP", ""}, {"STRIX_GLM_PF_WMMA_LIVE_FRAG", ""},
            {"STRIX_GLM_PF_WMMA_ROWS", ""}, {"STRIX_GLM_PF_WMMA_SHARED128", ""},
            {"STRIX_GLM_PF_WMMA_SPLIT", ""}, {"STRIX_GLM_PF_WMMA_TAIL128", ""},
            {"STRIX_GLM_PF_SCORE_OUT", ""}, {"STRIX_GLM_PF_TOPK_OVERLAP", ""}}) {
        const char* configured = env(key);
        if (configured && *configured && std::string_view(configured) != value) return false;
    }
    return true;
}

// Called for a whole prompt, after pair agreement and the final chunk/layout admission. The composition, the chunk and
// the lane count are part of the receipt key. Structural admission does not impose the old 8K/single-lane ceiling;
// automatic selection still needs a matching receipt. Explicit 1 can exercise unqualified regimes, and so can
// --allow-pending of a lossy profile inside the benchmark band (stamped unqualified). 0 always wins.
inline bool select_prefill_wmma(const Request& r, const Effective& e, const EnvGet& env, const PrefillWork& work,
                                bool has_kda = true) {
    if (!work.pair_ready || !ordinary_lossy_prefill(r, e) || !measured_prefill_switches(e, env) ||
        work.prompt < kPrefillMinPrompt || work.rows == 0U || work.lanes == 0U)
        return false;
    const auto product = resolve_product(r, env, e.baseline, key_prefill_work(e, work));
    const auto* wmma = product->find("pf_wmma");
    using strix::profile::Status;
    const bool admitted = wmma->status == Status::set || wmma->status == Status::explicit_env ||
        (wmma->status == Status::unqualified && provisional_prefill_band(r, work));
    // All-MLA models (0 KDA layers, e.g. GLM-5.4) pass has_kda=false so they do not silently drop to exact cores
    // when kda_wmma is unset/0. GLM-5.3 defaults to has_kda=true (unchanged).
    const bool kda_ok = !has_kda || product->find("kda_wmma")->value == "1";
    return admitted && wmma->value == "1" &&
        product->find("mla_wmma")->value == "1" && kda_ok &&
        product->find("attn_wmma")->value == "1";
}

// The one eligibility rule of the TP2 sequence-parallel prefill exchange (Engine::Impl seqpar_eligible + install_prefill
// -> xfer::SeqparExchange): nullptr when the route can install it, else the reason it cannot. The BF16 prefill wire
// rides on that exchange only, so its resolver (explicit refusal, tier decline) and the pf-seqpar receipt use this
// predicate, and the engine refuses STRIX_GLM_PF_WIRE_BF16=1 when it does not install the exchange.
[[nodiscard]] inline const char* prefill_seqpar_decline(std::uint32_t world, std::string_view xch, bool kv_shard_any,
                                                        std::string_view prefill, unsigned max_rows,
                                                        std::string_view seqpar, bool direct_available = false) noexcept {
    if (seqpar == "0") return "disabled (STRIX_GLM_PF_SEQPAR=0)";
    if (world != 2) return "requires TP2";
    if (xch != "comm") return "external exchange";
    if (kv_shard_any) return "kv-shard policy";
    if (prefill != "gemv") return "prefill path does not support pipeline";
    if (max_rows < 2) return "max_rows < 2";
    if (direct_available && seqpar != "1") return "direct DeviceExchange";
    return nullptr;
}

// Numerical tier rule of the sharded KV layout (a FAST identity): only a lossy tier of a non-baseline run admits it.
// EXACT (no tier word or --profile exact), QUALITY (its arithmetic base is EXACT) and --baseline do not.
[[nodiscard]] inline bool kv_shard_tier_admits(const Effective& e) noexcept {
    if (e.baseline || !e.product) return false;
    return e.product->profile == strix::profile::Name::fast || e.product->profile == strix::profile::Name::turbo;
}

inline Effective resolve(const Request& r, const EnvGet& env, const ModelFacts& facts = {}, const PrefillWork& work = {}) {
    Effective e;
    e.baseline = baseline_requested(r, env);
    e.direct_available = r.direct_available;
    e.product = resolve_product(r, env, e.baseline);
    const char* src_b = e.baseline ? "baseline" : "default";
    // identity: STRIX_GLM_IDENTITY overrides --identity (engine rule)
    if (const char* v = env("STRIX_GLM_IDENTITY")) e.identity = {v, "explicit"};
    else if (r.identity) e.identity = {*r.identity, "explicit"};
    else e.identity = {e.baseline ? "r1" : "r1b", src_b};
    e.head = facts;
    e.kmax = r.mtp_k;
    e.adaptive = r.adaptive;
    std::optional<bool> requested = r.mtp_spec;
    if (!requested) if (const char* v = env("STRIX_GLM_MTP_SPEC")) {
        if (std::string(v) != "0" && std::string(v) != "1") throw std::invalid_argument("STRIX_GLM_MTP_SPEC=0|1");
        requested = std::string(v) == "1";
    }
    // The default decision is the shared one (spec/draft/speculation_default.hpp), as for every engine: --no-mtp and
    // STRIX_MTP=0 turn it off, an explicit --mtp-spec / STRIX_GLM_MTP_SPEC decides, otherwise the model's drafter
    // policy row ([drafter.policy.hip] mtp) applies outside the baseline. GLM keeps its precedence of an explicit
    // request over --baseline (exactness runs pair the R1 reference with MTP), so the baseline reaches the resolver
    // only when nothing was requested. Eligibility and the layer-45 asset check stay below; they gate explicit
    // requests too.
    strix::session::SpeculationRequest speculation_request;
    speculation_request.cli_opt_out = r.no_mtp;
    speculation_request.environment = env(strix::session::speculation_environment);
    speculation_request.baseline = e.baseline && !requested;
    speculation_request.explicit_speculation = requested.value_or(false);
    speculation_request.explicit_route = requested.has_value() && !*requested;
    const auto speculation = strix::session::resolve_speculation_default(
        {"GLM", true, true, model_data::glm_5_3_flash::drafter::policy::hip::mtp, false}, speculation_request);
    if (speculation.source == "cli-opt-out" || speculation.source == "env-opt-out") requested = false;
    const bool normal_decode = r.decode && !r.reference_gate && !r.mem_plan && r.idcheck == 0;
    const std::string requested_prefill = r.prefill.value_or(env("STRIX_GLM_PREFILL") ? env("STRIX_GLM_PREFILL") : "auto");
    const bool eligible = !env_is(env, "STRIX_GLM_SMOKE_HEAD", "1") && e.identity.value != "r1b-all" &&
                          r.xch == "comm" && requested_prefill != "wmma" && (r.world == 1 || r.world == 2);
    e.mtp_spec_candidate = normal_decode && speculation.enabled && r.mtp.value_or(true) && r.xch == "comm";
    const bool enabled = e.mtp_spec_candidate && eligible && facts.mtp_complete;
    e.mtp_spec = {enabled ? "1" : "0", requested ? "explicit" : src_b};
    if (r.mtp) e.mtp = {*r.mtp ? "1" : "0", "explicit"};
    else e.mtp = {enabled ? "1" : "0", src_b};
    if (e.mtp_spec_candidate && !facts.mtp_complete) e.mtp = {"0", "fallback"};
    e.spec = {enabled || r.spec ? "1" : "0", r.spec ? "explicit" : src_b};
    // prefill: --prefill wins over STRIX_GLM_PREFILL
    if (r.prefill) e.prefill_requested = {*r.prefill, "explicit"};
    else if (const char* v = env("STRIX_GLM_PREFILL")) e.prefill_requested = {v, "explicit"};
    else e.prefill_requested = {e.baseline ? "ref" : "auto", src_b};
    // Prefill units (serving-only): a long MTP prompt admitted beside decoding requests pauses at layer boundaries of
    // its max_rows pieces instead of being cut into token chunks. Default on (exact: the idle run's pieces and kernels;
    // FAST 8K beside one stream TTFT 15.20 -> 10.83 s, 3 runs per arm); 0 restores the token chunks.
    if (const char* v = env("STRIX_GLM_SERVE_PREFILL_UNITS")) {
        const std::string s = v;
        if (s != "0" && s != "1") throw std::invalid_argument("STRIX_GLM_SERVE_PREFILL_UNITS must be 0 or 1");
        e.prefill_units = {s, "explicit"};
    } else {
        e.prefill_units = {"1", "default"};
    }
    // decode Xfer exchange: STRIX_GLM_DECODE_XCH overrides --decode-xch (engine rule); under direct DeviceExchange
    // default to comm so decode routes through DeviceExchange unless explicitly forced.
    if (const char* v = env("STRIX_GLM_DECODE_XCH")) e.decode_xch = {v, "explicit"};
    else if (r.decode_xch) e.decode_xch = {*r.decode_xch, "explicit"};
    else if (r.direct_available) e.decode_xch = {"comm", "direct"};
    else e.decode_xch = {e.baseline ? "comm" : "xfer", src_b};
    {   // glm_split_frame: LNKS2 prediction (crossover 4 rows), ABAB pending; --baseline is the old path (off) unless explicit
        static constexpr auto kSplitRow = strix::xport::split_frame_decl("glm_split_frame", 4, "LNKS2 prediction, ABAB pending");
        const char* raw = env("STRIX_XPORT_SPLIT_ROWS");
        const bool explicit_switch = raw != nullptr && *raw != '\0';
        e.split_policy = strix::xport::split_frame_policy(kSplitRow, explicit_switch ? raw : nullptr);
        if (e.baseline && !explicit_switch) e.split_policy.mode = strix::xport::SplitFramePolicy::Mode::off;
        e.split_frame = {e.split_policy.describe(), explicit_switch ? "explicit" : e.baseline ? "baseline" : "default"};
    }
    {   // Decode joins: explicit STRIX_GLM_XPORT_FMT takes precedence over STRIX_TP2_WIRE_INT8; under TURBO (baseline
        // off, Xfer pair route) i8b64 is the default, keeping exact f32 everywhere outside FAST/TURBO.
        static constexpr strix::xport::PairWireBinding kDecodeWire{
            .engine = "glm", .env = "STRIX_GLM_XPORT_FMT", .formats = strix::xport::kPairJoinFormats};
        static constexpr strix::xport::PairRunAheadBinding kRunAhead{.env = "STRIX_GLM_PAIR_RUN_AHEAD"};
        const auto tier = e.product ? e.product->profile : strix::profile::Name::standard;
        const char* const raw_fmt = env(kDecodeWire.env.data());
        const bool fmt_set = raw_fmt != nullptr && *raw_fmt != '\0';
        const char* const raw_i8 = env(strix::xport::kInt8WireEnv);
        const bool i8_set = raw_i8 != nullptr && *raw_i8 != '\0';
        if (i8_set && std::string_view(raw_i8) != "0" && std::string_view(raw_i8) != "1")
            throw std::invalid_argument(std::string(strix::xport::kInt8WireEnv) + " must be 0 or 1");
        const bool i8_on = i8_set && std::string_view(raw_i8) == "1";
        const bool i8_off = i8_set && std::string_view(raw_i8) == "0";
        const bool turbo_default = !fmt_set && !i8_off && !e.baseline && tier == strix::profile::Name::turbo &&
                                   r.world == 2 && e.decode_xch.value == "xfer";
        const char* const request = fmt_set ? raw_fmt : (i8_on || turbo_default) ? "i8b64" : nullptr;
        e.decode_wire = strix::xport::resolve_pair_wire(kDecodeWire, request, tier, e.baseline);
        if (!fmt_set && turbo_default && !i8_on)
            e.decode_wire.reason = "profile turbo default (i8b64; STRIX_GLM_XPORT_FMT=f32 or STRIX_TP2_WIRE_INT8=0 restores FP32)";
        else if (!fmt_set && i8_on)
            e.decode_wire.reason = "explicit STRIX_TP2_WIRE_INT8=1 under " + std::string(strix::profile::name(tier)) + " (bit-changing)";
        if (e.decode_wire.packed() && (r.world != 2 || e.decode_xch.value != "xfer"))
            throw std::invalid_argument(std::string(fmt_set ? "STRIX_GLM_XPORT_FMT=" : "STRIX_TP2_WIRE_INT8=1 (") +
                                        e.decode_wire.name() +
                                        ") needs the Xfer decode exchange of a two-rank run (--world 2, decode-xch xfer)");
        strix::xport::PairRunAheadRoute route;
        route.recorded_rounds = r.world == 2 && e.decode_xch.value == "xfer" && !env_is(env, "STRIX_SERVE_PAIR_FORWARD_GRAPH", "0");
        route.replicated_check = env_is(env, strix::pair::kReplicatedStateEnv, "1");
        e.pair_run_ahead = strix::xport::resolve_pair_run_ahead(kRunAhead, env(kRunAhead.env.data()), route);
    }
    e.hybrid_rot_lut = strix::weight::hybrid_rot_lut::resolve(hybrid_rot_lut::kFamily, env,
        e.product ? e.product->profile : strix::profile::Name::standard, e.baseline);
    e.unbound_levers = strix::family_unbound::resolve(kUnboundLevers, env,
        e.product ? e.product->profile : strix::profile::Name::standard, e.baseline);
    e.xch = r.xch;
    const bool g3_only = r.g3 && !r.decode_or_batch && r.idcheck == 0;
    const bool smoke_head = env_is(env, "STRIX_GLM_SMOKE_HEAD", "1");
    e.prefill = e.prefill_requested.value != "auto"
                    ? e.prefill_requested.value
                    : resolve_prefill_auto(e.mtp.value == "1", r.spec, g3_only, smoke_head, r.mem_plan,
                                           e.identity.value == "r1b-all", r.idcheck, r.reference_gate, enabled);
    if (const char* hc_projection = env("STRIX_GLM_PF_HC_WMMA"); hc_projection && *hc_projection) {
        const std::string_view value = hc_projection;
        if (value != "0" && value != "1")
            throw std::invalid_argument("STRIX_GLM_PF_HC_WMMA must be 0 or 1");
        if (value == "1") {
            if (e.baseline || e.prefill != "gemv" ||
                (r.product.profile != strix::profile::Name::fast && r.product.profile != strix::profile::Name::turbo))
                throw std::invalid_argument("STRIX_GLM_PF_HC_WMMA=1 requires --profile fast or turbo, chunked gemv prefill and baseline off");
            e.prefill_hc_wmma = true;
        }
    }
    // Opt-in residency of the explicit projection above (strix/hc/hc_coeff_bank.hpp): the FP16 image of every site's fn
    // is narrowed once at load instead of in every CTA. Same operands and output bits, so the numerical route identity
    // (kHcWmmaIdentity) is unchanged; the engine admits its bytes after the load and declines to the FP32 source.
    if (const char* bank = env("STRIX_GLM_PF_HC_BANK"); bank && *bank) {
        const std::string_view value = bank;
        if (value != "0" && value != "1") throw std::invalid_argument("STRIX_GLM_PF_HC_BANK must be 0 or 1");
        if (value == "1") {
            if (!e.prefill_hc_wmma)
                throw std::invalid_argument("STRIX_GLM_PF_HC_BANK=1 requires STRIX_GLM_PF_HC_WMMA=1");
            e.prefill_hc_bank = true;
        }
    }
    // Reference prefill does not use chunk rows. Otherwise startup admits the host-independent
    // 8192 candidate only when both ranks have enough usable memory.
    if (r.max_rows) e.max_rows = {std::to_string(*r.max_rows), "explicit"};
    else if (e.baseline) e.max_rows = {"1024", "baseline"};
    else if (env_is(env, "STRIX_GLM_MAX_ROWS_AUTO", "0")) e.max_rows = {"4096", "explicit"};
    else if (r.xch == "xfer") e.max_rows = {"4096", "auto-4096-xfer"};
    else if (e.prefill == "ref") e.max_rows = {"4096", "auto-4096-ref"};
    else e.max_rows = {"8192", "auto-8192"};
    strix::profile::for_each_default(env_items(), e.baseline, env, [&](const EnvItem& it, const auto& v) {
        using Source = strix::profile::DefaultSource;
        e.env[it.env] = {v.value, v.source == Source::env || v.source == Source::cli ? "explicit" :
                                v.source == Source::baseline ? "baseline" : "default"};
        // Prefill variant selectors: an unknown value fails here, at startup, instead of
        // silently selecting the default inside the engine.
        if (const auto* p = strix::glm::pf::pf_variant_find(it.env)) (void)strix::glm::pf::pf_variant_parse(*p, v.value.c_str());
    });
    // Split frames are cut by the publishing producers on the fused boundary (engine split_on gate): with either one
    // resolved off the engine never splits, so the effective policy is off and the receipt says so.
    if (e.split_policy.mode != strix::xport::SplitFramePolicy::Mode::off &&
        (e.env.at("STRIX_GLM_BOUNDARY").value == "0" || e.env.at("STRIX_GLM_XB_PUBLISH").value == "0")) {
        e.split_policy.mode = strix::xport::SplitFramePolicy::Mode::off;
        e.split_frame = {e.split_policy.describe(), "needs-boundary-publish"};
    }
    const std::string shard_policy = env("STRIX_GLM_KV_SHARD") ? env("STRIX_GLM_KV_SHARD") : "0";
    if (shard_policy != "0" && shard_policy != "1" && shard_policy != "auto")
        throw std::invalid_argument("STRIX_GLM_KV_SHARD must be 0, 1 or auto");
    e.kv_shard = shard_policy == "1";
    e.kv_shard_auto = shard_policy == "auto";
    e.kv_shard_fast = kv_shard_tier_admits(e);
    if (e.kv_shard && !e.kv_shard_fast)
        throw std::invalid_argument(std::string("STRIX_GLM_KV_SHARD=1 selects the FAST identity ") + kvshard::numerical_identity +
                                    ": requires --profile fast or turbo and baseline off (auto keeps the replicated layouts)");
    if (e.kv_shard || e.kv_shard_auto) {
        if (e.mtp.value != "0" || e.spec.value != "0" || e.prefill == "ref" || r.xch == "xfer")
            throw std::invalid_argument("STRIX_GLM_KV_SHARD: draft requires --mtp 0 --mtp-spec 0 --spec 0, chunked prefill and internal transport");
        if (e.kv_shard && e.decode_xch.source != "explicit" && !r.direct_available)
            e.decode_xch = {"xfer", "kv-shard-draft"};  // device 11-08: Xfer TP is faster under sharding (8K 41.8 vs 43.9 ms/token with comm)
    }
    (void)strix::profile::pair_collective_mode(kOwnerNorm, e.env.at(kOwnerNorm.env).value, true);
    (void)strix::glm::pf::parse_scratch_policy(e.env.at("STRIX_GLM_PF_SCRATCH").value.c_str());
    (void)strix::glm::pf::parse_query_window_policy(e.env.at("STRIX_GLM_PF_ATTN_QWIN").value.c_str());
    const auto& arbiter = e.env.at("STRIX_SPEC_ARBITER").value;
    if (arbiter != "0" && arbiter != "1") throw std::invalid_argument("STRIX_SPEC_ARBITER must be 0 or 1");
    e.spec_arbiter = arbiter == "1";
    e.world = r.world;
    resolve_sampled_mtp(e, env);
    if (select_prefill_wmma(r, e, env, work)) e.product = resolve_product(r, env, e.baseline, key_prefill_work(e, work));
    // BF16 prefill wire (docs/engine/prefill/glm-wire-bf16.md). FAST and TURBO select it through the startup row of the
    // ladder (resolve_product names the backend and the pair device). Its route is the unsharded TP2 sequence-parallel
    // gemv prefill: elsewhere the tier default declines to the FP32 messages, and an explicit 1 is refused. EXACT, 0
    // and --baseline keep FP32.
    const char* seqpar_decline = prefill_seqpar_decline(r.world, e.xch, e.kv_shard || e.kv_shard_auto, e.prefill,
        static_cast<unsigned>(std::stoul(e.max_rows.value)), e.env.at("STRIX_GLM_PF_SEQPAR").value, r.direct_available);
    const bool wire_route = !e.baseline && seqpar_decline == nullptr;
    const std::string wire_device = r.startup_device.empty() ? std::string(kWireStartupDevice) : r.startup_device;
    const char* wire_qualification = r.world == 2 && wire_device == kWireStartupDevice ? "fast-gate-v2-pass" : "unmeasured-device";
    const char* const raw_i8_pf = env(strix::xport::kInt8WireEnv);
    const bool i8_pf_set = raw_i8_pf != nullptr && *raw_i8_pf != '\0';
    const bool i8_pf_on = i8_pf_set && std::string_view(raw_i8_pf) == "1";
    if (i8_pf_on) {
        if (!wire_route)
            throw std::invalid_argument(
                std::string("STRIX_TP2_WIRE_INT8=1 requires unsharded TP2 sequence-parallel gemv prefill and baseline off (") +
                (e.baseline ? "baseline" : seqpar_decline) + ")");
        if (!e.product || e.product->profile != strix::profile::Name::turbo)
            throw std::invalid_argument("STRIX_TP2_WIRE_INT8=1 changes bits: requires --profile turbo");
        e.wire_int8_on = true;
        e.wire_bf16_source = "explicit";
        e.wire_bf16_qualification = "unmeasured-int8";
    } else if (const char* raw = env("STRIX_GLM_PF_WIRE_BF16"); raw != nullptr && *raw != '\0') {
        const std::string_view value(raw);
        if (value != "0" && value != "1") throw std::invalid_argument("STRIX_GLM_PF_WIRE_BF16 must be 0 or 1");
        e.wire_bf16_source = "explicit";
        if (value == "1") {
            if (!wire_route)
                throw std::invalid_argument(
                    std::string("STRIX_GLM_PF_WIRE_BF16=1 requires unsharded TP2 sequence-parallel gemv prefill and baseline off (") +
                    (e.baseline ? "baseline" : seqpar_decline) + ")");
            if (!e.product || (e.product->profile != strix::profile::Name::fast && e.product->profile != strix::profile::Name::turbo))
                throw std::invalid_argument("STRIX_GLM_PF_WIRE_BF16=1 changes bits: requires --profile fast or turbo");
            e.wire_bf16_on = true;
            e.wire_bf16_qualification = wire_qualification;
        }
    } else if (e.baseline) {
        e.wire_bf16_source = "baseline";
    } else if (e.product) {
        for (auto& entry : e.product->entries) {
            using strix::profile::Status;
            if (entry.lever->name != "pf_wire_bf16") continue;
            const bool selected = strix::profile::applied(entry.status) && entry.value == "1";
            if (selected && wire_route) {
                e.wire_bf16_on = e.wire_bf16_profile = true;
                e.wire_bf16_source = "profile";
                e.wire_bf16_qualification = wire_qualification;
                continue;
            }
            // Off this route the tier's cell declines to the builtin with the route as its reason (a recorded decline),
            // whether the startup row selected it or left it unmeasured (one rank). On the route, a device the row
            // does not name keeps the resolver's own unmeasured decline.
            if (!selected && (entry.status != Status::pending || wire_route)) continue;
            entry.value = std::string(entry.lever->builtin);
            entry.status = Status::builtin;
            entry.target.clear();
            entry.reason = std::string("route: the BF16 wire needs the unsharded TP2 sequence-parallel gemv prefill (") +
                           (seqpar_decline != nullptr ? seqpar_decline : "unmeasured on this route") + ")";
            entry.ladder.clear();
            entry.ladder_lowered = false;
            e.wire_bf16_source = "route-declined";
        }
    }
    return e;
}

inline constexpr unsigned kAutoMaxRows = 8192, kFallbackMaxRows = 4096;
inline constexpr std::uint64_t kMaxRowsSafetyBytes = std::uint64_t{8} << 30;
// Automatic rows: the record (8192) when it fits, else the largest rung of the ladder the measured memory admits.
inline constexpr unsigned kAutoRowsLadder[] = {8192, 4096, 2048, 1024, 512};
inline bool max_rows_auto(const Effective& e) {
    return e.max_rows.source == "auto-8192" ||
           (e.max_rows.source.rfind("auto-", 0) == 0 && e.max_rows.source.size() > 7 &&
            e.max_rows.source.compare(e.max_rows.source.size() - 7, 7, "-memory") == 0);
}
inline Value auto_rows_value(unsigned rows) {
    const auto n = std::to_string(rows);
    return rows == kAutoMaxRows ? Value{n, "auto-8192"} : Value{n, "auto-" + n + "-memory"};
}

// The serve entry point (strix-glm5-serve) resolves the SAME request as the CLI through scan / resolve above. This
// function is everything serving changes, so the parity gate (tests/serve_cli_parity_tests.cpp) sees exactly what the
// server runs: a normal decode, and the speculation opt-out forwarded as "--mtp-spec 0". Automatic max-rows is admitted
// at load by the same function as the CLI (glm_auto_rows.hpp admit_auto_rows).
inline std::vector<std::string> serve_request_args(std::vector<std::string> rank_args, bool serve_mtp) {
    rank_args.insert(rank_args.end(), {"--decode", "1"});
    if (!serve_mtp) {
        rank_args.push_back("--mtp-spec");
        rank_args.push_back("0");
    }
    return rank_args;
}
inline Effective resolve_serve(const std::vector<std::string>& rank_args, bool serve_mtp,
                               const EnvGet& env, const ModelFacts& facts = {}, const PrefillWork& work = {}) {
    return resolve(scan(serve_request_args(rank_args, serve_mtp)), env, facts, work);
}

// The predicate dry-runs the load and prefill admissions, including their current margins.
template<class Fits>
inline void select_max_rows(Effective& e, Fits&& fits) {
    if (!max_rows_auto(e) || e.max_rows.value == "4096") return;
    e.max_rows = fits() ? Value{"8192", "auto-8192"} : Value{"4096", "auto-4096-memory"};
}

// Ladder form: fits(rows) probes one rung (both ranks probe the same rungs in the same order: the predicate's answer
// must be the pair's); the first rung that fits is taken, the smallest when none does.
template<class Fits>
    requires std::invocable<Fits&, unsigned>
inline void select_max_rows(Effective& e, Fits&& fits) {
    if (!max_rows_auto(e) || e.max_rows.source != "auto-8192") return;
    for (const unsigned rows : kAutoRowsLadder) {
        if (fits(rows)) {
            e.max_rows = auto_rows_value(rows);
            return;
        }
    }
    e.max_rows = auto_rows_value(std::end(kAutoRowsLadder)[-1]);
}

inline void agree_max_rows(Effective& e, unsigned rank_min) {
    if (!max_rows_auto(e)) return;
    const unsigned now = static_cast<unsigned>(std::stoul(e.max_rows.value));
    if (rank_min >= now) return;
    unsigned rung = std::end(kAutoRowsLadder)[-1];
    for (const unsigned rows : kAutoRowsLadder)
        if (rows <= rank_min) { rung = rows; break; }
    e.max_rows = auto_rows_value(rung);
}

// Process environment for the resolved items (setenv if unset: an explicit value always wins). Default: the app-set
// items' `on`; baseline: every baseline item's `off` (engine items included, they read the environment at load).
// Explicit measurement arm. Keep it outside the qualified profile's comparison chain until it has receipts.
[[nodiscard]] inline bool prefill_iu4(const Effective& e, const EnvGet& env) {
    return !e.baseline && e.product && (e.product->profile == strix::profile::Name::fast ||
           e.product->profile == strix::profile::Name::turbo) && env_is(env, "STRIX_GLM_PF_IU4", "1");
}

inline void apply_env(const Effective& e, const std::function<void(const char*, const char*)>& setenv_if_unset) {
    for (const auto& it : env_items()) {
        const Value& v = e.env.at(it.env);
        if (v.source == "explicit") continue;
        if (v.source == "baseline" || it.app_sets) setenv_if_unset(it.env, v.value.c_str());
    }
    // The engine reads the overlay switches at load; the tier it gates them with is the one resolved here.
    if (!e.hybrid_rot_lut.tier_export.empty())
        setenv_if_unset(strix::weight::hybrid_rot_lut::kTierEnv, e.hybrid_rot_lut.tier_export.c_str());
    if (e.hybrid_rot_lut.decline) (void)strix::profile::record_decline(*e.hybrid_rot_lut.decline, std::cerr);
    strix::family_unbound::record(e.unbound_levers, std::cerr);
    if (e.wire_int8_profile) setenv_if_unset(strix::xport::kInt8WireEnv, "1");
    if (e.product) strix::profile::apply(*e.product, [&](const char* key, const char* value) {
        // Profile-owned WMMA lives on the request's submission thread only.
        if (std::string_view(key) != "STRIX_GLM_PF_WMMA") setenv_if_unset(key, value);
        return true;
    });
}

// Post-transport reconciliation when open_pair() opened a direct DeviceExchange: profile-selected packed prefill/decode
// wires that require SeqparExchange or XferExchange decline cleanly to FP32 with recorded declines, while explicitly
// requested packed wire switches stay armed so Engine::Impl still refuses them. STRIX_GLM_PAIR_RUN_AHEAD=1 is an exact
// schedule whose contract is to decline cleanly (rather than refuse) on any route without XferExchange, so it declines
// here to match resolve(direct_available=true) and keep the peer hello / effective config consistent with Engine::Impl.
inline void apply_direct_route(Effective& e, bool direct_available,
                               const std::function<void(const char*, const char*)>& setenv_overwrite,
                               const EnvGet& env = process_env()) {
    if (!direct_available) return;
    e.direct_available = true;
    const auto& seqpar = e.env.at("STRIX_GLM_PF_SEQPAR").value;
    if (seqpar != "1" && e.wire_bf16_profile) {
        setenv_overwrite("STRIX_GLM_PF_WIRE_BF16", "0");
        e.wire_bf16_on = false;
        e.wire_bf16_profile = false;
        e.wire_bf16_source = "route-declined";
        e.wire_bf16_qualification = "none";
        const std::string reason =
            "route: the BF16 wire needs the unsharded TP2 sequence-parallel gemv prefill (direct DeviceExchange)";
        if (e.product) {
            for (auto& entry : e.product->entries) {
                if (entry.lever->name != "pf_wire_bf16") continue;
                entry.value = std::string(entry.lever->builtin);
                entry.status = strix::profile::Status::builtin;
                entry.target.clear();
                entry.reason = reason;
                entry.ladder.clear();
                entry.ladder_lowered = false;
            }
        }
        (void)strix::profile::record_decline(
            {"pf_wire_bf16", "1", "0", strix::profile::DeclineOrigin::conflict, {}, reason}, std::cerr);
    }
    if (e.decode_xch.source != "explicit") {
        e.decode_xch = {"comm", "direct"};
        const char* const raw_fmt = env("STRIX_GLM_XPORT_FMT");
        const bool fmt_set = raw_fmt != nullptr && *raw_fmt != '\0';
        const char* const raw_i8 = env(strix::xport::kInt8WireEnv);
        const bool i8_on = raw_i8 != nullptr && std::string_view(raw_i8) == "1";
        if (e.decode_wire.packed() && !fmt_set && !i8_on) {
            const std::string requested(e.decode_wire.name());
            const std::string reason = "direct DeviceExchange routes decode without XferExchange";
            e.decode_wire = {};
            e.decode_wire.reason = "declined: " + reason;
            (void)strix::profile::record_decline(
                {"decode_wire", requested, "f32", strix::profile::DeclineOrigin::conflict, {}, reason}, std::cerr);
        }
        if (e.pair_run_ahead.on) {
            const std::string reason = "direct DeviceExchange routes decode without XferExchange";
            e.pair_run_ahead.on = false;
            e.pair_run_ahead.reason = "declined: " + reason;
            (void)strix::profile::record_decline(
                {"pair_run_ahead", "1", "0", strix::profile::DeclineOrigin::conflict, {}, reason}, std::cerr);
        }
    }
}

inline std::string mtp_decode_line(const Effective& e) {
    if (e.mtp_spec.value != "1")
        return "effective mtp-decode=plain" +
               (e.mtp_spec_candidate && !e.head.mtp_complete ? " (" + e.head.reason + ")" : std::string{}) + "\n";
    std::string line = "effective mtp-decode=verified";
    for (const auto& path : e.head.mtp_files) line += " " + path.generic_string();
    if (!e.head.mtp_digest.empty()) line += " payload=" + e.head.mtp_digest;
    return line + "\n";
}

inline std::string print(const Effective& e, bool include_asset_receipt = true) {
    std::string s;
    auto line = [&](const std::string& k, const Value& v) { s += "effective " + k + "=" + v.value + " (" + v.source + ")\n"; };
    s += std::string("effective baseline=") + (e.baseline ? "1" : "0") + "\n";
    line("identity", e.identity);
    {  // STRIX_GLM_MODEL_FORMAT (the load converts / refuses; inspection only reports it)
        const char* f = envcfg::lookup_unrecorded("STRIX_GLM_MODEL_FORMAT");
        const bool i4 = f != nullptr && std::string(f) == "fast_i4";
        s += std::string("effective model-format=") + (i4 ? "fast_i4 (identity glm-fast-i4: routed INT4 g64 W4A4 prefill / W4A16 decode, lossy; exact identities refused)"
                                                         : "exl3 (default)") + "\n";
        s += "effective " + lowprec::iu4::describe(kIu4StoredI4) + (i4 ? " (selected)" : " (not selected)") + "\n";
    }
    if (e.kv_shard_auto)
        s += std::string("effective kv-shard-policy=auto (") +
             (e.kv_shard_fast ? "pending calibrated load + unified prefill admission and rank vote"
                              : "replicated layouts only: the sharded layout is FAST and this tier is not; refused when none fits") +
             ")\n";
    if (e.kv_shard) s += std::string("effective kv-shard=") + kvshard::numerical_identity + " (draft; owned pools; bounded temporary prefill)\n";
    if (prefill_iu4(e, process_env())) s += "effective prefill-iu4=glm-pf-iu4-g64-gate-up-l44-v1 (explicit)\n";
    line("prefill-wire", {e.wire_int8_on
                              ? "glm-pf-wire-i8b64-maxabs-v1 (layer AG/RS i8b64, final hidden FP32; qualification " +
                                    e.wire_bf16_qualification + ")"
                          : e.wire_bf16_on
                              ? "glm-pf-wire-bf16-v1 (layer AG/RS BF16, final hidden FP32; qualification " +
                                    e.wire_bf16_qualification + ")"
                              : "fp32",
                          e.wire_bf16_source});
    if (e.prefill_hc_wmma) line("prefill-hc-proj", {std::string(kHcWmmaIdentity), "explicit"});
    if (e.prefill_hc_bank)
        line("prefill-hc-bank", {std::string(strix::hc::coeff_bank::kResidencyIdentity) + " (resident fp16 fn; same bits)", "explicit"});
    line("mtp", e.mtp);
    line("mtp-spec", e.mtp_spec);
    line("spec", e.spec);
    s += "effective mtp-head=" + e.head.reason + "\n";
    if (include_asset_receipt) s += mtp_decode_line(e);
    // Path-free drafter content identity (mtp_payload_digest): part of the pair identity vote (print without assets).
    if (e.mtp_spec.value == "1" && !e.head.mtp_digest.empty()) s += "effective mtp-payload=" + e.head.mtp_digest + "\n";
    s += "effective mtp-kmax=" + std::to_string(e.kmax) + " adaptive=" + (e.adaptive ? "1" : "0") + "\n";
    s += "effective mtp-bootstrap=" + std::string(e.mtp_spec.value == "1" ? (e.prefill == "gemv" ? "chunked" : "ref") : "plain") + "\n";
    s += "effective prefill=" + e.prefill + " (requested " + e.prefill_requested.value + ", " + e.prefill_requested.source + ")\n";
    const auto& seqpar = e.env.at("STRIX_GLM_PF_SEQPAR").value;
    const char* seqpar_decline = prefill_seqpar_decline(e.world, e.xch, e.kv_shard || e.kv_shard_auto, e.prefill,
        static_cast<unsigned>(std::stoul(e.max_rows.value)), seqpar == "1" ? "1" : "auto", e.direct_available);
    const std::string seqpar_reason = seqpar_decline != nullptr ? seqpar_decline : "eligible; channel admission and rank vote pending";
    s += "effective pf-seqpar=" + std::string(seqpar == "0" ? "off" : seqpar == "1" ? "on" :
        seqpar_reason == "eligible; channel admission and rank vote pending" ? "on" : "declined") +
        " (requested " + seqpar + "; " + (seqpar == "0" ? "disabled" : seqpar_reason) + ")\n";
    namespace pf = strix::glm::pf;
    const pf::CapacityPolicy capacity_policy{pf::parse_scratch_policy(e.env.at("STRIX_GLM_PF_SCRATCH").value.c_str()),
        pf::parse_query_window_policy(e.env.at("STRIX_GLM_PF_ATTN_QWIN").value.c_str())};
    const auto layout = pf::capacity_candidates(capacity_policy, e.kv_shard).front();
    s += "effective capacity-layout=" + std::string(layout.sharded ? "sharded" : "replicated") +
        "/" + (layout.routed ? "routed" : "full") + "/qwin=" + std::to_string(layout.query_window) +
        " (initial candidate; admission and rank vote pending; capacity_layout_reason=" + pf::capacity_layout_reason(layout) + ")\n";
    s += "effective prefill-units=" + e.prefill_units.value + " (" + e.prefill_units.source +
         "; serving-only: a long prompt beside decoding requests pauses at layer boundaries of its max_rows pieces, "
         "8 decode rows reserved above max_rows; the CLI has no decode cohort and prefills whole prompts)\n";
    s += std::string("effective serve-sampled-mtp=") + e.sampled_mtp.name() + " (" + e.sampled_mtp.source +
         ", row serve_sampled_mtp, identity " + e.sampled_mtp.identity() +
         "; serving-only: sampled requests through MTP; the rank command line decodes greedy, inapplicable there)\n";
    line("decode-xch", e.decode_xch);
    line("split-frame", e.split_frame);
    s += std::string("effective decode-wire=") + e.decode_wire.name() + " (" + e.decode_wire.reason +
         (e.decode_wire.packed() ? "; identity " + e.decode_wire.identity : std::string()) + ")\n";
    s += std::string("effective pair-run-ahead=") + (e.pair_run_ahead.on ? "1" : "0") + " (" + e.pair_run_ahead.reason + ")\n";
    if (e.hybrid_rot_lut.request.on() || e.hybrid_rot_lut.decline)  // unset: the effective text is unchanged
        // The pair identity (include_asset_receipt false) carries the request without its path: device peers may mount the
        // same pack elsewhere, and the loaded pack's content is agreed by the post-load head vote and the hybrid lever.
        s += include_asset_receipt || !e.hybrid_rot_lut.request.on()
                 ? "effective " + strix::weight::hybrid_rot_lut::describe(hybrid_rot_lut::kFamily, e.hybrid_rot_lut, include_asset_receipt) + "\n"
                 : "effective " + strix::weight::hybrid_rot_lut::request_identity(e.hybrid_rot_lut.request) + "\n";
    for (const auto& decline : e.unbound_levers.declines)  // unset: the effective text is unchanged
        s += "effective " + strix::profile::decline_line(decline) + "\n";
    line("max-rows", e.max_rows);
    if (max_rows_auto(e)) s += "effective max-rows-admission=startup-admission-and-rank-min (8192 candidate, 4096 fallback)\n";
    s += "effective xch=" + e.xch + "\n";
    for (const auto& it : env_items()) {
        const Value& v = e.env.at(it.env);
        std::string resolved;
        if (const auto* p = strix::glm::pf::pf_variant_find(it.env)) {
            const unsigned ver = strix::glm::pf::pf_variant_parse(*p, v.value.c_str());
            const bool form = std::string_view(it.env) == "STRIX_GLM_PF_DENSE_FORM";
            resolved = (form ? "; resolved form " : "; resolved v") + std::to_string(ver);
            if (form && ver == 0U) resolved += " (automatic per shape)";
            if (std::string_view(it.env) == "STRIX_GLM_PF_OBAR" && (ver == 5U || ver == 7U || ver == 10U))
                resolved += ", heads 64 runs v2";
        }
        s += std::string("effective env ") + it.env + "=" + v.value + " (" + v.source + ", item " + it.name + resolved + ")\n";
    }
    s += strix::weight::family_plan_notice(e.weight_plans);
    if (e.product) s += e.product->describe();
    return s;
}

}  // namespace strix::glm::rank_defaults
