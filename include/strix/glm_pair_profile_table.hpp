#pragma once

#include "strix/engine_profile.hpp"
#include "strix/lowprec/iu4_route.hpp"

#include <array>
#include <string>
#include <string_view>

namespace strix::glm::rank_defaults {

inline constexpr char kSampledMtpCoupledIdentity[] = "glm-sampled-mtp-coupled-v1";
inline constexpr char kSampledMtpRejectionIdentity[] = "glm-sampled-mtp-rejection-v1";

// The complete WMMA bundle (X3, MLA, KDA, sparse attention) passed FAST gate v2 at 8K with MoE route replay. FAST and
// TURBO run it only where a ladder row below covers the regime; elsewhere the exact prefill cores run.
// Individual arithmetic switches remain explicit; their standalone proposals need their own receipts.
inline constexpr std::array<strix::profile::Lever, 12> product_profile_table{{
    {"pf_wmma", "STRIX_GLM_PF_WMMA", "", {"", "1", "", "1"}, "0", strix::profile::Kind::bit_changing,
     {true, true, true, true}, {true, true, true, true}, "glm-pf-wmma-x", "0",
     "docs/optimizations.md#glm-pf-wmma-x: FAST gate v2 PASS at 8K with route replay (5 windows, 1,275 rows, KL 0.00018); "
     "FAST and TURBO only in the measured pair regimes (ladder rows); OFF equals exact anchors", false, {}, false, {}, {{{"0", "v1"}, {"1", "v1"}}}},
    {"stored_i4", "STRIX_GLM_MODEL_FORMAT", "", {"", "", "", "fast_i4"}, "exl3", strix::profile::Kind::pack,
     {true, false, true, false}, {true, false, true, true}, "", "exl3",
     "glm-fast-i4: stored routed gate/up on MoE ordinals 25-41, W4A4 prefill and W4A16 decode; load-scoped. Pair receipts "
     "(4 ABAB pairs, FAST prefill): 8K prefill -2.4 % cold / -2.6 % warm, C1 plain decode +0.24 ms/token (+0.6 %): "
     "TURBO stays pending until the W4A16 decode no longer loses (or a per-phase image exists)",
     false, {}, true, {}, {{{"exl3", "exl3-v1"}, {"fast_i4", "glm-fast-i4-v1"}}}},
    {"mla_wmma", "STRIX_GLM_PF_MLA_WMMA", "", {"", "", "", "1"}, "0", strix::profile::Kind::bit_changing,
     {true, false, true, false}, {true, false, true, true}, "", "0", "glm-pf-mla-wmma-v1: isolated gate and ladder evidence pending", false, {}, true, {}, {{{"0", "v1"}, {"1", "glm-pf-mla-wmma-v1"}}}},
    {"mla_ob16", "STRIX_GLM_PF_MLA_OB16", "", {}, "0", strix::profile::Kind::bit_changing,
     {true, false, true, false}, {true, false, true, true}, "", "0", "FP16 o-bar staging on MLA WMMA; prior 8K timing neutral", false, {}, true, {}, {{{"0", "v1"}, {"1", "fp16-o-bar-v1"}}}},
    {"kda_wmma", "STRIX_GLM_PF_KDA_WMMA", "", {"", "", "", "1"}, "0", strix::profile::Kind::bit_changing,
     {true, false, true, false}, {true, false, true, true}, "", "0", "glm-pf-kda-wmma-v1: isolated gate and ladder evidence pending", false, {}, true, {}, {{{"0", "v1"}, {"1", "glm-pf-kda-wmma-v1"}}}},
    {"attn_wmma", "STRIX_GLM_PF_ATTN_WMMA", "", {"", "", "", "1"}, "0", strix::profile::Kind::bit_changing,
     {true, false, true, false}, {true, false, true, true}, "", "0", "glm-pf-attn-wmma: isolated gate and ladder evidence pending", false, {}, true, {}, {{{"0", "v1"}, {"1", "glm-pf-attn-wmma-v1"}}}},
    {"idxproj_wmma", "STRIX_GLM_PF_IDXPROJ_WMMA", "", {"", "", "", "1"}, "0", strix::profile::Kind::bit_changing,
     {true, false, true, false}, {true, false, true, true}, "", "0", "glm-pf-idxproj-wmma-v1: isolated gate and ladder evidence pending", false, {}, true, {}, {{{"0", "v1"}, {"1", "glm-pf-idxproj-wmma-v1"}}}},
    {"router_wmma", "STRIX_GLM_PF_ROUTER_WMMA", "", {"", "", "", "1"}, "0", strix::profile::Kind::bit_changing,
     {true, false, true, false}, {true, false, true, true}, "", "0", "glm-pf-router-wmma: isolated gate and ladder evidence pending", false, {}, true, {}, {{{"0", "v1"}, {"1", "glm-pf-router-wmma-v1"}}}},
    {"idx_scores", "STRIX_IDX_WMMA", "", {"", "", "", "f16"}, "exact", strix::profile::Kind::bit_changing,
     {true, false, true, false}, {true, false, true, true}, "", "0", "glm-idx-wmma: gate and ladder evidence on sparse prompts pending", false, {}, true, {}, {{{"exact", "glm-idx-wmma-exact-v1"}, {"0", "glm-idx-valu-v1"}, {"f16", "glm-idx-wmma-f16-v1"},
       {"bf16", "glm-idx-wmma-bf16-v1"}, {"1", "glm-idx-wmma-bf16-v1"}, {"bf16x2", "glm-idx-wmma-bf16x2-v1"}}}},
    // BF16 AG/RS wire of the TP2 sequence-parallel prefill (final hidden gathers FP32). FAST and TURBO default where a
    // startup row (kWireStartupLadder) covers the backend and device (the wire ABI is fixed when the exchange is built, so the row is
    // startup-scoped, not a prompt band); EXACT refuses it and keeps the FP32 messages. Additive: at its builtin it is
    // left out of the pair fingerprint and of ladder keys, and a recorded pf_wmma key spells the later levers at their
    // incumbent (no timing row: the builtin here), so every EXACT fingerprint and recorded key is unchanged. The former
    // kda_state16 row (never executed) is retired at its off value (profile::kRetiredExecutionEntries).
    {"pf_wire_bf16", "STRIX_GLM_PF_WIRE_BF16", "", {"", "1", "", "1"}, "0", strix::profile::Kind::bit_changing,
     {true, true, true, true}, {true, true, true, true}, "", "0",
     "docs/engine/prefill/glm-wire-bf16.md: FAST gate v2 PASS with route replay and free-running (10 held-out windows, "
     "2,295 rows, pooled KL 0.00421, no null floor); FAST and TURBO on the TP2 pair (startup row); OFF keeps FP32",
     false, {}, true, {}, {{{"0", "v1"}, {"1", "glm-pf-wire-bf16-v1"}}}, false, {}, true},
    // Decode only (rows <= 8, main layers; the MTP layer keeps the trellis image): the attention projections (KDA qkv / o, DSA
    // q_a / kv_a / wq_b / q_b / o) read this rank's slices of a Strix pack SP4 image through the shared small-M SP4 launch,
    // transcoded from the EXL3 K6 tensors by strix-lowbit-calib-pack (a pack file next to the model, pinned identity; absent
    // or different = declines to the trellis incumbent with a receipt line). Prefill, EXACT and --baseline keep the trellis
    // image. FAST / TURBO declare it, pending until gate v2 and a decode timing receipt exist; the explicit switch runs it
    // ahead of that (stamped unqualified).
    {"decode_sp4", "STRIX_GLM_DECODE_SP4", "", {"", "1", "", "1"}, "0", strix::profile::Kind::bit_changing,
     {true, false, true, false}, {true, true, true, true}, "", "0",
     "awaits gate v2 (held-out windows, per band) and decode timing receipts; pack: strix-lowbit-calib-pack over the .trellis tensors", false, {}, true, {},
     {{{"0", "v1"}, {"1", "glm-decode-sp4-attn-v1"}}}},
    // Server: sampled requests decode through MTP only by explicit opt-in. Coupled keeps the tokens of plain
    // sampling. Rejection changes per-seed tokens and is admitted by fast / turbo only. CLI and serve share
    // rank_defaults::resolve_sampled_mtp. The builtin keeps the legacy fingerprint.
    {.name = "serve_sampled_mtp", .env = "STRIX_GLM_SERVE_SAMPLED_MTP", .option = "", .value = {}, .builtin = "0",
     .kind = strix::profile::Kind::exact, .ready = {false, false, false, false}, .runnable = {true, true, true, true},
     .target = "coupled", .off = "0",
     .source = "pending: pair gates of sampled MTP (coupled: seeded tokens and committed rows == plain sampling, forced rejection, "
               "batch handover, prefix restore, stops; rejection: acceptance/state oracle + distribution gate)",
     .native_option = false, .provisional = {}, .omit_builtin_fingerprint = true, .same_bits = {},
     .identity = {{{"0", "glm-plain-sampling-v1"},
                   {"coupled", kSampledMtpCoupledIdentity}, {"rejection", kSampledMtpRejectionIdentity}}}},
}};
inline constexpr std::string_view kTurboPrefillDevice = "gfx1151/Radeon-8060S";
// Pair link layouts (strix::dist::LinkLayout::key()) the FAST band receipt was timed on. The first entry is the layout
// of every literal row below (USB4 layout 1: data0 + data1 host streams on both 40 Gb/s cables). A layout outside the
// list declines in the startup pair vote and runs the exact prefill cores. USB4 layout 2bq through the host route
// (data0 host, data1 gpu_direct on both cables), lower band edge 2,049 ABAB: exact cores 3.821 / 3.824 s, bundle
// 2.777 / 2.775 s (x1.377; layout 1 x1.37); the same bundle and exchange bits, one host stream per cable. The same host
// route with both cables negotiated at 20 Gb/s (usb4-host-2x1x20) was timed at the FAST row edges 1,024 / 2,048 /
// 2,049 / 4,096 / 8,192 (pair CLI, ordinary FAST execution, exact cores vs the bundle, ABBA): the ratios are in
// docs/optimizations.md#glm-pf-wmma-x. The GPU-direct USB4 2x1x40 route (usb4-host-2x1x40+direct, opened by
// --transport usb4gpu) was timed on cluster1/2 (2x Strix Halo, 2 cables x 1 stream x 40 Gb/s + gpu-direct): exact
// 500.7 tok/s (PF_2K, pt=3203) and 520.1 tok/s (7K prior) vs STRIX_GLM_PF_WMMA=1 546.7 tok/s (pt=1993, pf_ms=3645.7,
// dec=26.39, +9.2%) and 632.7 tok/s (pt=6393, pf_ms=10104.7, dec=25.62, +21.6%), usb4 clean 31647/31647. Unmeasured
// +direct USB4 layouts (2x2x40+direct, 2x1x20+direct) and single-cable, uneven, mixed-rate, and unknown layouts
// continue to decline. RoCE v2 25 Gb/s RDMA with GPU-direct (rdma-host-25+direct) was timed on the same five edges
// (ABBA, pair CLI, ordinary FAST execution; 1,024 x1.30, 2,048 x1.41, 2,049 x1.38, 4,096 x1.48, 8,192 x1.51; exact
// A1==A2 and B1==B2 hashes, 5/5 argmax match).
inline constexpr std::string_view kMeasuredPrefillLayouts[] = {
    "usb4-host-2x2x40", "usb4-host-2x1x40", "usb4-host-2x1x20",
    "usb4-host-2x1x40+direct", "rdma-host-25+direct"};
// Model identity for receipts in this table. Empty or "glm-5.3-flash" selects the legacy GLM-5.3 key format so
// existing callers and receipts are unchanged; any other model_id (e.g. "glm-5.4") is namespaced and never matches
// a GLM-5.3 receipt.
inline constexpr std::string_view kLegacyProfileModelId = "glm-5.3-flash";
[[nodiscard]] constexpr bool is_legacy_profile_model(std::string_view model_id) noexcept {
    return model_id.empty() || model_id == kLegacyProfileModelId;
}
[[nodiscard]] constexpr bool profile_model_matches(std::string_view requested_model_id,
                                                   std::string_view receipt_model_id = kLegacyProfileModelId) noexcept {
    const std::string_view req = requested_model_id.empty() ? kLegacyProfileModelId : requested_model_id;
    const std::string_view rec = receipt_model_id.empty() ? kLegacyProfileModelId : receipt_model_id;
    return req == rec;
}
// The execution settings of a measured prefill: the link layout is part of the key, so a literal row decides only the
// layout it was timed on. prefill_settings(kMeasuredPrefillLayouts[0], routed) spells the two constants below.
inline std::string prefill_settings(std::string_view link, bool routed_scratch, bool mtp = true,
                                    std::string_view model_id = {}) {
    const std::string prefix = is_legacy_profile_model(model_id) ? std::string{} : (std::string(model_id) + "-");
    return prefix + "tp2-" + std::string(link) + "-r1b-gemv-exl3-pipeline2-" + (routed_scratch ? "routed" : "full") +
           (mtp ? "-qwin0-mtp-wmma-x3-mla-kda-attn16" : "-qwin0-plain-wmma-x3-mla-kda-attn16");
}
inline constexpr std::string_view kTurboPrefillSettings =
    "tp2-usb4-host-2x2x40-r1b-gemv-exl3-pipeline2-routed-qwin0-mtp-wmma-x3-mla-kda-attn16";
// The same execution on the original full scratch arena (storage only; STRIX_GLM_PF_SCRATCH auto picks it when it fits).
inline constexpr std::string_view kFullScratchPrefillSettings =
    "tp2-usb4-host-2x2x40-r1b-gemv-exl3-pipeline2-full-qwin0-mtp-wmma-x3-mla-kda-attn16";
// Plain-only decode (mtp-spec=0, mtp=0, spec=0): separate key so the literal MTP 31K TURBO receipt never matches plain.
inline constexpr std::string_view kTurboPlainPrefillSettings =
    "tp2-usb4-host-2x2x40-r1b-gemv-exl3-pipeline2-routed-qwin0-plain-wmma-x3-mla-kda-attn16";
inline constexpr std::string_view kFullScratchPlainPrefillSettings =
    "tp2-usb4-host-2x2x40-r1b-gemv-exl3-pipeline2-full-qwin0-plain-wmma-x3-mla-kda-attn16";
// The measured prefill chunk and the generation budget of the timed runs. The slot capacity is not a coordinate of
// the band admission: storage reserved beyond the prompt changes no prefill arithmetic, and the admitted scratch
// layout is spelled in the settings above.
inline constexpr unsigned kTurboPrefillRows = 8192, kTurboPrefillGenerated = 64;

// The recorded key of the one measured TURBO point (its capture ran 31,258 prompt tokens in a 36,864-position slot;
// a literal key decides exactly the execution it records). The long band below is keyed without the capacity.
#define STRIX_GLM_TURBO_ARM(prompt) \
    "ladder-arm/v4;exec/v1 backend=hip device=gfx1151/Radeon-8060S prompt=" prompt \
    " context=36864 lanes=1 chunk=8192 prefill_rows=8192 decode_rows=1 verify_rows=0 generated=64" \
    " settings=tp2-usb4-host-2x2x40-r1b-gemv-exl3-pipeline2-routed-qwin0-mtp-wmma-x3-mla-kda-attn16;" \
    "pf_wmma=0{v1},stored_i4=exl3{exl3-v1},mla_wmma=0{v1},mla_ob16=0{v1},kda_wmma=0{v1},attn_wmma=0{v1}," \
    "idxproj_wmma=0{v1},router_wmma=0{v1},idx_scores=exact{glm-idx-wmma-exact-v1}," \
    "kda_state16=0{v1},decode_sp4=0{v1},serve_sampled_mtp=0{glm-plain-sampling-v1};candidate=pf_wmma=1{v1};tier=turbo"

// FAST gate ledger (strix::profile::FastGate): the qualified fast cell and its receipt.
inline constexpr std::string_view kFastGatePfWmma =
    "FAST gate v2 PASS (corrected gate: R3 held-out labels, absolute bars, no null floor), pair, held-out set "
    "tools/strix-gate/heldout/v1 (gate_r 11-27): prompts of 2,304 and 8,192 tokens, 9 windows after the reference-only "
    "pre-filter (1 of 10 dropped, label == reference top-1 0.996), 2,295 rows. Route replay: KL < 0.00001, top-1 "
    "0.9991, dNLL -0.00003 (se 0.00004), free route-flip ratio 1.08. Free-running: 2,304-token class 1,275 rows KL "
    "0.0039, top-1 0.979, dNLL -0.0036 (se 0.0031); 8,192-token class 1,020 rows KL 0.0032, top-1 0.985, dNLL -0.0006 "
    "(se 0.0026); pooled KL 0.0036, top-1 0.982 (one-ulp free null KL 0.0031 / 0.0026). Two exact runs bitwise equal "
    "(head dumps and routes, 10 of 10 windows). The earlier free-running KL 0.363 came from two windows of the 11-19 "
    "set (JSON, a 32K-document slice) where the exact arm's own one-ulp null reached KL 0.69 / 1.06 (route cascade).";
// Short-prompt band gate (the same route-replay gate v2, windows of the band's own lengths).
inline constexpr std::string_view kFastGatePfWmma2k =
    "FAST gate v2 PASS, pair, 1K-2K with MoE route replay (glm_fast gate-fast2.json procedure): 8 held-out windows "
    "(6 of 2,048 and 2 of 1,024 tokens, prose / JSON / two 32K-document slices), 2,040 rows, pooled KL 0.00001 "
    "(null 0.00001), top-1 0.9995, dNLL -0.00038 (se 0.00016), free route-flip ratio 1.07; every window passes.";
// BF16 prefill wire (pf_wire_bf16): the official gate on the pair, absolute bars, both content classes final.
inline constexpr std::string_view kFastGatePfWireBf16 =
    "FAST gate v2 PASS (gate_v2.py qual, absolute bars, no null floor), pair of gfx1151, 10 held-out windows w0..w9, "
    "2,295 scored rows, 256 head rows, MoE route replay and free-running both PASS. Pooled KL 0.00421, top-1 0.9795, "
    "dNLL -0.00166 (se 0.00215). Class prompt<=4K 1,275 rows PASS; class prompt<=16K 1,020 rows KL 0.00379, top-1 "
    "0.9814, dNLL +0.00093, PASS.";
inline constexpr strix::profile::FastGate fast_gates[] = {{"pf_wmma", "1", kFastGatePfWmma},
                                                          {"pf_wire_bf16", "1", kFastGatePfWireBf16}};
// The startup scope of pf_wire_bf16: the HIP backend on the architecture of the measured pair.
inline constexpr std::string_view kWireStartupBackend = "hip", kWireStartupDevice = "gfx1151";
// Pair timing of the wire: one 32.5K prompt per pack, the wire on against the same route with it off (prompt MTP trim
// on in both arms). The ratio is the EXL3 one: 1.44 s of the 34.7 s the 32.5K prompt takes at 935.9 tok/s.
inline constexpr std::string_view kWireBf16Receipt =
    "GLM pair 32.5K prefill, STRIX_GLM_PF_WIRE_BF16 1 vs 0: EXL3 -1.44 s, 935.9 tok/s (x1.04); fast_i4 952.5 tok/s, "
    "MTP acceptance d1 97 % / d2 88 %; gate v2 FAST PASS replay + free (10 windows, 2,295 rows), "
    "docs/engine/prefill/glm-wire-bf16.md";

// Kernel admission has no 8K prompt, single-lane or capacity ceiling: longer prompts run in admitted chunks. The rows
// below describe qualification, not kernel limits. Unmeasured lengths/lane counts run the bundle only by an explicit
// PF_WMMA=1 or, inside the declared benchmark band below, as the --allow-pending arm, until their scoped
// compiler/native/fidelity/workload receipts are sealed; never stretch an 8K receipt to label them PASS.
inline constexpr std::uint64_t kPrefillMinPrompt = 1024;
// A prompt inside the FAST band: the startup pair vote probes whether the measured bundle can run at all.
inline constexpr std::uint64_t kPrefillProbePrompt = 8192;

// TURBO: one fresh request at a time on the USB4 pair, ratio = the lower of the two observed TURBO/FAST throughput
// ratios with a conservative 10% margin. Inside the FAST band the FAST cell runs the bundle and TURBO nests it (its
// former 8,108-token receipt, measured against the exact cores, is superseded there by the band row). Above the FAST
// band TURBO has this one measured point; the sealed long-band promotion (kLongPrefillPromotion) supersedes it.
inline constexpr strix::profile::LadderRow product_ladder_rows[] = {
    {"pf_wmma", "1", strix::profile::Name::turbo, strix::profile::Phase::prefill, kTurboPrefillDevice,
     31258, 31258, 1, 1, 1.54, 0.10, "GLM pair 32K TURBO vs FAST, docs/models/glm-5.3/README.md",
     false, {}, {}, STRIX_GLM_TURBO_ARM("31258"), {}, false,
     {{31258}, {}, "The TURBO quality citation is 8K, 512 scored rows (exact prompt length unspecified); no 32K gate cited."}},
    // FAST band receipt (LadderRow::band_bound: bound per run to its own reference by profile::bind_band_receipts, so it
    // decides only a known pair execution). Band: the gate windows are 8,192 tokens; the 8K band below them follows the
    // shared band convention (2,049..8,192; 1,024..2,048 is the short row, with its own 1K-2K gate). Prompts of fewer than 1,024 tokens and above 8,192 keep the exact prefill
    // cores until a replay gate covers them (kLongPrefill* below). Ratio: the lower observed 8K EXACT -> bundle ratio
    // (11-19 G1 cold 12.319 -> 8.227 s x1.497; warm 655 -> 1,000 tok/s x1.53; glm_fast SE2/SF2 cold 604.1 -> 991.8
    // tok/s x1.64), 10 % margin. Lower edge timed on the pair CLI (ABBA, cold prefill): 2,049 x1.37, 4,096 x1.47
    // (both above 1 + noise) -> the edge stays at 2,049.
    // Short band 1,024..2,048: pair CLI, one load per arm, product route, cold and warm prefill (exact cores
    // STRIX_GLM_PF_WMMA unset vs the bundle forced): 1,024 tokens 2.17 / 2.17 s -> 1.66 / 1.67 s (x1.31), 2,048 tokens
    // 3.52 / 3.54 s -> 2.62 / 2.64 s (x1.34); same argmax ids. The ratio is the lower one.
    {.lever = "pf_wmma", .value = "1", .tier = strix::profile::Name::fast, .phase = strix::profile::Phase::prefill,
     .device = kTurboPrefillDevice, .min_context = 1024, .max_context = 2048, .min_lanes = 1, .max_lanes = 1,
     .speedup = 1.31, .noise = 0.10,
     .receipt = "GLM pair 1K-2K FAST bundle vs EXACT cores (gate v2 1K-2K route replay PASS), docs/optimizations.md#glm-pf-wmma-x; "
                "1,024: EXACT 2.17 s, FAST 1.66 s (x1.31); 2,048: EXACT 3.52 s, FAST 2.62 s (x1.34)",
     .identity = "v1", .band_bound = true, .band_evidence = {{1024, 2048}, {1024, 2048}, kFastGatePfWmma2k, false}},
    {.lever = "pf_wmma", .value = "1", .tier = strix::profile::Name::fast, .phase = strix::profile::Phase::prefill,
     .device = kTurboPrefillDevice, .min_context = 2049, .max_context = 8192, .min_lanes = 1, .max_lanes = 1,
     .speedup = 1.37, .noise = 0.10,  // the lower measured ratio of the band (2,049; 8,192 gave x1.50)
     .receipt = "GLM pair 8K FAST bundle vs EXACT cores (gate v2 8K route replay PASS), docs/optimizations.md#glm-pf-wmma-x; "
                "lower edge 2,049: EXACT 3.83 s, FAST 2.79 s (x1.37); 4,096: x1.47",
     .identity = "v1", .band_bound = true, .band_evidence = {{2049, 4096, 8192}, {2304, 8192}, kFastGatePfWmma, false}},
    // Sealed GLM long-band rows are bound here by promotion ID.
};
#undef STRIX_GLM_TURBO_ARM
// Startup-scope rows (LadderRow::startup_backends), beside the request-band rows above: the wire ABI of pf_wire_bf16
// is chosen once per process, so its row decides on the backend and startup device and never on a request. It holds
// no prompt band and no execution key. TURBO nests the FAST cell (its column spells the same value), so the FAST row
// is the one receipt of both tiers; the FAST gate bars are inside the TURBO bars.
inline constexpr std::array<strix::profile::LadderRow, 1> kWireStartupLadder{{
    {.lever = "pf_wire_bf16", .value = "1", .tier = strix::profile::Name::fast, .phase = strix::profile::Phase::prefill,
     .device = kWireStartupDevice, .speedup = 1.04, .noise = 0.01, .receipt = kWireBf16Receipt,
     .identity = "glm-pf-wire-bf16-v1", .startup_backends = kWireStartupBackend},
}};
// The engine's ladder: the request-band rows, then the startup row.
inline constexpr auto product_ladder = [] {
    std::array<strix::profile::LadderRow, std::size(product_ladder_rows) + kWireStartupLadder.size()> ladder{};
    std::size_t at = 0;
    for (const auto& row : product_ladder_rows) ladder[at++] = row;
    for (const auto& row : kWireStartupLadder) ladder[at++] = row;
    return ladder;
}();
// Serve shares the measured unscoped timing bands with the CLI. Above their edge it uses the scoped promotion key
// exclusively; the legacy TURBO literal cannot qualify a served request.
inline constexpr std::uint64_t kPrefillBandMaxPrompt = strix::profile::band_max_context(
    product_ladder_rows, "pf_wmma", strix::profile::Phase::prefill, kTurboPrefillDevice, /*include_promotions=*/false);
static_assert(kPrefillBandMaxPrompt >= kPrefillProbePrompt, "the startup probe prompt lies inside the FAST band");

// The provisional pf_wmma arm covers long prompts and other admitted chunk and lane shapes. Each shape needs
// its own scoped gate and timings before automatic promotion. Until then:
//   --profile fast | turbo           the exact prefill cores (TURBO keeps its one measured point, the literal row);
//   --profile fast --allow-pending   the bundle per prompt, as the shared unqualified benchmark arm (receipt stamped;
//                                    --profile turbo --allow-pending nests that FAST cell);
//   STRIX_GLM_PF_WMMA=1 / 0          explicit, as everywhere; --profile exact never runs it.
// The band is keyed on the prompt, the lanes and the chunk. Its promotion key spells the capacity `context=request`
// (rank_defaults::prefill_promotion_execution), so one sealed row decides every --capacity that holds the prompt.
// Seal from the key a plain --profile fast run reports: --allow-pending also opens the decode proposals of the FAST
// column, which are cells of that key. TURBO nests the sealed FAST row.
inline constexpr std::string_view kLongPrefillPromotion = "glm-pair-pf-wmma-long-fast";
inline constexpr std::uint64_t kLongPrefillMinPrompt = kPrefillBandMaxPrompt + 1, kLongPrefillMaxPrompt = 131072;
[[nodiscard]] constexpr bool long_prefill_band(std::uint64_t prompt) noexcept {
    return prompt >= kLongPrefillMinPrompt && prompt <= kLongPrefillMaxPrompt;
}
[[nodiscard]] constexpr bool prefill_benchmark_shape(std::uint64_t prompt, unsigned rows, unsigned lanes) noexcept {
    return rows != 0U && lanes != 0U && prompt >= kPrefillMinPrompt && prompt <= kLongPrefillMaxPrompt &&
           (long_prefill_band(prompt) || rows != kTurboPrefillRows || lanes > 1U);
}
// Besides pf_wmma the FAST column proposes decode work (decode_sp4) and the BF16 wire (pf_wire_bf16: its own gate v2
// receipt and startup row, so it is never a benchmark-only cell), and the benchmark arm opens FAST cells only, so the
// prefill arithmetic that --allow-pending opens in the long band is the gated bundle. A prefill proposal added to the
// FAST column is gated with the band or kept out of it.
[[nodiscard]] constexpr bool fast_column_prefill_is_bundle() noexcept {
    constexpr auto fast = static_cast<std::size_t>(strix::profile::Name::fast);
    for (const auto& lever : product_profile_table)
        if (lever.name != "pf_wmma" && lever.name != "decode_sp4" && lever.name != "pf_wire_bf16" &&
            !lever.value[fast].empty() &&
            lever.value[fast] != lever.builtin)
            return false;
    return true;
}
static_assert(fast_column_prefill_is_bundle(), "a FAST-column prefill proposal changes the long band's composition");
inline const strix::profile::Engine product_profile_engine{"glm-pair", "", product_profile_table, false, "glm-turbo-v1",
                                                           {}, {}, product_ladder};

// The IU4 contract of stored_i4 (strix/lowprec/iu4_route.hpp). The routed K4 experts are 4.00 bpw, so the W4A16 decode
// image reads 1.06x their bytes: no TURBO/FAST column may select fast_i4 before a decode timing receipt shows the
// trellis incumbent compute-bound, and a prefill timing receipt on the current tree. Measured on the pair (one binary,
// arms interleaved): the prefill wins, the C1 decode loses (the IU4 rows read their 1.06x bytes at the trellis
// kernel's own efficiency), so only the prefill receipt is set and the audit keeps the TURBO column pending.
inline constexpr strix::lowprec::iu4::Row kIu4StoredI4{
    .lever = "stored_i4", .on_value = "fast_i4", .prefill = strix::lowprec::iu4::Kernel::grouped_iu4a4,
    .decode = strix::lowprec::iu4::Kernel::grouped_w4a16, .residency = strix::lowprec::iu4::Residency::replaces,
    .source = {strix::weight::DecoderFormat::exl3, 4U, 0.0},
    .prefill_receipt = true,
    .evidence = "pair, 4 ABAB pairs: 8K prefill 8.74 vs 8.95 s (-2.4 %), 512 -2.6 %; C1 plain decode 38.83 vs 38.59 "
                "ms/token (+0.6 %, every pair): no decode receipt"};
static_assert(strix::lowprec::iu4::audit(kIu4StoredI4, product_profile_table).empty());

}  // namespace strix::glm::rank_defaults
