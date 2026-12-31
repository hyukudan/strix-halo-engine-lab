#pragma once
// Product-profile rows of the MiniMax M3.1 pair apps (strix-minimax-rank / strix-minimax-serve): the levers that are
// OFF by default (the defaults-ON items stay in mm_defaults.cpp kItems) and that both ranks must agree on. Resolved by
// the one MiniMax resolver (mm_defaults.cpp prefill_policy / profile_resolution): engine, session-cache identity,
// effective config and rank agreement read the same values. A row at its builtin value is left out of the profile
// fingerprint (omit_builtin_fingerprint), so with every row OFF these rows add no fingerprint inputs.
// Complete cache compatibility also depends on the executable and raw environment identity.
// FAST still uses its existing bundle switch. Product TURBO proposals stay pending until
// the adapter admits and exports them through prefill_policy before engine construction.
#include "strix/engine_profile.hpp"
#include "strix/profile/gate_records.hpp"
#include "strix/fast_profile.hpp"
#include "strix/lowprec/iu4_route.hpp"
#include "strix/model_data/minimax_m3_1_flash.hpp"
#include "xport/exchange_format.hpp"

#include <array>
#include <string_view>

namespace strix::minimax::defaults {

// STRIX_MM_FAST_PREFILL=1 (default off) = profile mm-fast-pf-v2:
//   MSA attention  STRIX_MM_PF_MSA_FLASH=1  msa-flash-bf16-l40-v1 (one-term BF16 operands on the shared key-split
//                  WMMA flash core, layers STRIX_MM_PF_MSA_FLASH_LAYERS = 40-59), on the exact EXL3 MoE base only:
//                  the bundle does not select it with STRIX_MMX_MODEL_FORMAT=fast_i4 (gate fails there, KL 0.079).
//   MoE router     STRIX_MM_PF_ROUTER_WMMA=1  mm-pf-router-wmma-v1 (router product of the MoE layers in
//                  STRIX_MM_PF_ROUTER_WMMA_LAYERS = 40-59 on the shared FP16 WMMA core; sigmoid, bias, selection
//                  unchanged), same EXL3-only admission. v2 = v1 + this member (gate 8K + 32K, pfe2o).
// A set member variable wins over the bundle ("0" = off beats it). Changes logits.
inline constexpr strix::fast_profile::Member kFastMembers[] = {
    {"STRIX_MM_PF_MSA_FLASH", "1", "msa-flash-bf16-l40-v1", "1 2 3"},
    {"STRIX_MM_PF_ROUTER_WMMA", "1", "mm-pf-router-wmma-v1"},
};
inline constexpr strix::fast_profile::Bundle kFastBundle{"STRIX_MM_FAST_PREFILL", "mm-fast-pf-v2", kFastMembers,
                                                         "docs/optimizations.md#fast-key-split-msa-attention-core-mm-pf-msa-flash"};
inline constexpr const char* kMsaFlashLayers = "40-59";  // passes the FAST gate on EXL3 at 8K and 32K; 30-59 8K only
// FAST mm-pf-router-wmma-v1 (STRIX_MM_PF_ROUTER_WMMA=1, or the bundle mm-fast-pf-v2; "0" opts out): the prefill
// router product of the MoE layers in STRIX_MM_PF_ROUTER_WMMA_LAYERS on the shared FP16 WMMA core. The default set is
// the flash set: a change in a shallower layer alters every later selection (the onset rule of the MSA gate).
inline constexpr const char* kRouterWmmaLayers = "40-59";
inline constexpr auto kMsaLayers = static_cast<unsigned>(strix::model_data::minimax_m3_1_flash::dims::layers);
inline constexpr auto kFirstIu4Layer = static_cast<unsigned>(strix::model_data::minimax_m3_1_flash::moe::first_layer);
// Index projections (index q of the rank's heads + the shared index key, attn/index_proj.hpp) on the shared dense
// FP16 WMMA core (core/f16_dense_tall.hpp; x16 tile form from kX16Rows rows) instead of the exact slab chains:
// STRIX_MM_PF_IDX_WMMA=1 on the layer set STRIX_MM_PF_IDX_WMMA_LAYERS (builtin kIdxWmmaLayers = the bundle's flash
// onset, so the onset-matched floor nulls of the flash gate apply). Prefill rows > 8 only (decode keeps its exact
// kernels). Changes the index scores, hence near-tie block selections. Not a bundle member until its gate passes.
inline constexpr const char* kIdxWmmaLayers = "40-59";
inline constexpr const char* kIdxWmmaPolicy = "minimax-index-proj-wmma-v1";

// Named one-term policies (canonical layer ranges -> policy id), unchanged FAST gate (KL <= 0.02, top-1 >= 93 %,
// dNLL <= 0.01) on EXL3, 256 rows per prompt:
//   l40-v1  8K PASS (3 prompts, KL 0.0012); 32K PASS (b32k KL 0.0029, c32k KL 0.0029, top-1 99.6 / 100 %): the bundle's.
//   l30-v1  8K PASS (KL 0.0076, top-1 98.2 %, dNLL -0.0096); 32K FAIL (b32k KL 0.042, dNLL +0.012; c32k dNLL +0.016):
//           explicit STRIX_MM_PF_MSA_FLASH_LAYERS=30-59 only, for prompts of at most 8K tokens. The layer set is
//           resolved once per process, so the bundle cannot switch it by prompt length.
// Any other mask / the two-term mode is reported by its ranges. Mode 3 (quality PASS at 8K/32K; valid speed evidence pending, explicit only) = one-term
// operands on the shared core's row-group form (attn_core/sparse_flash_rowgroup.hpp: 4 neighbouring rows per
// work-group share each K/V tile; one softmax stream per row): policy msa-flash-bf16-rg4-l<ranges>.
struct MsaFlashPolicy {
    const char* layers;
    const char* policy;
};
inline constexpr MsaFlashPolicy kMsaFlashPolicies[] = {
    {"40-59", "msa-flash-bf16-l40-v1"},
    {"30-59", "msa-flash-bf16-l30-v1"},
};
inline constexpr const char* msa_flash_policy(std::string_view layers) {
    for (const auto& p : kMsaFlashPolicies)
        if (layers == p.layers) return p.policy;
    return nullptr;
}
static_assert(msa_flash_policy(kMsaFlashLayers) != nullptr &&
                  std::string_view(msa_flash_policy(kMsaFlashLayers)) == std::string_view(kFastMembers[0].policy),
              "the bundle member's policy id names the bundle's layer set");

// Bundle selection is requested provenance; only effective members enter agreement.
inline constexpr xport::BlockExchangeCapability kBlockPrefillFormats[] = {
    {xport::ExchangeFormat::i8b64, profile::Name::turbo},
    {xport::ExchangeFormat::i6b64, profile::Name::turbo},
    {xport::ExchangeFormat::i4b64, profile::Name::turbo},
};

inline constexpr const char* kRotatedW4a4Identity = "minimax-rot-w4a4-g32-v1";
inline constexpr std::array<strix::profile::Lever, 14> profile_table{{
    // Prefill only: MSA attention of windows > 8 rows; selection, block lists and K/V caches unchanged.
    // fast: member of the qualified bundle mm-fast-pf-v2 ('--profile fast' expands the bundle, mm_defaults.cpp
    // prefill_policy: same admission as STRIX_MM_FAST_PREFILL=1). The fast cells of the two members are the bundle's
    // values; tests/profile_fast_set_tests.cpp fails if one is emptied.
    {.name = "msa_flash", .env = "STRIX_MM_PF_MSA_FLASH", .option = "", .value = {"", "1", "", "1"}, .builtin = "0",
     .kind = strix::profile::Kind::bit_changing, .ready = {true, true, true, false}, .runnable = {true, true, true, false},
     .target = "", .off = "0",
     .source = "msa-flash-bf16-l40-v1, bundle mm-fast-pf-v2 (EXL3 gate PASS 8K KL 0.0012, 32K KL 0.0029; docs/optimizations.md#fast-key-split-msa-attention-core-mm-pf-msa-flash); "
               "2 = explicit two-term operands; TURBO inherits FAST on the incumbent layer set",
     .native_option = false, .provisional = {}, .omit_builtin_fingerprint = true, .same_bits = {},
     .identity = {{{"0", "v1"}, {"1", "v1"}, {"2", "msa-flash-bf16-2term-v1"},
                   {"3", "msa-flash-bf16-rowgroup-v1"}}}},
    {.name = "msa_flash_layers", .env = "STRIX_MM_PF_MSA_FLASH_LAYERS", .option = "", .value = {"", "", "", "0-59"},
     .builtin = kMsaFlashLayers, .kind = strix::profile::Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {true, true, true, false}, .target = "", .off = "",
     .source = "FAST MSA flash layer set (read only while msa_flash is on); pending turbo adapter admission/export for 0-59, then per-prompt qualification with scripts/bench/mmflash",
     .native_option = false, .provisional = {}, .omit_builtin_fingerprint = true, .same_bits = {},
     .identity = {{{kMsaFlashLayers, "v1"}, {"0-59", "v1"}}}},
    {"model_format", "STRIX_MMX_MODEL_FORMAT", "", {}, "exl3", strix::profile::Kind::bit_changing,
     {true, false, true, false}, {true, false, true, true}, "", "exl3",
     "minimax-fast-i4: transient IU4 prefill, EXL3 resident and used in decode; automatic candidate is iu4_layers", false, {}, true, {}, {{{"exl3", "exl3-v1"}, {"fast_i4", "minimax-fast-i4-v1"}}}},
    {"iu4_layers", "STRIX_MM_IU4_LAYERS", "", {"", "", "", "38-59"}, "none", strix::profile::Kind::bit_changing,
     {true, false, true, false}, {true, false, true, true}, "", "none",
     "minimax-fast-i4: absolute trunk layer indices; W4A4 fails the 8K FAST gate; ladder evidence against FAST pending", false, {}, true, {}, {{{"none", "v1"}, {"38-59", "minimax-fast-i4-v1"}}}},
    {"iu4_a8", "STRIX_MMX_FAST_I4_A8", "", {}, "0", strix::profile::Kind::bit_changing,
     {true, false, true, false}, {true, false, true, true}, "", "0", "Two A4 planes for the activation; explicit IU4 subpolicy", false, {}, true, {},
     {{{"0", "v1"}, {"", "v1"}, {"gate_up", "minimax-iu4-a8-gate-up-v1"},
       {"down", "minimax-iu4-a8-down-v1"}, {"all", "minimax-iu4-a8-all-v1"}}}},
    // Prefill only: index projections of rows > 8 on the shared FP16 WMMA core; K/V caches and MSA attention unchanged.
    {.name = "idx_wmma", .env = "STRIX_MM_PF_IDX_WMMA", .option = "", .value = {"", "", "", ""}, .builtin = "0",
     .kind = strix::profile::Kind::bit_changing, .ready = {true, false, true, false}, .runnable = {true, true, true, false},
     .target = "", .off = "0", .source = "minimax-index-proj-wmma-v1 (opt-in; FAST gate e3wire)",
     .native_option = false, .provisional = {}, .omit_builtin_fingerprint = true, .same_bits = {},
     .identity = {{{"0", "v1"}, {"1", kIdxWmmaPolicy}}}},
    {.name = "idx_wmma_layers", .env = "STRIX_MM_PF_IDX_WMMA_LAYERS", .option = "", .value = {"", "", "", ""},
     .builtin = kIdxWmmaLayers, .kind = strix::profile::Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {true, true, true, false}, .target = "", .off = "",
     .source = "FAST index projection layer set (read only while idx_wmma is on)",
     .native_option = false, .provisional = {}, .omit_builtin_fingerprint = true, .same_bits = {},
     .identity = {{{kIdxWmmaLayers, "v1"}}}},
    // Shared TP2 prefill exchange format: FAST defaults to bf16, TURBO (and STRIX_TP2_WIRE_INT8=1) defaults to i8b64;
    // EXACT, QUALITY, standard and baseline keep f32. Explicit STRIX_TP2_EXCHANGE_FMT / STRIX_MINIMAX_XPORT_FMT win.
    strix::xport::exchange_format_lever(),
    // Prefill only: router product of the listed MoE layers on the FP16 WMMA core; sigmoid, bias and selection unchanged.
    // fast: member of mm-fast-pf-v2 (see msa_flash); TURBO nests FAST (empty cell).
    {.name = "router_wmma", .env = "STRIX_MM_PF_ROUTER_WMMA", .option = "",
     .value = {"", "1", "", ""}, .builtin = "0", .kind = strix::profile::Kind::bit_changing,
     .ready = {true, true, true, false}, .runnable = {true, true, true, false}, .target = "", .off = "0",
     .source = "mm-pf-router-wmma-v1, bundle mm-fast-pf-v2 (gate PASS 8K KL 0.0020 and 32K with the bundle)",
     .native_option = false, .provisional = {}, .omit_builtin_fingerprint = true, .same_bits = {},
     .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = "router_wmma_layers", .env = "STRIX_MM_PF_ROUTER_WMMA_LAYERS", .option = "", .value = {"", "", "", ""},
     .builtin = kRouterWmmaLayers, .kind = strix::profile::Kind::bit_changing, .ready = {true, false, true, false},
     .runnable = {true, true, true, false}, .target = "", .off = "",
     .source = "FAST router layer set (read only while router_wmma is on)",
     .native_option = false, .provisional = {}, .omit_builtin_fingerprint = true, .same_bits = {},
     .identity = {{{kRouterWmmaLayers, "v1"}}}},
    // Decode half-sums through the shared pair adapter (mm_defaults.hpp kDecodeWire, resolve_pair_wire): the adapter
    // validates 0/1 and FAST/TURBO admission (native_option: its own admission, no CLI word). FAST selects 1 and TURBO
    // nests FAST (empty cell); decode_wire() applies the cell with the switch unset. EXACT, a baseline and '0' keep the
    // FP32 join. OFF omits the legacy fingerprint. The identity is the adapter's (checked at resolution).
    {.name = "decode_wire_bf16", .env = "STRIX_MM_DECODE_WIRE_BF16", .option = "",
     .value = {"", "1", "", ""}, .builtin = "0", .kind = strix::profile::Kind::bit_changing,
     .ready = {true, true, true, false}, .runnable = {true, true, true, true}, .target = "", .off = "0",
     .source = "minimax-decode-xjoin-bf16-rne-v1: gate v2 FAST PASS (2x gfx1151 EXL3, 4 held-out windows, 1,020 replay rows: "
               "KL 0.0042, top-1 0.9971, dNLL -0.0035, flip ratio 0.21; free arm PASS under null floor); C1 +15.0%, C8 +3.3%",
     .native_option = true,
     .provisional = {}, .omit_builtin_fingerprint = true, .same_bits = {},
     .identity = {{{"0", "v1"}, {"1", "minimax-decode-xjoin-bf16-rne-v1"}, {"i8b64", "minimax-decode-xjoin-i8b64-maxabs-v1"}}}},
    // Decode only (rows <= 8): attention q/k/v/o and the head slice read as Strix pack SP4 rows (fixed table) through the
    // shared small-M SP4 launch, transcoded from the EXL3 tensors by strix-lowbit-calib-pack (a pack file next to the
    // model, pinned identity, absent or different = declines to the trellis incumbent with a receipt line). Prefill and
    // EXACT keep the trellis image. FAST / TURBO declare it, pending until the corrected gate v2 and a decode timing
    // receipt exist; the explicit switch runs it ahead of that (stamped unqualified). 1 = attention + head, attn, head.
    {.name = "decode_sp4", .env = "STRIX_MM_DECODE_SP4", .option = "", .value = {"", "1", "", "1"}, .builtin = "0",
     .kind = strix::profile::Kind::bit_changing, .ready = {true, false, true, false}, .runnable = {true, true, true, true},
     .target = "", .off = "0",
     .source = "awaits gate v2 (held-out windows, per band) and decode timing receipts; pack: strix-lowbit-calib-pack over the .trellis tensors",
     .native_option = false, .provisional = {}, .omit_builtin_fingerprint = true, .same_bits = {},
     .identity = {{{"0", "v1"}, {"1", "mm-decode-sp4-attn-head-v1"}, {"attn", "mm-decode-sp4-attn-v1"}, {"head", "mm-decode-sp4-head-v1"}}}},
    // Prefill only, explicit opt-in (no profile selects it): dense MLP gate/up/down of layers 0-2 on the fixed K order
    // wherever the library split differs (identity mmx-pf-linear-s1-v2). Needs the invariant order; refused with the
    // adaptive order / baseline and with STRIX_MM_PREFILL_IDENTITY=fp32 (mm_defaults.cpp dense_tail_fixed).
    {.name = "pf_dense_tail_fixed", .env = "STRIX_MM_PF_DENSE_TAIL_FIXED", .option = "", .value = {"", "", "", ""}, .builtin = "0",
     .kind = strix::profile::Kind::bit_changing, .ready = {true, false, true, false}, .runnable = {true, true, true, false},
     .target = "", .off = "0",
     .source = "mmx-pf-linear-s1-v2 opt-in; native two-rank identity and workload receipt pending",
     .native_option = false, .provisional = {}, .omit_builtin_fingerprint = true, .same_bits = {},
     .identity = {{{"0", "v1"}, {"1", "mmx-pf-linear-s1-v2"}}}},
    {"moe_expert_gemm", "STRIX_MOE_EXPERT_GEMM", "", {}, "table", strix::profile::Kind::bit_changing,
     {true, false, true, false}, {false, true, false, true}, "", "table",
     "Rotated W4A4 prefill on the model's A4 layers only, explicit pending gate v2 and timing", false, {}, true, {},
     {{{"table", "v1"}, {"w4a4", kRotatedW4a4Identity}}}},
}};

// FAST gate v2 ledger (strix::profile::FastGate): the qualified fast cell outside the bundle and its receipt.
inline constexpr std::string_view kFastGateDecodeWire =
    "FAST gate v2 PASS (gate_v2.py qual), pair 2x gfx1151, EXL3 3.06 bpw, 4 held-out windows g1_1k..g4_1k, K=256 decode "
    "dump, 1,020 scored rows, MoE layer-3 one-ulp nulls x3. Route replay (no null floor): KL 0.00420, top-1 0.9971 "
    "(null 0.9938), dNLL -0.00351 (se 0.00380; null +0.00500), route flip ratio 0.21. Free-running: KL 0.42181 (null "
    "0.67666), top-1 0.8324 (null 0.7863), dNLL -0.09583 (null +0.04284): PASS under the null floor; docs/optimizations.md";
inline constexpr strix::profile::FastGate fast_gates[] = {{"decode_wire_bf16", "1", kFastGateDecodeWire}};

// TURBO gate v2 ledger (strix::profile::GateRecord tier turbo, strix/profile/gate_records.hpp; tests/profile_tier_superset_tests.cpp).
inline constexpr std::array<strix::profile::GateRecord, 0> turbo_gates{};

// Ladder rows (strix::profile::LadderRow): incumbent grants for the mm-fast-pf-v2 bundle members the resolver ran before
// the ladder rule (the decode wire has its own startup-scope timing row below). TURBO nests FAST (it resolves over the admitted FAST set).
inline constexpr strix::profile::LadderRow ladder_rows[] = {
    strix::profile::incumbent_cell("msa_flash", "1", strix::profile::Name::fast,
                                   "bundle mm-fast-pf-v2: EXL3 gate PASS 8K KL 0.0012, 32K KL 0.0029", "v1"),
    strix::profile::incumbent_cell("router_wmma", "1", strix::profile::Name::fast,
                                   "bundle mm-fast-pf-v2: gate PASS 8K KL 0.0020 and 32K with the bundle", "v1")};
// The startup scope of decode_wire_bf16: the HIP backend on the architecture of the measured pair (2 ranks).
inline constexpr std::string_view kDecodeWireStartupBackend = "hip", kDecodeWireStartupDevice = "gfx1151";
// Pair timing of the decode wire: HTTP serve --profile fast, 2x gfx1151 EXL3, interleaved ABAB, FP32 vs BF16 join.
// The ratio is the C1 one (C8 +3.3 %, the batch-8 regime, also above the noise margin).
inline constexpr std::string_view kDecodeWireReceipt =
    "MiniMax pair decode, STRIX_MM_DECODE_WIRE_BF16 1 vs 0, 2 ranks gfx1151 EXL3 serve ABAB: C1 128 tok 17.16 -> 19.73 "
    "tok/s (x1.15), C8 8x128 tok 46.94 -> 48.48 tok/s (x1.033); gate v2 FAST PASS replay + null-floor free "
    "(4 windows, 1,020 rows, kFastGateDecodeWire), docs/optimizations.md";
// Startup-scope rows (LadderRow::startup_backends), beside the grants above: the decode join format is fixed when the
// pair exchanger is built, so its row decides on the backend and startup device, never on a request. It holds no
// context band and no execution key. TURBO nests the FAST cell (empty TURBO column), so the FAST row is the receipt of
// both tiers; the FAST gate bars are inside the TURBO bars.
inline constexpr std::array<strix::profile::LadderRow, 1> kDecodeWireStartupLadder{{
    {.lever = "decode_wire_bf16", .value = "1", .tier = strix::profile::Name::fast, .phase = strix::profile::Phase::decode,
     .device = kDecodeWireStartupDevice, .speedup = 1.15, .noise = 0.01, .receipt = kDecodeWireReceipt,
     .identity = "minimax-decode-xjoin-bf16-rne-v1", .startup_backends = kDecodeWireStartupBackend},
}};
// The engine's ladder: the incumbent grants, then the startup row.
inline constexpr auto ladder = [] {
    std::array<strix::profile::LadderRow, std::size(ladder_rows) + kDecodeWireStartupLadder.size()> out{};
    std::size_t at = 0;
    for (const auto& row : ladder_rows) out[at++] = row;
    for (const auto& row : kDecodeWireStartupLadder) out[at++] = row;
    return out;
}();

// The IU4 contract of the transient FAST_I4 prefill (strix/lowprec/iu4_route.hpp). Decode keeps the K3 EXL3 experts:
// an IU4 decode image would read 1.42x their bytes, against a gate_up incumbent at about 93 % of the byte roof.
// Prefill at 8K (STRIX_MMX_FAST_I4_STATS): IU4 MoE group 79.5 ms per layer against 109.2 ms on EXL3, but the per-prefill
// conversion costs 19.6 ms per layer of GPU work (side-stream prefetch measured neutral), so IU4 38-59 gains only
// with the FAST bundle kept, which mm_defaults drops on IU4; the TURBO column stays pending (see kIu4Layers).
inline constexpr strix::lowprec::iu4::Row kIu4ModelFormat{
    .lever = "model_format", .on_value = "fast_i4", .prefill = strix::lowprec::iu4::Kernel::grouped_iu4a4,
    .residency = strix::lowprec::iu4::Residency::jit, .source = {strix::weight::DecoderFormat::exl3, 3U, 0.0},
    .evidence = "W4A4 fails the 8K FAST gate; ladder evidence against FAST pending"};
inline constexpr strix::lowprec::iu4::Row kIu4Layers{
    .lever = "iu4_layers", .on_value = "38-59", .prefill = strix::lowprec::iu4::Kernel::grouped_iu4a4,
    .residency = strix::lowprec::iu4::Residency::jit, .source = {strix::weight::DecoderFormat::exl3, 3U, 0.0},
    .evidence = "TURBO candidate 38-59, pair 8K: as resolved (FAST bundle dropped on IU4) +6..10 % TTFT against FAST; "
                "with the bundle kept -2.7 % (two pairs); gate vs exact 1,024 rows KL 0.126 / 0.127 (> 0.12 TURBO), "
                "top-1 0.858 / 0.856, dNLL -0.10 / -0.12 (reference check pending): no prefill receipt"};
static_assert(strix::lowprec::iu4::audit(kIu4ModelFormat, profile_table).empty());
static_assert(strix::lowprec::iu4::audit(kIu4Layers, profile_table).empty());

}  // namespace strix::minimax::defaults
