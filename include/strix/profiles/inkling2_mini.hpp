#pragma once

#include "strix/engine_profile.hpp"
#include "strix/spec/block_draft_policy.hpp"
#include "strix/weight/levers.hpp"
#include "strix/weight/lowbit_folded_scale_profile.hpp"
#include "strix/weight/lowbit_rows_select_profile.hpp"
#include "strix/weight/registry.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::inkling2 {

// The resident binding supplies its consumer formats and complete-model receipts. The lever is the shared
// generic policy weights.attention_head.q8_0@1; records under its former model-named id still resolve to it.
inline constexpr weight::WeightLoadPolicy kMiniWeightLoadPolicy = weight::with_legacy(
    weight::kAttentionHeadQ8Policy, {"inkling2-mini-attention-head-bf16-q8_0", 1});

// One resident image serves both regimes (prompt chunks and one-row steps share it, in the CLI and in a served
// cohort step), so its storage changes only when every regime has a gate v2 PASS row and one of them a measured gain.
inline constexpr std::array<std::string_view, 2> kMiniWeightLoadRegimes{weight::kPrefillRegime, weight::kDecodeRegime};

// Gate v2 rows of the shared policy (receipt ids name the evidence register entry; detailed receipts stay outside
// the repository). PREFILL, gfx1151, HIP device compiler clang 24.0.0git d6f6cb691863: PASS, 39 windows (prose,
// code, structured at 8K, 32K and 64K), 2,457 pooled rows; no measured gain in this regime (prompt projections are
// WMMA-bound: 8K 4,684 -> 4,673 ms, 32K 20,650 -> 20,732 ms), so the row is gate-only. Decode qualification
// is pending. FAST and TURBO use BF16 by default; --profile fast --qualify-q8 selects the qualification arm.
inline constexpr weight::WeightLoadDecision kMiniWeightLoadRows[] = {
    {kMiniWeightLoadPolicy.id,
     {weight::Backend::hip, "gfx1151", "hip-clang-24.0.0git-d6f6cb691863", weight::kPrefillRegime,
      weight::digest_from_hex("06b924b4f4116787df43a3668795417070ca22669e6314fd3bb8250eb29bd9c6"),
      weight::digest_from_hex("65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1")},
     weight::digest_from_hex("d64b562553020001310a9ad9831d4197fb17ae47ae8cc49fa3fec80fdc51518c"), {},
     {"docs/decisions/evidence-register.md#inkling-2-mini-q8_0-attention-and-head-on-gfx1151", "2026-11-23", 2457,
      65536}},
};
inline constexpr std::span<const weight::WeightLoadDecision> kMiniWeightLoadDecisions{kMiniWeightLoadRows};
// FAST weight mix (data): the head alone in q4_g64 from the calibrated pack, every other role BF16. It loads only
// through a FAST row, and there is none: on the held-out decode gate (39 windows, prose / code / structured, 8K-64K) the
// head row passed every class and the pooled bars but failed dNLL on two prose windows, so FAST keeps the BF16 image
// and the q4 head is part of the TURBO mix only.
inline constexpr weight::WeightLoadPolicy kMiniFastWeightPolicy = weight::kHeadQ4Policy;
// The explicit TURBO lever (STRIX_INK_LOWBIT_TURBO=1) admits this mix, attention projections and head in q4_g64 from
// the calibrated pack, only through a matching low-bit decision row (kMiniLowBitDecisions: backend, device, measured
// context / lanes / step widths); outside the row the incumbent BF16 image loads and the receipt says why
// (mini_lowbit_row_decline). It is not a TURBO default: since the HIP greedy pick screens the BF16 head, the row decodes
// slower than FAST at B=1 (served, 16 slots, context 16384, ABBA: 20.08 / 20.10 against 23.10 / 23.70 tok/s) and within
// FAST's own spread at C8 / C16 (48.80 / 48.80 against 47.60 / 49.02; 58.79 / 59.02 against 55.74 / 58.19), so the
// ladder rule leaves TURBO on the tier below. The row states that current receipt, so it admits nothing until a new one.
inline constexpr std::string_view kMiniLowBitTurbo = "inkling2-mini-lowbit-turbo@1";
inline constexpr std::string_view kMiniLowBitPackFile = "inkling2-mini-q4.lowbit-pack";
// Head in Strix pack SP4 (fixed table) from an explicit calibrated pack (STRIX_LOWBIT_PACK, strix-lowbit-calib-pack
// --storage unembed.weight=sp4 --table fixed): the decode-only head arm (BF16 image kept for prefill, verify and the
// widths outside the band). The FAST column (TURBO inherits it) targets the attention projections + head arm ("sp4t-attn")
// with the governed pack below in the decode regimes of its kMiniLadder rows (mini_decode_lowbit_head: the command line
// and the server resolve it with their instance's decode regime); the head-alone arm ("sp4t") stays explicit.
inline constexpr std::string_view kMiniLowBitHead = "inkling2-mini-lowbit-head@1";
// The SP4 attention + head pack the FAST column was gated and timed with (strix-lowbit-calib-pack, technique both,
// damp 0.1, 97 matrices: q/k/v/o x 24 + head), read beside the model unless STRIX_LOWBIT_PACK names another one.
inline constexpr std::string_view kMiniSp4AttnPackFile = "inkling2-mini-sp4t-attn.lowbit-pack";
inline constexpr weight::Digest256 kMiniSp4AttnPackIdentity =
    weight::digest_from_hex("ede1ecc1ceb47a15013bb3b2364060a38311766a32c7a89f1f2b920ee44be5ef");
inline constexpr weight::WeightLoadPolicy kMiniSp4HeadPolicy = weight::kHeadSP4TPolicy;
inline constexpr weight::WeightLoadPolicy kMiniTurboWeightPolicy = weight::kAttentionHeadQ4Policy;
// The row covers decode steps only. The low-bit copies are resident beside the BF16 image used for
// prefill, verify and decode widths outside the receipt.
inline constexpr std::string_view kMiniWeightRegime = weight::kDecodeRegime;

// The calibrated pack the TURBO row was measured with (strix-lowbit-calib-pack, technique both, damp 0.1, q4 for the
// attention projections and the head; docs/engine/lowbit-calibration.md). The evidence belongs to this
// identity. Qualification accepts an explicit pack via STRIX_LOWBIT_PACK.
inline constexpr weight::Digest256 kMiniLowBitPackIdentity =
    weight::digest_from_hex("b0bd0103dcdd9ffd89e65ae06a3d86663d516c5eb09f263346555d2376bf658e");

// Served receipt (gfx1151, 16 slots, context 16384, 256 tokens per request): EXACT (= FAST) B=1 decode 23.36 tok/s,
// C8 53.76, C16 66.74; TURBO row, q4 attention and head, 27.03 / 68.48 / 86.60 tok/s. 8K prefill 14.15 s EXACT,
// 14.38 s TURBO (neutral to slower), so prompt chunks keep the BF16 image and the row is decode-only, banded to the
// step widths the receipt measured a gain at (kMiniLowBitStepBand rows). Its quality against BF16 is stated in the
// row: decode gate, 39 held-out windows, 2457 rows, scored on the production route (the BF16 image prefills the
// teacher prefix, the q4 copies run the decode steps). The q4 head alone fails the FAST bar on two prose windows.
inline constexpr weight::Digest256 kMiniLowBitBuild =
    weight::digest_from_hex("89665a6147dd8ca5eefcf4fbc4306f56a4c9e5e35bea774943d22ea08dd60f03");
inline constexpr weight::Digest256 kMiniCheckpoint =
    weight::digest_from_hex("65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1");
inline constexpr std::uint32_t kMiniLowBitStepBand = 16U;
inline constexpr weight::WeightLoadExtent kMiniLowBitMeasuredExtent{16384U, 16U};

// Active decode widths that read the bound low-bit image: every width from one row to the measured band. The low-bit
// rows sum each (row, output) in a fixed K order, so a lane's bits do not depend on how many lanes share its pass; a
// width outside the set would switch a lane between the low-bit and the BF16 image as the cohort grows and shrinks
// (admission and tail), and its ids would follow the arrival timing. Configured context and lanes must also be known
// and within the row's evidence caps.
inline constexpr bool mini_lowbit_receipt_width(std::uint32_t rows) noexcept {
    return rows >= 1U && rows <= kMiniLowBitStepBand;
}

inline constexpr std::array<weight::WeightLoadDecision, 1> kMiniWeightLoadDecisionRows{{
    {kMiniTurboWeightPolicy.id,
     {weight::Backend::hip, "gfx1151", "hip-clang-24.0", kMiniWeightRegime, kMiniLowBitBuild, kMiniCheckpoint},
     {},
     weight::digest_from_hex("54182047338baf7005882cf2062d334aea4b8bb662d6cb484f1ccfce6926508b"),
     {.receipt = "docs/engine/lowbit-calibration.md", .date = "2026-11-24", .rows = 2457,
      .max_context = kMiniLowBitMeasuredExtent.context, .max_lanes = kMiniLowBitMeasuredExtent.lanes,
      // Current receipt (screened BF16 head on HIP, served, 16 slots, context 16384, ABBA): the lowest ratio of the
      // measured widths, B=1 20.08 against 23.70 tok/s (C8 48.80 against 49.02, C16 58.79 against 58.19: within
      // FAST's spread). Not a gain, so the explicit lever declines until a new receipt; the earlier 27.03 / 23.36
      // was measured against the unscreened BF16 head and is history only.
      .speedup = 20.08 / 23.70,
      .tier = profile::Name::turbo, .max_rows = kMiniLowBitStepBand},
     "vs BF16 decode (bf16 prefill, q4 decode) kl=0.0033 top1=0.980 dnll=+0.0027 flips=0.00x windows_failed=0/39 "
     "pack=b0bd0103dcdd9ffd"},
}};
inline constexpr std::span<const weight::WeightLoadDecision> kMiniLowBitDecisions{kMiniWeightLoadDecisionRows};

// `extent`: what the instance holds, the same rule for the CLI and the server: context = the resident positions
// (serial CLI: prompt + generated tokens of its one sequence; server: its configured context), lanes = concurrent
// decode lanes (serial CLI: 1; server: its slot cap, 0 when the slot count is left to the memory budget). A banded
// row applies only inside its bands. `first`: the lower endpoint of the resident image (0 = the `extent` value).
inline weight::WeightLoadPlan resolve_mini_weight_load(
    profile::Name tier, const weight::WeightLoadScope& scope,
    std::span<const weight::FormatId> consumer_formats, bool enabled, bool qualify,
    std::span<const weight::WeightLoadDecision> decisions = kMiniWeightLoadDecisions, weight::WeightLoadExtent extent = {},
    weight::WeightLoadExtent first = {}) {
    return weight::resolve_weight_load(weight::builtin_registry(), kMiniWeightLoadPolicy,
        {tier, scope, consumer_formats, enabled, qualify, kMiniWeightLoadRegimes, extent, first}, decisions);
}

// FAST lever: W4A4 experts. Multi-row prompt-prefill chunks run the NVFP4 expert layers through the shared grouped W4A4
// operand class (moe_core/grouped_w4a4.hpp, identity grouped-nvfp4-w4a4-f32-v1: activations quantised once per projection
// input by the family NVFP4 rule, sm_120 block-scaled FP4 MMA, weights used as stored). MXFP8 layers, decode, verify and
// one-row calls keep the BF16 tile. CUDA sm_120 only (HIP refuses a selected class). The FAST cell is class r2 (two
// nearest@1 NVFP4 terms per activation on both projections, nvfp4-r2@1): it runs in the prompt-prefill regimes of its
// sealed promotion band and the tier below runs elsewhere. Off switch: STRIX_INK_MOE_W4A4=0.
// TURBO cell iu4: the rotated integer class on HIP (moe_core/grouped_iu4a4.hpp, grouped-iu4a4-rot-v1; multi-row prefill
// chunks of every expert layer, rotated images built once at load). Ready under --profile turbo with its declared quality
// (gate v2, prefill regime; TURBO needs a measured quality and a speed receipt, not the FAST gate), so the CLI and a model
// preset (strix-serve) admit the same cell. It runs only in the prefill regimes of kMiniLadder below; every other regime
// (decode, other devices, unmeasured prompt sizes) resolves to the FAST cell, so CUDA keeps its BF16 tile.
inline constexpr std::string_view kMiniMoeW4a4 = "inkling2-mini-moe-w4a4@1";
// Narrow expert image: the checkpoint's MXFP8 expert layers are transcoded to NVFP4 at load (shared
// weight/formats/microscaled_encode.hpp, mse@2 block scales, one outer scale per expert) and every expert consumer
// reads them as NVFP4 (4.5 instead of 8.25 bits per weight). The checkpoint's NVFP4 layers are untouched. Bit-changing,
// every regime (prefill, decode, verify, served), HIP and the CUDA resident route (the CUDA step program refuses it).
// Pending: gate v2 quality against BF16 and a served receipt decide FAST or TURBO. Off switch: STRIX_MOE_EXPERTS_NVFP4=0.
inline constexpr std::string_view kMiniExpertsNvfp4 = "moe.experts.mxfp8-nvfp4@1";

// Exact lever, opt-in: the grouped MoE down projection of the HIP resident prefill stores a BF16 image of its sums and the
// combine reads it (moe_core grouped_rows combine, ImageOperand), with a sticky NaN word sending NaN sums to the FP32 sum:
// the bits of the FP32 down rows for every sum. Off in every profile column (all cells empty, builtin 0): select it with
// STRIX_INK_COMBINE_IMAGE=1 (any profile). Runs only on the qualified HIP target (mini_combine_image_arch).
inline constexpr std::string_view kMiniCombineImage = "inkling2-mini-combine-down-image@1";
// Exact schedule trait of the HIP prepared attention (identity: the bits of the separate BF16 round passes): the stage's
// plain BF16 rounds fold into their producers, the K/V convolutions round their reads and stores and, at prefill
// heights, the output projection rounds each completed sum in its store with the separate pass's own function
// (core::RoundStore::separate). On in every profile column (same bits; each fold removes one elementwise launch, three
// per decode visit); STRIX_INK_PREPARED_ROUND_FOLD=0 keeps the separate rounds, through the one resolver the CLI, the
// gate and the server share.
inline constexpr std::string_view kMiniPreparedRoundFold = "inkling2-mini-prepared-round-fold@1";
// Exact lever: the CUDA prompt flash projects the relative bias itself (cuda_core::PreparedBf16Projection)
// instead of reading the [row][head][distance] image the prepare stage produces. Same FP32 FMA chain in feature order,
// same BF16 round per distance, same failure contract as the image route for every launch it admits (single prompt
// chunk of two or more rows, host positions, no null-order count). A launch it cannot admit keeps the image route; real
// errors stay visible. CUDA only (HIP ignores the value: set_attention_projected_bias is a no-op under __HIPCC__ and
// HIP selects its projected route in its own binding). The default in every tier after the RTX identity receipts
// (cuda_pf2-kit); an explicit 0 keeps the incumbent image route. Switch: STRIX_INK_ATTN_PROJECTED_BIAS=0/1.
inline constexpr std::string_view kMiniAttnProjectedBias = "inkling2-mini-attn-projected-bias@1";
// Served route lever: the server runs the command line's route (the command line's decode form, the whole prompt by
// the command line's chunks and tail rule, the first id from the final prefill row), so a served lane carries the bits
// of the same request on the command line at any cohort width (CLI == server). The build's behaviour (builtin 1, no
// profile column sets it) after the RTX receipts (cuda_pf2-kit q44: served prefill == CLI prefill bitwise; q45: server
// ids == CLI ids 8/8 at the held-back route's speed, slot bytes equal): the held-back served EXACT ids were a defect
// (q43: 1/8 equal to the command line). Every server runs it (mini_served_route_request). On HIP its per-slot working
// memory (the command line's chunk instead of the 128-row held-back chunk) never costs a session slot: the served chunk
// ladder keeps the held-back route at 128 rows wherever the command line's chunk would (mini_served_prefill_fallback_rows).
// HIP receipts: ink_fix2 t1 server ids == CLI 128/128; gfx1151 served EXACT prefill with the command line's chunk 8K
// 601 -> 2,030 tok/s, 32K 578 -> 1,870 (ink_pf_ab, ids 7/7 equal to the held-back route). An explicit 0 keeps the
// held-back route (the last prompt token decoded as the first decode row). The command line always runs this route and
// does not read the switch.
inline constexpr std::string_view kMiniServedCliRoute = "inkling2-mini-served-cli-route@1";
// Draft CUDA controller schedule. One plane requires explicit selection and a resident weight certificate.
inline constexpr std::string_view kMiniControllerPlanes = "inkling2-mini-controller-planes@1";
// Exact lever: CUDA greedy picks that return no score row run the shared EXACT screened head
// (cuda/core/head_screened.cuh over the BF16 unembed.weight, 8-bit plane built at load): the token and status of the full
// head by construction (rigorous bound, every possible argmax is rescored by the incumbent row body and picked by the
// incumbent rule). Steps that return or read scores (host logits, sampled lanes, verify rows, cohort programs) keep the
// full head; a plane that cannot be built, or (served) would cost a KV slot, keeps the full head. CUDA only: HIP keeps its
// own binding (screened by default, STRIX_SCREENED_HEAD=0 = full head; set_screened_head is a no-op under __HIPCC__,
// so HIP ignores the value). The default in every tier after the RTX identity receipts (cuda_pf2-kit); an explicit 0
// keeps the incumbent full head. Switch: STRIX_INK_SCREENED_HEAD=0/1.
inline constexpr std::string_view kMiniScreenedHead = "inkling2-mini-screened-head@1";
// Exact lever (opt-in): a HIP verify window of 2..kMiniMaxVerifyRows rows projects its score rows through the decoder's
// one pitched rows head (project_head_rows: the head read once, every row on its one-row body), attends its rows in one
// lanes launch set (each row at its own position with its one-row decode geometry), and records its convolution inputs
// (the shared session tape), so a partial commit rebuilds the histories by copies instead of replaying the kept rows.
// Off in every tier (builtin 0: per-row head launches, per-row attention launches, replayed partial commits); CUDA
// declines it. Select it with STRIX_INK_VERIFY_ROWS=1 (any profile), through the one resolver the CLI, the gate and the
// server share; a distinct identity until device identity (scores, picks and continuation after a partial commit
// bitwise the incumbent) makes it a default. Value 2 adds the lanes pick: greedy picks whose scores nobody reads (verify
// windows, served cohorts whose groups declare no score read) take the lanes form of the EXACT screened head (BF16).
inline constexpr std::string_view kMiniVerifyRows = "inkling2-mini-verify-rows@1";
// Exact lever, builtin auto: the default of every tier, and the legacy identity (omit_builtin_fingerprint: only an explicit
// off is fingerprinted; receipts in its source). Greedy speculation, exact by construction (a drafted row is committed
// only when it equals the target's own pick, so the ids are the ids of one-row decode). "auto" resolves the speculation
// mode of the command line and the server alike (an explicit --speculation wins): the command line's resident route
// loads the model's MTP block drafter beside the checkpoint (strix/spec/drafter_source.hpp; --dspark FILE|off wins) and
// buys windows through the shared block drafter; a HIP server drafts from each lane's context (the shared cohort
// drafter) through one-lane verify windows, while one lane is live (the model's max_draft_by_live). Either way the
// verify body is the verify rows lever at level >= 1. Speculation and a requested low-bit row never share a run
// (mini_speculation_policy). CUDA: the step program declines (no verifier), the server
// declines. Values: auto (builtin), off.
inline constexpr std::string_view kMiniSpeculation = "inkling2-mini-speculation@1";
// Image pre-processing recipe of the one vision adapter (src/inkling2/inkling2_vision.*), resolved here with the other
// rows by the resolver the CLI and the server share. "legacy" (builtin, image identity inkling2-vision-v1) or "axial@1"
// (the reference-checked axial recipe, image identity inkling2-vision-axial@1: checkerboard alpha, symmetric
// normalisation, cell-major patches, leading class row, axial RoPE; it can change the prompt length). Bit-changing and
// not qualified yet: no column selects it, an explicit STRIX_INKLING2_VISION_RECIPE=axial@1 runs under --profile fast
// or turbo stamped "unqualified", and every other profile refuses it until a ready column carries the value (the row's
// own identity evidence, Resolution::explicit_value_qualified). Only the image opener reads it (mini_vision_axial on
// mini_vision_media_tier); a text-only run never applies it (mini_defer_vision_recipe), and at its builtin the row
// stays out of the fingerprint and the receipt, so a text-only run resolves as before the row.
inline constexpr std::string_view kMiniVisionRecipe = "inkling2-vision-recipe";
// FAST lever (TURBO inherits): the CUDA decode attention of one row runs the shared key-split schedule of the prepared
// D128 flash (cuda_core::attention_decode_prepared_split_bf16, identity cuda-sm120-prepared-flash-decode-split-d128-v1:
// grid KV head x key chunk of the backend-neutral plan strix/attention_split_plan.hpp, FP32, chunks merged in ascending
// order) instead of the prefill flash with one row (one CTA per query head: 24 CTAs on 188 SMs). Bit-changing (FP32
// reduction order), deterministic and batch-invariant. Bound from the plan's crossover on (a row with two chunks or more,
// attn_split::crossover_position): shorter rows keep the flash, so a sequence switches programs once. CUDA step program
// (plain decode and the serial rows of the verifying route) and the route-tap gate route; HIP ignores the value.
// Receipts: RTX, the step program's nsys attribution (ink_rtx n1, code prompt): the flash takes 40.8 us x 48 visits =
// 1.94 ms of a 9.45 ms critical path per token; the binding's earlier RTX rows (ink_rtx_dec2 s2, 2,521-token prompt):
// 82.0 / 81.4 -> 104.8 / 103.8 tok/s. FAST band: the sealed promotion inkling2-mini-cuda-decode-split-fast (kMiniLadder).
// Switch: STRIX_INKLING_DECODE_SPLIT=0/1.
inline constexpr std::string_view kMiniDecodeSplit = "attn.decode.split@1";
inline constexpr std::array<profile::Lever, 20> kMiniLevers{{
    {kMiniMoeW4a4, "STRIX_INK_MOE_W4A4", "", {"", "r2", "", "iu4"}, "0", profile::Kind::bit_changing,
     {false, true, false, true}, {false, true, false, true}, "r2", "0",
     "FAST r2 (CUDA sm_120, prompt prefill) in the regimes of its sealed promotion band (kMiniLadder); elsewhere the tier "
     "below. RTX gate v2 prefill (route_q, 16 prose windows): replay KL 0.00022, free route flips x1.15 of the null, "
     "dNLL +0.0026 -> PASS; prefill x1.27 at 8,217 / x1.17 at 32,793 prompt tokens. Class 1 (nearest@1) failed the "
     "free-running gate (route flips x2.08). TURBO iu4 declared, gate v2 prefill (16 held-out prose windows, 1,008 "
     "rows, routes replayed): KL 0.0179, top-1 0.9296, dNLL +0.0035, free route-flip ratio 5.55",
     false, {}, true, {}, {{{"0", "v1"}, {"1", "v1"}, {"r2", "nvfp4-r2@1"}, {"iu4", "v1"}}}},
    {kMiniCombineImage, "STRIX_INK_COMBINE_IMAGE", "", {"", "", "", ""}, "0", profile::Kind::exact,
     {true, true, true, true}, {true, true, true, true}, "", "0",
     "BF16 down image + combine: output bits of the FP32 down rows (device A/B through the grouped down producer, NaN "
     "operand-position fixture); gfx1151 only",
     false, {}, true, {}, {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = kMiniPreparedRoundFold, .env = "STRIX_INK_PREPARED_ROUND_FOLD", .option = "",
     .value = {"1", "1", "1", "1"}, .builtin = "0",
     .kind = profile::Kind::exact, .ready = {true, true, true, true}, .runnable = {true, true, true, true},
     .target = "", .off = "0",
     .source = "tests/core/round_fold_hip.hip (every store: the separate round's bits), the isolated fold off/on "
               "identity ticket of the HIP prepared attention, and gfx1151 one-lane decode A/B (CLI, EXACT, code prompt, "
               "256 tokens, 5 alternated pairs with the wide decode projection group): greedy ids equal, on faster in "
               "every pair",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {kMiniExpertsNvfp4, "STRIX_MOE_EXPERTS_NVFP4", "", {"", "", "", "1"}, "0", profile::Kind::bit_changing,
     {}, {false, true, false, true}, "1", "0",
     "waits for gate v2 (decode and prefill, quality against BF16) and a served B=1 / C8 / C16 receipt",
     false, {}, true, {}, {{{"0", "v1"}, {"1", "v1"}}}},
    {kMiniControllerPlanes, "STRIX_INK_CONTROLLER_PLANES", "--controller-planes", {}, "3", profile::Kind::bit_changing,
     {}, {false, true, false, true}, "1", "3", "awaits CUDA device identity and model qualification",
     true, {}, true, {}, {{{"3", "v1"}, {"1", "v1"}}}},
    {kMiniAttnProjectedBias, "STRIX_INK_ATTN_PROJECTED_BIAS", "", {"1", "1", "1", ""}, "0", profile::Kind::exact,
     {true, true, true, true}, {true, true, true, true}, "1", "0",
     "RTX identity receipts (cuda_pf2-kit): q16 on the #1280 head (9/9 logits, 13/13 ids, CLI and served), q26 CLI and "
     "q27 served on origin/main (ids equal lever off vs on)"
     "; with the served CLI route default: q45 on exact-defaults 136c64e88b (served ids == CLI ids 8/8) plus q26 (CLI ids equal lever off vs on)",
     false, {}, true, {}, {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = kMiniServedCliRoute, .env = "STRIX_INK_SERVED_CLI_ROUTE", .option = "",
     .value = {"", "", "", ""}, .builtin = "1",
     .kind = profile::Kind::bit_changing, .ready = {false, false, false, false},
     .runnable = {true, true, true, true}, .target = "", .off = "0",
     .source = "RTX receipts (cuda_pf2-kit): q44 served prefill == CLI prefill bitwise (first id, scores, KV, histories, "
               "4 decode steps; pieces) and lanes == lone; q45 server ids == CLI ids 8/8, C1 / C8 / gap / slot bytes equal "
               "to the held-back route; HIP: ink_fix2 t1 server ids == CLI 128/128; gfx1151 served EXACT prefill, 1 slot, "
               "held-back -> this route (served receipts S1/S2): 1K 582 -> 1,590, 8K 580 -> 2,203, 32K 543 -> 1,942, 58K 515 -> "
               "1,661 tok/s, ids equal at the five lengths",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = kMiniScreenedHead, .env = "STRIX_INK_SCREENED_HEAD", .option = "",
     .value = {"1", "1", "1", ""}, .builtin = "0",
     .kind = profile::Kind::exact, .ready = {true, true, true, true},
     .runnable = {true, true, true, true}, .target = "1", .off = "0",
     .source = "RTX identity receipts (cuda_pf2-kit): q26 CLI and q27 served on origin/main (greedy ids equal full head "
               "vs screened head)"
               "; with the served CLI route default: q45 on exact-defaults 136c64e88b (served ids == CLI ids 8/8) plus q26 (CLI ids equal lever off vs on)",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = kMiniLowBitTurbo, .env = "STRIX_INK_LOWBIT_TURBO", .option = "",
     .value = {"", "", "", ""}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .ready = {}, .runnable = {false, false, false, true}, .target = "1", .off = "0",
     .source = "docs/engine/lowbit-calibration.md (calibrated HIP decode at widths 1, 8 and 16); no TURBO default: "
               "slower than FAST at B=1 with the screened BF16 head, within noise at C8 / C16",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = kMiniVerifyRows, .env = "STRIX_INK_VERIFY_ROWS", .option = "",
     .value = {"", "", "", ""}, .builtin = "0",
     .kind = profile::Kind::exact, .ready = {}, .runnable = {true, true, true, true}, .target = "1", .off = "0",
     .source = "awaits device identity on the landing head (verify score rows, picks and the continuation after a "
               "partial commit bitwise the per-row incumbent, BF16 and Q8_0 heads); HIP only",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = kMiniSpeculation, .env = "STRIX_INK_SPECULATION", .option = "",
     .value = {"", "", "", ""}, .builtin = "auto",
     .kind = profile::Kind::exact, .ready = {}, .runnable = {true, true, true, true},
     .target = "", .off = "off",
     .source = "ink_draft t1c/t2 (cluster1 gfx1151, BF16, greedy): ids with drafting == without, CLI 3/3 and served "
               "46/46; CLI 160 tokens code / prose / JSON 28.40 / 28.31 / 29.06 -> 29.46 / 32.77 / 42.64 tok/s, served "
               "B=1 23.43 / 23.28 / 23.69 -> 28.58 / 31.88 / 28.67; windows only while one lane is live "
               "(max_draft_by_live), the previous one-row route at two or more; CUDA declines (no verifier)",
     .omit_builtin_fingerprint = true, .identity = {{{"off", "v1"}, {"auto", "v2"}}}},
    {kMiniVisionRecipe, "STRIX_INKLING2_VISION_RECIPE", "", {}, "legacy", profile::Kind::bit_changing,
     {}, {false, true, false, true}, "axial@1", "legacy",
     "awaits the real-checkpoint reference gate (patches, hidden and projected rows) and CLI image identity on HIP "
     "and CUDA",
     false, {}, true, {}, {{{"legacy", "v1"}, {"axial@1", "v1"}}}},
    spec::kBlockDraftLever,
    weight::kAttentionHeadSP4Lever,
    weight::kAttentionHeadSP3Lever,
    weight::kAttentionHeadSP2Lever,
    weight::kLowBitFoldedScaleLever,
    weight::kLowBitRowsSelectLever,
    {.name = kMiniLowBitHead, .env = "STRIX_INK_LOWBIT_HEAD", .option = "",
     .value = {"", "sp4t-attn", "", ""}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .ready = {false, true, false, true}, .runnable = {false, true, false, true}, .target = "sp4t-attn", .off = "0",
     .source = "FAST (TURBO inherits) in the decode regimes of its kMiniLadder rows (one lane, 916..2141 resident positions; elsewhere the tier below), HIP gfx1151 only: SP4 fixed-table attention projections + head, decode-only "
               "(BF16 image prefills), governed pack beside the model (kMiniSp4AttnPackFile, pinned identity). Device "
               "gate v2 decode 2026-11-26, 39 held-out windows / 2457 rows, 8K / 32K / 64K: FAST PASS (KL 0.00207, "
               "top-1 0.981, dNLL -0.00014; 0 windows FAIL). CLI B=1 FAST with speculation, same binary, 6 prompts "
               "2026-11-27: 1.19x tok/s geometric mean (0.95x .. 1.37x; one code prompt slower: its SP4 text takes 2.71 "
               "tokens per pass against 4.40), plain decode 1.18x (code and prose); served 8 / 16 slots 1.05x / 1.04x "
               "(one sample). \"sp4t\" (head alone) stays explicit: its gate fails 1/39 FAST windows",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"sp4t", "sp4t-head-v1"}, {"sp4t-attn", "sp4t-attention-head-v1"},
                  {"sp4t-attn-gate", "sp4t-attention-gate-head-v1"}}}},
    {.name = kMiniDecodeSplit, .env = "STRIX_INKLING_DECODE_SPLIT", .option = "",
     .value = {"", "1", "", ""}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .ready = {false, true, false, true}, .runnable = {false, true, false, true}, .target = "1", .off = "0",
     .source = "FAST (TURBO inherits) in the decode regimes of its kMiniLadder row (sm_120, one lane, 734..8,473 "
               "resident positions: x1.12 .. x1.42; elsewhere the tier below; a drafting load keeps the tier below: "
               "block drafter over 5 prompts 0.72x .. 1.20x, geometric mean 0.967x, ink_rtx s4), CUDA only, from the plan crossover on (two key chunks or more). RTX nsys attribution of the step program "
               "(ink_rtx n1, code prompt, EXACT): the one-row prefill flash takes 40.8 us x 48 visits = 1.94 ms of a "
               "9.45 ms critical path per token. RTX PRO 6000 2026-11-28 (ink_rtx s1, one binary, env the only "
               "difference, no speculation): code 98.1 / 97.6 -> 113.6 / 114.7 tok/s (1.16x / 1.17x), prose 102.5 -> "
               "115.1 (1.12x); block drafter code 162.6 -> 161.2 (verify windows keep the lanes path), prose 97.5 -> "
               "110.1; EXACT ids unchanged. Gate v2 decode (FAST) 2026-11-28, 16 held-out prose windows of 2,048 ids, "
               "1008 rows: replay KL 0.00015 top-1 0.998 dNLL -0.00005, free-running KL 0.00232 top-1 0.981 dNLL "
               "+0.00468 -> PASS (the order null alone: KL 0.00018); the reference without the lever is byte-identical "
               "on re-run (16 / 16)",
     .omit_builtin_fingerprint = true,
     .identity = {{{"0", "v1"}, {"1", "cuda-sm120-prepared-flash-decode-split-d128-v1"}}}},
}};

// TURBO prefill timing of the iu4 cell on gfx1151 (one node, one binary for the CLI and strix-serve, prompt prefill time
// over the BF16 tile, medians). Band receipts (LadderRow::band_bound): they name no literal reference execution, they bind
// per run to that run's own FAST reference (profile::bind_band_receipts, in profile::resolve), so a row decides only on a
// run whose execution is known (Regime::execution, spelled by mini_ladder_execution for the command line, the gate and
// the server alike) inside the band; no FAST prefill lever runs on that device, so the reference is the builtin arm.
// Measured ends, CLI (prompts of 4,309 / 8,236 / 32,760 tokens) / served (the same texts, 4,307 / 8,234 / 32,758
// tokens): 4K x1.1211 / x1.1171, 8K x1.0915 / x1.0944, 32K x1.0689 / x1.0861. A band takes the lower speedup of its
// two ends, rounded down. Low band (receipts T6 / S7, iu4 alone against the TURBO default outside the band, i.e. the BF16
// tile; CLI ABBA, served off / on with the command line's route): 1,143 tokens CLI x1.234 / x1.233, 1,148 tokens served
// x1.239 / x1.238; its upper end is the 4K end above. The top band ends at a served 35,170-token prompt (36,864-position
// server, first request at the length, TURBO default 18.215 / 18.268 s vs iu4 16.774 / 16.810 s, x1.086; the 32K ends
// above stay inside the band and keep its speedup). Above it the served 59,258-token end measured x1.002 (CLI 59,253
// x1.080 / x1.086): no band there. Prompts below 1,143 or above 35,170 tokens are unmeasured and keep the tier below.
inline constexpr std::string_view kMiniIu4PrefillReceipt =
    "grouped-iu4a4-rot-v1 prefill timing, gfx1151, CLI + served, EXACT/TURBO interleaved, prompts of 4,307..32,760 tokens; "
    "served TURBO default vs iu4 at 35,170 tokens x1.086";
inline constexpr std::string_view kMiniIu4PrefillLowReceipt =
    "grouped-iu4a4-rot-v1 prefill timing, gfx1151, CLI ABBA + served off/on, TURBO default vs iu4, prompts of 1,143 / "
    "1,148 tokens with the 4,307 / 4,309-token ends";
// Gate of the iu4 TURBO rows; the dumps were not kept (gate re-score pending).
inline constexpr std::string_view kMiniIu4Gate =
    "Gate v2 prefill, 16 replayed prose windows, 1,008 scored rows; prompt lengths unspecified. "
    "Gate re-score pending: the dumps of these 16 windows were not kept, so the current gate cannot re-run this "
    "receipt; the iu4 prefill windows must be dumped again, including prompts of 1,143..4,306 tokens.";
inline constexpr std::string_view kMiniIu4GateLow =
    "Gate v2 prefill, 16 replayed prose windows, 1,008 scored rows; prompt lengths unspecified. "
    "Gate re-score pending: the dumps of these 16 windows were not kept, so the current gate cannot re-run this "
    "receipt; the iu4 prefill windows must be dumped again, including prompts of 1,143..4,306 tokens. The "
    "1,143..4,306-token band reuses this gate: no window of that length is known to be in it.";
// FAST decode timing of the SP4 attention + head arm (sp4t-attn) on gfx1151: serial CLI, one lane, 256 generated tokens,
// FAST with speculation, same binary, ABBA, the arm against the FAST builtin (BF16 attention + head). Regime context = the
// instance's resident positions (WeightLoadExtent: prompt + generated), the value the command line and the server resolve
// with (mini_decode_lowbit_head). Measured ends: 916 / 922 positions (prompts of 660 / 666 tokens: code 0.95x, two prose
// 1.20x / 1.13x, geometric mean 1.088x) and 2,135 / 2,141 (prompts of 1,879 / 1,885: 1.37x / 1.28x / 1.27x, 1.306x);
// plain decode (no speculation) 1.18x at both ends. The band takes the lower end, rounded down, with a 3 % noise margin
// (largest arm spread). Contexts outside 916..2141 positions and more than one lane (served 8 / 16 slots: one sample,
// 1.05x / 1.04x) are unmeasured and keep the tier below.
inline constexpr std::string_view kMiniSp4AttnDecodeReceipt =
    "sp4t-attention-head-v1 decode timing, gfx1151, CLI one lane, FAST + speculation ABBA vs FAST builtin, 256 tokens, "
    "prompts of 660 / 666 / 1,879 / 1,885 tokens (resident positions 916..2,141)";
inline constexpr std::string_view kMiniSp4AttnGate =
    "Gate v2 decode 2026-11-26, 39 held-out windows / 2,457 rows at 8K / 32K / 64K contexts: FAST PASS (KL 0.00207, "
    "top-1 0.981, dNLL -0.00014, 0 windows FAIL). The 916..2,141-position band reuses this gate: the arm's per-row "
    "weight error does not depend on the context; no window of that length was scored.";
// FAST decode band of the CUDA decode attention split (kMiniDecodeSplit) on sm_120 (RTX PRO 6000): the sealed promotion
// inkling2-mini-cuda-decode-split-fast (data/profile/promotion-receipts.json, tools/strix-gate/promote.py). Serial CLI,
// one lane, FAST, speculation off; regime context = the instance's resident positions (prompt + generated), the value
// the command line and the gate resolve with (mini_decode_split_in_regime), under the request-sized promotion key of
// the command line. Held-out gate v2 decode on 16 new prose windows of 2,048 ids (1,008 rows, plan frozen before any
// candidate capture): PASS, KL 0.00145, top-1 0.9851, dNLL -0.0018. ABBA on the gate binary, decode ms per 256
// tokens, split off / on: 734 positions x1.120, 8,473 positions x1.416. Shorter or longer contexts and more than one
// lane (served cohort passes keep the lanes path) are unmeasured and keep the tier below.
// FAST prefill band of the W4A4 expert class r2 (kMiniMoeW4a4 = r2, nvfp4-r2@1) on sm_120 (RTX PRO 6000): the sealed
// promotion inkling2-mini-cuda-w4a4-r2-prefill-fast. Serial CLI, one lane, prompt prefill of 8,217..32,793 tokens (one
// 8,192-row chunk and more), under the request-sized promotion key of the command line. Held-out gate v2 prefill on 16
// new prose windows of 8,217 ids (1,008 rows, plan frozen before any candidate capture): PASS, replay KL 0.00025, top-1
// 0.9940, dNLL +0.0015; free-running KL 0.0041, top-1 0.9732, dNLL -0.0035, route flips x1.08 of the null. ABBA on the
// gate binary, prefill ms, W4A4 0 / r2: 8,217 tokens x1.160, 32,793 tokens x1.152. Shorter prompts (chunks below
// 8,192 rows), longer ones, more lanes and the server keep the tier below.
inline constexpr std::array<profile::LadderRow, 6> kMiniLadder{{
    {.lever = kMiniLowBitHead, .value = "sp4t-attn", .tier = profile::Name::fast, .phase = profile::Phase::decode,
     .device = "gfx1151", .min_context = 916, .max_context = 2141, .min_lanes = 1, .max_lanes = 1,
     .speedup = 1.08, .noise = 0.03, .receipt = kMiniSp4AttnDecodeReceipt, .identity = "sp4t-attention-head-v1",
     .band_bound = true, .band_evidence = {{916, 922, 2135, 2141}, {}, kMiniSp4AttnGate}},
    {.lever = kMiniMoeW4a4, .value = "iu4", .tier = profile::Name::turbo, .phase = profile::Phase::prefill,
     .device = "gfx1151", .min_context = 1143, .max_context = 4306, .min_lanes = 1, .max_lanes = 1,
     .speedup = 1.117, .noise = 0.01, .receipt = kMiniIu4PrefillLowReceipt, .identity = "v1", .band_bound = true,
     .band_evidence = {{1143, 1148, 4307, 4309}, {}, kMiniIu4GateLow}},
    {.lever = kMiniMoeW4a4, .value = "iu4", .tier = profile::Name::turbo, .phase = profile::Phase::prefill,
     .device = "gfx1151", .min_context = 4307, .max_context = 8236, .min_lanes = 1, .max_lanes = 1,
     .speedup = 1.091, .noise = 0.01, .receipt = kMiniIu4PrefillReceipt, .identity = "v1", .band_bound = true,
     .band_evidence = {{4307, 4309, 8234, 8236}, {}, kMiniIu4Gate}},
    {.lever = kMiniMoeW4a4, .value = "iu4", .tier = profile::Name::turbo, .phase = profile::Phase::prefill,
     .device = "gfx1151", .min_context = 8237, .max_context = 35170, .min_lanes = 1, .max_lanes = 1,
     .speedup = 1.068, .noise = 0.01, .receipt = kMiniIu4PrefillReceipt, .identity = "v1", .band_bound = true,
     .band_evidence = {{8234, 8236, 35170, 35170}, {}, kMiniIu4Gate}},
    profile::promotion_band("inkling2-mini-cuda-w4a4-r2-prefill-fast"),
    profile::promotion_band("inkling2-mini-cuda-decode-split-fast"),
}};

// The lever table must stay bound here: an unbound row is never resolved, so its switch is silently ignored.
inline constexpr profile::Engine kMiniProfile{
    "inkling2-mini", "", kMiniLevers, false, "inkling2-mini-turbo-v1", {}, {}, kMiniLadder,
};

// The image recipe applies only to a request with image input. The text resolution (resolve_mini_profile, shared by
// the CLI and the server) holds an explicit setting of the row as `requested`, effective builtin, status off, so a
// text-only run starts, summarises, qualifies and fingerprints as with the row unset (nothing is validated there).
// The image opener re-admits it with mini_vision_media_tier when a request carries images.
inline constexpr std::string_view kMiniVisionRecipeDeferred = "image input only: applied when a request carries images";
inline void mini_defer_vision_recipe(profile::Resolution& tier) {
    for (auto& entry : tier.entries) {
        if (entry.lever == nullptr || entry.lever->name != kMiniVisionRecipe) continue;
        const bool explicit_setting =
            entry.status == profile::Status::explicit_env || entry.status == profile::Status::explicit_cli;
        if (!explicit_setting && entry.value == entry.lever->builtin) continue;
        entry.requested = entry.value;
        entry.value = std::string(entry.lever->builtin);
        entry.status = profile::Status::off;
        entry.reason = std::string(kMiniVisionRecipeDeferred);
    }
}
// The resolution an image request runs: `tier` with a deferred image recipe re-admitted as the explicit setting it was
// (the row's one switch is its environment variable); mini_vision_axial then admits or refuses it.
inline profile::Resolution mini_vision_media_tier(profile::Resolution tier) {
    for (auto& entry : tier.entries) {
        if (entry.lever == nullptr || entry.lever->name != kMiniVisionRecipe) continue;
        if (entry.status != profile::Status::off || entry.reason != kMiniVisionRecipeDeferred) continue;
        entry.value = entry.requested;
        entry.status = profile::Status::explicit_env;
        entry.reason.clear();
    }
    return tier;
}

// The image recipe of a resolved run: true selects axial@1. A value the row does not qualify is admitted only under
// --profile fast or turbo; anything but legacy / axial@1 is refused. The one reader of the row (the image opener, on
// mini_vision_media_tier).
inline bool mini_vision_axial(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniVisionRecipe);
    if (entry == nullptr || entry->value == "legacy") return false;
    if (entry->value != "axial@1")
        throw std::invalid_argument("STRIX_INKLING2_VISION_RECIPE must be legacy or axial@1");
    if (!profile::Resolution::explicit_value_qualified(*entry) && tier.profile != profile::Name::fast &&
        tier.profile != profile::Name::turbo)
        throw std::invalid_argument("image recipe axial@1 is an unqualified bit-changing image identity: not admitted "
                                    "under --profile " + std::string(tier.word()) + " (admitted: fast, turbo)");
    return true;
}

}  // namespace strix::inkling2
