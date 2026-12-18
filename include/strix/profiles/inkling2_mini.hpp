#pragma once

#include "strix/lowprec/q6p32.hpp"
#include "strix/lowprec/tensor_projection.hpp"
#include "strix/attn/hip_decode_wmma.hpp"
#include "strix/engine_profile.hpp"
#include "strix/lowprec/iu4_route.hpp"
#include "strix/env_flags.hpp"
#include "strix/model_data/inkling2_mini.hpp"
#include "strix/moe/expert_gemm_override.hpp"
#include "strix/profile/tensor_w6.hpp"
#include "strix/profile/drafter.hpp"
#include "strix/profile/switch_set.hpp"
#include "strix/serve/serve_switches.hpp"
#include "strix/profile/tensor_weights.hpp"
#include "strix/session/kv_form_matrix.hpp"
#include "strix/serve/resident_head_policy.hpp"
#include "strix/serve/resident_kv.hpp"
#include "strix/serve/resident_kv_format.hpp"
#include "strix/serve/resident_kv_regime.hpp"
#include "strix/spec/block_draft_policy.hpp"
#include "strix/weight/levers.hpp"
#include "strix/weight/lowbit_folded_scale_profile.hpp"
#include "strix/weight/lowbit_rows_select_profile.hpp"
#include "strix/weight/w6_post_scale_profile.hpp"
#include "strix/weight/sp4_split_k_profile.hpp"
#include "strix/serve/sp4_batch_profile.hpp"
#include "strix/lowprec/hip_grouped_fp16.hpp"
#include "strix/weight/registry.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::inkling2 {

[[nodiscard]] inline kv::Form mini_kv_form(const session::kv_precision::Resolution& resolution) {
    using enum session::kv_precision::Precision;
    switch (resolution.precision) {
        case fp8: return kv::Form::e4m3_e8m0_g32;
        case int8: return kv::Form::int8_token;
        case int4: return kv::Form::int4_g16;
        case nvfp4: return serve::resident_nvfp4_form(resolution);
        default: return kv::Form::bf16;
    }
}

[[nodiscard]] inline session::kv_precision::Resolution resolve_mini_kv(
    profile::Name tier, const session::kv_precision::Request& request, std::string_view backend, bool pages = false) {
    namespace forms = session::kv_forms;
    namespace kvp = session::kv_precision;
    if (backend.empty()) return kvp::resolve(tier, request, {"inkling2-cpu", kvp::Precision::bf16});
    const auto device = backend == "cuda" ? forms::Backend::cuda : forms::Backend::hip;
    // A writer variant word (--kv nvfp4-recip / nvfp4-mae-v1 / fp8-e4m3) resolves through the shared variant table.
    auto result = request.variant.empty()
        ? forms::resolve(forms::Engine::inkling, device, tier, request, pages)
        : forms::resolve_variant(forms::Engine::inkling, device, tier, request.variant, pages);
    if (device == forms::Backend::cuda && !pages) {
        constexpr auto qualified = model_data::inkling2_mini::kv::cuda_fp8_turbo_default;
        if (result.precision == kvp::Precision::fp8 && tier != profile::Name::turbo)
            throw kvp::RequestError("--kv fp8 requires the turbo profile or STRIX_INK_KV_PAGED=1");
        if (tier == profile::Name::turbo && !request.given() && request.variant.empty()) {
            if (qualified)
                return kvp::resolve(tier, request, forms::caps(forms::row(forms::Engine::inkling, device)));
            result.note = "FP8 default pending gate v2 and timing; use --kv fp8 for qualification";
        }
    }
    if (result.precision == kvp::Precision::int4) result.form = kv::name(mini_kv_form(result));
    serve::resolve_resident_kv_layout(result, pages, device == forms::Backend::cuda);
    return result;
}

// The process K/V writer of a bound resolution (kv::process_writer, read by the CUDA cache plans). The command line and
// the server call it after bind_kv with the same resolution.
inline kv::Writer bind_mini_kv_writer(const session::kv_precision::Resolution& resolution) {
    const auto writer = serve::resident_kv_writer(resolution);
    if (!kv::bind_process_writer(writer))
        throw std::logic_error("Inkling: a second K/V configuration with another writer in one process");
    return writer;
}

inline void require_mini_kv_host_tail(unsigned rows, std::string_view backend) {
    if (rows != 0U && backend != "cuda")
        throw std::invalid_argument("Inkling --kv-host-tail requires CUDA mapped host memory");
}

[[nodiscard]] inline bool mini_kv_paged(std::string_view backend, profile::Name tier, unsigned host_tail_rows,
                                        const session::kv_precision::Request& request = {}, bool plan_default = false) {
    if (backend.empty()) return false;
    namespace forms = session::kv_forms;
    namespace kvp = session::kv_precision;
    const auto& row = forms::row(forms::Engine::inkling, backend == "cuda" ? forms::Backend::cuda : forms::Backend::hip);
    // Explicit HIP formats that require pages select them. Automatic compact
    // KV binds its layout after resident memory admission.
    const kvp::Precision read = request.native ? row.native : request.value.value_or(forms::tier_default(row, tier));
    const bool hip_pages = backend == "hip" && read != row.native && (row.paged_only & kvp::bit(read)) != 0U;
    const bool paged = envcfg::flag("STRIX_INK_KV_PAGED", hip_pages || (plan_default && host_tail_rows == 0U));
    if (paged && host_tail_rows != 0U)
        throw std::invalid_argument("STRIX_INK_KV_PAGED=1 is exclusive with --kv-host-tail");
    return paged;
}

[[nodiscard]] inline std::optional<serve::ResidentKvMode> mini_kv_capacity_candidate(
    std::string_view backend, profile::Name tier, const session::kv_precision::Request& request) {
    namespace forms = session::kv_forms;
    const auto device = backend == "hip" ? forms::Backend::hip : forms::Backend::cuda;
    const bool pages = envcfg::flag("STRIX_INK_KV_PAGED", true);
    auto candidate = forms::capacity_candidate(forms::Engine::inkling, device, tier, request, pages);
    if (!candidate) return std::nullopt;
    if (candidate->precision == session::kv_precision::Precision::int4)
        candidate->form = kv::name(mini_kv_form(*candidate));
    return serve::ResidentKvMode{std::move(*candidate), pages};
}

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
// The TURBO mix (data): attention projections and head in q4_g64 from the calibrated pack. Its decision row
// (kMiniLowBitDecisions) keeps the last receipt: slower than FAST at B=1 (served, 16 slots, context 16384, ABBA: 20.08 /
// 20.10 against 23.10 / 23.70 tok/s) and within FAST's own spread at C8 / C16, so no switch loads it.
inline constexpr std::string_view kMiniLowBitPackFile = "inkling2-mini-q4.lowbit-pack";
// Head in Strix pack SP4 (fixed table) from an explicit calibrated pack (STRIX_LOWBIT_PACK, strix-lowbit-calib-pack
// --storage unembed.weight=sp4 --table fixed): the decode-only head arm (BF16 image kept for prefill, verify and the
// widths outside the band). FAST selects the attention projections and head pack in its measured regime.
// TURBO can also select the gate pack for the measured serial plain-decode workload.
inline constexpr std::string_view kMiniLowBitHead = "inkling2-mini-lowbit-head@1";
// The SP4 attention + head pack the FAST column was gated and timed with (strix-lowbit-calib-pack, technique both,
// damp 0.1, 97 matrices: q/k/v/o x 24 + head), read beside the model unless STRIX_LOWBIT_PACK names another one.
inline constexpr std::string_view kMiniSp4AttnPackFile = model_data::inkling2_mini::weights::sp4_decode::file;
inline constexpr weight::Digest256 kMiniSp4AttnPackIdentity =
    weight::digest_from_hex(model_data::inkling2_mini::weights::sp4_decode::identity);
inline constexpr std::string_view kMiniSp4GatePackFile = model_data::inkling2_mini::weights::sp4_gate_decode::file;
inline constexpr weight::Digest256 kMiniSp4GatePackIdentity =
    weight::digest_from_hex(model_data::inkling2_mini::weights::sp4_gate_decode::identity);
static_assert(kMiniSp4GatePackIdentity.bytes != weight::Digest256{}.bytes &&
              kMiniSp4GatePackIdentity.bytes != kMiniSp4AttnPackIdentity.bytes);
inline constexpr std::string_view kMiniCudaSp4 = "inkling2-mini-cuda-sp4@1";
inline constexpr std::string_view kMiniCudaSp4Identity = model_data::inkling2_mini::weights::sp4_decode::cuda_arithmetic;
// A sealed CUDA gate v2 and timing band goes here after qualification. The HIP receipt prices other arithmetic.
inline constexpr std::array<profile::LadderRow, 0> kMiniCudaSp4Bands{};
// Device-product and physical-row bands with both a final Gate v2 pass and a
// served AB+BA gain for the resident BF16 GEMM identity.
inline constexpr std::array<profile::DecodeWidthBand, 0> kMiniCudaDenseBands{};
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
// weight/formats/microscaled_encode.hpp, one outer scale per expert) and every expert consumer
// reads them as NVFP4 (4.5 instead of 8.25 bits per weight). The checkpoint's NVFP4 layers keep their bytes.
// The optimal21 pack and the legacy value 1 (mse@2) each require their own Gate v2 and speed receipts.
inline constexpr std::string_view kMiniExpertsNvfp4 = "moe.experts.mxfp8-nvfp4@1";
inline constexpr std::string_view kMiniCodaWidthTrial = "optimal21-width";
inline constexpr profile::DecodeWidthBand kMiniCodaWidthBand{kMiniCodaWidthTrial, "gfx1151", 1U, 1U, false};
inline constexpr std::string_view kMiniExpertsAffine4 = "moe.experts.affine4-g16@1";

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
// incumbent rule). Greedy verify fits the same screen. Host logits and announced verify score reads use the full head.
// A plane that cannot be built or would cost a KV slot keeps the full head. CUDA only: HIP keeps its
// own binding (screened by default, STRIX_SCREENED_HEAD=0 = full head; set_screened_head is a no-op under __HIPCC__,
// so HIP ignores the value). The default in every tier after the RTX identity receipts (cuda_pf2-kit); an explicit 0
// keeps the incumbent full head. Switch: STRIX_INK_SCREENED_HEAD=0/1.
inline constexpr std::string_view kMiniScreenedHead = "inkling2-mini-screened-head@1";
// Exact lever (opt-in): a HIP verify window of 2..kMiniMaxVerifyRows rows projects its score rows through the decoder's
// one pitched rows head (project_head_rows: the head read once, every row on its one-row body), attends its rows in one
// lanes launch set (each row at its own position with its one-row decode geometry), and records its convolution inputs
// (the shared session tape), so a partial commit rebuilds the histories by copies instead of replaying the kept rows.
// Builtin 0 (per-row head launches, per-row attention launches, replayed partial commits); a speculating run takes level
// 1 regardless (mini_speculation_verify_rows). CUDA declines it. Value 2 adds the lanes pick: greedy picks whose scores
// nobody reads (verify windows, served cohorts whose groups declare no score read) take the lanes form of the EXACT
// screened head (BF16). Level 2 is the EXACT default since the gfx1151 identity + timing receipt in the row;
// STRIX_INK_VERIFY_ROWS=0 / 1 restores the incumbent, through the one resolver the CLI, the gate and the server share.
// HIP FAST / TURBO also select level 2 through kMiniHipProfile. CUDA keeps builtin 0: its sealed promotion keys
// spell inkling2-mini-verify-rows@1=0{v1}, and its decoder declines this HIP-only lever.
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
inline constexpr std::string_view kMiniExpertsSp3 = "moe.experts.sp3@1";
inline constexpr std::string_view kMiniPromptFp8 = "inkling2-mini-prompt-fp8@1";
inline constexpr std::string_view kMiniPromptBatch = "inkling2-mini-prompt-batch@1";
// Packed decode and verify tail cap from the model's logical visit schedule.
inline constexpr std::string_view kMiniRoutePrune = "inkling2-mini-route-prune@1";
// HIP fused router/top-k with the K-split projection (moe_core::RouteProjection::cta_per_expert): another FP32 summation
// order of the router logits, so expert picks may change. Explicit FAST/TURBO opt-in until its gate v2 receipt.
// Scope: the grouped fused router of decode / verify visits (rows <= kSparseDecodeRows, tight BF16 router, gfx1151);
// a visit that does not admit the fused router (prompt chunks, STRIX_HIP_MOE_ROUTE_PLAN=0 with the separate
// projection) keeps the wave-per-expert logits, so the identity names the decode router only.
inline constexpr std::string_view kMiniRouteKsplit = "moe.route.ksplit-cta@1";
inline constexpr std::string_view kMiniIntegerPrefillDense = "integer.prefill.dense@1";
inline constexpr std::string_view kMiniIntegerPrefillMoe = "integer.prefill.moe@1";
inline constexpr std::string_view kMiniIntegerDecodeDense = "integer.decode.dense@1";
inline constexpr std::string_view kMiniIntegerDecodeMoe = "integer.decode.moe@1";
constexpr profile::Lever mini_integer_measurement_lever(std::string_view name, std::string_view env) {
    return {.name = name, .env = env, .option = "", .value = {}, .builtin = "0",
            .kind = profile::Kind::bit_changing, .runnable = {false, true, false, true}, .target = "", .off = "0",
            .source = "explicit FAST/TURBO measurement; waits for per-phase timing and gate v2 receipts",
            .omit_builtin_fingerprint = true,
            .identity = {{{"0", "v1"}, {"w8a8", "signed-w8a8-g32-v1"},
                          {"w4a8", "signed-w4a8-g32-v1"}, {"w4a4", "signed-w4a4-g32-v1"}}},
            .omit_builtin_ladder = true};
}
// Bit-changing TURBO lever: the prompt-side attention projections of multi-row HIP prefill chunks on the rotated A4W4
// class (core/iu4a4_projections.hpp, dense-iu4a4-rot-v1; one quantise pass + one GEMM per call over a rotated image of
// the call's BF16 weights built at load). Value = the projections it covers: "all", or letters of q (query), r
// (relative), g (output gate), k (key + key taps), v (value + value taps), o (output, gate fused into the quantiser).
// STRIX_INK_DENSE_A4W4 selects an explicit FAST/TURBO measurement; no band has a sealed promotion.
inline constexpr std::string_view kMiniDenseA4w4 = "inkling2-mini-dense-a4w4@1";
// Projections of the A4W4 dense lever, one bit each (letters q r g k v o); taps ride with their key / value projection.
inline constexpr unsigned kMiniDenseQuery = 1U, kMiniDenseRelative = 2U, kMiniDenseGate = 4U, kMiniDenseKey = 8U,
                          kMiniDenseValue = 16U, kMiniDenseOutput = 32U, kMiniDenseAll = 63U;
inline constexpr std::string_view kMiniWideGroupedMoe = "inkling2-mini-wide-grouped-moe@1";
inline constexpr std::string_view kMiniBlockScaledMoeDecode = "inkling2-mini-block-scaled-moe-decode@1";
inline constexpr std::string_view kMiniWideBf16Head = "inkling2-mini-wide-bf16-head@1";
inline constexpr std::string_view kMiniTensorHead = "inkling2-mini-tensor-head@2";
inline constexpr std::string_view kMiniTensorAttention = "inkling2-mini-tensor-attention@1";
inline constexpr std::string_view kMiniTensorAttentionSchedule = "inkling2-mini-tensor-attention-schedule@2";
inline constexpr std::string_view kMiniTensorDraft = "inkling2-mini-tensor-draft@1";
inline constexpr std::string_view kMiniTensorW8A8 = "inkling2-mini-tensor-w8a8@1";
inline constexpr std::string_view kMiniW6Head = "inkling2-mini-w6-head@1";
inline constexpr std::string_view kMiniW6Attention = "inkling2-mini-w6-attention@1";
inline constexpr std::string_view kMiniW6Draft = "inkling2-mini-w6-draft@1";
inline constexpr std::string_view kMiniW6TiledAttention = "inkling2-mini-w6-tiled-attention@1";
inline constexpr std::string_view kMiniW6DraftSplitK4 = "inkling2-mini-w6-draft-split-k4@1";
inline constexpr std::string_view kMiniW6DraftHead = "inkling2-mini-w6-draft-head@1";
inline constexpr std::string_view kMiniW6RegisterB = "inkling2-mini-w6-register-b@1";

// Each promoted band carries its own Gate v2 and complete-workload receipt.
inline constexpr std::array<profile::LadderRow, 0> kMiniTensorFormatBands{};
inline constexpr std::string_view kMiniTensorDraftIdentity = "tensor-draft-int8-row@1";
inline constexpr std::string_view kMiniExpertsCodaIdentity = "nvfp4-coda-optimal21@1";
// Grouped BF16 expert decode (kMiniWideGroupedMoe = 1) on gfx1151: a resident image fixed at load (grouped program and
// the memory-admitted pretile image, serve::resolve_hip_grouped_moe / resolve_hip_pretile). Quality: gate v2 FAST PASS
// 2,268 rows (WIDE=1) and WM 4,572 rows / 36 windows, 0 failing (KL 0.0001 / 0.0015, top-1 0.997 / 0.988).
// Speed (Strix Halo node, one binary, AB+BA, served coda pack): pretile C1 +13..17 % (ids == W2), pretile wide
// C8 / C32 / C64 +24 / +21 / +20 % (PWX, ids == W2 every cell). The row states the lowest arm (1.13x) with 3 % noise.
// Without the pretile image (declined by memory) C1 is unmeasured against packed R1; the load line prints the decline.
inline constexpr std::string_view kMiniGroupedMoeStartupReceipt =
    "HIP gfx1151 grouped BF16 expert decode + sparse pretile (+ wide), served C1/C8/C32/C64 AB+BA "
    "(B2 / PWX): C1 +13..17 %, C8/C32/C64 +24/+21/+20 %, ids == W2; gate v2 FAST PASS 2,268 + 4,572 rows";
// TURBO cell of the block-scaled MoE decode image (kMiniBlockScaledMoeDecode = 1, grouped-nvfp4-mxfp8-expert-decode),
// a CUDA startup-scope row (main decision 2026-12-03 "CUDA block-scaled MoE decode -> TURBO default"); the row states
// the lowest arm (C64, 1.116x) with 3 % noise. HIP never matches it (the TURBO cell stays FAST's there).
inline constexpr std::string_view kMiniBlockScaledTurboReceipt =
    "PROVISIONAL (gate v2 TURBO pending). Served timing RTX PRO 6000 sm_120, spec ON, 256 tokens, --slots=C, TURBO zero "
    "flags vs TURBO + STRIX_INK_MOE_BLOCK_SCALED_DECODE=1, order T SB | SB T (2026-12-04 18:58): C1 92.0 -> 118.2 "
    "(+28.4 %), C8 279.1 -> 338.9 (+21.4 %), C32 511.8 -> 591.0 (+15.5 %), C64 661.9 -> 738.6 (+11.6 %) tok/s; every "
    "block-scaled run above every incumbent run; ids stable per arm across both orders.";
// Decode / verify attention WMMA window mode (row-invariant BQ16, attn.hip.decode-wmma-bq16-window@1) against the lane
// flash (STRIX_HIP_DECODE_WMMA=0): FAST wide preset, --kv native (BF16 paged), spec on, same binary, C1 (2 requests) and
// C8 (8 requests) x 320 tokens, three pairs in the orders ZW, ZW, WZ (2026-12-05). C8 decode time per request (mean):
// 18.20 / 18.28 / 18.44 s -> 15.53 / 17.15 / 15.35 s (median x1.18; the largest deviation of one run from its arm median
// is 0.11, the noise below); C8 aggregate 118.9 / 116.4 / 99.6 -> 123.2 / 109.1 / 123.0 tok/s (prefill arrival varies
// between runs); C1 39.5 / 39.4 / 39.5 -> 40.2 / 39.9 / 40.3 tok/s (every window run above every lane-flash run). Token
// ids identical per arm across orders. TURBO keeps the legacy BQ32 window ("1", turbo-wide preset member), faster there.
inline constexpr std::string_view kMiniHipDecodeWmmaWindowReceipt =
    "HIP gfx1151 FAST wide --kv native C8 x320, 3 pairs ZW/ZW/WZ: decode time median 18.28 -> 15.53 s (x1.18, max run "
    "deviation 0.11), C1 39.5 -> 40.3 tok/s; gate v2 FAST PASS replay + free (36 windows, 4,572 rows, 0 failed)";
inline constexpr std::array<profile::LadderRow, 5> kMiniStartupLadder{{
    {.lever = kMiniBlockScaledMoeDecode, .value = "1", .tier = profile::Name::turbo, .device = "",
     .speedup = 1.116, .noise = 0.03, .receipt = kMiniBlockScaledTurboReceipt,
     .identity = lowprec::kBlockScaledDecodeIdentity, .startup_backends = "cuda"},
    {.lever = kMiniWideGroupedMoe, .value = "1", .device = "gfx1151",
     .speedup = 1.13, .noise = 0.03, .receipt = kMiniGroupedMoeStartupReceipt,
     .identity = lowprec::kHipGroupedBf16DecodeIdentity, .startup_backends = "hip"},
    {.lever = kMiniTensorDraft, .value = "1", .device = "",
     .speedup = 1.105, .noise = 0.03,
     .receipt = "DFlash2 INT8 draft, Inkling RTX C32 AB+BA, greedy target IDs equal; HIP format enabled per policy",
     .identity = kMiniTensorDraftIdentity, .startup_backends = "cuda,hip"},
    {.lever = kMiniExpertsNvfp4, .value = "optimal21", .device = "gfx1151",
     .speedup = 1.073, .noise = 0.03,
     .receipt = "HIP gfx1151 C1 AB+BA; gate v2 passes both length bands, content-class sample counts provisional",
     .identity = kMiniExpertsCodaIdentity, .startup_backends = "hip"},
    {.lever = attn::HipDecodeWmma::identity, .value = "window", .device = "gfx1151",
     .speedup = 1.18, .noise = 0.11, .receipt = kMiniHipDecodeWmmaWindowReceipt,
     .identity = attn::HipDecodeWmma::window_identity, .startup_backends = "hip"},
}};

inline constexpr std::array<profile::Lever, 50> kMiniLevers{{
    {kMiniMoeW4a4, "STRIX_INK_MOE_W4A4", "", {"", "r2", "", ""}, "0", profile::Kind::bit_changing,
     {false, true, false, true}, {false, true, false, true}, "r2", "0",
     "FAST r2 (CUDA sm_120, prompt prefill) in the regimes of its sealed promotion band (kMiniLadder); elsewhere the tier "
     "below. RTX gate v2 prefill (route_q, 16 prose windows): replay KL 0.00022, free route flips x1.15 of the null, "
     "dNLL +0.0026 -> PASS; prefill x1.27 at 8,217 / x1.17 at 32,793 prompt tokens. Class 1 (nearest@1) failed the "
     "free-running gate (route flips x2.08). TURBO iu4 declared, gate v2 prefill (16 held-out prose windows, 1,008 "
     "rows, routes replayed): KL 0.0179, top-1 0.9296, dNLL +0.0035, free route-flip ratio 5.55. TURBO takes the FAST "
     "cell since 2026-12-01: iu4 fails the TURBO gate v2 bar on held-out decode (ink_gate2, window chat32-c dNLL +0.144)",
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
    {.name = kMiniExpertsNvfp4, .env = "STRIX_MOE_EXPERTS_NVFP4", .option = "",
     .value = {"", "optimal21", "", ""}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .ready = {false, true, false, false}, .runnable = {false, true, false, true}, .target = "optimal21", .off = "0",
     .source = "Startup receipt for the HIP gfx1151 NVFP4 coda image; optimal21-width is an explicit width trial",
     .omit_builtin_fingerprint = true,
     .identity = {{{"0", "v1"}, {"1", "v1"}, {"optimal21", kMiniExpertsCodaIdentity},
                   {kMiniCodaWidthTrial, "nvfp4-coda-width-v1"}}}},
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
     .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = kMiniScreenedHead, .env = "STRIX_INK_SCREENED_HEAD", .option = "",
     .value = {"1", "1", "1", ""}, .builtin = "0",
     .kind = profile::Kind::exact, .ready = {true, true, true, true},
     .runnable = {true, true, true, true}, .target = "1", .off = "0",
     .source = "RTX identity receipts (cuda_pf2-kit): q26 CLI and q27 served on origin/main (greedy ids equal full head "
               "vs screened head)"
               "; with the served CLI route default: q45 on exact-defaults 136c64e88b (served ids == CLI ids 8/8) plus q26 (CLI ids equal lever off vs on)",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "v1"}}}},
    {.name = kMiniVerifyRows, .env = "STRIX_INK_VERIFY_ROWS", .option = "",
     .value = {"2", "", "", ""}, .builtin = "0",
     .kind = profile::Kind::exact, .ready = {true, false, false, false}, .runnable = {true, true, true, true},
     .target = "2", .off = "0",
     .source = "gfx1151 EXACT CLI identity + timing (ink_hip t2/t3, 2026-11-29, integ build 99e3f969): greedy ids of "
               "levels 0 / 1 / 2 / 2 + DFlash 2 equal to --speculation off on prose 128 + 128, code chat 47 + 128 and "
               "prose 8,192 + 64 (15 arms); decode tok/s level 0 -> 2: prose 42.4 -> 44.4, code 32.4 -> 34.2, 8K "
               "49.0 -> 49.2 (fewer multi-row windows); the lanes pick reads the 474 MiB screen plane once per window "
               "instead of the 0.93 GB BF16 head per row group (4.1 ms each); HIP only (CUDA declines)",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "v1"}, {"2", "v1"}}}},
    {.name = kMiniSpeculation, .env = "STRIX_INK_SPECULATION", .option = "",
     .value = {"", "", "", ""}, .builtin = "auto",
     .kind = profile::Kind::exact, .ready = {}, .runnable = {true, true, true, true},
     .target = "", .off = "off",
     .source = "ink_draft t1c/t2 (cluster1 gfx1151, BF16, greedy): ids with drafting == without, CLI 3/3 and served "
               "46/46; CLI 160 tokens code / prose / JSON 28.40 / 28.31 / 29.06 -> 29.46 / 32.77 / 42.64 tok/s, served "
               "B=1 23.43 / 23.28 / 23.69 -> 28.58 / 31.88 / 28.67 (historical lone-lane route); "
               "mixed verify uses the model's by-live budget, with measured depth via STRIX_SERVE_MIXED_ROW_COST=1",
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
    weight::kCudaW6PostScaleLever,
    {.name = kMiniLowBitHead, .env = "STRIX_INK_LOWBIT_HEAD", .option = "",
     .value = {"", "sp4t-attn", "", "sp4t-attn-gate"}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .ready = {false, true, false, true}, .runnable = {false, true, false, true}, .target = "sp4t-attn", .off = "0",
     .source = "TURBO = \"sp4t-attn-gate\" (SP4 output gate on top of sp4t-attn) in the serial decode band of "
               "kMiniSp4GateDecodeBand (gfx1151, 2,286..8,230 resident positions, one lane; TURBO gate v2 PASS, "
               "plain decode x1.079..1.094); everywhere else the TURBO cell is the FAST cell. FAST refines sp4t-attn "
               "to sp4t-attn-gate in kMiniSp4GateFastBand (gfx1151, 4,097..8,230 resident positions, one lane; gate v2 "
               "FAST class rule: prompt <= 16K class PASS, final; profile::LadderRow::refines). "
               "Tier rule (FAST must pass gate v2; main decision 2026-12-05): FAST = \"sp4t-attn\" (SP4 attention "
               "projections + head; gate v2 FAST PASS with the v2 head rescore, 0 windows FAIL, kMiniSp4AttnGate), TURBO "
               "inherits it; explicit \"sp4t\" (head alone, kMiniSp4HeadGate) stays available. In the decode regimes of "
               "its kMiniLadder row (175..32,832 resident positions, one lane; the served CLI route resolves its one-lane "
               "compact leg for every slot count, elsewhere the tier below), HIP gfx1151 only, from the governed pack "
               "beside the model. Every decode and verify width reads the one SP4 image (fixed K order), prefill the "
               "BF16 image. "
               "History of sp4t-attn: SP4 fixed-table attention projections + head, decode-only "
               "(BF16 image prefills), governed pack beside the model (kMiniSp4AttnPackFile, pinned identity). Device "
               "gate v2 decode 2026-11-26, 39 held-out windows / 2457 rows, 8K / 32K / 64K: FAST PASS (KL 0.00207, "
               "top-1 0.981, dNLL -0.00014; 0 windows FAIL). CLI B=1 FAST with speculation, same binary, 6 prompts "
               "2026-11-27: 1.19x tok/s geometric mean (0.95x .. 1.37x; one code prompt slower: its SP4 text takes 2.71 "
               "tokens per pass against 4.40), plain decode 1.18x (code and prose); served 8 / 16 slots 1.05x / 1.04x "
               "(one sample). \"sp4t\" (head alone) v1 failed 1/39 FAST windows; v2 passes (kMiniSp4HeadGate). v2 (2026-12-01): "
               "the score rows of every SP4 head arm take the exact BF16 rows of their top 256 scores from the resident "
               "BF16 head (core::hip_screened_head::ResidentRescore, STRIX_HEAD_RESCORE=0 = v1 scores); greedy picks "
               "already ran the EXACT screened BF16 head. See kMiniSp4AttnGate",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"sp4t", "sp4t-head-v2"}, {"sp4t-attn", "sp4t-attention-head-v2"},
                  {"sp4t-attn-gate", "sp4t-attention-gate-head-v2"},
                  // Explicit repair arms (weight::AttentionScope, same governed pack): query/key BF16; global layers BF16.
                  {"sp4t-attn-vo", "sp4t-attention-value-head-v2"}, {"sp4t-attn-local", "sp4t-attention-local-head-v2"}}}},
    attn::kHipDecodeWmmaLever,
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
    {.name = kMiniPromptFp8, .env = "STRIX_INK_PREFILL_FP8", .option = "", .value = {}, .builtin = "0",
     .kind = profile::Kind::bit_changing, .ready = {}, .runnable = {false, true, false, true}, .target = "1", .off = "0",
     .source = "SM120 multi-row prompt: attn selects row-scaled FP8 QKVR/out; 1 retains the Q/K/V/out plus grouped MXFP8 W8A8 arm. "
               "Automatic selection requires prefill gate v2 and a workload receipt.",
     .omit_builtin_fingerprint = true,
     .identity = {{{"0", "v1"}, {"1", "v1"}, {"attn", "qkvr-wo-row-e4m3@1"}}}, .omit_builtin_ladder = true},
    {.name = kMiniPromptBatch, .env = "STRIX_INK_PREFILL_BATCH", .option = "", .value = {}, .builtin = "0",
     .kind = profile::Kind::bit_changing, .ready = {}, .runnable = {false, true, false, true}, .target = "1", .off = "0",
     .source = "Shared row-budget packing of waiting prompt pieces. Automatic selection needs gate v2 and burst timing.",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "prompt-batch-sliced@2"}}},
     .omit_builtin_ladder = true},
    {.name = kMiniRoutePrune, .env = "STRIX_INK_ROUTE_PRUNE", .option = "",
     .value = {}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .ready = {}, .runnable = {false, false, false, true}, .target = "1", .off = "0",
     .source = "pending a dedicated Gate v2 decode receipt and FAST-vs-TURBO timing in the packed decode/verify regime",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "v1"}}}, .omit_builtin_ladder = true},
    {.name = kMiniRouteKsplit, .env = "STRIX_HIP_MOE_ROUTE_KSPLIT", .option = "",
     .value = {"", "", "", "1"}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .ready = {}, .runnable = {false, false, false, true}, .target = "1", .off = "0",
     .source = "HIP K-split router projection (gfx1151). Gate v2 w2 band (19 windows, 1197 rows, route replay + "
               "free-running): TURBO PASS strict and null-floor; FAST FAIL (replay window es32-d-2048 dNLL +0.0269 > "
               "+0.0183; pooled replay KL 0.0030 top-1 0.980 dNLL +0.0008, flip ratio 0.09), so TURBO only. Router "
               "trace FAST C1 p55: fused router + selection + plan 8.9 -> 8.6 us per call",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "v1"}}}, .omit_builtin_ladder = true},
    {.name = kMiniCudaSp4, .env = "STRIX_INK_CUDA_SP4", .option = "",
     .value = {"", "mma1", "", ""}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .ready = {false, !kMiniCudaSp4Bands.empty(), false, !kMiniCudaSp4Bands.empty()},
     .runnable = {false, true, false, true}, .target = "mma1", .off = "0",
     .source = "awaits a sealed CUDA gate v2 and decode timing band for the SP4 attention and head image",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"mma1", kMiniCudaSp4Identity}}},
     .omit_builtin_ladder = true},
    {.name = kMiniWideGroupedMoe, .env = "STRIX_INK_WIDE_GROUPED_MOE", .option = "", .value = {"", "1", "", ""},
     .builtin = "0", .kind = profile::Kind::bit_changing, .ready = {false, true, false, false},
     .runnable = {false, true, false, true}, .target = "1", .off = "0",
     .source = "Grouped BF16 expert tiles. FAST default (HIP only, serve::resolve_hip_grouped_moe): gate v2 WM "
               "grouped-bf16-expert-decode-v2 FAST PASS strict, replay+free, 36 windows 0 failing (tk34); sparse "
               "pretile image ids == grouped (B2 rows) admitted by memory at load; CUDA and non-RDNA3 decline to "
               "packed R1 unless set explicitly (all selects CUDA SM120 decode and verify from one row); "
               "wmma requests histogram scheduling on gfx1151 (explicit only)",
     .omit_builtin_fingerprint = true,
     .identity = {{{"0", "v1"}, {"1", lowprec::kHipGroupedBf16DecodeIdentity},
                   {"wmma", lowprec::kHipGroupedBf16DecodeIdentity},
                   {lowprec::kCudaFixedGroupedBf16Value, lowprec::kCudaFixedGroupedBf16DecodeIdentity}}}, .omit_builtin_ladder = true},
    lowprec::kHipGroupedFp16Lever,
    lowprec::kHipPrefillMoeWideLever,
    mini_integer_measurement_lever(kMiniIntegerPrefillDense, "STRIX_INK_INTEGER_PREFILL_DENSE"),
    mini_integer_measurement_lever(kMiniIntegerPrefillMoe, "STRIX_INK_INTEGER_PREFILL_MOE"),
    mini_integer_measurement_lever(kMiniIntegerDecodeDense, "STRIX_INK_INTEGER_DECODE_DENSE"),
    mini_integer_measurement_lever(kMiniIntegerDecodeMoe, "STRIX_INK_INTEGER_DECODE_MOE"),
    {.name = kMiniDenseA4w4, .env = "STRIX_INK_DENSE_A4W4", .option = "", .value = {}, .builtin = "0",
     .kind = profile::Kind::bit_changing, .runnable = {false, true, false, true}, .target = "", .off = "0",
     .source = "explicit HIP prefill measurement; awaits versioned quality and timing evidence",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"all", "v1"}}},
     .omit_builtin_ladder = true},
    profile::tensor_head_lever(kMiniTensorHead, "STRIX_INK_TENSOR_HEAD", serve::kResidentInt8HeadIdentity,
                               serve::kResidentFixedInt8HeadIdentity, kMiniTensorFormatBands),
    profile::tensor_weight_lever(kMiniWideBf16Head, "STRIX_RESIDENT_CUDA_HEAD_MMA3", serve::kResidentWideBf16HeadIdentity,
                                kMiniTensorFormatBands),
    profile::tensor_weight_lever(kMiniTensorAttention, "STRIX_INK_TENSOR_ATTENTION", lowprec::kTensorCudaW8AttentionIdentity,
                                kMiniTensorFormatBands),
    profile::tensor_weight_lever(kMiniTensorAttentionSchedule, "STRIX_ROW_WEIGHT_ATTENTION",
                                lowprec::kTensorAttentionIdentity, kMiniTensorFormatBands),
    {.name = kMiniTensorDraft, .env = "STRIX_INK_TENSOR_DRAFT", .option = "",
     .value = {"", "1", "", ""}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .ready = {false, true, false, false}, .runnable = {false, true, false, true}, .target = "1", .off = "0",
     .source = "Startup receipt for resident DFlash2 INT8 draft weights",
     .omit_builtin_fingerprint = true,
     .identity = {{{"0", "v1"}, {"1", kMiniTensorDraftIdentity}}}, .omit_builtin_ladder = true},
    profile::tensor_w8a8_lever(kMiniTensorW8A8, "STRIX_INK_TENSOR_W8A8", lowprec::kTensorW8A8Identity,
                                kMiniTensorFormatBands),
    profile::tensor_w6_lever(kMiniW6Head, "STRIX_INK_W6_HEAD", kMiniTensorFormatBands,
                             "tensor-q6p32-head-screened@1"),
    profile::tensor_w6_lever(kMiniW6Attention, "STRIX_INK_W6_ATTENTION", kMiniTensorFormatBands),
    profile::tensor_weight_lever(kMiniW6Draft, "STRIX_INK_W6_DRAFT",
                                profile::kTensorW6Identity, kMiniTensorFormatBands),
    profile::tensor_weight_lever(kMiniW6TiledAttention, "STRIX_INK_W6_TILED_ATTENTION",
                                lowprec::kW6TiledAttentionIdentity, kMiniTensorFormatBands),
    profile::tensor_weight_lever(kMiniW6DraftSplitK4, "STRIX_INK_W6_DRAFT_SPLIT_K4",
                                lowprec::kW6DraftSplitK4Identity, kMiniTensorFormatBands),
    profile::tensor_weight_lever(kMiniW6DraftHead, "STRIX_INK_W6_DRAFT_HEAD",
                                lowprec::w6::kSelectorIdentity, kMiniTensorFormatBands),
    profile::tensor_w6_lever(kMiniW6RegisterB, "STRIX_INK_W6_REGISTER_B", kMiniTensorFormatBands,
                             lowprec::w6::kRegisterBIdentity),
    {.name = kMiniExpertsAffine4, .env = "STRIX_MOE_EXPERTS_C1", .option = "",
     .value = {}, .builtin = "0", .kind = profile::Kind::bit_changing, .ready = {},
     .runnable = {false, true, false, true}, .target = "", .off = "0",
     .source = "HIP affine group-16 expert banks; requires Gate v2 and served performance receipts",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "v1"}}}, .omit_builtin_ladder = true},
    {.name = kMiniBlockScaledMoeDecode, .env = "STRIX_INK_MOE_BLOCK_SCALED_DECODE", .option = "",
     .value = {"", "", "", "1"}, .builtin = "0", .kind = profile::Kind::bit_changing, .ready = {},
     .runnable = {false, true, false, true}, .target = "1", .off = "0",
     .source = "SM120 grouped NVFP4 and MXFP8 decode and verify. TURBO column provisional (main decision 2026-12-03, "
               "kMiniBlockScaledTurboReceipt): CUDA SM120 binds it and, with it, the shared expert GEMM table's TURBO "
               "tier selects the grouped NVFP4 W4A4 small-M / mid body (grouped-nvfp4-w4a4-f32-v1) for decode and verify; "
               "HIP declines with a receipt, =0 turns it off; FAST stays an explicit opt-in; no speed or quality claim "
               "for the NVFP4 expert body at TURBO: provisional pending the RTX TURBO quality + speed receipt",
     .provisional = {false, false, false, true}, .omit_builtin_fingerprint = true,
     .identity = {{{"0", "v1"}, {"1", lowprec::kBlockScaledDecodeIdentity}}}, .omit_builtin_ladder = true},
    weight::kSp4SplitKLever,
}};

// STRIX_SERVE_PRESET=wide (FAST or TURBO profile, default OFF): the wide served configuration as one switch set (shared
// profile::switch_set; an explicit member value wins). Members: paged K/V (STRIX_INK_KV_PAGED=1; with pages and no --kv
// the K/V request is --kv nvfp4-recip, the reciprocal-scale paged16 writer kv-nvfp4-g16-paged16-mae-v2, where the
// backend qualifies it; paged BF16 on CUDA until ticket i30-e3_kvgate qualifies paged quantised K/V), INT8 head,
// W8 attention, INT8 drafter, and the serve switches that the tree defines (wide mixed graphs;
// strix/serve/serve_switches.hpp, which also exports the bound serve switches to the process environment). The fixed
// served depth (STRIX_SERVE_FIXED_DEPTH) is opt-in: it lost C8 throughput in the wide configuration. CUDA members below: tensor-core MoE at every width.
// Absent members are listed in the receipt so a ticket sets them explicitly.
inline constexpr std::array<profile::switch_set::Member, 5> kMiniServePresetMembers{{
    {"STRIX_INK_KV_PAGED", "1"},
    {"STRIX_INK_TENSOR_HEAD", "1"},
    {"STRIX_INK_TENSOR_ATTENTION", "1"},
    {"STRIX_INK_TENSOR_DRAFT", "1"},
    {"STRIX_SERVE_WIDE_MIXED_GRAPHS", "1"},
}};
inline constexpr profile::switch_set::Set kMiniServePreset{"STRIX_SERVE_PRESET", "wide", "serve-preset",
                                                           kMiniServePresetMembers};
inline constexpr std::string_view kMiniServePresetKv = "nvfp4-recip";
// TURBO members of the same set (bound only under --profile turbo). HIP: W6 register-B K64 decode projection on the
// tiled W6 attention images it requires. CUDA (the CUDA TURBO decode program, one switch: --profile turbo +
// STRIX_SERVE_PRESET=wide): every live request drafts the fixed depth 7 up to 512 verify rows (64 requests) with no
// cost gate or floor guard inside that band (STRIX_SERVE_FIXED_DEPTH=512, serve/fixed_kv_cohort.hpp), the decode
// row split packs the verify rows of one request into one tile so each K/V tile is read once per request, KV head
// and shard instead of once per row (STRIX_CUDA_DECODE_LANE_ROWS8=1, serve/resident_attention_layout.hpp), and the wide
// rows (M > 16) of the per-row E4M3 attention projections and the per-row INT8 head run the row-band W8A8 tensor-core
// body with per-row quantised activations (STRIX_INK_TENSOR_W8A8=band, cuda/core/lowprec/row_weight_mma.cuh). With
// the wide set above (paged K/V on the row-split decode path, INT8 head, E4M3 attention, INT8 drafter, wide mixed
// graphs) and the CUDA set below (block-scaled NVFP4 / MXFP8 experts with quantised activations), this is the whole
// decode program; while lanes decode, waiting prompts prefill in groups that take the executor's group passes and
// up to 64 members (STRIX_SERVE_DECODING_GROUP_ROWS=8192, the reference token budget, capped by the group capacity;
// serve/cohort_decode.cpp; scheduling only: each member keeps its solo route class). Each member keeps its own tier
// column, identity and receipt. Members a backend skips stay unbound.
inline constexpr std::array<profile::switch_set::Member, 6> kMiniServePresetTurboMembers{{
    {"STRIX_INK_W6_TILED_ATTENTION", "1", "hip"},  // register-B runs on the tiled W6 attention images
    {"STRIX_INK_W6_REGISTER_B", "1", "hip"},       // HIP gfx1151 body only (profile/tensor_w6.hpp)
    {"STRIX_INK_TENSOR_W8A8", "band", "cuda"},     // row-band W8A8 tensor-core body for M > 16 (sm_120)
    {"STRIX_SERVE_FIXED_DEPTH", "512", "cuda"},    // fixed depth 7 for every live request up to 512 verify rows
    {"STRIX_CUDA_DECODE_LANE_ROWS8", "1", "cuda"}, // row split packs a request's verify rows: K/V read once per request
    {"STRIX_SERVE_DECODING_GROUP_ROWS", "8192", "cuda"}, // prompt groups beside decode take the group passes
}};
inline constexpr profile::switch_set::Set kMiniServePresetTurbo{"STRIX_SERVE_PRESET", "wide", "serve-preset-turbo",
                                                                kMiniServePresetTurboMembers};

// The round pipeline of the CUDA TURBO wide program: the TURBO default there (switch_set::Set::tier_default; bound
// only under --profile turbo + STRIX_SERVE_PRESET=wide on CUDA, so FAST, EXACT and HIP never bind it). RTX PRO ABBA,
// Inkling CUDA TURBO wide (with the 8192-row decoding groups above): C64 +3.9 %, C1 and C8 tie.
// STRIX_SERVE_TURBO_WIDE_PIPELINE=0 restores the wide schedule without it; each member's own =0 turns that member off.
inline constexpr std::array<profile::switch_set::Member, 4> kMiniServeTurboPipelineMembers{{
    {"STRIX_SERVE_ROUND_CHAIN", "1", "cuda"},              // successor draft inside the settled verify program
    {"STRIX_SPEC_LAGGED_COMMIT", "1", "cuda"},             // reply read after the next round is enqueued
    {"STRIX_SERVE_PREPARED_GQA_WINDOW_APPEND", "1", "cuda"}, // verify window K/V stored by the fused prologue
    {"STRIX_SERVE_PREPARED_GQA_PROLOGUE_PDL", "1", "cuda"},  // programmatic edge into the prologue
}};
inline constexpr profile::switch_set::Set kMiniServeTurboPipeline{
    .env = "STRIX_SERVE_TURBO_WIDE_PIPELINE", .value = "1",
    .name = "serve-turbo-wide-pipeline", .members = kMiniServeTurboPipelineMembers, .tier_default = true};
// TURBO members bound only on the HIP backend: the block drafter's split-KV window attention (shared drafter lever,
// strix/profile/drafter.hpp; it refuses on any other drafter, so the CUDA preset never binds it).
inline constexpr std::array<profile::switch_set::Member, 1> kMiniServePresetTurboHipMembers{{
    {profile::drafter::kSplitKvWindowEnv, "1", "hip"},
}};
inline constexpr profile::switch_set::Set kMiniServePresetTurboHip{"STRIX_SERVE_PRESET", "wide",
                                                                   "serve-preset-turbo-hip",
                                                                   kMiniServePresetTurboHipMembers};
// CUDA members of the same set (FAST and TURBO, backend cuda only): tensor-core MoE at every served width. The
// block-scaled NVFP4/MXFP8 decode and verify image (STRIX_INK_MOE_BLOCK_SCALED_DECODE, sm_120; its FAST default
// waits for gate v2) and the small-M / mid expert bodies. FAST wide binds the split body, and TURBO wide
// binds the shared table's per-launch policy. HIP keeps its own MoE.
inline constexpr std::array<profile::switch_set::Member, 2> kMiniServePresetCudaMembers{{
    {"STRIX_INK_MOE_BLOCK_SCALED_DECODE", "1", "cuda"},
    {"STRIX_MOE_EXPERT_GEMM", "w4a4", "cuda"},
}};
inline constexpr profile::switch_set::Set kMiniServePresetCuda{"STRIX_SERVE_PRESET", "wide", "serve-preset-cuda",
                                                               kMiniServePresetCudaMembers};
inline constexpr std::array<profile::switch_set::Member, 2> kMiniServePresetCudaTurboMembers{{
    kMiniServePresetCudaMembers[0],
    {"STRIX_MOE_EXPERT_GEMM", "table", "cuda"},
}};
inline constexpr profile::switch_set::Set kMiniServePresetCudaTurbo{"STRIX_SERVE_PRESET", "wide", "serve-preset-cuda",
                                                                    kMiniServePresetCudaTurboMembers};

// A member is present when it is a lever of this profile, the K/V paging switch (read by mini_kv_paged), the decode
// query-packing lever (read from the tier lookup by serve::resolve_resident_cuda_decode_attention), or a serve switch
// the tree defines (serve::kServeSwitches).
[[nodiscard]] inline bool mini_serve_preset_member_present(std::string_view env) {
    if (env == "STRIX_INK_KV_PAGED" || env == "STRIX_CUDA_DECODE_LANE_ROWS8" ||
        env == profile::drafter::kSplitKvWindowEnv || serve::serve_switch_defined(env))
        return true;
    for (const auto& lever : kMiniLevers)
        if (lever.env == env) return true;
    return false;
}

// The wide sub-binder of the one STRIX_SERVE_PRESET dispatcher (bind_mini_serve_preset,
// src/inkling2/inkling2_mini_serve_preset.hpp; the command line and the server call only the dispatcher, which sends
// 'wide' here and 'turbo-wide' to the serve_preset table): STRIX_SERVE_PRESET=wide binds the
// set's members into `env` (explicit members win; one receipt line). Refused outside FAST / TURBO (EXACT stays exact).
// Returns whether the set is on; the caller passes it as the paging default of mini_kv_paged (an explicit
// STRIX_INK_KV_PAGED still wins there) and then calls mini_serve_preset_kv with the resolved paging.
[[nodiscard]] inline bool bind_mini_wide_preset(profile::Name requested_tier, std::string_view backend,
                                                profile::Lookup& env, std::ostream* receipt = nullptr) {
    const profile::Lookup given = env;  // before the set binds: members set here are explicit, not defaults
    const bool on = profile::switch_set::requested(env, kMiniServePreset);
    if (on && requested_tier != profile::Name::fast && requested_tier != profile::Name::turbo)
        throw std::invalid_argument("STRIX_SERVE_PRESET=wide requires --profile fast (or turbo)");
    const char* raw_preset = profile::environment(given, kMiniServePreset.env);
    const bool preset_unset = raw_preset == nullptr || *raw_preset == '\0';
    const bool turbo_pipeline = requested_tier == profile::Name::turbo && backend == "cuda" && (on || preset_unset);
    env = profile::switch_set::bind(std::move(env), kMiniServePreset, mini_serve_preset_member_present, receipt,
                                    backend);
    if (on && requested_tier == profile::Name::turbo)
        env = profile::switch_set::bind(std::move(env), kMiniServePresetTurbo, mini_serve_preset_member_present,
                                        receipt, backend);
    if (turbo_pipeline)
        env = profile::switch_set::bind(std::move(env), kMiniServeTurboPipeline, mini_serve_preset_member_present,
                                        receipt, backend);
    if (on && requested_tier == profile::Name::turbo && backend == "hip")
        env = profile::switch_set::bind(std::move(env), kMiniServePresetTurboHip, mini_serve_preset_member_present,
                                        receipt, backend);
    if (on && backend == "cuda")
        env = profile::switch_set::bind(std::move(env), requested_tier == profile::Name::turbo ?
                                            kMiniServePresetCudaTurbo : kMiniServePresetCuda,
                                        mini_serve_preset_member_present, receipt, backend);
    // Serve-core members are read from the process environment: export the bound ones (an explicit value stays).
    if (on || turbo_pipeline)
        (void)serve::export_serve_switches([&env](const char* key) { return profile::environment(env, key); },
                                           [&given](const char* key) { return profile::environment(given, key) != nullptr; });
    return on;
}

// The set's K/V default follows the resolved paging: an unset --kv becomes nvfp4-recip on CUDA (plain nvfp4 on HIP
// under TURBO, which has no reciprocal writer) only when K/V is paged (with STRIX_INK_KV_PAGED=0 the backend default
// stays). The word is admitted by the same backend qualification the resident decoder applies at startup
// (serve::resident_kv_backend_decline, strix/serve/resident_kv.hpp): a form that backend still declines (CUDA paged
// quantised K/V, ticket i30-e3_kvgate, unless its probe switch is on) is replaced by the qualified paged BF16 K/V, so
// the preset always starts. An explicit --kv always wins (and meets the decline as requested).
// On HIP the word also needs the gate v2 verdict of the shared K/V matrix for the tier (kv_forms::gate_admits): HIP
// NVFP4 K/V passes TURBO only (FAST fails 12 of 36 held-out windows), so under FAST the set names no word and the
// shared resolver decides (native BF16, which the decode WMMA route reads; the FAST-gated INT8 candidate only under
// resident memory pressure). Before this, FAST wide ran the TURBO-only NVFP4 K/V and left the WMMA route off.
inline constexpr std::string_view kMiniServePresetQualifiedKv = "bf16";
[[nodiscard]] inline std::string_view mini_serve_preset_kv_word(std::string_view backend, profile::Name tier) {
    namespace forms = session::kv_forms;
    const bool cuda = backend == "cuda";
    const std::string_view word = cuda ? kMiniServePresetKv : std::string_view("nvfp4");
    // Both backends take the word only under the gate v2 verdict of their own NVFP4 cell for the tier (FP8 / NVFP4 K/V
    // is a TURBO default, never a silent FAST one). The CUDA cell has no verdict yet, so CUDA keeps the qualified BF16
    // word in every tier even when the startup probe admits paged quantised K/V.
    if (!forms::gate_admits(forms::row(forms::Engine::inkling, cuda ? forms::Backend::cuda : forms::Backend::hip).cell(
                                session::kv_precision::Precision::nvfp4).gate, tier))
        return cuda ? kMiniServePresetQualifiedKv : std::string_view{};
    session::kv_precision::Request candidate;
    session::kv_precision::set(candidate, word, "STRIX_SERVE_PRESET");
    const auto form = mini_kv_form(resolve_mini_kv(tier, candidate, backend, true));
    const bool probe = cuda && serve::cuda_paged_quantized_kv_probe();
    return serve::resident_kv_backend_decline(form, true, cuda, probe) == serve::ResidentKvDecline::none
               ? word : kMiniServePresetQualifiedKv;
}

inline void mini_serve_preset_kv(bool on, bool paged, std::string_view backend, profile::Name tier,
                                 session::kv_precision::Request& kv_request) {
    if (!on || !paged || kv_request.given()) return;
    if (const auto word = mini_serve_preset_kv_word(backend, tier); !word.empty())
        session::kv_precision::set(kv_request, word, "STRIX_SERVE_PRESET");
}

// Paging + K/V request of the command line and the server in one call: the set pages K/V by default, then its K/V
// default follows the resolved paging.
[[nodiscard]] inline bool mini_preset_kv_paged(bool preset, std::string_view backend, profile::Name tier,
                                               unsigned host_tail_rows, session::kv_precision::Request& kv_request,
                                               bool plan_default) {
    const bool paged = mini_kv_paged(backend, tier, host_tail_rows, kv_request, plan_default || preset);
    mini_serve_preset_kv(preset, paged, backend, tier, kv_request);
    return paged;
}

// The iu4 cell left the TURBO column on 2026-12-01 (ink_gate2): held-out gate v2 decode on gfx1151 (36 windows of real
// prose / code / chat, 2,268 rows, plan frozen before capture) under the TURBO bar (KL 0.12, top-1 0.85, dNLL 0.06,
// flips 3.0x) fails TURBO-with-iu4 on window chat32-c (free-running dNLL +0.144, limit +0.100; the same window with
// the gate pack +0.142), while the TURBO column without iu4 passes (FAST + narrow experts: replay KL 0.0047, top-1
// 0.980, dNLL +0.0007, 0 windows failed). Its earlier prefill gate (16 prose windows, free route flips 5.55x) is above
// the TURBO flip bar too. STRIX_INK_MOE_W4A4=iu4 stays an explicit, unqualified choice.
// FAST decode timing of the SP4 attention + head arm (sp4t-attn) on gfx1151: serial CLI, one lane, 256 generated tokens,
// FAST with speculation, same binary, ABBA, the arm against the FAST builtin (BF16 attention + head). Regime context = the
// instance's resident positions (WeightLoadExtent: prompt + generated), the value the command line and the server resolve
// with (mini_decode_lowbit_head). First receipt (2026-11-27, 256 tokens): 916 / 922 positions (prompts of 660 / 666
// tokens: code 0.95x, two prose 1.20x / 1.13x, geometric mean 1.088x) and 2,135 / 2,141 (prompts of 1,879 / 1,885:
// 1.37x / 1.28x / 1.27x, 1.306x); plain decode (no speculation) 1.18x at both ends. Extension (ink_hip t4/t5,
// 2026-11-29, integ build 99e3f969, 128 / 64 tokens, speculation ABBA, plain AB): 175 positions (code chat 47 + 128):
// 1.20x / plain 1.18x; 256 (prose 128 + 128): 1.04x / 1.18x; 8,320 (prose 8,192 + 128): 1.157x / 1.167x; 32,832
// (that prose four times + 64): 1.084x / 1.144x. The row states the lowest arm (1.04x) with a 3 % noise margin (largest
// arm spread). Fewer than 175 or more than 32,832 positions keep the tier below. The server binds the row on its
// one-lane compact leg at every slot count (served 8 / 16 slots: one sample, 1.05x / 1.04x): an SP4T head beside BF16
// is a fixed decode image, every decode and verify width reads it (resident_compact_weight_pass), prefill reads BF16.
inline constexpr std::string_view kMiniSp4AttnDecodeReceipt =
    "sp4t-attention-head-v1 decode timing, gfx1151, CLI one lane, FAST + speculation ABBA vs FAST builtin, 256 tokens, "
    "prompts of 660 / 666 / 1,879 / 1,885 tokens (resident positions 916..2,141); extension ink_hip t4/t5 (175 / 256 / "
    "8,320 / 32,832 positions, speculation ABBA + plain AB, lowest arm 1.04x). v2 head rescore: greedy decode unchanged "
    "(not called); sampled decode 256 tokens AB/BA vs STRIX_HEAD_RESCORE=0: 2,030-token prompt -0.4 %, 7,974-token "
    "prompt -0.04 %";
inline constexpr std::string_view kMiniSp4AttnGate =
    "Gate v2 decode 2026-11-26, 39 held-out windows / 2,457 rows at 8K / 32K / 64K contexts: FAST PASS (KL 0.00207, "
    "top-1 0.981, dNLL -0.00014, 0 windows FAIL). The band's positions below 8K reuse this gate: the arm's per-row "
    "weight error does not depend on the context; no window of that length was scored. v2 (head rescore k 256) "
    "2026-12-01, gate v2 decode on the 36 held-out windows / 2,268 rows at 2K / 8K that failed v1 on 3 windows "
    "(dNLL noise at KL 0.0036): FAST PASS replay KL 0.00190, top-1 0.981, dNLL -0.00114, 0 windows FAIL; "
    "free-running KL 0.00489, 0 windows FAIL.";
inline constexpr profile::LadderRow kMiniSp4GateDecodeBand{
    .lever = kMiniLowBitHead, .value = "sp4t-attn-gate", .tier = profile::Name::turbo, .phase = profile::Phase::decode,
    .device = "gfx1151", .min_context = 2286, .max_context = 8230, .min_lanes = 1, .max_lanes = 1,
    .speedup = 1.079, .noise = 0.03,
    .receipt = "2026-12-01 gfx1151 serial greedy, speculation off, 256 tokens, ABC/CBA. "
               "2,030 / 7,974 prompt tokens. SP4 attention+head 36.31 / 35.18 tok/s; "
               "SP4 attention+gate+head 39.73 / 37.97 tok/s.",
    .identity = "sp4t-attention-gate-head-v2", .band_bound = true,
    .band_evidence = {{2286, 8230}, {2048, 8192},
        "2026-12-01 Gate v2 TURBO PASS, FG and FGN replay and free-running, 36 held-out windows / 2,268 rows "
        "partitioned by 2K / 8K prompt band. FG replay KL 0.00362, top-1 0.9815, dNLL +0.00570. "
        "Greedy already uses the BF16 screened head; v2 rescoring of materialized scores awaits the FAST rerun."},
};
// History: FAST decode band of the SP4 head alone (STRIX_INK_LOWBIT_HEAD=sp4t, sp4t-head-v2, main decision 2026-12-03
// 22:51). That ladder row is gone (FAST = sp4t-attn); the gate and receipt text stay as the evidence record and no
// ladder row references kMiniSp4HeadDecodeReceipt.
inline constexpr std::string_view kMiniSp4HeadGate =
    "Gate v2 decode 2026-12-03 (36 held-out windows w8+w2, pack 008a79f5 calibrated, head rescore k 256, "
    "policy weights.head.sp4t@1): FAST PASS strict and null-floor, replay KL 0.00135, top-1 0.9913, dNLL +0.00069; "
    "free-running KL 0.00146, top-1 0.9902, dNLL +0.00048; route flips cand/null 0.03; 4/4 classes PASS; 0/72 windows FAIL.";
inline constexpr std::string_view kMiniSp4HeadDecodeReceipt =
    "PROVISIONAL timing (decision row): the head arm of the measured sp4t-attention-head band (kMiniSp4AttnDecodeReceipt, "
    "lowest arm 1.04x). Head-only served timing (S4 set, AB+BA, weight_routing instance): C1 49.1 tok/s "
    "vs sp4t-attn live-width 50.7 (-3.2 %), C8/C32/C64 -0.8/-3.3/-3.8 %. Head-only vs BF16 head not yet measured: a FAST "
    "zero-flag vs STRIX_INK_LOWBIT_HEAD=0 A/B; without a gain the row goes.";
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
inline constexpr auto kMiniLadderWithoutSerialGate = [] {
    constexpr std::array<profile::LadderRow, 3> rows{{
    {.lever = kMiniLowBitHead, .value = "sp4t-attn", .tier = profile::Name::fast, .phase = profile::Phase::decode,
     .device = "gfx1151", .min_context = 175, .max_context = 32832, .min_lanes = 1, .max_lanes = 1,
     .speedup = 1.04, .noise = 0.03, .receipt = kMiniSp4AttnDecodeReceipt, .identity = "sp4t-attention-head-v2",
     .band_bound = true, .band_evidence = {{175, 256, 8320, 32832}, {}, kMiniSp4AttnGate}},
    profile::promotion_band("inkling2-mini-cuda-w4a4-r2-prefill-fast"),
    profile::promotion_band("inkling2-mini-cuda-decode-split-fast"),
    }};
    std::array<profile::LadderRow, rows.size() + kMiniCudaSp4Bands.size() +
                                   kMiniTensorFormatBands.size() + kMiniStartupLadder.size()> ladder{};
    const auto first = std::ranges::copy(rows, ladder.begin()).out;
    const auto next = std::ranges::copy(kMiniCudaSp4Bands, first).out;
    const auto tensor = std::ranges::copy(kMiniTensorFormatBands, next).out;
    std::ranges::copy(kMiniStartupLadder, tensor);
    return ladder;
}();
// FAST band refinement of the same gate arm (profile::LadderRow::refines): in the 8K gate class the FAST cell
// sp4t-attn is refined to sp4t-attn-gate. Gate v2 FAST class rule (re-reduction of the FG spools with the current
// gate_v2.py, 2026-12-09): prompt <= 16K class, 1,134 rows (final), PASS on replay and free-running. The 2K class
// (free-running dNLL +0.0120) is UNRESOLVED, so 2,286..4,096 stays TURBO-only until more null arms settle it. Timing:
// the 7,974-prompt arm of the band receipt, measured exactly over sp4t-attn (8,230 positions; the lower edge 4,097
// has no timing of its own, so it is EDGE-TIMING PENDING and keeps its nominal band).
inline constexpr profile::LadderRow kMiniSp4GateFastBand{
    .lever = kMiniLowBitHead, .value = "sp4t-attn-gate", .tier = profile::Name::fast, .phase = profile::Phase::decode,
    .device = "gfx1151", .min_context = 4097, .max_context = 8230, .min_lanes = 1, .max_lanes = 1,
    .speedup = 1.079, .noise = 0.03,
    .receipt = "2026-12-01 gfx1151 serial greedy, speculation off, 256 tokens, ABC/CBA. "
               "7,974 prompt tokens. SP4 attention+head 35.18 tok/s; SP4 attention+gate+head 37.97 tok/s.",
    .identity = "sp4t-attention-gate-head-v2", .band_bound = true,
    .band_evidence = {{8230}, {8192},
        "2026-12-09 Gate v2 FAST class rule (FG spools re-reduced, gate_v2.py sha256 44182f8b5a0356a8): prompt <= 16K "
        "class, 1,134 rows, final, PASS replay and free-running; replay TOTAL KL 0.00362, top-1 0.9815, dNLL +0.00570.",
        true, false},
    .refines = "sp4t-attn",
};
// FAST's column is sp4t-attn, refined to sp4t-attn-gate in kMiniSp4GateFastBand. TURBO's column is sp4t-attn-gate,
// judged over the FAST cell: it runs inside the serial gate band (kMiniSp4GateDecodeBand) and returns the FAST cell
// elsewhere. The serve route resolves without the serial bands (kMiniProfileWithoutSerialGate), so served decode keeps
// sp4t-attn in every tier.
inline constexpr auto kMiniLadder = [] {
    std::array<profile::LadderRow, kMiniLadderWithoutSerialGate.size() + 2U> ladder{};
    auto out = std::ranges::copy(kMiniLadderWithoutSerialGate, ladder.begin()).out;
    *out++ = kMiniSp4GateDecodeBand;
    *out = kMiniSp4GateFastBand;
    return ladder;
}();

// The lever table must stay bound here: an unbound row is never resolved, so its switch is silently ignored.
inline constexpr std::string_view kMiniPackedVariant = "inkling2-mini-moe-packed";
inline constexpr std::string_view kMiniScreenedVariant = "inkling2-mini-cuda-screened-head";
inline constexpr std::string_view kMiniServedPrefillVariant = "served-cli-prefill";
inline constexpr std::array<profile::IdentityVariant, 3> kMiniVariants{{
    {kMiniServedPrefillVariant, 1, "use the command-line prefill chunk and prompt-tail rule for serving",
     "the command-line prefill route", "hip,cuda", {true, true, true, true}, true, {}, {},
     "served and command-line prompt-route parity fixtures"},
    {kMiniPackedVariant, 1, "run served MoE decode through the packed row form",
     "each lane's lone packed decode", "hip", {true, true, true, true}, true, "--packed-decode", "packed_decode",
     "HIP BF16 packed-cohort fixture with C17 and C34"},
    {kMiniScreenedVariant, 1, "use the screened head for greedy picks without full score reads",
     "full-head argmax and score rows", "cuda", {true, true, true, true}, true, "--screened-head", "screened_head",
     "CUDA screened-score decoder fixture"},
}};
static_assert(profile::valid_variants(kMiniVariants, kMiniLevers));

inline constexpr profile::Engine kMiniProfile{
    "inkling2-mini", "", kMiniLevers, false, "inkling2-mini-turbo-v1", {}, kMiniVariants, kMiniLadder,
};
// The gate receipt is for serial greedy with speculation off. The remaining
// workloads keep the existing FAST SP4 band, including request-routed serving.
inline constexpr profile::Engine kMiniProfileWithoutSerialGate = [] {
    auto engine = kMiniProfile;
    engine.ladder = kMiniLadderWithoutSerialGate;
    return engine;
}();
// Backend-specific defaults of the same lever family. Do not change the CUDA table or its sealed promotion keys
// to promote a HIP-only exact schedule. Explicit 0/1/2 still take precedence in the shared resolver.
inline constexpr auto kMiniHipLevers = [] {
    auto table = kMiniLevers;
    for (auto& row : table) {
        if (row.name != kMiniVerifyRows) continue;
        row.value[static_cast<unsigned>(profile::Name::fast)] = "2";
        row.ready[static_cast<unsigned>(profile::Name::fast)] = true;
    }
    return table;
}();
inline constexpr profile::Engine kMiniHipProfile = [] {
    auto engine = kMiniProfile;
    engine.table = kMiniHipLevers;
    return engine;
}();
inline constexpr profile::Engine kMiniHipProfileWithoutSerialGate = [] {
    auto engine = kMiniProfileWithoutSerialGate;
    engine.table = kMiniHipLevers;
    return engine;
}();
inline const profile::Engine& mini_backend_profile(const profile::Engine& engine, std::string_view backend) {
    if (backend == "hip" && engine.tag == kMiniProfile.tag) {
        // Both profiles share the model tag. Select the serial-gate variant by its declared
        // identity, so copies and wrappers keep the same backend defaults and gate scope.
        const bool serial_gate = std::ranges::any_of(engine.ladder, [](const auto& row) {
            return row.identity == kMiniSp4GateFastBand.identity;
        });
        return serial_gate ? kMiniHipProfile : kMiniHipProfileWithoutSerialGate;
    }
    return engine;
}
// Phase programs use the bound prefill and decode identities: prompt rows ride in the decode forward
// (serve.chunked-prefill). FAST / TURBO columns are provisional startup cells on CUDA (kMiniCoForwardCudaReceipt);
// HIP keeps the scheduling trial explicit pending mixed-workload receipts.
inline constexpr std::string_view kMiniCoForward = "serve.chunked-prefill";
inline constexpr std::string_view kMiniCoForwardIdentity = "phase-programs@2";
inline constexpr std::string_view kMiniStageCoForwardIdentity = "stage-programs@1";
enum class MiniCoForwardMode { off, phases, stages };
inline constexpr std::array<profile::Lever, 1> kMiniCoForwardLevers{{
    {.name = kMiniCoForward, .env = "STRIX_INK_CO_FORWARD", .option = "",
     .value = {"", "1", "", "1"}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .ready = {}, .runnable = {false, true, false, true}, .target = "1", .off = "0",
     .source = "FAST / TURBO columns provisional on CUDA (kMiniCoForwardCudaReceipt, startup ladder rows); HIP "
               "declines the provisional column with a receipt (explicit =1 still runs); gate v2 mixed-workload "
               "identity pending",
     .provisional = {false, true, false, true},
     .identity = {{{"0", "alternating@1"}, {"1", kMiniCoForwardIdentity}, {"2", kMiniStageCoForwardIdentity}}}},
}};
inline constexpr std::string_view kMiniCoForwardCudaReceipt =
    "PROVISIONAL (gate v2 mixed-workload identity pending). Served RTX PRO 6000 sm_120, FAST, speculation off, "
    "--slots 64, C64 x256 T=0, STRIX_SERVE_RECEIPT=1 (2026-12-05): STRIX_INK_CO_FORWARD=1 vs unset, ids equal "
    "(8d307dd9000f), prompt time 11.1 s -> 0.56 s, decode stalled outside cycles 13.2 s -> 0.84 s, 462.6 -> 552.9 tok/s.";
inline constexpr std::array<profile::LadderRow, 2> kMiniCoForwardLadder{{
    {.lever = kMiniCoForward, .value = "1", .tier = profile::Name::fast, .device = "",
     .speedup = 1.195, .noise = 0.03, .receipt = kMiniCoForwardCudaReceipt,
     .identity = kMiniCoForwardIdentity, .startup_backends = "cuda"},
    {.lever = kMiniCoForward, .value = "1", .tier = profile::Name::turbo, .device = "",
     .speedup = 1.195, .noise = 0.03, .receipt = kMiniCoForwardCudaReceipt,
     .identity = kMiniCoForwardIdentity, .startup_backends = "cuda"},
}};
inline constexpr profile::Engine kMiniCoForwardProfile{
    "inkling2-mini-serve", "", kMiniCoForwardLevers, false, "inkling2-mini-serve-turbo-v1", {}, {},
    kMiniCoForwardLadder,
};

// `regime.backend` names the serving backend: the provisional FAST / TURBO cell binds where its startup row matches
// (CUDA). On another backend the unset cell declines with a strix-decline/v1 line on `decline` (when given); an explicit
// STRIX_INK_CO_FORWARD=1 still runs, =0 turns it off, EXACT never runs it.
inline MiniCoForwardMode mini_co_forward_mode(profile::Name tier, const profile::Lookup& env = {},
                                                const profile::Regime& regime = {}, std::ostream* decline = nullptr) {
    // bit_changing until the mixed-workload byte-identity receipt: EXACT never runs it, even when set explicitly.
    if (tier != profile::Name::fast && tier != profile::Name::turbo) return MiniCoForwardMode::off;
    profile::Inputs inputs;
    inputs.profile = tier;
    inputs.regime = regime;
    // This subprofile owns scheduler admission only. The caller has already resolved weights.
    inputs.env = [&env](const char* key) -> const char* {
        return std::string_view(key) == kMiniCoForwardLevers.front().env ? profile::environment(env, key) : nullptr;
    };
    const auto resolved = profile::resolve(kMiniCoForwardProfile, inputs);
    const auto* entry = resolved.find(kMiniCoForward);
    if (entry && entry->status == profile::Status::pending && decline && !regime.backend.empty())
        (void)profile::record_decline({std::string(kMiniCoForward), "1", "0", profile::DeclineOrigin::backend, {},
                                       "provisional column binds on CUDA only; set STRIX_INK_CO_FORWARD=1 to run"},
                                      *decline);
    if (!entry || entry->value == "0") return MiniCoForwardMode::off;
    if (entry->value == "1") return MiniCoForwardMode::phases;
    if (entry->value == "2") {
        if (regime.backend != "cuda") return MiniCoForwardMode::stages;
        if (decline) (void)profile::record_decline({std::string(kMiniCoForward), "2", "1",
            profile::DeclineOrigin::backend, {}, "stage programs require HIP"}, *decline);
        return MiniCoForwardMode::phases;
    }
    throw std::invalid_argument("STRIX_INK_CO_FORWARD must be 0, 1 or 2");
}

inline bool mini_co_forward_requested(profile::Name tier, const profile::Lookup& env = {},
                                      const profile::Regime& regime = {}, std::ostream* decline = nullptr) {
    return mini_co_forward_mode(tier, env, regime, decline) != MiniCoForwardMode::off;
}

// An explicit SP3 qualification has its own set of sealed controls. The normal
// profile keeps the control set of its existing FAST/TURBO receipts.
inline constexpr profile::Lever kMiniExpertsSp3Lever{.name = kMiniExpertsSp3, .env = "STRIX_MOE_EXPERTS_SP3", .option = "",
     .value = {}, .builtin = "0", .kind = profile::Kind::bit_changing, .ready = {},
     .runnable = {false, true, false, true}, .target = "1", .off = "0",
     .source = "HIP routed SP3 qualification; requires gate v2 and served timing receipts",
     .omit_builtin_fingerprint = true, .identity = {{{"0", "v1"}, {"1", "sp3-nearest-max@1"}}}};
inline constexpr auto kMiniSp3Levers = [] {
    std::array<profile::Lever, kMiniLevers.size() + 1U> levers{};
    std::ranges::copy(kMiniLevers, levers.begin());
    levers.back() = kMiniExpertsSp3Lever;
    return levers;
}();
inline constexpr auto kMiniHipSp3Levers = [] {
    auto table = kMiniSp3Levers;
    std::ranges::copy(kMiniHipLevers, table.begin());
    return table;
}();
inline constexpr auto kMiniSp3Profile = [] {
    auto engine = kMiniProfile;
    engine.table = kMiniSp3Levers;
    return engine;
}();


// The decode WMMA value of a resolution when STRIX_HIP_DECODE_WMMA is unset: the cell resolved with the device named
// (FAST window on gfx1151 through kMiniStartupLadder); "0" before the device is bound or where no row applies.
[[nodiscard]] inline std::string_view mini_hip_decode_wmma_unset(const profile::Resolution& tier) {
    const auto* entry = tier.find(attn::HipDecodeWmma::identity);
    return entry && !entry->value.empty() ? std::string_view(entry->value) : std::string_view("0");
}

inline bool mini_wide_grouped_moe(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniWideGroupedMoe);
    if (!entry || entry->value == "0") return false;
    if ((entry->value != "1" && entry->value != "wmma" && entry->value != lowprec::kCudaFixedGroupedBf16Value) ||
        (tier.profile != profile::Name::fast && tier.profile != profile::Name::turbo))
        throw std::invalid_argument("STRIX_INK_WIDE_GROUPED_MOE accepts 0, or 1/all/wmma with --profile fast or turbo");
    return true;
}

inline bool mini_cuda_fixed_grouped_moe(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniWideGroupedMoe);
    return entry && entry->value == lowprec::kCudaFixedGroupedBf16Value && mini_wide_grouped_moe(tier);
}

inline bool mini_hip_register_grouped_moe(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniWideGroupedMoe);
    return entry && entry->value == "wmma" && mini_wide_grouped_moe(tier);
}

// The block-scaled MoE decode image runs from the TURBO column (provisional) or an explicit
// STRIX_INK_MOE_BLOCK_SCALED_DECODE=1. An explicit setting keeps its refusals (EXACT, HIP); the column default declines
// on HIP with a strix-decline receipt and runs the tier below (TURBO = FAST MoE image there).
[[nodiscard]] inline bool mini_block_scaled_moe_from_column(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniBlockScaledMoeDecode);
    return entry && entry->value == "1" &&
           (entry->status == profile::Status::provisional || entry->status == profile::Status::set);
}

[[nodiscard]] inline std::string_view mini_expert_gemm_identity(bool expert_gemm_turbo) {
    namespace gemm = moe_core::expert_gemm;
    return expert_gemm_turbo ? gemm::fused_policy_identity(gemm::override_from_env()) : std::string_view{};
}

// The image may come from the TURBO column, the wide preset, or an explicit request.
[[nodiscard]] inline bool mini_expert_gemm_turbo(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniBlockScaledMoeDecode);
    return tier.profile == profile::Name::turbo && entry && entry->value == "1";
}

inline bool mini_block_scaled_moe_decode(const profile::Resolution& tier, std::string_view backend) {
    const auto* entry = tier.find(kMiniBlockScaledMoeDecode);
    if (!entry || entry->value == "0") return false;
    if (entry->value != "1" || (tier.profile != profile::Name::fast && tier.profile != profile::Name::turbo))
        throw std::invalid_argument("STRIX_INK_MOE_BLOCK_SCALED_DECODE=1 requires --profile fast or turbo");
    const bool column = mini_block_scaled_moe_from_column(tier);
    if (backend == "hip") {
        if (!column) throw std::invalid_argument("STRIX_INK_MOE_BLOCK_SCALED_DECODE requires CUDA SM120");
        profile::process_declines().record({std::string(kMiniBlockScaledMoeDecode), "1", "0",
            profile::DeclineOrigin::backend, "", "the block-scaled MoE decode image requires CUDA SM120"}, &std::cerr);
        return false;
    }
    if (column) {
        // An explicit decode MoE override (grouped decode image, route prune) wins over the column default.
        const auto explicit_on = [&tier](std::string_view name) {
            const auto* other = tier.find(name);
            return other && other->value != "0" && !other->value.empty() &&
                   (other->status == profile::Status::explicit_env || other->status == profile::Status::explicit_cli);
        };
        if (explicit_on(kMiniWideGroupedMoe) || explicit_on(kMiniRoutePrune)) {
            profile::process_declines().record({std::string(kMiniBlockScaledMoeDecode), "1", "0",
                profile::DeclineOrigin::conflict, "", "an explicit decode MoE override (grouped image or route prune) is set"},
                &std::cerr);
            return false;
        }
    }
    return true;
}

// STRIX_HIP_MOE_ROUTE_KSPLIT: the TURBO column carries 1 (the ladder holds it at 0 until a decode timing band is
// recorded; =1 selects it); EXACT and FAST refuse 1 (FAST gate v2 failed). CUDA has no fused BF16 router and declines it.
inline bool mini_route_ksplit(const profile::Resolution& tier, std::string_view backend) {
    const auto* entry = tier.find(kMiniRouteKsplit);
    if (entry == nullptr || entry->value == "0") return false;
    if (entry->value != "1") throw std::invalid_argument("STRIX_HIP_MOE_ROUTE_KSPLIT must be 0 or 1");
    if (tier.profile != profile::Name::turbo)
        throw std::invalid_argument("STRIX_HIP_MOE_ROUTE_KSPLIT=1 requires --profile turbo");
    if (backend != "hip") {
        profile::process_declines().record({std::string(kMiniRouteKsplit), "1", "0", profile::DeclineOrigin::backend,
            "", "the K-split router projection is a HIP fused-router policy"}, &std::cerr);
        return false;
    }
    return true;
}

inline bool mini_route_prune(const profile::Resolution& tier) {
    const auto* entry = tier.find(kMiniRoutePrune);
    if (entry == nullptr || entry->value == "0") return false;
    if (entry->value != "1")
        throw std::invalid_argument("STRIX_INK_ROUTE_PRUNE must be 0 or 1");
    if (tier.profile != profile::Name::turbo)
        throw std::invalid_argument("STRIX_INK_ROUTE_PRUNE=1 requires --profile turbo");
    return true;
}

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

// The IU4 contract of the HIP iu4 value of kMiniMoeW4a4 (strix/lowprec/iu4_route.hpp): prefill only, rotated integer
// images kept after the first selection; NVFP4 experts store 4.50 bpw (codes + E4M3 group scales).
inline constexpr lowprec::iu4::Row kIu4MiniMoe{
    .lever = kMiniMoeW4a4, .on_value = "iu4", .prefill = lowprec::iu4::Kernel::grouped_iu4a4,
    .residency = lowprec::iu4::Residency::copy, .source = {weight::DecoderFormat::nvfp4, 0U, 0.5},
    .evidence = "TURBO gate v2 FAIL on held-out decode windows (dNLL +0.144); explicit only"};
static_assert(lowprec::iu4::audit(kIu4MiniMoe, kMiniLevers).empty());

}  // namespace strix::inkling2
