// The weight packs the Qwen3.8-Flash-Next family declares to the shared admission (strix/weight_pack.hpp).
// Declaration only: the routes are the shared CUDA cores (A8 dense/MoE kernels, load-time transcode, native-type
// MoE through the shared decoders of strix/cuda_qwen_quant.cuh). Order matters: the first pack admitting a file wins.
//   qwen38-ud-q4kxl-a8-v1      the product file: routed Q4_K/Q5_K gate/up, Q5_1/Q8_0 down, dense Q8_0/F32 -> exact A8.
//   qwen38-gsq-rco-iq3s-v1     ISTA-DASLab GSQ-RCO IQ3_S (and its IQ3_XXS / IQ2_XS siblings: same type ladders):
//                              routed IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS gate/up, IQ4_NL/Q2_0 down; dense K-/IQ-quants/BF16.
//                              FAST route: dense -> Q8_0 at load (quantize_row_q8_0 rule on the exactly decoded
//                              values), routed experts native (FP32 dots on the exact host-oracle decode).
//   qwen38-gguf-native-v1      any other mix the shared decoders read (e.g. a production/GSQ composite): same FAST
//                              route, labelled so it is never mistaken for a qualified pack.
#pragma once

#include "strix/gguf_reader.hpp"
#include "strix/moe/h32.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/weight_pack.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::qwen_packs {

inline constexpr std::string_view gsq_a8_contract="gsq-iq3s-a8-dot4-cuda-v1";
// Tensor-core GSQ experts with exact operands (BF16 rows, integer codes, FP32 group scales; src/cuda/core/native_mma.hpp).
// FAST until its gate passes; explicit selection only, never a default.
inline constexpr std::string_view gsq_bf16_contract="gsq-iq-bf16mma-cuda-v1";
// TURBO integer tensor-core GSQ experts (shared A8 int8 activations x integer codes, exact int32 group dots, one FP32 FMA per
// group; src/cuda/core/turbo_i8.hpp). TURBO class: selected by the TURBO profile or explicitly, never by EXACT/FAST.
inline constexpr std::string_view gsq_i8_turbo_contract="gsq-iq-i8mma-turbo-cuda-v1";
enum class ExpertArithmetic : std::uint8_t { incumbent, gsq_a8_dot4, gsq_bf16_mma, gsq_i8_turbo, h32_iq4_nl };
inline constexpr std::string_view expert_arithmetic_name(ExpertArithmetic arithmetic) {
    return arithmetic==ExpertArithmetic::incumbent?"incumbent":
           arithmetic==ExpertArithmetic::gsq_a8_dot4?gsq_a8_contract:
           arithmetic==ExpertArithmetic::gsq_bf16_mma?gsq_bf16_contract:
           arithmetic==ExpertArithmetic::h32_iq4_nl?moe_core::h32::version:gsq_i8_turbo_contract;
}

namespace t {
inline constexpr std::uint32_t f32 = 0, f16 = 1, q5_1 = 7, q8_0 = 8, q2_k = 10, q3_k = 11, q4_k = 12, q5_k = 13,
                               q6_k = 14, iq2_xxs = 16, iq3_xxs = 18, iq4_nl = 20, iq3_s = 21, iq2_s = 22,
                               iq4_xs = 23, bf16 = 30, q2_0 = 42;
}
inline constexpr std::array<std::uint32_t, 2> a8_gate{t::q4_k, t::q5_k}, a8_down{t::q5_1, t::q8_0},
    a8_dense{t::q8_0, t::f32}, ple{t::iq4_nl}, indexer{t::bf16, t::f32}, gsq_down{t::iq4_nl, t::q2_0};
inline constexpr std::array<std::uint32_t, 4> gsq_gate{t::iq2_s, t::iq3_xxs, t::iq3_s, t::iq4_xs};
// every type the load-time transcode and the native MoE decode (src/cuda/weight/ggml_sources.cuh geometry table)
inline constexpr std::array<std::uint32_t, 17> decodable{t::f32, t::f16, t::q5_1, t::q8_0, t::q2_k, t::q3_k, t::q4_k,
                                                         t::q5_k, t::q6_k, t::iq2_xxs, t::iq3_xxs, t::iq4_nl, t::iq3_s,
                                                         t::iq2_s, t::iq4_xs, t::bf16, t::q2_0};

inline constexpr std::array<weight_pack::Rule, 5> product_rules{{
    {"routed gate/up", "_gate_exps", a8_gate}, {"routed gate/up", "_up_exps", a8_gate},
    {"routed down", "_down_exps", a8_down}, {"PLE table", "per_layer_token_embd", ple},
    {"indexer", ".indexer.", indexer}}};
inline constexpr std::array<weight_pack::Rule, 6> product_all{{
    product_rules[0], product_rules[1], product_rules[2], product_rules[3], product_rules[4],
    {"dense", "", a8_dense}}};
inline constexpr std::array<weight_pack::Rule, 5> gsq_all{{
    {"routed gate/up", "_gate_exps", gsq_gate}, {"routed gate/up", "_up_exps", gsq_gate},
    {"routed down", "_down_exps", gsq_down}, {"PLE table", "per_layer_token_embd", ple},
    {"dense (transcoded)", "", decodable}}};
inline constexpr std::array<weight_pack::Rule, 1> native_all{{{"any (decoded)", "", decodable}}};
inline constexpr std::array<std::uint32_t,5> gsq_a8_gate{t::iq2_s,t::iq3_xxs,t::iq3_s,t::iq4_xs,t::q2_0};
inline constexpr std::array<weight_pack::Rule,5> gsq_a8_rules{{
    {"routed gate/up","_gate_exps",gsq_a8_gate},{"routed gate/up","_up_exps",gsq_a8_gate},
    {"routed down","_down_exps",gsq_down},{"PLE table","per_layer_token_embd",ple},
    {"dense (transcoded)","",decodable}}};
// Explicit-only: never insert this candidate ahead of a historical first-match
// declaration. Selecting a new arithmetic contract must not change old packs.
inline constexpr weight_pack::Decl gsq_a8_pack{
    "qwen38-gsq-rco-iq3s-a8-v1","fast:gsq-iq3s-a8-dot4-cuda-v1",
    "legacy dense images; routed GSQ signed-group A8 dp4a/IMMA, ordered four-chain products (unqualified FAST)",gsq_a8_rules};
// Same storage rules as the A8 candidate; only the expert arithmetic differs (BF16 MMA, no activation quantization).
inline constexpr weight_pack::Decl gsq_bf16_pack{
    "qwen38-gsq-rco-iq3s-bf16mma-v1","fast:gsq-iq-bf16mma-cuda-v1",
    "legacy dense images; routed GSQ integer codes x BF16 rows on BF16 MMA, FP32 group scales (unqualified FAST)",gsq_a8_rules};
// Same storage rules again; the expert arithmetic is the TURBO integer tensor-core contract (unqualified TURBO).
inline constexpr weight_pack::Decl gsq_i8_turbo_pack{
    "qwen38-gsq-rco-iq3s-i8turbo-v1","turbo:gsq-iq-i8mma-turbo-cuda-v1",
    "legacy dense images; routed GSQ integer codes x A8 int8 rows on int8 IMMA, one FP32 FMA per group (unqualified TURBO)",gsq_a8_rules};

// Qwen4-35B-A3B as published by Unsloth (UD-Q4_K_XL, imatrix), read as is: fused-row tensors are split at load
// (strix/qwen_fused_rows.hpp), every tensor keeps its published type, the HIP generic families run it (EXACT on those
// bits). Explicit-only: never part of `family` (first match), so no existing file changes pack or label.
inline constexpr std::array<std::uint32_t, 2> ud_routed_gate{t::q4_k, t::q5_k}, ud_routed_down{t::q5_k, t::q6_k};
inline constexpr std::array<std::uint32_t, 1> ud_embedding{t::iq4_nl}, ud_head{t::q6_k};
inline constexpr std::array<std::uint32_t, 5> ud_dense{t::q8_0, t::q5_k, t::f32, t::f16, t::bf16};
inline constexpr std::array<weight_pack::Rule, 9> qwen4_ud_rules{{
    {"routed gate/up", "_gate_exps", ud_routed_gate}, {"routed gate/up", "_up_exps", ud_routed_gate},
    {"routed down", "_down_exps", ud_routed_down}, {"PLE table", "per_layer_token_embd", ple},
    {"embedding", "token_embd", ud_embedding}, {"indexer", ".indexer.", indexer},
    {"dense", "attn_output", ud_dense}, {"lm head", "output.weight", ud_head},
    {"dense", "", ud_dense}}};
inline constexpr weight_pack::Decl qwen4_ud_pack{
    "qwen4-ud-q4kxl-v1", "exact",
    "published UD-Q4_K_XL types kept; fused rows split at load; HIP generic families (embedding/head/experts native)",
    qwen4_ud_rules};
// Admission of the split tensor list (after strix::qwen_fused::read_model_header) against the UD declaration only.
inline weight_pack::Admission admit_qwen4_ud(const gguf::FileInfo& info) {
    std::vector<weight_pack::Tensor> v;
    v.reserve(info.tensors.size());
    for (const auto& tensor : info.tensors) v.push_back({tensor.name, tensor.ggml_type, tensor.dimensions});
    static constexpr std::array<weight_pack::TypePair, 1> paired{{{"_gate_exps", "_up_exps"}}};
    return weight_pack::admit(std::span<const weight_pack::Decl>(&qwen4_ud_pack, 1), v, paired);
}

// Qwen4-35B-A3B UD+5 (tools/qwen4/convert.py --take-from): our Q8_0 dense / embedding / head, the published UD routed
// experts byte for byte, a Q5_1 PLE table (39.86 GB). The Qwen4 TURBO-class 4-bit pack (USER 12-05): the HIP generic
// families run it bit-exact on its bits; the quality class of the bits against the BF16 release is TURBO, unqualified:
// gate v2 fails 1 of 52 windows (code8-a-o3 free-running KL 0.199 > 0.12, a near tie at rows 50-51; replay passes).
// Explicit-only like UD (never in `family`), so no existing file changes pack or label.
inline constexpr std::array<std::uint32_t, 1> udplus_ple{t::q5_1}, udplus_q8{t::q8_0};
inline constexpr std::array<std::uint32_t, 3> udplus_dense{t::q8_0, t::f32, t::bf16};
inline constexpr std::array<weight_pack::Rule, 9> qwen4_udplus_rules{{
    {"routed gate/up", "_gate_exps", ud_routed_gate}, {"routed gate/up", "_up_exps", ud_routed_gate},
    {"routed down", "_down_exps", ud_routed_down}, {"PLE table", "per_layer_token_embd", udplus_ple},
    {"embedding", "token_embd", udplus_q8}, {"indexer", ".indexer.", indexer},
    {"dense", "attn_output", udplus_dense}, {"lm head", "output.weight", udplus_q8},
    {"dense", "", udplus_dense}}};
inline constexpr std::string_view qwen4_udplus_pack_id = "qwen4-udplus-q5ple-v1";
inline constexpr weight_pack::Decl qwen4_udplus_pack{
    qwen4_udplus_pack_id, "turbo:qwen4-udplus-native-v1",
    "Q8_0 dense/embedding/head + UD routed experts + Q5_1 PLE; HIP generic families (unqualified TURBO: 1/52 gate windows)",
    qwen4_udplus_rules};
// Qwen4-35B-A3B G5 (tools/qwen4/convert.py --reuse UD+5 --expert-raise gate_up:q5_k@0-23): UD+5 with every routed
// gate/up tensor at Q5_K (UD keeps Q4_K in blocks 0-23), 41.47 GB. The Qwen4 TURBO pack (USER 12-06): gate v2 TURBO
// passes 52/52 (code8-a-o3 free-running KL 0.0906); FAST fails like UD+5 (flip ratio 2.05). Same kernels and
// arithmetic as UD+5. Its rules are UD+5's with gate/up narrowed to Q5_K, so it is declared first: a UD+5 file (Q4_K
// gate/up) never matches it, and G5 never falls through to the UD+5 label.
inline constexpr std::array<std::uint32_t, 1> g5_routed_gate{t::q5_k};
inline constexpr std::array<weight_pack::Rule, 9> qwen4_g5_rules{{
    {"routed gate/up", "_gate_exps", g5_routed_gate}, {"routed gate/up", "_up_exps", g5_routed_gate},
    {"routed down", "_down_exps", ud_routed_down}, {"PLE table", "per_layer_token_embd", udplus_ple},
    {"embedding", "token_embd", udplus_q8}, {"indexer", ".indexer.", indexer},
    {"dense", "attn_output", udplus_dense}, {"lm head", "output.weight", udplus_q8},
    {"dense", "", udplus_dense}}};
inline constexpr std::string_view qwen4_g5_pack_id = "qwen4-udplus-g5-q5ple-v1";
inline constexpr weight_pack::Decl qwen4_g5_pack{
    qwen4_g5_pack_id, "turbo:qwen4-udplus-native-v1",
    "UD+5 with routed gate/up Q5_K in every block; HIP generic families (TURBO: gate v2 52/52)", qwen4_g5_rules};
// The Qwen4 TURBO pack: models/qwen4-35b-a3b.toml [presets.turbo.hip] model_pack names it.
inline constexpr std::string_view qwen4_turbo_pack_id = qwen4_g5_pack_id;
// UD+5 and G5 with the PLE n-gram table re-stored Q8_0 (tools/qwen4/convert.py --repack-ple --ple-type q8_0
// --ple-source BF16.gguf, or a recipe with "ple_table": "Q8_0"). Every other tensor is the Q5_1-table pack's, so the
// kernels, the arithmetic and the TURBO class of the routed experts are unchanged; the table is read by the same
// gathers (strix/ple_table.hpp). Declared so such a file keeps its TURBO-class label instead of running unlabelled.
// Their own ids: the gate evidence of UD+5 / G5 was taken with the Q5_1 table and does not transfer (gate v2 not run).
// Explicit-only and disjoint from every earlier rule set (a Q8_0 table matched no Qwen4 pack with routed K-quants).
inline constexpr std::array<weight_pack::Rule, 9> qwen4_g5_q8ple_rules{{
    qwen4_g5_rules[0], qwen4_g5_rules[1], qwen4_g5_rules[2], {"PLE table", "per_layer_token_embd", udplus_q8},
    qwen4_g5_rules[4], qwen4_g5_rules[5], qwen4_g5_rules[6], qwen4_g5_rules[7], qwen4_g5_rules[8]}};
inline constexpr std::string_view qwen4_g5_q8ple_pack_id = "qwen4-udplus-g5-q8ple-v1";
inline constexpr weight_pack::Decl qwen4_g5_q8ple_pack{
    qwen4_g5_q8ple_pack_id, "turbo:qwen4-udplus-native-v1",
    "G5 with a Q8_0 PLE table; HIP generic families (TURBO class; gate v2 not run on this table)",
    qwen4_g5_q8ple_rules};
inline constexpr std::array<weight_pack::Rule, 9> qwen4_udplus_q8ple_rules{{
    qwen4_udplus_rules[0], qwen4_udplus_rules[1], qwen4_udplus_rules[2],
    {"PLE table", "per_layer_token_embd", udplus_q8},
    qwen4_udplus_rules[4], qwen4_udplus_rules[5], qwen4_udplus_rules[6], qwen4_udplus_rules[7],
    qwen4_udplus_rules[8]}};
inline constexpr std::string_view qwen4_udplus_q8ple_pack_id = "qwen4-udplus-q8ple-v1";
inline constexpr weight_pack::Decl qwen4_udplus_q8ple_pack{
    qwen4_udplus_q8ple_pack_id, "turbo:qwen4-udplus-native-v1",
    "UD+5 with a Q8_0 PLE table; HIP generic families (TURBO class; gate v2 not run on this table)",
    qwen4_udplus_q8ple_rules};

// Explicit target file emitted by tools/qwen4/convert.py --pack mixpack. Its on-disk tag selects these
// rules before legacy detection, and the MTP sidecar uses the existing Q8_0 contract.
inline constexpr auto qwen4_mixpack_key = "strix.qwen4.weight_pack";
inline constexpr std::string_view qwen4_mixpack_id = "qwen4-turbo-mixpack-v1";
inline constexpr std::array<std::uint32_t, 1> mix_q4{t::q4_k}, mix_q6{t::q6_k}, mix_bf16{t::bf16}, mix_f32{t::f32};
inline constexpr std::array<weight_pack::Rule, 23> qwen4_mixpack_rules{{
    {"routed gate/up", "_gate_exps.weight", mix_q4}, {"routed gate/up", "_up_exps.weight", mix_q4},
    {"routed down", "_down_exps.weight", mix_q4}, {"PLE table", "per_layer_token_embd.weight", udplus_ple},
    {"PLE key", ".ple_key.weight", mix_bf16}, {"PLE value", ".ple_value.weight", mix_bf16},
    {"normalization", "_norm.weight", mix_f32}, {"normalization", ".ple_norm_", mix_f32},
    {"indexer matrices", ".indexer.", mix_bf16},
    {"router", ".ffn_gate_inp", mix_f32}, {"convolution", "_conv1d.weight", mix_f32},
    {"recurrence projection", ".ssm_alpha.weight", udplus_q8},
    {"recurrence gains", ".ssm_a", mix_f32}, {"recurrence gains", ".ssm_dt.bias", mix_f32},
    {"mixing", "_hc_down.weight", mix_q6}, {"mixing", "_hc_up.weight", mix_q6},
    {"mixing", ".hc_attn_", mix_q6}, {"mixing", ".hc_ffn_", mix_q6},
    {"attention", ".attn_q.weight", mix_q6}, {"attention", ".attn_k.weight", mix_q6},
    {"attention", ".attn_v.weight", mix_q6}, {"attention", ".attn_output.weight", mix_q6},
    {"other matrices", "", udplus_q8}}};
inline constexpr weight_pack::Decl qwen4_mixpack{
    qwen4_mixpack_id, "turbo:qwen4-mixpack-native-v1",
    "Q4_K routed experts, Q6_K mixing/attention, Q8_0 dense and drafter, Q5_1 PLE; HIP (gate v2 pending)",
    qwen4_mixpack_rules};

inline bool declares_qwen4_mixpack(const gguf::FileInfo& info) {
    return info.find_metadata(qwen4_mixpack_key) != nullptr;
}

// The untagged Qwen4 4-bit packs (UD keeps an IQ4_NL embedding and a Q6_K head, UD+5 and G5 Q8_0 for both; G5 is the
// narrower of the last two and comes first).
inline constexpr std::array<std::uint32_t, 1> q8hc_bf16{t::bf16}, q8hc_f32{t::f32};
inline constexpr std::array<std::uint32_t, 2> q8hc_other{t::q8_0, t::f32};
inline constexpr std::array<weight_pack::Rule, 11> qwen4_q8hc_rules{{
    {"routed gate/up", "_gate_exps", udplus_q8}, {"routed gate/up", "_up_exps", udplus_q8},
    {"routed down", "_down_exps", udplus_q8}, {"PLE table", "per_layer_token_embd", udplus_q8},
    {"embedding", "token_embd", udplus_q8}, {"lm head", "output.weight", udplus_q8},
    {"norms", "_norm.weight", q8hc_f32},
    {"HC attention", ".hc_attn_", q8hc_bf16}, {"HC FFN", ".hc_ffn_", q8hc_bf16},
    {"HC head", "output_hc_", q8hc_bf16}, {"dense and auxiliaries", "", q8hc_other}}};
inline constexpr std::string_view qwen4_q8hc_pack_id = "qwen4-strix-q8hc-v1";
inline constexpr weight_pack::Decl qwen4_q8hc_pack{
    qwen4_q8hc_pack_id, "native:qwen4-strix-q8hc-v1",
    "Q8_0 matrices and PLE with BF16 hyper-connection matrices (FAST gate pending)", qwen4_q8hc_rules};

inline constexpr std::array<std::uint32_t, 1> h32_experts{moe_core::h32::gguf_type};
// Every table type the PLE gathers read (strix/ple_table.hpp): the H32 basis concerns the routed experts only.
inline constexpr std::array<std::uint32_t, 4> h32_ple{t::bf16, t::iq4_nl, t::q5_1, t::q8_0};
inline constexpr std::array<weight_pack::Rule, 7> qwen4_h32_rules{{
    {"routed gate/up", "_gate_exps", h32_experts}, {"routed gate/up", "_up_exps", h32_experts},
    {"routed down", "_down_exps", h32_experts}, {"PLE table", "per_layer_token_embd", h32_ple},
    {"embedding", "token_embd", udplus_q8}, {"lm head", "output.weight", udplus_q8},
    {"dense", "", udplus_dense}}};
inline constexpr std::string_view qwen4_h32_pack_id = "qwen4-h32-iq4-nl-v1";
inline constexpr weight_pack::Decl qwen4_h32_pack{
    qwen4_h32_pack_id, "turbo:h32-iq4-nl-v1",
    "K32 signed Hadamard basis with IQ4_NL routed experts (unqualified TURBO)", qwen4_h32_rules};
// Order: each G5 declaration before the UD+5 one of the same table type (G5 is the narrower gate/up rule).
inline constexpr std::array<weight_pack::Decl, 7> qwen4_explicit{
    {qwen4_ud_pack, qwen4_g5_pack, qwen4_udplus_pack, qwen4_g5_q8ple_pack, qwen4_udplus_q8ple_pack, qwen4_q8hc_pack,
     qwen4_h32_pack}};
inline bool has_h32_experts(const gguf::FileInfo& info) {
    for (const auto& t : info.tensors)
        if (t.ggml_type == moe_core::h32::gguf_type) return true;
    return false;
}
inline weight_pack::Admission admit_qwen4_pack(const gguf::FileInfo& info) {
    std::vector<weight_pack::Tensor> v;
    v.reserve(info.tensors.size());
    for (const auto& tensor : info.tensors) v.push_back({tensor.name, tensor.ggml_type, tensor.dimensions});
    static constexpr std::array<weight_pack::TypePair, 1> paired{{{"_gate_exps", "_up_exps"}}};
    const auto* marker = info.find_metadata(qwen4_mixpack_key);
    auto admission = marker
        ? weight_pack::admit(std::span<const weight_pack::Decl>(&qwen4_mixpack, 1), v, paired)
        : weight_pack::admit(qwen4_explicit, v, paired);
    if (marker && marker->string_value != qwen4_mixpack_id) {
        admission.pack = nullptr;
        admission.reason = "unknown strix.qwen4.weight_pack value";
    }
    if (marker && admission.pack) {
        namespace dims = model_data::qwen4_35b_a3b::dims;
        const auto* arch = info.find_metadata("general.architecture");
        const auto* width = info.find_metadata("qwen4exp.embedding_length");
        const auto* blocks = info.find_metadata("qwen4exp.block_count");
        const auto* nextn = info.find_metadata("qwen4exp.nextn_predict_layers");
        if (!arch || arch->string_value != "qwen4exp" ||
            !width || width->unsigned_value != static_cast<std::uint64_t>(dims::hidden) ||
            !blocks || blocks->unsigned_value != static_cast<std::uint64_t>(dims::layers) ||
            !nextn || nextn->unsigned_value != 0U) {
            admission.pack = nullptr;
            admission.reason = "mixpack requires the Qwen4-35B-A3B target header";
        }
    }
    // The rules check types of tensors present; a Qwen4 pack must also carry its defining tensors, so an
    // all-Q8_0 file of another model (no routed experts, no PLE table) is never labelled with it.
    static constexpr std::array<std::string_view, 6> required{
        "_gate_exps", "_up_exps", "_down_exps", "per_layer_token_embd.weight", "token_embd.weight", "output.weight"};
    for (const auto need : required) {
        if (admission.pack == nullptr) break;
        bool found = false;
        for (const auto& tensor : v)  // '_..._exps' by substring; the whole-model tensors by exact name
            found |= need.front() == '_' ? tensor.name.find(need) != std::string_view::npos : tensor.name == need;
        if (!found) {
            admission.reason = std::string(admission.pack->id) + " requires a tensor matching " + std::string(need);
            admission.pack = nullptr;
        }
    }
    if (marker && admission.pack) {
        static constexpr std::array<std::string_view, 3> projections{
            ".attn_output.weight", "output_hc_down.weight", "output_hc_up.weight"};
        for (const auto name : projections) {
            if (std::none_of(v.begin(), v.end(), [name](const auto& tensor) { return tensor.name.ends_with(name); })) {
                admission.pack = nullptr;
                admission.reason = std::string(qwen4_mixpack_id) + " requires a tensor ending with " + std::string(name);
                break;
            }
        }
    }
    return admission;
}
// Early HIP packs predate the basis metadata. Type 201 identified v1 in those
// files. A declared basis must always be understood.
inline void require_qwen4_h32_pack(const gguf::FileInfo& info, bool turbo) {
    if (!has_h32_experts(info)) return;
    if (!turbo) throw std::invalid_argument("H32 IQ4_NL experts require --profile turbo");
    const auto* basis = info.find_metadata(moe_core::h32::metadata_key);
    if (basis && (basis->type != gguf::ValueType::string || basis->string_value != moe_core::h32::version))
        throw std::invalid_argument("H32 IQ4_NL has an unsupported strix.expert_basis version");
    const auto* architecture = info.find_metadata("general.architecture");
    const auto admitted = admit_qwen4_pack(info);
    if (!architecture || architecture->string_value != "qwen4exp" ||
        !admitted.pack || admitted.pack->id != qwen4_h32_pack_id)
        throw std::invalid_argument("H32 IQ4_NL requires a Qwen4 pack with all routed expert roles in its H32 basis");
}

// CUDA's staged expert source requires the versioned converter contract and
// complete rank-three triplets for the described model.
inline weight_pack::Admission admit_cuda_h32(const gguf::FileInfo& info) {
    using namespace moe_core;
    auto admission = admit_qwen4_pack(info);
    const auto decline = [&](std::string reason) {
        admission.pack = nullptr;
        admission.reason = std::move(reason);
        return admission;
    };
    const auto* basis = info.find_metadata(h32::metadata_key);
    if (!basis || basis->type != gguf::ValueType::string || basis->string_value != h32::version)
        return decline("CUDA H32 IQ4_NL requires strix.expert_basis=h32-iq4-nl-v1");
    const auto* architecture = info.find_metadata("general.architecture");
    if (!architecture || architecture->string_value != "qwen4exp" ||
        !admission.pack || admission.pack->id != qwen4_h32_pack_id)
        return decline("CUDA H32 IQ4_NL requires a Qwen4 pack with all routed expert roles in its H32 basis");
    const auto number = [&](const char* key) {
        const auto* entry = info.find_metadata(key);
        return entry ? entry->unsigned_value.value_or(0) : 0U;
    };
    const auto layers = number("qwen4exp.block_count");
    const auto hidden = number("qwen4exp.embedding_length");
    const auto ffn = number("qwen4exp.expert_feed_forward_length");
    const auto experts = number("qwen4exp.expert_count");
    if (!layers || layers > info.tensors.size() / 3U || !hidden || !ffn || !experts ||
        hidden % h32::width || ffn % h32::width)
        return decline("CUDA H32 IQ4_NL requires complete K32 expert geometry");
    const auto census = admission.tensors_by_type.find(h32::gguf_type);
    if (census == admission.tensors_by_type.end() || census->second != layers * 3U)
        return decline("CUDA H32 IQ4_NL requires one gate/up/down triplet per block");
    for (std::uint64_t layer = 0; layer < layers; ++layer) {
        const auto block = "blk." + std::to_string(layer) + ".ffn_";
        for (const std::string_view role : {"gate", "up", "down"}) {
            const auto name = block + std::string(role) + "_exps.weight";
            const bool down = role == "down";
            const std::array expected{down ? ffn : hidden, down ? hidden : ffn, experts};
            const auto tensor = std::find_if(info.tensors.begin(), info.tensors.end(),
                [&](const auto& t) { return t.name == name; });
            if (tensor == info.tensors.end() || tensor->ggml_type != h32::gguf_type ||
                !std::ranges::equal(tensor->dimensions, expected))
                return decline("CUDA H32 IQ4_NL invalid expert geometry: " + name);
        }
    }
    admission.reason.clear();
    return admission;
}

// A TURBO-class pack (arithmetic "turbo:...") carries lossy bits: a run on it is labelled TURBO whatever the profile.
inline constexpr bool turbo_class(const weight_pack::Decl& decl) { return decl.arithmetic.starts_with("turbo:"); }

// Qwen4 PLE projection storage label (tools/qwen4/convert.py --ple-proj-q8): the two per-layer PLE projections
// (blk.N.ple_key.weight, blk.N.ple_value.weight) stored Q8_0, a TURBO candidate. It is read apart from the pack census
// above (the census of a file stays what its tensor types say), and the PLE table (per_layer_token_embd) has its own rule:
// a Q8_0 table never stands for Q8_0 projections. A file without the key (every existing GGUF) is unchanged.
inline constexpr std::string_view qwen4_ple_projection_key = "qwen4exp.ple.projection_pack";
inline constexpr std::string_view qwen4_ple_proj_q8_label = "turbo:qwen4-ple-proj-q8-v1";
struct PleProjectionLabel {
    bool labelled = false;   // the metadata key is present
    std::string label;       // its value (string keys only)
    std::uint32_t pairs = 0; // key/value projection pairs, all Q8_0, of an admitted label
    std::string refusal;     // non-empty: the label is unknown or the tensors do not hold it
    [[nodiscard]] std::string line() const {  // startup receipt line of a labelled file
        return "ple-projection-pack: " + label + " q8_0 pairs " + std::to_string(pairs) + " (candidate)";
    }
};
inline PleProjectionLabel read_ple_projection_label(const gguf::FileInfo& info) {
    PleProjectionLabel out;
    const auto* entry = info.find_metadata(std::string(qwen4_ple_projection_key));
    if (entry == nullptr) return out;
    out.labelled = true;
    if (!entry->string_value) {
        out.refusal = std::string(qwen4_ple_projection_key) + " is not a string";
        return out;
    }
    out.label = *entry->string_value;
    if (out.label != qwen4_ple_proj_q8_label) {
        out.refusal = "unknown Qwen4 PLE projection pack '" + out.label + "'";
        return out;
    }
    // Pairs by block prefix ("blk.N."): both roles present, Q8_0, 2-D, one input width of whole Q8_0 blocks (the key
    // projection's rows are the expanded width, the value projection's the hidden width).
    struct Pair { const gguf::TensorInfo* key = nullptr; const gguf::TensorInfo* value = nullptr; };
    std::map<std::string, Pair> pairs;
    static constexpr std::string_view key_tail = ".ple_key.weight", value_tail = ".ple_value.weight";
    for (const auto& tensor : info.tensors) {
        const std::string_view name = tensor.name;
        if (name.ends_with(key_tail))
            pairs[std::string(name.substr(0, name.size() - key_tail.size()))].key = &tensor;
        else if (name.ends_with(value_tail))
            pairs[std::string(name.substr(0, name.size() - value_tail.size()))].value = &tensor;
    }
    if (pairs.empty()) {
        out.refusal = out.label + " requires the PLE key/value projections";
        return out;
    }
    for (const auto& [block, pair] : pairs) {
        if (pair.key == nullptr || pair.value == nullptr) {
            out.refusal = out.label + " requires both PLE projections of " + block;
            return out;
        }
        for (const auto* tensor : {pair.key, pair.value})
            if (tensor->ggml_type != t::q8_0 || tensor->dimensions.size() != 2U || tensor->dimensions[0] % 32U != 0U) {
                out.refusal = out.label + " requires " + tensor->name +
                              " in Q8_0, 2-D, input width a multiple of 32 (type " +
                              std::to_string(tensor->ggml_type) + ")";
                return out;
            }
        if (pair.key->dimensions[0] != pair.value->dimensions[0]) {
            out.refusal = out.label + " requires one input width for both PLE projections of " + block;
            return out;
        }
    }
    out.pairs = static_cast<std::uint32_t>(pairs.size());
    return out;
}
// The tier rule of the label, the same on every backend (HIP CLI and HTTP through one entry, the CUDA loader): TURBO only,
// and the file named by explicit path (a profile preset never substitutes a candidate pack). Empty: admitted (or no
// label). The pack census is not changed by the label: a labelled file keeps the pack its tensor types admit.
struct PleProjectionRequest {
    bool turbo_profile = false;
    bool preset_model = false;  // the model path came from a profile preset ([presets.turbo.hip] model_file)
};
inline std::string ple_projection_refusal(const PleProjectionLabel& label, PleProjectionRequest request) {
    if (!label.labelled) return {};
    if (!label.refusal.empty()) return label.refusal;
    if (!request.turbo_profile) return "the Qwen4 Q8_0 PLE projection pack requires --profile turbo";
    if (request.preset_model) return "select the Qwen4 Q8_0 PLE projection pack by explicit model path";
    return {};
}

inline constexpr std::array<weight_pack::Decl, 3> family{{
    {"qwen38-ud-q4kxl-a8-v1", "exact", "A8 dense + A8 MoE kernels (cuda-qwen-a8-*)", product_all},
    {"qwen38-gsq-rco-iq3s-v1", "fast:gsq-iq-q8transcode-v1",
     "dense/HC/PLE-proj/embd/head -> Q8_0 at load, small vectors/router -> F32; routed experts native IQ (FP32 dots)",
     gsq_all},
    {"qwen38-gguf-native-v1", "fast:gguf-native-q8transcode-v1",
     "as qwen38-gsq-rco-iq3s-v1 for any mix of decodable types (unqualified composite)", native_all}}};

inline weight_pack::Admission admit(std::span<const weight_pack::Tensor> tensors,std::string_view requested_arithmetic={}) {
    static constexpr std::array<weight_pack::TypePair, 1> paired{{{"_gate_exps", "_up_exps"}}};
    if(requested_arithmetic==gsq_a8_contract || requested_arithmetic==gsq_bf16_contract || requested_arithmetic==gsq_i8_turbo_contract) {
        const auto* decl=requested_arithmetic==gsq_a8_contract?&gsq_a8_pack:
                         requested_arithmetic==gsq_bf16_contract?&gsq_bf16_pack:&gsq_i8_turbo_pack;
        auto admission=weight_pack::admit(std::span<const weight_pack::Decl>(decl,1),tensors,paired);
        if(admission.pack) {
            bool gate=false,down=false;
            for(const auto& tensor:tensors) { gate|=tensor.name.find("_gate_exps")!=std::string_view::npos; down|=tensor.name.find("_down_exps")!=std::string_view::npos; }
            if(!gate || !down) { admission.pack=nullptr; admission.reason=std::string(requested_arithmetic)+" requires routed gate/up and down tensors"; }
        }
        return admission;
    }
    if(!requested_arithmetic.empty() && requested_arithmetic!="incumbent") {
        auto admission=weight_pack::admit({},tensors,paired);
        admission.reason="unsupported explicit Qwen expert arithmetic: "+std::string(requested_arithmetic);
        return admission;
    }
    return weight_pack::admit(family, tensors, paired);
}
// CUDA's driver and --print-effective-config share the merged tensor inventory and admission.
inline weight_pack::Admission admit_file(const gguf::FileInfo& info,std::string_view requested_arithmetic={}) {
    if (requested_arithmetic == moe_core::h32::version) return admit_cuda_h32(info);
    if (has_h32_experts(info) || info.find_metadata(moe_core::h32::metadata_key))
        return {nullptr, "CUDA H32 IQ4_NL experts require --profile turbo with the H32 pack route", 0, {}};
    std::vector<weight_pack::Tensor> v;
    v.reserve(info.tensors.size());
    for (const auto& t : info.tensors) v.push_back({t.name, t.ggml_type, t.dimensions});
    if (declares_qwen4_mixpack(info)) {
        auto admission = weight_pack::admit({}, v);
        admission.reason = "Qwen4 mixpack admission is currently HIP-only";
        return admission;
    }
    auto admission = admit(v,requested_arithmetic);
    // A file labelled with a PLE projection pack holds it, or no pack admits it (an unknown label is never run as
    // unlabelled bits). The tier rule of the label belongs to the route (ple_projection_refusal).
    if (const auto label = read_ple_projection_label(info); !label.refusal.empty()) {
        admission.pack = nullptr;
        admission.reason = label.refusal;
    }
    return admission;
}
// Header-only inventory of every part. The primary header declares the basis
// for the pack, including parts that omit duplicate metadata.
inline gguf::FileInfo read_model_inventory(const std::string& path) {
    gguf::FileInfo all;
    bool first = true;
    for (const auto& p : weight_pack::gguf_parts(path)) {
        auto part = gguf::read_file(p);
        if (first) {
            all.metadata = std::move(part.metadata);
            first = false;
        } else if (const auto* basis = part.find_metadata(moe_core::h32::metadata_key)) {
            const auto* primary = all.find_metadata(moe_core::h32::metadata_key);
            if (!primary || primary->type != basis->type || primary->string_value != basis->string_value)
                throw std::invalid_argument("split GGUF parts disagree on strix.expert_basis");
        }
        for (auto& t : part.tensors) all.tensors.push_back(std::move(t));
    }
    return all;
}
// The admission of a model path.
inline weight_pack::Admission admit_model(const std::string& path,std::string_view requested_arithmetic={}) {
    return admit_file(read_model_inventory(path),requested_arithmetic);
}
// The PLE projection label of a model path.
inline PleProjectionLabel read_model_ple_projection_label(const std::string& path) {
    return read_ple_projection_label(read_model_inventory(path));
}
using weight_pack::hex64;

}  // namespace strix::qwen_packs
