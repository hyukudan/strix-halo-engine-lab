// Described Qwen contracts: Qwen4-35B-A3B is the Flash Next operator graph with other dimensions (models/*.toml).
// Checks: (1) the Flash Next contract is unchanged; (2) the 35B-A3B contract equals its description and config;
// (3) layer cadence; (4) GGUF header resolution; (5) opt-in admission and receipt; (6) the registry select key.
#include "strix/described_admission.hpp"
#include "strix/model_contract.hpp"
#include "strix/model_description.hpp"
#include "strix/model_registry.hpp"
#include "strix/qwen_model_description.hpp"
#include "strix/qwen/model_geometry.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>

#if defined(_MSC_VER)
#include <crtdbg.h>
#endif

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}
template<class F> bool throws(F&& f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

using strix::ModelContract;
namespace qd = strix::qwen_description;
namespace gguf = strix::gguf;

gguf::MetadataEntry text(const std::string& key, const std::string& value) {
    gguf::MetadataEntry e; e.key = key; e.type = gguf::ValueType::string; e.string_value = value; return e;
}
gguf::MetadataEntry number(const std::string& key, std::uint64_t value) {
    gguf::MetadataEntry e; e.key = key; e.type = gguf::ValueType::uint32; e.unsigned_value = value; return e;
}
gguf::FileInfo header(const std::string& arch, std::uint64_t hidden, std::uint64_t layers) {
    gguf::FileInfo info;
    info.metadata = {text("general.architecture", arch), number(arch + ".embedding_length", hidden),
        number(arch + ".block_count", layers)};
    return info;
}

// The dimensions that differ, and every semantic flag that must not.
bool same_semantics(const ModelContract& a, const ModelContract& b) {
    return a.rms_norm_epsilon == b.rms_norm_epsilon && a.rope_theta == b.rope_theta &&
        a.partial_rotary_factor == b.partial_rotary_factor && a.rotary_dim() == b.rotary_dim() &&
        a.gdn_qk_l2_epsilon == b.gdn_qk_l2_epsilon && a.gdn_output_gate_sigmoid == b.gdn_output_gate_sigmoid &&
        a.gdn_qk_l2norm == b.gdn_qk_l2norm && a.gdn_conv_silu == b.gdn_conv_silu &&
        a.norm_topk_probability == b.norm_topk_probability && a.recurrent_state == b.recurrent_state &&
        a.attention_kv_storage == b.attention_kv_storage && a.head_dim == b.head_dim && a.kv_heads == b.kv_heads &&
        a.vocab_size == b.vocab_size && a.indexer_n_heads == b.indexer_n_heads &&
        a.indexer_head_dim == b.indexer_head_dim && a.indexer_budget == b.indexer_budget &&
        a.indexer_compress_ratio == b.indexer_compress_ratio && a.hc_count == b.hc_count &&
        a.gdn_key_heads == b.gdn_key_heads && a.gdn_key_head_dim == b.gdn_key_head_dim &&
        a.gdn_value_head_dim == b.gdn_value_head_dim && a.gdn_conv_kernel == b.gdn_conv_kernel &&
        a.full_attention_interval == b.full_attention_interval && a.ple_layer_1based == b.ple_layer_1based &&
        a.ple_conv_kernel_size == b.ple_conv_kernel_size && a.ngram_size == b.ngram_size &&
        a.heads_per_ngram == b.heads_per_ngram && a.ngram_hash_seed == b.ngram_hash_seed &&
        a.ple_eos_token_id == b.ple_eos_token_id && a.mtp_full_attention_layers == b.mtp_full_attention_layers &&
        a.mtp_use_dedicated_embeddings == b.mtp_use_dedicated_embeddings &&
        a.mtp_hidden_state_source_layer_explicit == b.mtp_hidden_state_source_layer_explicit;
}

void flash_next_unchanged() {
    const auto f = ModelContract::qwen38_flash_next();
    const ModelContract defaults{};
    check(f.is_qwen38_flash_next() && f.name == "qwen3.8-flash-next" && f.gguf_architecture == "qwen4exp" &&
          f.source_pack == "Q4_K_XL", "flash next identity");
    check(f.hidden_size == 2560 && f.hidden_layers == 48 && f.attention_heads == 24 && f.gdn_value_heads == 48 &&
          f.hc_lowrank == 320 && f.num_experts == 512 && f.num_experts_per_token == 10 &&
          f.moe_intermediate_size == 640 && f.ple_head_dim() == 160 && f.max_position_embeddings == 262144,
          "flash next dimensions are the previous literals");
    check(same_semantics(f, defaults) && f.hidden_size == defaults.hidden_size, "factory = default contract");
    check(ModelContract::described_qwen_contracts().front().is_qwen38_flash_next(), "flash next is the first row");
}

void qwen4_contract(const std::string& root) {
    const auto q = ModelContract::qwen4_35b_a3b();
    const auto f = ModelContract::qwen38_flash_next();
    check(q.validate().empty(), "qwen4 contract validates: " + q.validate());
    check(q.name == "qwen4-35b-a3b" && !q.is_qwen38_flash_next() && q.source_pack == "Q8_0", "qwen4 identity");
    // wave4/qwen4/watch/state/Qwen_Qwen4-35B-A3B.849378c8db0d.config.json text_config.
    check(q.hidden_size == 2048 && q.hidden_layers == 40 && q.gdn_layers == 30 && q.full_attention_layers == 10 &&
          q.attention_heads == 16 && q.kv_heads == 2 && q.head_dim == 256 && q.gdn_value_heads == 32 &&
          q.hc_lowrank == 256 && q.num_experts == 256 && q.num_experts_per_token == 8 &&
          q.moe_intermediate_size == 512 && q.shared_expert_intermediate_size == 512 && q.ple_embed_dim == 2048 &&
          q.ngram_vocab_size_base == 10'000'000 && q.ngram_vocab_divisor == 512 &&
          q.max_position_embeddings == 1'048'576, "qwen4 dimensions equal the published config");
    check(q.ple_head_count() == 16 && q.ple_head_dim() == 128, "qwen4 PLE heads 16 x 128");
    check(same_semantics(q, f), "qwen4 shares every Flash Next semantic flag and the fixed dimensions");
    check(ModelContract::described_qwen_contract("qwen4-35b-a3b").has_value() &&
          !ModelContract::described_qwen_contract("qwen9").has_value(), "described lookup by name");

    const auto file = strix::model_description::load(root + "/models/qwen4-35b-a3b.toml");
    const auto read = qd::contract_from_description(file);
    check(read.name == q.name && read.hidden_size == q.hidden_size && read.hidden_layers == q.hidden_layers &&
          read.num_experts == q.num_experts && read.hc_lowrank == q.hc_lowrank &&
          read.ple_embed_dim == q.ple_embed_dim && read.max_position_embeddings == q.max_position_embeddings &&
          same_semantics(read, q), "description reads back the generated contract");
    check(!throws([&] { qd::assert_matches(q, file); }), "qwen4 description matches its contract");
    check(throws([&] { qd::assert_matches(f, file); }), "flash next contract refuses the qwen4 description");
    check(qd::described_contract(file).name == q.name, "description names its contract");
    const auto flash_file = strix::model_description::load(root + "/models/qwen3.8-flash-next.toml");
    check(!throws([&] { qd::assert_matches(f, flash_file); }), "flash next description still matches");
    check(throws([&] { qd::assert_matches(q, flash_file); }), "qwen4 contract refuses the flash next description");

    const auto graph = qd::graph_template(file);
    bool cadence = graph.layers.size() == 40;
    std::size_t qsa = 0, ple = 0;
    for (const auto& l : graph.layers) {
        const bool want_qsa = (l.index + 1) % 4 == 0;
        cadence = cadence && (l.attention == qd::AttentionKind::qsa) == want_qsa && l.ple == (l.index == 1);
        if (l.attention == qd::AttentionKind::qsa) ++qsa;
        if (l.ple) ++ple;
    }
    check(cadence && qsa == 10 && ple == 1, "qwen4 graph: gdn,gdn,gdn,qsa x10, PLE at layer 2");
}

void gguf_resolution() {
    const auto q = ModelContract::qwen4_35b_a3b();
    check(qd::resolve_gguf_contract(header("qwen4exp", 2560, 48)).is_qwen38_flash_next(), "qwen4exp -> flash next");
    check(qd::resolve_gguf_contract(gguf::FileInfo{}).is_qwen38_flash_next(), "no architecture -> flash next");
    check(qd::resolve_gguf_contract(header("llama", 4096, 32)).is_qwen38_flash_next(),
          "undescribed architecture -> flash next (its GGUF check refuses it)");
    const auto r = qd::resolve_gguf_contract(header(std::string(q.gguf_architecture), 2048, 40));
    check(r.name == q.name, "qwen4 architecture -> qwen4 contract");
    // The shipped packs share the converter name qwen4exp (MTP Q8_0 header: embedding_length 2048, block_count 41).
    check(q.gguf_architecture == "qwen4exp", "qwen4 pack architecture is qwen4exp");
    check(qd::resolve_gguf_contract(header("qwen4exp", 2048, 41)).name == q.name, "MTP pack (40 + 1 blocks) -> qwen4");
    check(qd::resolve_gguf_contract(header("qwen4exp", 2560, 49)).is_qwen38_flash_next(), "flash next + MTP -> flash");
    check(!throws([&] { (void)qd::assert_gguf_matches(r, header(std::string(q.gguf_architecture), 2048, 40)); }),
          "qwen4 header matches its contract");
    check(throws([&] {
        (void)qd::assert_gguf_matches(ModelContract::qwen38_flash_next(),
            header(std::string(q.gguf_architecture), 2048, 40));
    }), "flash next contract still refuses a qwen4 header");
    check(throws([&] { (void)qd::assert_gguf_matches(r, header(std::string(q.gguf_architecture), 2560, 40)); }),
          "qwen4 contract refuses a wrong width");
}

// HIP (described contracts) and CUDA (qwen_exp shapes) select through one geometry table: every row has its contract
// with the same architecture, width and depth, and the resolver returns the row the shared selector picks.
void shared_geometry() {
    const auto contracts = ModelContract::described_qwen_contracts();
    check(contracts.size() == std::size(strix::qwen::kGeometries), "one geometry row per described contract");
    for (const auto& g : strix::qwen::kGeometries) {
        const auto c = ModelContract::described_qwen_contract(g.name);
        check(c.has_value(), "geometry row without a described contract");
        check(c->gguf_architecture == g.architecture && c->hidden_size == g.hidden && c->hidden_layers == g.layers &&
                  c->mtp_full_attention_layers == 1U,
              "contract and geometry row disagree on architecture / width / depth / MTP block");
        const std::string arch(g.architecture);
        for (const std::uint64_t blocks : {std::uint64_t{g.layers}, std::uint64_t{g.layers} + 1U}) {
            check(strix::qwen::select_geometry(g.architecture, g.hidden, blocks) == &g, "shared selector row");
            check(qd::resolve_gguf_contract(header(arch, g.hidden, blocks)).name == g.name,
                  "HIP resolver follows the shared selector");
        }
    }
    check(strix::qwen::select_geometry("qwen4exp", 2048, 48) == nullptr, "width of one model, depth of another");
    check(strix::qwen::select_geometry("qwen4exp", std::nullopt, std::nullopt) == &strix::qwen::kGeometries[0],
          "absent width and depth keep the first row of the architecture");
}

void native_positions() {
    for (const auto& model : ModelContract::described_qwen_contracts()) {
        const std::string arch(model.gguf_architecture);
        const auto key = arch + ".";
        auto file = header(arch, model.hidden_size, model.hidden_layers);
        file.metadata.push_back(number(key + "context_length", model.max_position_embeddings));
        file.metadata.push_back(number(key + "rope.dimension_count", model.rotary_dim()));
        gguf::MetadataEntry theta;
        theta.key = key + "rope.freq_base";
        theta.type = gguf::ValueType::float32;
        theta.floating_value = model.rope_theta;
        file.metadata.push_back(theta);
        check(qd::verified_native_positions(file) == model.max_position_embeddings, "native length from contract");
        for (auto it = file.metadata.begin(); it != file.metadata.end(); ++it) {
            auto missing = file;
            missing.metadata.erase(missing.metadata.begin() + (it - file.metadata.begin()));
            check(throws([&] { (void)qd::verified_native_positions(missing); }), "missing " + it->key);
            auto wrong = file;
            auto& field = wrong.metadata.at(static_cast<std::size_t>(it - file.metadata.begin()));
            if (field.unsigned_value) ++*field.unsigned_value;
            if (field.string_value) field.string_value = "other";
            if (field.floating_value) field.floating_value = 1.0;
            check(throws([&] { (void)qd::verified_native_positions(wrong); }), "mismatched " + it->key);
        }
        file.metadata[2] = number(key + "block_count", model.hidden_layers + model.mtp_full_attention_layers);
        file.metadata.push_back(number(key + "nextn_predict_layers", model.mtp_full_attention_layers));
        check(qd::verified_native_positions(file) == model.max_position_embeddings, "MTP pack includes extra blocks");
        file.metadata.push_back(text(key + "rope.scaling.type", "none"));
        check(qd::verified_native_positions(file) == model.max_position_embeddings, "explicitly unscaled pack");
        file.metadata.back().string_value = "yarn";
        check(throws([&] { (void)qd::verified_native_positions(file); }), "unsupported scaling");
        for (const auto* suffix : {"rope.scaling.factor", "rope.scale_linear"}) {
            file.metadata.back() = theta;
            file.metadata.back().key = key + suffix;
            file.metadata.back().floating_value = 2.0;
            check(throws([&] { (void)qd::verified_native_positions(file); }), "scaled native positions");
        }
    }
}

void admission() {
    const auto q = ModelContract::qwen4_35b_a3b();
    const auto f = ModelContract::qwen38_flash_next();
    check(strix::admit_described_qwen_contract(f, nullptr).empty(), "flash next needs no switch");
    // Qwen4 is on the HIP default list: no switch, an empty switch or an unrelated list all admit it.
    check(strix::hip_described_model_default_admitted("qwen4-35b-a3b") &&
          !strix::hip_described_model_default_admitted("qwen4") &&
          !strix::hip_described_model_default_admitted("qwen3.8-flash-next"), "HIP default list is exact names");
    check(strix::admit_described_qwen_contract(q, nullptr).empty(), "qwen4 needs no switch");
    check(strix::admit_described_qwen_contract(q, "").empty(), "empty switch still admits qwen4");
    check(strix::admit_described_qwen_contract(q, "other").empty(), "an unrelated list still admits qwen4");
    check(strix::admit_described_qwen_contract(q, "qwen4-35b-a3b").empty(), "the earlier switch value still admits");
    // A described contract outside the default list keeps the opt-in switch (exact name, comma list).
    auto other = q;
    other.name = "qwen-described-x";
    const auto refusal = strix::admit_described_qwen_contract(other, nullptr);
    check(refusal.find("STRIX_QWEN_DESCRIBED_MODELS=qwen-described-x") != std::string::npos, "unlisted names the switch");
    check(!strix::admit_described_qwen_contract(other, "").empty(), "empty switch refuses an unlisted contract");
    check(!strix::admit_described_qwen_contract(other, "qwen-described").empty(), "prefix does not admit");
    check(strix::admit_described_qwen_contract(other, "qwen-described-x").empty(), "switch admits");
    check(strix::admit_described_qwen_contract(other, "other,qwen-described-x").empty(), "comma list admits");
    check(strix::described_qwen_contract_receipt(other).find("unqualified (opt-in)") != std::string::npos,
          "an unlisted contract's receipt states the opt-in");
    // The CUDA rule is unchanged: the switch only.
    check(!strix::described_model_admitted("qwen4-35b-a3b", nullptr) &&
          strix::described_model_admitted("qwen4-35b-a3b", "qwen4-35b-a3b"), "CUDA keeps the explicit switch");
    const auto receipt = strix::described_qwen_contract_receipt(q);
    check(receipt.find("qwen4-35b-a3b") != std::string::npos && receipt.find("hidden 2048") != std::string::npos &&
          receipt.find("experts 256 top_k 8") != std::string::npos && receipt.find("admitted (default)") != std::string::npos,
          "receipt states name, dimensions and admission: " + receipt);
}

bool contracts_equal(const ModelContract& a, const ModelContract& b) {
    return a.name == b.name && a.gguf_architecture == b.gguf_architecture && a.source_pack == b.source_pack &&
        a.fast_gate_v2 == b.fast_gate_v2 && a.fast_gate_v2_prompt == b.fast_gate_v2_prompt &&
        a.fast_gate_v2_a8_envelope == b.fast_gate_v2_a8_envelope &&
        a.turbo_decode_iu4_gate == b.turbo_decode_iu4_gate &&
        std::equal(a.turbo_decode_iu4_packs.begin(), a.turbo_decode_iu4_packs.end(),
                   b.turbo_decode_iu4_packs.begin(), b.turbo_decode_iu4_packs.end()) &&
        a.vocab_size == b.vocab_size && a.hidden_size == b.hidden_size &&
        a.max_position_embeddings == b.max_position_embeddings && a.hidden_layers == b.hidden_layers &&
        a.full_attention_interval == b.full_attention_interval && a.ple_layer_1based == b.ple_layer_1based &&
        a.ple_embed_dim == b.ple_embed_dim && a.ple_conv_kernel_size == b.ple_conv_kernel_size &&
        a.ngram_size == b.ngram_size && a.heads_per_ngram == b.heads_per_ngram &&
        a.ngram_vocab_size_base == b.ngram_vocab_size_base && a.ngram_vocab_divisor == b.ngram_vocab_divisor &&
        a.ngram_hash_seed == b.ngram_hash_seed && a.ple_eos_token_id == b.ple_eos_token_id &&
        a.hc_count == b.hc_count && a.hc_lowrank == b.hc_lowrank &&
        a.full_attention_layers == b.full_attention_layers && a.gdn_layers == b.gdn_layers &&
        a.attention_heads == b.attention_heads && a.kv_heads == b.kv_heads && a.head_dim == b.head_dim &&
        a.mtp_full_attention_layers == b.mtp_full_attention_layers &&
        a.mtp_use_dedicated_embeddings == b.mtp_use_dedicated_embeddings &&
        a.mtp_hidden_state_source_layer_explicit == b.mtp_hidden_state_source_layer_explicit &&
        a.gdn_key_heads == b.gdn_key_heads && a.gdn_key_head_dim == b.gdn_key_head_dim &&
        a.gdn_value_heads == b.gdn_value_heads && a.gdn_value_head_dim == b.gdn_value_head_dim &&
        a.gdn_conv_kernel == b.gdn_conv_kernel && a.indexer_n_heads == b.indexer_n_heads &&
        a.indexer_kv_heads == b.indexer_kv_heads && a.indexer_head_dim == b.indexer_head_dim &&
        a.indexer_budget == b.indexer_budget && a.indexer_compress_ratio == b.indexer_compress_ratio &&
        a.partial_rotary_factor == b.partial_rotary_factor && a.rope_theta == b.rope_theta &&
        a.moe_intermediate_size == b.moe_intermediate_size &&
        a.shared_expert_intermediate_size == b.shared_expert_intermediate_size &&
        a.num_experts == b.num_experts && a.num_experts_per_token == b.num_experts_per_token &&
        a.rms_norm_epsilon == b.rms_norm_epsilon && a.norm_topk_probability == b.norm_topk_probability &&
        a.gdn_output_gate_sigmoid == b.gdn_output_gate_sigmoid && a.gdn_qk_l2norm == b.gdn_qk_l2norm &&
        a.gdn_qk_l2_epsilon == b.gdn_qk_l2_epsilon && a.gdn_conv_silu == b.gdn_conv_silu &&
        a.bytes_bf16 == b.bytes_bf16 && a.bytes_fp32 == b.bytes_fp32 &&
        a.recurrent_state == b.recurrent_state && a.recurrent_state_cadence == b.recurrent_state_cadence &&
        a.attention_kv_storage == b.attention_kv_storage && a.qwen_rotary_table == b.qwen_rotary_table;
}

void descriptor_factory_and_synthetic_size() {
    // (a) Every existing Qwen contract built via descriptor table matches its previous values bit-for-bit.
    const auto descriptors = ModelContract::described_qwen_descriptors();
    const auto contracts = ModelContract::described_qwen_contracts();
    check(descriptors.size() == contracts.size() && descriptors.size() == 2U,
          "descriptor table matches described_qwen_contracts");
    for (std::size_t i = 0; i < descriptors.size(); ++i) {
        const auto from_desc = ModelContract::from_qwen_descriptor(descriptors[i]);
        check(contracts_equal(from_desc, contracts[i]), "from_qwen_descriptor equals described_qwen_contracts row");
        const auto looked_up = ModelContract::described_qwen_contract(descriptors[i].name);
        check(looked_up.has_value() && contracts_equal(from_desc, *looked_up),
              "described_qwen_contract lookup equals from_qwen_descriptor");
    }

    const auto flash = ModelContract::qwen38_flash_next();
    ModelContract expected_flash{};
    expected_flash.recurrent_state = flash.recurrent_state;
    expected_flash.recurrent_state_cadence = flash.recurrent_state_cadence;
    check(contracts_equal(flash, expected_flash), "flash next from descriptor is bit-identical to previous defaults");

    const auto qwen4 = ModelContract::qwen4_35b_a3b();
    check(contracts_equal(qwen4, ModelContract::from_qwen_descriptor(descriptors[1])),
          "qwen4_35b_a3b matches descriptor row 1");
    check(qwen4.fast_gate_v2 == "k-gatev2-q4k-l2048-r120-v1" &&
          qwen4.fast_gate_v2_prompt == "gatev2-ud-q4kxl-l2048-r120-v1" &&
          qwen4.fast_gate_v2_a8_envelope == "gatev2-q4k-a8env-l2048-r120-v1" &&
          qwen4.turbo_decode_iu4_gate == "gatev2-iu4r-h256-ldlq-q4k-l2048-r120-v1" &&
          qwen4.turbo_decode_iu4_packs.size() == 2U,
          "qwen4 gate receipts preserved bit-identically");

    // (b) A synthetic new Qwen size can be instantiated purely from QwenContractDescriptor with zero new C++ factory code.
    static constexpr std::array<std::string_view, 1> kSyntheticPacks = {
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    };
    strix::QwenContractDescriptor synth_desc;
    synth_desc.name = "qwen4-70b-a6b-synthetic";
    synth_desc.gguf_architecture = "qwen4exp";
    synth_desc.source_pack = "Q6_K";
    synth_desc.fast_gate_v2 = "gatev2-synthetic-v1";
    synth_desc.turbo_decode_iu4_packs = kSyntheticPacks;
    synth_desc.hidden_size = 3072;
    synth_desc.max_position_embeddings = 524288;
    synth_desc.hidden_layers = 56;
    synth_desc.full_attention_interval = 4;
    synth_desc.full_attention_layers = 14;
    synth_desc.gdn_layers = 42;
    synth_desc.attention_heads = 24;
    synth_desc.kv_heads = 4;
    synth_desc.gdn_value_heads = 64;
    synth_desc.hc_lowrank = 384;
    synth_desc.moe_intermediate_size = 768;
    synth_desc.shared_expert_intermediate_size = 768;
    synth_desc.num_experts = 384;
    synth_desc.num_experts_per_token = 12;
    synth_desc.ple_embed_dim = 3072;
    synth_desc.ngram_vocab_size_base = 16'000'000;
    synth_desc.ngram_vocab_divisor = 256;

    const auto synth = ModelContract::from_qwen_descriptor(synth_desc);
    check(synth.validate().empty(), "synthetic Qwen contract validates: " + synth.validate());
    check(synth.name == "qwen4-70b-a6b-synthetic" && !synth.is_qwen38_flash_next() &&
          synth.source_pack == "Q6_K" && synth.fast_gate_v2 == "gatev2-synthetic-v1" &&
          synth.turbo_decode_iu4_packs.size() == 1U &&
          synth.turbo_decode_iu4_packs[0] == kSyntheticPacks[0],
          "synthetic identity and gates bound from descriptor");
    check(synth.hidden_size == 3072 && synth.hidden_layers == 56 && synth.full_attention_layers == 14 &&
          synth.gdn_layers == 42 && synth.attention_heads == 24 && synth.kv_heads == 4 &&
          synth.gdn_value_heads == 64 && synth.hc_lowrank == 384 && synth.num_experts == 384 &&
          synth.num_experts_per_token == 12 && synth.moe_intermediate_size == 768 &&
          synth.shared_expert_intermediate_size == 768 && synth.ple_embed_dim == 3072 &&
          synth.ple_head_count() == 16 && synth.ple_head_dim() == 192 &&
          synth.max_position_embeddings == 524288 && synth.rotary_dim() == 64,
          "synthetic geometry and derived dimensions match descriptor");
    check(synth.recurrent_state == flash.recurrent_state &&
          synth.recurrent_state_cadence == flash.recurrent_state_cadence,
          "synthetic contract inherits runtime recurrent-state policy");
    const auto synth_graph = qd::graph_template(synth);
    check(synth_graph.layers.size() == 56U, "synthetic contract builds 56-layer graph template");
    check(!strix::admit_described_qwen_contract(synth, nullptr).empty() &&
          strix::admit_described_qwen_contract(synth, "qwen4-70b-a6b-synthetic").empty(),
          "synthetic contract follows opt-in admission");
    const auto synth_receipt = strix::described_qwen_contract_receipt(synth);
    check(synth_receipt.find("qwen4-70b-a6b-synthetic") != std::string::npos &&
          synth_receipt.find("hidden 3072") != std::string::npos &&
          synth_receipt.find("layers 56 (gdn 42 qsa 14)") != std::string::npos,
          "synthetic contract formats receipt: " + synth_receipt);
}

void registry_select(const std::string& root) {
    const auto entries = strix::model_registry::load(root + "/models/registry.toml");
    int qwen_alias = 0;
    bool row = false;
    for (const auto& e : entries) {
        if (e.family == "qwen" && e.select != "exact") ++qwen_alias;
        if (e.name == "qwen4-35b-a3b") row = e.select == "exact" && e.family == "qwen";
    }
    check(row, "qwen4 row: family qwen, select exact");
    check(qwen_alias == 1, "the qwen family alias still resolves one row (flash next)");
    check(strix::model_registry::check(entries, root).empty(), "registry check passes");
    check(throws([] {
        (void)strix::model_registry::parse(strix::model_description::parse(
            "schema = \"strix-registry/v1\"\n[models.x]\nname = \"x\"\ndescription = \"models/x.toml\"\n"
            "family = \"qwen\"\nselect = \"first\"\ndefaults = [\"a\"]\napps = [\"b\"]\n"));
    }), "select accepts only exact");
}
} // namespace

int main(int argc, char** argv) {
#if defined(_MSC_VER)
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
#endif
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s SOURCE_DIR\n", argv[0]);
        return 2;
    }
    const std::string root = argv[1];
    try {
        flash_next_unchanged();
        qwen4_contract(root);
        gguf_resolution();
        shared_geometry();
        native_positions();
        admission();
        descriptor_factory_and_synthetic_size();
        registry_select(root);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: unexpected exception: %s\n", e.what());
        return 1;
    }
    if (failures) return 1;
    std::printf("qwen described contracts: PASS\n");
    return 0;
}
