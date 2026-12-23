#include "strix/model_contract.hpp"

#include "strix/described_admission.hpp"

#include "strix/model/bind.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/recurrent_state_policy.hpp"

#include <cmath>
#include <iterator>

namespace strix {
namespace {

constexpr AttentionKvStorage parse_qwen_kv_storage(std::string_view word) {
    if (word == "bf16") return AttentionKvStorage::bf16;
    if (word == "int8_token") return AttentionKvStorage::int8_token;
    model::detail::model_constant_does_not_fit_its_type();
    return AttentionKvStorage::bf16;
}

struct QwenGateReceipts {
    std::string_view fast_v2{};
    std::string_view fast_v2_prompt{};
    std::string_view fast_v2_a8_envelope{};
    std::string_view turbo_decode_iu4{};
    std::span<const std::string_view> turbo_decode_iu4_packs{};
};

#define STRIX_QWEN_GATE_RECEIPTS(GATES_NS)                                                                           \
    QwenGateReceipts{                                                                                                \
        GATES_NS::fast_v2,                                                                                           \
        GATES_NS::fast_v2_prompt,                                                                                    \
        GATES_NS::fast_v2_a8_envelope,                                                                               \
        GATES_NS::turbo_decode_iu4,                                                                                  \
        GATES_NS::turbo_decode_iu4_packs,                                                                            \
    }

#define STRIX_QWEN_CONTRACT_DESCRIPTOR(NS, GATES)                                                                    \
    QwenContractDescriptor{                                                                                          \
        .name = NS::name,                                                                                            \
        .gguf_architecture = NS::source::architecture,                                                               \
        .source_pack = NS::source::pack,                                                                             \
        .fast_gate_v2 = (GATES).fast_v2,                                                                             \
        .fast_gate_v2_prompt = (GATES).fast_v2_prompt,                                                               \
        .fast_gate_v2_a8_envelope = (GATES).fast_v2_a8_envelope,                                                     \
        .turbo_decode_iu4_gate = (GATES).turbo_decode_iu4,                                                           \
        .turbo_decode_iu4_packs = (GATES).turbo_decode_iu4_packs,                                                    \
        .vocab_size = ::strix::model::narrow<std::uint64_t>(NS::dims::vocab),                                        \
        .hidden_size = ::strix::model::narrow<std::uint64_t>(NS::dims::hidden),                                      \
        .max_position_embeddings = ::strix::model::narrow<std::uint64_t>(NS::dims::max_context),                     \
        .hidden_layers = ::strix::model::narrow<std::uint64_t>(NS::dims::layers),                                    \
        .full_attention_interval = ::strix::model::narrow<std::uint64_t>(NS::attention::full_interval),              \
        .full_attention_layers = ::strix::model::narrow<std::uint64_t>(NS::attention::qsa_layers),                   \
        .gdn_layers = ::strix::model::narrow<std::uint64_t>(NS::attention::gdn_layers),                              \
        .attention_heads = ::strix::model::narrow<std::uint64_t>(NS::dims::n_heads),                                 \
        .kv_heads = ::strix::model::narrow<std::uint64_t>(NS::dims::n_kv_heads),                                     \
        .head_dim = ::strix::model::narrow<std::uint64_t>(NS::dims::head_dim),                                       \
        .gdn_key_heads = ::strix::model::narrow<std::uint64_t>(NS::gdn::key_heads),                                  \
        .gdn_key_head_dim = ::strix::model::narrow<std::uint64_t>(NS::gdn::key_head_dim),                            \
        .gdn_value_heads = ::strix::model::narrow<std::uint64_t>(NS::gdn::value_heads),                              \
        .gdn_value_head_dim = ::strix::model::narrow<std::uint64_t>(NS::gdn::value_head_dim),                        \
        .gdn_conv_kernel = ::strix::model::narrow<std::uint64_t>(NS::gdn::conv_kernel),                              \
        .indexer_n_heads = ::strix::model::narrow<std::uint64_t>(NS::indexer::n_heads),                              \
        .indexer_kv_heads = ::strix::model::narrow<std::uint64_t>(NS::indexer::kv_heads),                            \
        .indexer_head_dim = ::strix::model::narrow<std::uint64_t>(NS::indexer::head_dim),                            \
        .indexer_budget = ::strix::model::narrow<std::uint64_t>(NS::indexer::budget),                                \
        .indexer_compress_ratio = ::strix::model::narrow<std::uint64_t>(NS::indexer::compress_ratio),                \
        .moe_intermediate_size = ::strix::model::narrow<std::uint64_t>(NS::moe::intermediate),                       \
        .shared_expert_intermediate_size = ::strix::model::narrow<std::uint64_t>(NS::moe::shared_intermediate),      \
        .num_experts = ::strix::model::narrow<std::uint64_t>(NS::moe::experts),                                      \
        .num_experts_per_token = ::strix::model::narrow<std::uint64_t>(NS::moe::top_k),                              \
        .ple_layer_1based = ::strix::model::narrow<std::uint64_t>(NS::ple::layer_1based),                            \
        .ple_embed_dim = ::strix::model::narrow<std::uint64_t>(NS::ple::embed_dim),                                  \
        .ple_conv_kernel_size = ::strix::model::narrow<std::uint64_t>(NS::ple::conv_kernel_size),                    \
        .ngram_size = ::strix::model::narrow<std::uint64_t>(NS::ple::ngram_size),                                    \
        .heads_per_ngram = ::strix::model::narrow<std::uint64_t>(NS::ple::heads_per_ngram),                          \
        .ngram_vocab_size_base = ::strix::model::narrow<std::uint64_t>(NS::ple::ngram_vocab_size_base),              \
        .ngram_vocab_divisor = ::strix::model::narrow<std::uint64_t>(NS::ple::ngram_vocab_divisor),                  \
        .ngram_hash_seed = ::strix::model::narrow<std::uint64_t>(NS::ple::ngram_hash_seed),                          \
        .ple_eos_token_id = ::strix::model::narrow<std::uint64_t>(NS::ple::eos_token_id),                            \
        .hc_count = ::strix::model::narrow<std::uint64_t>(NS::hc::count),                                            \
        .hc_lowrank = ::strix::model::narrow<std::uint64_t>(NS::hc::lowrank),                                        \
        .mtp_full_attention_layers = ::strix::model::narrow<std::uint64_t>(NS::mtp::full_attention_layers),          \
        .mtp_use_dedicated_embeddings = NS::mtp::use_dedicated_embeddings,                                           \
        .mtp_hidden_state_source_layer_explicit = NS::mtp::hidden_state_source_layer_explicit,                       \
        .partial_rotary_factor = ::strix::model::exact_float(NS::rope::partial),                                     \
        .rope_theta = ::strix::model::exact_float(NS::rope::theta),                                                  \
        .rms_norm_epsilon = ::strix::model::nearest_float(NS::norm::rms_epsilon),                                    \
        .norm_topk_probability = NS::moe::norm_topk_probability,                                                     \
        .gdn_output_gate_sigmoid = NS::gdn::output_gate_sigmoid,                                                     \
        .gdn_qk_l2norm = NS::gdn::qk_l2norm,                                                                         \
        .gdn_qk_l2_epsilon = ::strix::model::nearest_float(NS::gdn::qk_l2_epsilon),                                  \
        .gdn_conv_silu = NS::gdn::conv_silu,                                                                         \
        .bytes_bf16 = ::strix::model::narrow<std::uint64_t>(NS::storage::bytes_bf16),                                \
        .bytes_fp32 = ::strix::model::narrow<std::uint64_t>(NS::storage::bytes_fp32),                                \
        .attention_kv_storage = parse_qwen_kv_storage(NS::storage::attention_kv),                                    \
    }

// Single descriptor table for all compiled Qwen contracts (Flash Next first, then other described sizes).
// Adding a new Qwen size requires only its models/<name>.toml + generated model_data header and one table row here.
constexpr QwenContractDescriptor kDescribedQwenDescriptors[] = {
    STRIX_QWEN_CONTRACT_DESCRIPTOR(::strix::model_data::qwen3_8_flash_next, QwenGateReceipts{}),
    STRIX_QWEN_CONTRACT_DESCRIPTOR(::strix::model_data::qwen4_35b_a3b,
                                   STRIX_QWEN_GATE_RECEIPTS(::strix::model_data::qwen4_35b_a3b::gates)),
};

#undef STRIX_QWEN_CONTRACT_DESCRIPTOR
#undef STRIX_QWEN_GATE_RECEIPTS

static_assert(kDescribedQwenDescriptors[0].rms_norm_epsilon == 1e-6F);
static_assert(kDescribedQwenDescriptors[0].gdn_qk_l2_epsilon == 1e-6F);
static_assert(kDescribedQwenDescriptors[1].rms_norm_epsilon == 1e-6F);
static_assert(kDescribedQwenDescriptors[1].gdn_qk_l2_epsilon == 1e-6F);

}  // namespace

ModelContract ModelContract::from_qwen_descriptor(const QwenContractDescriptor& d) {
    ModelContract m;
    m.name = d.name;
    m.gguf_architecture = d.gguf_architecture;
    m.source_pack = d.source_pack;
    m.fast_gate_v2 = d.fast_gate_v2;
    m.fast_gate_v2_prompt = d.fast_gate_v2_prompt;
    m.fast_gate_v2_a8_envelope = d.fast_gate_v2_a8_envelope;
    m.turbo_decode_iu4_gate = d.turbo_decode_iu4_gate;
    m.turbo_decode_iu4_packs = d.turbo_decode_iu4_packs;
    m.vocab_size = d.vocab_size;
    m.hidden_size = d.hidden_size;
    m.max_position_embeddings = d.max_position_embeddings;
    m.hidden_layers = d.hidden_layers;
    m.full_attention_interval = d.full_attention_interval;
    m.ple_layer_1based = d.ple_layer_1based;
    m.ple_embed_dim = d.ple_embed_dim;
    m.ple_conv_kernel_size = d.ple_conv_kernel_size;
    m.ngram_size = d.ngram_size;
    m.heads_per_ngram = d.heads_per_ngram;
    m.ngram_vocab_size_base = d.ngram_vocab_size_base;
    m.ngram_vocab_divisor = d.ngram_vocab_divisor;
    m.ngram_hash_seed = d.ngram_hash_seed;
    m.ple_eos_token_id = d.ple_eos_token_id;
    m.hc_count = d.hc_count;
    m.hc_lowrank = d.hc_lowrank;
    m.full_attention_layers = d.full_attention_layers;
    m.gdn_layers = d.gdn_layers;
    m.attention_heads = d.attention_heads;
    m.kv_heads = d.kv_heads;
    m.head_dim = d.head_dim;
    m.mtp_full_attention_layers = d.mtp_full_attention_layers;
    m.mtp_use_dedicated_embeddings = d.mtp_use_dedicated_embeddings;
    m.mtp_hidden_state_source_layer_explicit = d.mtp_hidden_state_source_layer_explicit;
    m.gdn_key_heads = d.gdn_key_heads;
    m.gdn_key_head_dim = d.gdn_key_head_dim;
    m.gdn_value_heads = d.gdn_value_heads;
    m.gdn_value_head_dim = d.gdn_value_head_dim;
    m.gdn_conv_kernel = d.gdn_conv_kernel;
    m.indexer_n_heads = d.indexer_n_heads;
    m.indexer_kv_heads = d.indexer_kv_heads;
    m.indexer_head_dim = d.indexer_head_dim;
    m.indexer_budget = d.indexer_budget;
    m.indexer_compress_ratio = d.indexer_compress_ratio;
    m.partial_rotary_factor = d.partial_rotary_factor;
    m.rope_theta = d.rope_theta;
    m.moe_intermediate_size = d.moe_intermediate_size;
    m.shared_expert_intermediate_size = d.shared_expert_intermediate_size;
    m.num_experts = d.num_experts;
    m.num_experts_per_token = d.num_experts_per_token;
    m.rms_norm_epsilon = d.rms_norm_epsilon;
    m.norm_topk_probability = d.norm_topk_probability;
    m.gdn_output_gate_sigmoid = d.gdn_output_gate_sigmoid;
    m.gdn_qk_l2norm = d.gdn_qk_l2norm;
    m.gdn_qk_l2_epsilon = d.gdn_qk_l2_epsilon;
    m.gdn_conv_silu = d.gdn_conv_silu;
    m.bytes_bf16 = d.bytes_bf16;
    m.bytes_fp32 = d.bytes_fp32;
    m.recurrent_state = recurrent_state_policy().type;  // STRIX_RECURRENT_STATE: the one resolver, read at plan time
    m.recurrent_state_cadence = recurrent_state_policy().cadence;  // STRIX_RECURRENT_STATE_ACCUM, same resolver
    m.attention_kv_storage = d.attention_kv_storage;
    return m;
}

std::span<const QwenContractDescriptor> ModelContract::described_qwen_descriptors() noexcept {
    return kDescribedQwenDescriptors;
}

ModelContract ModelContract::qwen38_flash_next() {
    return from_qwen_descriptor(kDescribedQwenDescriptors[0]);
}

ModelContract ModelContract::qwen4_35b_a3b() {
    return from_qwen_descriptor(kDescribedQwenDescriptors[1]);
}

std::vector<ModelContract> ModelContract::described_qwen_contracts() {
    std::vector<ModelContract> out;
    out.reserve(std::size(kDescribedQwenDescriptors));
    for (const auto& d : kDescribedQwenDescriptors) out.push_back(from_qwen_descriptor(d));
    return out;
}

std::optional<ModelContract> ModelContract::described_qwen_contract(std::string_view wanted) {
    for (const auto& d : kDescribedQwenDescriptors)
        if (d.name == wanted) return from_qwen_descriptor(d);
    return std::nullopt;
}

std::string admit_described_qwen_contract(const ModelContract& model, const char* switch_value) {
    if (model.is_qwen38_flash_next() || hip_described_model_default_admitted(model.name)) return {};
    std::string_view list = switch_value ? std::string_view(switch_value) : std::string_view{};
    while (!list.empty()) {
        const auto comma = list.find(',');
        const auto item = list.substr(0, comma);
        if (item == model.name) return {};
        list = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1);
    }
    return "described Qwen contract " + std::string(model.name) + " (GGUF architecture " +
        std::string(model.gguf_architecture) + ") is not admitted: it is unqualified; opt in with "
        "STRIX_QWEN_DESCRIBED_MODELS=" + std::string(model.name);
}

std::string described_qwen_contract_receipt(const ModelContract& m) {
    return "qwen contract: " + std::string(m.name) + " arch " + std::string(m.gguf_architecture) +
        " hidden " + std::to_string(m.hidden_size) + " layers " + std::to_string(m.hidden_layers) +
        " (gdn " + std::to_string(m.gdn_layers) + " qsa " + std::to_string(m.full_attention_layers) +
        ") heads " + std::to_string(m.attention_heads) + "/" + std::to_string(m.kv_heads) +
        " gdn_v " + std::to_string(m.gdn_value_heads) + " hc_rank " + std::to_string(m.hc_lowrank) +
        " experts " + std::to_string(m.num_experts) + " top_k " + std::to_string(m.num_experts_per_token) +
        " ffn " + std::to_string(m.moe_intermediate_size) + "/" + std::to_string(m.shared_expert_intermediate_size) +
        " ple_dim " + std::to_string(m.ple_head_dim()) + " max_pos " + std::to_string(m.max_position_embeddings) +
        (m.is_qwen38_flash_next() ? " qualified"
            : hip_described_model_default_admitted(m.name) ? " admitted (default)" : " unqualified (opt-in)");
}

std::string ModelContract::validate() const {
    if (hidden_layers == 0 || full_attention_layers == 0 || gdn_layers == 0) {
        return "layer counts must be non-zero";
    }
    if (full_attention_layers > hidden_layers ||
        gdn_layers != hidden_layers - full_attention_layers) {
        return "full-attention plus GDN layers must equal hidden layers";
    }
    if (full_attention_interval == 0 ||
        hidden_layers % full_attention_interval != 0 ||
        hidden_layers / full_attention_interval != full_attention_layers ||
        ple_layer_1based == 0 ||
        ple_layer_1based > hidden_layers ||
        ple_embed_dim == 0 ||
        ple_conv_kernel_size <= 1 ||
        ngram_size < 2 ||
        heads_per_ngram == 0 ||
        hc_count <= 1) {
        return "layer pattern, PLE layer and hyper-connection geometry must be valid";
    }
    const auto ple_heads =
        (ngram_size - 1ULL) * heads_per_ngram;
    if (ple_heads == 0 ||
        ple_embed_dim % ple_heads != 0) {
        return "PLE embedding dimension must divide the n-gram head count";
    }
    if (ngram_vocab_size_base == 0 ||
        ngram_vocab_divisor == 0 ||
        ngram_hash_seed == 0 ||
        ple_eos_token_id >= vocab_size) {
        return "PLE hash geometry and EOS token must be valid";
    }
    if (mtp_full_attention_layers == 0) {
        return "MTP layer count must be non-zero";
    }
    if (kv_heads == 0 || head_dim == 0 || bytes_bf16 == 0 || bytes_fp32 == 0) {
        return "head and dtype dimensions must be non-zero";
    }
    if (gdn_key_heads == 0 || gdn_key_head_dim == 0 ||
        gdn_value_heads == 0 || gdn_value_head_dim == 0 ||
        gdn_conv_kernel == 0) {
        return "GDN head and convolution dimensions must be non-zero";
    }
    if (gdn_value_heads % gdn_key_heads != 0) {
        return "GDN value heads must be divisible by key heads";
    }
    if (attention_kv_storage != AttentionKvStorage::bf16 &&
        attention_kv_storage != AttentionKvStorage::int8_token) {
        return "attention KV storage must be bf16 or int8_token";
    }
    if (indexer_n_heads == 0 ||
        indexer_kv_heads == 0 ||
        indexer_head_dim == 0 ||
        indexer_budget == 0 ||
        indexer_compress_ratio == 0 ||
        indexer_budget % indexer_compress_ratio != 0) {
        return "indexer geometry and budget must be valid";
    }
    if (!std::isfinite(partial_rotary_factor) ||
        partial_rotary_factor <= 0.0F ||
        partial_rotary_factor > 1.0F ||
        rotary_dim() == 0 ||
        rotary_dim() % 2ULL != 0 ||
        rotary_dim() > head_dim ||
        rotary_dim() > indexer_head_dim ||
        !std::isfinite(rope_theta) ||
        rope_theta <= 1.0F) {
        return "partial rotary geometry and theta must be valid";
    }
    if (resolved_rotary.descriptor().mode() == RotaryMode::yarn &&
        (max_position_embeddings != RotaryDescriptor::original_max ||
         rotary_dim() != RotaryDescriptor::rotary_dim || rope_theta != RotaryDescriptor::theta ||
         (qwen_rotary_table && resolved_rotary != qwen_rotary_table->identity())))
        return "resolved rotary checkpoint/identity mismatch";
    if (qwen_rotary_table && (rotary_dim() != RotaryDescriptor::rotary_dim ||
        rope_theta != RotaryDescriptor::theta || max_position_embeddings > qwen_rotary_table->extent()))
        return "resolved rotary table/model geometry mismatch";
    if (!std::isfinite(rms_norm_epsilon) ||
        rms_norm_epsilon <= 0.0F) {
        return "RMS normalization epsilon must be finite and positive";
    }
    if (!std::isfinite(gdn_qk_l2_epsilon) ||
        gdn_qk_l2_epsilon <= 0.0F) {
        return "GDN q/k L2 epsilon must be finite and positive";
    }
    if (hc_count <= 1 || hc_lowrank == 0) {
        return "hyper-connection count must exceed one and low-rank width must be non-zero";
    }
    if (vocab_size == 0 ||
        hidden_size == 0 ||
        max_position_embeddings == 0 ||
        moe_intermediate_size == 0 ||
        shared_expert_intermediate_size == 0 ||
        num_experts == 0 ||
        num_experts_per_token == 0 ||
        num_experts_per_token > num_experts) {
        return "MoE and hidden dimensions must be valid and non-zero";
    }
    return {};
}

}  // namespace strix
