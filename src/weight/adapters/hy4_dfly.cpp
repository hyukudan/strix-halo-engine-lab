// Hy4-flash / Hy4.1-flash DFly2 drafter naming map: data only (see include/strix/weight/hy4_dfly_map.hpp).
// v4.0 names/shapes/dtypes match official shard model-00148-of-00148.safetensors (87 BF16 tensors).
// v4.1 names/shapes/dtypes match official shard model-00132-of-00132.safetensors (91 BF16 tensors).
#include "strix/weight/hy4_dfly_map.hpp"

#include <algorithm>
#include <charconv>

namespace strix::weight::tensor_map {
namespace {

using L = Layers;
using S = Sym;
constexpr Extent X(S a, S b = S::one) { return Extent{a, b}; }
constexpr std::array<Extent, 4> D(Extent a, Extent b = {}, Extent c = {}, Extent d = {}) { return {a, b, c, d}; }
constexpr std::uint64_t B = type_bit(30);  // the official drafter is BF16

constexpr Entry kDfly2[] = {
    {"model.dfly_layers.mtp_fusion.enorm.weight", L::global, "dfly.fusion", D(X(S::hidden)), B},
    {"model.dfly_layers.mtp_fusion.hnorm.weight", L::global, "dfly.fusion", D(X(S::hidden)), B},
    {"model.dfly_layers.mtp_fusion.gate", L::global, "dfly.fusion", D(X(S::hidden)), B},
    {"model.dfly_layers.mtp_fusion.eh_proj.weight", L::global, "dfly.fusion", D(X(S::two, S::hidden), X(S::hidden)), B},
    {"model.dfly_layers.hidden_correction.embed_norm.weight", L::global, "dfly.correction", D(X(S::hidden)), B},
    {"model.dfly_layers.hidden_correction.hidden_norm.weight", L::global, "dfly.correction", D(X(S::hidden)), B},
    {"model.dfly_layers.hidden_correction.gate_proj.weight", L::global, "dfly.correction", D(X(S::two, S::hidden), X(S::hidden)), B},
    {"model.dfly_layers.hidden_correction.up_proj.weight", L::global, "dfly.correction", D(X(S::two, S::hidden), X(S::hidden)), B},
    {"model.dfly_layers.hidden_correction.down_proj.weight", L::global, "dfly.correction", D(X(S::hidden), X(S::hidden)), B},
    {"model.dfly_layers.confidence_head.proj.weight", L::global, "dfly.confidence", D(X(S::hidden), X(S::one)), B},
    {"model.dfly_layers.confidence_head.proj.bias", L::global, "dfly.confidence", D(X(S::one)), B},
    {"model.dfly_layers.final_norm.weight", L::global, "dfly.norm", D(X(S::hidden)), B},
    // Draft layers: pre-norm MLA with the target layer's sandwich norm, learned sink and output gate; dense SwiGLU.
    {"model.dfly_layers.{L}.input_layernorm.weight", L::all, "dfly.norm", D(X(S::hidden)), B},
    {"model.dfly_layers.{L}.post_attention_layernorm.weight", L::all, "dfly.norm", D(X(S::hidden)), B},
    {"model.dfly_layers.{L}.self_attn.q_a_layernorm.weight", L::all, "dfly.norm", D(X(S::q_lora)), B},
    {"model.dfly_layers.{L}.self_attn.kv_a_layernorm.weight", L::all, "dfly.norm", D(X(S::kv_lora)), B},
    {"model.dfly_layers.{L}.self_attn.post_proj_norm.weight", L::all, "dfly.norm", D(X(S::hidden)), B},
    {"model.dfly_layers.{L}.self_attn.learnable_sink_param", L::all, "dfly.attention.sinks", D(X(S::heads)), B},
    {"model.dfly_layers.{L}.self_attn.q_a_proj.weight", L::all, "dfly.attention.q_a", D(X(S::hidden), X(S::q_lora)), B},
    {"model.dfly_layers.{L}.self_attn.q_b_proj.weight", L::all, "dfly.attention.q_b", D(X(S::q_lora), X(S::heads, S::qk_head)), B},
    {"model.dfly_layers.{L}.self_attn.kv_a_proj_with_mqa.weight", L::all, "dfly.attention.kv_a", D(X(S::hidden), X(S::kv_a)), B},
    {"model.dfly_layers.{L}.self_attn.kv_b_proj.weight", L::all, "dfly.attention.kv_b", D(X(S::kv_lora), X(S::heads, S::kv_b_head)), B},
    {"model.dfly_layers.{L}.self_attn.linear_gate.weight", L::all, "dfly.attention.gate", D(X(S::hidden), X(S::heads, S::v_head)), B},
    {"model.dfly_layers.{L}.self_attn.o_proj.weight", L::all, "dfly.attention.o", D(X(S::heads, S::v_head), X(S::hidden)), B},
    {"model.dfly_layers.{L}.mlp.gate_proj.weight", L::all, "dfly.mlp.gate", D(X(S::hidden), X(S::dense_ff)), B},
    {"model.dfly_layers.{L}.mlp.up_proj.weight", L::all, "dfly.mlp.up", D(X(S::hidden), X(S::dense_ff)), B},
    {"model.dfly_layers.{L}.mlp.down_proj.weight", L::all, "dfly.mlp.down", D(X(S::dense_ff), X(S::hidden)), B},
};

constexpr Entry kDfly2V41[] = {
    {"model.dfly_layers.mtp_fusion.enorm.weight", L::global, "dfly.fusion", D(X(S::hidden)), B},
    {"model.dfly_layers.mtp_fusion.hnorm.weight", L::global, "dfly.fusion", D(X(S::hidden)), B},
    {"model.dfly_layers.mtp_fusion.gate", L::global, "dfly.fusion", D(X(S::hidden)), B},
    {"model.dfly_layers.mtp_fusion.gate1", L::global, "dfly.fusion", D(X(S::hidden)), B},
    {"model.dfly_layers.mtp_fusion.gate2", L::global, "dfly.fusion", D(X(S::hidden)), B},
    {"model.dfly_layers.mtp_fusion.eh_proj.weight", L::global, "dfly.fusion", D(X(S::two, S::hidden), X(S::hidden)), B},
    {"model.dfly_layers.logit_correction.embed_norm.weight", L::global, "dfly.logit_correction", D(X(S::hidden)), B},
    {"model.dfly_layers.logit_correction.hidden_norm.weight", L::global, "dfly.logit_correction", D(X(S::hidden)), B},
    {"model.dfly_layers.logit_correction.gate_proj.weight", L::global, "dfly.logit_correction", D(X(S::two, S::hidden), X(S::lc_ff)), B},
    {"model.dfly_layers.logit_correction.up_proj.weight", L::global, "dfly.logit_correction", D(X(S::two, S::hidden), X(S::lc_ff)), B},
    {"model.dfly_layers.logit_correction.down_proj.weight", L::global, "dfly.logit_correction", D(X(S::lc_ff), X(S::lc_rank)), B},
    {"model.dfly_layers.logit_correction.out_proj.weight", L::global, "dfly.logit_correction", D(X(S::lc_rank), X(S::vocab)), B},
    {"model.dfly_layers.logit_correction.slot_scale", L::global, "dfly.logit_correction", D(X(S::lc_slots)), B},
    {"model.dfly_layers.confidence_head.proj.weight", L::global, "dfly.confidence", D(X(S::confidence_in), X(S::one)), B},
    {"model.dfly_layers.confidence_head.proj.bias", L::global, "dfly.confidence", D(X(S::one)), B},
    {"model.dfly_layers.final_norm.weight", L::global, "dfly.norm", D(X(S::hidden)), B},
    {"model.dfly_layers.{L}.input_layernorm.weight", L::all, "dfly.norm", D(X(S::hidden)), B},
    {"model.dfly_layers.{L}.post_attention_layernorm.weight", L::all, "dfly.norm", D(X(S::hidden)), B},
    {"model.dfly_layers.{L}.self_attn.q_a_layernorm.weight", L::all, "dfly.norm", D(X(S::q_lora)), B},
    {"model.dfly_layers.{L}.self_attn.kv_a_layernorm.weight", L::all, "dfly.norm", D(X(S::kv_lora)), B},
    {"model.dfly_layers.{L}.self_attn.post_proj_norm.weight", L::all, "dfly.norm", D(X(S::hidden)), B},
    {"model.dfly_layers.{L}.self_attn.learnable_sink_param", L::all, "dfly.attention.sinks", D(X(S::heads)), B},
    {"model.dfly_layers.{L}.self_attn.q_a_proj.weight", L::all, "dfly.attention.q_a", D(X(S::hidden), X(S::q_lora)), B},
    {"model.dfly_layers.{L}.self_attn.q_b_proj.weight", L::all, "dfly.attention.q_b", D(X(S::q_lora), X(S::heads, S::qk_head)), B},
    {"model.dfly_layers.{L}.self_attn.kv_a_proj_with_mqa.weight", L::all, "dfly.attention.kv_a", D(X(S::hidden), X(S::kv_a)), B},
    {"model.dfly_layers.{L}.self_attn.kv_b_proj.weight", L::all, "dfly.attention.kv_b", D(X(S::kv_lora), X(S::heads, S::kv_b_head)), B},
    {"model.dfly_layers.{L}.self_attn.linear_gate.weight", L::all, "dfly.attention.gate", D(X(S::hidden), X(S::heads, S::v_head)), B},
    {"model.dfly_layers.{L}.self_attn.o_proj.weight", L::all, "dfly.attention.o", D(X(S::heads, S::v_head), X(S::hidden)), B},
    {"model.dfly_layers.{L}.mlp.gate_proj.weight", L::all, "dfly.mlp.gate", D(X(S::hidden), X(S::dense_ff)), B},
    {"model.dfly_layers.{L}.mlp.up_proj.weight", L::all, "dfly.mlp.up", D(X(S::hidden), X(S::dense_ff)), B},
    {"model.dfly_layers.{L}.mlp.down_proj.weight", L::all, "dfly.mlp.down", D(X(S::dense_ff), X(S::hidden)), B},
};

constexpr Entry kDfly2V41WithHc[] = {
    {"model.dfly_layers.mtp_fusion.enorm.weight", L::global, "dfly.fusion", D(X(S::hidden)), B},
    {"model.dfly_layers.mtp_fusion.hnorm.weight", L::global, "dfly.fusion", D(X(S::hidden)), B},
    {"model.dfly_layers.mtp_fusion.gate", L::global, "dfly.fusion", D(X(S::hidden)), B},
    {"model.dfly_layers.mtp_fusion.gate1", L::global, "dfly.fusion", D(X(S::hidden)), B},
    {"model.dfly_layers.mtp_fusion.gate2", L::global, "dfly.fusion", D(X(S::hidden)), B},
    {"model.dfly_layers.mtp_fusion.eh_proj.weight", L::global, "dfly.fusion", D(X(S::two, S::hidden), X(S::hidden)), B},
    {"model.dfly_layers.hidden_correction.embed_norm.weight", L::global, "dfly.correction", D(X(S::hidden)), B},
    {"model.dfly_layers.hidden_correction.hidden_norm.weight", L::global, "dfly.correction", D(X(S::hidden)), B},
    {"model.dfly_layers.hidden_correction.gate_proj.weight", L::global, "dfly.correction", D(X(S::two, S::hidden), X(S::hidden)), B},
    {"model.dfly_layers.hidden_correction.up_proj.weight", L::global, "dfly.correction", D(X(S::two, S::hidden), X(S::hidden)), B},
    {"model.dfly_layers.hidden_correction.down_proj.weight", L::global, "dfly.correction", D(X(S::hidden), X(S::hidden)), B},
    {"model.dfly_layers.logit_correction.embed_norm.weight", L::global, "dfly.logit_correction", D(X(S::hidden)), B},
    {"model.dfly_layers.logit_correction.hidden_norm.weight", L::global, "dfly.logit_correction", D(X(S::hidden)), B},
    {"model.dfly_layers.logit_correction.gate_proj.weight", L::global, "dfly.logit_correction", D(X(S::two, S::hidden), X(S::lc_ff)), B},
    {"model.dfly_layers.logit_correction.up_proj.weight", L::global, "dfly.logit_correction", D(X(S::two, S::hidden), X(S::lc_ff)), B},
    {"model.dfly_layers.logit_correction.down_proj.weight", L::global, "dfly.logit_correction", D(X(S::lc_ff), X(S::lc_rank)), B},
    {"model.dfly_layers.logit_correction.out_proj.weight", L::global, "dfly.logit_correction", D(X(S::lc_rank), X(S::vocab)), B},
    {"model.dfly_layers.logit_correction.slot_scale", L::global, "dfly.logit_correction", D(X(S::lc_slots)), B},
    {"model.dfly_layers.confidence_head.proj.weight", L::global, "dfly.confidence", D(X(S::confidence_in), X(S::one)), B},
    {"model.dfly_layers.confidence_head.proj.bias", L::global, "dfly.confidence", D(X(S::one)), B},
    {"model.dfly_layers.final_norm.weight", L::global, "dfly.norm", D(X(S::hidden)), B},
    {"model.dfly_layers.{L}.input_layernorm.weight", L::all, "dfly.norm", D(X(S::hidden)), B},
    {"model.dfly_layers.{L}.post_attention_layernorm.weight", L::all, "dfly.norm", D(X(S::hidden)), B},
    {"model.dfly_layers.{L}.self_attn.q_a_layernorm.weight", L::all, "dfly.norm", D(X(S::q_lora)), B},
    {"model.dfly_layers.{L}.self_attn.kv_a_layernorm.weight", L::all, "dfly.norm", D(X(S::kv_lora)), B},
    {"model.dfly_layers.{L}.self_attn.post_proj_norm.weight", L::all, "dfly.norm", D(X(S::hidden)), B},
    {"model.dfly_layers.{L}.self_attn.learnable_sink_param", L::all, "dfly.attention.sinks", D(X(S::heads)), B},
    {"model.dfly_layers.{L}.self_attn.q_a_proj.weight", L::all, "dfly.attention.q_a", D(X(S::hidden), X(S::q_lora)), B},
    {"model.dfly_layers.{L}.self_attn.q_b_proj.weight", L::all, "dfly.attention.q_b", D(X(S::q_lora), X(S::heads, S::qk_head)), B},
    {"model.dfly_layers.{L}.self_attn.kv_a_proj_with_mqa.weight", L::all, "dfly.attention.kv_a", D(X(S::hidden), X(S::kv_a)), B},
    {"model.dfly_layers.{L}.self_attn.kv_b_proj.weight", L::all, "dfly.attention.kv_b", D(X(S::kv_lora), X(S::heads, S::kv_b_head)), B},
    {"model.dfly_layers.{L}.self_attn.linear_gate.weight", L::all, "dfly.attention.gate", D(X(S::hidden), X(S::heads, S::v_head)), B},
    {"model.dfly_layers.{L}.self_attn.o_proj.weight", L::all, "dfly.attention.o", D(X(S::heads, S::v_head), X(S::hidden)), B},
    {"model.dfly_layers.{L}.mlp.gate_proj.weight", L::all, "dfly.mlp.gate", D(X(S::hidden), X(S::dense_ff)), B},
    {"model.dfly_layers.{L}.mlp.up_proj.weight", L::all, "dfly.mlp.up", D(X(S::hidden), X(S::dense_ff)), B},
    {"model.dfly_layers.{L}.mlp.down_proj.weight", L::all, "dfly.mlp.down", D(X(S::dense_ff), X(S::hidden)), B},
};

bool parse_layer_suffix(std::string_view name, std::uint32_t& layer, std::string_view& suffix) {
    constexpr std::string_view kPrefix = "model.dfly_layers.";
    if (!name.starts_with(kPrefix)) return false;
    const auto rest = name.substr(kPrefix.size());
    const auto dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0) return false;
    std::uint32_t idx = 0;
    const auto res = std::from_chars(rest.data(), rest.data() + dot, idx);
    if (res.ec != std::errc{} || res.ptr != rest.data() + dot) return false;
    layer = idx;
    suffix = rest.substr(dot + 1U);
    return true;
}

}  // namespace

std::span<const Entry> hy4_dfly2_table() { return kDfly2; }
std::span<const Entry> hy4_dfly2_v41_table() { return kDfly2V41; }
std::span<const Entry> hy4_dfly2_v41_with_hc_table() { return kDfly2V41WithHc; }

Model hy4_dfly2_model() {
    Model m;
    m.blocks = 5;
    const auto set = [&m](S s, std::uint64_t v) { m.value[static_cast<std::size_t>(s)] = v; };
    set(S::hidden, 3072);
    set(S::heads, 32);
    set(S::q_lora, 1024);
    set(S::kv_lora, 512);
    set(S::kv_a, 512 + 64);
    set(S::qk_nope, 192);
    set(S::qk_head, 192 + 64);
    set(S::v_head, 256);
    set(S::kv_b_head, 192 + 256);
    set(S::dense_ff, 9216);
    m.layer_class.assign(m.blocks, 1U << static_cast<std::uint32_t>(L::all));
    return m;
}

Model hy4_dfly2_v41_model() {
    Model m = hy4_dfly2_model();
    const auto set = [&m](S s, std::uint64_t v) { m.value[static_cast<std::size_t>(s)] = v; };
    set(S::vocab, 120832);
    set(S::lc_ff, 3072);
    set(S::lc_rank, 128);
    set(S::lc_slots, 7);
    set(S::confidence_in, 3072 + 128);
    return m;
}

bool inspect_hy4_dfly2(const TensorIndex& index, Hy4DflyInspection& out, std::string& error) {
    out = Hy4DflyInspection{};
    bool has_gate1 = false, has_gate2 = false;
    for (const auto& t : index.tensors) {
        std::uint32_t layer = 0;
        std::string_view suffix;
        if (parse_layer_suffix(t.name, layer, suffix)) {
            out.layers = std::max(out.layers, layer + 1U);
            if (suffix == "input_layernorm.weight" && t.extents.size() == 1U)
                out.hidden = static_cast<std::uint32_t>(t.extents[0]);
            else if (suffix == "mlp.gate_proj.weight" && t.extents.size() == 2U)
                out.ff = static_cast<std::uint32_t>(t.extents[0]);
            else if (suffix == "self_attn.post_proj_norm.weight")
                out.attn_post_proj_norm = true;
            continue;
        }
        if (t.name == "model.dfly_layers.mtp_fusion.gate1") has_gate1 = true;
        else if (t.name == "model.dfly_layers.mtp_fusion.gate2") has_gate2 = true;
        else if (t.name == "model.dfly_layers.hidden_correction.down_proj.weight") out.has_hidden_correction = true;
        else if (t.name == "model.dfly_layers.logit_correction.down_proj.weight") {
            out.has_logit_correction = true;
            if (t.extents.size() != 2U) {
                error = "dfly logit_correction.down_proj.weight must be rank 2";
                return false;
            }
            out.lc_rank = static_cast<std::uint32_t>(t.extents[0]);
            out.lc_ff = static_cast<std::uint32_t>(t.extents[1]);
        } else if (t.name == "model.dfly_layers.logit_correction.out_proj.weight") {
            if (t.extents.size() != 2U) {
                error = "dfly logit_correction.out_proj.weight must be rank 2";
                return false;
            }
            out.vocab = static_cast<std::uint32_t>(t.extents[0]);
        } else if (t.name == "model.dfly_layers.logit_correction.slot_scale") {
            if (t.extents.size() != 1U) {
                error = "dfly logit_correction.slot_scale must be rank 1";
                return false;
            }
            out.lc_slots = static_cast<std::uint32_t>(t.extents[0]);
        } else if (t.name == "model.dfly_layers.confidence_head.proj.weight") {
            out.has_confidence_head = true;
            if (t.extents.size() != 2U || t.extents[0] != 1U) {
                error = "dfly confidence_head.proj.weight must be [1, width]";
                return false;
            }
            out.confidence_in = static_cast<std::uint32_t>(t.extents[1]);
        }
    }
    if (out.layers == 0U || out.hidden == 0U) {
        error = "safetensors index does not contain Hy4 DFly2 draft layers";
        return false;
    }
    if (has_gate1 != has_gate2) {
        error = "dfly mtp_fusion fuse012 requires both gate1 and gate2";
        return false;
    }
    out.fuse012 = has_gate1 && has_gate2;
    out.version = (out.fuse012 || out.has_logit_correction) ? Hy4DflyVersion::v4_1 : Hy4DflyVersion::v4_0;
    out.confidence_with_lc = out.has_confidence_head && out.has_logit_correction &&
                             out.confidence_in == out.hidden + out.lc_rank;
    if (out.has_logit_correction && out.lc_slots > 0U) out.block_size = out.lc_slots + 1U;
    else out.block_size = out.version == Hy4DflyVersion::v4_1 ? 8U : 6U;
    return true;
}

std::span<const Entry> hy4_dfly2_table_for(const Hy4DflyInspection& info) {
    if (info.version == Hy4DflyVersion::v4_0) return hy4_dfly2_table();
    return info.has_hidden_correction ? hy4_dfly2_v41_with_hc_table() : hy4_dfly2_v41_table();
}

bool safetensors_infos(const TensorIndex& index, std::vector<gguf::TensorInfo>& out, std::string& error) {
    out.clear();
    out.reserve(index.tensors.size());
    for (const auto& t : index.tensors) {
        gguf::TensorInfo info;
        info.name = t.name;
        if (t.wire_dtype == "F32") info.ggml_type = 0;
        else if (t.wire_dtype == "F16") info.ggml_type = 1;
        else if (t.wire_dtype == "BF16") info.ggml_type = 30;
        else {
            error = "safetensors dtype " + t.wire_dtype + " has no checker type: " + t.name;
            return false;
        }
        if (t.opaque()) {
            error = "safetensors tensor of rank > 4: " + t.name;
            return false;
        }
        info.dimensions.assign(t.extents.rbegin(), t.extents.rend());
        out.push_back(std::move(info));
    }
    return true;
}

}  // namespace strix::weight::tensor_map
