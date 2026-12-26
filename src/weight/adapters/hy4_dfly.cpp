// Hy4-flash / Hy4.1-flash DFly2 drafter naming map: data only (see include/strix/weight/hy4_dfly_map.hpp).
// v4.0 names/shapes/dtypes match official shard model-00148-of-00148.safetensors (87 BF16 tensors).
// v4.1 names/shapes/dtypes match official shard model-00132-of-00132.safetensors (91 BF16 tensors).
#include "strix/weight/hy4_dfly_map.hpp"
#include "strix/weight/formats/int4_g128.hpp"

#include <algorithm>
#include <charconv>
#include <limits>

namespace strix::weight::tensor_map {
namespace {

using L = Layers;
using S = Sym;
constexpr Extent X(S a, S b = S::one) { return Extent{a, b}; }
constexpr std::array<Extent, 4> D(Extent a, Extent b = {}, Extent c = {}, Extent d = {}) { return {a, b, c, d}; }
constexpr std::uint64_t B = type_bit(30);  // the official drafter is BF16

constexpr Entry kFusionPrefix[] = {
    {"model.dfly_layers.mtp_fusion.enorm.weight", L::global, "dfly.fusion", D(X(S::hidden)), B},
    {"model.dfly_layers.mtp_fusion.hnorm.weight", L::global, "dfly.fusion", D(X(S::hidden)), B},
    {"model.dfly_layers.mtp_fusion.gate", L::global, "dfly.fusion", D(X(S::hidden)), B},
};

constexpr Entry kFusionFuse012[] = {
    {"model.dfly_layers.mtp_fusion.gate1", L::global, "dfly.fusion", D(X(S::hidden)), B},
    {"model.dfly_layers.mtp_fusion.gate2", L::global, "dfly.fusion", D(X(S::hidden)), B},
};

constexpr Entry kFusionSuffix[] = {
    {"model.dfly_layers.mtp_fusion.eh_proj.weight", L::global, "dfly.fusion", D(X(S::two, S::hidden), X(S::hidden)), B},
};

constexpr Entry kHiddenCorrection[] = {
    {"model.dfly_layers.hidden_correction.embed_norm.weight", L::global, "dfly.correction", D(X(S::hidden)), B},
    {"model.dfly_layers.hidden_correction.hidden_norm.weight", L::global, "dfly.correction", D(X(S::hidden)), B},
    {"model.dfly_layers.hidden_correction.gate_proj.weight", L::global, "dfly.correction", D(X(S::two, S::hidden), X(S::hidden)), B},
    {"model.dfly_layers.hidden_correction.up_proj.weight", L::global, "dfly.correction", D(X(S::two, S::hidden), X(S::hidden)), B},
    {"model.dfly_layers.hidden_correction.down_proj.weight", L::global, "dfly.correction", D(X(S::hidden), X(S::hidden)), B},
};

constexpr Entry kLogitCorrection[] = {
    {"model.dfly_layers.logit_correction.embed_norm.weight", L::global, "dfly.logit_correction", D(X(S::hidden)), B},
    {"model.dfly_layers.logit_correction.hidden_norm.weight", L::global, "dfly.logit_correction", D(X(S::hidden)), B},
    {"model.dfly_layers.logit_correction.gate_proj.weight", L::global, "dfly.logit_correction", D(X(S::two, S::hidden), X(S::lc_ff)), B},
    {"model.dfly_layers.logit_correction.up_proj.weight", L::global, "dfly.logit_correction", D(X(S::two, S::hidden), X(S::lc_ff)), B},
    {"model.dfly_layers.logit_correction.down_proj.weight", L::global, "dfly.logit_correction", D(X(S::lc_ff), X(S::lc_rank)), B},
    {"model.dfly_layers.logit_correction.out_proj.weight", L::global, "dfly.logit_correction", D(X(S::lc_rank), X(S::vocab)), B},
    {"model.dfly_layers.logit_correction.slot_scale", L::global, "dfly.logit_correction", D(X(S::lc_slots)), B},
};

constexpr Entry kCommonTail[] = {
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

template <bool Fuse012, bool HiddenCorrection, bool LogitCorrection, S ConfidenceIn>
constexpr auto make_dfly2_table() {
    constexpr std::size_t kSize = std::size(kFusionPrefix) + (Fuse012 ? std::size(kFusionFuse012) : 0U) +
                                  std::size(kFusionSuffix) + (HiddenCorrection ? std::size(kHiddenCorrection) : 0U) +
                                  (LogitCorrection ? std::size(kLogitCorrection) : 0U) + 1U + std::size(kCommonTail);
    std::array<Entry, kSize> out{};
    std::size_t pos = 0;
    const auto append = [&](std::span<const Entry> entries) {
        for (const auto& e : entries) out[pos++] = e;
    };
    append(kFusionPrefix);
    if constexpr (Fuse012) append(kFusionFuse012);
    append(kFusionSuffix);
    if constexpr (HiddenCorrection) append(kHiddenCorrection);
    if constexpr (LogitCorrection) append(kLogitCorrection);
    out[pos++] = {"model.dfly_layers.confidence_head.proj.weight", L::global, "dfly.confidence",
                  D(X(ConfidenceIn), X(S::one)), B};
    append(kCommonTail);
    return out;
}

constexpr auto kDfly2 = make_dfly2_table<false, true, false, S::hidden>();
constexpr auto kDfly2V41 = make_dfly2_table<true, false, true, S::confidence_in>();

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
    bool saw_lc_down_weight = false, saw_lc_down_packed = false;
    bool saw_lc_out_weight = false, saw_lc_out_packed = false;
    bool saw_lm_head_weight = false, saw_lm_head_packed = false;
    bool saw_conf_weight = false, saw_conf_packed = false;
    std::uint32_t lc_out_rank = 0;
    std::uint32_t lm_head_vocab = 0, lm_head_hidden = 0;
    const auto unpack_int4_cols = [&](const RawTensor& t, const char* label, std::uint32_t& dst) -> bool {
        if (t.wire_dtype != "I32" || t.extents.size() != 2U) {
            error = std::string(label) + " must be rank-2 I32";
            return false;
        }
        const std::uint64_t packed_cols = t.extents[1];
        if (packed_cols == 0U || packed_cols > std::numeric_limits<std::uint32_t>::max() / int4_g128::kPackFactor) {
            error = std::string(label) + " packed column extent out of range";
            return false;
        }
        const std::uint64_t logical_cols = packed_cols * int4_g128::kPackFactor;
        if (logical_cols % int4_g128::kGroupSize != 0U) {
            error = std::string(label) + " logical columns must be a multiple of 128";
            return false;
        }
        dst = static_cast<std::uint32_t>(logical_cols);
        return true;
    };
    for (const auto& t : index.tensors) {
        std::uint32_t layer = 0;
        std::string_view suffix;
        if (parse_layer_suffix(t.name, layer, suffix)) {
            out.layers = std::max(out.layers, layer + 1U);
            if (suffix == "input_layernorm.weight" && t.extents.size() == 1U)
                out.hidden = static_cast<std::uint32_t>(t.extents[0]);
            else if ((suffix == "mlp.gate_proj.weight" || suffix == "mlp.gate_proj.weight_packed") && t.extents.size() == 2U)
                out.ff = static_cast<std::uint32_t>(t.extents[0]);
            else if (suffix == "self_attn.post_proj_norm.weight")
                out.attn_post_proj_norm = true;
            continue;
        }
        if (t.name == "model.dfly_layers.mtp_fusion.gate1") has_gate1 = true;
        else if (t.name == "model.dfly_layers.mtp_fusion.gate2") has_gate2 = true;
        else if (t.name == "model.dfly_layers.hidden_correction.down_proj.weight" ||
                 t.name == "model.dfly_layers.hidden_correction.down_proj.weight_packed")
            out.has_hidden_correction = true;
        else if (t.name == "model.dfly_layers.logit_correction.down_proj.weight") {
            saw_lc_down_weight = true;
            out.has_logit_correction = true;
            if (t.extents.size() != 2U) {
                error = "dfly logit_correction.down_proj.weight must be rank 2";
                return false;
            }
            out.lc_rank = static_cast<std::uint32_t>(t.extents[0]);
            out.lc_ff = static_cast<std::uint32_t>(t.extents[1]);
        } else if (t.name == "model.dfly_layers.logit_correction.down_proj.weight_packed") {
            saw_lc_down_packed = true;
            out.has_logit_correction = true;
            std::uint32_t lc_ff = 0;
            if (!unpack_int4_cols(t, "dfly logit_correction.down_proj.weight_packed", lc_ff)) return false;
            out.lc_rank = static_cast<std::uint32_t>(t.extents[0]);
            out.lc_ff = lc_ff;
        } else if (t.name == "model.dfly_layers.logit_correction.out_proj.weight") {
            saw_lc_out_weight = true;
            if (t.extents.size() != 2U) {
                error = "dfly logit_correction.out_proj.weight must be rank 2";
                return false;
            }
            out.vocab = static_cast<std::uint32_t>(t.extents[0]);
            lc_out_rank = static_cast<std::uint32_t>(t.extents[1]);
        } else if (t.name == "model.dfly_layers.logit_correction.out_proj.weight_packed") {
            saw_lc_out_packed = true;
            std::uint32_t rank = 0;
            if (!unpack_int4_cols(t, "dfly logit_correction.out_proj.weight_packed", rank)) return false;
            out.vocab = static_cast<std::uint32_t>(t.extents[0]);
            lc_out_rank = rank;
        } else if (t.name == "model.dfly_layers.logit_correction.slot_scale") {
            if (t.extents.size() != 1U) {
                error = "dfly logit_correction.slot_scale must be rank 1";
                return false;
            }
            out.lc_slots = static_cast<std::uint32_t>(t.extents[0]);
        } else if (t.name == "model.dfly_layers.lm_head.weight") {
            saw_lm_head_weight = true;
            out.has_own_lm_head = true;
            if (t.extents.size() != 2U) {
                error = "dfly lm_head.weight must be rank 2";
                return false;
            }
            lm_head_vocab = static_cast<std::uint32_t>(t.extents[0]);
            lm_head_hidden = static_cast<std::uint32_t>(t.extents[1]);
        } else if (t.name == "model.dfly_layers.lm_head.weight_packed") {
            saw_lm_head_packed = true;
            out.has_own_lm_head = true;
            std::uint32_t cols = 0;
            if (!unpack_int4_cols(t, "dfly lm_head.weight_packed", cols)) return false;
            lm_head_vocab = static_cast<std::uint32_t>(t.extents[0]);
            lm_head_hidden = cols;
        } else if (t.name == "model.dfly_layers.confidence_head.proj.weight") {
            saw_conf_weight = true;
            out.has_confidence_head = true;
            if (t.extents.size() != 2U || t.extents[0] != 1U) {
                error = "dfly confidence_head.proj.weight must be [1, width]";
                return false;
            }
            out.confidence_in = static_cast<std::uint32_t>(t.extents[1]);
        } else if (t.name == "model.dfly_layers.confidence_head.proj.weight_packed") {
            saw_conf_packed = true;
            out.has_confidence_head = true;
            std::uint32_t width = 0;
            if (!unpack_int4_cols(t, "dfly confidence_head.proj.weight_packed", width)) return false;
            if (t.extents[0] != 1U) {
                error = "dfly confidence_head.proj.weight_packed must be [1, packed_width]";
                return false;
            }
            out.confidence_in = width;
        }
    }
    if ((saw_lc_down_weight && saw_lc_down_packed) || (saw_lc_out_weight && saw_lc_out_packed) ||
        (saw_lm_head_weight && saw_lm_head_packed) || (saw_conf_weight && saw_conf_packed)) {
        error = "dfly shard contains ambiguous weight and weight_packed tensors";
        return false;
    }
    if (out.layers == 0U || out.hidden == 0U) {
        error = "safetensors index does not contain Hy4 DFly2 draft layers";
        return false;
    }
    if (out.has_logit_correction && lc_out_rank > 0U && out.lc_rank > 0U && lc_out_rank != out.lc_rank) {
        error = "dfly logit_correction.out_proj rank disagrees with down_proj rank";
        return false;
    }
    if (out.has_own_lm_head) {
        if (lm_head_vocab == 0U || lm_head_hidden != out.hidden) {
            error = "dfly lm_head shape does not match [vocab, hidden]";
            return false;
        }
        if (out.vocab != 0U && out.vocab != lm_head_vocab) {
            error = "dfly lm_head vocab disagrees with logit_correction.out_proj vocab";
            return false;
        }
        out.vocab = lm_head_vocab;
    }
    if (has_gate1 != has_gate2) {
        error = "dfly mtp_fusion fuse012 requires both gate1 and gate2";
        return false;
    }
    out.fuse012 = has_gate1 && has_gate2;
    out.version = (out.fuse012 || out.has_logit_correction) ? Hy4DflyVersion::v4_1 : Hy4DflyVersion::v4_0;
    if (out.has_confidence_head) {
        const bool plain = out.confidence_in == out.hidden;
        const bool with_lc = out.has_logit_correction && out.lc_rank > 0U &&
                             out.confidence_in == out.hidden + out.lc_rank;
        if (!plain && !with_lc) {
            error = "dfly confidence_head.proj.weight width " + std::to_string(out.confidence_in) +
                    " does not match hidden" + (out.has_logit_correction ? " or hidden + lc_rank" : "");
            return false;
        }
        out.confidence_with_lc = with_lc;
    }
    if (out.has_logit_correction && out.lc_slots > 0U) out.block_size = out.lc_slots;
    else out.block_size = out.version == Hy4DflyVersion::v4_1 ? 7U : 6U;
    return true;
}

std::span<const Entry> hy4_dfly2_table_for(const Hy4DflyInspection& info) {
    return info.version == Hy4DflyVersion::v4_0 ? hy4_dfly2_table() : hy4_dfly2_v41_table();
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
