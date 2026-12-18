#pragma once
// Gemma 4 binding of the shared rot-lut family contract (strix/weight/rot_lut_family.hpp): the tensor naming map and
// the stage forms of this engine. Everything else (the switch, the pack admission, the tier gate, the checks of every
// entry, the declines) is the shared binding. Host-only; no kernel lives here.
//
// Naming map, for both checkpoint spellings this engine loads (GGUF names, and the safetensors names
// gguf_tensor_name() maps them to):
//   head    token_embd.weight / model.language_model.embed_tokens.weight. The vocabulary head of this model is tied to
//           the token embedding: the forward evaluates the head from that matrix, and the embedding lookup of the
//           prompt rows keeps the incumbent rows whatever the pack holds.
//   dense   per layer L: blk.L.attn_{q,k,v,output}.weight, blk.L.ffn_{gate,up,down}.weight and the per-layer input
//           projections blk.L.inp_gate.weight, blk.L.proj.weight
//           (model.language_model.layers.L.{self_attn.{q,k,v,o}_proj, mlp.{gate,up,down}_proj, per_layer_input_gate,
//           per_layer_projection}.weight)
//   moe     none: the model has no routed expert bank.
// Stage forms: head and dense through the shared HIP family. The prompt uses the same bounded decode frames;
// many-row prefill and native continuation are excluded for this explicit, unqualified numerical identity.
#include "strix/weight/rot_lut_family.hpp"

#include <filesystem>
#include <initializer_list>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace strix::gemma4 {

namespace rot_lut_family = ::strix::weight::rot_lut::family;

inline constexpr std::string_view kRotLutFamily = "gemma4";
inline constexpr unsigned kRotLutStageForms = rot_lut_family::stage_bit(rot_lut_family::Stage::head) |
                                           rot_lut_family::stage_bit(rot_lut_family::Stage::dense);

namespace rot_lut_detail {
// The text between `prefix` and the next '.', when it is a decimal layer index; `rest` is what follows that '.'.
[[nodiscard]] constexpr bool layer_leaf(std::string_view tensor, std::string_view prefix, std::string_view& rest) noexcept {
    if (!tensor.starts_with(prefix)) return false;
    const auto dot = tensor.find('.', prefix.size());
    if (dot == std::string_view::npos || dot == prefix.size()) return false;
    for (const char c : tensor.substr(prefix.size(), dot - prefix.size()))
        if (c < '0' || c > '9') return false;
    rest = tensor.substr(dot + 1U);
    return true;
}
}  // namespace rot_lut_detail

[[nodiscard]] constexpr std::optional<rot_lut_family::Stage> rot_lut_stage(std::string_view tensor) noexcept {
    using rot_lut_family::Stage;
    if (tensor == "token_embd.weight" || tensor == "model.language_model.embed_tokens.weight") return Stage::head;
    std::string_view leaf;
    if (rot_lut_detail::layer_leaf(tensor, "blk.", leaf)) {
        for (const std::string_view dense : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                 "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "inp_gate.weight", "proj.weight"})
            if (leaf == dense) return Stage::dense;
        return std::nullopt;
    }
    if (rot_lut_detail::layer_leaf(tensor, "model.language_model.layers.", leaf)) {
        for (const std::string_view dense : {"self_attn.q_proj.weight", "self_attn.k_proj.weight",
                 "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
                 "mlp.down_proj.weight", "per_layer_input_gate.weight", "per_layer_projection.weight"})
            if (leaf == dense) return Stage::dense;
    }
    return std::nullopt;
}

[[nodiscard]] inline rot_lut_family::Request rot_lut_request(::strix::profile::Name tier, std::string pack) {
    rot_lut_family::Request request;
    request.family = kRotLutFamily;
    request.pack = std::move(pack);
    request.tier = tier;
    request.stage_forms = kRotLutStageForms;
    request.classify = rot_lut_stage;
    return request;
}

// The launch-time binding for the checkpoint this engine loads (the command line and the HTTP server share it:
// engine/runtime.cpp). Off (nothing read) unless STRIX_ROT_LUT_PACK is set. An EXL3 arm is its own weight source: a
// rot-lut pack beside it is refused by name.
[[nodiscard]] inline bool rot_lut_requested(std::string_view pack) {
    return !pack.empty() && !rot_lut_family::pack_switch_off(pack);
}
[[nodiscard]] inline rot_lut_family::Binding bind_rot_lut_pack(const std::filesystem::path& model, bool exl3_arm,
    ::strix::profile::Name tier, std::ostream& log, const std::string& pack = rot_lut_family::pack_from_environment()) {
    if (!rot_lut_requested(pack)) return {};
    if (exl3_arm)
        throw std::invalid_argument(std::string(rot_lut_family::kPackEnv) + ": " + std::string(kRotLutFamily) +
                                    " runs an EXL3 arm, which is its own weight source; a rot-lut pack binds the "
                                    "checkpoint the pack was coded from");
    auto binding = rot_lut_family::bind_pack(rot_lut_request(tier, pack), model.string(), log);
    log << binding.receipt(kRotLutFamily) << '\n';
    return binding;
}

}  // namespace strix::gemma4
