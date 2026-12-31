#pragma once
// Host-only census of the TURBO+ onfly INT4 copies (candidate tensors and reserved device bytes), shared by the
// prefill admission plan, the effective-config print and the loader (hip_qwen_onfly_i4.cpp).
#include "core/iu4_onfly.hpp"
#include "core/iu4r.hpp"
#include "core/iu4_rows_plan.hpp"
#include "strix/env_flags.hpp"
#include "strix/hc_split_geometry.hpp"
#include "strix/mapped_model_file.hpp"
#include "strix/model_manifest.hpp"
#include "strix/onfly_i4.hpp"
#include "strix/q6p_registry.hpp"
#include "strix/weight/host_lowbit.hpp"
#include "strix/weight/host_q8.hpp"

#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <cstddef>
#include <cstdint>

namespace strix {
inline constexpr std::string_view kQwenDecodeQ4Suffix = ".decode-q4-g64-v1.lowbit-pack";
inline bool qwen_decode_q4_hc_down(std::string_view name) {
    return name == "output_hc_down.weight" ||
        (name.starts_with("blk.") && (name.ends_with(".hc_attn_down.weight") || name.ends_with(".hc_ffn_down.weight")));
}
inline bool qwen_decode_q4_hc_up(std::string_view name) {
    return name.starts_with("blk.") && (name.ends_with(".hc_attn_up.weight") || name.ends_with(".hc_ffn_up.weight"));
}
inline std::optional<q6p::iu4::Layout> qwen_decode_q4_layout(const ManifestTensor& t) {
    if (t.ggml_type != 8U || t.dimensions.size() != 2U) return std::nullopt;
    const auto k = t.dimensions[0], n = t.dimensions[1];
    if (!k || k > UINT32_MAX || k % 128U || !n || n > UINT32_MAX || t.byte_size != n * (k / 32U) * 34U)
        return std::nullopt;
    // HC down: [rank][hidden * streams] of a core HC geometry (its Q4G64 split-K form is a trait of that list).
    if (t.name == "output.weight" || (hc_split::admits_down(k, n) && qwen_decode_q4_hc_down(t.name)))
        return q6p::iu4::Layout::q4_g64;
    if (!t.name.starts_with("blk.") || !onfly_i4::dispatch_width(k)) return std::nullopt;
    const unsigned group = onfly_i4::classify(t.name);
    if (group == onfly_i4::gdn_out || group == onfly_i4::shared_expert)
        return q6p::iu4::Layout::tiled;
    // Only the calibrated pack and its tap opt in. The loader still rejects overlapping overlays.
    if (group == onfly_i4::gdn_in && onfly_i4::block_of(t.name) >= 0 &&
        (t.name.ends_with(".attn_qkv.weight") || t.name.ends_with(".attn_gate.weight")) &&
        envcfg::flag("STRIX_QWEN_GDN_IN_I4", false, EnvFlagMatch::exact))
        return q6p::iu4::Layout::tiled;
    return std::nullopt;
}
// The Q8_0 LM head a TURBO head_q4 copy replaces (the q4_g64 head the decode Q4 pack also carries).
inline bool qwen_decode_q4_head(const ManifestTensor& t) {
    return t.name == "output.weight" && qwen_decode_q4_layout(t) == q6p::iu4::Layout::q4_g64;
}
// The q4_g64 code of a Q8_0 head (TURBO head_q4). The Q8_0 bytes are read from the immutable model file, never through
// the runtime binding address: a served binding can be a device alias or a copy arena that a host copy cannot classify.
inline std::vector<std::uint8_t> qwen_head_q4_from_file(const MappedModelFile& mapped, const ManifestTensor& t) {
    if (t.dimensions.size() < 2U) throw std::invalid_argument("head Q4 source of " + t.name + " is not a matrix");
    const auto k = t.dimensions[0], n = t.dimensions[1];
    std::vector<std::byte> source(static_cast<std::size_t>(t.byte_size));
    mapped.read_at(t.absolute_offset, source);
    std::vector<std::uint8_t> encoded(static_cast<std::size_t>(weight::Q4G64Storage::row_bytes(k) * n));
    if (const auto status = weight::transcode_q8_0_lowbit(source, n, k, weight::kQ4G64WeightStorage,
            std::as_writable_bytes(std::span(encoded))); !status)
        throw std::invalid_argument("head Q4 transcode of " + t.name + ": " + status.detail);
    return encoded;
}
inline bool qwen_head_h256_a8_candidate(const ManifestTensor& t, const onfly_i4::Resolved& r) {
    return r.rotated_a8 && r.converted() && qwen_decode_q4_head(t) && core::iu4r::admits(t.dimensions[0]) &&
        t.dimensions[0] <= 4096U;
}
inline bool qwen_expert_h256_a8_candidate(const ManifestTensor& t) {
    if (t.dimensions.size() != 3U || !t.name.starts_with("blk.") ||
        (!t.name.ends_with(".ffn_gate_exps.weight") && !t.name.ends_with(".ffn_up_exps.weight") &&
         !t.name.ends_with(".ffn_down_exps.weight"))) return false;
    const auto k = t.dimensions[0], n = t.dimensions[1], e = t.dimensions[2];
    return k <= UINT32_MAX && core::iu4r::admits(k) && n && n <= UINT32_MAX && e && e <= UINT32_MAX;
}
// Device bytes of that copy (0 when the head is not an admissible Q8_0 matrix).
inline std::uint64_t qwen_head_q4_bytes(const ModelManifest& manifest) {
    for (const auto& t : manifest.tensors)
        if (qwen_decode_q4_head(t)) return t.dimensions[1] * (t.dimensions[0] / 128U) * 68U;
    return 0;
}
inline bool qwen_onfly_i4_candidate(const ManifestTensor& t, const onfly_i4::Resolved& r) {
    const unsigned group = onfly_i4::classify(t.name);
    if (!group || !(r.groups & group) || t.ggml_type != 8U || t.dimensions.size() != 2U) return false;
    // Per-layer allocation: a kept block's tensors stay Q8_0 (never copied, never looked up in a converted pack).
    if (const int block = onfly_i4::block_of(t.name); block >= 0 && r.keeps_layer(static_cast<std::uint32_t>(block))) return false;
    const auto k = t.dimensions[0], n = t.dimensions[1];
    return onfly_i4::dispatch_width(k) && n && n <= UINT32_MAX && t.byte_size == n * (k / 32U) * 34U;
}
// Device bytes the copies of this request take (0 for native).
inline std::uint64_t qwen_onfly_i4_reservation(const ModelManifest& manifest, const onfly_i4::Resolved& r) {
    std::uint64_t total = 0;
    if (!r.active()) return 0;
    for (const auto& t : manifest.tensors) {
        if (qwen_onfly_i4_candidate(t, r)) total += core::onfly::copy_bytes(t.dimensions[1], t.dimensions[0]);
        if (qwen_head_h256_a8_candidate(t, r)) total += t.dimensions[1] * (t.dimensions[0] / 128U) * 68U;
        if (r.rotated_a8_experts && qwen_expert_h256_a8_candidate(t))
            total += t.dimensions[2] * t.dimensions[1] * weight::Q4G64Storage::row_bytes(t.dimensions[0]);
    }
    return total;
}
}  // namespace strix
