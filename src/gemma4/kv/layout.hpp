#pragma once

#include "gemma4/contracts/g4_types.hpp"
#include "strix/attn/cache_rows.hpp"
#include <stdexcept>

namespace strix::gemma4::kv {
// Both dense bindings store a physical FP32 K/V pair and an absolute tag
// per slot. The caller supplies a validated model and the global capacity.
inline std::size_t array_bytes(const ModelConfig& c, std::uint32_t admitted) {
    std::size_t bytes = 0;
    for (std::uint32_t l = 0; l < c.layers; ++l)
        if (c.layer[l].producer == l) {
            const auto slots = c.layer[l].attention == AttentionKind::global ? admitted : c.window;
            bytes +=
                std::size_t(slots) * (2ULL * c.kv_heads * c.layer[l].head_dim * sizeof(float) + sizeof(std::uint64_t));
        }
    return bytes;
}
// Bytes of one KV slot (FP32 K + FP32 V + uint64_t absolute slot tag) for a producer layer.
// Non-producer shared KV layers return 0 cleanly.
inline std::size_t layer_row_bytes(const ModelConfig& c, std::uint32_t layer) {
    if (layer >= c.layers || c.layer[layer].producer != layer) return 0;
    return 2ULL * c.kv_heads * c.layer[layer].head_dim * sizeof(float) + sizeof(std::uint64_t);
}
// First logical position retained in [row_begin, row_end) for a producer layer.
// Sliding layers keep at most c.window trailing rows; non-producers return row_end.
inline std::uint64_t layer_first_row(const ModelConfig& c, std::uint32_t layer, std::uint64_t row_begin,
                                     std::uint64_t row_end) {
    if (layer >= c.layers || c.layer[layer].producer != layer || row_end <= row_begin) return row_end;
    if (c.layer[layer].attention == AttentionKind::sliding && row_end - row_begin > c.window)
        return row_end - c.window;
    return row_begin;
}
// Serialized byte count of [row_begin, row_end) for `layer` (K, V, and uint64_t slot tags).
// Non-producer shared KV layers return 0 cleanly.
inline std::size_t layer_range_bytes(const ModelConfig& c, std::uint32_t layer, std::uint64_t row_begin,
                                     std::uint64_t row_end) {
    const auto per_row = layer_row_bytes(c, layer);
    if (!per_row || row_end <= row_begin) return 0;
    const auto& a = c.layer[layer];
    const strix::attn::cache_rows::Rows layout{c.kv_heads * a.head_dim,
                                               a.attention == AttentionKind::global ? 0U : c.window};
    const auto spans = strix::attn::cache_rows::slot_spans(layout, row_begin, row_end);
    std::uint64_t rows = 0;
    for (unsigned i = 0; i < spans.count; ++i) rows += spans.span[i].rows;
    return static_cast<std::size_t>(rows) * per_row;
}
} // namespace strix::gemma4::kv

namespace strix::gemma4::gpu {
inline void validate_config(const ModelConfig& c) {
    if (!c.hidden || c.hidden > hidden || !c.layers || c.layers > layers || c.layer.size() != c.layers || !c.inter ||
        c.inter > inter || !c.vocab || c.vocab > vocab || !c.heads || c.heads > heads || !c.kv_heads ||
        c.kv_heads > kv_heads || c.heads / c.kv_heads != group || c.heads % c.kv_heads || !c.ple_dim ||
        c.ple_dim > ple_dim || !c.window || c.window > window || !c.max_positions || c.max_positions > max_positions ||
        c.eps != norm_eps)
        throw std::runtime_error("invalid g4-v1 device configuration");
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        const auto& a = c.layer[l];
        if (!a.head_dim || a.head_dim % 2 || a.head_dim > (a.attention == AttentionKind::global ? 512U : 256U) ||
            a.producer > l)
            throw std::runtime_error("invalid device attention geometry");
        const auto& p = c.layer[a.producer];
        if (p.producer != a.producer || p.attention != a.attention || p.head_dim != a.head_dim)
            throw std::runtime_error("invalid device KV producer alias");
    }
}
inline bool same_config(const ModelConfig& a, const ModelConfig& b) {
    if (a.hidden != b.hidden || a.layers != b.layers || a.inter != b.inter || a.vocab != b.vocab ||
        a.heads != b.heads || a.kv_heads != b.kv_heads || a.ple_dim != b.ple_dim || a.window != b.window ||
        a.max_positions != b.max_positions || a.eps != b.eps || a.layer.size() != b.layer.size())
        return false;
    for (std::size_t l = 0; l < a.layer.size(); ++l)
        if (a.layer[l].attention != b.layer[l].attention || a.layer[l].producer != b.layer[l].producer ||
            a.layer[l].head_dim != b.layer[l].head_dim)
            return false;
    return true;
}
struct Visibility {
    std::uint64_t first, last;
};
STRIX_G4_HD inline Visibility visible(std::uint64_t position, bool global, std::uint32_t capacity) {
    return {global || position < capacity ? 0 : position - capacity + 1, position};
}
inline std::size_t cache_bytes(const ModelConfig& c, std::uint32_t admitted) {
    validate_config(c);
    if (!admitted || admitted > c.max_positions)
        throw std::runtime_error("invalid admitted device context");
    return kv::array_bytes(c, admitted);
}
} // namespace strix::gemma4::gpu
