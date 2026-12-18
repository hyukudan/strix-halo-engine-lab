#pragma once

#include "strix/weight/admission.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <string_view>

namespace strix::weight::detail {

struct RolePattern {
    std::string_view pattern;
    Role role;
    bool standalone = false;  // eligible without a weight suffix
    bool suffix = false;

    bool matches(std::string_view name) const {
        return suffix ? name.ends_with(pattern) : name.find(pattern) != std::string_view::npos;
    }
};

// First match wins. In particular, a block's attention projection must
// precede the head substring, and a Q/K norm must precede its projection.
inline constexpr std::string_view attention_output_suffix = ".attn_output.weight";
inline constexpr auto projection_roles = std::to_array<RolePattern>({
    {"token_embd", Role::embedding}, {"lm_head", Role::head},
    {attention_output_suffix, Role::attention_o, false, true}, {"output.weight", Role::head},
    {"ffn_gate_inp", Role::router}, {"router", Role::router}, {"norm", Role::norm}, {".bias", Role::bias},
    {"q_proj", Role::attention_q}, {"attn_q", Role::attention_q},
    {"k_proj", Role::attention_k}, {"attn_k", Role::attention_k},
    {"v_proj", Role::attention_v}, {"attn_v", Role::attention_v},
    {"o_proj", Role::attention_o}, {"attn_output", Role::attention_o},
    {"down", Role::dense_down}, {"gate", Role::dense_gate}, {"up", Role::dense_up}
});

template<std::size_t N, std::size_t M>
constexpr auto join_roles(const std::array<RolePattern, N>& first, const std::array<RolePattern, M>& last) {
    std::array<RolePattern, N + M> roles{};
    for (std::size_t i = 0; i < N; ++i) roles[i] = first[i];
    for (std::size_t i = 0; i < M; ++i) roles[N + i] = last[i];
    return roles;
}

inline constexpr auto language_roles = join_roles(
    std::array{RolePattern{"embed", Role::embedding}}, projection_roles);
inline constexpr FormatId plain_floats[] = {{"plain.f32", 1}, {"plain.f16", 1}, {"plain.bf16", 1}};
inline constexpr FormatId mul1_linear[] = {
    {"plain.f32", 1}, {"plain.f16", 1}, {"plain.bf16", 1}, {"exl3.mul1.tiles16", 1}};

struct FamilySchema {
    std::string_view family;
    std::span<const FormatId> linear;
    std::span<const FormatId> plain = plain_floats;
    std::span<const RolePattern> roles = language_roles;
    bool transformed = false, native_fp8 = false, channel_quant = false;
    bool text_only = false;
    std::span<const FormatId> lookup = {};
    bool unsigned_trellis = false, fixed_mul1 = false;
    std::string_view text_prefix = {}, text_head = {};
};

Status bind_model(const TensorIndex&, const FamilySchema&, WeightMap&);

} // namespace strix::weight::detail
