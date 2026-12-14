#include "schema.hpp"

namespace strix::weight {

Status bind_h3(const TensorIndex& index, WeightMap& out) {
    static constexpr FormatId linear[] = {
        {"plain.f32", 1}, {"plain.f16", 1}, {"plain.bf16", 1},
        {"linear.i8-channel-convrot256", 1}, {"linear.w4a8-grouped", 1}};
    static constexpr FormatId lookup[] = {{"plain.f32", 1}};
    // H3 has standalone tables, and no generic "embed" alias.
    static constexpr auto roles = detail::join_roles(std::to_array<detail::RolePattern>({
        {"adaln_t_table", Role::lookup_row, true}, {"rope.inv_freq", Role::auxiliary, true}
    }), detail::projection_roles);
    return detail::bind_model(index, {.family = "h3", .linear = linear, .roles = roles,
        .channel_quant = true, .lookup = lookup}, out);
}

} // namespace strix::weight
