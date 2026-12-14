#include "schema.hpp"

namespace strix::weight {

Status bind_vision(const TensorIndex& index, WeightMap& out) {
    // Only vision admits arbitrary standalone names.
    static constexpr auto roles = detail::join_roles(detail::language_roles,
        std::array{detail::RolePattern{"", Role::dense_up, true}});
    return detail::bind_model(index, {.family = "vision", .linear = detail::plain_floats, .roles = roles}, out);
}

} // namespace strix::weight
