#include "schema.hpp"

namespace strix::weight {

Status bind_minimax(const TensorIndex& index, WeightMap& out) {
    return detail::bind_model(index, {.family = "minimax", .linear = detail::mul1_linear,
        .transformed = true, .unsigned_trellis = true, .fixed_mul1 = true}, out);
}

} // namespace strix::weight
