#include "strix/core/rot_lut325_launch.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace strix::core::rot_lut325 {

void moe(View matrix, std::span<const float> x, unsigned inputs, Routes routes, std::span<float> output) {
    const auto shape = matrix.shape();
    const auto p = plan(shape, inputs, routes);
    if (!p || !p.top_k || x.size() != p.x_floats || output.size() != p.output_floats)
        throw std::invalid_argument("rot-lut325: invalid routed projection");
    for (const auto id : routes.ids)
        if (id >= shape.experts) throw std::out_of_range("rot-lut325: expert outside bank");
    const bool combine = !routes.coefficients.empty();
    std::vector<float> projection(combine ? shape.rows : 0U);
    for (std::size_t i = 0; i < p.projections; ++i) {
        const auto r = i / p.top_k;
        auto y = output.subspan((combine ? r : i) * shape.rows, shape.rows);
        const auto row = x.subspan((routes.slot_inputs ? i : r) * shape.columns, shape.columns);
        gemv(matrix, row, 1, combine ? std::span(projection) : y, routes.ids[i]);
        if (combine) {
            if (i % p.top_k == 0) std::fill(y.begin(), y.end(), 0.0F);
            for (unsigned n = 0; n < shape.rows; ++n)
                y[n] = std::fma(routes.coefficients[i], projection[n], y[n]);
        }
    }
}

}  // namespace strix::core::rot_lut325
