#include "strix/core/rot_lut225_launch.hpp"
#include "strix/core/rot_lut275_launch.hpp"
#include "strix/core/rot_lut325_launch.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace strix::core {
namespace {

// The routed CPU reference of a pair format N: gather, the format's gemv per slot, ordered FMA combine.
template <class View, class Gemv>
void routed(const char* name, View matrix, std::span<const float> x, unsigned inputs, rot_lut325::Routes routes,
            std::span<float> output, Gemv gemv) {
    const auto shape = matrix.shape();
    const auto p = rot_lut325::plan_for(shape, inputs, routes);
    if (!p || !p.top_k || x.size() != p.x_floats || output.size() != p.output_floats)
        throw std::invalid_argument(std::string(name) + ": invalid routed projection");
    for (const auto id : routes.ids)
        if (id >= shape.experts) throw std::out_of_range(std::string(name) + ": expert outside bank");
    const bool combine = !routes.coefficients.empty();
    std::vector<float> projection(combine ? shape.rows : 0U);
    for (std::size_t i = 0; i < p.projections; ++i) {
        const auto r = i / p.top_k;
        auto y = output.subspan((combine ? r : i) * shape.rows, shape.rows);
        const auto row = x.subspan((routes.slot_inputs ? i : r) * shape.columns, shape.columns);
        gemv(matrix, row, combine ? std::span(projection) : y, routes.ids[i]);
        if (combine) {
            if (i % p.top_k == 0) std::fill(y.begin(), y.end(), 0.0F);
            for (unsigned n = 0; n < shape.rows; ++n)
                y[n] = std::fma(routes.coefficients[i], projection[n], y[n]);
        }
    }
}

}  // namespace

void rot_lut325::moe(View matrix, std::span<const float> x, unsigned inputs, Routes routes, std::span<float> output) {
    routed("rot-lut325", matrix, x, inputs, routes, output,
           [](View m, std::span<const float> row, std::span<float> y, unsigned expert) { gemv(m, row, 1, y, expert); });
}

void rot_lut275::moe(View matrix, std::span<const float> x, unsigned inputs, Routes routes, std::span<float> output) {
    routed("rot-lut275", matrix, x, inputs, routes, output,
           [](View m, std::span<const float> row, std::span<float> y, unsigned expert) { gemv(m, row, 1, y, expert); });
}

void rot_lut225::moe(View matrix, std::span<const float> x, unsigned inputs, Routes routes, std::span<float> output) {
    routed("rot-lut225", matrix, x, inputs, routes, output,
           [](View m, std::span<const float> row, std::span<float> y, unsigned expert) { gemv(m, row, 1, y, expert); });
}

}  // namespace strix::core
