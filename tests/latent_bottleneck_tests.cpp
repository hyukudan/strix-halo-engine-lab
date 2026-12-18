#include "strix/moe/latent_bottleneck.hpp"
using namespace strix::moe::latent;
int main() {
    std::vector<std::uint8_t> unit(512), twice(512), scale(32, 127);
    unit[0] = 2;
    twice[0] = 4;
    Matrix a{unit, scale}, b{twice, scale};
    Expert experts[] = {{a, a}, {a, b}, {b, b}};
    Vector ones(32, 1), select(32);
    select[0] = 1;
    float x[] = {1}, gate[] = {0, 0, 0}, bias[] = {0, std::log(3.f), -5}, shortcut[] = {2};
    Weights weights{gate, bias, ones, ones, select, select, select, experts};
    Contract c{1, 32, 32, 3, 2, 3.16f, 1.f, 0};
    // Bias selects IDs 1 and 0, but both have sigmoid mass 1/2.
    // The shortcut drives the routed branch only. Normalize the mixture.
    auto expected = [](float v) { return 1 + v / std::sqrt(1 + v * v / 32); };
    if (std::abs(forward(c, weights, x, shortcut)[0] - expected(3.16f * 6)) > 1e-5f)
        return 1;
    c.top_k = 1;
    if (std::abs(forward(c, weights, x)[0] - expected(3.16f * 2)) > 1e-5f)
        return 2;
    c.top_k = 4;
    try {
        forward(c, weights, x);
        return 3;
    } catch (const std::invalid_argument &) {
    }

    // Equal, very negative logits select the first ten by ID without underflow.
    Vector router(512, -1000.f), biases(512);
    std::vector<Expert> group(512, Expert{b, b});
    std::fill_n(group.begin(), 10, Expert{a, a});
    weights.gate = router;
    weights.bias = biases;
    weights.experts = group;
    c.experts = 512;
    c.top_k = 10;
    auto result = forward(c, weights, x);
    if (!(std::abs(result[0] - expected(3.16f)) < 1e-5f))
        return 4;
    unit[0] = 0xa2;
    scale[0] = 128;
    if (a.apply(ones, 32)[0] != 0 || a.apply(select, 32)[0] != 2)
        return 5;
}
