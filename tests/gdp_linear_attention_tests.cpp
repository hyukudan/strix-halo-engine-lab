#include "strix/attn/gdp_linear_attention.hpp"
using namespace strix::attn;
int main() {
    gdp::State state({1, 1, 1, 4, 3, -20, 1e-8f, false, 1e-8f});
    float kernel[] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0}, input[] = {1, 1, 1}, beta[] = {0, 0, 0},
          zero[] = {0}, one[] = {1};
    auto run = [&] { return state.step(input, kernel, beta, zero, zero, zero, one, one); };
    if (run()[0] != 0)
        return 1;
    float a = 1.f / (1.f + std::exp(-1.f));
    if (std::abs(run()[0] - 1.f) > 1e-5f || std::abs(state.recurrent()[0] - 0.875f * a) > 1e-5f)
        return 2;
    run();
    if (std::abs(state.recurrent()[0] - 0.875f * a * 1.0625f) > 1e-5f)
        return 3;
    float lanes[] = {1, 2, 3};
    auto y = wide_residual(lanes, beta, beta, beta, one, 0.1f);
    if (y[0] != 3 || std::abs(lanes[2] - 3.85f) > 1e-5f)
        return 4;
    try {
        state.step(input, kernel, zero, zero, zero, zero, one, one);
        return 5;
    } catch (const std::invalid_argument &) {
    }
}
