#include "strix/core/screen_head_iu4_bind.hpp"

using namespace strix::core::screen_head_iu4;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("IU4 binding contract");
}

int main() {
    constexpr unsigned n = 101;
    std::vector<std::uint8_t> codes(n * width / 2);
    std::vector<std::uint16_t> scales(n * width / 64, 0x3c00);
    std::vector<float> x(max_rows * width);
    for (unsigned t = 0; t < max_rows; ++t) {
        for (unsigned j = 0; j < width / 2; ++j) {
            const bool negative = (j & (1U << t)) != 0;
            codes[(t + 1) * width / 2 + j] = negative ? 15 : 1;
            x[t * width + 2 * j] = negative ? -1.f : 1.f;
        }
    }
    const Binding head(codes, scales);
    check(head.vocabulary() == n);
    const Options policy{1, 1};
    for (unsigned rows = 1; rows <= max_rows; ++rows) {
        const auto batch = std::span(x).first(rows * width);
        const auto out = head.argmax_batch(batch, policy);
        check(out.size() == rows);
        for (unsigned t = 0; t < rows; ++t) {
            const auto one = head.argmax_single(batch.subspan(t * width, width), policy);
            check(one.id == t + 1 && one.score == width / 2 && !one.exhaustive);
            check(out[t].id == one.id && out[t].score == one.score && !out[t].exhaustive &&
                  out[t].survivors == one.survivors && out[t].candidates == one.candidates);
        }
    }
    const auto first = std::span(x).first(width);
    check(head.argmax_single(first, Options{.greedy = false}).exhaustive);
    auto rejects = [](auto call) {
        try { call(); } catch (const std::invalid_argument &) { return; }
        check(false);
    };
    rejects([&] { (void)head.argmax_single(x); });
    rejects([&] { (void)head.argmax_batch({}); });
    rejects([&] { (void)head.argmax_batch(first, Options{1, 2}); });
    x.resize((max_rows + 1) * width);
    rejects([&] { (void)head.argmax_batch(x); });
}
