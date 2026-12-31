#include "strix/models/nemochonk/nano_screen_head_bind.hpp"

#include <cstring>
#include <sstream>

using Head = strix::nemochonk::NanoScreenHead;
static_assert(Head::admits_rotation("turbo", 1, true, false));
static_assert(Head::admits_rotation("turbo", 1, true, false, 1));
static_assert(Head::admits_rotation("turbo", 1, true, false, 2));
static_assert(Head::admits_rotation("turbo", 1, true, false, 3));
static_assert(!Head::admits_rotation("turbo", 1, true, false, 4));
static_assert(!Head::admits_rotation("exact", 1, true, false));
static_assert(!Head::admits_rotation("fast", 1, true, false));
static_assert(!Head::admits_rotation("turbo", 2, true, false));
static_assert(!Head::admits_rotation("turbo", 1, false, false));
static_assert(!Head::admits_rotation("turbo", 1, true, true));
static_assert(Head::prefix_bytes == 67108864 && Head::code_bytes == 402653184 &&
              Head::scale_count == 12582912);

template<class Error, class F>
void rejects(F action) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected rejection");
}

static void batch_identity() {
    static_assert(Head::admits_mask(1, true) && !Head::admits_mask(1, false));
    // Two unit weights per slot in distinct G64 groups. A peak of 127
    // gives Q8_1 scale one. Five raw winners become lower-ID ties.
    constexpr unsigned m = 8;
    std::vector<float> x(m * Head::width);
    std::vector<std::uint8_t> codes(2 * m * Head::width / 2);
    std::vector<std::uint16_t> scales(2 * m * Head::width / 64, 0x3c00);
    for (unsigned t = 0; t < m; ++t) {
        const unsigned j = t * 64;
        codes[t * Head::width + j / 2] = 1;
        codes[t * Head::width + (Head::width + j) / 2] = 0x10;
        auto *row = x.data() + t * Head::width + j;
        row[0] = 1.2f;
        row[1] = t == 0 || t == 4 || t == 6 ? 0.8f : 1.4f;
        row[2] = 127;
    }
    strix::core::screen_head_iu4::ScreenHead head(codes, scales);
    const auto raw = head.run(x, {2, 1, 0, false});
    for (auto &v : x) v = std::nearbyint(v);
    const auto incumbent = head.run(x, {2, 1, 0, false});
    const auto &selected = Head::admits_mask(m, true) ? raw : incumbent;
    for (unsigned t = 0; t < m; ++t) {
        const unsigned expected = 2 * t;
        if (raw[t].id != expected + unsigned(t != 0 && t != 4 && t != 6) ||
            selected[t].id != expected || selected[t].score != 1)
            throw std::runtime_error("T8 activation identity");
    }
}

int main() {
    batch_identity();
    // A valid shared one-token vocabulary is not a Nano head.
    std::vector<std::uint8_t> codes(Head::width / 2);
    std::vector<std::uint16_t> scales(Head::width / 64, 0x3c00);
    rejects<std::invalid_argument>([&] { (void)Head::bind(codes, scales); });

    std::vector<float> rows(9 * Head::width);
    for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = static_cast<float>(i) - 42.5f;
    std::ostringstream out;
    auto input = std::span(rows);
    Head::dump_hidden(out, input.first(Head::width));
    Head::dump_hidden(out, input.subspan(Head::width));
    if (out.view().size() != input.size_bytes() ||
        std::memcmp(out.view().data(), rows.data(), input.size_bytes()))
        throw std::runtime_error("hidden.f32 byte order or framing");
    rejects<std::invalid_argument>([&] { Head::dump_hidden(out, {}); });
    rejects<std::invalid_argument>([&] { Head::dump_hidden(out, input.subspan(1)); });
    rows.back() = std::numeric_limits<float>::infinity();
    rejects<std::invalid_argument>([&] { Head::dump_hidden(out, rows); });
    if (out.view().size() != input.size_bytes()) throw std::runtime_error("partial invalid dump");
    out.setstate(std::ios::badbit);
    rejects<std::ios_base::failure>([&] { Head::dump_hidden(out, input.first(Head::width)); });

    codes.resize(Head::code_bytes);
    scales.resize(Head::scale_count, 0x3c00);
    rejects<std::invalid_argument>([&] { (void)Head::bind(codes, std::span(scales).subspan(1)); });
    std::fill_n(codes.end() - Head::width / 2, Head::width / 2, 0x11);
    const auto head = Head::bind(codes, scales);
    std::fill(rows.begin(), rows.end(), 1.0f);
    rejects<std::invalid_argument>([&] { (void)head.argmax_batch(rows); });
    for (unsigned t = 1; t <= 8; ++t) {
        input[(t - 1) * Head::width] = static_cast<float>(t);
        const auto batch = head.argmax_batch(input.first(t * Head::width));
        if (batch.size() != t) throw std::runtime_error("batch size");
        for (unsigned i = 0; i < t; ++i)
            if (batch[i].id != Head::vocab - 1 || batch[i].score != Head::width + i ||
                batch[i].exhaustive)
                throw std::runtime_error("Nano screened argmax");
    }
}
