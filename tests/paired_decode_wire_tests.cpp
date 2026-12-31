#include "strix/dist/paired_decode_wire.hpp"

#include <iostream>
#include <limits>
#include <vector>

using namespace strix::dist::paired_decode;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("paired decode check failed");
}

static void rejects(auto action) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected rejection");
}

static void round_trip(const Batch& batch, unsigned width) {
    const Join join(batch, width);
    std::vector<float> x(join.elements()), y(x.size());
    std::vector<std::uint32_t> wire(join.words(), UINT32_MAX);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = std::sin(static_cast<float>(i)) * (i / width % 2 ? 100.0F : 0.01F);
    std::fill_n(x.begin(), 256, 0.0F);
    join.pack(x, wire);
    join.unpack(wire, y);
    check(join.within_error(x, y));
    for (std::size_t i = 0; i < x.size(); ++i)
        check(std::fabs(x[i] - y[i]) <= (i / width % 2 ? 0.395F : 0.00004F));
    check(y[0] == 0);
    y[0] = 1;
    check(!join.within_error(x, y));
    x[0] = std::numeric_limits<float>::infinity();
    rejects([&] { join.pack(x, wire); });
    wire.pop_back();
    rejects([&] { join.unpack(wire, y); });
}

int main() {
    std::array<Row, 33> rows{};
    for (unsigned i = 0; i < rows.size(); ++i) rows[i] = {i, 42 + i, 9};
    for (unsigned c : {1U, 2U, 3U, 4U, 8U, 16U, 32U}) {
        const auto active = std::span(rows).first(c);
        const Batch tp(Layout::tp2, active), ep(Layout::ep2, active);
        const auto t = payload(tp), e = payload(ep);
        check(tp.rows().size() == c && tp.rows().back() == rows[c - 1]);
        check(t.joins == 72 && t.bf16_bytes == 485376 * c && t.int8_bytes == 244640 * c);
        check(t.saved_bytes() == 240736 * c);
        check(e.joins == 28 && e.bf16_bytes == 43008 * c && e.int8_bytes == 21728 * c);
        check(e.saved_bytes() == 21280 * c);
        round_trip(tp, 3072);
        round_trip(tp, 3840);
        round_trip(ep, 768);
    }

    const auto two = std::span(rows).first(2);
    const Batch a(Layout::tp2, two);
    const Capabilities direct{true}, required{true, false};
    using strix::profile::Name;
    const Batch exact(Layout::tp2, two, Name::standard);
    check(decode_profile(exact.profile_flags()) == Name::standard);
    check(negotiate(exact, direct, exact, direct) == WireFormat::bf16);
    rejects([&] { (void)negotiate(exact, required, exact, direct); });
    rejects([&] { (void)Batch(Layout::tp2, two, Name::quality); });
    rejects([] { (void)decode_profile(turbo_flag); });
    rejects([] { (void)decode_profile(0x83); });
    check(negotiate(a, direct, a, direct) == WireFormat::int8_g256);
    check(negotiate(a, {}, a, direct) == WireFormat::bf16);
    check(negotiate(a, direct, a, {}) == WireFormat::bf16);
    rejects([&] { (void)negotiate(a, required, a, {}); });
    rejects([&] { (void)negotiate(a, direct, Batch(Layout::ep2, two), direct); });
    rejects([&] { (void)negotiate(a, {}, Batch(Layout::tp2, two.first(1)), {}); });
    ++rows[1].route_checksum;
    rejects([&] { (void)negotiate(a, direct, Batch(Layout::tp2, two), {}); });
    --rows[1].route_checksum;
    std::swap(rows[0], rows[1]);
    rejects([&] { (void)negotiate(a, direct, Batch(Layout::tp2, two), direct); });
    rejects([&] { (void)Batch(Layout::tp2, {}); });
    rejects([&] { (void)Batch(Layout::tp2, rows); });
    rows[0] = rows[1];
    rejects([&] { (void)Batch(Layout::tp2, two); });
    rejects([&] { (void)Join(a, 257); });
    std::cout << "paired decode wire tests passed\n";
}
