#include "strix/core/screen_head_iu4_device.cuh"

using namespace strix::core::screen_head_iu4;
namespace dev = strix::core::screen_head_iu4::device;
namespace impl = dev::detail;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("IU4 device contract");
}

template<unsigned W>
static void projections() {
    static_assert(sizeof(dev::Index<W>::first) == 67108864);
    static_assert(sizeof(dev::Index<W>::last) == dev::vocab * ((W - prefix) / 8));
    std::array<std::uint8_t, W / 2> codes{};
    std::array<std::uint16_t, W / 64> scales{};
    for (unsigned j = 0; j < codes.size(); ++j) codes[j] = std::uint8_t(j * 37);
    for (unsigned j = 0; j < scales.size(); ++j) scales[j] = std::uint16_t(0x3800 + j);
    MatrixFor<W> weights{codes.data(), scales.data()};
    auto verify = []<unsigned N>(auto read, unsigned offset) {
        Plane<N> actual, expected;
        const Stats a = impl::project(read, offset, actual);
        const Stats b = rotate([&](unsigned j) { return read(offset + j); }, expected);
        check(a.mean == b.mean && a.norm == b.norm && a.residual == b.residual);
        check(std::equal(actual.bits, actual.bits + N / 32, expected.bits));
    };
    verify.template operator()<prefix>(weights, 0);
    verify.template operator()<W - prefix>(weights, prefix);
    std::vector<float> x(W * max_rows);
    for (unsigned t = 0; t < max_rows; ++t) {
        for (unsigned j = 0; j < W; ++j)
            x[t * W + j] = float(int((t + j) % 17) - 8);
        verify.template operator()<prefix>(impl::Hidden{x.data()}, t * W);
        verify.template operator()<W - prefix>(impl::Hidden{x.data()}, t * W + prefix);
    }
}

// Simulate the comparator stages and right-child certificates over the
// complete vocabulary, including ties spanning every merge level.
static void selection() {
    std::vector<Entry> pool(dev::vocab);
    for (unsigned i = 0; i < dev::vocab; ++i)
        pool[i] = {i, double((i * 43) % 137), double(i % 997), 0};
    auto expected = pool;
    std::sort(expected.begin(), expected.end(), [](Entry a, Entry b) {
        return a.rank == b.rank ? a.id < b.id : a.rank > b.rank;
    });
    constexpr unsigned n = dev::tile;
    auto stage = [](Entry *run, unsigned span) {
        for (unsigned gap = span / 2; gap; gap /= 2)
            for (unsigned i = 0; i < n / 2; ++i) impl::compare(run, i, span, gap);
    };
    for (unsigned base = 0; base < dev::vocab; base += n)
        for (unsigned span = 2; span <= n; span *= 2) stage(pool.data() + base, span);
    double excluded = dev::empty;
    for (unsigned step = n; step < dev::vocab; step *= 2) {
        for (unsigned base = 0; base < dev::vocab; base += 2 * step) {
            for (unsigned i = 0; i < n; ++i) {
                auto &a = pool[base + i];
                auto &b = pool[base + step + n - 1 - i];
                if (impl::before(b.rank, b.id, a.rank, a.id)) std::swap(a, b);
                excluded = impl::maximum(excluded, b.bound);
            }
            stage(pool.data() + base, n);
        }
    }
    for (unsigned i = 0; i < n; ++i) check(pool[i].id == expected[i].id);
    double limit = dev::empty;
    for (unsigned i = n; i < dev::vocab; ++i) limit = std::max(limit, expected[i].bound);
    check(limit == excluded);
}

int main() {
    for (unsigned t = 1; t <= max_rows; ++t) check(dev::admits(t, {}));
    check(!dev::admits(0, {}) && !dev::admits(9, {}) && !dev::admits(1, {257, 1}));
    check(!dev::admits(1, {1, 0}) && !dev::admits(1, {1, 2}));
    check(!dev::admits(1, {1, 1, -1}) && !dev::admits(1, {1, 1, -dev::empty}));
    check(dev::admits(8, {1, 1, 0, false}));
    projections<3072>();
    projections<5632>();
    selection();
    const Entry run[] = {{9, 0, 0, 0}, {2, 0, 0, 0}};
    double scores[] = {7, 5};
    const auto winner = impl::decide(run, scores, 6, {2, 2});
    check(winner.id == 9 && winner.score == 7 && !winner.exhaustive);
    check(impl::decide(run, scores, 7, {2, 2}).exhaustive);
    check(impl::decide(run, scores, 0, {2, 2, 2}).exhaustive);
    scores[1] = 7;
    const auto tie = impl::decide(run, scores, dev::empty, {2, 2});
    check(tie.id == 2 && tie.exhaustive);
}
