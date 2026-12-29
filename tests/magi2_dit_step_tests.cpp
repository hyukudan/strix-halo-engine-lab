#include "strix/models/magi2/magi2_dit_step.hpp"

#include <cassert>
#include <limits>

namespace {
using namespace strix::magi2;
using namespace strix::magi2::dit;

struct Probe {
    alignas(16) std::array<std::uint8_t, 8192> codes{};
    alignas(16) std::array<std::uint8_t, 1024> scales{};
    std::array<float, 1> secondary{1};
    std::vector<Op> trace;
    std::vector<float> initial;
    Bytes hooks{}, hits{}, reads{}, routed{}, current{};
    bool broken{}, poison{};

    Probe() {
        codes.fill(0x20);
        scales.fill(0x38);
    }

    Weights bind(Bytes, Op op, Bytes expert) const {
        if (op == Op::routed) {
            assert(expert / uma::width == current && expert % uma::width < 8);
            assert(hooks > 0);
        } else {
            assert(expert == experts_per_layer);
        }
        View v{1, 128, 128, codes, scales, secondary};
        return {v, broken ? View{} : v};
    }

    uma::Counts assignments(Bytes) const {
        assert(trace.back() == Op::router || trace.back() == Op::routed);
        uma::Counts rows{};
        std::fill_n(rows.begin(), 8, 1);
        return rows;
    }

    void residency(Bytes ordinal, Bytes head, const uma::Counts& rows) {
        assert(ordinal * uma::heads + head == hooks && routed == hooks * 8);
        current = head;
        ++hooks;
        uma::HeadPolicy policy(TierPolicy::Mode::pinned, 4);
        const auto receipt = policy.replay(rows);
        hits += receipt.hits;
        reads += receipt.reads;
    }

    void execute(Bytes block, Op op, std::span<float> x, const Weights& w, Bytes) {
        if (op == Op::mhc_attn_pre)
            assert(static_cast<Bytes>(std::count(trace.begin(), trace.end(), op)) == block);
        trace.push_back(op);
        if (op == Op::routed) ++routed;
        if (op == Op::attention || op == Op::dense || op == Op::routed ||
            op == Op::shared || op == Op::modality || op == Op::split || op == Op::merge) {
            float gain = w.first.at(0, 0, 0);
            if (op != Op::split && op != Op::merge) gain *= w.second.at(0, 0, 0);
            for (float& v : x) v += gain / 8192;
        }
    }

    std::vector<float> embed(Input, std::span<const float> x) {
        initial.assign(x.begin(), x.end());
        return initial;
    }

    void denoise(Input, std::span<const float> x, std::span<float> latent) const {
        for (std::size_t i = 0; i < x.size(); ++i) latent[i] -= x[i] / 2;
        if (poison) latent.front() = std::numeric_limits<float>::infinity();
    }

    void verify() const {
        assert(hooks == 576 && hits == 2304 && reads == 2304 && routed == 4608);
        std::vector<Op> expected;
        for (int i = 0; i < 40; ++i) {
            expected.insert(expected.end(), {Op::mhc_attn_pre, Op::attention_norm, Op::attention,
                                             Op::mhc_attn_post, Op::mhc_mlp_pre, Op::mlp_norm});
            if (i < 2 || i >= 38) {
                expected.push_back(Op::dense);
            } else {
                expected.insert(expected.end(), {Op::split, Op::router});
                expected.insert(expected.end(), 128, Op::routed);
                expected.insert(expected.end(), {Op::merge, Op::shared, Op::modality});
            }
            expected.push_back(Op::mhc_mlp_post);
        }
        assert(trace == expected);
    }
};

void rejects(auto fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    assert(false);
}
} // namespace

int main() {
    const std::array noise{1.f, -1.f, 0.f, 2.f}, image{0.f, 1.f, 2.f, -2.f};
    for (Mode mode : {Mode::t2i, Mode::t2v, Mode::i2i, Mode::i2v, Mode::r2v}) {
        const bool text = mode == Mode::t2i || mode == Mode::t2v;
        Input in = text ? Input{mode, noise} : Input{mode, noise, image, .25f};
        Probe a, b;
        const auto y = step(in, a);
        assert(y == step(in, b));
        a.verify();
        b.verify();
        const auto start = text ? noise : std::array{.25f, .5f, 1.5f, -1.f};
        for (std::size_t i = 0; i < start.size(); ++i) {
            assert(a.initial.at(i) == start[i]);
            assert(std::isfinite(y.at(i)));
            assert(y[i] == start[i] - (start[i] + (4 * 2 + 36 * 133) / 8192.f) / 2);
        }
    }
    assert(initialize({Mode::i2i, noise, image, 0}) == std::vector<float>(image.begin(), image.end()));
    assert(initialize({Mode::i2i, noise, image, 1}) == initialize({Mode::t2i, noise}));
    rejects([&] { initialize({Mode::i2i, noise}); });
    rejects([&] { initialize({Mode::t2i, noise, image}); });
    rejects([&] { initialize({Mode::i2v, noise, image, 1.1f}); });
    rejects([&] { initialize({Mode::r2v, noise, image, std::numeric_limits<float>::quiet_NaN()}); });
    Probe bad;
    bad.broken = true;
    auto x = noise;
    rejects([&] { layer(0, x, bad); });
    bad.trace.clear();
    bad.broken = false;
    bad.poison = true;
    rejects([&] { step({Mode::t2i, noise}, bad); });
    try { layer(40, x, bad); assert(false); }
    catch (const std::out_of_range&) {}
}
