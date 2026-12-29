#include "strix/models/magi2/magi2_dit_step.hpp"

#include <cassert>
#include <limits>

namespace {
using namespace strix::magi2;
using namespace strix::magi2::dit;

struct DeviceProbe {
    struct State { bool ran = false; };
    int evaluations = 0;
    State embed(const Evaluation&) { return {}; }
    friend void stack(State& state, DeviceProbe&) { state.ran = true; }
    Latents denoise_device(const Evaluation& eval, State& state) {
        assert(state.ran);
        ++evaluations;
        return {std::vector<float>(eval.video.size(), 1), std::vector<float>(eval.audio.size(), 2)};
    }
};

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

    std::vector<float> embed(const Evaluation& eval) {
        const auto x = eval.video;
        initial.assign(x.begin(), x.end());
        return initial;
    }

    Latents velocity(const Evaluation& eval, std::span<const float> x) const {
        Latents v{{x.begin(), x.end()}, std::vector<float>(eval.audio.size(), 0)};
        for (auto& value : v.video) value /= 2;
        if (poison) v.video.front() = std::numeric_limits<float>::infinity();
        return v;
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
    std::vector<float> noise(48, 1), image(48, 0), audio(64, 2);
    const Noise still{noise, 1}, movie{noise, 1, audio};
    DeviceProbe device;
    const auto result = denoise({Mode::t2v, movie}, device, {.steps = 2});
    assert(device.evaluations == 2);
    assert(result.video == std::vector<float>(48, 0) && result.audio == std::vector<float>(64, 0));
    const std::array refs{ReferenceRow{}};
    for (Mode mode : {Mode::t2i, Mode::t2v, Mode::i2i, Mode::i2v, Mode::r2v}) {
        Input in{mode, mode == Mode::t2i || mode == Mode::i2i ? still : movie};
        if (mode == Mode::i2i || mode == Mode::i2v) in.image = image;
        if (mode == Mode::i2i) in.strength = .25f;
        if (mode == Mode::r2v) in.references = refs;
        Probe a, b;
        const auto y = denoise(in, a, {.steps = 1});
        assert(y.video == denoise(in, b, {.steps = 1}).video);
        a.verify();
        b.verify();
        const float start = mode == Mode::i2i ? .25f : mode == Mode::i2v ? 0.f : 1.f;
        for (std::size_t i = 0; i < noise.size(); ++i) {
            assert(a.initial.at(i) == start);
            assert(y.video.at(i) == (mode == Mode::i2v ? 0 : start - (start + (4 * 2 + 36 * 133) / 8192.f) / 2));
        }
    }
    assert(initialize({Mode::i2i, still, image, 0}).video == image);
    assert(initialize({Mode::i2i, still, image, 1}).video == noise);
    rejects([&] { initialize({Mode::i2i, still}); });
    rejects([&] { initialize({Mode::t2i, still, image}); });
    rejects([&] { initialize({Mode::i2v, movie, image, .5f}); });
    rejects([&] { initialize({Mode::r2v, movie}); });
    rejects([&] { initialize({Mode::t2v, still}); });
    References sources;
    sources.audio.push_back({std::vector<float>(64, 3), 1, 1, 1, 0});
    sources.images.push_back({std::vector<float>(96, 4), 1, 1, 2});
    sources.videos.push_back({std::vector<float>(96, 5), 2});
    sources.videos[0].latent[3] = 9;
    const auto rows = reference_rows(sources, movie, 3, {});
    assert(rows.size() == 5 && rows[0].audio && rows[0].coords[0] == 7);
    assert(rows[1].coords[0] == 6 && rows[2].coords[3] == 1);
    assert(std::abs(rows[1].coords[1] - 5.2f) < 1e-5f);
    assert(rows[3].coords[0] == 7 && rows[4].values[1] == 9 && rows[4].values[48] == 0);
    assert(std::abs(rows[3].coords[1] - 10.2f) < 1e-5f);
    assert(std::abs(rows[4].coords[1] - 11.4f) < 1e-5f);
    assert(std::abs(rows[0].coords[1] - 10.2f - 2.5f / 43.066f) < 1e-5f);
    sources.audio[0].parent = 1;
    rejects([&] { reference_rows(sources, movie, 3, {}); });
    Probe bad;
    bad.broken = true;
    auto x = noise;
    rejects([&] { layer(0, x, bad); });
    bad.trace.clear();
    bad.broken = false;
    bad.poison = true;
    rejects([&] { denoise({Mode::t2i, still}, bad, {}); });
    try { layer(40, x, bad); assert(false); }
    catch (const std::out_of_range&) {}
}
