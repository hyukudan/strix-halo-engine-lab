#include "strix/models/nemochonk/nano_draft_v2_forward.hpp"
#include "strix/weight/formats/ieee_half.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

using namespace strix::models::nemochonk::nano_draft_v2;
using Vec = std::vector<float>;
using Tiny = Forward<3, 2>;
static_assert(Forward<>::state_size == 3 * 1536);

template<class F>
void rejects(F f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    assert(false);
}

// Independent allocating reference: materialize every affine and gate vector.
Vec affine(Values matrix, Values x, Values bias = {}) {
    Vec y(matrix.size() / x.size());
    for (std::size_t row = 0; row < y.size(); ++row) {
        for (std::size_t col = 0; col < x.size(); ++col)
            y[row] += x[col] * matrix[row * x.size() + col];
        if (!bias.empty()) y[row] += bias[row];
    }
    return y;
}

Vec normalized(Vec x, Values gamma) {
    float sum = 0;
    for (float v : x) sum += v * v;
    const float factor = 1.f / std::sqrt(sum / static_cast<float>(x.size()) + 0x1p-23f);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = (x[i] * factor) * gamma[i];
    return x;
}

Vec recurrent(const GruWeights& g, Values input, Values old) {
    auto a = affine(g.ih, input, g.bias_ih);
    auto b = affine(g.hh, old, g.bias_hh);
    Vec result(3);
    for (unsigned j = 0; j < 3; ++j) {
        float reset = 1.f / (1.f + std::exp(-(a[j] + b[j])));
        float update = 1.f / (1.f + std::exp(-(a[j+3] + b[j+3])));
        float candidate = std::tanh(a[j+6] + reset * b[j+6]);
        result[j] = update * old[j] + (1.f - update) * candidate;
    }
    return result;
}

void exercise(bool half) {
    Header header{};
    header.teacher_dim = 2;
    header.vocab = 5;
    header.tap_mix = {0.5, 1.5, 1.0};
    std::map<std::string, Vec> data;
    unsigned seed = 17;
    auto fill = [&](std::string name, unsigned count, bool matrix = false) {
        for (unsigned i = 0; i < count; ++i) {
            seed = seed * 1664525u + 1013904223u;
            float v = static_cast<float>(seed >> 24) / 257.f - 0.5f;
            if (half && matrix) {
                std::uint16_t bits{};
                if (!strix::weight::ieee_half::encode_finite(v, bits))
                    throw std::runtime_error("FP16 conversion failed");
                v = strix::weight::ieee_half::decode(bits);
            }
            data[name].push_back(v);
        }
    };
    fill("fuse.0.weight", 6);
    fill("fuse.1.weight", 18, true);
    fill("fuse.2.weight", 3);
    fill("embedding.weight", 10, true);
    for (unsigned l = 0; l < 2; ++l) {
        auto suffix = std::to_string(l);
        fill("decoder.weight_ih_l" + suffix, l ? 27 : 18, true);
        fill("decoder.weight_hh_l" + suffix, 27, true);
        fill("decoder.bias_ih_l" + suffix, 9);
        fill("decoder.bias_hh_l" + suffix, 9);
    }
    fill("norm.weight", 3);
    fill("project.weight", 6, true);
    auto w = bind_weights(header, [&](const std::string& name) -> Values { return data.at(name); });
    Tiny model(w, header.teacher_dim, header.vocab);
    assert(model.scratch_size() == 6 && model.state_size == 9);
    Vec state(9), scratch(6), logits(5);
    Vec taps{2, -4, 6, 2, -3, 7};
    rejects([&] { Tiny invalid(w, 2, 6); });
    rejects([&] { model.initialize(Values(taps).first(5), state, scratch); });
    model.initialize(taps, state, scratch);
    auto mixed = normalized({1, -2, 9, 3, -3, 7}, w.fuse_in);
    auto anchor = normalized(affine(w.fuse_matrix, mixed), w.fuse_out);
    auto lower = anchor;
    auto upper = anchor;
    auto check_state = [&] {
        Vec expected = anchor;
        expected.insert(expected.end(), lower.begin(), lower.end());
        expected.insert(expected.end(), upper.begin(), upper.end());
        assert(state == expected);
    };
    rejects([&] { model.step(5, state, scratch, logits); });
    rejects([&] { model.step(0, state, Buffer(scratch).first(4), logits); });
    rejects([&] { model.step(0, state, scratch, Buffer(logits).first(4)); });
    check_state();
    for (unsigned token : {3u, 0u, 4u, 1u}) {
        model.step(token, state, scratch, logits);
        lower = recurrent(w.decoder[0], w.embedding.subspan(2 * token, 2), lower);
        upper = recurrent(w.decoder[1], lower, upper);
        check_state();
        Vec readout = upper;
        for (unsigned i = 0; i < 3; ++i) readout[i] += anchor[i];
        auto features = affine(w.project, normalized(readout, w.norm));
        assert(logits == affine(w.embedding, features));
        for (float v : logits) assert(std::isfinite(v));
    }
}

int main() {
    exercise(false);
    exercise(true);
    Vec scores{-1, 4, 2, 4, 3};
    std::array<std::size_t, 3> ids{};
    top_k(scores, ids);
    assert(argmax(scores) == 1 && ids[0] == 1 && ids[1] == 3 && ids[2] == 4);
    rejects([&] { top_k(Values(scores).first(2), ids); });
    rejects([] { (void)argmax({}); });
    std::puts("PASS Nano V2 CPU forward");
}
