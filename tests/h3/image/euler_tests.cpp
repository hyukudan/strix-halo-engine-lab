#include "h3/block/image_policy.hpp"
#include "h3/block/image_euler.hpp"
#include <cstring>

using namespace strix::h3::block;

int main() {
    ImageConfig cfg;
    cfg.sigmas = simple_sigmas(12.0F, 6);
    StreamInputs in;
    in.T = 1;
    in.H = 4;
    in.W = 6;
    std::vector<float> noise(24 * in.H * in.W);
    for (std::size_t i = 0; i < noise.size(); ++i) noise[i] = (float(i) - 271.0F) / 73.0F;
    noise[0] = -0.0F;
    std::vector<std::vector<float>> expected;
    const auto ref = sample_image(cfg, noise, [&](AvState x, float sigma) {
        expected.push_back(patchify_video(x.video.data(), 1, in.H, in.W));
        for (auto& v : x.video) v = bf(tob(-(bf(tob(v)) + sigma)));
        return x;
    });
    std::vector<float> input(noise.size()), head(noise.size());
    ImageEulerCursor cursor;
    const auto result = sample_image_steps(cfg, noise, in, true, [&](const AvState&, float sigma, ImageEulerStep* step) {
        if (!step || std::memcmp(expected.at(step->index).data(), step->rows.data(), noise.size() * sizeof(float)))
            throw std::runtime_error("Euler state mismatch");
        cursor.begin(step);
        ImageEuler init{step->rows.data(), input.data(), nullptr, 0, 0};
        ImageEuler update{step->rows.data(), input.data(), head.data(), sigma, step->dt};
        for (std::size_t i = 0; i < noise.size(); ++i) {
            if (!step->index) init(i);
            head[i] = input[i] + sigma;
            update(i);
        }
        step->complete = step->index == 5;
        cursor.commit(*step);
        return AvState{};
    });
    if (std::memcmp(ref.video.data(), result.video.data(), noise.size() * sizeof(float))) return 1;
    ImageEulerStep stale;
    stale.index = 1;
    try {
        cursor.begin(&stale);
        return 3;
    } catch (const std::invalid_argument&) {}
    in.cond_video.push_back(1);
    try {
        sample_image_steps(cfg, noise, in, true, [](const AvState&, float, ImageEulerStep*) { return AvState{}; });
    } catch (const std::invalid_argument&) {
        return 0;
    }
    return 2;
}
