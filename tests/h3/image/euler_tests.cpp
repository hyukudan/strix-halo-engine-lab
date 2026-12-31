#include "h3/block/image_policy.hpp"
#include "h3/block/image_euler.hpp"
#include <cstring>

using namespace strix::h3::block;

int main() {
    if (image_warmup_count(false, {}) != 0 || image_warmup_count(true, {}) != 1 ||
        image_warmup_count(true, 0) != 0 || image_warmup_count(false, 3) != 3)
        throw std::runtime_error("image warmup defaults or override");
    const PddContext bank{{1.0F, 0.75F, 0.5F, 0.5F, 0.25F, 0.125F, 0.0F}};
    if (pdd_index(&bank, 0.625F, 6) != 1 || pdd_index(&bank, 0.5F, 6) != 2 ||
        pdd_index(&bank, 0.13F, 6) != 5 || pdd_index(&bank, 0.0625F, 6) != 5 ||
        pdd_index(&bank, 0.0F, 0) != 6)
        throw std::runtime_error("PDD nearest sigma or tie order");
    auto reject = [](const PddContext* context, float sigma, std::uint32_t count) {
        try { (void)pdd_index(context, sigma, count); }
        catch (const std::runtime_error&) { return; }
        throw std::runtime_error("invalid fused PDD selection accepted");
    };
    reject(nullptr, 1, 6);
    reject(&bank, 1, 5);
    reject(&bank, 0, 6);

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
    for (bool resident : {false, true, true}) {
        int calls = 0;
        warmup_image_step(cfg, noise, in, resident, [&](const AvState& x, float sigma, ImageEulerStep* step) {
            ++calls;
            if (sigma != cfg.sigmas.front() || resident != (step != nullptr))
                throw std::runtime_error("warmup route");
            if (step) {
                cursor.begin(step);
                if (step->index || step->dt != cfg.sigmas[1] - sigma || step->rows != expected.front())
                    throw std::runtime_error("warmup device input");
                step->rows.front() = 99;
                cursor.commit(*step);
            } else if (patchify_video(x.video.data(), 1, in.H, in.W) != expected.front())
                throw std::runtime_error("warmup host input");
        });
        if (calls != 1) throw std::runtime_error("warmup call count");
    }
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
