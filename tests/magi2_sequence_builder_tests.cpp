#include "strix/models/magi2/magi2_sequence_builder.hpp"

#include <cassert>

using namespace strix::magi2;
using namespace strix::magi2::sequence;

template<class F> void rejects(F f) {
    try { f(); } catch (const std::logic_error&) { return; }
    catch (const std::overflow_error&) { return; }
    assert(false);
}

int main() {
    using enum dit::Mode;
    const Builder clip({t2v, 848, 480, 65, 12.5f, 137});
    assert(clip.width() == 53 && clip.height() == 30 && clip.frames() == 17);
    assert(clip.video_rows() == 27030 && clip.audio_len() == 224 && clip.size() == 27391);
    assert(clip.row(54).coords[2] == 1 && clip.row(54).coords[3] == 1);
    assert(std::abs(clip.row(1590).coords[1] - 1.2f) < 1e-6f);
    assert(clip.row(27029).modality == Modality::video);
    assert(clip.row(27030).modality == Modality::audio);
    assert(clip.row(27030).coords[1] == 2.5f / 43.066f);
    assert(clip.row(27254).modality == Modality::text && clip.row(27254).index == 0);
    assert(clip.row(27390).coords[0] == 138);
    const auto mid = clip.step(8);
    assert(mid.video == .875f && mid.audio == .75f);
    assert(mid.video_features[0] == float(std::cos(875.0)));
    assert(mid.audio_features[128] == float(std::sin(750.0)));
    assert(clip.step(0).audio == 1 && clip.step(16).video == 0);
    assert(clip.step(16).video_features[128] == 0);
    assert(clip.row_time(27254, mid) == 0 && clip.row_time(27030, mid) == .75f);
    const Builder conditioned({i2v, 32, 16, 5, 25, 0, 3});
    assert(conditioned.row_time(1, mid) == 0 && conditioned.row_time(2, mid) == mid.video);
    std::vector<float> video(48 * 4), audio(64 * 3);
    std::vector<float> image_plane(48 * 2);
    const auto input = conditioned.input(video, audio, image_plane);
    dit::validate_noise(input.mode, input.noise);
    assert(input.noise.frames == 2 && input.noise.fps == 25);
    rejects([&] { conditioned.noise(video); });
    const Builder referenced({r2v, 32, 16, 5, 25, 2, 3});
    dit::References refs;
    refs.images.push_back({image_plane, 1, 1, 2});
    const auto rows = referenced.reference_rows(refs, referenced.noise(video, audio));
    assert(rows.size() == 2 && rows.front().coords[0] == 5);
    assert(referenced.input(video, audio, {}, 1, rows).references.size() == 2);
    for (auto mode : {t2i, i2i}) {
        const Builder image({mode, 16, 16, 1, 25, 2});
        assert(image.audio_len() == 0 && image.size() == 3 && image.step(0).audio == 0);
        rejects([&] { Builder({mode, 16, 16, 5, 25, 0}); });
    }
    ModelConfig cfg;
    cfg.steps = 2;
    cfg.audio_shift = 1;
    assert(Builder({r2v, 16, 16, 5, 25, 0}, cfg).step(1).audio == .5f);
    rejects([&] { clip.row(clip.size()); });
    rejects([&] { clip.step(17); });
    rejects([] { Builder({t2v, 17, 16, 1, 25, 0}); });
    rejects([] { Builder({t2v, 16, 16, 2, 25, 0}); });
    rejects([] { Builder({t2v, 16, 16, 5, 0, 0}); });
    rejects([] { Builder({t2v, 1048576, 1048576, 5, 25, 0}); });
}
