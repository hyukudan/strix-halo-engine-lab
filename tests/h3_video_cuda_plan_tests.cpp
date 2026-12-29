#include "h3/cuda/h3_cuda_input.hpp"
#include "strix/h3/h3_video_cuda_plan.hpp"

#include <cassert>
#include <cstdio>
#include <initializer_list>

using namespace strix::h3::video;

static void check_seams(const Plan& p) {
    assert(p);
    const auto& r = p.request;
    int next = 0;
    std::int64_t sample = 0;
    for (int i = 0; i < p.count(); ++i) {
        const Tile t = p.tile(i);
        assert(t.output.begin == next && t.output.size() > 0);
        assert(t.audio.begin == sample && Bytes(t.audio.size()) * 8 <= p.budget.audio_stream);
        sample = t.audio.end;
        assert(sample == t.output.end * r.sample_rate / r.fps);
        const int extent = (r.kernel - 1) * r.dilation;
        assert(t.conv_input.size() + t.pad_left + t.pad_right == t.output.size() + extent);
        assert(!t.pad_left || t.conv_input.begin == 0);
        assert(!t.pad_right || t.conv_input.end == r.frames);
        assert(t.keys.begin == 0 && t.keys.end == r.frames);
        for (; next < t.output.end; ++next) {
            const Span keys = p.keys_for(next);
            assert(keys.begin == 0 && keys.end == r.frames);
            assert(p.packed_keys().begin == 0 && p.packed_keys().end == r.packed_tokens);
            for (int j = 0; j < r.kernel; ++j) {
                const auto local = next - t.output.begin + j * r.dilation;
                const int global = next + j * r.dilation - (r.causal_conv ? extent : extent / 2);
                const bool real = local >= t.pad_left && local < t.pad_left + t.conv_input.size();
                assert(real == (global >= 0 && global < r.frames));
                if (real) assert(t.conv_input.begin + local - t.pad_left == global);
            }
        }
    }
    assert(next == r.frames && p.tile(p.count()).output.size() == 0);
}

static void check_image_input() {
    using namespace strix::h3::block;
    using strix::h3::cuda::validate_image_input;
    const auto layout = PackedLayout::build(2, 1, 4, 4, 0);
    const auto plan = ForwardPlan::build(layout, 0.5F, {});
    StreamInputs image;
    image.T = 1;
    image.H = image.W = 4;
    image.video_x.resize(4 * kVideoPatch);
    image.text.resize(2 * kHidden);
    validate_image_input(layout, plan, image, nullptr);
    const auto reject = [&](auto mutate) {
        auto l = layout;
        auto p = plan;
        auto in = image;
        mutate(l, p, in);
        try {
            validate_image_input(l, p, in, nullptr);
        } catch (const std::invalid_argument&) {
            return;
        }
        assert(false);
    };
    reject([](auto& l, auto&, auto&) { l.segments.pop_back(); });
    reject([](auto& l, auto&, auto&) { ++l.segments[1].stop; });
    reject([](auto& l, auto&, auto&) { ++l.audio_t; });
    reject([](auto&, auto&, auto& in) { in.audio_x.resize(64); });
    reject([](auto&, auto&, auto& in) { in.audio_t = 1; });
    reject([](auto&, auto&, auto& in) { in.cond_video.resize(96); });
    reject([](auto&, auto&, auto& in) { in.text.clear(); });
    reject([](auto&, auto&, auto& in) { in.text.pop_back(); });
    reject([](auto&, auto&, auto& in) { in.video_x.pop_back(); });
    reject([](auto&, auto&, auto& in) { ++in.T; });
    reject([](auto& l, auto&, auto&) { l.img_update.back() = 0; });
    reject([](auto& l, auto&, auto&) { l.img_pos.front() = 0; });
    reject([](auto& l, auto&, auto&) { ++l.seq_len; });
    reject([](auto& l, auto&, auto&) { l.position_ids.pop_back(); });
    reject([](auto&, auto& p, auto&) { p.mod_segments.pop_back(); });
    reject([](auto&, auto& p, auto&) { p.t_vals.clear(); });
    ImageEulerStep step;
    step.rows.resize(image.video_x.size());
    image.video_x.clear();
    validate_image_input(layout, plan, image, &step);
}

int main() {
    check_image_input();
    constexpr Bytes gb = 1000000000;
    Request r{1344, 768, 124};
    r.available = 96 * gb;
    r.reserve = 4 * gb;
    r.weights = 72 * gb;
    r.fast24_bytes = 3 * gb;
    r.transfer_bytes = gb / 2;
    r.audio_scratch = gb / 10;
    r.activation_per_pixel = 256;
    r.packed_tokens = 37734;
    for (int chunk : {1, 2, 7, 17, 124}) {
        r.max_chunk = chunk;
        for (bool causal : {false, true}) {
            r.causal_conv = causal;
            r.dilation = 3;
            check_seams(make_plan(r));
        }
    }
    r.max_chunk = 7;
    const auto partial = make_plan(r);
    assert(partial.chunk == 7 && partial.tile(17).output.size() == 5);
    assert(partial.tile(0).conv_input.end == 7 && partial.tile(0).keys.end == 124);
    assert(partial.keys_for(-1).size() == 0 && partial.keys_for(124).size() == 0);
    r.max_chunk = 0;
    int previous = r.frames + 1;
    for (int h : {480, 720, 1080}) {
        r.height = h;
        r.width = h == 480 ? 854 : h * 16 / 9;
        const Plan p = make_plan(r);
        check_seams(p);
        assert(p.chunk < previous);
        previous = p.chunk;
        const auto& b = p.budget;
        assert(b.weights == r.weights && b.fast24 == r.fast24_bytes && b.transfers == r.transfer_bytes);
        assert(b.audio_stream == r.audio_scratch + 8 * ((Bytes(p.chunk) * 32000 + 23) / 24));
        assert(b.total == b.weights + b.activations + b.fast24 + b.audio_stream +
                          b.packed_kv + b.dit_workspace + b.sparse + b.transfers);
        assert(b.total + r.reserve <= r.available);
        Request capped = r;
        capped.available = b.total + r.reserve;
        assert(make_plan(capped).chunk == p.chunk);
        --capped.available;
        assert(make_plan(capped).chunk == p.chunk - 1);
    }
    const auto rejected = [](Request bad) {
        const auto p = make_plan(bad);
        assert(!p && !p.refusal.empty() && !p.count());
    };
    Request bad = r;
    bad.fps = 0;
    rejected(bad);
    bad = r;
    bad.available = r.weights;
    rejected(bad);
    bad.available += r.reserve;
    rejected(bad);
    bad = r;
    bad.window = 1;
    rejected(bad);
    bad = r;
    bad.max_chunk = 1;
    const auto one = make_plan(bad);
    assert(one && one.budget.packed_kv == Bytes(37734) * 56 * 128 * 4);
    assert(one.budget.sparse > Bytes(295) * 56 * 590 * 4);
    bad.available = one.budget.total + bad.reserve - 1;
    rejected(bad);
    bad = r;
    bad.fast24_bytes = 0;
    rejected(bad);
    bad = r;
    bad.packed_tokens = 0;
    rejected(bad);
    bad = r;
    bad.transfer_bytes = (std::numeric_limits<Bytes>::max)();
    rejected(bad);
    bad = r;
    bad.kernel = (std::numeric_limits<int>::max)();
    rejected(bad);
    std::puts("H3 video host planner PASS");
}
