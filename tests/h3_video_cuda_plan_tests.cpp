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
        assert(t.keys.begin == p.keys_for(next).begin && t.keys.end == t.output.end);
        for (; next < t.output.end; ++next) {
            const Span keys = p.keys_for(next);
            for (int k = 0; k < r.frames; ++k)
                assert((keys.begin <= k && k < keys.end) ==
                       (k <= next && (!r.window || next - k < r.window)));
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

int main() {
    constexpr Bytes gb = 1000000000;
    Request r{1344, 768, 124};
    r.available = 96 * gb;
    r.reserve = 4 * gb;
    r.weights = 72 * gb;
    r.vae_scratch = gb;
    r.audio_scratch = gb / 10;
    r.activation_per_pixel = 256;
    r.kv_per_pixel = 32;
    for (int chunk : {1, 2, 7, 17, 124}) {
        r.max_chunk = chunk;
        for (int window : {0, 1, 9, 200}) {
            r.window = window;
            for (bool causal : {false, true}) {
                r.causal_conv = causal;
                r.dilation = 3;
                check_seams(make_plan(r));
            }
        }
    }
    r.max_chunk = 0;
    r.window = 12;
    int previous = r.frames + 1;
    for (int h : {480, 720, 1080}) {
        r.height = h;
        r.width = h == 480 ? 854 : h * 16 / 9;
        const Plan p = make_plan(r);
        check_seams(p);
        assert(p.chunk < previous);
        previous = p.chunk;
        const auto& b = p.budget;
        assert(b.weights == r.weights && b.vae_tile == gb + 7 * 16 * 16 * 48 + 28 * 256 * 256 * 6);
        assert(b.audio_stream == r.audio_scratch + 8 * ((Bytes(p.chunk) * 32000 + 23) / 24));
        assert(b.total == b.weights + b.activations + b.vae_tile + b.audio_stream);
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
    bad.kv_per_pixel = (std::numeric_limits<Bytes>::max)();
    rejected(bad);
    bad = r;
    bad.kernel = (std::numeric_limits<int>::max)();
    rejected(bad);
    std::puts("H3 video host planner PASS");
}
