#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string_view>

namespace strix::h3::video {

// Host prediction for sm_120a. Frame coordinates are AFTER canonical VAE
// blending and tail trim (vae::DecodePlan::out_frames), never latent indices.
// This does not admit a device route or replace the ViT3D decoder schedule.
using Bytes = std::uint64_t;
struct Request {
    int width{}, height{}, frames{};
    int max_chunk{};  // zero selects the largest affordable chunk
    int window{};     // causal, including self. Zero means full prefix
    int kernel{3}, dilation{1};
    bool causal_conv{};
    int fps{24}, sample_rate{32000};  // stereo, per-channel sample clock
    Bytes available{}, reserve{}, weights{};
    // Caller supplies live workspace bounds for the proposed implementation.
    // Includes scratch beyond the explicit buffers charged below.
    Bytes activation_per_pixel{};  // per owned frame
    Bytes kv_per_pixel{};          // K and V together per readable frame
    Bytes vae_scratch{}, audio_scratch{};
};

struct Span {
    std::int64_t begin{}, end{};  // half open
    constexpr std::int64_t size() const { return end - begin; }
};

struct Tile {
    Span output, keys, conv_input, audio;
    int pad_left{}, pad_right{};  // temporal zero fill at global edges only
};

struct Budget {
    Bytes weights{}, activations{}, vae_tile{}, audio_stream{}, total{};
};

struct Plan {
    Request request;
    int chunk{};
    Budget budget{};
    std::string_view refusal{};
    explicit operator bool() const { return chunk > 0; }
    int count() const { return chunk ? 1 + (request.frames - 1) / chunk : 0; }

    // Apply this mask per query even when several queries share a key tile.
    Span keys_for(int frame) const {
        if (!chunk || frame < 0 || frame >= request.frames) return {};
        return {request.window ? std::max(0, frame - request.window + 1) : 0, frame + 1};
    }

    // Same-size stride-one Conv3D. Crop to output after computing with the
    // halo. Spatial planes are complete, so only time has internal seams.
    Tile tile(int index) const {
        if (index < 0 || index >= count()) return {};
        const auto& r = request;
        const int first = index * chunk;
        const int last = first + std::min(chunk, r.frames - first);
        const int extent = (r.kernel - 1) * r.dilation;
        const int left = r.causal_conv ? extent : extent / 2;
        const int right = extent - left;
        const int before = std::min(first, left);
        const int after = std::min(r.frames - last, right);
        const auto sample = [&](int f) { return std::int64_t(f) * r.sample_rate / r.fps; };
        return {{first, last}, {keys_for(first).begin, last}, {first - before, last + after},
                {sample(first), sample(last)}, left - before, right - after};
    }
};

inline Plan make_plan(const Request& r) {
    const auto refuse = [&](std::string_view why) { return Plan{r, 0, {}, why}; };
    if (r.width <= 0 || r.height <= 0 || r.frames <= 0 || r.max_chunk < 0 || r.window < 0)
        return refuse("invalid video shape, chunk or attention window");
    if (r.fps <= 0 || r.sample_rate <= 0) return refuse("invalid audio/video clock");
    if (r.kernel <= 0 || r.dilation <= 0 || (!r.causal_conv && r.kernel % 2 == 0) ||
        (r.kernel - 1) > (std::numeric_limits<int>::max)() / r.dilation)
        return refuse("invalid Conv3D extent or asymmetric centered kernel");
    if (!r.weights || !r.activation_per_pixel || !r.kv_per_pixel)
        return refuse("missing resident weight or activation estimates");
    if (r.available <= r.reserve || r.weights > r.available - r.reserve)
        return refuse("weights and reserve exceed available VRAM");

    const Bytes limit = r.available - r.reserve;
    const Bytes pixels = Bytes(r.width) * Bytes(r.height);
    const auto fits = [&](int n, Budget& b) {
        b = {r.weights, 0, 0, 0, r.weights};
        // Check each product against remaining capacity before multiplying.
        const auto charge = [&](Bytes& bucket, Bytes count, Bytes stride) {
            if (count && stride > (limit - b.total) / count) return false;
            bucket += count * stride;
            b.total += count * stride;
            return true;
        };
        const Bytes keys = r.window ? std::min(Bytes(r.frames), Bytes(n) + Bytes(r.window - 1))
                                    : Bytes(r.frames);
        const Bytes planes = Bytes(n) + Bytes((r.kernel - 1) * r.dilation);
        // Full padded RGB FP16 input, output scratch and resident attention.
        constexpr Bytes rgb = 3 * 2;
        if (planes > limit / pixels || !charge(b.activations, planes * pixels, rgb) ||
            !charge(b.activations, Bytes(n) * pixels, r.activation_per_pixel) ||
            keys > limit / pixels || !charge(b.activations, keys * pixels, r.kv_per_pixel))
            return false;
        // One serial VAE call, [24,7,16,16] -> [3,28,256,256] FP16.
        constexpr Bytes call = 2 * (24 * 7 * 16 * 16 + 3 * 28 * 256 * 256);
        const Bytes samples = (Bytes(n) * Bytes(r.sample_rate) + Bytes(r.fps - 1)) / Bytes(r.fps);
        return charge(b.vae_tile, 1, call) && charge(b.vae_tile, 1, r.vae_scratch) &&
               charge(b.audio_stream, samples, 2 * sizeof(float)) &&
               charge(b.audio_stream, 1, r.audio_scratch);
    };
    Plan p{r};
    int high = r.max_chunk ? std::min(r.frames, r.max_chunk) : r.frames;
    while (p.chunk < high) {
        const int mid = high - (high - p.chunk) / 2;
        Budget candidate;
        if (fits(mid, candidate)) {
            p.chunk = mid;
            p.budget = candidate;
        } else {
            high = mid - 1;
        }
    }
    if (!p) return refuse("VRAM cannot fit one frame with KV, Conv3D halo, VAE and audio");
    return p;
}

}  // namespace strix::h3::video
