#pragma once

#include "h3/block/weights.hpp"
#include "strix/env_flags.hpp"

#include <algorithm>
#include <fstream>
#include <limits>

namespace strix::h3::cuda {

struct ImageRoute {
    bool device_euler;
    bool residual_rms;
    std::vector<std::uint16_t> text;
    std::vector<std::int64_t> tags;
};

// H3TE v1 from strix-h3-image, before the token refiner. Text-only
// presentations have tag 1 throughout. Vision spans also need reference latents.
inline ImageRoute image_route(const std::string& cache, bool synthetic,
                              std::uint32_t length, bool decode) {
    ImageRoute route{envcfg::h3_device_euler(), decode && envcfg::h3_cuda_vae_residual_rms(), {}, {}};
    if (synthetic) {
        if (!cache.empty() || !length)
            throw std::invalid_argument("--synthetic-benchmark needs positive --text-len and no --te-cache");
        route.tags.resize(length);
        return route;
    }
    if (cache.empty())
        throw std::invalid_argument("CUDA prompt encoding unavailable: supply --te-cache FILE.h3te for exact BF16 replay, "
                                    "use strix-h3-image --te-pack PACK --prompt TEXT, or opt into --synthetic-benchmark");
    std::ifstream f(cache, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open --te-cache " + cache);
    char magic[4]{};
    std::uint32_t version{};
    std::uint64_t elements{}, rows{};
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&version), sizeof(version));
    f.read(reinterpret_cast<char*>(&elements), sizeof(elements));
    f.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    if (!f || std::string(magic, 4) != "H3TE" || version != 1 || !rows ||
        rows > std::numeric_limits<std::uint32_t>::max() || elements != rows * block::kTextDim)
        throw std::runtime_error("invalid --te-cache H3TE v1 header or text shape");
    const auto start = f.tellg();
    f.seekg(0, std::ios::end);
    if (f.tellg() - start != static_cast<std::streamoff>(elements * 2 + rows * 8))
        throw std::runtime_error("invalid --te-cache payload size");
    f.seekg(start);
    route.text.resize(elements);
    route.tags.resize(rows);
    f.read(reinterpret_cast<char*>(route.text.data()), static_cast<std::streamsize>(elements * 2));
    f.read(reinterpret_cast<char*>(route.tags.data()), static_cast<std::streamsize>(rows * 8));
    if (!f || std::any_of(route.text.begin(), route.text.end(),
                          [](auto x) { return (x & 0x7f80U) == 0x7f80U; }))
        throw std::runtime_error("unreadable or non-finite --te-cache embeddings");
    if (std::any_of(route.tags.begin(), route.tags.end(), [](auto tag) { return tag != 1; }))
        throw std::runtime_error("--te-cache requires text-only conditioning (all tags 1)");
    return route;
}

}  // namespace strix::h3::cuda
