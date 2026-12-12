#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace ernie_fixture {

// Scratch retains one chunk. Collect and check it before the next overwrite.
struct Routes {
    std::vector<std::uint32_t> ids;
    std::vector<float> weights;

    bool append(std::span<const std::uint32_t> picks, std::span<const float> gains, std::size_t count) {
        if (picks.size() != count || gains.size() != count) return false;
        ids.insert(ids.end(), picks.begin(), picks.end());
        weights.insert(weights.end(), gains.begin(), gains.end());
        return true;
    }
    bool matches(const Routes& other, std::size_t offset) const {
        if (weights.size() != ids.size() || other.weights.size() != other.ids.size() ||
            offset > ids.size() || other.ids.size() > ids.size() - offset) return false;
        return other.ids.empty() ||
               (std::memcmp(ids.data() + offset, other.ids.data(), other.ids.size() * sizeof(ids[0])) == 0 &&
                std::memcmp(weights.data() + offset, other.weights.data(), other.weights.size() * sizeof(float)) == 0);
    }
};

struct FfnWitness {
    std::size_t ids, weights, routes, image, output, batch;
    double rms;
    [[nodiscard]] bool pass() const {
        return !ids && !weights && !routes && !image && !output && !batch && std::isfinite(rms) && rms <= 1e-4;
    }
};

}  // namespace ernie_fixture
