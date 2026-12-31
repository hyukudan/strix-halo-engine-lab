#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>

#include "strix/weight/formats/ieee_half.hpp"

namespace strix::attn::dosa {

inline constexpr std::size_t page_tokens = 64;
using Key = std::array<float, 128>;

template<class T>
struct Range {
    T lo, hi;
};

template<class T = float>
using PageBounds = std::array<Range<T>, 128>;

namespace detail {
namespace half = strix::weight::ieee_half;
inline constexpr float infinity = std::numeric_limits<float>::infinity();

// Start at nearest and move one binary16 step only if it rounded inward.
inline std::uint16_t endpoint(float x, bool upper) {
    std::uint16_t bits{};
    if (!half::encode_finite(x, bits))
        bits = x < 0 ? 0xfc00 : 0x7c00;
    const float y = half::decode(bits);
    if (upper ? y < x : y > x)
        bits = static_cast<std::uint16_t>(bits + (upper == (x >= 0) ? 1 : -1));
    return bits;
}

inline float unpack(float x) { return x; }
inline float unpack(std::uint16_t x) { return half::decode(x); }

// IEEE round-to-nearest with gradual underflow. A binary32 product fits
// exactly in double. For addition recover the lost low part with TwoSum.
inline float add_product_up(float sum, float a, float b) {
    if (a == 0 || b == 0) return sum;
    if (!std::isfinite(b) || !std::isfinite(sum)) return infinity;
    const double p = static_cast<double>(a) * b;
    const double s = p + sum;
    const double z = s - p;
    const double residual = (p - (s - z)) + (sum - z);
    constexpr float limit = std::numeric_limits<float>::max();
    if (s > limit) return infinity;
    if (s < -limit) return -limit;
    const float f = static_cast<float>(s);
    return f < s || (f == s && residual > 0) ? std::nextafter(f, infinity) : f;
}
} // namespace detail

// One nonempty page, including a short final page. FP32 extrema are
// already exact. uint16_t stores outward-rounded IEEE binary16 bits.
template<class T = float>
inline PageBounds<T> build(std::span<const Key> keys) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, std::uint16_t>);
    if (keys.empty() || keys.size() > page_tokens)
        throw std::invalid_argument("expected 1..64 DSA keys");
    PageBounds<T> page{};
    for (std::size_t d = 0; d < page.size(); ++d) {
        float lo = keys.front()[d], hi = lo;
        for (const auto& key : keys) {
            const float x = key[d];
            if (!std::isfinite(x)) throw std::invalid_argument("nonfinite DSA key");
            if (x < lo) lo = x;
            if (x > hi) hi = x;
        }
        if constexpr (std::is_same_v<T, float>)
            page[d] = {lo, hi};
        else
            page[d] = {detail::endpoint(lo, false), detail::endpoint(hi, true)};
    }
    return page;
}

// Maximize each term independently over the page box, then apply ReLU.
template<class T>
inline float upper_bound(const PageBounds<T>& page, const Key& query) {
    float sum = 0;
    for (std::size_t d = 0; d < page.size(); ++d) {
        const float q = query[d];
        if (!std::isfinite(q)) return detail::infinity;
        const float k = detail::unpack(q < 0 ? page[d].lo : page[d].hi);
        sum = detail::add_product_up(sum, q, k);
    }
    return sum > 0 ? sum : 0;
}

template<class T>
inline float upper_bound(const PageBounds<T>& page, const std::array<Key, 4>& queries,
                         const std::array<float, 4>& weights) {
    float sum = 0;
    for (std::size_t h = 0; h < queries.size(); ++h) {
        if (!std::isfinite(weights[h])) return detail::infinity;
        // A nonpositive weight times ReLU contributes at most zero, unless the query is nonfinite.
        if (weights[h] > 0) {
            sum = detail::add_product_up(sum, weights[h], upper_bound(page, queries[h]));
        } else {
            for (float q : queries[h]) {
                if (!std::isfinite(q)) return detail::infinity;
            }
        }
    }
    return sum;
}

} // namespace strix::attn::dosa
