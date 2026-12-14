#pragma once

// The host bodies every H64 pair format instantiates (strix/core/rot_lut_pair.hpp). A format F names its types and
// supplies its codebook and the code bytes of a lane:
//   Shape, Group (with std::uint16_t scale), Image (std::vector of aligned tiles with a `bytes` array)
//   kTileBytes, kMagic, kScaleOffset, kName (the prefix of its error texts)
//   level_x(code), level_y(code)          signed levels of a pair code
//   nearest(a, b, scale)                  the magnitude code closest to (a, b) >= 0 at this scale (its own tie rule)
//   with_signs(code, x_negative, y_negative)
//   kSeedRms, kSeedPeak, kSeedFlat, kSeedTail   start scales of the plain search, as factors of rms or peak
//   store(tile, lane, group), load(tile, lane), copy(from_tile, from_lane, to_tile, to_lane)   code bytes of a lane
//   encode(Pairs) -> Group, decode(Group) -> Pairs
// The bytes a format produced before it was expressed this way are unchanged: the sums keep their order and types.
#include "strix/core/rot_lut_pair.hpp"
#include "strix/weight/formats/ieee_half.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::core::rot_lut_pair {

template <class F>
struct Body {
    using Shape = typename F::Shape;
    using Group = typename F::Group;
    using Image = typename F::Image;

    [[noreturn]] static void invalid(const char* what) { throw std::invalid_argument(std::string(F::kName) + ": " + what); }

    static constexpr unsigned tag(Shape shape, unsigned lane) {
        const unsigned fields[]{F::kMagic, shape.rows, shape.columns, shape.experts};
        return (fields[lane / 8] >> (4 * (lane % 8))) & 15U;
    }
    static unsigned field(const std::uint8_t* tile, unsigned lane) {
        const auto* p = tile + F::kScaleOffset + 2 * lane;
        return unsigned{p[0]} | (unsigned{p[1]} << 8U);
    }
    static void set_field(std::uint8_t* tile, unsigned lane, unsigned value) {
        tile[F::kScaleOffset + 2 * lane] = static_cast<std::uint8_t>(value);
        tile[F::kScaleOffset + 2 * lane + 1] = static_cast<std::uint8_t>(value >> 8U);
    }

    struct Address {
        std::size_t tile;
        unsigned lane;
    };
    static Address address(Shape s, unsigned expert, unsigned row, unsigned g) {
        const unsigned l = s.lanes(), n = kLanes / l;
        const auto t = expert * s.tiles_per_expert() + std::size_t{row / n} * (s.groups() / l) + g / l;
        return {static_cast<std::size_t>(t), (row % n) * l + g % l};
    }

    // Plain search of one rotated group: three start scales, up to four alternations of nearest codes and the
    // least-squares scale rounded to the stored grid, the least squared error kept (the earlier code on ties).
    struct Fit {
        Pairs best{};
        double error = std::numeric_limits<double>::infinity();

        void refine(const float* x, double target) {
            std::uint16_t previous = 0xffffU;
            for (unsigned iter = 0; iter < 4; ++iter) {
                Pairs trial{};
                if (!encode_scale(target, trial.scale) || trial.scale == previous) break;
                previous = trial.scale;
                const double scale = weight::ieee_half::decode(trial.scale) * kUnit;
                double dot = 0;
                unsigned norm = 0;
                for (unsigned i = 0; i < kGroup; i += 8) {
                    for (unsigned j = 0; j < 4; ++j) {
                        const float u = x[i + j], v = x[i + j + 4];
                        const double a = std::abs(u), b = std::abs(v);
                        const unsigned code = F::nearest(a, b, scale);
                        const int lx = F::level_x(code), ly = F::level_y(code);
                        norm += static_cast<unsigned>(lx * lx + ly * ly);
                        dot += a * lx + b * ly;
                        trial.code[i / 2 + j] = static_cast<std::uint8_t>(F::with_signs(code, u < 0, v < 0));
                    }
                }
                // Squared error minus the constant input energy. Keep the
                // earlier code on ties, including the canonical all-zero group.
                const double e = scale * (scale * norm - 2 * dot);
                if (e < error) {
                    error = e;
                    best = trial.scale ? trial : Pairs{};
                }
                target = dot / (norm * static_cast<double>(kUnit));
            }
        }
    };

    static Group quantize_rotated(std::span<const float, kGroup> x) {
        double energy = 0, peak = 0;
        for (const double v : x) {
            if (!std::isfinite(v)) invalid("nonfinite input or rotation");
            energy += v * v;
            peak = std::max(peak, std::abs(v));
        }
        if (energy == 0) return {};
        Fit fit;
        const double rms = std::sqrt(energy / kGroup);
        fit.refine(x.data(), rms * F::kSeedRms);
        fit.refine(x.data(), peak * F::kSeedPeak);
        // A flat magnitude vector (e.g. an isolated spike) has a dedicated
        // diagonal code. Otherwise seed a wider grid for the tails.
        fit.refine(x.data(), rms * (peak < 1.5 * rms ? F::kSeedFlat : F::kSeedTail));
        if (!std::isfinite(fit.error)) throw std::overflow_error(std::string(F::kName) + ": scale outside finite range");
        return F::encode(fit.best);
    }

    static Group quantize(std::span<const float, kGroup> source) {
        std::array<float, kGroup> x;
        std::copy(source.begin(), source.end(), x.begin());
        rotate(x);
        return quantize_rotated(x);
    }

    static void levels(const Group& group, std::span<std::int8_t, kGroup> out) {
        const Pairs pairs = F::decode(group);
        for (unsigned strip = 0; strip < 8; ++strip)
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned code = pairs.code[4 * strip + j];
                out[8 * strip + j] = static_cast<std::int8_t>(F::level_x(code));
                out[8 * strip + j + 4] = static_cast<std::int8_t>(F::level_y(code));
            }
    }

    static void unpack_rotated(const Group& group, std::span<float, kGroup> out) {
        if (group.scale >= 0x7c00U || (group.scale & 7U)) invalid("invalid scale");
        const float s = weight::ieee_half::decode(group.scale) * kUnit;
        std::array<std::int8_t, kGroup> level;
        levels(group, level);
        for (unsigned i = 0; i < kGroup; ++i) out[i] = s * level[i];
    }

    static void put(Image& image, Shape shape, unsigned e, unsigned r, unsigned g, const Group& group) {
        const auto [t, lane] = address(shape, e, r, g);
        auto* tile = image[t].bytes;
        F::store(tile, lane, group);
        set_field(tile, lane, 2U * group.scale | tag(shape, lane));
    }

    static Image pack(Shape shape, std::span<const float> source) {
        if (!shape.bytes() || source.size() != shape.weights()) invalid("incompatible shape or input size");
        Image image(shape.bytes() / F::kTileBytes);
        for (unsigned e = 0; e < shape.experts; ++e)
            for (unsigned r = 0; r < shape.rows; ++r)
                for (unsigned g = 0; g < shape.groups(); ++g) {
                    put(image, shape, e, r, g, quantize(source.template first<kGroup>()));
                    source = source.subspan(kGroup);
                }
        return image;
    }

    static Image pack_groups(Shape shape, std::span<const Group> groups) {
        if (!shape.bytes() || groups.size() != shape.weights() / kGroup) invalid("incompatible shape or group count");
        Image image(shape.bytes() / F::kTileBytes);
        std::size_t at = 0;
        for (unsigned e = 0; e < shape.experts; ++e)
            for (unsigned r = 0; r < shape.rows; ++r)
                for (unsigned g = 0; g < shape.groups(); ++g) {
                    const Group& group = groups[at++];
                    if (group.scale >= 0x7c00U || (group.scale & 7U)) invalid("invalid scale");
                    put(image, shape, e, r, g, group);
                }
        return image;
    }

    static bool valid_tile(Shape s, std::span<const std::uint8_t> tile) {
        if (!s.bytes() || tile.size() != F::kTileBytes) return false;
        for (unsigned l = 0; l < kLanes; ++l) {
            const unsigned f = field(tile.data(), l);
            if ((f & 15U) != tag(s, l) || half_bits(f) >= 0x7c00U) return false;
        }
        return true;
    }

    // The shape a byte image states, after every tile was checked against it.
    static Shape open(std::span<const std::uint8_t> data) {
        if (data.size() < F::kTileBytes) invalid("missing tile");
        unsigned header[4]{};
        for (unsigned l = 0; l < kLanes; ++l) header[l / 8] |= (field(data.data(), l) & 15U) << (4 * (l % 8));
        const Shape s{header[1], header[2], header[3]};
        if (header[0] != F::kMagic || s.bytes() != data.size()) invalid("invalid version, shape or byte count");
        for (std::size_t t = 0; t < data.size(); t += F::kTileBytes)
            if (!valid_tile(s, data.subspan(t, F::kTileBytes))) invalid("inconsistent tile header or invalid scale");
        return s;
    }

    static Group group(Shape shape, std::span<const std::uint8_t> bytes, unsigned expert, unsigned row, unsigned g) {
        if (expert >= shape.experts || row >= shape.rows || g >= shape.groups())
            throw std::out_of_range(std::string(F::kName) + ": group outside matrix");
        const auto [t, lane] = address(shape, expert, row, g);
        const auto* tile = bytes.data() + t * F::kTileBytes;
        Group result = F::load(tile, lane);
        result.scale = static_cast<std::uint16_t>(half_bits(field(tile, lane)));
        return result;
    }

    static void unpack(Shape shape, std::span<const std::uint8_t> bytes, std::span<float> out) {
        if (out.size() != shape.weights()) invalid("wrong unpack size");
        for (unsigned e = 0; e < shape.experts; ++e)
            for (unsigned r = 0; r < shape.rows; ++r)
                for (unsigned g = 0; g < shape.groups(); ++g) {
                    const auto values = out.template first<kGroup>();
                    unpack_rotated(group(shape, bytes, e, r, g), values);
                    inverse(values);
                    out = out.subspan(kGroup);
                }
    }

    // The device reference: signed H64 on x, ascending FMAs within each lane, XOR tree across L.
    static void gemv(Shape s, std::span<const std::uint8_t> bytes, std::span<const float> x, unsigned inputs,
                     std::span<float> out, unsigned expert) {
        if (expert >= s.experts || !inputs || inputs > kMaxInputs || x.size() != std::size_t{inputs} * s.columns ||
            out.size() != std::size_t{inputs} * s.rows)
            invalid("invalid GEMV shape");
        std::vector<float> rotated(x.begin(), x.end());
        for (std::size_t i = 0; i < rotated.size(); i += kGroup) rotate(std::span<float, kGroup>{rotated.data() + i, kGroup});
        for (unsigned row = 0; row < s.rows; ++row) {
            float acc[kMaxInputs][kLanes]{};
            for (unsigned g = 0; g < s.groups(); ++g) {
                std::array<float, kGroup> w;
                unpack_rotated(group(s, bytes, expert, row, g), w);
                for (unsigned r = 0; r < inputs; ++r) {
                    float& sum = acc[r][g % s.lanes()];
                    const float* a = rotated.data() + std::size_t{r} * s.columns + g * kGroup;
                    for (unsigned i = 0; i < kGroup; ++i) sum = std::fma(w[i], a[i], sum);
                }
            }
            for (unsigned r = 0; r < inputs; ++r) {
                for (unsigned d = 1; d < s.lanes(); d *= 2)
                    for (unsigned i = 0; i < s.lanes(); i += 2 * d) acc[r][i] += acc[r][i + d];
                out[std::size_t{r} * s.rows + row] = acc[r][0];
            }
        }
    }

    static void gemv_a8(Shape s, std::span<const std::uint8_t> bytes, std::span<const std::int8_t> codes,
                        std::span<const float> steps, unsigned inputs, std::span<float> out, unsigned expert) {
        if (expert >= s.experts || !inputs || codes.size() != std::size_t{inputs} * s.columns ||
            steps.size() != std::size_t{inputs} * s.groups() || out.size() != std::size_t{inputs} * s.rows)
            invalid("invalid integer GEMV shape");
        std::vector<float> acc(std::size_t{inputs} * kLanes);
        for (unsigned row = 0; row < s.rows; ++row) {
            std::fill(acc.begin(), acc.end(), 0.0F);
            for (unsigned g = 0; g < s.groups(); ++g) {
                const auto coded = group(s, bytes, expert, row, g);
                std::array<std::int8_t, kGroup> w;
                levels(coded, w);
                const float scale = weight::ieee_half::decode(coded.scale) * kUnit;
                for (unsigned r = 0; r < inputs; ++r) {
                    const auto* a = codes.data() + std::size_t{r} * s.columns + g * kGroup;
                    int dot = 0;
                    for (unsigned i = 0; i < kGroup; ++i) dot += int{w[i]} * int{a[i]};
                    float& sum = acc[std::size_t{r} * kLanes + g % s.lanes()];
                    sum = std::fma(static_cast<float>(dot), scale * steps[std::size_t{r} * s.groups() + g], sum);
                }
            }
            for (unsigned r = 0; r < inputs; ++r) {
                float* lane = acc.data() + std::size_t{r} * kLanes;
                for (unsigned d = 1; d < s.lanes(); d *= 2)
                    for (unsigned i = 0; i < s.lanes(); i += 2 * d) lane[i] += lane[i + d];
                out[std::size_t{r} * s.rows + row] = lane[0];
            }
        }
    }

    static bool window_fits(Shape source, unsigned expert, unsigned first_row, unsigned rows, unsigned first_group,
                            unsigned groups) noexcept {
        return source.bytes() && expert < source.experts && rows && groups && first_row <= source.rows &&
               rows <= source.rows - first_row && first_group <= source.groups() && groups <= source.groups() - first_group &&
               groups <= UINT32_MAX / kGroup && Shape{rows, groups * kGroup, 1}.bytes() != 0;
    }

    static void window(Shape s, std::span<const std::uint8_t> bytes, unsigned expert, unsigned first_row, unsigned rows,
                       unsigned first_group, unsigned groups, Shape bank, std::span<std::uint8_t> out) {
        const Shape one{rows, groups * kGroup, 1};
        if (!window_fits(s, expert, first_row, rows, first_group, groups) || !bank.bytes() || bank.rows != rows ||
            bank.columns != one.columns || out.size() != one.bytes())
            invalid("invalid window");
        const auto* src = bytes.data();
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned g = 0; g < groups; ++g) {
                const auto from = address(s, expert, first_row + r, first_group + g);
                const auto to = address(one, 0, r, g);
                const auto* a = src + from.tile * F::kTileBytes;
                auto* b = out.data() + to.tile * F::kTileBytes;
                F::copy(a, from.lane, b, to.lane);
                set_field(b, to.lane, (field(a, from.lane) & ~15U) | tag(bank, to.lane));
            }
    }
};

}  // namespace strix::core::rot_lut_pair
