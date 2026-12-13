#include "strix/core/rot_lut325.hpp"

#include "core/hadamard_reference.hpp"
#include "strix/weight/formats/ieee_half.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace strix::core::rot_lut325 {
namespace {

namespace half = weight::ieee_half;

constexpr unsigned word_offset(unsigned lane, unsigned word) {
    // One 128-bit and one 64-bit load per lane. Both planes start on
    // cache-line boundaries even for a single-tile matrix.
    return word < 4 ? 16 * lane + 4 * word : 16 * kLanes + 8 * lane + 4 * (word - 4);
}

constexpr unsigned tag(Shape shape, unsigned lane) {
    const unsigned fields[]{kMagic, shape.rows, shape.columns, shape.experts};
    return (fields[lane / 8] >> (4 * (lane % 8))) & 15U;
}

unsigned field(const std::uint8_t* tile, unsigned lane) {
    const auto* p = tile + kScaleOffset + 2 * lane;
    return unsigned{p[0]} | (unsigned{p[1]} << 8U);
}

struct Address {
    std::size_t tile;
    unsigned lane;
};

Address address(Shape s, unsigned expert, unsigned row, unsigned g) {
    const unsigned l = s.lanes(), n = kLanes / l;
    const auto t = expert * s.tiles_per_expert() + std::size_t{row / n} * (s.groups() / l) + g / l;
    return {static_cast<std::size_t>(t), (row % n) * l + g % l};
}

// Round to the closest nonnegative binary16 with three zero mantissa bits.
// Compare the unrounded target to the midpoint to avoid double rounding.
bool encode_scale(double target, std::uint16_t& bits) {
    std::uint16_t h{};
    if (target > half::decode(0x7bf8U) || !half::encode_finite(static_cast<float>(target), h)) return false;
    bits = static_cast<std::uint16_t>(h & 0x7ff8U);
    if (bits != 0x7bf8U) {
        const auto next = static_cast<std::uint16_t>(bits + 8U);
        const double mid = 0.5 * (half::decode(bits) + half::decode(next));
        if (target > mid || (target == mid && (bits & 8U))) bits = next;
    }
    return true;
}

struct Fit {
    Group best{};
    double error = std::numeric_limits<double>::infinity();

    // At fixed scale each of the four subgrids separates into two binary
    // decisions per coordinate. Only four distances per pair, not 64.
    void refine(const float* x, double target) {
        std::uint16_t previous = 0xffffU;
        for (unsigned iter = 0; iter < 4; ++iter) {
            Group trial{};
            if (!encode_scale(target, trial.scale) || trial.scale == previous) break;
            previous = trial.scale;
            const double scale = half::decode(trial.scale) * kUnit;
            double dot = 0;
            unsigned norm = 0;
            for (unsigned i = 0; i < kGroup; i += 8) {
                for (unsigned j = 0; j < 4; ++j) {
                    const float u = x[i + j], v = x[i + j + 4];
                    const double a = std::abs(u), b = std::abs(v);
                    unsigned code = 0;
                    double distance = std::numeric_limits<double>::infinity();
                    for (unsigned c = 0; c < 4; ++c) {
                        const unsigned ix = 4 * c + unsigned{2 * a > scale * (kX[4 * c] + kX[4 * c + 1])};
                        const unsigned iy = c + 4 * unsigned{2 * b > scale * (kY[c] + kY[c + 4])};
                        const double dx = a - scale * kX[ix], dy = b - scale * kY[iy];
                        const double d = dx * dx + dy * dy;
                        if (d < distance) {
                            distance = d;
                            code = ix | (iy << 2U);
                        }
                    }
                    const int lx = kX[code & 15U], ly = kY[code >> 2U];
                    norm += static_cast<unsigned>(lx * lx + ly * ly);
                    dot += a * lx + b * ly;
                    code |= (u < 0 ? 2U : 0U) | (v < 0 ? 32U : 0U);
                    const unsigned strip = i / 8 % 4, base = i / 32 * 3;
                    if (strip < 3) trial.words[base + strip] |= code << (8 * j);
                    else
                        for (unsigned w = 0; w < 3; ++w)
                            trial.words[base + w] |= ((code >> (2 * w)) & 3U) << (8 * j + 6);
                }
            }
            // Squared error minus the constant input energy. Keep the
            // earlier code on ties, including the canonical all-zero group.
            const double e = scale * (scale * norm - 2 * dot);
            if (e < error) {
                error = e;
                best = trial.scale ? trial : Group{};
            }
            target = dot / (norm * static_cast<double>(kUnit));
        }
    }
};

void signs(std::span<float, kGroup> x) {
    for (unsigned i = 0; i < kGroup; ++i)
        if (negative(i)) x[i] = -x[i];
}

}  // namespace

void fwht64(std::span<float, kGroup> x) { hadamard_reference(x); }

void rotate(std::span<float, kGroup> x) {
    signs(x);
    fwht64(x);
}

void inverse(std::span<float, kGroup> x) {
    fwht64(x);
    signs(x);
}

Group quantize(std::span<const float, kGroup> source) {
    std::array<float, kGroup> x;
    std::copy(source.begin(), source.end(), x.begin());
    rotate(x);
    double energy = 0, peak = 0;
    for (const double v : x) {
        if (!std::isfinite(v)) throw std::invalid_argument("rot-lut325: nonfinite input or rotation");
        energy += v * v;
        peak = std::max(peak, std::abs(v));
    }
    if (energy == 0) return {};
    Fit fit;
    const double rms = std::sqrt(energy / kGroup);
    fit.refine(x.data(), rms * (64.0 / 51.0));
    fit.refine(x.data(), peak * (64.0 / 124.0));
    // A flat magnitude vector (e.g. an isolated spike) has a dedicated
    // diagonal code. Otherwise seed a wider grid for the tails.
    fit.refine(x.data(), rms * (peak < 1.5 * rms ? 64.0 / 12.0 : 64.0 / 41.0));
    if (!std::isfinite(fit.error)) throw std::overflow_error("rot-lut325: scale outside finite range");
    return fit.best;
}

void unpack_rotated(const Group& group, std::span<float, kGroup> out) {
    if (group.scale >= 0x7c00U || (group.scale & 7U))
        throw std::invalid_argument("rot-lut325: invalid scale");
    const float s = half::decode(group.scale) * kUnit;
    for (unsigned h = 0; h < 2; ++h) {
        const auto* w = group.words.data() + 3 * h;
        for (unsigned p = 0; p < 4; ++p) {
            const unsigned v = p == 3 ? fourth(w[0], w[1], w[2]) : w[p];
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned code = (v >> (8 * j)) & 63U, pos = h * 32 + p * 8 + j;
                out[pos] = s * kX[code & 15U];
                out[pos + 4] = s * kY[code >> 2U];
            }
        }
    }
}

void dequantize(const Group& group, std::span<float, kGroup> out) {
    unpack_rotated(group, out);
    inverse(out);
}

Image pack(Shape shape, std::span<const float> source) {
    if (!shape.bytes() || source.size() != shape.weights())
        throw std::invalid_argument("rot-lut325: incompatible shape or input size");
    Image image(shape.bytes() / kTileBytes);
    for (unsigned e = 0; e < shape.experts; ++e)
        for (unsigned r = 0; r < shape.rows; ++r)
            for (unsigned g = 0; g < shape.groups(); ++g) {
                const auto group = quantize(source.first<kGroup>());
                source = source.subspan(kGroup);
                const auto [t, lane] = address(shape, e, r, g);
                auto* tile = image[t].bytes;
                for (unsigned w = 0; w < 6; ++w)
                    for (unsigned b = 0; b < 4; ++b)
                        tile[word_offset(lane, w) + b] = static_cast<std::uint8_t>(group.words[w] >> (8 * b));
                const unsigned value = 2U * group.scale | tag(shape, lane);
                tile[kScaleOffset + 2 * lane] = static_cast<std::uint8_t>(value);
                tile[kScaleOffset + 2 * lane + 1] = static_cast<std::uint8_t>(value >> 8U);
            }
    return image;
}

bool valid_tile(Shape s, std::span<const std::uint8_t> tile) {
    if (!s.bytes() || tile.size() != kTileBytes) return false;
    for (unsigned l = 0; l < kLanes; ++l) {
        const unsigned f = field(tile.data(), l);
        if ((f & 15U) != tag(s, l) || half_bits(f) >= 0x7c00U) return false;
    }
    return true;
}

View View::open(std::span<const std::uint8_t> data) {
    if (data.size() < kTileBytes) throw std::invalid_argument("rot-lut325: missing tile");
    unsigned header[4]{};
    for (unsigned l = 0; l < kLanes; ++l)
        header[l / 8] |= (field(data.data(), l) & 15U) << (4 * (l % 8));
    const Shape s{header[1], header[2], header[3]};
    if (header[0] != kMagic || s.bytes() != data.size())
        throw std::invalid_argument("rot-lut325: invalid version, shape or byte count");
    for (std::size_t t = 0; t < data.size(); t += kTileBytes)
        if (!valid_tile(s, data.subspan(t, kTileBytes)))
            throw std::invalid_argument("rot-lut325: inconsistent tile header or invalid scale");
    return View{s, data};
}

Group View::group(unsigned expert, unsigned row, unsigned g) const {
    if (expert >= shape_.experts || row >= shape_.rows || g >= shape_.groups())
        throw std::out_of_range("rot-lut325: group outside matrix");
    const auto [t, lane] = address(shape_, expert, row, g);
    const auto* tile = bytes_.data() + t * kTileBytes;
    Group result{};
    result.scale = static_cast<std::uint16_t>(half_bits(field(tile, lane)));
    for (unsigned w = 0; w < 6; ++w)
        for (unsigned b = 0; b < 4; ++b)
            result.words[w] |= unsigned{tile[word_offset(lane, w) + b]} << (8 * b);
    return result;
}

void View::unpack(std::span<float> out) const {
    if (out.size() != shape_.weights()) throw std::invalid_argument("rot-lut325: wrong unpack size");
    for (unsigned e = 0; e < shape_.experts; ++e)
        for (unsigned r = 0; r < shape_.rows; ++r)
            for (unsigned g = 0; g < shape_.groups(); ++g) {
                dequantize(group(e, r, g), out.first<kGroup>());
                out = out.subspan(kGroup);
            }
}

void gemv(View matrix, std::span<const float> x, unsigned inputs, std::span<float> out, unsigned expert) {
    const auto s = matrix.shape();
    if (expert >= s.experts || !inputs || inputs > kMaxInputs ||
        x.size() != std::size_t{inputs} * s.columns || out.size() != std::size_t{inputs} * s.rows)
        throw std::invalid_argument("rot-lut325: invalid GEMV shape");
    std::vector<float> rotated(x.begin(), x.end());
    for (std::size_t i = 0; i < rotated.size(); i += kGroup)
        rotate(std::span<float, kGroup>{rotated.data() + i, kGroup});
    for (unsigned row = 0; row < s.rows; ++row) {
        float acc[kMaxInputs][kLanes]{};
        for (unsigned g = 0; g < s.groups(); ++g) {
            std::array<float, kGroup> w;
            unpack_rotated(matrix.group(expert, row, g), w);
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

}  // namespace strix::core::rot_lut325
