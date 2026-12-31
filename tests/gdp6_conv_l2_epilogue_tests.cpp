#include "strix/hip/core/gdp6_conv_l2_epilogue.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using Buffer = std::vector<float>;
constexpr unsigned width = 704 * 2;
constexpr unsigned rows = 97;

// Independent serial convolution, materialized activation, then a full
// butterfly (including the lanes discarded by the reference reduction).
Buffer separate(const Buffer &x, const Buffer &taps, Buffer &history) {
    Buffer out(x.size());
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned c = 0; c < width; ++c) {
            float *s = history.data() + 4 * c;
            for (unsigned i = 0; i < 3; ++i)
                s[i] = s[i + 1];
            s[3] = x[r * width + c];
            float a = 0;
            for (unsigned i = 0; i < 4; ++i)
                a = std::fma(s[i], taps[4 * c + i], a);
            out[r * width + c] = a;
        }
    for (float &a : out)
        a /= 1.f + std::exp(-a);
    for (unsigned h = 0; h < rows * width; h += 704)
        for (unsigned p = 0; p < 4; ++p) {
            float *v = out.data() + h + 128 * p;
            float lanes[32]{};
            for (unsigned l = 0; l < 32; ++l)
                for (unsigned i = l; i < 128; i += 32)
                    lanes[l] = std::fma(v[i], v[i], lanes[l]);
            for (unsigned k = 16; k; k >>= 1) {
                float old[32];
                std::copy_n(lanes, 32, old);
                for (unsigned l = 0; l < 32; ++l)
                    lanes[l] += old[l ^ k];
            }
            const float scale = 1.f / std::sqrt(lanes[0] + 1e-6f);
            for (unsigned i = 0; i < 128; ++i)
                v[i] *= scale;
        }
    return out;
}

template <unsigned Tile, bool Packed> bool check_schedule(const Buffer &x, const Buffer &taps, const Buffer &initial) {
    Buffer expected_history = initial;
    const auto expected = separate(x, taps, expected_history);
    for (unsigned chunk : {1U, 2U, 3U, 4U, 7U, 16U, 31U, 32U, 33U, 65U, 97U}) {
        Buffer state = initial, next(state.size()), out(x.size(), -42.f);
        Buffer edges(Packed ? 0 : ((chunk + Tile - 1) / Tile) * width * 4);
        for (unsigned start = 0; start < rows; start += chunk) {
            const unsigned count = std::min(chunk, rows - start);
            const unsigned offset = start * width;
            strix::hip::core::gdp6::reference<Tile, Packed>(
                {taps.data(), state.data(), next.data(), edges.data(), out.data() + offset, width}, x.data() + offset,
                count);
            state.swap(next);
        }
        if (std::memcmp(expected.data(), out.data(), out.size() * sizeof(float)) ||
            std::memcmp(expected_history.data(), state.data(), state.size() * sizeof(float))) {
            std::fprintf(stderr, "Mismatch tile=%u chunk=%u\n", Tile, chunk);
            return false;
        }
    }
    return true;
}

template <unsigned Tile> bool check(const Buffer &x, const Buffer &taps, const Buffer &initial) {
    return check_schedule<Tile, false>(x, taps, initial) && check_schedule<Tile, true>(x, taps, initial);
}

#ifdef __FLT16_MANT_DIG__
bool check_half(const Buffer &x, const Buffer &taps, const Buffer &initial) {
    namespace g = strix::hip::core::gdp6;
    Buffer history = initial, next(initial.size());
    const auto expected = separate(x, taps, history);
    std::vector<_Float16> out(x.size());
    g::PanelView<_Float16> view{taps.data(), initial.data(), next.data(), nullptr, out.data(), width};
    g::reference<16, true>(view, x.data(), rows);
    float error = 0;
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (out[i] != static_cast<_Float16>(expected[i])) return false;
        error = std::max(error, std::abs(float(out[i]) - expected[i]));
    }
    std::printf("FP16 xconv max abs error %g\n", error);
    return error > 0 && error <= 0.004f && !std::memcmp(history.data(), next.data(), next.size() * sizeof(float));
}
#endif

template <class T = float> bool projections(unsigned heads) {
    namespace g1 = strix::hip::core::gdp6;
    constexpr unsigned count = 33;
    const unsigned stride = heads * 704;
    std::vector<T> x(count * stride);
    for (unsigned i = 0; i < x.size(); ++i)
        x[i] = static_cast<T>(std::is_same_v<T, float> ? float(i) : float(i % 2039U) / 37.f);
    const g1::ProjectionsOf<T> inputs{x.data(), x.data() + count * heads * 128, x.data() + count * heads * 512};
    for (unsigned h = 0; h < heads; ++h) {
        for (unsigned r = 0; r < count; ++r)
            for (unsigned j = 0; j < 3; ++j)
                if (g1::beta_source((r * heads + h) * 3 + j, heads) != (r * 3 + j) * heads + h)
                    return false;
        for (unsigned i = 0; i < 704; ++i) {
            const unsigned p = i < 512 ? i / 128 : 4 + (i - 512) / 64;
            const unsigned d = i < 512 ? i % 128 : i % 64;
            const auto src = inputs.source(h, p, heads);
            auto expected = [&](unsigned r) {
                if (i < 128)
                    return inputs.q[(r * heads + h) * 128 + i];
                if (i < 512)
                    return inputs.k[((r * 3 + (i - 128) / 128) * heads + h) * 128 + d];
                return inputs.v[((r * 3 + (i - 512) / 64) * heads + h) * 64 + d];
            };
            for (unsigned r = 0; r < count; ++r)
                if (src.data[r * src.pitch + d] != expected(r))
                    return false;
            for (unsigned first : {16U, 32U}) {
                g1::Tile<16> tile{{nullptr, nullptr, nullptr, nullptr, nullptr, stride}, first,
                                  first == 16 ? 16U : 1U, first == 32};
                const auto s = tile.packed_history(src, h * 704 + i, d);
                if (s.y != expected(first - 3) || s.z != expected(first - 2) || s.w != expected(first - 1))
                    return false;
            }
        }
    }
    return true;
}

bool admission() {
    namespace g1 = strix::hip::core::gdp6;
    alignas(16) float buffers[6][8]{};
    g1::View v{buffers[0], buffers[1], buffers[2], buffers[3], buffers[4], width};
    auto admits = [&](unsigned count, unsigned capacity = 4 * width, unsigned qk = 128,
                      unsigned value = 64, unsigned reflections = 3, unsigned history = 4, bool arch = true) {
        return g1::eligible(v, buffers[5], capacity, count, qk, value, reflections, history, arch);
    };
    if (!admits(4, 0) || !admits(17) || admits(3) || admits(17, 4 * width - 1) ||
        admits(4, 0, 64) || admits(4, 0, 128, 128) || admits(4, 0, 128, 64, 1) ||
        admits(4, 0, 128, 64, 3, 3) || admits(4, 0, 128, 64, 3, 4, false))
        return false;
    ++v.edges;
    return !admits(17);
}
} // namespace

int main() {
    if (!projections(12) || !projections(24)) {
        std::fputs("GDP6 projection layout mismatch\n", stderr);
        return 1;
    }
    if (!admission()) {
        std::fputs("GDP6 admission mismatch\n", stderr);
        return 1;
    }
    Buffer x(rows * width), taps(width * 4), history(width * 4);
    std::mt19937 gen(102);
    auto sample = [&] { return float(int(gen() % 4097) - 2048) / 1024.f; };
    std::generate(taps.begin(), taps.end(), sample);
    if (!check<16>(x, taps, history))
        return 1;
    std::generate(history.begin(), history.end(), sample);
    std::generate(x.begin(), x.end(), sample);
#ifdef __FLT16_MANT_DIG__
    if (!projections<_Float16>(12) || !projections<_Float16>(24)) return 1;
    if (!check_half(x, taps, history)) return 1;
#endif
    if (!check<4>(x, taps, history) || !check<16>(x, taps, history) || !check<32>(x, taps, history))
        return 1;
    for (unsigned i = 0; i < rows * width; i += 29)
        x[i] = (i % 2 ? -1.f : 1.f) * (i % 3 ? 1e25f : 1e-35f);
    if (!check<16>(x, taps, history))
        return 1;
    std::puts("GDP6 output and history bitwise parity passed");
}
