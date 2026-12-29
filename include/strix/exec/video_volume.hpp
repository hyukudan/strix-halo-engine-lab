#pragma once
#include "strix/numeric/bf16_bits.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <span>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_VOLUME_HD __host__ __device__
#else
#define STRIX_VOLUME_HD
#endif

namespace strix::exec::volume {
using B = std::uint16_t;
using numeric::bf16_bits::bf16_to_float;
using numeric::bf16_bits::float_to_bf16;
using numeric::bf16_bits::round_bf16;
using Buffer = std::shared_ptr<B[]>;
struct Cpu {
    static Buffer upload(std::span<const B> src) {
        Buffer p(new B[src.size()]);
        std::copy(src.begin(), src.end(), p.get());
        return p;
    }
    template <class Op> static Buffer run(size_t n, Op op, size_t stride = 1) {
        Buffer p(new B[n * stride]);
        for (size_t i = 0; i < n; ++i)
            op(i, p.get());
        return p;
    }
    static std::vector<B> download(const Buffer &p, size_t n) { return {p.get(), p.get() + n}; }
};

// CTHW activations, OIKtKhKw filters. Nearest expansion is folded into
// the input addresses of spatial convolutions.
struct Shape {
    int c, t, h, w;
    STRIX_VOLUME_HD size_t sites() const { return size_t(t) * h * w; }
    STRIX_VOLUME_HD size_t count() const { return sites() * c; }
};
struct Conv {
    Shape x;
    const B *input, *weight, *bias;
    int kt, k, scale;
    STRIX_VOLUME_HD void operator()(size_t i, B *dst) const {
        const int w = x.w * scale, h = x.h * scale;
        size_t a = i;
        const int col = int(a % w), row = int((a / w) % h);
        a /= size_t(w) * h;
        const int time = int(a % x.t);
        const size_t out = a / x.t;
        float sum = 0;
        for (int c = 0; c < x.c; ++c) {
            for (int d = 0; d < kt; ++d) {
                int t = time + d - kt / 2;
                t = t < 0 ? 0 : (t >= x.t ? x.t - 1 : t);
                for (int r = 0; r < k; ++r) {
                    const int y = row + r - k / 2;
                    if (y < 0 || y >= h)
                        continue;
                    for (int s = 0; s < k; ++s) {
                        const int u = col + s - k / 2;
                        if (u < 0 || u >= w)
                            continue;
                        const size_t p = ((size_t(c) * x.t + t) * x.h + y / scale) * x.w + u / scale;
                        const size_t q = (((out * x.c + c) * kt + d) * k + r) * k + s;
                        sum += bf16_to_float(input[p]) * bf16_to_float(weight[q]);
                    }
                }
            }
        }
        dst[i] = float_to_bf16(sum + bf16_to_float(bias[out]));
    }
};
enum class Activation { none, relu, silu };
struct Norm {
    Shape x;
    const B *input;
    float eps;
    Activation act;
    STRIX_VOLUME_HD void operator()(size_t i, B *dst) const {
        float sum = 0;
        for (size_t j = i; j < x.count(); j += x.sites()) {
            float v = bf16_to_float(input[j]);
            sum += v * v;
        }
        const float inv = 1.f / sqrtf(sum / float(x.c) + eps);
        for (size_t j = i; j < x.count(); j += x.sites()) {
            float v = round_bf16(bf16_to_float(input[j]) * inv);
            if (act == Activation::relu && v < 0)
                v = 0;
            if (act == Activation::silu)
                v /= 1.f + expf(-v);
            dst[j] = float_to_bf16(v);
        }
    }
};
struct Add {
    const B *a, *b;
    STRIX_VOLUME_HD void operator()(size_t i, B *dst) const {
        dst[i] = float_to_bf16(bf16_to_float(a[i]) + bf16_to_float(b[i]));
    }
};
struct TimeShuffle {
    Shape out;
    const B *input;
    bool first;
    STRIX_VOLUME_HD void operator()(size_t i, B *dst) const {
        const size_t area = size_t(out.w) * out.h;
        const size_t t = i / area % out.t + size_t(first);
        const size_t c = i / out.sites() + (t % 2) * out.c;
        dst[i] = input[(c * ((out.t + 1) / 2) + t / 2) * area + i % area];
    }
};
} // namespace strix::exec::volume
#undef STRIX_VOLUME_HD
