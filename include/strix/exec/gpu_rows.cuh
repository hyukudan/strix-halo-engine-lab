#pragma once
#ifdef __HIPCC__
#include "strix/moe/b17_decode.cuh"
#include <hip/hip_runtime.h>
#define STRIX_ROWS_API(x) hip##x
#else
#include "strix/cuda/moe_mxfp4.hpp"
#include <cuda_runtime.h>
#define STRIX_ROWS_API(x) cuda##x
#endif
#include "strix/spec/device_accept.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#include "strix/weight/source.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>

#include <span>
#include <stdexcept>
#include <vector>

namespace strix::exec::gpu_rows {
using Vec = std::vector<float>;
using Row = std::span<const float>;
using Byte = std::uint8_t;
namespace sf = weight::scalar_float;
using Queue = STRIX_ROWS_API(Stream_t);
inline void check(STRIX_ROWS_API(Error_t) status) {
    if (status != STRIX_ROWS_API(Success))
        throw std::runtime_error(STRIX_ROWS_API(GetErrorString)(status));
}
template <class T = float> struct Buffer {
    T *p = nullptr;
    size_t n;
    explicit Buffer(size_t count) : n(count) {
        if (!n || n > SIZE_MAX / sizeof(T))
            throw std::length_error("device row");
        check(STRIX_ROWS_API(Malloc)((void **)&p, n * sizeof(T)));
    }
    explicit Buffer(std::span<const T> x) : Buffer(x.size()) { put(x); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { (void)STRIX_ROWS_API(Free)(p); }
    void zero() { check(STRIX_ROWS_API(Memset)(p, 0, n * sizeof(T))); }
    void put(std::span<const T> x) {
        if (x.size() != n)
            throw std::invalid_argument("row size");
        check(STRIX_ROWS_API(Memcpy)(p, x.data(), x.size_bytes(), STRIX_ROWS_API(MemcpyHostToDevice)));
    }
    std::vector<T> get(size_t count = 0) const {
        if (count > n)
            throw std::out_of_range("row read");
        std::vector<T> x(count ? count : n);
        check(STRIX_ROWS_API(GetLastError)());
        check(STRIX_ROWS_API(Memcpy)(x.data(), p, x.size() * sizeof(T), STRIX_ROWS_API(MemcpyDeviceToHost)));
        return x;
    }
};
// Reusable single-owner device buffer that grows on demand to avoid per-op
// Malloc/Free churn. Setting amortized=true doubles capacity for monotonically
// growing sequences (e.g. KV attention scores).
template <class T = float> struct Scratch {
    std::unique_ptr<Buffer<T>> buf;
    T *ensure(size_t count, bool amortized = false) {
        if (!count || count > SIZE_MAX / sizeof(T))
            throw std::length_error("device scratch");
        if (!buf || buf->n < count) {
            size_t alloc = count;
            if (amortized && buf && buf->n <= SIZE_MAX / 2)
                alloc = std::max(count, buf->n * 2);
            buf = std::make_unique<Buffer<T>>(alloc);
        }
        return buf->p;
    }
    T *put(std::span<const T> x, bool amortized = false) {
        T *p = ensure(x.size(), amortized);
        check(STRIX_ROWS_API(Memcpy)(p, x.data(), x.size_bytes(), STRIX_ROWS_API(MemcpyHostToDevice)));
        return p;
    }
    void zero(size_t count) {
        T *p = ensure(count);
        check(STRIX_ROWS_API(Memset)(p, 0, count * sizeof(T)));
    }
    std::vector<T> get(size_t count) const {
        if (!buf || count > buf->n)
            throw std::out_of_range("scratch read");
        std::vector<T> x(count);
        check(STRIX_ROWS_API(GetLastError)());
        check(STRIX_ROWS_API(Memcpy)(x.data(), buf->p, count * sizeof(T), STRIX_ROWS_API(MemcpyDeviceToHost)));
        return x;
    }
};

// Head-major multi-reflection recurrence. One CTA owns all state for a head.
// Consecutive launches on the same stream advance a causal prefill or decode.
template <int K, int V, int R, int T>
__global__ void recurrence(float *memory, float *history, const float *input, const float *taps,
                           const float *beta, const float *decay, const float *log_a, const float *bias,
                           const float *gate, const float *gain, float *out, float floor, float eps, float qk_eps) {
    constexpr int W = K + (K + V) * R;
    __shared__ float x[W], y[V], inv[R + 1];
    int h = blockIdx.x, j = threadIdx.x;
    for (int i = j; i < W; i += blockDim.x) {
        int c = h * W + i;
        float *p = history + c * T;
        float a = 0;
        for (int t = 0; t < T; t++) {
            p[t] = t + 1 < T ? p[t + 1] : input[c];
            a += p[t] * taps[c * T + t];
        }
        x[i] = a / (1 + expf(-a));
    }
    __syncthreads();
    if (j <= R) {
        float ss = qk_eps;
        for (int i = 0; i < K; i++)
            ss += x[j * K + i] * x[j * K + i];
        inv[j] = 1 / sqrtf(ss);
    }
    __syncthreads();
    for (int i = j; i < (1 + R) * K; i += blockDim.x)
        x[i] *= inv[i / K];
    __syncthreads();
    if (j < V) {
        float dt = decay[h] + bias[h];
        float retain = expf(fmaxf(floor, -expf(log_a[h]) * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt))))));
        float *s = memory + (h * V + j) * K;
        for (int i = 0; i < K; i++)
            s[i] *= retain;
        for (int r = 0; r < R; r++) {
            auto key = x + (r + 1) * K;
            float d = x[(1 + R) * K + r * V + j];
            for (int i = 0; i < K; i++)
                d -= key[i] * s[i];
            d /= 1 + expf(-beta[h * R + r]);
            for (int i = 0; i < K; i++)
                s[i] += key[i] * d;
        }
        float a = 0;
        for (int i = 0; i < K; i++)
            a += x[i] * s[i];
        float g = gate[h * V + j];
        y[j] = a / sqrtf(float(K)) * (g / (1 + expf(-g)));
    }
    __syncthreads();
    if (j < V) {
        float ss = 0;
        for (int i = 0; i < V; i++)
            ss += y[i] * y[i];
        int b = h * V + j;
        out[b] = y[j] * gain[b] / sqrtf(ss / V + eps);
    }
}
template <int K, int V, int R, int T> struct Recurrent {
    static_assert(K > 0 && V > 0 && V <= 256 && R > 0 && R < 256 && T > 0);
    static constexpr unsigned W = K + (K + V) * R;
    unsigned heads;
    Buffer<> memory, history;
    Scratch<> a_buf, b_buf, c_buf, d_buf, e_buf, f_buf, g_buf, l_buf, o_buf;
    explicit Recurrent(unsigned h) : heads(h), memory(size_t(h) * K * V), history(size_t(h) * W * T) {
        memory.zero();
        history.zero();
    }
    Vec step(Row x, Row taps, Row beta, Row decay, Row log_a, Row bias, Row gate, Row gain, float floor = -20,
             float eps = 1e-5f, float qk_eps = 1e-6f) {
        if (x.size() != heads * W || taps.size() != history.n || beta.size() != heads * R ||
            decay.size() != heads || log_a.size() != heads || bias.size() != heads ||
            gate.size() != heads * V || gain.size() != gate.size())
            throw std::invalid_argument("recurrence");
        float *a = a_buf.put(x), *b = b_buf.put(taps), *c = c_buf.put(beta), *d = d_buf.put(decay);
        float *e = e_buf.put(log_a), *f = f_buf.put(bias), *g = g_buf.put(gate), *l = l_buf.put(gain);
        float *o = o_buf.ensure(gate.size());
        recurrence<K, V, R, T>
            <<<heads, 256>>>(memory.p, history.p, a, b, c, d, e, f, g, l, o, floor, eps, qk_eps);
        return o_buf.get(gate.size());
    }
    // Speculative rows keep one snapshot each. A restore discards every later row.
    std::vector<std::unique_ptr<Buffer<>>> saved;
    void save(unsigned slot) {
        if (saved.size() <= slot)
            saved.resize(slot + 1);
        if (!saved[slot])
            saved[slot] = std::make_unique<Buffer<>>(memory.n + history.n);
        copy(saved[slot]->p, memory.p, memory.n);
        copy(saved[slot]->p + memory.n, history.p, history.n);
    }
    void restore(unsigned slot) {
        if (slot >= saved.size() || !saved[slot])
            throw std::out_of_range("recurrent snapshot");
        copy(memory.p, saved[slot]->p, memory.n);
        copy(history.p, saved[slot]->p + memory.n, history.n);
    }

  private:
    static void copy(float *dst, const float *src, size_t n) {
        check(STRIX_ROWS_API(Memcpy)(dst, src, n * sizeof(float), STRIX_ROWS_API(MemcpyDeviceToDevice)));
    }
};

// Scale each 128-element E4M3 group independently. The reference runner
// already stages each new row on the host. Only transfer the appended groups.
inline float group_scale(Row x) {
    float peak = 0;
    for (float v : x)
        peak = std::max(peak, std::abs(v));
    if (peak == 0)
        return 1;
    return std::exp2(std::ceil(std::log2(std::max(peak / 448.f, 0x1p-126f))));
}
inline void append(Byte *dst, float *scales, Row x) {
    std::vector<Byte> packed(x.size());
    Vec factors;
    for (size_t i = 0; i < x.size(); i += 128) {
        auto group = x.subspan(i, std::min<size_t>(128, x.size() - i));
        float scale = group_scale(group);
        factors.push_back(scale);
        for (size_t j = 0; j < group.size(); ++j)
            packed[i + j] = sf::e4m3_encode(group[j] / scale);
    }
    check(STRIX_ROWS_API(Memcpy)(dst, packed.data(), packed.size(), STRIX_ROWS_API(MemcpyHostToDevice)));
    check(STRIX_ROWS_API(Memcpy)(scales, factors.data(), factors.size() * sizeof(float),
                                 STRIX_ROWS_API(MemcpyHostToDevice)));
}
static __device__ float cached(const Byte *data, const float *scales, size_t row, unsigned width,
                               unsigned col) {
    return sf::e4m3(data[row * size_t(width) + col]) *
           scales[row * size_t((width + 127) / 128) + col / 128];
}
// One thread owns a score. Stage aligned key vectors cooperatively, then
// read one word per lane from transposed LDS in the scalar reference order.
template <unsigned Block>
static __global__ void index_scores_8x128(const Byte *keys, const float *scales,
                                         const float *q, const float *w, float *scores, unsigned n) {
    static_assert(Block % 8U == 0U);
    __shared__ float query[8][128], weight[8];
    __shared__ unsigned words[32][Block];
    const unsigned tid = threadIdx.x;
    const unsigned base = blockIdx.x * Block;
    for (unsigned j = tid; j < 1024U; j += Block)
        query[j / 128U][j % 128U] = q[j];
    if (tid < 8U) weight[tid] = w[tid];
    for (unsigned v = tid; v < Block * 8U; v += Block) {
        const unsigned row = v / 8U;
        if (base + row < n) {
            const uint4 k = reinterpret_cast<const uint4 *>(keys + size_t(base) * 128U)[v];
            const unsigned col = (v % 8U) * 4U;
            words[col][row] = k.x;
            words[col + 1U][row] = k.y;
            words[col + 2U][row] = k.z;
            words[col + 3U][row] = k.w;
        }
    }
    __syncthreads();
    const unsigned i = base + tid;
    if (i >= n) return;
    const float scale = scales[i];
    float dot[8] = {};
    for (unsigned j = 0; j < 32U; ++j) {
        const unsigned word = words[j][tid];
#pragma unroll
        for (unsigned b = 0; b < 4U; ++b) {
            const float k = sf::e4m3((word >> (8U * b)) & 255U) * scale;
#pragma unroll
            for (unsigned h = 0; h < 8U; ++h)
                dot[h] += query[h][4U * j + b] * k;
        }
    }
    float sum = 0.0f;
    for (unsigned h = 0; h < 8U; ++h)
        sum += weight[h] * fmaxf(dot[h], 0.0f);
    scores[i] = sum / 32.0f;
}

static __global__ void index_scores(const Byte *keys, const float *scales, const float *q, const float *w,
                                    float *scores, unsigned n, unsigned m, unsigned heads) {
    unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n)
        return;
    float sum = 0;
    for (unsigned h = 0; h < heads; h++) {
        float a = 0;
        for (unsigned j = 0; j < m; j++)
            a += q[size_t(h) * m + j] * cached(keys, scales, i, m, j);
        sum += w[h] * fmaxf(a, 0.f);
    }
    scores[i] = sum / sqrtf(float(m * heads));
}
static __global__ void selected(const Byte *cache, const float *scales, const float *plain,
                                const unsigned *ids, const float *q, float *out, unsigned n, unsigned d) {
    extern __shared__ float scores[];
    unsigned j = threadIdx.x, h = blockIdx.x;
    for (unsigned t = j; t < n; t += blockDim.x) {
        float a = 0;
        for (unsigned i = 0; i < d; i++)
            a += q[size_t(h) * d + i] *
                 (plain ? plain[size_t(ids[t]) * 2 * d + i] : cached(cache, scales, size_t(ids[t]) * 2, d, i));
        scores[t] = a / sqrtf(float(d));
    }
    __syncthreads();
    if (j < d) {
        float peak = -sf::u2f(0x7f800000U), total = 0, sum = 0;
        for (unsigned i = 0; i < n; i++)
            peak = fmaxf(peak, scores[i]);
        for (unsigned i = 0; i < n; i++) {
            float a = expf(scores[i] - peak);
            total += a;
            sum += a * (plain ? plain[(size_t(ids[i]) * 2 + 1) * d + j]
                              : cached(cache, scales, size_t(ids[i]) * 2 + 1, d, j));
        }
        out[size_t(h) * d + j] = sum / total;
    }
}
using Ids = std::vector<unsigned>;
struct Cache {
    unsigned capacity, d, m, top, used = 0;
    Buffer<Byte> kv, index;
    Buffer<> kv_scales, index_scales, plain;
    Scratch<> query_buf, out_buf, iq_buf, w_buf, score_buf;
    Scratch<unsigned> ranked_buf, rows_buf;
    Cache(unsigned cap, unsigned dim, unsigned idx, unsigned k, bool fp8 = true)
        : capacity(cap), d(dim), m(idx), top(k), kv(fp8 ? size_t(cap) * 2 * d : 1),
          index(m ? size_t(cap) * m : 1), kv_scales(fp8 ? size_t(cap) * 2 * ((d + 127) / 128) : 1),
          index_scales(m ? size_t(cap) * ((m + 127) / 128) : 1), plain(fp8 ? 1 : size_t(cap) * 2 * d) {
        if (cap > 1048576 || dim > 256 || idx > 1024 || !top || top > 2048)
            throw std::invalid_argument("cache geometry");
    }
    Vec step(Row q, Row k, Row v, Row key, Row iq, Row weights, Ids &ids) {
        if (used >= capacity || q.empty() || q.size() % d || k.size() != d || v.size() != d ||
            key.size() != m || (m && (weights.empty() || iq.size() != m * weights.size())))
            throw std::invalid_argument("cache append");
        unsigned n = used + 1;
        float *query_p = query_buf.put(q);
        float *out_p = out_buf.ensure(q.size());
        if (plain.n > 1) {
            Vec pair(k.begin(), k.end());
            pair.insert(pair.end(), v.begin(), v.end());
            check(STRIX_ROWS_API(Memcpy)(plain.p + size_t(used) * 2 * d, pair.data(), pair.size() * sizeof(float),
                                         STRIX_ROWS_API(MemcpyHostToDevice)));
        } else {
            auto groups = (d + 127) / 128;
            append(kv.p + size_t(used) * 2 * d, kv_scales.p + size_t(used) * 2 * groups, k);
            append(kv.p + (size_t(used) * 2 + 1) * d, kv_scales.p + (size_t(used) * 2 + 1) * groups, v);
        }
        if (m) {
            append(index.p + size_t(used) * m, index_scales.p + size_t(used) * ((m + 127) / 128), key);
            ids.resize(n);
            for (unsigned i = 0; i < n; i++)
                ids[i] = i;
            if (n > top) {
                Vec rounded(iq.begin(), iq.end());
                for (size_t i = 0; i < iq.size(); i += m) {
                    auto scale = group_scale(iq.subspan(i, m));
                    for (size_t j = i; j < i + m; ++j)
                        rounded[j] = scale * sf::e4m3(sf::e4m3_encode(iq[j] / scale));
                }
                float *a_p = iq_buf.put(rounded);
                float *b_p = w_buf.put(weights);
                float *s_p = score_buf.ensure(n, true);
                index_scores<<<(n + 255) / 256, 256>>>(index.p, index_scales.p, a_p, b_p, s_p, n, m,
                                                       weights.size());
                unsigned *ranked_p = ranked_buf.put(ids, true);
                thrust::stable_sort_by_key(thrust::device, s_p, s_p + n, ranked_p, thrust::greater<float>());
                ids = ranked_buf.get(top);
            }
        }
        if (ids.size() != std::min(n, top) || *std::max_element(ids.begin(), ids.end()) >= n)
            throw std::invalid_argument("selection");
        unsigned *rows_p = rows_buf.put(ids, true);
        selected<<<q.size() / d, 256, ids.size() * sizeof(float)>>>(
            kv.p, kv_scales.p, plain.n > 1 ? plain.p : nullptr, rows_p, query_p, out_p, ids.size(), d);
        auto y = out_buf.get(q.size());
        used = n;
        return y;
    }
};

#undef STRIX_ROWS_API

// Tree reduction keeps the RMS sum independent of serial row length.
static __device__ float row_sum(float local, float *work) {
    unsigned t = threadIdx.x;
    work[t] = local;
    for (unsigned stride = 128; stride; stride /= 2) {
        __syncthreads();
        if (t < stride)
            work[t] += work[t + stride];
    }
    __syncthreads();
    float result = work[0];
    __syncthreads();
    return result;
}
static __global__ void normalize(float *x, const float *gain, const float *bias, unsigned n, float eps) {
    __shared__ float work[256];
    float mean = 0, ss = 0;
    if (bias) {
        for (unsigned j = threadIdx.x; j < n; j += 256)
            mean += x[j];
        mean = row_sum(mean, work) / n;
    }
    for (unsigned j = threadIdx.x; j < n; j += 256) {
        float a = x[j] - mean;
        ss += a * a;
    }
    float rms = sqrtf(row_sum(ss, work) / n + eps);
    for (unsigned j = threadIdx.x; j < n; j += 256)
        x[j] = (x[j] - mean) * gain[j] / rms + (bias ? bias[j] : 0.f);
}
struct NormWork {
    Scratch<> row, gain, bias;
};
inline Vec norm(Row x, Row gain, Row bias, float eps, NormWork &work) {
    if (x.size() != gain.size() || (!bias.empty() && bias.size() != x.size()) || !(eps > 0))
        throw std::invalid_argument("normalization");
    float *row_p = work.row.put(x);
    float *g_p = work.gain.put(gain);
    float *b_p = bias.empty() ? nullptr : work.bias.put(bias);
    normalize<<<1, 256>>>(row_p, g_p, b_p, x.size(), eps);
    return work.row.get(x.size());
}
inline Vec norm(Row x, Row gain, Row bias, float eps) {
    NormWork work;
    return norm(x, gain, bias, eps, work);
}

enum class Layout { dense, bf16, planar, b17 };
// Rowwise FP32 accumulation for streamed weights. Both formats occupy
// 17 bytes per group, with different nibble pairing and scale placement.
template <Layout L>
__global__ void matvec(const void *data, const float *x, float *y, unsigned k, unsigned rows, float clamp);

// One immutable checkpoint per store. Reserve scratch and sequence state before
// giving the store its budgets. First-touch admission avoids cyclic LRU churn
// when the working set is larger than both tiers.
class ProjectionStore {
    using Word = std::uint16_t;
    using Host = std::vector<Word>;
    using Key = std::pair<std::string, size_t>;
    std::map<Key, Buffer<Word>> device;
    std::map<Key, Host> host;
    size_t device_left, host_left;
    Scratch<> input_buf, output_buf;
    Scratch<Word> matrix_buf;

  public:
    ProjectionStore(size_t device_bytes, size_t host_bytes)
        : device_left(device_bytes), host_left(host_bytes) {}
    Vec apply(const std::string &name, const weight::Slice &source, Row x, unsigned rows, float clamp = -1,
              size_t first_row = 0) {
        if (!rows || x.empty() || x.size() > UINT32_MAX || source.range.bytes / 2 / x.size() < rows ||
            first_row > source.range.bytes / 2 / x.size() - rows)
            throw std::invalid_argument("projection slice");
        const size_t count = size_t(rows) * x.size(), bytes = count * 2;
        Key key{name, first_row};
        auto run = [&](const Word *mat_p, size_t mat_n) {
            if (mat_n != count)
                throw std::invalid_argument("projection key");
            float *input_p = input_buf.put(x);
            float *output_p = output_buf.ensure(rows);
            matvec<Layout::bf16><<<rows, 256>>>(mat_p, input_p, output_p, x.size(), rows, clamp);
            return output_buf.get(rows);
        };
        if (auto it = device.find(key); it != device.end())
            return run(it->second.p, it->second.n);
        if (auto it = host.find(key); it != host.end())
            return run(matrix_buf.put(it->second), it->second.size());
        weight::Slice tile;
        auto status = weight::subslice(source, {first_row * x.size() * 2, bytes}, tile);
        if (!status)
            throw std::runtime_error(status.detail);
        Host raw(count);
        status = weight::read_slice(tile, std::as_writable_bytes(std::span(raw)));
        if (!status)
            throw std::runtime_error(status.detail);
        if (bytes <= device_left) {
            auto it = device.try_emplace(key, std::span<const Word>(raw)).first;
            device_left -= bytes;
            return run(it->second.p, it->second.n);
        }
        const Word *mat_p = matrix_buf.put(raw);
        if (bytes <= host_left) {
            host.emplace(key, std::move(raw));
            host_left -= bytes;
        }
        return run(mat_p, count);
    }
};

template <Layout L>
__global__ void matvec(const void *data, const float *x, float *y, unsigned k, unsigned rows, float clamp) {
    unsigned r = blockIdx.x, t = threadIdx.x;
    float sum = 0;
#ifdef __HIPCC__
    if constexpr (L == Layout::b17) {
        for (unsigned j = t * 4; j < k; j += 1024) {
            size_t i = size_t(r) * k + j;
            auto p = static_cast<const Byte *>(data) + 17 * (i / 32);
            unsigned packed;
            __builtin_memcpy(&packed, p + 1 + i % 16, 4);
            unsigned codes = moe_core::b17_e2m1_bytes(packed >> ((i % 32 >= 16) * 4));
            float scale = sf::e8m0(p[0]);
            for (unsigned b = 0; b < 4; b++) {
                auto a = static_cast<signed char>(codes >> (8 * b));
                sum += x[j + b] * (0.5f * a * scale);
            }
        }
    } else
#endif
        for (unsigned j = t; j < k; j += 256) {
            size_t i = size_t(r) * k + j;
            float a;
            if constexpr (L == Layout::dense)
                a = static_cast<const float *>(data)[i];
            else if constexpr (L == Layout::bf16)
                a = sf::u2f(unsigned(static_cast<const std::uint16_t *>(data)[i]) << 16U);
            else {
                auto p = static_cast<const Byte *>(data);
                Byte code, scale;
                if constexpr (L == Layout::b17) {
                    p += 17 * (i / 32);
                    scale = p[0];
                    code = p[1 + i % 16] >> ((i % 32 >= 16) * 4);
                } else {
                    scale = p[size_t(rows) * k / 2 + i / 32];
                    code = p[i / 2] >> ((i % 2) * 4);
                }
                a = sf::e2m1(code & 15) * sf::e8m0(scale);
            }
            sum += x[j] * a;
        }
    __shared__ float part[256];
    float v = row_sum(sum, part);
    if (!t) {
        if (clamp >= 0) {
            v = fmaxf(v, 0.f);
            if (clamp > 0)
                v = clamp * tanhf(v / clamp);
            v *= v;
        }
        y[r] = v;
    }
}
inline Vec project(Row matrix, Row x, unsigned rows, float clamp = -1) {
    if (x.empty() || matrix.size() != x.size() * rows)
        throw std::invalid_argument("dense shape");
    Buffer<> a(matrix), b(x), y(rows);
    matvec<Layout::dense><<<rows, 256>>>(a.p, b.p, y.p, x.size(), rows, clamp);
    return y.get();
}
// Complete by-value arguments of one expert launch. A caller that keeps the
// operands at stable addresses can replay a captured launch for an equal call.
struct ExpertCall {
    const float *input;
    float *act, *out;
    unsigned width, hidden;
    float clamp;
    Layout layout;
    bool operator==(const ExpertCall &) const = default;
};
template <Layout L> void device_expert(std::span<const Byte> bytes, const ExpertCall &call, Queue queue) {
    static_assert(L == Layout::planar || L == Layout::b17);
    if (!call.hidden || !call.width || call.width % 32 || call.hidden % 32 ||
        bytes.size() != size_t(call.width) / 32 * call.hidden * 34)
        throw std::invalid_argument("expert shape");
    auto weights = bytes.data();
#ifndef __HIPCC__
    if constexpr (L == Layout::planar) {
        if (call.hidden % 64 == 0 && call.width % 64 == 0) {
            cuda::core::Mxfp4Routes route{};
            route.arena = weights;
            route.input = call.input;
            route.act = call.act;
            route.raw = call.out;
            route.hidden = call.width;
            route.inter = call.hidden;
            route.limit = call.clamp;
            check(cuda::core::enqueue_mxfp4_squared_row(route, queue));
            return;
        }
    }
#endif
    matvec<L><<<call.hidden, 256, 0, queue>>>(weights, call.input, call.act, call.width, call.hidden, call.clamp);
    matvec<L><<<call.width, 256, 0, queue>>>(weights + bytes.size() / 2, call.act, call.out, call.hidden,
                                             call.width, -1);
}
inline void device_expert(std::span<const Byte> bytes, const ExpertCall &call, Queue queue = {}) {
    if (call.layout == Layout::planar)
        device_expert<Layout::planar>(bytes, call, queue);
    else if (call.layout == Layout::b17)
        device_expert<Layout::b17>(bytes, call, queue);
    else
        throw std::invalid_argument("expert layout");
}
// One routed row at stable device addresses: the routing operands, the shared
// input and activation, one output slot per route and the mixed result.
struct RouteWork {
    unsigned top;
    Buffer<> logits, bias, weights, input, act, slots, result;
    Buffer<unsigned> ids;
    RouteWork(size_t experts, unsigned k, size_t width, unsigned hidden)
        : top(k), logits(experts), bias(experts), weights(k), input(width), act(hidden),
          slots(size_t(k) * width), result(width), ids(k) {}
};
static __global__ void accumulate(float *result, const float *y, unsigned n, float scale,
                                  const float *weights, unsigned i) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n)
        result[j] += scale * weights[i] * y[j];
}
static __global__ void route(float *logits, const float *bias, unsigned n, unsigned k, unsigned *ids,
                             float *weights) {
    float sum = 0, peak = -sf::u2f(0x7f800000U);
    for (unsigned j = 0; j < k; j++) {
        unsigned best = 0;
        for (unsigned i = 1; i < n; i++)
            if (logits[i] + bias[i] > logits[best] + bias[best])
                best = i;
        ids[j] = best;
        float a = logits[best];
        logits[best] = -sf::u2f(0x7f800000U);
        a = fminf(a, 0.f) - log1pf(expf(-fabsf(a)));
        weights[j] = a;
        peak = fmaxf(peak, a);
    }
    for (unsigned j = 0; j < k; j++)
        sum += weights[j] = expf(weights[j] - peak);
    for (unsigned j = 0; j < k; j++)
        weights[j] /= sum;
}
struct Routing {
    std::vector<unsigned> ids;
    Vec weights;
};
inline Routing routes(Row logits, Row bias, unsigned k) {
    if (!k || k > logits.size() || bias.size() != logits.size())
        throw std::invalid_argument("routing");
    Buffer<> l(logits), b(bias), w(k);
    Buffer<unsigned> ids(k);
    route<<<1, 1>>>(l.p, b.p, logits.size(), k, ids.p, w.p);
    return {ids.get(), w.get()};
}
// Charge an absent expert to the first row that routes it.
template <class Present>
void first_use_cold(std::span<const Routing> rows, Present present, std::span<unsigned> cold) {
    std::vector<unsigned> seen;
    for (size_t r = 0; r < rows.size() && r < cold.size(); ++r)
        for (auto id : rows[r].ids) {
            if (std::find(seen.begin(), seen.end(), id) != seen.end())
                continue;
            seen.push_back(id);
            cold[r] += !present(id);
        }
}
// Every route writes its own slot and the weighted sum then runs in route
// order, so a slot produced elsewhere (a replayed launch, another rank) joins
// the same reduction as a local one. A gated fetch owns the launch of the
// routes it holds: begin(ids), owned(i), launch(i, call, submit), end() and
// join(slots).
template <class Fetch>
Vec mixture(Row logits, Row bias, unsigned k, float scale, Row z, unsigned hidden, float clamp, Layout layout,
            Fetch &&fetch, RouteWork *keep = nullptr) {
    if (!k || k > logits.size() || bias.size() != logits.size() || z.empty() || z.size() > UINT32_MAX ||
        (layout != Layout::planar && layout != Layout::b17))
        throw std::invalid_argument("routing");
    std::unique_ptr<RouteWork> local;
    if (!keep) {
        local = std::make_unique<RouteWork>(logits.size(), k, z.size(), hidden);
        keep = local.get();
    }
    auto &w = *keep;
    const unsigned n = unsigned(z.size());
    if (w.top != k || w.logits.n != logits.size() || w.input.n != n || w.act.n != hidden)
        throw std::invalid_argument("route workspace");
    w.logits.put(logits);
    w.bias.put(bias);
    w.input.put(z);
    route<<<1, 1>>>(w.logits.p, w.bias.p, logits.size(), k, w.ids.p, w.weights.p);
    std::vector<unsigned> order;
    constexpr bool gated = requires { fetch.begin(w.ids); };
    if constexpr (gated && requires(const ExpertCall &c) { fetch.prepare(c); }) {
        ExpertCall template_call{w.input.p, w.act.p, nullptr, n, hidden, clamp, layout};
        fetch.prepare(template_call);
    }
    if constexpr (gated)
        fetch.begin(w.ids);
    else
        order = w.ids.get();
    for (unsigned i = 0; i < k; i++) {
        ExpertCall call{w.input.p, w.act.p, w.slots.p + size_t(i) * n, n, hidden, clamp, layout};
        if constexpr (gated) {
            if (fetch.owned(i))
                fetch.launch(i, call, [&](Queue queue) { device_expert(fetch.device(i, queue), call, queue); });
        } else {
            std::span<const Byte> bytes = fetch(order[i]);
            Buffer<Byte> device(bytes);
            device_expert({device.p, device.n}, call);
        }
    }
    if constexpr (gated) {
        fetch.end();
        fetch.join(w.slots);
    }
    w.result.zero();
    for (unsigned i = 0; i < k; i++)
        accumulate<<<(n + 255) / 256, 256>>>(w.result.p, w.slots.p + size_t(i) * n, n, scale, w.weights.p, i);
    return w.result.get();
}
// Several rows of one routed layer. Visit the sorted expert union once and
// fetch each expert once. Each row sums its experts in its own route order,
// so every row equals mixture() on that row.
template <class Bank>
std::vector<Vec> mixture_sweep(std::span<const Routing> rows, std::span<const Vec> z, float scale,
                               unsigned hidden, float clamp, Layout layout, Bank &&bank) {
    if (rows.empty() || rows.size() != z.size() || (layout != Layout::planar && layout != Layout::b17))
        throw std::invalid_argument("routing");
    const size_t k = rows[0].ids.size(), width = z[0].size();
    std::vector<unsigned> order;
    for (size_t r = 0; r < rows.size(); ++r) {
        if (!k || rows[r].ids.size() != k || rows[r].weights.size() != k || z[r].size() != width)
            throw std::invalid_argument("routing");
        order.insert(order.end(), rows[r].ids.begin(), rows[r].ids.end());
    }
    std::sort(order.begin(), order.end());
    order.erase(std::unique(order.begin(), order.end()), order.end());
    std::vector<Vec> part(rows.size() * k);
    if (width > UINT32_MAX)
        throw std::invalid_argument("routing");
    Buffer<> y(width), input(width), act(hidden);
    ExpertCall call{input.p, act.p, y.p, unsigned(width), hidden, clamp, layout};
    auto run = [&](unsigned id, std::span<const Byte> bytes) {
        for (size_t r = 0; r < rows.size(); ++r)
            for (size_t i = 0; i < k; ++i) {
                if (rows[r].ids[i] != id)
                    continue;
                input.put(z[r]);
                device_expert(bytes, call);
                part[r * k + i] = y.get();
            }
    };
    if constexpr (requires { bank.hold(std::span<const unsigned>(order)); }) {
        for (size_t at = 0; at < order.size();) {
            size_t n = bank.hold(std::span<const unsigned>(order).subspan(at));
            if (!n || n > order.size() - at)
                throw std::runtime_error("expert group");
            for (size_t j = at; j < at + n; ++j)
                run(order[j], bank.device(order[j]));
            bank.release();
            at += n;
        }
    } else {
        Scratch<Byte> staged;
        for (auto id : order) {
            auto src = bank(id);
            Byte *p = staged.put(src);
            run(id, {p, src.size()});
        }
    }
    std::vector<Vec> result;
    result.reserve(rows.size());
    Scratch<> sum_buf, w_buf;
    for (size_t r = 0; r < rows.size(); ++r) {
        sum_buf.zero(width);
        float *sum_p = sum_buf.buf->p;
        float *w_p = w_buf.put(rows[r].weights);
        for (size_t i = 0; i < k; ++i) {
            y.put(part[r * k + i]);
            accumulate<<<(width + 255) / 256, 256>>>(sum_p, y.p, width, scale, w_p, i);
        }
        result.push_back(sum_buf.get(width));
    }
    return result;
}
static __global__ void accept(const unsigned *drafts, unsigned n, const unsigned *target,
                              const unsigned *stop, spec::DeviceAcceptSlot *slot) {
    *slot = spec::device_accept_round(drafts, n, target, stop, 1, 1);
}
inline spec::DeviceAcceptSlot verify(std::span<const unsigned> drafts, std::span<const unsigned> target,
                                     unsigned stop) {
    if (drafts.empty() || target.size() != drafts.size() + 1)
        throw std::invalid_argument("verify window");
    Buffer<unsigned> a(drafts), b(target), s(std::span<const unsigned>(&stop, 1));
    Buffer<spec::DeviceAcceptSlot> slot(1);
    accept<<<1, 1>>>(a.p, drafts.size(), b.p, s.p, slot.p);
    return slot.get()[0];
}
} // namespace strix::exec::gpu_rows

namespace strix::exec::gpu_rows {
// The pending selection has been emitted but has not entered the recurrent
// target. Stop evaluating target rows at first mismatch so no GDP rollback
// is needed. Truncate speculative cache entries beyond committed inputs.
template <class Target, class Draft, class Select>
Ids greedy(Vec hidden, unsigned limit, unsigned stop, unsigned depth, Target target, Draft draft,
           Select select, unsigned &draft_used) {
    Ids result;
    if (!limit)
        return result;
    result.push_back(select(hidden));
    while (result.size() < limit && result.back() != stop) {
        unsigned pending = result.back();
        if (!depth) {
            hidden = target(pending);
            result.push_back(select(hidden));
            continue;
        }
        unsigned start = draft_used;
        unsigned count = std::min<unsigned>(depth, limit - result.size());
        Ids guesses, truth;
        auto h = hidden;
        for (unsigned i = 0; i < count; i++) {
            h = draft(h, i ? guesses.back() : pending);
            guesses.push_back(select(h));
            if (guesses.back() == stop)
                break;
        }
        for (unsigned i = 0; i <= guesses.size(); i++) {
            unsigned input = i ? guesses[i - 1] : pending;
            if (i == guesses.size())
                draft(h, input);
            hidden = target(input);
            truth.push_back(select(hidden));
            if (truth.back() == stop || i == guesses.size() || truth.back() != guesses[i])
                break;
        }
        truth.resize(guesses.size() + 1, stop);
        auto slot = verify(guesses, truth, stop);
        draft_used = start + slot.accepted + 1;
        result.insert(result.end(), guesses.begin(), guesses.begin() + slot.accepted);
        if (result.size() < limit)
            result.push_back(slot.bonus);
    }
    return result;
}

struct Picked {
    unsigned id;
    double confidence;
};
// Verify the pending row and its drafts as one layer-major window. rows()
// evaluates every input, including rows a mismatch later discards. commit()
// receives the accepted prefix and restores recurrent state and caches to it.
// budget.extend() asks before each draft step and budget.keep() after it,
// once the confidence of the new row's input is known.
template <class RowsFn, class Commit, class Draft, class Pick, class Budget>
Ids greedy_window(Vec hidden, unsigned limit, unsigned stop, RowsFn rows, Commit commit, Draft draft,
                  Pick pick, Budget &budget, unsigned &draft_used) {
    Ids result;
    if (!limit)
        return result;
    result.push_back(pick(hidden).id);
    while (result.size() < limit && result.back() != stop) {
        const unsigned pending = result.back(), start = draft_used;
        const size_t room = limit - result.size();
        Ids inputs{pending};
        auto h = hidden;
        double chain = 1;
        while (inputs.size() <= room && budget.extend(unsigned(inputs.size() - 1), chain)) {
            auto next = draft(h, inputs.back());
            auto guess = pick(next);
            chain *= guess.confidence;
            if (!budget.keep(unsigned(inputs.size()), chain)) {
                draft_used = start + unsigned(inputs.size() - 1);
                break;
            }
            h = std::move(next);
            inputs.push_back(guess.id);
            if (guess.id == stop)
                break;
        }
        const std::span<const unsigned> guesses(inputs.data() + 1, inputs.size() - 1);
        auto hiddens = rows(std::span<const unsigned>(inputs));
        if (hiddens.size() != inputs.size())
            throw std::runtime_error("verify window");
        Ids truth;
        for (size_t i = 0; i < inputs.size(); i++) {
            truth.push_back(pick(hiddens[i]).id);
            if (truth.back() == stop || i == guesses.size() || truth.back() != guesses[i])
                break;
        }
        unsigned accepted = 0, bonus = truth[0];
        if (!guesses.empty()) {
            truth.resize(inputs.size(), stop);
            auto slot = verify(guesses, truth, stop);
            accepted = slot.accepted;
            bonus = slot.bonus;
        }
        commit(accepted + 1, unsigned(inputs.size()));
        hidden = std::move(hiddens[accepted]);
        if (!guesses.empty()) {
            if (accepted == guesses.size())
                draft(h, guesses.back());
            draft_used = start + accepted + 1;
        }
        result.insert(result.end(), guesses.begin(), guesses.begin() + accepted);
        if (result.size() < limit)
            result.push_back(bonus);
    }
    return result;
}
} // namespace strix::exec::gpu_rows
