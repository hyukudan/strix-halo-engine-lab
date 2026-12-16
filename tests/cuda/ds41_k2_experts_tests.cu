// GPU test of the CUDA shared trellis routed experts (src/cuda/core/trellis_experts.hpp) and of the deepseek41 binding
// (strix/cuda/ds41_k2_experts.hpp) at the DS41 shape (H 5120, I 2304; gate / up 16 splits, down 4), 4 experts with
// random tiles and random FP16 suh / svh, for three layers: every matrix K2, every matrix K1, and K2+K1 (down K2, gate
// / up K1 on odd experts: the per-(expert, matrix) descriptor form):
//   (1) every raw slot == the host emulation (trellis_experts_reference.hpp), bitwise; 2 rows x top 2, and 11 rows
//       x top 2 with expert 0 in every row (11 entries: the 8-entry chunk loop);
//   (2) the same launch twice gives the same bits;
//   (3) raw vs a float64 reference of the EXL3 linear (mul1 codebook, normalized H128, clamped SwiGLU in double):
//       relative L2 < 1e-2 (FP16 activations);
//   (4) the DS41 site from a pack on disk (ds41::k2::Pack -> device images, routes, combine): y == (shared + low) +
//       high of the emulated raw slots (ascending expert id, low = id < experts / 2), bitwise, in passes of 3 rows
//       and in one pass.
// Usage: strix-cuda-ds41-k2-experts-tests [--bench] [scratch dir]
//   --bench: one DS41 layer (384 experts, top 6) per K form on the device, routes + trellis experts per site, rows
//   1 .. 512 (timing only; not a test).
#include "strix/cuda/ds41_k2_experts.hpp"
#include "strix/cuda/ds41_moe.hpp"

#include "cuda/core/trellis_experts.hpp"
#include "cuda/core/trellis_experts_reference.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

namespace tx = strix::cuda::core::trellis_experts;
namespace ref = tx::reference;
namespace ops = strix::cuda::core::trellis_ops;
namespace k2 = strix::ds41::k2;
namespace dc = strix::ds41::cuda;

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA error %s: %s\n", #x, cudaGetErrorString(e_));             \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

template <class T> struct Dev {
    T* p = nullptr;
    std::size_t n = 0;
    explicit Dev(std::size_t count) : n(count) { CK(cudaMalloc(&p, std::max<std::size_t>(1, count) * sizeof(T))); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void put(const std::vector<T>& v) { CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get() const {
        std::vector<T> v(n);
        CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

constexpr unsigned H = 5120, I = 2304, kExperts = 4, kTopK = 2, kGateSplits = 16, kDownSplits = 4;
constexpr float kLimit = 10.0F;

struct Mat {
    std::vector<std::uint8_t> tiles;
    unsigned bits = 2, in = 0, out = 0;
    std::vector<std::uint16_t> suh, svh;
    [[nodiscard]] ref::Matrix view() const { return {tiles.data(), bits, suh.data(), svh.data(), in, out}; }
};
using Expert = std::array<Mat, 3>;

std::uint16_t random_scale(std::mt19937& rng) {
    std::uniform_real_distribution<float> mag(0.75F, 1.25F);
    return ops::fh((rng() & 1U) ? -mag(rng) : mag(rng));
}

std::vector<Expert> make_experts(const std::function<unsigned(unsigned, unsigned)>& bits, std::mt19937& rng) {
    std::vector<Expert> ex(kExperts);
    for (unsigned e = 0; e < kExperts; ++e)
        for (unsigned m = 0; m < 3; ++m) {
            Mat& w = ex[e][m];
            w.bits = bits(e, m);
            w.in = m < 2 ? H : I;
            w.out = m < 2 ? I : H;
            w.tiles.resize(std::size_t{w.in} * w.out * w.bits / 8U);
            for (auto& b : w.tiles) b = static_cast<std::uint8_t>(rng() & 255U);
            w.suh.resize(w.in);
            w.svh.resize(w.out);
            for (auto& v : w.suh) v = random_scale(rng);
            for (auto& v : w.svh) v = random_scale(rng);
        }
    return ex;
}

// The layer's device table (regions per matrix, descriptor offsets in expert order).
struct DeviceTable {
    std::vector<std::unique_ptr<Dev<std::uint8_t>>> tiles;
    std::vector<std::unique_ptr<Dev<std::uint16_t>>> vecs;
    std::unique_ptr<Dev<std::uint64_t>> desc;
    tx::Table t;
    explicit DeviceTable(const std::vector<Expert>& ex) {
        const auto E = static_cast<unsigned>(ex.size());
        std::vector<std::uint64_t> d(std::size_t{E} * 3U);
        for (unsigned m = 0; m < 3; ++m) {
            std::vector<std::uint8_t> region;
            std::vector<std::uint16_t> suh, svh;
            for (unsigned e = 0; e < E; ++e) {
                d[std::size_t{e} * 3U + m] = std::uint64_t{region.size()} | (std::uint64_t{ex[e][m].bits} << tx::kDescBitsShift);
                region.insert(region.end(), ex[e][m].tiles.begin(), ex[e][m].tiles.end());
                suh.insert(suh.end(), ex[e][m].suh.begin(), ex[e][m].suh.end());
                svh.insert(svh.end(), ex[e][m].svh.begin(), ex[e][m].svh.end());
            }
            tiles.push_back(std::make_unique<Dev<std::uint8_t>>(region.size()));
            tiles.back()->put(region);
            t.tiles[m] = tiles.back()->p;
            vecs.push_back(std::make_unique<Dev<std::uint16_t>>(suh.size()));
            vecs.back()->put(suh);
            t.suh[m] = vecs.back()->p;
            vecs.push_back(std::make_unique<Dev<std::uint16_t>>(svh.size()));
            vecs.back()->put(svh);
            t.svh[m] = vecs.back()->p;
        }
        desc = std::make_unique<Dev<std::uint64_t>>(d.size());
        desc->put(d);
        t.desc = desc->p;
        t.hidden = H;
        t.inter = I;
        t.gate_splits = kGateSplits;
        t.down_splits = kDownSplits;
    }
};

struct Routes {
    Dev<std::uint32_t> mem;
    dc::MoeRoutes r;
    Routes(unsigned rows, unsigned top_k) : mem(5U * rows * top_k + 1U + rows + 2U) {
        const std::size_t n = std::size_t{rows} * top_k;
        r.experts = mem.p;
        r.rows = mem.p + n;
        r.slots = mem.p + 2U * n;
        r.order = mem.p + 3U * n;
        r.begins = mem.p + 4U * n;
        r.low_counts = mem.p + 5U * n + 1U;
        r.counts = mem.p + 5U * n + 1U + rows;
    }
};

void routes(const Routes& out, const std::uint32_t* ids, unsigned rows, unsigned top_k, unsigned experts, std::uint32_t* scratch) {
    dc::MoeRoutesView v;
    v.ids = ids;
    v.rows = rows;
    v.top_k = top_k;
    v.experts = experts;
    v.split = experts / 2U;
    v.scratch = scratch;
    v.out = out.r;
    dc::enqueue_moe_routes(v, nullptr);
}

// Raw slots of the shared kernels for rows x (ids [rows][kTopK]).
std::vector<float> device_raw(const DeviceTable& T, const std::vector<float>& x, const std::vector<std::uint32_t>& ids, unsigned rows) {
    Dev<float> dx(x.size()), raw(std::size_t{rows} * kTopK * H);
    Dev<std::uint32_t> did(ids.size()), scratch(kExperts);
    dx.put(x);
    did.put(ids);
    Routes rt(rows, kTopK);
    routes(rt, did.p, rows, kTopK, kExperts, scratch.p);
    const unsigned entries = rows * kTopK;
    Dev<std::uint8_t> ws(tx::workspace_bytes(T.t, entries));
    tx::View v;
    v.table = T.t;
    v.groups = {rt.r.experts, rt.r.begins, rt.r.rows, rt.r.slots, rt.r.counts, std::min(entries, kExperts)};
    v.x = dx.p;
    v.ids = did.p;
    v.entries = entries;
    v.limit = kLimit;
    v.raw = raw.p;
    v.workspace = ws.p;
    tx::enqueue(v, nullptr);
    CK(cudaDeviceSynchronize());
    return raw.get();
}

// Host emulation of every raw slot.
std::vector<float> emulated_raw(const std::vector<Expert>& ex, const std::vector<float>& x, const std::vector<std::uint32_t>& ids, unsigned rows) {
    std::vector<float> raw(std::size_t{rows} * kTopK * H);
    for (unsigned e = 0; e < kExperts; ++e) {
        std::vector<const float*> xs;
        std::vector<unsigned> slots;
        for (unsigned s = 0; s < rows * kTopK; ++s)
            if (ids[s] == e) {
                xs.push_back(x.data() + std::size_t{s / kTopK} * H);
                slots.push_back(s);
            }
        if (xs.empty()) continue;
        const auto out = ref::expert_rows(ex[e][0].view(), ex[e][1].view(), ex[e][2].view(), xs, kLimit, kGateSplits, kDownSplits);
        for (std::size_t i = 0; i < slots.size(); ++i) std::copy(out[i].begin(), out[i].end(), raw.begin() + std::ptrdiff_t(slots[i]) * H);
    }
    return raw;
}

void fwht128(std::vector<double>& v) {
    for (std::size_t b = 0; b < v.size(); b += 128)
        for (std::size_t h = 1; h < 128; h <<= 1)
            for (std::size_t i = b; i < b + 128; i += 2 * h)
                for (std::size_t j = i; j < i + h; ++j) {
                    const double a = v[j], c = v[j + h];
                    v[j] = a + c;
                    v[j + h] = a - c;
                }
    for (auto& x : v) x /= std::sqrt(128.0);
}

std::vector<double> linear64(const Mat& m, const std::vector<double>& x) {
    std::vector<double> u(m.in), acc(m.out, 0.0);
    for (unsigned k = 0; k < m.in; ++k) u[k] = x[k] * double(ops::hf(m.suh[k]));
    fwht128(u);
    const ref::Matrix view = m.view();
    float w[16][16];
    for (unsigned tk = 0; tk < m.in / 16U; ++tk)
        for (unsigned tn = 0; tn < m.out / 16U; ++tn) {
            ref::decode_tile(view, tk, tn, w);
            for (unsigned kk = 0; kk < 16; ++kk)
                for (unsigned nn = 0; nn < 16; ++nn) acc[tn * 16U + nn] += u[tk * 16U + kk] * double(w[kk][nn]);
        }
    fwht128(acc);
    for (unsigned n = 0; n < m.out; ++n) acc[n] *= double(ops::hf(m.svh[n]));
    return acc;
}

std::vector<double> expert64(const Expert& ex, const float* x) {
    const std::vector<double> xd(x, x + H);
    const auto g = linear64(ex[0], xd), u = linear64(ex[1], xd);
    std::vector<double> act(I);
    for (unsigned n = 0; n < I; ++n) {
        const double gc = std::min(g[n], double(kLimit)), uc = std::clamp(u[n], -double(kLimit), double(kLimit));
        act[n] = gc / (1.0 + std::exp(-gc)) * uc;
    }
    return linear64(ex[2], act);
}

void write_pack(const std::filesystem::path& file, const std::vector<std::pair<std::string, std::vector<std::uint8_t>>>& data,
                const std::vector<std::string>& meta) {
    std::string header = "{";
    std::uint64_t off = 0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        header += (i ? "," : "") + std::string("\"") + data[i].first + "\":{" + meta[i] + ",\"data_offsets\":[" + std::to_string(off) + "," +
                  std::to_string(off + data[i].second.size()) + "]}";
        off += data[i].second.size();
    }
    header += "}";
    while (header.size() % 8U != 0U) header += ' ';
    std::ofstream f(file, std::ios::binary);
    const std::uint64_t n = header.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(header.data(), static_cast<std::streamsize>(n));
    for (const auto& d : data) f.write(reinterpret_cast<const char*>(d.second.data()), static_cast<std::streamsize>(d.second.size()));
}

std::vector<std::uint8_t> bytes_of(const std::vector<std::uint16_t>& v) {
    std::vector<std::uint8_t> b(2U * v.size());
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

void write_layer_pack(const std::filesystem::path& dir, const std::vector<Expert>& ex) {
    std::vector<std::pair<std::string, std::vector<std::uint8_t>>> data;
    std::vector<std::string> meta;
    for (unsigned e = 0; e < kExperts; ++e)
        for (unsigned m = 0; m < 3; ++m) {
            const Mat& w = ex[e][m];
            const std::string name = k2::pack_name(0, e, static_cast<k2::Mat>(m));
            data.push_back({name + ".trellis", w.tiles});
            meta.push_back("\"dtype\":\"I16\",\"shape\":[" + std::to_string(w.in / 16) + "," + std::to_string(w.out / 16) + "," +
                           std::to_string(16 * w.bits) + "]");
            data.push_back({name + ".suh", bytes_of(w.suh)});
            meta.push_back("\"dtype\":\"F16\",\"shape\":[" + std::to_string(w.in) + "]");
            data.push_back({name + ".svh", bytes_of(w.svh)});
            meta.push_back("\"dtype\":\"F16\",\"shape\":[" + std::to_string(w.out) + "]");
            data.push_back({name + ".mul1", {0x2D, 0xD1, 0xDC, 0x83}});
            meta.push_back("\"dtype\":\"I32\",\"shape\":[]");
        }
    std::filesystem::create_directories(dir);
    write_pack(dir / "x.L0.c00.safetensors", data, meta);
}

// y of the DS41 site (pack -> K2Experts) with the given pass rows.
std::vector<float> site_y(const std::filesystem::path& dir, unsigned pass_rows, const std::vector<float>& x, const std::vector<std::uint32_t>& ids,
                          const std::vector<float>& weights, const std::vector<float>& shared, unsigned rows) {
    dc::K2Experts k;
    dc::K2Experts::Options o;
    o.pack = dir;
    o.first_layer = 0;
    o.end_layer = 1;
    o.geometry = {H, I, kExperts, 0};
    o.top_k = kTopK;
    o.limit = kLimit;
    o.capacity_rows = rows;
    o.pass_rows = std::min(pass_rows, rows);
    o.verbose = false;
    k.load(o);
    Dev<float> dx(x.size()), dw(weights.size()), dsh(shared.size()), raw(std::size_t{rows} * kTopK * H), y(std::size_t{rows} * H);
    Dev<std::uint32_t> did(ids.size());
    dx.put(x);
    dw.put(weights);
    dsh.put(shared);
    did.put(ids);
    dc::CudaMoeSite s;
    s.layer = 0;
    s.rows = rows;
    s.stream = nullptr;
    s.ids = did.p;
    s.weights = dw.p;
    s.shared = dsh.p;
    s.raw = raw.p;
    s.y = y.p;
    s.x_f32 = dx.p;
    k.enqueue(s);
    CK(cudaDeviceSynchronize());
    return y.get();
}

// (shared + low) + high per row over the slots in ascending expert id, low = id < experts / 2; each step one product
// then one add (enqueue_moe_combine's order).
std::vector<float> combine(const std::vector<float>& raw, const std::vector<std::uint32_t>& ids, const std::vector<float>& weights,
                           const std::vector<float>& shared, unsigned rows) {
    std::vector<float> y(std::size_t{rows} * H);
    for (unsigned r = 0; r < rows; ++r) {
        std::vector<unsigned> order(kTopK);
        for (unsigned k = 0; k < kTopK; ++k) order[k] = r * kTopK + k;
        std::sort(order.begin(), order.end(), [&](unsigned a, unsigned b) { return ids[a] < ids[b]; });
        for (unsigned n = 0; n < H; ++n) {
            float low = 0.0F, high = 0.0F;
            for (const unsigned s : order) {
                volatile float p = weights[s] * raw[std::size_t{s} * H + n];
                if (ids[s] < kExperts / 2U) low = low + p;
                else high = high + p;
            }
            volatile float a = shared[std::size_t{r} * H + n] + low;
            y[std::size_t{r} * H + n] = a + high;
        }
    }
    return y;
}

std::size_t mismatches(const std::vector<float>& a, const std::vector<float>& b) {
    std::size_t bad = 0;
    for (std::size_t i = 0; i < a.size(); ++i) bad += std::memcmp(&a[i], &b[i], 4) != 0;
    return bad;
}

struct Case {
    const char* name;
    std::function<unsigned(unsigned, unsigned)> bits;
};

bool run_case(const Case& cs, const std::filesystem::path& root, std::mt19937& rng) {
    bool good = true;
    const auto ex = make_experts(cs.bits, rng);
    const DeviceTable T(ex);
    const auto dir = root / cs.name;
    write_layer_pack(dir, ex);
    std::uniform_real_distribution<float> xd(-0.05F, 0.05F), wd(0.05F, 0.6F);
    struct Shape { unsigned rows; std::vector<std::uint32_t> ids; };
    std::vector<Shape> shapes{{2, {2, 0, 1, 2}}};
    {
        Shape big{11, {}};
        for (unsigned r = 0; r < big.rows; ++r) {  // expert 0 in every row: 11 entries of one expert
            big.ids.push_back(r % 2U == 0U ? 0U : 1U + r % 3U);
            big.ids.push_back(r % 2U == 0U ? 1U + r % 3U : 0U);
        }
        shapes.push_back(big);
    }
    for (const auto& sh : shapes) {
        const unsigned rows = sh.rows;
        std::vector<float> x(std::size_t{rows} * H), weights(std::size_t{rows} * kTopK), shared(std::size_t{rows} * H);
        for (auto& v : x) v = xd(rng);
        for (auto& v : weights) v = wd(rng);
        for (auto& v : shared) v = xd(rng);
        const auto raw = device_raw(T, x, sh.ids, rows);
        const auto again = device_raw(T, x, sh.ids, rows);
        const auto emu = emulated_raw(ex, x, sh.ids, rows);
        const std::size_t bad = mismatches(raw, emu), rerun = mismatches(raw, again);
        std::printf("%-4s rows %2u: raw vs host emulation %zu / %zu mismatches, rerun %zu\n", cs.name, rows, bad, raw.size(), rerun);
        good = good && bad == 0U && rerun == 0U;
        if (rows == 2U) {
            double num = 0.0, den = 0.0;
            for (unsigned s = 0; s < rows * kTopK; ++s) {
                const auto r64 = expert64(ex[sh.ids[s]], x.data() + std::size_t{s / kTopK} * H);
                for (unsigned n = 0; n < H; ++n) {
                    const double d = double(raw[std::size_t{s} * H + n]) - r64[n];
                    num += d * d;
                    den += r64[n] * r64[n];
                }
            }
            const double rel = std::sqrt(num / den);
            std::printf("%-4s rows %2u: raw vs float64 reference rel L2 %.3e\n", cs.name, rows, rel);
            good = good && rel < 1e-2;
        }
        const auto want = combine(emu, sh.ids, weights, shared, rows);
        const auto y3 = site_y(dir, 3, x, sh.ids, weights, shared, rows);
        const auto y1 = site_y(dir, rows, x, sh.ids, weights, shared, rows);
        const std::size_t b3 = mismatches(y3, want), b1 = mismatches(y1, want);
        std::printf("%-4s rows %2u: DS41 site y (pack, routes, combine) vs host: passes of 3 %zu, one pass %zu mismatches / %zu\n", cs.name,
                    rows, b3, b1, want.size());
        good = good && b3 == 0U && b1 == 0U;
    }
    return good;
}

// ---- --bench: one DS41 layer on the device
__global__ void fill_kernel(std::uint32_t* p, std::size_t n, std::uint32_t seed) {
    for (std::size_t i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x; i < n; i += std::size_t{gridDim.x} * blockDim.x) {
        std::uint32_t h = static_cast<std::uint32_t>(i) * 0x9e3779b1U ^ seed;
        h ^= h >> 15U;
        h *= 0x2c1b3c6dU;
        h ^= h >> 12U;
        p[i] = h;
    }
}

int bench() {
    constexpr unsigned E = 384, K = 6;
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("device %s (sm_%d%d, %d SMs), DS41 layer: H %u, I %u, %u experts, top %u\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, H, I, E, K);
    struct Form { const char* name; std::function<unsigned(unsigned, unsigned)> bits; };
    const Form forms[] = {{"K2", [](unsigned, unsigned) { return 2U; }},
                          {"K1", [](unsigned, unsigned) { return 1U; }},
                          {"K2+K1", [](unsigned e, unsigned m) { return m == 2U || e % 2U == 0U ? 2U : 1U; }}};
    std::mt19937 rng(7);
    const unsigned row_set[] = {1, 2, 4, 8, 32, 128, 512};
    for (const auto& f : forms) {
        std::vector<std::uint64_t> desc(std::size_t{E} * 3U);
        std::array<std::uint64_t, 3> region{};
        std::vector<std::uint64_t> expert_bytes(E, 0);
        for (unsigned e = 0; e < E; ++e)
            for (unsigned m = 0; m < 3; ++m) {
                const std::uint64_t b = std::uint64_t{H} * I * f.bits(e, m) / 8U;
                desc[std::size_t{e} * 3U + m] = region[m] | (std::uint64_t{f.bits(e, m)} << tx::kDescBitsShift);
                region[m] += b;
                expert_bytes[e] += b;
            }
        std::vector<std::unique_ptr<Dev<std::uint32_t>>> mem;
        tx::Table t;
        for (unsigned m = 0; m < 3; ++m) {
            mem.push_back(std::make_unique<Dev<std::uint32_t>>(region[m] / 4U));
            fill_kernel<<<1024, 256>>>(mem.back()->p, region[m] / 4U, 0x1234U + m);
            t.tiles[m] = reinterpret_cast<const std::uint8_t*>(mem.back()->p);
        }
        std::vector<std::uint16_t> ones(std::size_t{E} * H, 0x3C00);
        Dev<std::uint16_t> vec(std::size_t{E} * H);
        vec.put(ones);
        for (unsigned m = 0; m < 3; ++m) t.suh[m] = t.svh[m] = vec.p;
        Dev<std::uint64_t> d(desc.size());
        d.put(desc);
        t.desc = d.p;
        t.hidden = H;
        t.inter = I;
        t.gate_splits = kGateSplits;
        t.down_splits = kDownSplits;
        const double gib = double(region[0] + region[1] + region[2]) / double(1ULL << 30);
        std::printf("%s: %.2f GiB of routed tiles on the device\n", f.name, gib);
        for (const unsigned rows : row_set) {
            std::vector<std::uint32_t> ids;  // K distinct uniform experts per row
            std::set<unsigned> unique;
            std::mt19937 r2(rows);
            for (unsigned r = 0; r < rows; ++r) {
                std::set<unsigned> row;
                while (row.size() < K) row.insert(static_cast<unsigned>(r2() % E));
                ids.insert(ids.end(), row.begin(), row.end());
                unique.insert(row.begin(), row.end());
            }
            std::uint64_t touched = 0;
            for (const unsigned e : unique) touched += expert_bytes[e];
            const unsigned entries = rows * K;
            Dev<float> x(std::size_t{rows} * H), raw(std::size_t{entries} * H);
            std::vector<float> xh(x.n);
            std::uniform_real_distribution<float> xd(-0.05F, 0.05F);
            for (auto& v : xh) v = xd(rng);
            x.put(xh);
            Dev<std::uint32_t> did(ids.size()), scratch(E);
            did.put(ids);
            Routes rt(rows, K);
            Dev<std::uint8_t> ws(tx::workspace_bytes(t, entries));
            tx::View v;
            v.table = t;
            v.groups = {rt.r.experts, rt.r.begins, rt.r.rows, rt.r.slots, rt.r.counts, std::min(entries, E)};
            v.x = x.p;
            v.ids = did.p;
            v.entries = entries;
            v.limit = kLimit;
            v.raw = raw.p;
            v.workspace = ws.p;
            const auto site = [&] {
                routes(rt, did.p, rows, K, E, scratch.p);
                tx::enqueue(v, nullptr);
            };
            for (int i = 0; i < 3; ++i) site();
            CK(cudaDeviceSynchronize());
            cudaEvent_t a, b;
            CK(cudaEventCreate(&a));
            CK(cudaEventCreate(&b));
            const int reps = rows <= 8U ? 50 : 10;
            CK(cudaEventRecord(a));
            for (int i = 0; i < reps; ++i) site();
            CK(cudaEventRecord(b));
            CK(cudaEventSynchronize(b));
            float ms = 0.0F;
            CK(cudaEventElapsedTime(&ms, a, b));
            CK(cudaEventDestroy(a));
            CK(cudaEventDestroy(b));
            const double us = 1e3 * double(ms) / reps;
            std::printf("  %-5s rows %3u: %9.1f us / layer site, %3zu experts touched, %7.1f GB/s of routed tiles, x40 layers %8.2f ms "
                        "(%8.1f rows/s routed only)\n",
                        f.name, rows, us, unique.size(), double(touched) / (us * 1e3), 40.0 * us / 1e3, rows / (40.0 * us * 1e-6));
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    bool do_bench = false;
    std::filesystem::path root = std::filesystem::temp_directory_path() / "strix_cuda_k2_experts_test";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench") do_bench = true;
        else root = a;
    }
    if (do_bench) return bench();
    std::mt19937 rng(20261216);
    const Case cases[] = {{"k2", [](unsigned, unsigned) { return 2U; }},
                          {"k1", [](unsigned, unsigned) { return 1U; }},
                          {"k21", [](unsigned e, unsigned m) { return m == 2U || e % 2U == 0U ? 2U : 1U; }}};
    bool good = true;
    for (const auto& c : cases) good = run_case(c, root, rng) && good;
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    std::printf("%s\n", good ? "PASS" : "FAIL");
    return good ? 0 : 1;
} catch (const std::exception& e) {
    std::printf("FAIL: %s\n", e.what());
    return 1;
}
