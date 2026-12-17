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
//       and in one pass, and with a load-time pass of 3 rows plus admitted wide prompt passes (admit_prompt_passes);
//   (5) per-group dispatch (Table::mma_min_rows = 16, 40 rows: three groups of >= 16 entries, one of 4): raw slots ==
//       the emulation with the MMA sums for the populated groups and the split sums for the small one, bitwise (the
//       small group's slots equal the all-split emulation, the populated ones differ from it: negative control);
//       the DS41 site with the same threshold, and 2- and 11-row windows below it == the exact split emulation.
// Usage: strix-cuda-ds41-k2-experts-tests [--bench [--mma | --mma-min-rows N] [--rows A,B,..]] [scratch dir]
//   --bench: one DS41 layer (384 experts, top 6) per K form on the device, routes + trellis experts per site, rows
//   1 .. 512 (timing only; not a test).
#include "strix/cuda/ds41_k2_experts.hpp"
#include "strix/cuda/ds41_moe.hpp"

#include "cuda/core/dense/trellis_row_mma.cuh"
#include "cuda/core/trellis_experts.hpp"
#include "cuda/core/trellis_experts_reference.hpp"

#include <cuda_runtime.h>
#include <mma.h>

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
std::vector<float> device_raw(const tx::Table& table, const std::vector<float>& x, const std::vector<std::uint32_t>& ids, unsigned rows) {
    Dev<float> dx(x.size()), raw(std::size_t{rows} * kTopK * H);
    Dev<std::uint32_t> did(ids.size()), scratch(kExperts);
    dx.put(x);
    did.put(ids);
    Routes rt(rows, kTopK);
    routes(rt, did.p, rows, kTopK, kExperts, scratch.p);
    const unsigned entries = rows * kTopK;
    Dev<std::uint8_t> ws(tx::workspace_bytes(table, entries));
    tx::View v;
    v.table = table;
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

// Independent projection oracle. Decode with the host format reader and
// multiply a dense row-major operand via WMMA, without packed fragment loads.
__global__ void oracle_gemm(const __half* a, const __half* b, float* d, unsigned k, unsigned n) {
    using namespace nvcuda::wmma;
    fragment<matrix_a, 16, 16, 16, __half, row_major> x;
    fragment<matrix_b, 16, 16, 16, __half, row_major> w;
    fragment<accumulator, 16, 16, 16, float> acc;
    fill_fragment(acc, 0.0F);
    for (unsigned j = 0; j < k; j += 16) {
        load_matrix_sync(x, a + blockIdx.y * 16 * k + j, k);
        load_matrix_sync(w, b + j * n + blockIdx.x * 16, n);
        mma_sync(acc, x, w, acc);
    }
    store_matrix_sync(d + blockIdx.y * 16 * n + blockIdx.x * 16, acc, n, mem_row_major);
}

std::vector<std::vector<float>> mma_sums(const ref::Matrix& m,
                                         const std::vector<std::vector<std::uint16_t>>& t, unsigned) {
    const unsigned blocks = (static_cast<unsigned>(t.size()) + 15U) / 16U;
    std::vector<std::uint16_t> a(blocks * 16U * m.in), b(m.in * m.out);
    for (std::size_t r = 0; r < t.size(); ++r) std::copy(t[r].begin(), t[r].end(), a.data() + r * m.in);
    float tile[16][16];
    for (unsigned k = 0; k < m.in; k += 16)
        for (unsigned n = 0; n < m.out; n += 16) {
            ref::decode_tile(m, k / 16, n / 16, tile);
            for (unsigned i = 0; i < 16; ++i)
                for (unsigned j = 0; j < 16; ++j)
                    b[(k + i) * m.out + n + j] = ops::fh(tile[i][j]);
        }
    Dev<std::uint16_t> da(a.size()), db(b.size());
    Dev<float> dd(blocks * 16U * m.out);
    da.put(a);
    db.put(b);
    oracle_gemm<<<dim3(m.out / 16, blocks), 32>>>(reinterpret_cast<const __half*>(da.p),
                                                  reinterpret_cast<const __half*>(db.p), dd.p, m.in, m.out);
    CK(cudaGetLastError());
    const auto d = dd.get();
    std::vector<std::vector<float>> out;
    for (std::size_t r = 0; r < t.size(); ++r) out.emplace_back(d.data() + r * m.out, d.data() + (r + 1) * m.out);
    return out;
}

// Exercise both dense row schedules, including the existing wider rates,
// against the same independent projection oracle with a partial second tile.
bool row_projections() {
    constexpr unsigned dim = 128, rows = 19;
    std::mt19937 rng(772);
    std::vector<std::vector<std::uint16_t>> t(rows, std::vector<std::uint16_t>(dim));
    std::vector<std::uint16_t> flat;
    for (auto& row : t) {
        for (auto& x : row) x = random_scale(rng);
        flat.insert(flat.end(), row.begin(), row.end());
    }
    Dev<std::uint16_t> a(flat.size());
    a.put(flat);
    Dev<float> d(rows * dim);
    for (unsigned bits = 1; bits <= 6; ++bits) {
        Mat w;
        w.in = w.out = dim;
        w.bits = bits;
        w.tiles.resize(dim * dim * bits / 8);
        for (auto& b : w.tiles) b = static_cast<std::uint8_t>(rng());
        Dev<std::uint8_t> packed(w.tiles.size());
        packed.put(w.tiles);
        const ops::Matrix m{reinterpret_cast<const std::uint16_t*>(packed.p), nullptr, nullptr, dim, dim, bits};
        const auto want = mma_sums(w.view(), t, 1);
        for (bool pre : {false, true}) {
            CK(cudaMemset(d.p, 0xff, d.n * sizeof(float)));
            ops::launch_row_project(m, a.p, d.p, rows, nullptr, pre);
            CK(cudaGetLastError());
            const auto got = d.get();
            for (unsigned r = 0; r < rows; ++r)
                if (std::memcmp(got.data() + r * dim, want[r].data(), dim * sizeof(float))) {
                    std::printf("K%u row projection mismatch at row %u pre=%d\n", bits, r, int(pre));
                    return false;
                }
        }
    }
    std::printf("K1..K6 row projections vs dense WMMA PASS\n");
    return true;
}

// Host emulation of every raw slot.
// mma: every expert with the MMA sums; mma_min_rows > 0: the experts with at least that many entries (per-group dispatch).
std::vector<float> emulated_raw(const std::vector<Expert>& ex, const std::vector<float>& x, const std::vector<std::uint32_t>& ids, unsigned rows, bool mma = false,
                                unsigned mma_min_rows = 0) {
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
        const bool use_mma = mma || (mma_min_rows != 0U && xs.size() >= mma_min_rows);
        const auto out = ref::expert_rows(ex[e][0].view(), ex[e][1].view(), ex[e][2].view(), xs, kLimit, kGateSplits, kDownSplits,
                                          use_mma ? mma_sums : ref::split_sums);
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

// y of the DS41 site (pack -> K2Experts) with the given pass rows; wide_rows > 0: then admit prompt passes of that many
// rows (no reserve); mma_min_rows: per-group dispatch.
std::vector<float> site_y(const std::filesystem::path& dir, unsigned pass_rows, const std::vector<float>& x, const std::vector<std::uint32_t>& ids,
                          const std::vector<float>& weights, const std::vector<float>& shared, unsigned rows, bool mma = false,
                          unsigned wide_rows = 0, unsigned mma_min_rows = 0, unsigned window_rows = 8) {
    dc::K2Experts k;
    dc::K2Experts::Options o;
    o.pack = dir;
    o.mma = mma;
    o.mma_min_rows = mma_min_rows;
    o.window_rows = window_rows;
    o.first_layer = 0;
    o.end_layer = 1;
    o.geometry = {H, I, kExperts, 0};
    o.top_k = kTopK;
    o.limit = kLimit;
    o.capacity_rows = rows;
    o.pass_rows = std::min(pass_rows, rows);
    o.verbose = false;
    k.load(o);
    if (wide_rows) {
        const unsigned admitted = k.admit_prompt_passes(wide_rows, 0);
        if (admitted != std::min(wide_rows, rows) && admitted > o.pass_rows) {
            std::printf("admit_prompt_passes: %u admitted of %u\n", admitted, wide_rows);
            std::exit(1);
        }
    }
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
    // Exercise aliasing HC expansion and carry on the single-pass path.
    Dev<float> residual(shared.size() * 4U), mixes(rows * 24U), carry(rows * 4U);
    std::vector<float> res(shared.size() * 4U), mix(rows * 24U);
    for (std::size_t i = 0; i < res.size(); ++i) res[i] = x[(i * 13U) % x.size()];
    for (std::size_t i = 0; i < mix.size(); ++i) mix[i] = shared[i % shared.size()];
    residual.put(res);
    mixes.put(mix);
    s.hc_residual = s.hc_out = residual.p;
    s.hc_mixes = mixes.p;
    s.hc_pre_carry = carry.p;
    k.enqueue(s);
    CK(cudaDeviceSynchronize());
    const auto out = y.get(), expanded = residual.get(), pre = carry.get();
    for (unsigned r = 0; r < rows; ++r) {
        const auto* m = mix.data() + r * 24U;
        for (unsigned q = 0; q < 4; ++q) {
            if (pre[r * 4U + q] != m[q]) std::exit(1);
            for (unsigned n = 0; n < H; ++n) {
                volatile float sum = 0.0F;
                for (unsigned j = 0; j < 4; ++j) {
                    volatile float term = m[8U + j * 4U + q] * res[(r * 4U + j) * H + n];
                    sum = sum + term;
                }
                volatile float term = m[4U + q] * out[r * H + n];
                const float expected = term + sum;
                if (std::memcmp(&expected, &expanded[(r * 4U + q) * H + n], sizeof(float))) {
                    std::fprintf(stderr, "HC mismatch row %u stream %u channel %u\n", r, q, n);
                    std::exit(1);
                }
            }
        }
    }
    return out;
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
    auto mma_table = T.t;
    mma_table.mma = true;
    mma_table.gate_splits = mma_table.down_splits = 1;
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
        const auto raw = device_raw(T.t, x, sh.ids, rows);
        const auto again = device_raw(T.t, x, sh.ids, rows);
        const auto emu = emulated_raw(ex, x, sh.ids, rows);
        if (rows == 2) {
            const auto tc = device_raw(mma_table, x, sh.ids, rows);
            std::printf("%-4s MMA vs split FP32: %zu / %zu different values (distinct identities)\n",
                        cs.name, mismatches(tc, emu), emu.size());
        }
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
        const auto yw = site_y(dir, 3, x, sh.ids, weights, shared, rows, false, rows);
        const auto ym = site_y(dir, rows, x, sh.ids, weights, shared, rows, false, 0, 16);  // every group below 16
        // threshold 2 reached by the populated groups, but the pass is a window (window_rows = rows): the exact kernels
        const auto yv = site_y(dir, rows, x, sh.ids, weights, shared, rows, false, 0, 2, rows);
        const std::size_t b3 = mismatches(y3, want), b1 = mismatches(y1, want), bw = mismatches(yw, want), bm = mismatches(ym, want),
                          bv = mismatches(yv, want);
        std::printf("%-4s rows %2u: DS41 site y (pack, routes, combine) vs host: passes of 3 %zu, one pass %zu, admitted wide pass %zu, "
                    "per-group dispatch below its threshold %zu, in a window %zu mismatches / %zu\n", cs.name, rows, b3, b1, bw, bm, bv,
                    want.size());
        good = good && b3 == 0U && b1 == 0U && bw == 0U && bm == 0U && bv == 0U;
    }
    {  // per-group dispatch: experts 0 (40 entries), 1 and 2 (18 each) on the MMA core, expert 3 (4 entries) on the split core
        constexpr unsigned rows = 40, min_rows = 16;
        std::vector<std::uint32_t> ids;
        for (unsigned r = 0; r < rows; ++r) {
            ids.push_back(0);
            ids.push_back(r < 36U ? 1U + r % 2U : 3U);
        }
        std::vector<float> x(std::size_t{rows} * H), weights(std::size_t{rows} * kTopK), shared(std::size_t{rows} * H);
        for (auto& v : x) v = xd(rng);
        for (auto& v : weights) v = wd(rng);
        for (auto& v : shared) v = xd(rng);
        auto mixed_table = T.t;
        mixed_table.mma_min_rows = min_rows;
        const auto raw = device_raw(mixed_table, x, ids, rows);
        const auto want = emulated_raw(ex, x, ids, rows, false, min_rows);
        const auto split = emulated_raw(ex, x, ids, rows);
        // Equality belongs to MMA. Exercise both empty-list cases and the
        // split worker stepping through multiple groups on gate/up.
        mixed_table.mma_min_rows = 4;
        const auto all_mma = device_raw(mixed_table, x, ids, rows);
        mixed_table.mma_min_rows = rows + 1U;
        const auto all_split = device_raw(mixed_table, x, ids, rows);
        const auto mma_bad = mismatches(all_mma, device_raw(mma_table, x, ids, rows));
        const auto split_bad = mismatches(all_split, split);
        std::printf("%-4s compact dispatch all MMA %zu, all split %zu mismatches\n", cs.name, mma_bad, split_bad);
        good = good && mma_bad == 0U && split_bad == 0U;
        std::size_t small_bad = 0, big_same = 0, big_n = 0;
        for (unsigned sl = 0; sl < rows * kTopK; ++sl) {
            const std::vector<float> a(raw.begin() + std::ptrdiff_t(sl) * H, raw.begin() + std::ptrdiff_t(sl + 1U) * H);
            const std::vector<float> b(split.begin() + std::ptrdiff_t(sl) * H, split.begin() + std::ptrdiff_t(sl + 1U) * H);
            if (ids[sl] == 3U) small_bad += mismatches(a, b);
            else {
                big_same += mismatches(a, b) == 0U;
                ++big_n;
            }
        }
        const auto y = site_y(dir, 3, x, ids, weights, shared, rows, false, rows, min_rows);
        const std::size_t bad = mismatches(raw, want), site_bad = mismatches(y, combine(want, ids, weights, shared, rows));
        std::printf("%-4s per-group dispatch (>= %u entries on MMA) rows %u: raw vs mixed emulation %zu, small group vs split %zu, "
                    "populated slots equal to split %zu / %zu (want 0), site %zu mismatches\n",
                    cs.name, min_rows, rows, bad, small_bad, big_same, big_n, site_bad);
        good = good && bad == 0U && small_bad == 0U && big_same == 0U && site_bad == 0U;
    }
    constexpr unsigned count = 512;
    std::vector<float> x(count * H), shared(count * H), weights(count * kTopK);
    for (auto& v : x) v = xd(rng);
    for (auto& v : shared) v = xd(rng);
    for (auto& v : weights) v = wd(rng);
    std::vector<std::uint32_t> ids;
    for (unsigned r = 0; r < count; ++r) {
        ids.push_back(0);
        ids.push_back(1 + r % 3);
    }
    const auto want = emulated_raw(ex, x, ids, count, true);
    const auto raw = device_raw(mma_table, x, ids, count);
    const auto y = site_y(dir, count, x, ids, weights, shared, count, true);
    const auto chunked = site_y(dir, 8, x, ids, weights, shared, count, true);
    const auto bad = mismatches(raw, want), site_bad = mismatches(y, combine(want, ids, weights, shared, count));
    std::size_t prefix_bad = mismatches(chunked, y);
    for (unsigned r = 1; r <= 8; ++r) {
        const auto prefix = device_raw(mma_table, x, ids, r);
        prefix_bad += mismatches(prefix, std::vector<float>(raw.begin(), raw.begin() + r * kTopK * H));
    }
    std::printf("%-4s MMA vs dense WMMA rows 512: raw %zu, site %zu, 8-row passes and prefixes 1..8 %zu mismatches\n",
                cs.name, bad, site_bad, prefix_bad);
    return good && !bad && !site_bad && !prefix_bad;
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

int bench(bool mma, unsigned mma_min_rows, const std::vector<unsigned>& rows_arg) {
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
    const std::string suffix = mma_min_rows ? ":" + std::to_string(mma_min_rows) : std::string();
    std::printf("identity %s%s\n", mma ? tx::kMmaIdentity : mma_min_rows ? tx::kMixedIdentity : tx::kIdentity, suffix.c_str());
    const std::vector<unsigned> row_set = rows_arg.empty() ? std::vector<unsigned>{1, 2, 4, 8, 32, 128, 512} : rows_arg;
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
        t.mma = mma;
        t.mma_min_rows = mma_min_rows;
        if (mma) t.gate_splits = t.down_splits = 1;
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
    bool do_bench = false, mma = false;
    unsigned mma_min_rows = 0;
    std::vector<unsigned> bench_rows;
    std::filesystem::path root = std::filesystem::temp_directory_path() / "strix_cuda_k2_experts_test";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench") do_bench = true;
        else if (a == "--mma") mma = true;
        else if (a == "--mma-min-rows" && i + 1 < argc) mma_min_rows = static_cast<unsigned>(std::stoul(argv[++i]));
        else if (a == "--rows" && i + 1 < argc) {
            const std::string list = argv[++i];
            for (std::size_t at = 0; at < list.size();) {
                const std::size_t comma = std::min(list.find(',', at), list.size());
                bench_rows.push_back(static_cast<unsigned>(std::stoul(list.substr(at, comma - at))));
                at = comma + 1U;
            }
        }
        else root = a;
    }
    if (do_bench) return bench(mma, mma_min_rows, bench_rows);
    std::mt19937 rng(20261216);
    const Case cases[] = {{"k2", [](unsigned, unsigned) { return 2U; }},
                          {"k1", [](unsigned, unsigned) { return 1U; }},
                          {"k21", [](unsigned e, unsigned m) { return m == 2U || e % 2U == 0U ? 2U : 1U; }}};
    bool good = row_projections();
    for (const auto& c : cases) good = run_case(c, root, rng) && good;
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    std::printf("%s\n", good ? "PASS" : "FAIL");
    return good ? 0 : 1;
} catch (const std::exception& e) {
    std::printf("FAIL: %s\n", e.what());
    return 1;
}
