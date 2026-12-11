// Integer W4A4 g64 grouped expert body (src/moe_core/hip_grouped_iu4_g64.hpp) on the device against the CPU integer
// reference of its contract (src/moe_core/grouped_iu4_g64.hpp): every output bit of the full pass (token image, paired
// gate / up with the activation and down image in its epilogue, down), both activation variants, both tile plans, ragged
// tiles and an empty expert. The view's activation is a plain FP32 product so host and device agree bit for bit.
//   --timing [rows]  kernel-only rate of the pass at a prompt-chunk shape (256 experts, top 8): integer MAC rate of the
//                    two GEMM launches (TOPS = 2 x MAC / s) next to the launch times. No oracle in this mode.
// The rot form of the same body (src/moe_core/grouped_iu4a4_csr.hpp, the grouped trait of core/iu4a4_dense.hpp) runs the
// same checks against iu4a4_rot (quantise_row / dot): the full pass with scattered destination rows and a gate / up
// smoothing prologue, and the gate / up only pass (h rows and slot maxima). --timing reports it first.
// The streamed image (enqueue_stream_gguf) is checked at the host build's steps and at crafted steps (half-integer
// quotients, zero / subnormal / out-of-range / Inf / NaN steps, Inf / NaN values) against a4_code_f.
// Exit 77 without a device that has integer 4-bit WMMA.
#include "moe_core/hip_grouped_iu4_g64.hpp"
#include "moe_core/grouped_iu4a4_csr.hpp"
#include "moe_core/routed_iu4a4.hpp"
#include "strix/hip_arch_caps.hpp"
#include "strix/lowprec/capability.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
namespace i4 = strix::moe_core::grouped_iu4_g64;
using strix::core::IU4GroupTile;
constexpr unsigned H = 2048U, I = 512U;

void ok(hipError_t e, const char* what) {
    if (e == hipSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
}
template <class T> T* device(std::size_t count) {
    void* p = nullptr;
    ok(hipMalloc(&p, std::max<std::size_t>(count, 1U) * sizeof(T)), "hipMalloc");
    return static_cast<T*>(p);
}
template <class T> T* upload(const std::vector<T>& v) {
    T* p = device<T>(v.size());
    ok(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
    return p;
}

struct View {
    const std::uint32_t* rows_of;
    const IU4GroupTile* tiles;
    unsigned ntiles;
    const float* x;
    float* out;
    unsigned* failed;
    __host__ __device__ __forceinline__ const std::uint32_t* token_rows() const { return rows_of; }
    __device__ __forceinline__ unsigned tile_count() const { return ntiles; }
    __device__ __forceinline__ IU4GroupTile tile(unsigned t) const { return tiles[t]; }
    __device__ __forceinline__ float input(unsigned r, unsigned k) const { return x[std::size_t{r} * H + k]; }
    __device__ __forceinline__ void fail_row(unsigned) const { atomicOr(failed, 1U); }
    __device__ __forceinline__ float activation(unsigned, float g, float u) const { return g * u; }
    __device__ __forceinline__ float* output(unsigned pos) const { return out + std::size_t{pos} * H; }
    __device__ __forceinline__ float round(float v) const { return v; }
    __device__ __forceinline__ void store_activation(unsigned, unsigned, const float (&)[4]) const {}
};

struct Plan {
    std::vector<std::uint32_t> rows_of;  // position -> prompt row
    std::vector<std::uint32_t> expert_of;
    std::vector<IU4GroupTile> tiles;
};
// counts[e] positions of expert e (expert order), rows drawn at random; tiles of at most `cap` rows.
Plan make_plan(const std::vector<unsigned>& counts, unsigned rows, unsigned cap, std::mt19937& rng) {
    Plan p;
    for (unsigned e = 0; e < counts.size(); ++e) {
        const unsigned first = static_cast<unsigned>(p.rows_of.size());
        for (unsigned i = 0; i < counts[e]; ++i) {
            p.rows_of.push_back(static_cast<std::uint32_t>(rng() % rows));
            p.expert_of.push_back(e);
        }
        for (unsigned at = 0; at < counts[e]; at += cap) p.tiles.push_back({e, first + at, std::min(cap, counts[e] - at)});
    }
    return p;
}

struct Images {
    std::vector<std::uint8_t> codes[3];
    std::vector<std::uint16_t> scales[3];
    i4::LayerImage device{};
};
Images make_images(unsigned experts, i4::Activation a, std::mt19937& rng, unsigned distinct) {
    Images im;
    std::normal_distribution<float> dist(0.0F, 0.02F);
    for (unsigned m = 0; m < 3U; ++m) {
        const unsigned k = m == 2U ? I : H, n = m == 2U ? H : I;
        const std::size_t cb = i4::code_bytes(k, n), sc = i4::scale_count(k, n);
        im.codes[m].assign(experts * cb, 0);
        im.scales[m].assign(experts * sc, 0);
        std::vector<float> w(std::size_t{k} * n);
        for (unsigned e = 0; e < experts; ++e) {
            if (e >= distinct) {  // timing: repeat the first images
                std::memcpy(im.codes[m].data() + e * cb, im.codes[m].data() + (e % distinct) * cb, cb);
                std::memcpy(im.scales[m].data() + e * sc, im.scales[m].data() + (e % distinct) * sc, sc * 2U);
                continue;
            }
            for (auto& v : w) v = dist(rng);
            i4::build_matrix([&](unsigned c, float* out) { std::memcpy(out, w.data() + std::size_t{c} * k, k * sizeof(float)); },
                             k, n, a, strix::lowprec::a4::WeightRule::mse_clip, im.codes[m].data() + e * cb, im.scales[m].data() + e * sc);
        }
        im.device.codes[m] = upload(im.codes[m]);
        im.device.scales[m] = upload(im.scales[m]);
    }
    im.device.experts = experts;
    im.device.hidden = H;
    im.device.intermediate = I;
    im.device.activation = a;
    im.device.down_a4 = true;
    return im;
}

template <bool Rotate> i4::hip::Status run(const View& v, const Images& im, unsigned rows, unsigned positions, unsigned max_tiles,
                                           int plan, std::uint8_t* ws) {
    return i4::hip::launch<H, I, Rotate, true>(v, im.device, rows, positions, max_tiles, plan, ws, nullptr, [] {});
}

int oracle(i4::Activation a, int plan, std::mt19937& rng) {
    constexpr unsigned rows = 40U, experts = 5U;
    const unsigned cap = i4::tile_rows(plan);
    // A full tile plus a ragged one, a one-row expert, an empty expert, a 17-row expert, an exact multiple.
    const Plan p = make_plan({cap + 37U, 1U, 0U, 17U, cap}, rows, cap, rng);
    const unsigned positions = static_cast<unsigned>(p.rows_of.size()), ntiles = static_cast<unsigned>(p.tiles.size());
    const Images im = make_images(experts, a, rng, experts);
    std::vector<float> x(std::size_t{rows} * H);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    for (auto& v : x) v = dist(rng);
    for (unsigned k = 256U; k < 320U; ++k) x[3U * H + k] = 0.0F;  // an all-zero activation group
    x[7U * H + 1000U] = 80.0F;                                    // an outlier
    const unsigned max_tiles = ntiles + 3U;  // CTAs past the count leave at once
    const auto w = i4::workspace(rows, positions, max_tiles, H, I);
    auto* ws = device<std::uint8_t>(w.bytes);
    auto* out = device<float>(std::size_t{positions} * H);
    auto* failed = device<unsigned>(1U);
    ok(hipMemset(out, 0xff, std::size_t{positions} * H * sizeof(float)), "poison");
    ok(hipMemset(failed, 0, sizeof(unsigned)), "clear");
    const View view{upload(p.rows_of), upload(p.tiles), ntiles, upload(x), out, failed};
    const auto status = a == i4::Activation::h128 ? run<true>(view, im, rows, positions, max_tiles, plan, ws)
                                                 : run<false>(view, im, rows, positions, max_tiles, plan, ws);
    if (status.status != hipSuccess) {
        std::fprintf(stderr, "FAIL %s plan %d: %s (%s)\n", std::string(i4::word(a)).c_str(), plan, status.stage, hipGetErrorString(status.status));
        return 1;
    }
    ok(hipDeviceSynchronize(), "sync");
    std::vector<float> got(std::size_t{positions} * H);
    unsigned flag = 0;
    ok(hipMemcpy(got.data(), out, got.size() * sizeof(float), hipMemcpyDeviceToHost), "read");
    ok(hipMemcpy(&flag, failed, sizeof(flag), hipMemcpyDeviceToHost), "read flag");
    // CPU integer reference.
    std::vector<std::int8_t> tq(std::size_t{rows} * H), hq(I);
    std::vector<float> ts(std::size_t{rows} * (H / 64U)), hs(I / 64U), h(I);
    for (unsigned r = 0; r < rows; ++r) i4::quantise_row(x.data() + std::size_t{r} * H, H, a, tq.data() + std::size_t{r} * H, ts.data() + std::size_t{r} * (H / 64U));
    std::size_t differing = 0;
    for (unsigned pos = 0; pos < positions; ++pos) {
        const unsigned e = p.expert_of[pos], r = p.rows_of[pos];
        const auto* aq = tq.data() + std::size_t{r} * H;
        const auto* as = ts.data() + std::size_t{r} * (H / 64U);
        for (unsigned c = 0; c < I; ++c) {
            const float g = i4::dot(aq, as, im.codes[0].data() + e * i4::code_bytes(H, I), im.scales[0].data() + e * i4::scale_count(H, I), H, I, c);
            const float u = i4::dot(aq, as, im.codes[1].data() + e * i4::code_bytes(H, I), im.scales[1].data() + e * i4::scale_count(H, I), H, I, c);
            h[c] = g * u;
        }
        i4::quantise_row(h.data(), I, a, hq.data(), hs.data());
        for (unsigned c = 0; c < H; ++c) {
            const float want = i4::dot(hq.data(), hs.data(), im.codes[2].data() + e * i4::code_bytes(I, H), im.scales[2].data() + e * i4::scale_count(I, H), I, H, c);
            if (std::memcmp(&want, &got[std::size_t{pos} * H + c], sizeof(float)) != 0) ++differing;
        }
    }
    std::printf("%s plan %d: %u positions in %u tiles, %zu of %zu outputs differ from the CPU integer reference, row flag %u\n",
                std::string(i4::word(a)).c_str(), plan, positions, ntiles, differing, got.size(), flag);
    return differing != 0U || flag != 0U ? 1 : 0;
}

// ---- rot form
namespace r4 = strix::moe_core::grouped_iu4a4_csr;
struct RotView {
    const std::uint32_t* rows_of;
    const IU4GroupTile* tiles;
    unsigned ntiles;
    const float* x;
    const std::uint32_t* dest;   // destination row of a position
    float* maxima;               // per position (gate / up only passes)
    unsigned* failed;
    __host__ __device__ __forceinline__ const std::uint32_t* token_rows() const { return rows_of; }
    __device__ __forceinline__ unsigned tile_count() const { return ntiles; }
    __device__ __forceinline__ IU4GroupTile tile(unsigned t) const { return tiles[t]; }
    __device__ __forceinline__ float input(unsigned r, unsigned k) const { return x[std::size_t{r} * H + k]; }
    __device__ __forceinline__ void fail_row(unsigned) const { atomicOr(failed, 1U); }
    __device__ __forceinline__ void fail_plan() const { atomicOr(failed, 2U); }
    __device__ __forceinline__ float activation(float g, float u) const { return g * u; }
    __device__ __forceinline__ float round(float v) const { return v; }
    __device__ __forceinline__ std::uint32_t destination(unsigned pos) const { return dest[pos]; }
    __device__ __forceinline__ void slot_max(unsigned pos, float m) const { maxima[pos] = m; }
};
struct RotImages {
    std::vector<std::uint8_t> gate_codes, down_codes;
    std::vector<float> gate_steps, down_steps;
    r4::Image device{};
};
RotImages make_rot_images(unsigned experts, std::mt19937& rng, unsigned distinct) {
    RotImages im;
    std::normal_distribution<float> dist(0.0F, 0.02F);
    const std::size_t gcb = i4::code_bytes(H, 2U * I), gsc = i4::rot_step_count(H, 2U * I), dcb = i4::code_bytes(I, H), dsc = i4::rot_step_count(I, H);
    im.gate_codes.assign(experts * gcb, 0);
    im.gate_steps.assign(experts * gsc, 0.0F);
    im.down_codes.assign(experts * dcb, 0);
    im.down_steps.assign(experts * dsc, 0.0F);
    std::vector<float> w(std::size_t{2U} * I * H), d(std::size_t{H} * I);
    for (unsigned e = 0; e < experts; ++e) {
        if (e >= distinct) {
            std::memcpy(im.gate_codes.data() + e * gcb, im.gate_codes.data() + (e % distinct) * gcb, gcb);
            std::memcpy(im.gate_steps.data() + e * gsc, im.gate_steps.data() + (e % distinct) * gsc, gsc * 4U);
            std::memcpy(im.down_codes.data() + e * dcb, im.down_codes.data() + (e % distinct) * dcb, dcb);
            std::memcpy(im.down_steps.data() + e * dsc, im.down_steps.data() + (e % distinct) * dsc, dsc * 4U);
            continue;
        }
        for (auto& v : w) v = dist(rng);
        for (auto& v : d) v = dist(rng);
        r4::build_matrix([&](unsigned r, float* out) { std::memcpy(out, w.data() + std::size_t{r} * H, H * sizeof(float)); }, H, 2U * I, I,
                         r4::rot::WeightRule::mse_clip, im.gate_codes.data() + e * gcb, im.gate_steps.data() + e * gsc);
        r4::build_matrix([&](unsigned r, float* out) { std::memcpy(out, d.data() + std::size_t{r} * I, I * sizeof(float)); }, I, H, 0U,
                         r4::rot::WeightRule::mse_clip, im.down_codes.data() + e * dcb, im.down_steps.data() + e * dsc);
    }
    im.device = {upload(im.gate_codes), upload(im.gate_steps), upload(im.down_codes), upload(im.down_steps), nullptr, experts, H, I};
    return im;
}
// Full pass (down = true): outputs at scattered destination rows, token rows through a 1 / s prologue. Gate / up only
// (down = false): h rows at the destinations and the slot maxima.
int rot_oracle(bool down, std::mt19937& rng) {
    constexpr unsigned rows = 40U, experts = 5U, cap = r4::kTileRows;
    const Plan p = make_plan({cap + 37U, 1U, 0U, 17U, cap}, rows, cap, rng);
    const unsigned positions = static_cast<unsigned>(p.rows_of.size()), ntiles = static_cast<unsigned>(p.tiles.size());
    RotImages im = make_rot_images(experts, rng, experts);
    std::vector<float> x(std::size_t{rows} * H), inv(H);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    for (auto& v : x) v = dist(rng);
    for (unsigned k = 256U; k < 320U; ++k) x[3U * H + k] = 0.0F;
    x[7U * H + 1000U] = 80.0F;
    for (unsigned k = 0; k < H; ++k) inv[k] = 0.5F + static_cast<float>(k % 7U) * 0.25F;
    if (down) im.device.gate_inv_s = upload(inv);
    // Destination rows: a permutation of the positions with a hole after every row (stride of two rows), in 16-byte units.
    const unsigned width = down ? H : I;
    std::vector<std::uint32_t> perm(positions), dest(positions);
    for (unsigned i = 0; i < positions; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    for (unsigned i = 0; i < positions; ++i) dest[i] = perm[i] * 2U * (width / 4U);
    const unsigned tiles = ntiles + 3U;
    auto* ws = device<std::uint8_t>(r4::workspace(rows, positions, H, I).bytes);
    const std::size_t out_floats = std::size_t{positions} * 2U * width;
    auto* out = device<float>(out_floats);
    auto* maxima = device<float>(positions);
    auto* failed = device<unsigned>(1U);
    ok(hipMemset(out, 0xff, out_floats * sizeof(float)), "poison");
    ok(hipMemset(failed, 0, sizeof(unsigned)), "clear");
    const RotView view{upload(p.rows_of), upload(p.tiles), ntiles, upload(x), upload(dest), maxima, failed};
    const auto status = r4::hip::launch(view, im.device, rows, positions, tiles, down, {out, 4U}, ws, nullptr, [] {});
    if (status.status != hipSuccess) {
        std::fprintf(stderr, "FAIL rot %s: %s (%s)\n", down ? "full" : "gate/up", status.stage, hipGetErrorString(status.status));
        return 1;
    }
    ok(hipDeviceSynchronize(), "sync");
    std::vector<float> got(out_floats), got_max(positions);
    unsigned flag = 0;
    ok(hipMemcpy(got.data(), out, got.size() * sizeof(float), hipMemcpyDeviceToHost), "read");
    ok(hipMemcpy(got_max.data(), maxima, positions * sizeof(float), hipMemcpyDeviceToHost), "read maxima");
    ok(hipMemcpy(&flag, failed, sizeof(flag), hipMemcpyDeviceToHost), "read flag");
    // CPU reference: iu4a4_rot::quantise_row and the dot of the contract.
    std::vector<std::int8_t> tq(std::size_t{rows} * H), hq(I);
    std::vector<std::uint8_t> tu(std::size_t{rows} * (H / 32U)), hu(I / 32U);
    std::vector<float> tb(rows), y(H), h(I);
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned k = 0; k < H; ++k) y[k] = down ? x[std::size_t{r} * H + k] * inv[k] : x[std::size_t{r} * H + k];
        tb[r] = r4::rot::quantise_row(y.data(), H, tq.data() + std::size_t{r} * H, tu.data() + std::size_t{r} * (H / 32U));
    }
    const std::size_t gcb = i4::code_bytes(H, 2U * I), gsc = i4::rot_step_count(H, 2U * I), dcb = i4::code_bytes(I, H), dsc = i4::rot_step_count(I, H);
    std::size_t differing = 0, max_differing = 0;
    for (unsigned pos = 0; pos < positions; ++pos) {
        const unsigned e = p.expert_of[pos], r = p.rows_of[pos];
        float m = 0.0F;
        for (unsigned c = 0; c < I; ++c) {
            // Paired column order: rotated columns 32 (c / 16) + c % 16 (gate) and + 16 (up) hold output c.
            const unsigned gc = 32U * (c / 16U) + c % 16U;
            const float g = r4::dot(tq.data() + std::size_t{r} * H, tu.data() + std::size_t{r} * (H / 32U), tb[r], im.gate_codes.data() + e * gcb,
                                    im.gate_steps.data() + e * gsc, H, 2U * I, gc);
            const float u = r4::dot(tq.data() + std::size_t{r} * H, tu.data() + std::size_t{r} * (H / 32U), tb[r], im.gate_codes.data() + e * gcb,
                                    im.gate_steps.data() + e * gsc, H, 2U * I, gc + 16U);
            h[c] = g * u;
            m = std::max(m, std::fabs(h[c]));
        }
        const float* row = got.data() + std::size_t{dest[pos]} * 4U;
        if (!down) {
            for (unsigned c = 0; c < I; ++c)
                if (std::memcmp(&h[c], &row[c], sizeof(float)) != 0) ++differing;
            if (std::memcmp(&m, &got_max[pos], sizeof(float)) != 0) ++max_differing;
            continue;
        }
        const float base = r4::rot::quantise_row(h.data(), I, hq.data(), hu.data());
        for (unsigned c = 0; c < H; ++c) {
            const float want = r4::dot(hq.data(), hu.data(), base, im.down_codes.data() + e * dcb, im.down_steps.data() + e * dsc, I, H, c);
            if (std::memcmp(&want, &row[c], sizeof(float)) != 0) ++differing;
        }
    }
    // The holes between destination rows keep their poison.
    std::size_t touched = 0;
    for (unsigned i = 0; i < positions; ++i)
        for (unsigned c = 0; c < width; ++c) {
            std::uint32_t bits;
            std::memcpy(&bits, &got[(std::size_t{i} * 2U + 1U) * width + c], 4U);
            if (bits != 0xffffffffU) ++touched;
        }
    std::printf("rot %s: %u positions in %u tiles, %zu of %zu outputs differ from the CPU integer reference, %zu slot maxima differ, "
                "%zu values stored outside the destination rows, flag %u\n",
                down ? "full pass" : "gate/up only", positions, ntiles, differing, std::size_t{positions} * width, max_differing, touched, flag);
    return differing != 0U || max_differing != 0U || touched != 0U || flag != 0U ? 1 : 0;
}
void rot_timing(unsigned rows, unsigned experts, unsigned top_k, const Plan& p, const std::uint32_t* rows_of, const float* xd,
                unsigned* failed, std::mt19937& rng) {
    const unsigned positions = rows * top_k;
    std::vector<IU4GroupTile> tiles;
    std::vector<unsigned> counts(experts, 0U);
    for (const auto e : p.expert_of) ++counts[e];
    for (unsigned e = 0, first = 0; e < experts; first += counts[e], ++e)
        for (unsigned at = 0; at < counts[e]; at += r4::kTileRows) tiles.push_back({e, first + at, std::min(r4::kTileRows, counts[e] - at)});
    const unsigned ntiles = static_cast<unsigned>(tiles.size());
    std::vector<std::uint32_t> dest(positions);
    for (unsigned i = 0; i < positions; ++i) dest[i] = i * (H / 4U);
    const RotImages im = make_rot_images(experts, rng, 2U);
    auto* ws = device<std::uint8_t>(r4::workspace(rows, positions, H, I).bytes);
    auto* out = device<float>(std::size_t{positions} * H);
    const RotView view{rows_of, upload(tiles), ntiles, xd, upload(dest), nullptr, failed};
    double best = 1e30;
    for (unsigned it = 0; it < 12U; ++it) {
        ok(hipDeviceSynchronize(), "sync");
        const auto t0 = std::chrono::steady_clock::now();
        const auto status = r4::hip::launch(view, im.device, rows, positions, ntiles, true, {out, 4U}, ws, nullptr, [] {});
        ok(status.status, status.stage);
        ok(hipDeviceSynchronize(), "sync");
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (it >= 2U) best = std::min(best, s);
    }
    const double mac = 3.0 * static_cast<double>(positions) * H * I;
    std::printf("timing rot: rows %u positions %u tiles %u (%u-row tiles, %.1f rows per tile): pass %.3f ms, %.1f TOPS useful "
                "(%.2f G MAC/s), %.0f rows/s for this layer\n",
                rows, positions, ntiles, r4::kTileRows, static_cast<double>(positions) / ntiles, best * 1e3, 2.0 * mac / best * 1e-12,
                mac / best * 1e-9, rows / best);
}

int timing(unsigned rows) {
    constexpr unsigned experts = 256U, top_k = 8U;
    std::mt19937 rng(7U);
    const unsigned positions = rows * top_k;
    const int plan = i4::plan(positions, experts);
    const unsigned cap = i4::tile_rows(plan);
    // A skewed routing histogram (weights ~ 1 / (1 + e / 32)), then expert-ordered positions.
    std::vector<double> weight(experts);
    for (unsigned e = 0; e < experts; ++e) weight[e] = 1.0 / (1.0 + e / 32.0);
    std::discrete_distribution<unsigned> pick(weight.begin(), weight.end());
    std::vector<unsigned> counts(experts, 0U);
    for (unsigned i = 0; i < positions; ++i) ++counts[pick(rng)];
    const Plan p = make_plan(counts, rows, cap, rng);
    const unsigned ntiles = static_cast<unsigned>(p.tiles.size());
    std::vector<float> x(std::size_t{rows} * H);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    for (auto& v : x) v = dist(rng);
    const auto w = i4::workspace(rows, positions, ntiles, H, I);
    auto* ws = device<std::uint8_t>(w.bytes);
    auto* out = device<float>(std::size_t{positions} * H);
    auto* failed = device<unsigned>(1U);
    const auto* rows_of = upload(p.rows_of);
    const auto* tiles = upload(p.tiles);
    const auto* xd = upload(x);
    rot_timing(rows, experts, top_k, p, rows_of, xd, failed, rng);
    for (const auto a : {i4::Activation::h128, i4::Activation::plain}) {
        const Images im = make_images(experts, a, rng, 2U);
        const View view{rows_of, tiles, ntiles, xd, out, failed};
        double best = 1e30;
        for (unsigned it = 0; it < 12U; ++it) {
            ok(hipDeviceSynchronize(), "sync");
            const auto t0 = std::chrono::steady_clock::now();
            const auto status = a == i4::Activation::h128 ? run<true>(view, im, rows, positions, ntiles, plan, ws)
                                                         : run<false>(view, im, rows, positions, ntiles, plan, ws);
            ok(status.status, status.stage);
            ok(hipDeviceSynchronize(), "sync");
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (it >= 2U) best = std::min(best, s);
        }
        const double mac = 3.0 * static_cast<double>(positions) * H * I;  // gate, up and down of every routed pair
        std::printf("timing %s: rows %u positions %u tiles %u (plan %d, %u-row tiles): pass %.3f ms, %.1f TOPS useful (%.2f G MAC/s), "
                    "%.0f rows/s for this layer\n",
                    std::string(i4::word(a)).c_str(), rows, positions, ntiles, plan, cap, best * 1e3, 2.0 * mac / best * 1e-12,
                    mac / best * 1e-9, rows / best);
    }
    return 0;
}
// Streamed image (grouped_iu4a4_csr::enqueue_stream_gguf): a Q8_0 bank with all three smoothing folds, built on the device,
// against the host build of the resident image (the same dequantised rows, the folds in the host order, build_matrix),
// byte for byte; then the routed entry (moe_core/routed_iu4a4.hpp: device plan + rot body) on that image against the CPU
// integer reference of every (row, slot).
float q8_value(const std::vector<std::uint8_t>& bank, std::size_t row_bytes, std::size_t row, unsigned k) {
    const std::uint8_t* b = bank.data() + row * row_bytes + (k / 32U) * 34U;
    _Float16 d;
    std::memcpy(&d, b, 2U);
    return static_cast<float>(static_cast<std::int8_t>(b[2U + k % 32U])) * static_cast<float>(d);
}
std::vector<std::uint8_t> q8_bank(std::size_t rows, unsigned width, std::mt19937& rng) {
    std::vector<std::uint8_t> bank(rows * (width / 32U) * 34U);
    std::uniform_int_distribution<int> q(-127, 127);
    std::uniform_real_distribution<float> d(0.0002F, 0.0009F);
    for (std::size_t blk = 0; blk < rows * (width / 32U); ++blk) {
        const _Float16 h = static_cast<_Float16>(d(rng));
        std::memcpy(bank.data() + blk * 34U, &h, 2U);
        for (unsigned i = 0; i < 32U; ++i) bank[blk * 34U + 2U + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q(rng)));
    }
    return bank;
}
struct Product {
    __device__ float operator()(float g, float u) const { return g * u; }
};
int stream_oracle(std::mt19937& rng) {
    constexpr unsigned experts = 6U, top_k = 2U, rows = 300U;
    const std::size_t gate_row = (H / 32U) * 34U, down_row = (I / 32U) * 34U;
    const auto gate = q8_bank(std::size_t{experts} * I, H, rng), up = q8_bank(std::size_t{experts} * I, H, rng),
               down = q8_bank(std::size_t{experts} * H, I, rng);
    std::vector<float> gate_s(H), down_s(std::size_t{experts} * I), down_inv(down_s.size());
    for (unsigned k = 0; k < H; ++k) gate_s[k] = 0.75F + static_cast<float>(k % 5U) * 0.125F;
    for (std::size_t i = 0; i < down_s.size(); ++i) {
        down_s[i] = 0.5F + static_cast<float>(i % 9U) * 0.1875F;
        down_inv[i] = 1.0F / down_s[i];
    }
    // Host image (the resident build's order: gate / up fold, then the down fold).
    const std::size_t gcb = i4::code_bytes(H, 2U * I), gsc = i4::rot_step_count(H, 2U * I), dcb = i4::code_bytes(I, H), dsc = i4::rot_step_count(I, H);
    std::vector<std::uint8_t> gc(experts * gcb, 0), dc(experts * dcb, 0);
    std::vector<float> gs(experts * gsc), ds(experts * dsc);
    const auto rule = r4::rot::WeightRule::mse_clip;
    for (unsigned e = 0; e < experts; ++e) {
        r4::build_matrix([&](unsigned r, float* out) {
            const bool is_up = r >= I;
            const std::size_t row = std::size_t{e} * I + (is_up ? r - I : r);
            for (unsigned k = 0; k < H; ++k) {
                float v = q8_value(is_up ? up : gate, gate_row, row, k) * gate_s[k];
                if (is_up) v *= down_inv[std::size_t{e} * I + (r - I)];
                out[k] = v;
            }
        }, H, 2U * I, I, rule, gc.data() + e * gcb, gs.data() + e * gsc);
        r4::build_matrix([&](unsigned r, float* out) {
            for (unsigned k = 0; k < I; ++k) out[k] = q8_value(down, down_row, std::size_t{e} * H + r, k) * down_s[std::size_t{e} * I + k];
        }, I, H, 0U, rule, dc.data() + e * dcb, ds.data() + e * dsc);
    }
    // Device image.
    namespace h4 = r4::hip;
    const auto layout = r4::stream_layout(experts, H, I, true);
    auto* scratch = device<std::uint8_t>(layout.bytes);
    h4::StoredExperts w{};
    w.gate = {upload(gate), std::size_t{I} * gate_row, gate_row};
    w.up = {upload(up), std::size_t{I} * gate_row, gate_row};
    w.down = {upload(down), std::size_t{H} * down_row, down_row};
    w.gate_up_type = w.down_type = 8U;
    w.folds = {upload(gate_s), upload(down_inv), upload(down_s)};
    std::vector<float> table(gs);
    table.insert(table.end(), ds.begin(), ds.end());
    const float* steps = upload(table);  // the resident step table (stream_image order)
    ok(h4::enqueue_stream_gguf(w, experts, H, I, true, steps, scratch, nullptr), "stream codes");
    ok(hipDeviceSynchronize(), "sync");
    std::vector<std::uint8_t> got(layout.bytes);
    ok(hipMemcpy(got.data(), scratch, got.size(), hipMemcpyDeviceToHost), "read image");
    const bool same = std::memcmp(got.data() + layout.gate_up_codes, gc.data(), gc.size()) == 0 &&
                      std::memcmp(got.data() + layout.down_codes, dc.data(), dc.size()) == 0;
    std::printf("streamed codes (Q8_0, three folds, mse_clip steps): %s the host build\n", same ? "equal" : "DIFFER from");
    // The step table searched on the device (enqueue_stream_gguf_steps: the same decode and rotation, the lane form of
    // weight_step) against the host build's steps, bit for bit, under both rules (amax: the host table of that rule).
    std::size_t step_differing = 0;
    for (const auto r : {rule, r4::rot::WeightRule::amax}) {
        std::vector<float> want(table);
        if (r != rule) {
            std::vector<std::uint8_t> sink(std::max(gcb, dcb));
            for (unsigned e = 0; e < experts; ++e) {
                r4::build_matrix([&](unsigned rc, float* out) {
                    const bool is_up = rc >= I;
                    const std::size_t row = std::size_t{e} * I + (is_up ? rc - I : rc);
                    for (unsigned k = 0; k < H; ++k) {
                        float v = q8_value(is_up ? up : gate, gate_row, row, k) * gate_s[k];
                        if (is_up) v *= down_inv[std::size_t{e} * I + (rc - I)];
                        out[k] = v;
                    }
                }, H, 2U * I, I, r, sink.data(), want.data() + e * gsc);
                r4::build_matrix([&](unsigned rc, float* out) {
                    for (unsigned k = 0; k < I; ++k)
                        out[k] = q8_value(down, down_row, std::size_t{e} * H + rc, k) * down_s[std::size_t{e} * I + k];
                }, I, H, 0U, r, sink.data(), want.data() + experts * gsc + e * dsc);
            }
        }
        float* dsteps = device<float>(want.size());
        ok(h4::enqueue_stream_gguf_steps(w, experts, H, I, true, r, r, dsteps, nullptr), "stream steps");
        ok(hipDeviceSynchronize(), "sync");
        std::vector<float> got_steps(want.size());
        ok(hipMemcpy(got_steps.data(), dsteps, got_steps.size() * 4U, hipMemcpyDeviceToHost), "read steps");
        for (std::size_t i = 0; i < want.size(); ++i) step_differing += std::memcmp(&want[i], &got_steps[i], 4U) != 0 ? 1U : 0U;
    }
    std::printf("device step table (Q8_0, three folds, mse_clip and amax): %zu of %zu steps differ from the host build\n",
                step_differing, 2U * table.size());
    // Routed entry on the streamed image.
    namespace ri = strix::moe_core::routed_iu4a4;
    std::vector<std::uint32_t> ids(std::size_t{rows} * top_k);
    std::uniform_int_distribution<unsigned> pick(0U, experts - 1U);
    for (unsigned r = 0; r < rows; ++r) {
        ids[r * top_k] = r < 200U ? 1U : pick(rng);  // expert 1 takes more than one 128-row tile
        do ids[r * top_k + 1U] = pick(rng);
        while (ids[r * top_k + 1U] == ids[r * top_k]);
    }
    std::vector<float> x(std::size_t{rows} * H);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    for (auto& v : x) v = dist(rng);
    using S = ri::Sizes<experts, top_k>;
    const ri::Buffers b{reinterpret_cast<unsigned*>(device<std::uint8_t>(S::plan(rows))), device<std::uint8_t>(S::workspace(rows, H, I)),
                        device<float>(S::eo(rows, H) / 4U), device<unsigned>(1U)};
    ok(hipMemset(b.status, 0, 4U), "clear");
    const auto image = r4::stream_image(scratch, steps, experts, H, I, true);
    ok(ri::enqueue<experts, top_k>(upload(ids), rows, rows, ri::F32Rows{upload(x), H}, Product{}, image, b, nullptr), "routed");
    ok(hipDeviceSynchronize(), "sync");
    std::vector<float> eo(std::size_t{rows} * top_k * H);
    unsigned flag = 0;
    ok(hipMemcpy(eo.data(), b.eo, eo.size() * 4U, hipMemcpyDeviceToHost), "read eo");
    ok(hipMemcpy(&flag, b.status, 4U, hipMemcpyDeviceToHost), "read status");
    std::size_t differing = 0;
    std::vector<std::int8_t> tq(H), hq(I);
    std::vector<std::uint8_t> tu(H / 32U), hu(I / 32U);
    std::vector<float> hrow(I);
    for (unsigned r = 0; r < rows; ++r) {
        const float tb = r4::rot::quantise_row(x.data() + std::size_t{r} * H, H, tq.data(), tu.data());
        for (unsigned slot = 0; slot < top_k; ++slot) {
            const unsigned e = ids[r * top_k + slot];
            for (unsigned c = 0; c < I; ++c) {
                const unsigned col = 32U * (c / 16U) + c % 16U;
                const float g = r4::dot(tq.data(), tu.data(), tb, gc.data() + e * gcb, gs.data() + e * gsc, H, 2U * I, col);
                const float u = r4::dot(tq.data(), tu.data(), tb, gc.data() + e * gcb, gs.data() + e * gsc, H, 2U * I, col + 16U);
                hrow[c] = g * u;
            }
            const float base = r4::rot::quantise_row(hrow.data(), I, hq.data(), hu.data());
            for (unsigned c = 0; c < H; ++c) {
                const float want = r4::dot(hq.data(), hu.data(), base, dc.data() + e * dcb, ds.data() + e * dsc, I, H, c);
                if (std::memcmp(&want, &eo[(std::size_t{r} * top_k + slot) * H + c], 4U) != 0) ++differing;
            }
        }
    }
    std::printf("routed entry: %zu of %zu outputs differ from the CPU integer reference, status %u\n", differing, eo.size(), flag);
    // Owned pass (expert parallel): experts [2, 5) of the bank as a local image of three experts. Every held slot row is
    // the whole-bank pass's row bit for bit; every other slot row keeps its sentinel; no plan failure.
    const ri::Owned owned{2U, 5U};
    const r4::Image local{image.gate_up_codes + owned.first * gcb, image.gate_up_steps + owned.first * gsc,
                          image.down_codes + owned.first * dcb, image.down_steps + owned.first * dsc, nullptr, owned.count(), H, I};
    const std::vector<float> sentinel(eo.size(), -7.0F);
    ok(hipMemcpy(b.eo, sentinel.data(), sentinel.size() * 4U, hipMemcpyHostToDevice), "sentinel");
    ok(hipMemset(b.status, 0, 4U), "clear");
    ok(ri::enqueue_owned<experts, top_k>(upload(ids), rows, rows, owned, ri::F32Rows{upload(x), H}, Product{}, local, b, nullptr),
       "owned");
    ok(hipDeviceSynchronize(), "sync");
    std::vector<float> oeo(eo.size());
    unsigned oflag = 0;
    ok(hipMemcpy(oeo.data(), b.eo, oeo.size() * 4U, hipMemcpyDeviceToHost), "read owned eo");
    ok(hipMemcpy(&oflag, b.status, 4U, hipMemcpyDeviceToHost), "read owned status");
    std::size_t owned_differing = 0;
    for (std::size_t a = 0; a < ids.size(); ++a)
        for (unsigned c = 0; c < H; ++c) {
            const float want = owned.holds(ids[a]) ? eo[a * H + c] : -7.0F;
            if (std::memcmp(&want, &oeo[a * H + c], 4U) != 0) ++owned_differing;
        }
    // An id past the bank fails the owned plan (the pruned planner alone would leave it out).
    std::vector<std::uint32_t> bad(ids);
    bad[1] = experts;
    ok(hipMemset(b.status, 0, 4U), "clear");
    ok(ri::enqueue_owned<experts, top_k>(upload(bad), rows, rows, owned, ri::F32Rows{upload(x), H}, Product{}, local, b, nullptr),
       "owned past bank");
    ok(hipDeviceSynchronize(), "sync");
    unsigned bad_flag = 0;
    ok(hipMemcpy(&bad_flag, b.status, 4U, hipMemcpyDeviceToHost), "read past-bank status");
    std::printf("owned entry [2, 5): %zu of %zu outputs differ from the whole-bank pass / sentinel, status %u, past-bank status %u\n",
                owned_differing, oeo.size(), oflag, bad_flag);
    return !same || step_differing != 0U || differing != 0U || flag != 0U || owned_differing != 0U || oflag != 0U || (bad_flag & ri::kPlanFailed) == 0U ? 1
                                                                                                                                 : 0;
}
// Streamed codes at crafted steps (the filtered division of stream_codes_kernel, integer_math::a4_codes_f, against
// a4_code_f on the host, byte for byte). Steps put one rotated value of a block exactly on, or 1..2 ulp beside, a
// half-integer quotient k + 1/2, or are zero, subnormal, at / past the reciprocal range, infinite, NaN or negative;
// some Q8_0 scales of the bank are Inf or NaN, so values are infinite or NaN. Random steps almost never reach the
// filter's fallback; this case must (the unfiltered reciprocal form is wrong on some of its values).
int stream_crafted(std::mt19937& rng) {
    constexpr unsigned experts = 2U;
    const std::size_t gate_row = (H / 32U) * 34U, down_row = (I / 32U) * 34U;
    auto gate = q8_bank(std::size_t{experts} * I, H, rng), up = q8_bank(std::size_t{experts} * I, H, rng),
         down = q8_bank(std::size_t{experts} * H, I, rng);
    const _Float16 special[2] = {static_cast<_Float16>(INFINITY), static_cast<_Float16>(NAN)};
    for (std::size_t blk = 5; blk < gate.size() / 34U; blk += 997U) std::memcpy(gate.data() + blk * 34U, &special[blk % 2U], 2U);
    for (std::size_t blk = 3; blk < down.size() / 34U; blk += 1009U) std::memcpy(down.data() + blk * 34U, &special[blk % 2U], 2U);
    std::vector<float> gate_s(H), down_s(std::size_t{experts} * I), down_inv(down_s.size());
    for (unsigned k = 0; k < H; ++k) gate_s[k] = 0.75F + static_cast<float>(k % 5U) * 0.125F;
    for (std::size_t i = 0; i < down_s.size(); ++i) {
        down_s[i] = 0.5F + static_cast<float>(i % 9U) * 0.1875F;
        down_inv[i] = 1.0F / down_s[i];
    }
    const std::size_t gcb = i4::code_bytes(H, 2U * I), gsc = i4::rot_step_count(H, 2U * I), dcb = i4::code_bytes(I, H), dsc = i4::rot_step_count(I, H);
    std::vector<std::uint8_t> gc(experts * gcb, 0), dc(experts * dcb, 0);
    std::vector<float> gs(experts * gsc), ds(experts * dsc);
    const float kSpecial[] = {1e-40F, 0.0F, INFINITY, NAN, 0x1p-127F, 0x1p-126F, 0x1p127F, -0.25F};
    std::size_t unfiltered_wrong = 0, crafted = 0;
    // Rotated block (host fwht128, bitwise the device lane form), its crafted step, codes = a4_code_f at that step.
    const auto matrix = [&](const auto& row, unsigned in, unsigned n, unsigned pair_rows, std::uint8_t* codes, float* steps) {
        std::vector<float> w(in);
        float v[r4::rot::kBlock];
        for (unsigned c = 0; c < n; ++c) {
            row(pair_rows != 0U ? r4::rot::paired_column(c, pair_rows) : c, w.data());
            for (unsigned b = 0; b < in / r4::rot::kBlock; ++b) {
                for (unsigned i = 0; i < r4::rot::kBlock; ++i) v[i] = w[std::size_t{b} * r4::rot::kBlock + i];
                strix::core::a4_tiles::fwht128(v);
                float step = r4::rot::weight_step(v, r4::rot::WeightRule::amax);
                const unsigned pick = (c * 31U + b * 7U) % 16U;
                if (pick < 8U) {
                    step = kSpecial[pick];
                } else if (pick < 14U) {  // one value on (or beside) quotient k + 1/2, k = 0 .. 6
                    const float x = std::fabs(v[(c + b) % r4::rot::kBlock]);
                    if (x > 0.0F && std::isfinite(x)) {
                        step = x / (static_cast<float>((c + 3U * b) % 7U) + 0.5F);
                        for (int u = static_cast<int>(pick) - 11; u != 0; u += u > 0 ? -1 : 1)
                            step = std::nextafter(step, u > 0 ? INFINITY : 0.0F);
                        ++crafted;
                    }
                }
                steps[r4::step_index(b, c, n)] = step;
                for (unsigned i = 0; i < r4::rot::kBlock; ++i) {
                    const int code = strix::core::integer_math::a4_code_f(v[i], step);
                    r4::rot::put_code(codes, b * r4::rot::kBlock + i, c, n, code);
                    if (std::isfinite(v[i]) && strix::core::integer_math::a4_reciprocal_safe(step)) {
                        const float q = std::rint(v[i] * (1.0F / step));
                        unfiltered_wrong += (q < -7.0F ? -7 : (q > 7.0F ? 7 : static_cast<int>(q))) != code ? 1U : 0U;
                    }
                }
            }
        }
    };
    for (unsigned e = 0; e < experts; ++e) {
        matrix([&](unsigned r, float* out) {
            const bool is_up = r >= I;
            const std::size_t row = std::size_t{e} * I + (is_up ? r - I : r);
            for (unsigned k = 0; k < H; ++k) {
                float v = q8_value(is_up ? up : gate, gate_row, row, k) * gate_s[k];
                if (is_up) v *= down_inv[std::size_t{e} * I + (r - I)];
                out[k] = v;
            }
        }, H, 2U * I, I, gc.data() + e * gcb, gs.data() + e * gsc);
        matrix([&](unsigned r, float* out) {
            for (unsigned k = 0; k < I; ++k) out[k] = q8_value(down, down_row, std::size_t{e} * H + r, k) * down_s[std::size_t{e} * I + k];
        }, I, H, 0U, dc.data() + e * dcb, ds.data() + e * dsc);
    }
    namespace h4 = r4::hip;
    const auto layout = r4::stream_layout(experts, H, I, true);
    auto* scratch = device<std::uint8_t>(layout.bytes);
    h4::StoredExperts w{};
    w.gate = {upload(gate), std::size_t{I} * gate_row, gate_row};
    w.up = {upload(up), std::size_t{I} * gate_row, gate_row};
    w.down = {upload(down), std::size_t{H} * down_row, down_row};
    w.gate_up_type = w.down_type = 8U;
    w.folds = {upload(gate_s), upload(down_inv), upload(down_s)};
    std::vector<float> table(gs);
    table.insert(table.end(), ds.begin(), ds.end());
    ok(h4::enqueue_stream_gguf(w, experts, H, I, true, upload(table), scratch, nullptr), "crafted stream codes");
    ok(hipDeviceSynchronize(), "sync");
    std::vector<std::uint8_t> got(layout.bytes);
    ok(hipMemcpy(got.data(), scratch, got.size(), hipMemcpyDeviceToHost), "read crafted image");
    std::size_t differing = 0;
    for (std::size_t i = 0; i < gc.size(); ++i) differing += got[layout.gate_up_codes + i] != gc[i] ? 1U : 0U;
    for (std::size_t i = 0; i < dc.size(); ++i) differing += got[layout.down_codes + i] != dc[i] ? 1U : 0U;
    std::printf("streamed codes at crafted steps (%zu half-integer blocks, special steps and values): %zu of %zu bytes differ "
                "from a4_code_f; the unfiltered reciprocal form is wrong on %zu values\n",
                crafted, differing, gc.size() + dc.size(), unfiltered_wrong);
    return differing != 0U || unfiltered_wrong == 0U ? 1 : 0;
}
}  // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) return 77;
    const auto& caps = strix::hip::arch::detail::current_device_caps();
    if (!caps.rdna3_refusal.empty() ||
        !strix::lowprec::capabilities(strix::lowprec::device_for_gfx(caps.arch)).supports(strix::lowprec::MatrixClass::iu4))
        return 77;
    if (argc > 1 && std::string(argv[1]) == "--timing") return timing(argc > 2 ? static_cast<unsigned>(std::atoi(argv[2])) : 2048U);
    std::mt19937 rng(20261206U);
    int failures = 0;
    for (const auto a : {i4::Activation::h128, i4::Activation::plain})
        for (const int plan : {1, 2}) failures += oracle(a, plan, rng);
    for (unsigned b = 0; b < 20U; ++b)
        for (unsigned n = 0; n < 1024U; ++n)
            if (r4::step_index(b, n, 1024U) != strix::core::iu4a4_dense::step_index(b, n, 1024U)) {
                std::puts("FAIL: the host image step order differs from the staged order of the GEMM");
                return 1;
            }
    failures += rot_oracle(true, rng);
    failures += rot_oracle(false, rng);
    failures += stream_oracle(rng);
    failures += stream_crafted(rng);
    if (failures != 0) return 1;
    std::puts("grouped iu4 g64 device test: ok");
    return 0;
}
