// No-model bench of the packed-operand tile schedules (core::f16_tile_gemm::TileSchedule) on the grouped expert projection
// at Inkling 2 Mini shapes: 128 experts, 8192 tokens x top-8 = 65,536 routed rows with a skewed expert load; gate-up
// K = 2304, N = 2304 through IndirectRows<ActivatedTileBinding> (paired SwiGLU epilogue), down K = 1152, N = 2304 through
// TileBinding. Synthetic NVFP4 and MXFP8 weights. Every schedule's outputs are compared bitwise with the incumbent
// (TileSchedule<> on 128-row tiles); times are medians of interleaved repetitions (hipEvent, one launch each).
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "moe_core/grouped_microscaled.hpp"
#include "strix/lowprec/grouped_decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace {

namespace gm = strix::moe_core::grouped_microscaled;
namespace gemm = strix::core::f16_tile_gemm;
namespace packed = strix::weight::microscaled;

constexpr unsigned kTokens = 8192U, kTopK = 8U, kExperts = 128U, kHidden = 2304U, kInter = 1152U;
constexpr unsigned kRouted = kTokens * kTopK;

void check(hipError_t e, const char* what) {
    if (e == hipSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
}

__host__ __device__ inline std::uint32_t mix(std::uint64_t i, std::uint32_t seed) {
    auto x = static_cast<std::uint32_t>(i * 0x9E3779B1ULL) ^ seed ^ static_cast<std::uint32_t>(i >> 32U);
    x ^= x >> 16U; x *= 0x85EBCA6BU; x ^= x >> 13U; x *= 0xC2B2AE35U; x ^= x >> 16U;
    return x;
}

// kind 0: any byte (NVFP4 codes); 1: E4M3 without NaN (MXFP8 codes); 2: NVFP4 E4M3 block scale 0x28..0x3f;
// 3: E8M0 scale 124..128; 4: BF16 in [-1, 1] (u16 pairs written as bytes of the u16 image: index = u16 element).
__global__ void fill(std::uint8_t* p, std::size_t n, std::uint32_t seed, int kind) {
    for (std::size_t i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x; i < n; i += std::size_t{gridDim.x} * blockDim.x) {
        const std::uint32_t h = mix(i, seed);
        if (kind == 0) p[i] = static_cast<std::uint8_t>(h);
        else if (kind == 1) { auto c = static_cast<std::uint8_t>(h); if ((c & 0x7fU) == 0x7fU) c = static_cast<std::uint8_t>(c - 1U); p[i] = c; }
        else if (kind == 2) p[i] = static_cast<std::uint8_t>(0x28U + h % 24U);
        else if (kind == 3) p[i] = static_cast<std::uint8_t>(124U + h % 5U);
        else {
            const float f = static_cast<float>(static_cast<int>(h % 2001U) - 1000) * 1e-3F;
            const std::uint32_t bits = __float_as_uint(f);
            reinterpret_cast<std::uint16_t*>(p)[i] = static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
        }
    }
}

__global__ void diff(const std::uint32_t* a, const std::uint32_t* b, std::size_t n, unsigned long long* count) {
    unsigned local = 0U;
    for (std::size_t i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x; i < n; i += std::size_t{gridDim.x} * blockDim.x)
        local += a[i] != b[i] ? 1U : 0U;
    if (local) atomicAdd(count, static_cast<unsigned long long>(local));
}

__global__ void diff_down_image(const float* sums, const std::uint16_t* image, std::size_t n,
                                unsigned long long* count) {
    unsigned local = 0U;
    for (std::size_t i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x; i < n; i += std::size_t{gridDim.x} * blockDim.x)
        local += strix::weight::scalar_float::bf16_encode(sums[i]) != image[i] ? 1U : 0U;
    if (local) atomicAdd(count, static_cast<unsigned long long>(local));
}

template <class T> T* dalloc(std::size_t n) {
    void* p = nullptr;
    check(hipMalloc(&p, n * sizeof(T)), "hipMalloc");
    return static_cast<T*>(p);
}

void fill_dev(void* p, std::size_t n, std::uint32_t seed, int kind) {
    hipLaunchKernelGGL(fill, dim3(4096), dim3(256), 0, nullptr, static_cast<std::uint8_t*>(p), n, seed, kind);
    check(hipGetLastError(), "fill");
}

unsigned long long count_diff(const void* a, const void* b, std::size_t words, unsigned long long* scratch) {
    check(hipMemset(scratch, 0, sizeof(unsigned long long)), "memset");
    hipLaunchKernelGGL(diff, dim3(4096), dim3(256), 0, nullptr, static_cast<const std::uint32_t*>(a),
                       static_cast<const std::uint32_t*>(b), words, scratch);
    unsigned long long n = 0;
    check(hipMemcpy(&n, scratch, sizeof n, hipMemcpyDeviceToHost), "diff copy");
    return n;
}

// Skewed expert load: lognormal weights (sigma 0.8), every expert >= 1 row, sum = kRouted.
std::vector<unsigned> expert_rows() {
    std::vector<double> w(kExperts);
    std::uint64_t state = 0x1234567ULL;
    const auto uniform = [&] { state = state * 6364136223846793005ULL + 1442695040888963407ULL; return ((state >> 11U) + 0.5) / 9007199254740992.0; };
    for (auto& x : w) x = std::exp(0.8 * std::sqrt(-2.0 * std::log(uniform())) * std::cos(6.283185307179586 * uniform()));
    double sum = 0; for (double x : w) sum += x;
    std::vector<unsigned> n(kExperts);
    unsigned total = 0;
    for (unsigned e = 0; e < kExperts; ++e) total += n[e] = std::max(1U, static_cast<unsigned>(w[e] / sum * kRouted));
    for (unsigned e = 0; total != kRouted; e = (e + 1U) % kExperts) {
        if (total < kRouted) { ++n[e]; ++total; } else if (n[e] > 1U) { --n[e]; --total; }
    }
    return n;
}

struct Weights {
    std::uint8_t *gu_codes, *gu_scales, *dn_codes, *dn_scales;
    std::size_t gu_code_row, gu_scale_row, dn_code_row, dn_scale_row;
};

struct Plan {
    unsigned rows_per_tile;
    std::vector<gm::TileRows> gu, pair, down;
    gm::TileRows *d_gu, *d_pair, *d_down;
    unsigned count;
};

template <packed::MatrixFormat F>
Plan make_plan(unsigned per_tile, const std::vector<unsigned>& n, const Weights& w, const std::uint16_t* tokens,
               std::uint16_t* act, float* out) {
    constexpr bool nvfp4 = F == packed::MatrixFormat::nvfp4;
    const float outer = nvfp4 ? 0.0625F : 1.0F;
    Plan p{per_tile, {}, {}, {}, nullptr, nullptr, nullptr, 0U};
    unsigned row0 = 0;
    for (unsigned e = 0; e < kExperts; ++e) {
        const packed::PackedMatrix gu{w.gu_codes + e * kHidden * w.gu_code_row, w.gu_scales + e * kHidden * w.gu_scale_row,
                                      2U * kInter, kHidden, outer, packed::RowOrder::interleaved_halves};
        const packed::PackedMatrix dn{w.dn_codes + e * kHidden * w.dn_code_row, w.dn_scales + e * kHidden * w.dn_scale_row,
                                      kHidden, kInter, outer, packed::RowOrder::contiguous};
        for (unsigned t = 0; t * per_tile < n[e]; ++t) {
            const unsigned r = row0 + t * per_tile, rows = std::min(per_tile, n[e] - t * per_tile);
            p.gu.push_back({gu, tokens + std::size_t{r} * kHidden, out, kHidden, 2U * kInter, rows});  // output unused (paired)
            p.pair.push_back({dn, act + std::size_t{r} * kInter, nullptr, kInter, 0U, rows});
            p.down.push_back({dn, act + std::size_t{r} * kInter, out + std::size_t{r} * kHidden, kInter, kHidden, rows});
            if (!gm::fits_rows<F>(p.gu.back(), kHidden, 2U * kInter, 32U, per_tile) || !gm::fits_rows<F>(p.down.back(), kInter, kHidden, 32U, per_tile)) {
                std::fprintf(stderr, "tile refused\n");
                std::exit(1);
            }
        }
        row0 += n[e];
    }
    p.count = static_cast<unsigned>(p.gu.size());
    for (auto [host, dev] : {std::pair{&p.gu, &p.d_gu}, std::pair{&p.pair, &p.d_pair}, std::pair{&p.down, &p.d_down}}) {
        *dev = dalloc<gm::TileRows>(host->size());
        check(hipMemcpy(*dev, host->data(), host->size() * sizeof(gm::TileRows), hipMemcpyHostToDevice), "plan copy");
    }
    return p;
}

struct Buffers {
    const std::uint16_t* tokens;
    const std::uint32_t* gather;
    std::uint16_t* act_ref;  // pair-row base of every plan (rebase_from); down input
};

struct RegisterDecode {};

template <class Binding, bool Paired>
void register_resources(const char* format, const char* projection) {
    namespace rw = gm::register_wmma;
    const auto kernel = rw::kernel<Binding, Paired, true>;
    hipFuncAttributes attributes{};
    check(hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(kernel)), "register WMMA attributes");
    int blocks = 0;
    check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, rw::kThreads, 0), "register WMMA occupancy");
    std::printf("%s register WMMA %s M16/M32/M64 vgpr=%d lds=%zu local=%zu blocks_per_multiprocessor=%d\n",
                format, projection, attributes.numRegs, attributes.sharedSizeBytes, attributes.localSizeBytes, blocks);
}

template <packed::MatrixFormat F, class Sched>
hipError_t gate_up(const Plan& p, const Buffers& b, std::uint16_t* act_out, hipStream_t s) {
    gm::IndirectArgs a{};
    a.tiles = p.d_gu; a.count = p.count; a.inputs = kHidden; a.outputs = 2U * kInter; a.max_tile_rows = p.rows_per_tile;
    a.rebase_from = b.act_ref; a.rebase_to = act_out; a.pair_rows = p.d_pair; a.gate_cap = 10.0F; a.up_cap = 10.0F;
    a.gather_rows = b.gather; a.gather_from = b.tokens;
    if constexpr (std::is_same_v<Sched, RegisterDecode>) {
        a.schedule = gm::Schedule::register_decode;
        return gm::launch_activated_indirect<F>(a, s);
    } else if constexpr (std::is_void_v<Sched>) {
        return gm::launch_activated_indirect<F>(a, s);  // the production selection
    } else {
        const unsigned slices = gm::tile_row_slices(p.rows_per_tile, p.rows_per_tile, Sched::kRows);
        return gemm::gemm_packed_bf16<gm::IndirectRows<gm::ActivatedTileBinding<F, strix::moe_core::expert_activation::Form::softcapped_swiglu>>, Sched>(a, a.inputs, a.outputs, a.count, s,
                                                                                            slices);
    }
}

// The down tiles write `out_ref`-relative rows; `shift` (elements) moves them to the variant's buffer.
template <packed::MatrixFormat F, class Sched>
hipError_t down(const Plan& p, const gm::TileRows* tiles, const Buffers& b, hipStream_t s) {
    gm::Args a{};
    a.tiles = tiles; a.count = p.count; a.inputs = kInter; a.outputs = kHidden; a.max_tile_rows = p.rows_per_tile;
    a.rebase_from = b.act_ref; a.rebase_to = b.act_ref;
    if constexpr (std::is_same_v<Sched, RegisterDecode>) {
        a.schedule = gm::Schedule::register_decode;
        return gm::launch<F>(a, s);
    } else if constexpr (std::is_void_v<Sched>) {
        return gm::launch<F>(a, s);  // the production selection
    } else {
        const unsigned slices = gm::tile_row_slices(p.rows_per_tile, p.rows_per_tile, Sched::kRows);
        return gemm::gemm_packed_bf16<gm::TileBinding<F>, Sched>(a, a.inputs, a.outputs, a.count, s, slices);
    }
}

struct Variant {
    const char* name;
    unsigned plan;  // 128 or 256 rows per descriptor tile
    hipError_t (*gu)(const Plan&, const Buffers&, std::uint16_t*, hipStream_t);
    hipError_t (*dn)(const Plan&, const gm::TileRows*, const Buffers&, hipStream_t);
};

template <packed::MatrixFormat F, class Sched> Variant variant(const char* name, unsigned plan) {
    return {name, plan, gate_up<F, Sched>, down<F, Sched>};
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2U];
}

template <packed::MatrixFormat F>
bool run(const std::vector<unsigned>& n, int reps, const std::string& only, bool register_decode) {
    constexpr bool nvfp4 = F == packed::MatrixFormat::nvfp4;
    const char* format = nvfp4 ? "nvfp4" : "mxfp8";
    Weights w{};
    w.gu_code_row = nvfp4 ? kHidden / 2U : kHidden; w.gu_scale_row = kHidden / (nvfp4 ? 16U : 32U);
    w.dn_code_row = nvfp4 ? kInter / 2U : kInter; w.dn_scale_row = kInter / (nvfp4 ? 16U : 32U);
    const std::size_t gu_codes = std::size_t{kExperts} * 2U * kInter * w.gu_code_row, gu_scales = std::size_t{kExperts} * 2U * kInter * w.gu_scale_row;
    const std::size_t dn_codes = std::size_t{kExperts} * kHidden * w.dn_code_row, dn_scales = std::size_t{kExperts} * kHidden * w.dn_scale_row;
    w.gu_codes = dalloc<std::uint8_t>(gu_codes); w.gu_scales = dalloc<std::uint8_t>(gu_scales);
    w.dn_codes = dalloc<std::uint8_t>(dn_codes); w.dn_scales = dalloc<std::uint8_t>(dn_scales);
    fill_dev(w.gu_codes, gu_codes, 11U, nvfp4 ? 0 : 1); fill_dev(w.dn_codes, dn_codes, 12U, nvfp4 ? 0 : 1);
    fill_dev(w.gu_scales, gu_scales, 13U, nvfp4 ? 2 : 3); fill_dev(w.dn_scales, dn_scales, 14U, nvfp4 ? 2 : 3);

    const auto routed = std::accumulate(n.begin(), n.end(), 0U);
    const auto token_rows = std::min(routed, kTokens);
    auto* tokens = dalloc<std::uint16_t>(std::size_t{token_rows} * kHidden);
    fill_dev(tokens, std::size_t{token_rows} * kHidden, 21U, 4);
    std::vector<std::uint32_t> gather(routed);
    for (unsigned i = 0; i < routed; ++i) gather[i] = mix(i, 77U) % token_rows;
    auto* d_gather = dalloc<std::uint32_t>(routed);
    check(hipMemcpy(d_gather, gather.data(), routed * sizeof(gather[0]), hipMemcpyHostToDevice), "gather");
    const std::size_t act_n = std::size_t{routed} * kInter, out_n = std::size_t{routed} * kHidden;
    auto* act_ref = dalloc<std::uint16_t>(act_n);
    auto* act_test = dalloc<std::uint16_t>(act_n);
    auto* out_ref = dalloc<float>(out_n);
    auto* out_test = dalloc<float>(out_n);
    fill_dev(act_ref, act_n, 31U, 4);  // down input until the reference gate-up overwrites it
    auto* scratch = dalloc<unsigned long long>(1);
    const Buffers b{tokens, d_gather, act_ref};

    Plan plans[2] = {make_plan<F>(128U, n, w, tokens, act_ref, out_ref), make_plan<F>(256U, n, w, tokens, act_ref, out_ref)};
    // Down tiles writing out_test: same rows, shifted output base.
    gm::TileRows* test_down[2];
    for (int i = 0; i < 2; ++i) {
        auto tiles = plans[i].down;
        for (auto& t : tiles) t.output = out_test + (t.output - out_ref);
        test_down[i] = dalloc<gm::TileRows>(tiles.size());
        check(hipMemcpy(test_down[i], tiles.data(), tiles.size() * sizeof(gm::TileRows), hipMemcpyHostToDevice), "tiles");
    }
    std::printf("%s tiles: plan128 %u, plan256 %u\n", format, plans[0].count, plans[1].count);

    using S0 = gemm::TileSchedule<2, 4, 32>;
    std::vector<Variant> all{
        variant<F, S0>("S0 incumbent r128 k32", 128U),
        variant<F, S0>("S0 on plan256 (2 slices)", 256U),
        variant<F, gm::TallSchedule>("S3 tall r256 w16 k64", 256U),
        variant<F, void>("P  production launch", 256U),
    };
    if (register_decode) all.push_back(variant<F, RegisterDecode>("RW register M16/M32", 256U));
    hipStream_t s;
    check(hipStreamCreate(&s), "stream");
    // Reference outputs (incumbent on plan128).
    check(all[0].gu(plans[0], b, act_ref, s), "ref gate_up");
    check(all[0].dn(plans[0], plans[0].d_down, b, s), "ref down");
    check(hipStreamSynchronize(s), "ref sync");

    bool ok = true;
    std::vector<std::vector<double>> tg(all.size()), td(all.size());
    hipEvent_t e0, e1;
    check(hipEventCreate(&e0), "event"); check(hipEventCreate(&e1), "event");
    const auto timed = [&](auto&& launch) {
        check(hipEventRecord(e0, s), "rec");
        check(launch(), "launch");
        check(hipEventRecord(e1, s), "rec");
        check(hipEventSynchronize(e1), "sync");
        float ms = 0; check(hipEventElapsedTime(&ms, e0, e1), "elapsed");
        return static_cast<double>(ms);
    };
    std::vector<bool> selected(all.size());
    for (std::size_t v = 0; v < all.size(); ++v)
        selected[v] = only.empty() || v == 0 || only.find(std::string(all[v].name).substr(0, 3)) != std::string::npos;
    // Bitwise check (outputs poisoned first), one untimed warm launch.
    for (std::size_t v = 0; v < all.size(); ++v) {
        if (!selected[v]) continue;
        const Plan& p = plans[all[v].plan == 128U ? 0 : 1];
        check(hipMemsetAsync(act_test, 0xff, act_n * 2U, s), "poison");
        check(hipMemsetAsync(out_test, 0xff, out_n * 4U, s), "poison");
        check(all[v].gu(p, b, act_test, s), "gate_up");
        check(all[v].dn(p, test_down[all[v].plan == 128U ? 0 : 1], b, s), "down");
        check(hipStreamSynchronize(s), "sync");
        const auto dg = count_diff(act_ref, act_test, act_n / 2U, scratch);
        const auto dd = count_diff(out_ref, out_test, out_n, scratch);
        std::printf("%s %-26s bitwise gate_up %s (%llu words differ) down %s (%llu differ)\n", format, all[v].name,
                    dg ? "DIFF" : "EQUAL", dg, dd ? "DIFF" : "EQUAL", dd);
        ok = ok && dg == 0 && dd == 0;
    }
    if (register_decode) {
        using GateUp = gm::IndirectRows<gm::ActivatedTileBinding<F, strix::moe_core::expert_activation::Form::softcapped_swiglu>>;
        register_resources<GateUp, true>(format, "gate_up");
        register_resources<gm::TileBinding<F>, false>(format, "down_fp32");
        register_resources<gm::ImageTileBinding<F>, false>(format, "down_bf16_image");
        auto* image = dalloc<std::uint16_t>(out_n);
        auto* nan_seen = dalloc<unsigned>(1U);
        check(hipMemsetAsync(image, 0xff, out_n * sizeof(*image), s), "image poison");
        check(hipMemsetAsync(nan_seen, 0, sizeof(*nan_seen), s), "NaN flag clear");
        check(hipMemsetAsync(scratch, 0, sizeof(*scratch), s), "image diff clear");
        const auto& p = plans[1];
        gm::DownImageArgs args{};
        args.tiles = p.d_down;
        args.count = p.count;
        args.inputs = kInter;
        args.outputs = kHidden;
        args.max_tile_rows = p.rows_per_tile;
        args.schedule = gm::Schedule::register_decode;
        args.image_from = out_ref;
        args.image = image;
        args.nan_seen = nan_seen;
        check(gm::launch_image<F>(args, s), "register down image");
        hipLaunchKernelGGL(diff_down_image, dim3(4096), dim3(256), 0, s, out_ref, image, out_n, scratch);
        check(hipGetLastError(), "down image diff");
        check(hipStreamSynchronize(s), "down image sync");
        unsigned long long image_diff = 0;
        unsigned saw_nan = 0U;
        check(hipMemcpy(&image_diff, scratch, sizeof image_diff, hipMemcpyDeviceToHost), "image diff copy");
        check(hipMemcpy(&saw_nan, nan_seen, sizeof saw_nan, hipMemcpyDeviceToHost), "NaN flag copy");
        std::printf("%s register down_bf16_image %s (%llu elements differ, nan_seen=%u)\n",
                    format, image_diff == 0 && saw_nan == 0U ? "EQUAL" : "DIFF", image_diff, saw_nan);
        ok = ok && image_diff == 0 && saw_nan == 0U;
        check(hipFree(nan_seen), "free NaN flag");
        check(hipFree(image), "free down image");
    }
    for (int r = 0; r < reps; ++r)
        for (std::size_t v = 0; v < all.size(); ++v) {
            if (!selected[v]) continue;
            const int pi = all[v].plan == 128U ? 0 : 1;
            tg[v].push_back(timed([&] { return all[v].gu(plans[pi], b, act_test, s); }));
            td[v].push_back(timed([&] { return all[v].dn(plans[pi], test_down[pi], b, s); }));
        }
    const double g0 = median(tg[0]), d0 = median(td[0]);
    for (std::size_t v = 0; v < all.size(); ++v) {
        if (!selected[v]) continue;
        const double g = median(tg[v]), d = median(td[v]);
        std::printf("%s %-26s gate_up %7.3f ms (%+5.1f %%, min %7.3f)  down %7.3f ms (%+5.1f %%, min %7.3f)\n", format,
                    all[v].name, g, 100.0 * (g / g0 - 1.0), *std::min_element(tg[v].begin(), tg[v].end()), d,
                    100.0 * (d / d0 - 1.0), *std::min_element(td[v].begin(), td[v].end()));
    }
    check(hipStreamDestroy(s), "stream");
    for (void* p : {static_cast<void*>(w.gu_codes), static_cast<void*>(w.gu_scales), static_cast<void*>(w.dn_codes),
                    static_cast<void*>(w.dn_scales), static_cast<void*>(tokens), static_cast<void*>(d_gather),
                    static_cast<void*>(act_ref), static_cast<void*>(act_test), static_cast<void*>(out_ref),
                    static_cast<void*>(out_test), static_cast<void*>(scratch)})
        check(hipFree(p), "free");
    for (int i = 0; i < 2; ++i) {
        check(hipFree(plans[i].d_gu), "free"); check(hipFree(plans[i].d_pair), "free");
        check(hipFree(plans[i].d_down), "free"); check(hipFree(test_down[i]), "free");
    }
    return ok;
}


// Independent oracle of the packed K16 order (does not use the tile core): every input row has one nonzero BF16 value
// per K16 unit, a power of two, so each product is exact and each WMMA step stores round(acc + product) whatever the
// order inside the step. The stored bits are then the host's sequential FP32 sum over the K16 units in ascending order;
// magnitudes span 2^-14..2^9, so a schedule that reorders K16 steps (for example the two steps of a 32-wide pair)
// changes most outputs. MXFP8 weights are decoded by the format's own host row decoder. Arms: the production selection,
// the staged incumbent over its row slices (129 rows: 2 slices of 128) and the tall K64 schedule. K = 96 also checks
// that the direct entry point refuses the K64 schedule and that the production selection falls back to 2 staged slices.
bool k16_order_oracle(bool register_decode) {
    constexpr auto F = packed::MatrixFormat::mxfp8;
    constexpr unsigned kRows = 129U, kOut = 128U;
    bool ok = true;
    for (const unsigned K : {128U, 96U}) {
        const unsigned units = K / 16U;
        std::vector<std::uint8_t> codes(std::size_t{kOut} * K), scales(std::size_t{kOut} * (K / 32U));
        for (std::size_t i = 0; i < codes.size(); ++i) {
            auto c = static_cast<std::uint8_t>(mix(i, 5U) & 0xffU);
            if ((c & 0x7fU) == 0x7fU || (c & 0x7fU) == 0U) c = static_cast<std::uint8_t>((c & 0x80U) | 0x38U);  // no NaN or 0
            codes[i] = c;
        }
        for (std::size_t i = 0; i < scales.size(); ++i) scales[i] = static_cast<std::uint8_t>(124U + mix(i, 6U) % 7U);
        std::vector<float> weights(std::size_t{kOut} * K);
        for (unsigned n = 0; n < kOut; ++n)
            packed::decode_mxfp8_row(std::span<const std::uint8_t>(codes).subspan(std::size_t{n} * K, K),
                                     std::span<const std::uint8_t>(scales).subspan(std::size_t{n} * (K / 32U), K / 32U),
                                     std::span<float>(weights).subspan(std::size_t{n} * K, K));
        std::vector<std::uint16_t> input(std::size_t{kRows} * K, 0U);
        std::vector<float> expected(std::size_t{kRows} * kOut);
        for (unsigned r = 0; r < kRows; ++r) {
            std::vector<unsigned> column(units);
            std::vector<float> value(units);
            for (unsigned u = 0; u < units; ++u) {
                const std::uint64_t i = std::uint64_t{r} * units + u;
                const int e = static_cast<int>(mix(i, 8U) % 24U) - 14;
                const bool negative = (mix(i, 9U) & 1U) != 0U;
                column[u] = 16U * u + mix(i, 7U) % 16U;
                value[u] = negative ? -std::ldexp(1.0F, e) : std::ldexp(1.0F, e);
                input[std::size_t{r} * K + column[u]] =
                    static_cast<std::uint16_t>((negative ? 0x8000U : 0U) | (static_cast<unsigned>(127 + e) << 7U));
            }
            for (unsigned n = 0; n < kOut; ++n) {
                float acc = 0.0F;
                for (unsigned u = 0; u < units; ++u) acc += weights[std::size_t{n} * K + column[u]] * value[u];
                expected[std::size_t{r} * kOut + n] = acc;
            }
        }
        auto* d_codes = dalloc<std::uint8_t>(codes.size());
        auto* d_scales = dalloc<std::uint8_t>(scales.size());
        auto* d_input = dalloc<std::uint16_t>(input.size());
        auto* d_out = dalloc<float>(expected.size());
        auto* d_tile = dalloc<gm::TileRows>(1U);
        check(hipMemcpy(d_codes, codes.data(), codes.size(), hipMemcpyHostToDevice), "oracle codes");
        check(hipMemcpy(d_scales, scales.data(), scales.size(), hipMemcpyHostToDevice), "oracle scales");
        check(hipMemcpy(d_input, input.data(), input.size() * 2U, hipMemcpyHostToDevice), "oracle input");
        const gm::TileRows tile{{d_codes, d_scales, kOut, K, 1.0F, packed::RowOrder::contiguous}, d_input, d_out, K, kOut,
                                kRows};
        check(hipMemcpy(d_tile, &tile, sizeof(tile), hipMemcpyHostToDevice), "oracle tile");
        gm::Args a{};
        a.tiles = d_tile; a.count = 1U; a.inputs = K; a.outputs = kOut; a.max_tile_rows = kRows;
        a.rebase_from = d_input; a.rebase_to = d_input;
        if (!gm::fits_tile<F>(tile, K, kOut) || !gm::fits(a)) {
            std::printf("oracle K=%u: tile refused\n", K);
            ok = false;
        }
        const unsigned staged_slices = gm::tile_row_slices(kRows, gm::kRowsPerTile, gemm::kBM);
        if (staged_slices != 2U) ok = false;
        const bool tall = K % gm::TallSchedule::kStageK == 0U;
        const hipError_t refused =
            gemm::gemm_packed_bf16<gm::TileBinding<F>, gm::TallSchedule>(a, K, kOut, 1U, nullptr, 1U);
        if (!tall && refused != hipErrorInvalidValue) {
            std::printf("oracle K=%u: K64 schedule not refused\n", K);
            ok = false;
        }
        check(hipDeviceSynchronize(), "oracle refusal");
        const auto compare = [&](const char* arm, hipError_t launched) {
            check(launched, arm);
            check(hipDeviceSynchronize(), arm);
            std::vector<float> got(expected.size());
            check(hipMemcpy(got.data(), d_out, got.size() * sizeof(float), hipMemcpyDeviceToHost), "oracle out");
            std::size_t diff = 0;
            for (std::size_t i = 0; i < got.size(); ++i) diff += std::memcmp(&got[i], &expected[i], sizeof(float)) != 0;
            std::printf("oracle mxfp8 K=%u rows=%u %-10s %s (%zu of %zu differ)\n", K, kRows, arm,
                        diff == 0U ? "BITWISE EQUAL" : "MISMATCH", diff, got.size());
            ok = ok && diff == 0U;
            check(hipMemset(d_out, 0xff, got.size() * sizeof(float)), "oracle reset");
        };
        check(hipMemset(d_out, 0xff, expected.size() * sizeof(float)), "oracle reset");
        compare("production", gm::launch<F>(a, nullptr));
        compare("staged", gemm::gemm_packed_bf16<gm::TileBinding<F>>(a, K, kOut, 1U, nullptr, staged_slices));
        if (tall) compare("tall", gemm::gemm_packed_bf16<gm::TileBinding<F>, gm::TallSchedule>(a, K, kOut, 1U, nullptr, 1U));
        if (register_decode) {
            a.schedule = gm::Schedule::register_decode;
            if (tall) compare("register", gm::launch<F>(a, nullptr));
            else ok = gm::launch<F>(a, nullptr) == hipErrorInvalidValue && ok;
        }
        for (void* p : {static_cast<void*>(d_codes), static_cast<void*>(d_scales), static_cast<void*>(d_input),
                        static_cast<void*>(d_out), static_cast<void*>(d_tile)})
            check(hipFree(p), "free");
    }
    return ok;
}

}  // namespace

// Usage: strix-hip-grouped-tile-schedules [reps=7] [nvfp4|mxfp8|both] [variant prefixes] [--decode]
int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::max(1, std::atoi(argv[1])) : 7;
    const std::string formats = argc > 2 ? argv[2] : "both";
    const std::string only = argc > 3 ? argv[3] : "";
    const bool decode = argc > 4 && std::string_view(argv[4]) == "--decode";
    const auto& device = strix::hip::arch::detail::current_device_caps();
    const bool register_decode = strix::lowprec::hip_register_decode_capability(device.arch).register_wmma;
    if (decode && !register_decode) {
        std::fprintf(stderr, "--decode requires gfx1151\n");
        return 1;
    }
    auto n = decode ? std::vector<unsigned>(kExperts) : expert_rows();
    if (decode) {
        // Exercise both M16/M32 sides, an M16 tail after M32, and two full M32 panels.
        constexpr unsigned counts[]{1U, 2U, 16U, 17U, 32U, 33U, 64U};
        std::ranges::copy(counts, n.begin());
        const auto remaining = 64U * kTopK - std::accumulate(n.begin(), n.end(), 0U);
        for (unsigned i = 0; i < remaining; ++i) ++n[std::size(counts) + i % (kExperts - std::size(counts))];
    }
    const auto [lo, hi] = std::ranges::minmax_element(n);
    const auto routed = std::accumulate(n.begin(), n.end(), 0U);
    std::printf("experts %u routed rows %u (per expert min %u max %u mean %u)\n",
                kExperts, routed, *lo, *hi, routed / kExperts);
    bool ok = k16_order_oracle(register_decode);
    if (formats != "mxfp8") ok = run<packed::MatrixFormat::nvfp4>(n, reps, only, decode) && ok;
    if (formats != "nvfp4") ok = run<packed::MatrixFormat::mxfp8>(n, reps, only, decode) && ok;
    std::printf("%s\n", ok ? "ALL BITWISE EQUAL" : "BITWISE MISMATCH");
    return ok ? 0 : 1;
}
