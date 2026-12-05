#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "moe_core/grouped_dispatch.hpp"
#include "moe_core/route_wave_kernel.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <vector>

namespace {

namespace moe = strix::moe;
namespace grouped = strix::moe_core::grouped_dispatch;
namespace csr = strix::moe_core::device_grouped;
namespace gm = strix::moe_core::grouped_microscaled;
namespace packed = strix::weight::microscaled;

struct Caps {
    static constexpr float gate = 4.0F, up = 25.0F;
};

template<packed::MatrixFormat Format>
struct Config {
    static constexpr unsigned layers = 1U, experts = 128U, top_k = 8U;
    // hidden 256: the down program's outputs take pretile_m128's N256 panel (outputs % 256 == 0), gate/up N128.
    static constexpr unsigned hidden = 256U, intermediate = 64U, max_rows = 513U;
    using Activation = grouped::SoftcappedSwigluBf16<Caps>;
    using Combine = grouped::Bf16Combine;
    static constexpr packed::MatrixFormat format(unsigned) { return Format; }
};

using Shape = Config<packed::MatrixFormat::nvfp4>;
using Backend = grouped::HipBackend;
constexpr unsigned kAssignments = Shape::max_rows * Shape::top_k;
constexpr unsigned kTiles = csr::tile_bound(Shape::max_rows, Shape::top_k, Shape::experts,
                                             gm::pretile_descriptor_rows(gm::Schedule::pretile_m32));
constexpr auto kWorkspace = grouped::workspace_requirement<Shape>(Shape::max_rows);

struct Route {
    static constexpr moe::RoutePolicy value{
        moe::RouteScore::sigmoid, true, moe::RouteKey::float_serial, moe::RouteOrder::selection,
        Shape::experts, Shape::top_k, 1U, 1U, true, true, 1e-20F, 1.0F};
};

struct Math {
    __host__ __device__ static float exp(float x) { return ::expf(x); }
};

void check(hipError_t status, const char* operation) {
    if (status == hipSuccess) return;
    std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(status));
    std::exit(2);
}

void require(bool ok, const char* what, unsigned width, unsigned row) {
    if (ok) return;
    std::fprintf(stderr, "%s: width=%u row=%u\n", what, width, row);
    std::exit(1);
}

template<class T>
struct Device : strix::device::native::Buffer<T> {
    using strix::device::native::Buffer<T>::Buffer;

    void upload(std::span<const T> input) const {
        check(hipMemcpy(this->data(), input.data(), input.size_bytes(), hipMemcpyHostToDevice), "upload fixture buffer");
    }
    [[nodiscard]] std::vector<T> download(std::size_t count) const {
        std::vector<T> output(count);
        check(hipMemcpy(output.data(), this->data(), count * sizeof(T), hipMemcpyDeviceToHost), "download fixture buffer");
        return output;
    }
    void poison() const { check(hipMemset(this->data(), 0xff, this->span().size_bytes()), "poison fixture buffer"); }
};

template<packed::MatrixFormat Format>
struct MatrixBank {
    static constexpr bool nvfp4 = Format == packed::MatrixFormat::nvfp4;

    MatrixBank(unsigned rows, unsigned inputs, packed::RowOrder order, std::mt19937& rng)
        : width(rows), cols(inputs), row_order(order),
          code_stride(std::size_t{rows} * inputs / (nvfp4 ? 2U : 1U)),
          scale_stride(std::size_t{rows} * inputs / (nvfp4 ? 16U : 32U)),
          codes(Shape::experts * code_stride), scales(Shape::experts * scale_stride) {
        std::vector<std::uint8_t> code_image(codes.span().size()), scale_image(scales.span().size());
        for (auto& code : code_image) {
            code = static_cast<std::uint8_t>(rng());
            if (!nvfp4 && (code & 0x7fU) == 0x7fU) code = static_cast<std::uint8_t>(code ^ 1U); // finite E4M3
        }
        for (auto& scale : scale_image)
            scale = static_cast<std::uint8_t>(nvfp4 ? 0x25U + rng() % 8U : 118U + rng() % 4U);
        codes.upload(code_image);
        scales.upload(scale_image);
    }
    [[nodiscard]] packed::PackedMatrix at(unsigned expert) const {
        return {codes.data() + expert * code_stride, scales.data() + expert * scale_stride, width, cols,
                nvfp4 ? 0.125F + static_cast<float>(expert) * 0.001F : 1.0F, row_order};
    }

    unsigned width, cols;
    packed::RowOrder row_order;
    std::size_t code_stride, scale_stride;
    Device<std::uint8_t> codes, scales;
};

struct Result {
    std::vector<float> output, route_weights;
    std::vector<unsigned> route_ids;
};

struct Fixture {
    using Planner = csr::Planner<Shape::experts, Shape::top_k>;
    Device<csr::ExpertWeights> matrices{Shape::experts};
    Device<float> input{Shape::max_rows * Shape::hidden}, logits{Shape::max_rows * Shape::experts},
        bias{Shape::experts}, output{Shape::max_rows * Shape::hidden}, route_weights{kAssignments}, weights{kAssignments},
        fp32{kWorkspace.fp32};
    Device<unsigned> ids{kAssignments}, status{Shape::max_rows}, scratch{Planner::scratch_bytes(Shape::max_rows) / sizeof(unsigned)},
        offsets{Shape::experts + 1U}, touched{Shape::experts}, experts{kTiles}, begins{kTiles + 1U},
        rows{kAssignments}, slots{kAssignments}, combine{kAssignments}, count{1U}, failure{1U}, nan_seen{1U};
    Device<csr::TileRows> gate_up{kTiles}, down{kTiles};
    Device<std::uint16_t> bf16{kWorkspace.bf16}, activation{kWorkspace.activation};
    std::array<float, Shape::experts> host_bias{};
    std::vector<float> host_input, host_logits;
    std::vector<unsigned> expected;

    Fixture() : host_input(input.span().size()), host_logits(logits.span().size()), expected(kAssignments) {
        host_bias[0] = host_bias[1] = 0.25F;
        bias.upload(host_bias);
        check(hipMemset(nan_seen.data(), 0, sizeof(unsigned)), "reset NaN word");
        std::mt19937 rng(535U);
        for (auto& x : host_input) x = static_cast<float>(static_cast<int>(rng() % 4096U) - 2048) / 2048.0F;
        for (unsigned row = 0; row < Shape::max_rows; ++row) {
            const unsigned lead = 96U + row % 32U;
            auto at = std::span(host_logits).subspan(std::size_t{row} * Shape::experts, Shape::experts);
            std::ranges::fill(at, -2.0F);
            at[lead] = 5.0F;
            at[0] = at[1] = 0.5F;
            // Cutoff ties span lanes and candidate groups. The two hot adjacent
            // experts also share a packed prefix and both cross a tile boundary.
            for (unsigned slot = 0; slot < 9U; ++slot) at[2U + (row * 7U + slot * 17U) % 94U] = 1.0F;
            std::array<float, Shape::top_k> ignored{};
            auto picks = std::span(expected).subspan(std::size_t{row} * Shape::top_k, Shape::top_k);
            moe::route_rows_ref<Math>(Route::value, at, host_bias, picks, ignored);
        }
    }

    void reject_invalid_sparse_routes() const {
        std::array<unsigned, Shape::top_k> picks{};
        std::iota(picks.begin(), picks.end(), 0U);
        std::array<float, Shape::top_k> scales{};
        scales.fill(1.0F);
        csr::Args args{
            ids.data(), route_weights.data(), status.data(), 1U, Shape::top_k, Shape::experts,
            Backend::rows_per_tile, matrices.data(),
            {offsets.data(), touched.data(), experts.data(), begins.data(), rows.data(), slots.data()},
            {weights.data(), combine.data(), gate_up.data(), down.data(), count.data(), failure.data(), kTiles},
            {bf16.data(), fp32.data(), Shape::hidden, Shape::intermediate}};
        const auto test = [&](unsigned expected_failure, unsigned status_bits) {
            ids.upload(picks);
            route_weights.upload(scales);
            status.upload(std::span(&status_bits, 1U));
            rows.poison();
            count.poison();
            failure.poison();
            check(csr::enqueue_sparse<Shape::experts, Shape::top_k>(args, nullptr), "sparse CSR");
            require(failure.download(1U)[0] == expected_failure &&
                    count.download(1U)[0] == (expected_failure == 0U ? Shape::top_k : 0U),
                    "sparse CSR failure and tile count", 1U, 0U);
            if (expected_failure != 0U)
                require(rows.download(1U)[0] == ~0U, "sparse CSR wrote a rejected plan", 1U, 0U);
        };
        picks[0] = picks[1];
        test(2U, 0U);
        picks[0] = Shape::experts;
        test(2U, 0U);
        picks[0] = 0U;
        scales[0] = std::nanf("");
        test(2U, 0U);
        scales[0] = 1.0F;
        test(6U, 4U);
        test(0U, 0U);
    }

    void check_fused_router() const {
        using Traits = moe::RouteWaveTraits<true, true>;
        namespace dense = strix::core::dense_linear;
        constexpr unsigned max_rows = gm::kSparseDecodeRows;
        Device<std::uint16_t> router(Shape::hidden * Shape::experts);
        std::vector<std::uint16_t> image(router.span().size());
        std::mt19937 rng(973U);
        for (auto& v : image)
            v = strix::weight::scalar_float::bf16_encode(static_cast<float>(static_cast<int>(rng() % 9U) - 4) / 8.0F);
        std::copy_n(image.data(), Shape::hidden, image.data() + Shape::hidden);  // tied logits for experts 0/1
        router.upload(image);
        const dense::View view{reinterpret_cast<const std::uint8_t*>(router.data()), Shape::hidden, Shape::experts,
                               Shape::hidden * sizeof(std::uint16_t)};
        std::vector<float> x(host_input.begin(), host_input.begin() + max_rows * Shape::hidden);
        x[std::size_t{max_rows - 1U} * Shape::hidden] = std::nanf("");
        input.upload(x);
        for (unsigned n : {1U, 2U, 3U, 4U, 5U, max_rows}) {
            check(dense::enqueue_bf16_tight_rows(view, input.data(), logits.data(), n, nullptr), "reference router logits");
            check(strix::moe_core::enqueue_route_wave<Route, Math, Traits>(logits.data(), bias.data(), ids.data(),
                         route_weights.data(), status.data(), n, nullptr), "reference router selection");
            const auto assignments = std::size_t{n} * Shape::top_k;
            const auto ref_ids = ids.download(assignments);
            const auto ref_weights = route_weights.download(assignments);
            const auto ref_status = status.download(n);
            const auto ref_logits = logits.download(std::size_t{n} * Shape::experts);
            for (unsigned rep = 0U; rep < 4U; ++rep) {
                check(hipMemset(failure.data(), 0, sizeof(unsigned)), "clear router arrival");
                const auto fused = strix::moe_core::try_enqueue_grouped_bf16_route_topk<Route, Math, Traits>(
                    gm::register_wmma::short_wmma_enabled() ? gm::Schedule::short_wmma : gm::Schedule::sparse_decode,
                    n, Shape::hidden, input.data(), router.data(), logits.data(),
                    bias.data(), ids.data(), route_weights.data(), status.data(), failure.data(), nullptr, true);
                if (!fused) return;
                check(*fused, "fused router launch");
                const auto actual_weights = route_weights.download(assignments);
                const auto actual_logits = logits.download(ref_logits.size());
                require(ref_ids == ids.download(assignments) && ref_status == status.download(n) &&
                        std::memcmp(ref_weights.data(), actual_weights.data(), ref_weights.size() * sizeof(float)) == 0 &&
                        std::memcmp(ref_logits.data(), actual_logits.data(), ref_logits.size() * sizeof(float)) == 0,
                        "fused router logits, picks, weights or status", n, 0U);
            }
            check_route_plan(n, router.data());
            check_ksplit_router(n, router.data(), image, x);
            check_route_plan(n, router.data(), strix::moe_core::RouteProjection::cta_per_expert);
        }
        std::puts("fused router PASS");
    }

    // RouteProjection::cta_per_expert (the K-split FAST/TURBO projection): every logit equals the host emulation of
    // its fixed order bit for bit (thread t: FMA chain over chunks t, t + 128, ...; xor butterfly 16..1 per wave; the
    // four wave sums ((w0 + w1) + w2) + w3), and the selection on those logits equals the separate checked selector.
    void check_ksplit_router(unsigned n, const std::uint16_t* router, std::span<const std::uint16_t> image,
                             std::span<const float> x) const {
        check_ksplit_router_width(n, Shape::hidden, router, input.data(), image, x);
        // A width past one load group (4 x 128 chunks) with a partial tail: K = 4224 = (4 x 128 + 16) x 8.
        constexpr unsigned wide = 4224U;
        std::mt19937 rng(4099U + n);
        std::vector<std::uint16_t> wide_image(std::size_t{wide} * Shape::experts);
        for (auto& v : wide_image)
            v = strix::weight::scalar_float::bf16_encode(static_cast<float>(static_cast<int>(rng() % 257U) - 128) / 64.0F);
        std::vector<float> wide_x(std::size_t{n} * wide);
        for (auto& v : wide_x) v = static_cast<float>(static_cast<int>(rng() % 2001U) - 1000) / 997.0F;
        Device<std::uint16_t> wide_router(wide_image.size());
        Device<float> wide_input(wide_x.size());
        wide_router.upload(wide_image);
        wide_input.upload(wide_x);
        check_ksplit_router_width(n, wide, wide_router.data(), wide_input.data(), wide_image, wide_x);
    }

    void check_ksplit_router_width(unsigned n, unsigned width, const std::uint16_t* router, const float* device_x,
                                   std::span<const std::uint16_t> image, std::span<const float> x) const {
        using Traits = moe::RouteWaveTraits<true, true>;
        constexpr unsigned threads = strix::moe_core::detail::kKsplitThreads;
        const unsigned chunks = width / 8U;
        const auto widen = [](std::uint16_t h) { return std::bit_cast<float>(std::uint32_t{h} << 16U); };
        std::vector<float> want(std::size_t{n} * Shape::experts);
        for (unsigned r = 0U; r < n; ++r)
            for (unsigned e = 0U; e < Shape::experts; ++e) {
                std::array<float, threads> acc{};
                for (unsigned t = 0U; t < threads; ++t)
                    for (unsigned p = t; p < chunks; p += threads)
                        for (unsigned j = 0U; j < 8U; ++j) {
                            const std::size_t k = std::size_t{p} * 8U + j;
                            acc[t] = std::fmaf(widen(image[std::size_t{e} * width + k]), x[std::size_t{r} * width + k],
                                               acc[t]);
                        }
                std::array<float, 4> wave{};
                for (unsigned w = 0U; w < 4U; ++w) {
                    std::array<float, 32> v{};
                    std::copy_n(acc.begin() + w * 32U, 32U, v.begin());
                    for (unsigned m = 16U; m > 0U; m >>= 1U) {
                        std::array<float, 32> next{};
                        for (unsigned l = 0U; l < 32U; ++l) next[l] = v[l] + v[l ^ m];
                        v = next;
                    }
                    wave[w] = v[0];
                }
                want[std::size_t{r} * Shape::experts + e] = ((wave[0] + wave[1]) + wave[2]) + wave[3];
            }
        const auto assignments = std::size_t{n} * Shape::top_k;
        check(hipMemset(failure.data(), 0, sizeof(unsigned)), "clear router arrival");
        const auto fused = strix::moe_core::try_enqueue_grouped_bf16_route_topk<Route, Math, Traits>(
            gm::register_wmma::short_wmma_enabled() ? gm::Schedule::short_wmma : gm::Schedule::sparse_decode,
            n, width, device_x, router, logits.data(), bias.data(), ids.data(), route_weights.data(),
            status.data(), failure.data(), nullptr, true, {}, strix::moe_core::RouteProjection::cta_per_expert);
        require(fused.has_value(), "K-split router launch admitted", n, 0U);
        check(*fused, "K-split router launch");
        const auto got_logits = logits.download(want.size());
        for (std::size_t i = 0; i < want.size(); ++i) {
            const bool same = std::isnan(want[i]) ? std::isnan(got_logits[i])
                                                  : std::bit_cast<std::uint32_t>(want[i]) ==
                                                        std::bit_cast<std::uint32_t>(got_logits[i]);
            require(same, "K-split logit != host emulation of its order", n, static_cast<unsigned>(i));
        }
        const auto got_ids = ids.download(assignments);
        const auto got_weights = route_weights.download(assignments);
        const auto got_status = status.download(n);
        check(strix::moe_core::enqueue_route_wave<Route, Math, Traits>(logits.data(), bias.data(), ids.data(),
                     route_weights.data(), status.data(), n, nullptr), "selector on K-split logits");
        const auto sel_weights = route_weights.download(assignments);
        require(got_ids == ids.download(assignments) && got_status == status.download(n) &&
                    std::memcmp(got_weights.data(), sel_weights.data(), got_weights.size() * sizeof(float)) == 0,
                "K-split fused picks, weights or status != selector on its logits", n, 0U);
    }

    // The sparse plan as the router/top-k epilogue (SparsePlanAfterRoute) == fused router + materialize_sparse: every
    // CSR table, descriptor, the token image, the nan word, the verdict and the router outputs, byte for byte.
    void check_route_plan(unsigned n, const std::uint16_t* router,
                          strix::moe_core::RouteProjection projection =
                              strix::moe_core::RouteProjection::wave_per_expert) const {
        using Traits = moe::RouteWaveTraits<true, true>;
        const auto schedule = gm::register_wmma::short_wmma_enabled() ? gm::Schedule::short_wmma
                                                                     : gm::Schedule::sparse_decode;
        csr::Args args{
            ids.data(), route_weights.data(), status.data(), n, Shape::top_k, Shape::experts,
            gm::kSparseDecodeRows, matrices.data(),
            {offsets.data(), touched.data(), experts.data(), begins.data(), rows.data(), slots.data()},
            {weights.data(), combine.data(), gate_up.data(), down.data(), count.data(), failure.data(), kTiles},
            {bf16.data(), fp32.data(), Shape::hidden, Shape::intermediate}};
        args.sparse_token_input = input.data();
        args.sparse_nan_seen = nan_seen.data();
        if (!csr::fits_sparse_decode(args)) return;
        struct Snapshot {
            std::vector<unsigned> u;
            std::vector<std::uint16_t> image;
            std::vector<csr::TileRows> tiles;
            std::vector<float> f;
        };
        const auto assignments = std::size_t{n} * Shape::top_k;
        const auto run = [&](bool epilogue) {
            for (const auto* d : {&offsets, &touched, &experts, &begins, &rows, &slots, &combine, &count, &nan_seen})
                d->poison();
            ids.poison();
            status.poison();
            weights.poison();
            route_weights.poison();
            gate_up.poison();
            down.poison();
            bf16.poison();
            check(hipMemset(failure.data(), 0, sizeof(unsigned)), "clear router arrival");
            if (epilogue) {
                using After = csr::SparsePlanAfterRoute<Shape::experts, Shape::top_k>;
                const auto after = After::bind(args, failure.data(),
                                               strix::moe_core::grouped_route_topk_blocks<Route>(projection),
                                               strix::moe_core::kGroupedRouteTopkThreads);
                require(after.has_value(), "route plan epilogue admission", n, 0U);
                const auto fused = strix::moe_core::try_enqueue_grouped_bf16_route_topk<Route, Math, Traits, After>(
                    schedule, n, Shape::hidden, input.data(), router, logits.data(), bias.data(), ids.data(),
                    route_weights.data(), status.data(), failure.data(), nullptr, true, *after, projection);
                require(fused.has_value(), "route plan launch admitted", n, 0U);
                check(*fused, "route plan launch");
            } else {
                const auto fused = strix::moe_core::try_enqueue_grouped_bf16_route_topk<Route, Math, Traits>(
                    schedule, n, Shape::hidden, input.data(), router, logits.data(), bias.data(), ids.data(),
                    route_weights.data(), status.data(), failure.data(), nullptr, true, {}, projection);
                require(fused.has_value(), "router launch admitted", n, 0U);
                check(*fused, "router launch");
                check(csr::enqueue_sparse<Shape::experts, Shape::top_k>(args, nullptr), "sparse CSR");
            }
            check(hipDeviceSynchronize(), "route plan sync");
            Snapshot shot;
            for (const auto* d : {&offsets, &touched, &experts, &begins, &rows, &slots, &combine, &count, &nan_seen,
                                  &failure, &ids, &status}) {
                const auto v = d->download(d->span().size());
                shot.u.insert(shot.u.end(), v.begin(), v.end());
            }
            shot.image = bf16.download(std::size_t{n} * Shape::hidden);
            for (const auto* d : {&gate_up, &down}) {
                const auto v = d->download(d->span().size());
                shot.tiles.insert(shot.tiles.end(), v.begin(), v.end());
            }
            for (const auto* d : {&weights, &route_weights}) {
                const auto v = d->download(assignments);
                shot.f.insert(shot.f.end(), v.begin(), v.end());
            }
            return shot;
        };
        const auto ref = run(false);
        for (unsigned rep = 0U; rep < 3U; ++rep) {
            const auto got = run(true);
            require(ref.u == got.u && ref.image == got.image &&
                        std::memcmp(ref.tiles.data(), got.tiles.data(), ref.tiles.size() * sizeof(csr::TileRows)) == 0 &&
                        std::memcmp(ref.f.data(), got.f.data(), ref.f.size() * sizeof(float)) == 0,
                    "route plan epilogue != router + materialize_sparse", n, rep);
        }
    }

    // --stamp-chain: phase stamps (wall_clock64 at hipDeviceAttributeWallClockRate) of the fused router + selection + plan launch at the decode
    // shape (K 2304, 128 experts, top-8, rows 1): launch start (first CTA), projection end (last CTA), last-arrival
    // acquire, selection stored, plan done. Medians over back-to-back launches, per projection policy. Timing only.
    template <class Inner>
    struct StampAfter : Inner {
        unsigned long long* t;  // this launch's [blocks][7]: phases 0..4 and the selection sub-stamps 5, 6
        __device__ void put(unsigned phase) const {
            __builtin_amdgcn_s_waitcnt(0);
            if (threadIdx.x == 0U)
                t[std::size_t{blockIdx.x} * 7U + phase] = static_cast<unsigned long long>(wall_clock64());
        }
        __device__ void before() const {
            put(0U);
            Inner::before();
        }
        __device__ void stamp(unsigned phase) const { put(phase); }
        template <class Select>
        __device__ void after(const Select& select) const {
            Inner::after(select);
            __syncthreads();
            put(4U);
        }
    };

    // cold: a 256 MiB memset before every launch evicts L2 and the memory-side cache (decode streams GBs of expert
    // weights between two router visits); the event time then includes the memsets and is not printed.
    void stamp_chain(strix::moe_core::RouteProjection projection, const char* name, bool cold) const {
        using Traits = moe::RouteWaveTraits<true, true>;
        constexpr unsigned width = 2304U, launches = 2000U;
        const auto schedule = gm::register_wmma::short_wmma_enabled() ? gm::Schedule::short_wmma
                                                                     : gm::Schedule::sparse_decode;
        std::mt19937 rng(2304U);
        std::vector<std::uint16_t> image(std::size_t{width} * Shape::experts);
        for (auto& v : image)
            v = strix::weight::scalar_float::bf16_encode(static_cast<float>(static_cast<int>(rng() % 257U) - 128) / 512.0F);
        std::vector<float> x(width);
        for (auto& v : x) v = static_cast<float>(static_cast<int>(rng() % 2001U) - 1000) / 997.0F;
        Device<std::uint16_t> router(image.size());
        Device<float> wide_input(x.size());
        router.upload(image);
        wide_input.upload(x);
        csr::Args args{
            ids.data(), route_weights.data(), status.data(), 1U, Shape::top_k, Shape::experts,
            gm::kSparseDecodeRows, matrices.data(),
            {offsets.data(), touched.data(), experts.data(), begins.data(), rows.data(), slots.data()},
            {weights.data(), combine.data(), gate_up.data(), down.data(), count.data(), failure.data(), kTiles},
            {bf16.data(), fp32.data(), Shape::hidden, Shape::intermediate}};
        args.sparse_token_input = input.data();
        args.sparse_nan_seen = nan_seen.data();
        require(csr::fits_sparse_decode(args), "stamp chain plan admission", 1U, 0U);
        using Plan = csr::SparsePlanAfterRoute<Shape::experts, Shape::top_k>;
        const unsigned blocks = strix::moe_core::grouped_route_topk_blocks<Route>(projection);
        const auto plan = Plan::bind(args, failure.data(), blocks, strix::moe_core::kGroupedRouteTopkThreads);
        require(plan.has_value(), "stamp chain plan bind", 1U, 0U);
        Device<unsigned long long> stamps(std::size_t{launches} * blocks * 7U);
        check(hipMemset(failure.data(), 0, sizeof(unsigned)), "clear router arrival");
        Device<std::uint8_t> evict(cold ? std::size_t{256} << 20U : 1U);
        hipEvent_t e0{}, e1{};
        check(hipEventCreate(&e0), "event");
        check(hipEventCreate(&e1), "event");
        for (unsigned pass = 0U; pass < 2U; ++pass) {  // pass 0 warms, pass 1 is timed with events
            stamps.poison();  // stamp 2 marks the last-arrival CTA of each launch
            if (pass == 1U) check(hipEventRecord(e0, nullptr), "event record");
            for (unsigned l = 0U; l < launches; ++l) {
                if (cold) check(hipMemsetAsync(evict.data(), static_cast<int>(l & 0xffU), evict.span().size_bytes(), nullptr),
                                "evict");
                const StampAfter<Plan> after{*plan, stamps.data() + std::size_t{l} * blocks * 7U};
                const auto fused = strix::moe_core::try_enqueue_grouped_bf16_route_topk<Route, Math, Traits, StampAfter<Plan>>(
                    schedule, 1U, width, wide_input.data(), router.data(), logits.data(), bias.data(), ids.data(),
                    route_weights.data(), status.data(), failure.data(), nullptr, true, after, projection);
                require(fused.has_value(), "stamp chain launch admitted", 1U, l);
                check(*fused, "stamp chain launch");
            }
            if (pass == 1U) check(hipEventRecord(e1, nullptr), "event record");
            check(hipDeviceSynchronize(), "stamp chain sync");
        }
        float ms = 0.0F;
        check(hipEventElapsedTime(&ms, e0, e1), "event elapsed");
        int clock_khz = 0;
        check(hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeWallClockRate, 0), "wall clock rate");
        const double ticks_per_us = clock_khz / 1000.0;
        const auto t = stamps.download(stamps.span().size());
        std::vector<double> ph[9];
        for (unsigned l = 0U; l < launches; ++l) {
            const auto* s = t.data() + std::size_t{l} * blocks * 7U;
            unsigned long long t0 = ~0ULL, p_end = 0ULL;
            unsigned last = blocks;
            for (unsigned b = 0U; b < blocks; ++b) {
                t0 = std::min(t0, s[b * 7U]);
                p_end = std::max(p_end, s[b * 7U + 1U]);
                if (s[b * 7U + 2U] != ~0ULL) last = b;
            }
            require(last < blocks, "stamp chain last arrival", 1U, l);
            const auto* z = s + last * 7U;
            const auto us = [&](unsigned long long a, unsigned long long b) { return (double(b) - double(a)) / ticks_per_us; };
            ph[0].push_back(us(t0, p_end));      // projection span: first CTA start -> last CTA projection end
            ph[1].push_back(us(z[1], z[2]));      // last CTA: its projection end -> acquire (arrival atomic)
            ph[2].push_back(us(z[2], z[3]));      // selection (route_rank_body, 4 waves)
            ph[3].push_back(us(z[3], z[4]));      // plan (one CTA)
            ph[4].push_back(us(t0, z[4]));        // launch span
            ph[5].push_back(us(z[0], z[1]));      // last CTA's own projection
            ph[6].push_back(us(z[2], z[5]));      // selection: logits load + score + keys to LDS
            ph[7].push_back(us(z[5], z[6]));      // selection: rank
            ph[8].push_back(us(z[6], z[3]));      // selection: one-thread epilogue (sum, divides, stores)
        }
        const auto med = [](std::vector<double>& v) {
            std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
            return v[v.size() / 2];
        };
        std::printf("stamp-chain %s%s blocks %u: projection-span %.2f us, last-CTA projection %.2f, arrival %.2f, "
                    "selection %.2f (load %.2f rank %.2f epilogue %.2f), plan %.2f, launch-span %.2f; event %.2f us/launch\n",
                    cold ? "cold " : "", name, blocks, med(ph[0]), med(ph[5]), med(ph[1]), med(ph[2]), med(ph[6]), med(ph[7]), med(ph[8]), med(ph[3]), med(ph[4]),
                    cold ? 0.0 : 1000.0 * ms / launches);
        check(hipEventDestroy(e0), "event");
        check(hipEventDestroy(e1), "event");
    }

    template<packed::MatrixFormat Format>
    Result run(std::span<const unsigned> arrival, gm::Schedule schedule = gm::Schedule::automatic,
               grouped::RegisterScales caches = {}, grouped::SparsePretile pretile = {}) const {
        const auto width = static_cast<unsigned>(arrival.size());
        const auto assignments = std::size_t{width} * Shape::top_k;
        std::vector<float> x(std::size_t{width} * Shape::hidden), scores(std::size_t{width} * Shape::experts);
        for (unsigned row = 0; row < width; ++row) {
            std::copy_n(host_input.data() + std::size_t{arrival[row]} * Shape::hidden, Shape::hidden,
                        x.data() + std::size_t{row} * Shape::hidden);
            std::copy_n(host_logits.data() + std::size_t{arrival[row]} * Shape::experts, Shape::experts,
                        scores.data() + std::size_t{row} * Shape::experts);
        }
        input.upload(x);
        logits.upload(scores);
        output.poison();
        bf16.poison();
        fp32.poison();
        activation.poison();
        rows.poison();
        slots.poison();
        combine.poison();
        const auto select = [](std::span<const float> scores_d, std::span<const float> bias_d,
                               grouped::RouteBuffers route, unsigned n, hipStream_t stream) {
            return strix::moe_core::enqueue_route_wave<Route, Math, moe::RouteWaveTraits<true, true>>(
                scores_d.data(), bias_d.data(), route.ids.data(), route.weights.data(), route.status.data(), n, stream);
        };
        check(grouped::enqueue_resident<Config<Format>, Backend>(
            0U, width, input.span().first(x.size()), logits.span().first(scores.size()), bias.span(), output.span(),
            {ids.span(), status.span(), scratch.span(), route_weights.span()}, matrices.span(),
            {offsets.data(), touched.data(), experts.data(), begins.data(), rows.data(), slots.data()},
            {weights.data(), combine.data(), gate_up.data(), down.data(), count.data(), failure.data(), kTiles},
            {bf16.span(), fp32.span(), activation.span(), {}, nan_seen.data(), nullptr, caches, pretile}, nullptr,
            grouped::LogitExtent::exact, select, gm::Decode::reference,
            strix::moe_core::grouped_w4a4::Activations::bf16, schedule),
            "enqueue grouped BF16");
        require(failure.download(1U)[0] == 0U, "invalid route plan", width, 0U);

        Result result{output.download(x.size() + (width < Shape::max_rows ? 1U : 0U)),
                      route_weights.download(assignments), ids.download(assignments)};
        if (width < Shape::max_rows) {
            require(std::isnan(result.output.back()), "write past live output rows", width, width);
            result.output.pop_back();
        }
        require(std::ranges::all_of(result.output, [](float v) { return std::isfinite(v); }),
                "non-finite output or unwritten row", width, 0U);
        const auto grouped_rows = rows.download(assignments);
        const auto grouped_slots = slots.download(assignments);
        const auto combine_rows = combine.download(assignments);
        const auto grouped_weights = weights.download(assignments);
        const auto by_expert = offsets.download(Shape::experts + 1U);

        if (const unsigned panel = gm::pretile_descriptor_rows(schedule)) {
            const auto used = count.download(1U)[0];
            const auto tile_experts = experts.download(used);
            const auto tile_begins = begins.download(used + 1U);
            const auto gate_tiles = gate_up.download(used);
            const auto down_tiles = down.download(used);
            unsigned tile = 0U;
            for (unsigned e = 0U; e < Shape::experts; ++e)
                for (unsigned begin = by_expert[e]; begin < by_expert[e + 1U]; begin += panel, ++tile) {
                    const unsigned live = std::min(panel, by_expert[e + 1U] - begin);
                    require(tile < used && tile_experts[tile] == e && tile_begins[tile] == begin &&
                                gate_tiles[tile].rows == live && down_tiles[tile].rows == live,
                            "paired CSR descriptor or tail", width, tile);
                }
            require(tile == used && tile_begins.back() == assignments, "paired CSR extent", width, tile);
        }

        if (schedule == gm::Schedule::histogram) {
            unsigned live = 0U, sparse = 0U;
            for (unsigned e = 0U; e < Shape::experts; ++e) {
                const auto n = by_expert[e + 1U] - by_expert[e];
                live += n != 0U;
                sparse += n == 1U || n == 2U;
            }
            const auto crossover = gm::register_wmma::crossover();
            const bool register_expected = crossover != 0U &&
                sparse < live - sparse && assignments >= std::size_t{live} * crossover;
            const auto verdict = scratch.download(csr::kRegisterVerdictWord + 1U).back();
            require(verdict == static_cast<unsigned>(register_expected), "histogram verdict", width, 0U);
        }

        // Independent source-order oracle for every slot and every expert.
        auto cursors = by_expert;
        for (unsigned row = 0; row < width; ++row) {
            const auto first = std::size_t{row} * Shape::top_k;
            const auto* picks = result.route_ids.data() + first;
            require(std::equal(picks, picks + Shape::top_k, expected.data() + std::size_t{arrival[row]} * Shape::top_k),
                    "top-k selection or tie-break", width, row);
            for (unsigned slot = 0; slot < Shape::top_k; ++slot) {
                const auto expert = picks[slot];
                const auto pos = cursors[expert]++;
                const auto rank = static_cast<std::size_t>(std::count_if(
                    picks, picks + Shape::top_k, [expert](unsigned e) { return e < expert; }));
                require(pos < assignments && grouped_rows[pos] == row && grouped_slots[pos] == slot &&
                        combine_rows[first + rank] == pos &&
                        std::memcmp(&grouped_weights[pos], &result.route_weights[first + slot], sizeof(float)) == 0,
                        "CSR order, scatter or combine map", width, row);
            }
        }
        require(by_expert.front() == 0U && by_expert.back() == assignments &&
                std::equal(cursors.begin(), cursors.end() - 1, by_expert.begin() + 1), "CSR offsets", width, 0U);
        return result;
    }
};

void compare(const Result& reference, const Result& result, std::span<const unsigned> rows) {
    const auto width = static_cast<unsigned>(rows.size());
    for (unsigned i = 0; i < width; ++i) {
        const auto row = rows[i];
        const auto from = std::size_t{row} * Shape::hidden;
        const auto to = std::size_t{i} * Shape::hidden;
        require(std::memcmp(reference.output.data() + from, result.output.data() + to,
                            Shape::hidden * sizeof(float)) == 0, "output bits differ", width, row);
        require(std::memcmp(reference.route_weights.data() + std::size_t{row} * Shape::top_k,
                            result.route_weights.data() + std::size_t{i} * Shape::top_k,
                            Shape::top_k * sizeof(float)) == 0, "route weight bits differ", width, row);
    }
}

template<packed::MatrixFormat Format>
void test_prefill_splits(const Fixture& fixture, std::span<const unsigned> rows, grouped::SparsePretile image) {
    // Use the prefill dispatcher for every cut, including the M32/M64
    // crossover. A one-row member here exercises the grouped MoE program,
    // independently of the model's separate tight-prefill admission.
    constexpr strix::lowprec::GroupedDecodeCapability caps{.activation = strix::lowprec::MatrixClass::bf16, .min_rows = 1U,
        .max_rows = 64U, .register_wmma = false, .includes_verify = true};
    const auto run = [&](std::span<const unsigned> member) {
        const auto width = static_cast<unsigned>(member.size());
        const auto schedule = grouped::bind_pretile_schedule<Config<Format>>(gm::Schedule::automatic, width, Format,
            {.bf16 = {}, .fp32 = {}, .activation = fixture.activation.span(), .sparse_pretile = image}, caps, true, false);
        return fixture.run<Format>(member, schedule, {}, image);
    };
    const auto full = run(rows);
    if (image.wide) compare(fixture.run<Format>(rows), full, rows);
    for (std::size_t cut = 1U; cut < rows.size(); ++cut) {
        const auto left = rows.first(cut);
        const auto right = rows.subspan(cut);
        compare(full, run(left), left);
        compare(full, run(right), right);
    }
    std::printf("grouped BF16 prefill %s %s cuts=%zu PASS\n",
                Format == packed::MatrixFormat::nvfp4 ? "NVFP4" : "MXFP8",
                image.wide ? "N128" : "row-major", rows.size() - 1U);
}

template<packed::MatrixFormat Format>
void test(const Fixture& fixture, std::mt19937& rng, bool prefill_splits) {
    const MatrixBank<Format> gate(2U * Shape::intermediate, Shape::hidden, packed::RowOrder::interleaved_halves, rng);
    const MatrixBank<Format> down(Shape::hidden, Shape::intermediate, packed::RowOrder::contiguous, rng);
    std::array<csr::ExpertWeights, Shape::experts> experts{};
    for (unsigned e = 0; e < Shape::experts; ++e) experts[e] = {gate.at(e), down.at(e)};
    fixture.matrices.upload(experts);
    fixture.reject_invalid_sparse_routes();
    const auto& device = strix::hip::arch::detail::current_device_caps();
    const bool native_register = strix::lowprec::hip_register_decode_capability(device.arch).register_wmma;
    std::optional<grouped::RegisterScaleBank> tables;
    std::optional<grouped::SparsePretileBank> prepacked, wide_prepacked;
    if constexpr (Format == packed::MatrixFormat::nvfp4) {
        const auto source = [&](unsigned) { return std::span(experts); };
        if (native_register) tables.emplace(1U, source, nullptr);
        if (native_register && gm::register_wmma::sparse_pretile())
            prepacked.emplace(1U, source, fixture.matrices.span(), Shape::experts, nullptr);
        if (native_register && grouped::uses_wide_pretile())
            wide_prepacked.emplace(1U, source, fixture.matrices.span(), Shape::experts, nullptr, true);
    }
    const auto cache = tables ? tables->view(0U) : grouped::RegisterScales{};
    const auto pretile = prepacked ? prepacked->view(0U) : grouped::SparsePretile{};

    const auto candidate = wide_prepacked ? wide_prepacked->view(0U) : grouped::SparsePretile{};
    if (prefill_splits) {
        constexpr unsigned width = gm::kPretileM64MinRows + 3U;
        std::array<unsigned, width> ordered{};
        std::iota(ordered.begin(), ordered.end(), 0U);
        test_prefill_splits<Format>(fixture, ordered, {});
        if constexpr (Format == packed::MatrixFormat::nvfp4) {
            if (gm::register_wmma::wide_pretile_enabled()) {
                require(candidate.wide && candidate.gate_up && candidate.down, "missing prefill N128 image", width, 0U);
                test_prefill_splits<Format>(fixture, ordered, candidate);
            }
        }
        return;
    }
    const auto check_short = [&](const Result& reference, std::span<const unsigned> rows) {
        const auto schedule = grouped::bind_short_schedule<Config<Format>>(gm::Schedule::sparse_decode,
            static_cast<unsigned>(rows.size()), Format, {.bf16 = {}, .fp32 = {}, .activation = fixture.activation.span(), .sparse_pretile = candidate});
        if (schedule == gm::Schedule::short_wmma)
            compare(reference, fixture.run<Format>(rows, schedule, {}, candidate), rows);
    };
    const auto check_wide = [&](const Result& reference, std::span<const unsigned> rows) {
        if (!candidate.wide || !gm::register_wmma::wide_pretile_enabled() || rows.size() <= gm::kSparseDecodeRows)
            return;
        const auto n = static_cast<unsigned>(rows.size());
        const auto schedule = grouped::bind_pretile_schedule<Config<Format>>(gm::Schedule::sparse_decode, n, Format,
            {.bf16 = {}, .fp32 = {}, .activation = fixture.activation.span(), .sparse_pretile = candidate},
            {.activation = strix::lowprec::MatrixClass::bf16, .min_rows = 1U, .max_rows = 64U,
             .register_wmma = false, .includes_verify = true}, n > 64U, false);
        require(schedule == gm::pretile_schedule(n, n > 64U), "pretile schedule admission", n, 0U);
        compare(reference, fixture.run<Format>(rows, schedule, {}, candidate), rows);
        // The 8-wave shared-decode CTA (128-row descriptors; gate/up N128 4 x 2 waves, down N256 2 x 4) keeps every
        // row's bits: forced here below its admission width so full, partial and empty wave row fragments all run.
        if (n > 64U) compare(reference, fixture.run<Format>(rows, gm::Schedule::pretile_m128, {}, candidate), rows);
    };

    std::array<unsigned, Shape::max_rows> ordered{};
    std::iota(ordered.begin(), ordered.end(), 0U);
    // Include a multi-block CSR, a split expert and the transition to the tall schedule. At 200 rows the two
    // hot experts split 128 + 72, so a pretile_m128 descriptor has a partial upper M64 half.
    for (unsigned width : {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 16U, 17U, 32U, 33U, 64U, 129U, 200U, 257U,
                           Shape::max_rows}) {
        const auto rows = std::span(ordered).first(width);
        const auto reference = fixture.run<Format>(rows);
        compare(reference, fixture.run<Format>(rows, gm::Schedule::sparse_decode, cache, pretile), rows);
        check_short(reference, rows);
        check_wide(reference, rows);
        compare(reference, fixture.run<Format>(rows, gm::Schedule::staged), rows);
        compare(reference, fixture.run<Format>(rows, gm::Schedule::narrow), rows);
        compare(reference, fixture.run<Format>(rows, gm::Schedule::tall), rows);
        if (native_register) {
            compare(reference, fixture.run<Format>(rows, gm::Schedule::register_decode), rows);
            compare(reference, fixture.run<Format>(rows, gm::Schedule::histogram, cache), rows);
            if constexpr (Format == packed::MatrixFormat::nvfp4)
                compare(reference, fixture.run<Format>(rows, gm::Schedule::register_decode, cache), rows);
        }
        auto permuted = std::vector<unsigned>(rows.begin(), rows.end());
        std::shuffle(permuted.begin(), permuted.end(), rng);
        compare(reference, fixture.run<Format>(permuted, gm::Schedule::sparse_decode, cache, pretile), permuted);
        check_short(reference, permuted);
        check_wide(reference, permuted);
        if (native_register)
            compare(reference, fixture.run<Format>(permuted, gm::Schedule::histogram, cache), permuted);
        // Keep the selected rows and replace the rest of the batch.
        for (unsigned row : {0U, width / 2U, width - 1U}) {
            if (width == 1U) break;
            const std::array single{row};
            compare(reference, fixture.run<Format>(single, gm::Schedule::sparse_decode, cache, pretile), single);
            check_short(reference, single);
        }
        if (width > 8U) {
            const std::span<const unsigned> subset{permuted.data() + width - 8U, 8U};
            compare(reference, fixture.run<Format>(subset, gm::Schedule::sparse_decode, cache, pretile), subset);
            check_short(reference, subset);
        }
        std::printf("grouped BF16 %s rows=%u PASS\n",
                    Format == packed::MatrixFormat::nvfp4 ? "NVFP4" : "MXFP8", width);
    }
}

template<bool Packed>
__global__ __launch_bounds__(64) void store_down_image(const float* values, std::uint16_t* image, float* exact,
                                                       unsigned* nan_seen, unsigned stride) {
    const unsigned row = threadIdx.x / 32U, column = threadIdx.x % 32U;
    const auto value = values[threadIdx.x];
    const gm::gemm::Bf16NanExactStore store{image, exact, nan_seen, stride, 0U};
    if constexpr (Packed) store.put_adjacent(0U, row, column, value);
    else store.put(0U, row, column, value);
}

void test_packed_down_image(unsigned stride) {
    constexpr unsigned size = 64U;
    constexpr std::array words{0x3f808000U, 0xffc00123U, 0x7f800123U, 0x7f800000U, 0x80000000U, 0x00000001U};
    std::array<float, size> host{};
    for (unsigned i = 0U; i < size; ++i)
        host[i] = __builtin_bit_cast(float, words[i % words.size()]);
    const unsigned elements = stride + 32U;
    Device<float> input(size), exact_ref(elements), exact_short(elements);
    Device<std::uint16_t> image_ref(elements), image_short(elements);
    Device<unsigned> seen_ref(1U), seen_short(1U);
    input.upload(host);
    exact_ref.poison();
    exact_short.poison();
    image_ref.poison();
    image_short.poison();
    check(hipMemset(seen_ref.data(), 0, sizeof(unsigned)), "clear scalar NaN marker");
    check(hipMemset(seen_short.data(), 0, sizeof(unsigned)), "clear packed NaN marker");
    hipLaunchKernelGGL((store_down_image<false>), dim3(1U), dim3(size), 0, nullptr,
                       input.data(), image_ref.data(), exact_ref.data(), seen_ref.data(), stride);
    hipLaunchKernelGGL((store_down_image<true>), dim3(1U), dim3(size), 0, nullptr,
                       input.data(), image_short.data(), exact_short.data(), seen_short.data(), stride);
    check(hipGetLastError(), "test packed down image");
    const auto scalar = exact_ref.download(elements), packed_values = exact_short.download(elements);
    require(image_ref.download(elements) == image_short.download(elements) &&
            std::memcmp(scalar.data(), packed_values.data(), elements * sizeof(float)) == 0 &&
            seen_ref.download(1U)[0] == 1U && seen_short.download(1U)[0] == 1U,
            "packed BF16 image and NaN side channel", 2U, 0U);
}

struct Dot2Input {
    std::uint16_t a[16], b[16];
    std::uint32_t c;
};

struct Dot2Result {
    std::uint32_t wmma, ascending, descending;
};

__global__ __launch_bounds__(32) void compare_dot2_wmma(const Dot2Input* cases, Dot2Result* results) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1151__)
    using Bf16 = short __attribute__((ext_vector_type(16)));
    using Fp32 = float __attribute__((ext_vector_type(8)));
    const auto test = cases[blockIdx.x];
    // Replicate the same row of A and column of B in each lane. Each C
    // element sees the same sequence, so lane 0/result slot 0 is sufficient.
    const auto a = __builtin_bit_cast(Bf16, test.a);
    const auto b = __builtin_bit_cast(Bf16, test.b);
    const float c = __builtin_bit_cast(float, test.c);
    const Fp32 accum{c, c, c, c, c, c, c, c};
    const auto matrix = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, accum);
    const auto dot = [&](unsigned pair, float sum) {
        const auto i = 2U * pair;
        const auto ai = std::uint32_t{test.a[i]} | (std::uint32_t{test.a[i + 1U]} << 16U);
        const auto bi = std::uint32_t{test.b[i]} | (std::uint32_t{test.b[i + 1U]} << 16U);
        float out;
        asm volatile("v_dot2_f32_bf16 %0, %1, %2, %3" : "=v"(out) : "v"(ai), "v"(bi), "v"(sum));
        return out;
    };
    float ascending = c, descending = c;
#pragma unroll
    for (unsigned i = 0U; i < 8U; ++i) {
        ascending = dot(i, ascending);
        descending = dot(7U - i, descending);
    }
    if (threadIdx.x == 0U)
        results[blockIdx.x] = {__builtin_bit_cast(std::uint32_t, matrix[0]),
                               __builtin_bit_cast(std::uint32_t, ascending),
                               __builtin_bit_cast(std::uint32_t, descending)};
#else
    (void)cases;
    (void)results;
#endif
}

int test_dot2_wmma() {
    if (!gm::register_wmma::sparse_device()) {
        std::fputs("DOT2/WMMA fixture requires gfx1151 wave32\n", stderr);
        return 2;
    }
    std::vector<Dot2Input> cases;
    Dot2Input base{};
    std::ranges::fill(base.a, 0x3f80U);
    std::ranges::fill(base.b, 0x3f80U);
    base.c = 0x3f800000U;
    cases.push_back(base);
    // Rotate the cancellation/tie sequence through all K slots so the
    // observation does not assume an undocumented pair traversal.
    for (const std::uint32_t c : {0U, 0x3f800000U, 0x4b800000U, 0x00000001U}) {
        for (unsigned k = 0U; k < 16U; ++k) {
            Dot2Input test{};
            std::ranges::fill(test.b, 0x3f80U);
            test.a[k] = 0x4b80U;
            test.a[(k + 1U) % 16U] = 0x3f80U;
            test.a[(k + 2U) % 16U] = 0xcb80U;
            test.a[(k + 3U) % 16U] = 0x3f80U;
            test.c = c;
            cases.push_back(test);
        }
    }
    const auto denorm_start = cases.size();
    constexpr std::array<std::uint16_t, 9> small{
        0x0000U, 0x8000U, 0x0001U, 0x007fU, 0x8001U, 0x807fU, 0x0080U, 0x8080U, 0x3f80U};
    constexpr std::array<std::uint16_t, 6> factor{0x0001U, 0x0080U, 0x3f00U, 0x3f80U, 0xbf80U, 0x4380U};
    for (auto a : small)
        for (auto b : factor)
            for (const std::uint32_t c : {0U, 0x80000000U, 1U, 0x007fffffU, 0x00800000U, 0x807fffffU})
                for (unsigned k : {0U, 1U, 7U, 14U, 15U}) {
                    Dot2Input test{};
                    test.a[k] = a;
                    test.b[k] = b;
                    test.c = c;
                    cases.push_back(test);
                }
    const auto random_start = cases.size();
    std::mt19937 rng(1459U);
    for (unsigned n = 0U; n < 2048U; ++n) {
        Dot2Input test{};
        for (unsigned k = 0U; k < 16U; ++k) {
            const auto normal = [&] {
                return static_cast<std::uint16_t>((rng() & 0x807fU) | ((100U + rng() % 54U) << 7U));
            };
            test.a[k] = normal();
            test.b[k] = normal();
        }
        test.c = (n % 2U == 0U) ? 0U : 0x3f800000U;
        cases.push_back(test);
    }
    Device<Dot2Input> input(cases.size());
    Device<Dot2Result> output(cases.size());
    input.upload(cases);
    hipLaunchKernelGGL(compare_dot2_wmma, dim3(static_cast<unsigned>(cases.size())), dim3(32U), 0, nullptr,
                       input.data(), output.data());
    check(hipGetLastError(), "DOT2/WMMA kernel");
    const auto actual = output.download(cases.size());
    constexpr std::uint32_t seventeen = 0x41880000U;
    require(actual[0].wmma == seventeen && actual[0].ascending == seventeen && actual[0].descending == seventeen,
            "DOT2/WMMA exact sanity case", 1U, 0U);
    const auto tally = [&](const char* group, std::size_t first, std::size_t end) {
        unsigned different[2]{};
        for (auto i = first; i < end; ++i) {
            const auto& r = actual[i];
            different[0] += r.wmma != r.ascending;
            different[1] += r.wmma != r.descending;
        }
        std::printf("DOT2/WMMA %-12s n=%zu ascending_diff=%u descending_diff=%u\n",
                    group, end - first, different[0], different[1]);
        for (auto i = first; i < end; ++i) {
            const auto& r = actual[i];
            if (r.wmma == r.ascending && r.wmma == r.descending) continue;
            std::printf("  first case=%zu C=%08x WMMA=%08x asc=%08x desc=%08x\n",
                        i, cases[i].c, r.wmma, r.ascending, r.descending);
            for (unsigned k = 0U; k < 16U; ++k)
                std::printf(" %04x*%04x", static_cast<unsigned>(cases[i].a[k]), static_cast<unsigned>(cases[i].b[k]));
            std::puts("");
            break;
        }
    };
    tally("cancellation", 1U, denorm_start);
    tally("denormal", denorm_start, random_start);
    tally("finite", random_start, cases.size());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--wmma-dot2") == 0) return test_dot2_wmma();
    const bool prefill_splits = argc > 1 && std::strcmp(argv[1], "--prefill-splits") == 0;
    if (gm::register_wmma::short_wmma_enabled() && gm::register_wmma::sparse_device()) {
        test_packed_down_image(32U);
        test_packed_down_image(33U);
    }
    std::mt19937 rng(20261202U);
    const Fixture fixture;
    if (argc > 1 && std::strcmp(argv[1], "--stamp-chain") == 0) {
        for (const bool cold : {false, true}) {
            fixture.stamp_chain(strix::moe_core::RouteProjection::wave_per_expert, "wave-per-expert", cold);
            fixture.stamp_chain(strix::moe_core::RouteProjection::cta_per_expert, "cta-per-expert", cold);
        }
        return 0;
    }
    fixture.check_fused_router();
    test<packed::MatrixFormat::nvfp4>(fixture, rng, prefill_splits);
    test<packed::MatrixFormat::mxfp8>(fixture, rng, prefill_splits);
}
