// Decode lanes of the shared prepared BF16 flash (attn_core::dense::append_prepared_bf16_lanes) == one
// append_prepared_bf16<Policy, true> per lane, bitwise: attention output, both caches and the failure word, for cohorts
// of 1, 3, 16 and 20 lanes (two launches) at mixed positions (one split .. 16 splits, full cache and sliding ring).
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "attn_core/prepared_bf16_blocks.hpp"
#include "attn_core/prepared_bf16_cohort.hpp"

#include <hip/hip_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace dense = strix::attn_core::dense;

namespace {

constexpr unsigned kDim = 128U, kKvHeads = 8U, kGroup = 3U, kHeads = kKvHeads * kGroup, kExtent = 64U;
constexpr unsigned kWidth = kKvHeads * kDim;

struct Policy : dense::PreparedBf16Policy<kDim, kGroup, true, true> {
    static constexpr float kScaleLog2 = 0.08838834764831845F * 1.4426950408889634F;
};

#define HIP_OK(expr)                                                                       \
    do {                                                                                   \
        const hipError_t status_ = (expr);                                                 \
        if (status_ != hipSuccess) {                                                       \
            std::printf("FAIL %s: %s\n", #expr, hipGetErrorString(status_));              \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

template <class T>
T* upload(const std::vector<T>& host) {
    T* device = nullptr;
    HIP_OK(hipMalloc(&device, host.size() * sizeof(T)));
    HIP_OK(hipMemcpy(device, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice));
    return device;
}

template <class T>
std::vector<T> download(const T* device, std::size_t count) {
    std::vector<T> host(count);
    HIP_OK(hipMemcpy(host.data(), device, count * sizeof(T), hipMemcpyDeviceToHost));
    return host;
}

std::uint16_t to_bf16(float x) {
    std::uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return static_cast<std::uint16_t>(bits >> 16);
}

struct Lane {
    unsigned position;
    unsigned window;  // 0: full cache; otherwise a wrapped ring of kRing slots
};
constexpr unsigned kRing = 1040U;

// Returns the number of mismatching arrays.
int run_cohort(const std::vector<Lane>& spec, unsigned window, std::mt19937& rng) {
    const auto n = static_cast<unsigned>(spec.size());
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    const auto fill = [&](std::size_t count, float scale) {
        std::vector<float> v(count);
        for (auto& x : v) x = u(rng) * scale;
        return v;
    };
    const auto queries = fill(std::size_t{n} * kHeads * kDim, 1.0F);
    const auto keys = fill(std::size_t{n} * kWidth, 1.0F);
    const auto values = fill(std::size_t{n} * kWidth, 1.0F);
    const auto bias = fill(std::size_t{n} * kHeads * kExtent, 0.5F);
    const auto sinks = fill(std::size_t{n} * kHeads, 0.5F);
    auto* d_queries = upload(queries);
    auto* d_keys = upload(keys);
    auto* d_values = upload(values);
    auto* d_bias = upload(bias);
    auto* d_sinks = upload(sinks);
    std::vector<unsigned> slots(n);
    std::vector<std::vector<std::uint16_t>> caches(2U * n);
    for (unsigned l = 0; l < n; ++l) {
        slots[l] = window == 0U ? spec[l].position + 1U : kRing;
        for (unsigned c = 0; c < 2U; ++c) {
            auto& cache = caches[2U * l + c];
            cache.resize(std::size_t{slots[l]} * kWidth);
            for (auto& b : cache) b = to_bf16(u(rng));
        }
    }
    const std::vector<std::uint16_t> zero_row(kDim, 0U);
    auto* d_zero = upload(zero_row);
    const std::size_t out_floats = std::size_t{n} * kHeads * kDim;
    float* out_ref = nullptr;
    float* out_lanes = nullptr;
    HIP_OK(hipMalloc(&out_ref, out_floats * sizeof(float)));
    HIP_OK(hipMalloc(&out_lanes, out_floats * sizeof(float)));
    HIP_OK(hipMemset(out_ref, 0xff, out_floats * sizeof(float)));
    HIP_OK(hipMemset(out_lanes, 0xff, out_floats * sizeof(float)));
    std::vector<std::uint16_t*> ref_caches(2U * n), lane_caches(2U * n);
    for (std::size_t i = 0; i < caches.size(); ++i) {
        ref_caches[i] = upload(caches[i]);
        lane_caches[i] = upload(caches[i]);
    }
    const std::size_t ws_floats = dense::key_split_workspace_floats(16U, kHeads, kDim);
    float* workspace = nullptr;
    HIP_OK(hipMalloc(&workspace, ws_floats * sizeof(float)));
    std::vector<unsigned> zero_flags(2U, 0U);
    unsigned* flags = upload(zero_flags);

    // Reference: the incumbent one-lane append per lane, serially.
    for (unsigned l = 0; l < n; ++l) {
        const strix::attn_core::PreparedGqaAttentionRows rows{
            d_queries + std::size_t{l} * kHeads * kDim, d_keys + std::size_t{l} * kWidth,
            d_values + std::size_t{l} * kWidth, d_bias + std::size_t{l} * kHeads * kExtent,
            d_sinks + std::size_t{l} * kHeads, out_ref + std::size_t{l} * kHeads * kDim, spec[l].position, 1U};
        const dense::PreparedBf16Cache cache{ref_caches[2U * l], ref_caches[2U * l + 1U], d_zero, slots[l],
                                             window != 0U};
        const unsigned splits = dense::small_row_key_splits(spec[l].position, 1U, window);
        const auto ws = splits > 1U ? std::span<float>(workspace, ws_floats) : std::span<float>{};
        HIP_OK((dense::append_prepared_bf16<Policy, true>(kKvHeads, window, kExtent, rows, cache, flags, nullptr, ws,
                                                          splits)));
    }
    // Lanes: one store / flash / combine per 16 lanes.
    std::vector<dense::PreparedBf16Lane> lanes(n);
    for (unsigned l = 0; l < n; ++l)
        lanes[l] = {lane_caches[2U * l], lane_caches[2U * l + 1U], spec[l].position, slots[l], window != 0U ? 1U : 0U};
    const strix::attn_core::PreparedGqaAttentionRows image{d_queries, d_keys, d_values, d_bias, d_sinks, out_lanes, 0U, n};
    HIP_OK(dense::append_prepared_bf16_lanes<Policy>(kKvHeads, window, kExtent, image, lanes, d_zero, flags + 1,
                                                     nullptr, std::span<float>(workspace, ws_floats)));
    HIP_OK(hipDeviceSynchronize());

    int bad = 0;
    const auto a = download(out_ref, out_floats);
    const auto b = download(out_lanes, out_floats);
    if (std::memcmp(a.data(), b.data(), out_floats * sizeof(float)) != 0) {
        std::printf("  output differs (lanes %u, window %u)\n", n, window);
        ++bad;
    }
    for (std::size_t i = 0; i < caches.size(); ++i) {
        const auto x = download(ref_caches[i], caches[i].size());
        const auto y = download(lane_caches[i], caches[i].size());
        if (x != y) {
            std::printf("  cache %zu differs\n", i);
            ++bad;
        }
        HIP_OK(hipFree(ref_caches[i]));
        HIP_OK(hipFree(lane_caches[i]));
    }
    const auto f = download(flags, 2U);
    if (f[0] != f[1]) {
        std::printf("  failure word %u vs %u\n", f[0], f[1]);
        ++bad;
    }
    for (void* p : {static_cast<void*>(d_queries), static_cast<void*>(d_keys), static_cast<void*>(d_values),
                    static_cast<void*>(d_bias), static_cast<void*>(d_sinks), static_cast<void*>(d_zero),
                    static_cast<void*>(out_ref), static_cast<void*>(out_lanes), static_cast<void*>(workspace),
                    static_cast<void*>(flags)})
        HIP_OK(hipFree(p));
    std::printf("lanes %2u window %4u: %s\n", n, window, bad == 0 ? "BIT-IDENTICAL" : "DIFFER");
    return bad;
}

// One sequence's two rows on one linear cache of 8 slots. The image position is zero (unused): every lane is admitted
// at its own position. Positions 6, 7 (last valid slot) run and write slots 6 and 7; positions 7, 8 (first invalid
// slot) are refused before any store, and the slot past the allocation (a guard slot here) stays untouched.
int shared_linear_cache_bounds() {
    constexpr unsigned kSlots = 8U;
    const std::vector<float> queries(std::size_t{2U} * kHeads * kDim, 0.25F), bias(std::size_t{2U} * kHeads * kExtent, 0.0F),
        sinks(std::size_t{2U} * kHeads, 0.0F);
    const std::vector<float> kv(std::size_t{2U} * kWidth, 0.5F);
    const std::vector<std::uint16_t> zero_row(kDim, 0U);
    const std::uint16_t guard = to_bf16(-3.0F);
    int bad = 0;
    for (const unsigned first : {6U, 7U}) {
        const bool admitted = first == 6U;
        const std::vector<std::uint16_t> cache((kSlots + 1U) * kWidth, guard);
        auto* d_keys_cache = upload(cache);
        auto* d_values_cache = upload(cache);
        auto* d_queries = upload(queries);
        auto* d_keys = upload(kv);
        auto* d_values = upload(kv);
        auto* d_bias = upload(bias);
        auto* d_sinks = upload(sinks);
        auto* d_zero = upload(zero_row);
        float* out = nullptr;
        HIP_OK(hipMalloc(&out, queries.size() * sizeof(float)));
        const std::size_t ws_floats = dense::key_split_workspace_floats(16U, kHeads, kDim);
        float* workspace = nullptr;
        HIP_OK(hipMalloc(&workspace, ws_floats * sizeof(float)));
        unsigned* flags = upload(std::vector<unsigned>(1U, 0U));
        const std::vector<dense::PreparedBf16Lane> lanes{{d_keys_cache, d_values_cache, first, kSlots, 0U},
                                                         {d_keys_cache, d_values_cache, first + 1U, kSlots, 0U}};
        const strix::attn_core::PreparedGqaAttentionRows image{d_queries, d_keys, d_values, d_bias, d_sinks, out, 0U, 2U};
        const auto status = dense::append_prepared_bf16_lanes<Policy>(kKvHeads, 0U, kExtent, image, lanes, d_zero, flags,
                                                                      nullptr, std::span<float>(workspace, ws_floats));
        HIP_OK(hipDeviceSynchronize());
        const auto after = download(d_keys_cache, cache.size());
        const auto slot_untouched = [&](unsigned slot) {
            for (unsigned i = 0; i < kWidth; ++i)
                if (after[std::size_t{slot} * kWidth + i] != guard) return false;
            return true;
        };
        const bool ok = admitted ? status == hipSuccess && !slot_untouched(first) && !slot_untouched(first + 1U) &&
                                     slot_untouched(kSlots)
                                 : status == hipErrorInvalidValue && slot_untouched(kSlots) && slot_untouched(first);
        if (!ok) {
            std::printf("  shared linear cache, first position %u: status %d\n", first, static_cast<int>(status));
            ++bad;
        }
        for (void* q : {static_cast<void*>(d_keys_cache), static_cast<void*>(d_values_cache), static_cast<void*>(d_queries),
                        static_cast<void*>(d_keys), static_cast<void*>(d_values), static_cast<void*>(d_bias),
                        static_cast<void*>(d_sinks), static_cast<void*>(d_zero), static_cast<void*>(out),
                        static_cast<void*>(workspace), static_cast<void*>(flags)})
            HIP_OK(hipFree(q));
    }
    std::printf("shared linear cache bounds: %s\n", bad == 0 ? "ok" : "FAIL");
    return bad;
}


int shared_tiles(unsigned first, unsigned rows, unsigned window, unsigned page_rows, std::mt19937& rng,
                 bool benchmark = false) {
    namespace kv_pages = strix::attn::kv_pages;
    const bool wrapped = window != 0U;
    const unsigned end = first + rows, slots = wrapped ? kRing : end;
    const unsigned lo = strix::attn_core::mask::window_lo(first, window);
    const unsigned first_page = lo / page_rows;
    const unsigned pages = (end - 1U) / page_rows - first_page + 1U;
    std::vector<std::uint32_t> directory(pages);
    for (unsigned i = 0; i < pages; ++i) directory[i] = pages - i;
    strix::lowprec::KvQRowSelection selection{};
    selection.pages = directory.data();
    selection.page_rows = page_rows;
    selection.page_count = pages;
    selection.first_page = first_page;
    selection.physical_rows = std::size_t(pages + 1U) * page_rows;

    std::vector<void*> buffers;
    const auto put = [&]<typename T>(const std::vector<T>& host) {
        auto* ptr = upload(host);
        buffers.push_back(ptr);
        return ptr;
    };
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    const auto input = [&](std::size_t size) {
        std::vector<float> host(size);
        for (auto& value : host) value = u(rng);
        return put(host);
    };
    const std::size_t out_size = std::size_t(rows) * kHeads * kDim;
    const auto* q = input(out_size);
    const auto* k = input(std::size_t(rows) * kWidth);
    const auto* v = input(std::size_t(rows) * kWidth);
    const auto* bias = input(std::size_t(rows) * kHeads * kExtent);
    const auto* sinks = input(std::size_t(rows) * kHeads);
    const auto* zero = put(std::vector<std::uint16_t>(kDim, 0U));
    auto* flags = put(std::vector<unsigned>(4U, 0U));
    auto* out_ref = put(std::vector<float>(out_size));
    auto* out_shared = put(std::vector<float>(out_size));
    auto* out_paged = put(std::vector<float>(out_size));
    auto* out_step = put(std::vector<float>(out_size));
    const auto ws_size = dense::key_split_workspace_floats(rows, kHeads, kDim);
    const auto ws = std::span<float>(put(std::vector<float>(ws_size)), ws_size);

    std::array<std::uint16_t*, 2> serial{}, cohort{}, slab{}, step_cache{};
    std::array<std::vector<std::uint16_t>, 2> slab_image;
    for (unsigned plane = 0; plane < 2U; ++plane) {
        std::vector<std::uint16_t> cache(std::size_t(slots) * kWidth);
        for (auto& x : cache) x = to_bf16(u(rng));
        serial[plane] = put(cache);
        cohort[plane] = put(cache);
        step_cache[plane] = put(cache);
        auto& paged = slab_image[plane];
        paged.resize(selection.physical_rows * kWidth, to_bf16(-3.0F));
        for (unsigned p = lo; p < end; ++p) {
            const auto physical_page = directory[p / page_rows - first_page];
            const auto physical_row = std::size_t(physical_page) * page_rows + p % page_rows;
            const auto slot = wrapped ? p % slots : p;
            for (unsigned head = 0; head < kKvHeads; ++head) {
                const auto src = std::size_t(slot) * kWidth + head * kDim;
                const auto dst = (head * selection.physical_rows + physical_row) * kDim;
                std::memcpy(paged.data() + dst, cache.data() + src, kDim * sizeof(std::uint16_t));
            }
        }
        slab[plane] = put(paged);
    }
    auto device_selection = selection;
    device_selection.pages = put(directory);

    const dense::PreparedBf16Cache serial_cache{serial[0], serial[1], zero, slots, wrapped};
    const dense::PreparedBf16Cache cohort_cache{cohort[0], cohort[1], zero, slots, wrapped};
    const dense::PreparedBf16Cache page_cache{slab[0], slab[1], zero, end, false};
    const strix::attn_core::PreparedGqaAttentionRows image{q, k, v, bias, sinks, out_shared, first, rows};
    auto page_image = image;
    page_image.output = out_paged;
    const auto run_serial = [&](const dense::PreparedBf16Cache& cache) {
        for (unsigned row = 0; row < rows; ++row) {
            const auto offset = std::size_t(row) * kHeads * kDim;
            const strix::attn_core::PreparedGqaAttentionRows single{
                q + offset, k + std::size_t(row) * kWidth, v + std::size_t(row) * kWidth,
                bias + std::size_t(row) * kHeads * kExtent, sinks + std::size_t(row) * kHeads, out_ref + offset,
                first + row, 1U};
            HIP_OK((dense::append_prepared_bf16<Policy, true>(kKvHeads, window, kExtent, single, cache,
                     flags, nullptr, ws, dense::lane_key_splits(first + row, window))));
        }
    };
    const auto run_shared = [&](const dense::PreparedBf16Cache& cache) {
        HIP_OK((dense::append_prepared_bf16_cohort<Policy, true>(kKvHeads, window, kExtent, image, cache,
                                                                flags + 1, nullptr, ws)));
    };
    run_serial(serial_cache);
    run_shared(cohort_cache);
    HIP_OK((dense::append_prepared_bf16_cohort<Policy, true, true>(kKvHeads, window, kExtent, page_image, page_cache,
               flags + 2, nullptr, ws, {slab[0], slab[1], device_selection})));

    std::vector<std::uint32_t> positions(rows);
    for (unsigned row = 0U; row < rows; ++row) positions[row] = first + row;
    const auto* slots_on_device = put(std::vector<std::uint32_t>(rows, 0U));
    const auto* writes = put(std::vector<std::uint32_t>(rows, strix::state::kLaneWrites));
    const auto* entries = put(std::vector<strix::state::SlotEntry>{
        {reinterpret_cast<std::uintptr_t>(step_cache[0]), 0U, 0U, slots, 0U},
        {reinterpret_cast<std::uintptr_t>(step_cache[1]), 0U, 0U, slots, 0U}});
    const dense::PreparedBf16StepLanes step{{put(positions), slots_on_device, writes, entries, 1U, 1U, rows},
        {0U, 0U}, {1U, 0U}, slots, wrapped};
    auto step_image = image;
    step_image.output = out_step;
    HIP_OK(dense::append_prepared_bf16_step_lanes<Policy>(kKvHeads, window, kExtent, step_image, step, zero,
        flags + 3, nullptr, ws, dense::lane_key_splits(end - 1U, window)));

    const auto expected = download(out_ref, out_size);
    const auto actual = download(out_shared, out_size);
    const auto actual_pages = download(out_paged, out_size);
    const auto actual_step = download(out_step, out_size);
    // Both head ranges see the full ring pitch. A lane still appends
    // every KV cell. A split must not change its own-row key partition.
    constexpr auto band = kHeads * kDim / 2U;
    bool ranges = true;
    for (unsigned rank = 0; rank < 2U; ++rank) {
        const dense::PreparedHeadRange part{rank * kKvHeads / 2U, kKvHeads / 2U};
        HIP_OK(dense::append_prepared_bf16_step_lanes<Policy>(kKvHeads, window, kExtent, step_image, step, zero,
            flags + 3, nullptr, ws, dense::lane_key_splits(end - 1U, window), {}, true, part));
        const auto half = download(out_step, out_size);
        for (unsigned row = 0; row < rows; ++row) {
            const auto begin = (2U * row + rank) * band;
            ranges &= std::memcmp(half.data() + begin, expected.data() + begin, band * sizeof(float)) == 0;
        }
    }

    // Repeat the final position with a real device cursor, using the
    // gated one-row flash and its in-flash split counters.
    const auto position = put(std::vector<unsigned>{end - 1U});
    auto* tickets = put(std::vector<unsigned>(kKvHeads));
    auto last = step_image;
    last.first_position = end - 1U;
    last.count = 1U;
    last.queries += (rows - 1U) * kHeads * kDim;
    last.relative_logits += (rows - 1U) * kHeads * kExtent;
    last.sinks += (rows - 1U) * kHeads;
    const auto gated = [&](dense::PreparedHeadRange groups) {
        HIP_OK(hipMemset(out_shared, 0xff, kHeads * kDim * sizeof(float)));
        dense::PreparedBf16StepEpilogue epilogue{last.queries, out_shared, tickets};
        epilogue.groups = groups;
        HIP_OK((dense::append_prepared_bf16<Policy, true>(kKvHeads, window, kExtent, last, serial_cache,
            flags, nullptr, ws, dense::lane_key_splits(end - 1U, window), position, true, {}, &epilogue)));
        ranges &= epilogue.gated_written;
        return download(out_shared, kHeads * kDim);
    };
    const auto full = gated({});
    for (unsigned rank = 0; rank < 2U; ++rank) {
        const auto half = gated({rank * kKvHeads / 2U, kKvHeads / 2U});
        const auto begin = rank * band;
        ranges &= std::memcmp(half.data() + begin, full.data() + begin, band * sizeof(float)) == 0;
    }
    const auto result_flags = download(flags, 4U);
    const std::size_t bytes = out_size * sizeof(float);
    bool same = ranges && std::memcmp(expected.data(), actual.data(), bytes) == 0 &&
                std::memcmp(expected.data(), actual_pages.data(), bytes) == 0 &&
                std::memcmp(expected.data(), actual_step.data(), bytes) == 0 &&
                result_flags == std::vector<unsigned>(4U, 0U);
    for (unsigned plane = 0; plane < 2U; ++plane) {
        const auto expected_cache = download(serial[plane], std::size_t(slots) * kWidth);
        same &= expected_cache == download(cohort[plane], expected_cache.size());
        same &= expected_cache == download(step_cache[plane], expected_cache.size());
        auto& expected_slab = slab_image[plane];
        for (unsigned pos = first; pos < end; ++pos)
            for (unsigned head = 0; head < kKvHeads; ++head) {
                const auto slot = wrapped ? pos % slots : pos;
                const auto src = std::size_t(slot) * kWidth + head * kDim;
                const auto dst = kv_pages::bf16_offset(selection, pos, head, kDim);
                std::memcpy(expected_slab.data() + dst, expected_cache.data() + src, kDim * sizeof(std::uint16_t));
            }
        same &= expected_slab == download(slab[plane], expected_slab.size());
    }
    std::printf("shared_kv rows=%u first=%u window=%u page=%u %s\n",
                rows, first, window, page_rows, same ? "BIT-IDENTICAL" : "DIFFER");
    if (same && benchmark) {
        hipEvent_t start{}, stop{};
        HIP_OK(hipEventCreate(&start));
        HIP_OK(hipEventCreate(&stop));
        constexpr unsigned runs = 32U;
        const auto sample = [&](const auto& run) {
            HIP_OK(hipEventRecord(start, nullptr));
            for (unsigned i = 0; i < runs; ++i) run();
            HIP_OK(hipEventRecord(stop, nullptr));
            HIP_OK(hipEventSynchronize(stop));
            float ms = 0.0F;
            HIP_OK(hipEventElapsedTime(&ms, start, stop));
            return 1000.0F * ms / static_cast<float>(runs);
        };
        const auto measure = [&](unsigned lanes, const auto& arm_a, const auto& arm_b) {
            const float a0 = sample(arm_a);
            const float b0 = sample(arm_b);
            const float b1 = sample(arm_b);
            const float a1 = sample(arm_a);
            std::printf("shared_kv_perf lanes=%u rows=%u first=%u window=%u repeat=%u A0_us=%.3f B0_us=%.3f "
                        "B1_us=%.3f A1_us=%.3f\n", lanes, rows, first, window, runs,
                        static_cast<double>(a0), static_cast<double>(b0), static_cast<double>(b1), static_cast<double>(a1));
        };
        measure(1U, [&] { run_serial(serial_cache); }, [&] { run_shared(cohort_cache); });
        constexpr unsigned lanes = 8U;
        std::array<dense::PreparedBf16Cache, lanes> baseline{}, shared{};
        const auto keys = download(serial[0], std::size_t(slots) * kWidth);
        const auto values = download(serial[1], std::size_t(slots) * kWidth);
        for (unsigned lane = 0; lane < lanes; ++lane) {
            baseline[lane] = {put(keys), put(values), zero, slots, wrapped};
            shared[lane] = {put(keys), put(values), zero, slots, wrapped};
        }
        const auto cohort_a = [&] { for (const auto& cache : baseline) run_serial(cache); };
        const auto cohort_b = [&] { for (const auto& cache : shared) run_shared(cache); };
        cohort_a();
        cohort_b();
        measure(lanes, cohort_a, cohort_b);
        HIP_OK(hipEventDestroy(start));
        HIP_OK(hipEventDestroy(stop));
    }
    for (void* ptr : buffers) HIP_OK(hipFree(ptr));
    return same ? 0 : 1;
}

template <bool RowWindow>
struct BlockPolicy : dense::PreparedBf16Policy<kDim, kGroup, false, false, 1U, 16U, true, false, RowWindow> {
    static constexpr float kScaleLog2 = Policy::kScaleLog2;
};

template <bool RowWindow>
int block_cohort(unsigned count, unsigned rows, std::mt19937& rng) {
    constexpr unsigned window = 64U;
    const unsigned slots = window + rows;
    const auto query_width = std::size_t{kHeads} * kDim;
    const auto size = count * rows * query_width;
    std::uniform_real_distribution<float> random(-1.0F, 1.0F);
    std::vector<float> q(size);
    for (auto& x : q) x = random(rng);
    auto* queries = upload(q);
    auto* out_ref = upload(std::vector<float>(size, 0.0F));
    auto* out_batch = upload(std::vector<float>(size, -1.0F));
    auto* padding = upload(std::vector<std::uint16_t>(kDim, 0U));
    auto* flags = upload(std::vector<unsigned>(2U, 0U));
    std::vector<dense::PreparedBf16Lane> lanes;
    for (unsigned lane = 0U; lane < count; ++lane) {
        const auto first = slots - 2U + 7U * lane;
        std::vector<std::uint16_t> image(std::size_t{slots} * kWidth);
        for (auto& value : image) value = to_bf16(random(rng));
        auto* keys = upload(image);
        for (auto& value : image) value = to_bf16(random(rng));
        auto* values = upload(image);
        lanes.push_back({keys, values, first, slots, 1U});
        const auto offset = lane * rows * query_width;
        const dense::PreparedBf16Args args{queries + offset, out_ref + offset, keys, values, padding, flags,
            rows, kKvHeads, first, window, slots, true, {}, {}};
        HIP_OK(dense::launch_prepared_bf16<BlockPolicy<RowWindow>>(args, nullptr));
    }
    const dense::PreparedBf16Args args{queries, out_batch, nullptr, nullptr, padding, flags + 1U,
        rows, kKvHeads, 0U, window, 0U, true, {}, {}};
    HIP_OK(dense::launch_prepared_bf16_blocks<BlockPolicy<RowWindow>>(args, lanes, nullptr));
    HIP_OK(hipDeviceSynchronize());
    const auto reference = download(out_ref, size);
    const auto batched = download(out_batch, size);
    const bool match = std::memcmp(reference.data(), batched.data(), size * sizeof(float)) == 0 &&
                       download(flags, 2U) == std::vector<unsigned>{0U, 0U};
    for (const auto& lane : lanes) {
        HIP_OK(hipFree(lane.keys));
        HIP_OK(hipFree(lane.values));
    }
    HIP_OK(hipFree(queries));
    HIP_OK(hipFree(out_ref));
    HIP_OK(hipFree(out_batch));
    HIP_OK(hipFree(padding));
    HIP_OK(hipFree(flags));
    std::printf("prepared_bf16_blocks count=%u rows=%u row_window=%u %s\n", count, rows,
                static_cast<unsigned>(RowWindow), match ? "PASS" : "FAIL");
    return match ? 0 : 1;
}

int padded_paged_step() {
    using Paged = dense::PreparedPagedRowPolicy<Policy, strix::kv::Form::bf16>;
    constexpr unsigned width = kHeads * kDim, window = 1024U;
    auto* out = upload(std::vector<float>(width, 1.0F));
    auto* position_and_slot = upload(std::vector<std::uint32_t>{UINT32_MAX});
    auto* flags = upload(std::vector<std::uint32_t>(2U, 0U));
    auto* zero = upload(std::vector<std::uint16_t>(kDim, 0U));
    const auto size = dense::lane_workspace_floats(kHeads, kDim);
    auto* ws = upload(std::vector<float>(size, 0.0F));
    // The disabled lane names no valid slot. Only its output is writable.
    dense::PreparedPagedStepLanes lanes{};
    lanes.view = {position_and_slot, position_and_slot, flags, nullptr, 1U, 0U, 1U};
    lanes.cache_slots = kRing;
    lanes.wrapped = true;
    const strix::attn_core::PreparedGqaAttentionRows image{out, out, out, nullptr, nullptr, out, 0U, 1U};
    HIP_OK(dense::append_prepared_bf16_step_lanes<Paged>(kKvHeads, window, kExtent, image, lanes, zero,
        flags + 1U, nullptr, std::span<float>(ws, size)));
    const auto actual = download(out, width);
    const auto status = download(flags, 2U);
    const auto expected = std::vector<float>(width, 0.0F);
    const bool same = std::memcmp(actual.data(), expected.data(), width * sizeof(float)) == 0 && status[1] == 0U;
    HIP_OK(hipFree(out));
    HIP_OK(hipFree(position_and_slot));
    HIP_OK(hipFree(flags));
    HIP_OK(hipFree(zero));
    HIP_OK(hipFree(ws));
    return same ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    const bool benchmark = argc == 2 && std::strcmp(argv[1], "--bench-shared-kv") == 0;
    if (argc != 1 && !benchmark) return 2;
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
        std::printf("SKIP: no HIP device\n");
        return 77;
    }
    std::mt19937 rng(1122U);
    int bad = 0;
    // Full cache: 1 split (< 128 keys) up to 16 splits (>= 1921 keys).
    bad += run_cohort({{77U, 0U}}, 0U, rng);
    bad += run_cohort({{5U, 0U}, {300U, 0U}, {2500U, 0U}}, 0U, rng);
    std::vector<Lane> wide, wider;
    for (unsigned l = 0; l < 16U; ++l) wide.push_back({40U + 131U * l, 0U});
    for (unsigned l = 0; l < 20U; ++l) wider.push_back({200U + 97U * l, 0U});
    bad += run_cohort(wide, 0U, rng);
    bad += run_cohort(wider, 0U, rng);
    // Sliding ring of 1024 (wrapped slots), positions before and past the wrap.
    std::vector<Lane> ring;
    for (unsigned l = 0; l < 6U; ++l) ring.push_back({100U + 700U * l, 1024U});
    bad += run_cohort(ring, 1024U, rng);
    bad += block_cohort<false>(1U, 8U, rng);
    bad += block_cohort<true>(17U, 8U, rng);
    bad += block_cohort<false>(17U, 33U, rng);
    bad += block_cohort<true>(17U, 33U, rng);
    bad += shared_linear_cache_bounds();
    bad += padded_paged_step();
    bad += shared_tiles(15U, 1U, 0U, 16U, rng);
    bad += shared_tiles(126U, 5U, 0U, 16U, rng);
    bad += shared_tiles(2059U, 8U, 0U, 64U, rng);
    bad += shared_tiles(1037U, 8U, 1024U, 16U, rng);

    bad += shared_tiles(2493U, 5U, 0U, 64U, rng, benchmark);
    bad += shared_tiles(2510U, 5U, 1024U, 64U, rng, benchmark);
    std::printf("prepared_bf16_lanes: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
