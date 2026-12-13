// No-model HIP fixture: the shortlist head's device path (shortlist::GatherTailRows over the packed tail image, the
// top-k epilogue kernel with the scalar reference scorer, the segment merge) equals the same functors run on the host
// bit for bit: ids, value bits, tie order and the failure word, for every k in 1..kMaxTopK, one and several segments,
// a dynamic table that is partly empty, refilled and evicted, and a non-finite score. The device writes no logit
// plane: its only outputs are the [rows][segments][k] lists.
// --bench VOCAB HIDDEN ROWS K times one pass of the scalar reference form (us per call, no model).
#include <hip/hip_runtime.h>

#include "spec/dflash/shortlist_head_kernel.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace {
namespace sl = strix::spec::dflash::shortlist;
namespace row_ops = strix::spec::dflash::row_ops;

int failures = 0;
void expect(bool ok, const char* what, unsigned a = 0U, unsigned b = 0U) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s (%u %u)\n", what, a, b);
        ++failures;
    }
}
void hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error %s: %s\n", what, hipGetErrorString(e));
        std::exit(2);
    }
}

template <class F>
__global__ void each(std::size_t count, F f) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i < count) f(i);
}
template <class F>
void run(std::size_t count, F f) {
    if (count == 0U) return;
    each<<<static_cast<unsigned>((count + 255U) / 256U), 256>>>(count, f);
    hip_ok(hipGetLastError(), "element launch");
}

template <class T>
T* upload(const std::vector<T>& host) {
    T* device = nullptr;
    hip_ok(hipMalloc(&device, (host.empty() ? 1U : host.size()) * sizeof(T)), "malloc");
    if (!host.empty()) hip_ok(hipMemcpy(device, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
    return device;
}
template <class T>
std::vector<T> download(const T* device, std::size_t count) {
    std::vector<T> host(count);
    hip_ok(hipMemcpy(host.data(), device, count * sizeof(T), hipMemcpyDeviceToHost), "download");
    return host;
}

sl::Geometry geometry(std::uint32_t vocab, std::uint32_t static_rows, std::uint32_t dynamic_rows) {
    sl::Geometry g;
    g.vocab = vocab;
    g.static_rows = static_rows;
    g.dynamic_rows = dynamic_rows;
    g.control[0] = {vocab - 37U, vocab};
    g.control_ranges = 1U;
    return g;
}

// Host and device copies of one head image.
struct Fixture {
    sl::Geometry g;
    unsigned hidden;
    std::vector<std::uint16_t> table, tail_rows;  // tail image: the control rows, then the dynamic slots
    std::vector<std::uint32_t> tail_ids;
    std::uint16_t *d_table = nullptr, *d_tail_rows = nullptr;
    std::uint32_t* d_tail_ids = nullptr;

    Fixture(const sl::Geometry& geo, unsigned width, std::uint32_t seed, bool ties)
        : g(geo), hidden(width), table(std::size_t{geo.vocab} * width),
          tail_rows(std::size_t{geo.tail_rows()} * width, std::uint16_t{0x7fc0U}),
          tail_ids(geo.tail_rows(), sl::kNoToken) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal(0.0F, 1.0F);
        for (auto& w : table) w = strix::attn::cache_rows::encode(normal(rng));
        if (ties)  // every fourth id repeats its neighbour's row: equal scores, the lower id wins
            for (std::uint32_t id = 4U; id < g.vocab; id += 4U)
                std::memcpy(&table[std::size_t{id} * width], &table[std::size_t{id - 1U} * width],
                            width * sizeof(std::uint16_t));
        d_table = upload(table);
        d_tail_rows = upload(tail_rows);
        d_tail_ids = upload(tail_ids);
        // The control rows are gathered once, when the image is built.
        std::vector<sl::TailUpdate> control;
        sl::control_updates(g, control);
        apply(control);
    }
    ~Fixture() {
        (void)hipFree(d_table);
        (void)hipFree(d_tail_rows);
        (void)hipFree(d_tail_ids);
    }
    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;

    [[nodiscard]] sl::Image host_image() const {
        return {g, table.data(), tail_rows.data(), tail_ids.data(), hidden};
    }
    [[nodiscard]] sl::Image device_image() const { return {g, d_table, d_tail_rows, d_tail_ids, hidden}; }

    // Tail rows into both images, with the same functor.
    void apply(const std::vector<sl::TailUpdate>& updates) {
        if (updates.empty()) return;
        const sl::GatherTailRows host{updates.data(), table.data(), tail_rows.data(), tail_ids.data(), hidden};
        for (std::size_t i = 0U; i < updates.size() * hidden; ++i) host(i);
        auto* d_updates = upload(updates);
        run(updates.size() * hidden, sl::GatherTailRows{d_updates, d_table, d_tail_rows, d_tail_ids, hidden});
        hip_ok(hipDeviceSynchronize(), "gather");
        (void)hipFree(d_updates);
    }
    // The table's pending slots, at their tail rows.
    void gather(sl::HotRareTable& hot) {
        std::vector<sl::SlotUpdate> slots;
        (void)hot.drain_updates(slots);
        std::vector<sl::TailUpdate> updates;
        for (const auto& slot : slots) updates.push_back(sl::tail_update(g, slot));
        apply(updates);
    }
    void check_image(const char* what) const {
        const auto ids = download(d_tail_ids, tail_ids.size());
        const auto rows = download(d_tail_rows, tail_rows.size());
        expect(ids == tail_ids, what, 0U);
        bool same = true;
        for (std::size_t row = 0U; row < tail_ids.size(); ++row)
            if (tail_ids[row] != sl::kNoToken)
                same = same && std::memcmp(&rows[row * hidden], &tail_rows[row * hidden],
                                           hidden * sizeof(std::uint16_t)) == 0;
        expect(same, what, 1U);
    }
};

struct Lists {
    std::vector<float> values;
    std::vector<std::uint32_t> ids;
    unsigned failure = 0U;
};
bool same(const Lists& a, const Lists& b) {
    return a.ids == b.ids && a.failure == b.failure &&
           std::memcmp(a.values.data(), b.values.data(), a.values.size() * sizeof(float)) == 0;
}

template <unsigned K>
Lists host_pass(const Fixture& f, const std::vector<float>& h, unsigned rows, unsigned segments) {
    std::vector<float> part_values(std::size_t{rows} * segments * K);
    std::vector<std::uint32_t> part_ids(part_values.size());
    Lists out{std::vector<float>(std::size_t{rows} * K), std::vector<std::uint32_t>(std::size_t{rows} * K), 0U};
    const sl::FusedTop top = sl::fused_top(f.host_image(), h.data(), segments, part_values.data(), part_ids.data(),
                                           &out.failure);
    std::vector<row_ops::RegTopList<K>> lists(sl::FusedTop::threads);
    for (unsigned row = 0U; row < rows; ++row)
        for (unsigned segment = 0U; segment < segments; ++segment) {
            for (unsigned t = 0U; t < sl::FusedTop::threads; ++t) top.scan(row, segment, t, lists[t]);
            sl::host_tournament(lists.data());
            const auto at = top.out_offset(row, segment, K);
            row_ops::TopOnePass::store(lists[0], part_values.data() + at, part_ids.data() + at);
        }
    const auto merge = top.merge(K, out.values.data(), out.ids.data());
    for (unsigned row = 0U; row < rows; ++row) merge(row);
    return out;
}
template <unsigned... I>
Lists host_pass(std::integer_sequence<unsigned, I...>, unsigned k, const Fixture& f, const std::vector<float>& h,
                unsigned rows, unsigned segments) {
    Lists out;
    (void)((k == I + 1U ? (out = host_pass<I + 1U>(f, h, rows, segments), true) : false) || ...);
    return out;
}

struct DevicePass {
    float *hidden = nullptr, *part_values = nullptr, *values = nullptr;
    float* plane = nullptr;
    std::uint32_t *part_ids = nullptr, *ids = nullptr;
    unsigned* failure = nullptr;
    unsigned rows, segments, k;
    DevicePass(const std::vector<float>& h, unsigned row_count, unsigned segment_count, unsigned top_k,
               unsigned columns = 0U)
        : rows(row_count), segments(segment_count), k(top_k) {
        hidden = upload(h);
        if (columns) plane = upload(std::vector<float>(std::size_t{rows} * columns));
        part_values = upload(std::vector<float>(std::size_t{rows} * segments * k));
        part_ids = upload(std::vector<std::uint32_t>(std::size_t{rows} * segments * k));
        values = upload(std::vector<float>(std::size_t{rows} * k));
        ids = upload(std::vector<std::uint32_t>(std::size_t{rows} * k));
        failure = upload(std::vector<unsigned>(1U, 0U));
    }
    ~DevicePass() {
        if (plane) (void)hipFree(plane);
        for (void* p : {static_cast<void*>(hidden), static_cast<void*>(part_values), static_cast<void*>(values),
                        static_cast<void*>(part_ids), static_cast<void*>(ids), static_cast<void*>(failure)})
            (void)hipFree(p);
    }
    DevicePass(const DevicePass&) = delete;
    DevicePass& operator=(const DevicePass&) = delete;

    void launch(const Fixture& f) const {
        const sl::FusedTop top = sl::fused_top(f.device_image(), hidden, segments, part_values, part_ids, failure);
        if (plane) hip_ok(sl::launch_ordered_top(k, rows, top, plane, nullptr), "ordered top");
        else hip_ok(sl::launch_fused_top(k, rows, top, nullptr), "fused top");
        run(rows, top.merge(k, values, ids));
    }
    [[nodiscard]] Lists collect() const {
        hip_ok(hipDeviceSynchronize(), "sync");
        return {download(values, std::size_t{rows} * k), download(ids, std::size_t{rows} * k), download(failure, 1U)[0]};
    }
};

std::vector<float> proposal_rows(unsigned rows, unsigned hidden, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> h(std::size_t{rows} * hidden);
    for (auto& x : h) x = normal(rng);
    return h;
}

void compare(const Fixture& f, const std::vector<float>& h, unsigned rows, unsigned segments, unsigned k,
             const char* what) {
    const auto host = host_pass(std::make_integer_sequence<unsigned, row_ops::kMaxTopK>{}, k, f, h, rows, segments);
    const DevicePass device(h, rows, segments, k);
    device.launch(f);
    expect(same(host, device.collect()), what, k, segments);
    if (k == 16U) {
        const DevicePass ordered(h, rows, segments, k, f.g.candidates());
        ordered.launch(f);
        expect(same(host, ordered.collect()), "ordered row reuse", k, segments);
    }
}

void cases() {
    constexpr unsigned hidden = 48U, rows = 5U;
    for (const bool ties : {false, true}) {
        // 3,001 ids: 1,500 static, 37 control at the top, 96 dynamic slots over 1,464 rare ids.
        Fixture f(geometry(3001U, 1500U, 96U), hidden, ties ? 11U : 7U, ties);
        sl::HotRareTable hot(f.g);
        const auto h = proposal_rows(rows, hidden, 23U);

        // An empty dynamic table: its slots are skipped (their rows hold NaN and are never read).
        for (const unsigned k : {1U, 16U}) compare(f, h, rows, 1U, k, "empty dynamic table");

        // Partly filled.
        for (std::uint32_t id = 1500U; id < 1540U; ++id) (void)hot.observe(id);
        f.gather(hot);
        f.check_image("gather: partly filled image");
        for (unsigned k = 1U; k <= row_ops::kMaxTopK; ++k)
            for (const unsigned segments : {1U, 3U, 8U}) compare(f, h, rows, segments, k, "partly filled");

        // Full, then evicted and refilled several times over.
        std::mt19937 rng(5U);
        for (unsigned round = 0U; round < 6U; ++round) {
            for (unsigned i = 0U; i < 70U; ++i) (void)hot.observe(1500U + rng() % 1464U);
            f.gather(hot);
            f.check_image("gather: evicted and refilled image");
            for (const unsigned k : {1U, 4U, 16U, row_ops::kMaxTopK})
                for (const unsigned segments : {1U, 4U}) compare(f, h, rows, segments, k, "evicted and refilled");
        }
        expect(hot.evictions() > 0U, "the table evicted");

        // A non-finite proposal row sets the failure word on both sides and keeps the other rows' lists.
        auto bad = h;
        bad[std::size_t{2U} * hidden + 5U] = std::numeric_limits<float>::infinity();
        compare(f, bad, rows, 2U, 16U, "non-finite score");
    }
    // Segment geometry that does not divide: more segments than a workgroup has candidates per thread.
    Fixture small(geometry(700U, 300U, 16U), 32U, 3U, false);
    sl::HotRareTable hot(small.g);
    for (std::uint32_t id = 300U; id < 330U; ++id) (void)hot.observe(id);
    small.gather(hot);
    const auto h = proposal_rows(3U, 32U, 9U);
    for (const unsigned segments : {1U, 2U, 5U, 7U, 16U}) compare(small, h, 3U, segments, 16U, "ragged segments");
}

int bench(unsigned vocab, unsigned hidden, unsigned rows, unsigned k) {
    const std::uint32_t static_rows = vocab > 98304U + 4096U ? 98304U : vocab / 2U;
    Fixture f(geometry(vocab, static_rows, 4096U), hidden, 1U, false);
    sl::HotRareTable hot(f.g);
    for (std::uint32_t id = static_rows; id < static_rows + 4096U && f.g.is_rare(id); ++id) (void)hot.observe(id);
    f.gather(hot);
    const auto h = proposal_rows(rows, hidden, 2U);
    for (const unsigned segments : {1U, 8U, 32U, 128U}) {
        const DevicePass device(h, rows, segments, k, f.g.candidates());
        device.launch(f);
        hip_ok(hipDeviceSynchronize(), "warm");
        constexpr unsigned reps = 50U;
        const auto t0 = std::chrono::steady_clock::now();
        for (unsigned i = 0U; i < reps; ++i) device.launch(f);
        hip_ok(hipDeviceSynchronize(), "bench");
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
        std::printf("shortlist head (ordered rows) candidates=%u hidden=%u rows=%u k=%u segments=%u: %.1f us\n",
                    f.g.candidates(), hidden, rows, k, segments, us);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 6 && std::strcmp(argv[1], "--bench") == 0)
        return bench(static_cast<unsigned>(std::atoi(argv[2])), static_cast<unsigned>(std::atoi(argv[3])),
                     static_cast<unsigned>(std::atoi(argv[4])), static_cast<unsigned>(std::atoi(argv[5])));
    cases();
    if (failures == 0) {
        std::puts("hip dflash shortlist head: PASS");
        return 0;
    }
    std::fprintf(stderr, "hip dflash shortlist head: %d failure(s)\n", failures);
    return 1;
}
