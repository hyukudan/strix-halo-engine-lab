#include "strix/cuda/core/bank_read.hpp"
#include "strix/exec/static_bank.hpp"
#include "strix/models/magi2/magi2_expert_cache.hpp"
#include "strix/models/magi2/magi2_geometry.hpp"
#include <cassert>

using namespace strix::magi2;
using namespace strix::cuda::core;
using Cache = strix::exec::StaticBank;

static void sweep(Bytes gpu, Bytes ram) {
    constexpr auto count = moe_layers * router_heads, bytes = experts_per_head * slot_bytes;
    Cache plan(count, bytes, gpu * bytes, ram * bytes);
    std::array<unsigned, count> reads{};
    for (unsigned step = 0; step < 16; ++step) {
        Bytes hits[3]{};
        for (Bytes i = 0; i < count; ++i) {
            auto source = plan.source(i, step != 0);
            ++hits[static_cast<unsigned>(source)];
            if (source == Cache::Tier::disk) ++reads[i];
            assert(reads[i] == (i < gpu + ram ? 1 : step + 1));
        }
        assert(hits[0] == (step ? gpu : 0));
        assert(hits[1] == (step ? ram : 0));
        assert(hits[2] == count - hits[0] - hits[1]);
    }
}

int main() {
    sweep(0, 0);
    sweep(7, 137);
    sweep(32, moe_layers * router_heads - 32);
    sweep(moe_layers * router_heads, 0);

    constexpr size_t n = 11;
    std::vector<unsigned char> expected(n * slot_bytes), storage(expected.size() + PositionedFile::kAlign);
    auto space = storage.size();
    void *ptr = storage.data();
    auto aligned = std::align(PositionedFile::kAlign, expected.size(), ptr, space);
    assert(aligned);
    std::span actual(static_cast<unsigned char *>(aligned), expected.size());
    for (size_t i = 0; i < expected.size(); ++i)
        expected[i] = static_cast<unsigned char>((i * 17 + i / 65536) % 251);
    const auto path = std::filesystem::path("magi2_t2v_cache_test.bin");
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(expected.data()), std::streamsize(expected.size()));
        out.put('x');
        for (size_t j = 0; j < 4; ++j)
            for (size_t i = 0; i < n; ++i)
                out.write(reinterpret_cast<const char *>(expected.data() + i * slot_bytes + slot_offsets[j]),
                          std::streamsize(span_bytes[j]));
        assert(out.good());
    }
    for (bool direct : {false, true}) {
        PositionedFile file;
        file.open(path, direct);
        if (!direct) assert(!file.has_direct());
        auto check = [&](std::vector<BankPlane> planes) {
            std::fill(actual.begin(), actual.end(), 0);
            auto tasks = read_bank(planes, actual.data(), slot_bytes, n, 8);
            for (auto &task : tasks) task.get();
            assert(std::equal(actual.begin(), actual.end(), expected.begin()));
        };
        check({{&file, 0, slot_bytes, 0}});
        std::vector<BankPlane> raw;
        for (size_t j = 0; j < 4; ++j)
            raw.push_back({&file, expected.size() + 1 + n * slot_offsets[j], span_bytes[j], slot_offsets[j]});
        check(raw);

        // Sparse ID-indexed multi-plane reads: unsorted + duplicate IDs,
        // crossing the 8 MiB unaligned plane chunk boundary (9+ contiguous slots
        // for span_bytes[0] = 1 MiB). Unrouted slots must stay untouched.
        {
            const std::vector<std::uint64_t> ids{9, 1, 9, 2, 0, 3, 4, 5, 6, 7, 8, 1};
            constexpr unsigned char kSentinel = 0xA5;
            auto check_sparse = [&](std::vector<BankPlane> planes) {
                std::fill(actual.begin(), actual.end(), kSentinel);
                auto tasks = read_sparse_bank_planes(planes, ids, actual.data(), slot_bytes, n, 4);
                assert(tasks.size() <= 4);
                for (auto &task : tasks) task.get();
                for (std::size_t slot = 0; slot < n; ++slot) {
                    const bool routed = (slot <= 9);
                    const auto *got = actual.data() + slot * slot_bytes;
                    if (routed) {
                        assert(std::equal(got, got + slot_bytes, expected.data() + slot * slot_bytes));
                    } else {
                        for (std::size_t b = 0; b < slot_bytes; ++b) assert(got[b] == kSentinel);
                    }
                }
            };
            check_sparse({{&file, 0, slot_bytes, 0}});
            check_sparse(raw);

            // Empty IDs return immediately without writing anything.
            std::fill(actual.begin(), actual.end(), kSentinel);
            auto empty_tasks = read_sparse_bank_planes(raw, {}, actual.data(), slot_bytes, n, 4);
            assert(empty_tasks.empty());
            for (unsigned char b : actual) assert(b == kSentinel);

            // Out-of-range expert ID (>= slot_count) throws std::out_of_range.
            bool threw_oor = false;
            try {
                const std::vector<std::uint64_t> bad_ids{0, n};
                (void)read_sparse_bank_planes(raw, bad_ids, actual.data(), slot_bytes, n, 4);
            } catch (const std::out_of_range &) {
                threw_oor = true;
            }
            assert(threw_oor);

            // Zero slot_count with non-empty IDs throws std::invalid_argument.
            bool threw_zero = false;
            try {
                const std::vector<std::uint64_t> one_id{0};
                (void)read_sparse_bank_planes(raw, one_id, actual.data(), slot_bytes, 0, 4);
            } catch (const std::invalid_argument &) {
                threw_zero = true;
            }
            assert(threw_zero);

            // Overlapping plane destination ranges throw std::invalid_argument.
            bool threw_overlap = false;
            try {
                std::vector<BankPlane> overlapping{
                    {&file, 0, span_bytes[0], 0},
                    {&file, 0, span_bytes[1], span_bytes[0] - 16},
                };
                const std::vector<std::uint64_t> one_id{0};
                (void)read_sparse_bank_planes(overlapping, one_id, actual.data(), slot_bytes, n, 4);
            } catch (const std::invalid_argument &) {
                threw_overlap = true;
            }
            assert(threw_overlap);

            // Failed read: BankReadGuard drains ALL returned futures before rethrowing.
            std::vector<BankPlane> past_eof = raw;
            past_eof[2].offset = expected.size() + 1024ULL * 1024ULL * 64ULL;
            bool threw_io = false;
            std::vector<std::future<void>> fail_tasks;
            try {
                fail_tasks = read_sparse_bank_planes(past_eof, ids, actual.data(), slot_bytes, n, 4);
                detail::BankReadGuard guard(std::move(fail_tasks));
                guard.wait_all();
            } catch (const std::exception &) {
                threw_io = true;
            }
            assert(threw_io);
        }
    }
    std::filesystem::remove(path);

    // Aligned contiguous run crossing the 32 MiB chunk boundary (35 x 1 MiB).
    {
        constexpr std::size_t kStride = std::size_t{1} << 20U;
        constexpr std::size_t kSlots = 35;
        std::vector<unsigned char> exp32(kSlots * kStride);
        std::vector<unsigned char> store32(exp32.size() + PositionedFile::kAlign);
        auto sp32 = store32.size();
        void *p32 = store32.data();
        auto *al32 = static_cast<unsigned char *>(std::align(PositionedFile::kAlign, exp32.size(), p32, sp32));
        assert(al32);
        for (std::size_t i = 0; i < exp32.size(); i += 4096)
            exp32[i] = static_cast<unsigned char>((i / 4096 * 37) % 251);
        const auto p32_path = std::filesystem::path("magi2_t2v_cache_test_32m.bin");
        {
            std::ofstream out(p32_path, std::ios::binary);
            out.write(reinterpret_cast<const char *>(exp32.data()), std::streamsize(exp32.size()));
            assert(out.good());
        }
        PositionedFile f32;
        f32.open(p32_path, true);
        std::vector<std::uint64_t> ids32;
        for (std::size_t i = 0; i < kSlots; ++i)
            if (i != 17) ids32.push_back(i);
        std::fill(al32, al32 + exp32.size(), 0x5A);
        auto tasks = read_sparse_bank_planes({{&f32, 0, kStride, 0}}, ids32, al32, kStride, kSlots, 8);
        assert(tasks.size() <= 8);
        detail::BankReadGuard guard(std::move(tasks));
        guard.wait_all();
        for (std::size_t slot = 0; slot < kSlots; ++slot) {
            const auto *got = al32 + slot * kStride;
            if (slot != 17) {
                assert(std::equal(got, got + kStride, exp32.data() + slot * kStride));
            } else {
                for (std::size_t b = 0; b < kStride; b += 4096) assert(got[b] == 0x5A);
            }
        }
        // Single-worker contiguous 34 MiB run (slots 0..33, skipping 34) forces a 32 MiB + 2 MiB split.
        std::vector<std::uint64_t> ids34;
        for (std::size_t i = 0; i < 34; ++i) ids34.push_back(i);
        std::fill(al32, al32 + exp32.size(), 0x5A);
        auto tasks1 = read_sparse_bank_planes({{&f32, 0, kStride, 0}}, ids34, al32, kStride, kSlots, 1);
        assert(tasks1.size() == 1);
        detail::BankReadGuard guard1(std::move(tasks1));
        guard1.wait_all();
        for (std::size_t slot = 0; slot < kSlots; ++slot) {
            const auto *got = al32 + slot * kStride;
            if (slot < 34) {
                assert(std::equal(got, got + kStride, exp32.data() + slot * kStride));
            } else {
                for (std::size_t b = 0; b < kStride; b += 4096) assert(got[b] == 0x5A);
            }
        }
        std::filesystem::remove(p32_path);
    }

    // Per-expert cache index (scan-resistant O(1) LRU) unit tests.
    {
        // Zero-capacity cache safely bypasses every lookup/insert.
        ExpertCacheIndex zero(0);
        assert(zero.capacity() == 0);
        assert(zero.size() == 0);
        assert(zero.lookup_hit(0, 0, 1) == ExpertCacheIndex::kInvalid);
        assert(zero.acquire_for_insert(0, 0, 1) == ExpertCacheIndex::kInvalid);
        assert(zero.step_stats().misses == 1);
        assert(zero.step_stats().bypasses == 1);

        // Basic fill, hit, duplicate insert, and step-gated eviction.
        ExpertCacheIndex idx(3);
        assert(idx.lookup_hit(10, 0, 1) == ExpertCacheIndex::kInvalid);
        const auto s0 = idx.acquire_for_insert(10, 0, 1);
        const auto s1 = idx.acquire_for_insert(10, 1, 1);
        const auto s2 = idx.acquire_for_insert(10, 2, 1);
        assert(s0 == 0 && s1 == 1 && s2 == 2);
        assert(idx.size() == 3);
        // Duplicate insert reuses the existing slot without growing size.
        assert(idx.acquire_for_insert(10, 0, 1) == s0);
        assert(idx.size() == 3);
        // Full during step 1: new miss bypasses instead of thrashing.
        assert(idx.acquire_for_insert(10, 3, 1) == ExpertCacheIndex::kInvalid);
        assert(idx.step_stats().bypasses == 1);
        assert(idx.step_stats().evictions == 0);

        // Step 2: hit only (10, 1); (10, 0) and (10, 2) stay protected for 1 step.
        idx.reset_step_stats();
        assert(idx.lookup_hit(10, 1, 2) == s1);
        assert(idx.lookup_hit(10, 3, 2) == ExpertCacheIndex::kInvalid);
        assert(idx.acquire_for_insert(10, 3, 2) == ExpertCacheIndex::kInvalid);
        assert(idx.step_stats().hits == 1);
        assert(idx.step_stats().misses == 1);
        assert(idx.step_stats().bypasses == 1);
        assert(idx.step_stats().evictions == 0);

        // Step 3: stale step-1 entries (10, 2) and (10, 0) are evicted in LRU order;
        // step-2 entry (10, 1) stays protected.
        idx.reset_step_stats();
        assert(idx.lookup_hit(10, 1, 3) == s1);
        assert(idx.lookup_hit(10, 3, 3) == ExpertCacheIndex::kInvalid);
        const auto ev0 = idx.acquire_for_insert(10, 3, 3);
        assert(ev0 == s2); // (10, 2) was LRU tail
        assert(idx.lookup_hit(10, 4, 3) == ExpertCacheIndex::kInvalid);
        const auto ev1 = idx.acquire_for_insert(10, 4, 3);
        assert(ev1 == s0); // (10, 0) was next LRU tail
        // Now all 3 slots belong to step 3: (10, 5) bypasses rather than thrashing.
        assert(idx.lookup_hit(10, 5, 3) == ExpertCacheIndex::kInvalid);
        assert(idx.acquire_for_insert(10, 5, 3) == ExpertCacheIndex::kInvalid);
        assert(idx.step_stats().hits == 1);
        assert(idx.step_stats().misses == 3);
        assert(idx.step_stats().evictions == 2);
        assert(idx.step_stats().bypasses == 1);
        // Evicted keys are no longer present; active keys remain intact.
        assert(idx.lookup_hit(10, 0, 3) == ExpertCacheIndex::kInvalid);
        assert(idx.lookup_hit(10, 2, 3) == ExpertCacheIndex::kInvalid);
        assert(idx.lookup_hit(10, 1, 3) == s1);
        assert(idx.lookup_hit(10, 3, 3) == ev0);
        assert(idx.lookup_hit(10, 4, 3) == ev1);

        // Cyclic sweep where working_set > capacity must NOT thrash to 0% hit rate.
        ExpertCacheIndex scan(4);
        for (std::uint32_t step = 1; step <= 4; ++step) {
            scan.reset_step_stats();
            for (std::uint32_t e = 0; e < 8; ++e) {
                if (scan.lookup_hit(0, e, step) == ExpertCacheIndex::kInvalid) {
                    (void)scan.acquire_for_insert(0, e, step);
                }
            }
            if (step >= 2) assert(scan.step_stats().hits == 4);
        }

        // High-overlap sweep fitting in cache achieves expected hit rate and recycles stale slots.
        ExpertCacheIndex warm(20);
        for (std::uint32_t step = 1; step <= 4; ++step) {
            warm.reset_step_stats();
            const std::uint32_t base = step - 1; // 9 out of 10 overlap with previous step
            for (std::uint32_t k = 0; k < 10; ++k) {
                const std::uint32_t e = base + k;
                if (warm.lookup_hit(7, e, step) == ExpertCacheIndex::kInvalid) {
                    (void)warm.acquire_for_insert(7, e, step);
                }
            }
            if (step >= 2) {
                assert(warm.step_stats().hits == 9);
                assert(warm.step_stats().misses == 1);
            }
        }

        // Same-step hit protection: fill index at step 1, hit A at step 2,
        // insert new keys until full at step 2, verify A survives un-evicted.
        {
            ExpertCacheIndex pin(4);
            const auto slot_a = pin.acquire_for_insert(3, 42, 1);
            assert(slot_a != ExpertCacheIndex::kInvalid);
            for (std::uint32_t e = 0; e < 3; ++e) {
                assert(pin.acquire_for_insert(3, e, 1) != ExpertCacheIndex::kInvalid);
            }
            // Step 2: hit A (pins A to step 2), then insert new misses.
            pin.reset_step_stats();
            assert(pin.lookup_hit(3, 42, 2) == slot_a);
            for (std::uint32_t e = 10; e < 18; ++e) {
                assert(pin.lookup_hit(3, e, 2) == ExpertCacheIndex::kInvalid);
                assert(pin.acquire_for_insert(3, e, 2) == ExpertCacheIndex::kInvalid);
            }
            assert(pin.step_stats().evictions == 0);
            assert(pin.step_stats().bypasses == 8);
            assert(pin.lookup_hit(3, 42, 2) == slot_a);
        }
    }
}
