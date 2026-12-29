#include "strix/core/q8_1_reuse_key.hpp"
#include "strix/core/q8_fast_admission.hpp"
#include "strix/moe/router_chunk_scheduler.hpp"
#include "strix/moe/w2_reuse_budget.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (false)

namespace {
void reuse() {
    using namespace strix::core;
    int x{}, other{};
    const Q8_1ReuseKey key{&x, 1, 8, 64, 0, 1, 64};
    Q8_1ReuseGuard guard;
    CHECK(!guard.skip_quant(key));
    guard.record_quantized(key);
    CHECK(guard.skip_quant(key));
    CHECK(guard.skip_quant(key));

    // Each miss must evict the previous key, even if it is presented again.
    auto miss = [&](auto field, auto value) {
        auto changed = key;
        changed.*field = value;
        guard.record_quantized(key);
        CHECK(!guard.skip_quant(changed));
        CHECK(!guard.skip_quant(key));
    };
    miss(&Q8_1ReuseKey::x_ptr, &other);
    miss(&Q8_1ReuseKey::activation_gen, 2u); // Same address, new contents.
    miss(&Q8_1ReuseKey::scratch_gen, 2u);
    miss(&Q8_1ReuseKey::rows, 7);
    miss(&Q8_1ReuseKey::k, 128);
    miss(&Q8_1ReuseKey::stream_id, 1u);
    miss(&Q8_1ReuseKey::padded_tile, 128);

    for (auto field : {&Q8_1ReuseKey::activation_gen, &Q8_1ReuseKey::scratch_gen}) {
        auto wrapped = key;
        wrapped.*field = UINT64_MAX;
        ++(wrapped.*field);
        guard.record_quantized(key);
        guard.record_quantized(wrapped);
        CHECK(!guard.skip_quant(key));
        guard.record_quantized(wrapped);
        CHECK(!guard.skip_quant(wrapped));

        guard.record_quantized(key);
        guard.invalidate(); // Overlapping write or recycling generation 1.
        CHECK(!guard.skip_quant(key));
    }
}

void chunks() {
    using namespace strix::moe;
    for (int n : {1, 2047, 2048, 2049, 4095, 4096, 4097, 65535, 65536}) {
        const RouterChunkScheduler s{n};
        CHECK(s.router_count() == (n + 4095) / 4096);
        CHECK(!s.router(-1).count && !s.router(s.router_count()).count);
        int next = 0;
        for (int i = 0; i < s.router_count(); ++i) {
            const auto r = s.router(i);
            CHECK(r.begin == next && r.count > 0 && r.count <= 4096);
            CHECK(!s.up_proj(i, -1).count && !s.up_proj(i, s.up_proj_count(i)).count);
            for (int j = 0; j < s.up_proj_count(i); ++j) {
                const auto p = s.up_proj(i, j);
                CHECK(p.begin == next && p.count > 0 && p.count <= 2048);
                next += p.count;
            }
            CHECK(next == r.begin + r.count);
        }
        CHECK(next == n);
    }
    static_assert(!RouterChunkScheduler{65537}.valid());
    static_assert(!RouterChunkScheduler{0}.valid());
    static_assert(!RouterChunkScheduler{8, 4, 3}.valid());
    static_assert(!RouterChunkScheduler{8, 4, 0}.valid());
    constexpr RouterChunkScheduler s{9, 4, 2};
    static_assert(s.estimate_l2(17, 2, 4, 1).fits);
    static_assert(!s.estimate_l2(16, 2, 4, 1).fits);
    static_assert(!s.estimate_l2(UINT64_MAX, 2, 4, UINT64_MAX).valid);
}

void admission() {
    using namespace strix::core::q8_fast;
    using R = AdmissionReason;
    Request r{8, 64, 512, 32, true, true, true};
    CHECK(admit(r) == R::admitted);
    r.t = 16;
    CHECK(admit(r) == R::insufficient_q);
    r.q_bytes = 1024;
    CHECK(admit(r) == R::insufficient_scales);
    r.scale_bytes = 64;
    CHECK(admit(r) == R::admitted);
    r.force_exact = true;
    CHECK(admit(r) == R::exact_override);
    r.force_exact = false;
    r.k = SIZE_MAX - 63;
    CHECK(admit(r) == R::overflow);
}

void budget() {
    using namespace strix::moe;
    constexpr auto b = w2_reuse_budget({2, 32, 4, 2, 0, 1});
    static_assert(b.valid && b.dispatch == W2Dispatch::grouped_single_read);
    static_assert(b.logical_bytes == 136 && b.read_bytes == 68 && b.effective_reuse == 2);
    static_assert(w2_reuse_budget({2, 32, 16, 1, 0, 1}).dispatch == W2Dispatch::dense_gemm);
    constexpr auto sparse = w2_reuse_budget({2, 32, 16, 1, 50, 1, 4, 2});
    static_assert(sparse.valid && sparse.dispatch == W2Dispatch::sparse_union_gather);
    static_assert(sparse.read_bytes == 18 && sparse.total_bytes == 22 && sparse.transfer_ns == 20);
    static_assert(!w2_reuse_budget({2, 32, 1, 2, 0, 1}).valid);
    static_assert(!w2_reuse_budget({2, 32, UINT64_MAX, 1, 0, 1}).valid);
}
} // namespace

int main() {
    reuse();
    chunks();
    admission();
    budget();
}
