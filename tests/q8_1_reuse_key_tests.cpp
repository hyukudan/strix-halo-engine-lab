#include "strix/core/q8_1_reuse_key.hpp"

#include <cstdio>

namespace {
using strix::core::Q8_1ReuseGuard;
using strix::core::Q8_1ReuseKey;

#define CHECK(expr) do { if (!(expr)) return __LINE__; } while (false)

constexpr int exercise(std::uintptr_t stream) {
    int x[2]{};
    constexpr std::uint64_t high = 1ULL << 32;
    const Q8_1ReuseKey base{x, high + 1, 12, 256, stream, high + 2, 12};
    Q8_1ReuseGuard guard;
    CHECK(!guard.skip_quant({}));
    CHECK(!guard.skip_quant(base));
    guard.record_quantized(base);
    CHECK(guard.skip_quant(base));
    CHECK(guard.skip_quant(base));
    guard.invalidate();
    CHECK(!guard.skip_quant(base));
    CHECK(!guard.skip_quant(base));

    // Each miss must evict the previous entry without publishing the new one.
    const auto misses = [&](auto member, auto value) {
        auto other = base;
        other.*member = value;
        guard.record_quantized(base);
        if (!other.valid() || guard.skip_quant(other) || guard.skip_quant(base) ||
            guard.skip_quant(other)) return false;
        guard.record_quantized(other);
        return guard.skip_quant(other) && !guard.skip_quant(base) && !guard.skip_quant(other);
    };
    CHECK(misses(&Q8_1ReuseKey::x_ptr, x + 1));
    CHECK(misses(&Q8_1ReuseKey::activation_gen, 1ULL));
    CHECK(misses(&Q8_1ReuseKey::rows, 11));
    CHECK(misses(&Q8_1ReuseKey::k, 512));
    CHECK(misses(&Q8_1ReuseKey::stream_id, stream ^ std::uintptr_t{1}));
    CHECK(misses(&Q8_1ReuseKey::scratch_gen, 2ULL));
    // Same logical rows, masked T=12 versus full-width T=16.
    CHECK(misses(&Q8_1ReuseKey::padded_tile, 16));

    const auto refuses = [&](auto member, auto value) {
        auto bad = base;
        bad.*member = value;
        guard.record_quantized(base);
        if (bad.valid() || guard.skip_quant(bad) || guard.skip_quant(base)) return false;
        guard.record_quantized(base);
        guard.record_quantized(bad);
        if (guard.skip_quant(base)) return false;
        guard.record_quantized(bad);
        return !guard.skip_quant(bad);
    };
    CHECK(refuses(&Q8_1ReuseKey::activation_gen, 0ULL));
    CHECK(refuses(&Q8_1ReuseKey::scratch_gen, 0ULL));
    CHECK(refuses(&Q8_1ReuseKey::x_ptr, nullptr));
    CHECK(refuses(&Q8_1ReuseKey::rows, 0));
    CHECK(refuses(&Q8_1ReuseKey::k, -1));
    CHECK(refuses(&Q8_1ReuseKey::padded_tile, 0));
    return 0;
}
#undef CHECK

static_assert(exercise(0) == 0);
}  // namespace

int main(int argc, char**) {
    if (const int line = exercise(static_cast<std::uintptr_t>(argc))) {
        std::fprintf(stderr, "Q8_1 reuse check failed at line %d\n", line);
        return 1;
    }
    std::puts("Q8_1 reuse checks passed");
    return 0;
}
