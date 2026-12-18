// Placement of the resident ERNIE weight images (src/ernie/weight_slabs.hpp): 256-byte alignment, small images
// packing into one 64 MiB slab, spill to a new slab, direct allocation of large images, zero-byte images and the
// byte totals.
#include "ernie/weight_slabs.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

using strix::ernie::WeightSlabs;

// A fake backend: distinct, 4 KiB aligned, non-overlapping address ranges; records every allocation.
struct Backend {
    std::uintptr_t next = 0x10000000U;
    std::vector<std::uint64_t> sizes;
    std::vector<std::uintptr_t> bases;
    std::uintptr_t operator()(std::uint64_t bytes) {
        const auto at = next;
        next += static_cast<std::uintptr_t>((bytes + 4095U) & ~std::uint64_t{4095U}) + 4096U;
        sizes.push_back(bytes);
        bases.push_back(at);
        return at;
    }
};

constexpr std::uint64_t kMiB = 1ULL << 20U;

void test_constants() {
    check(WeightSlabs::kSlabBytes == 64U * kMiB, "slab is 64 MiB");
    check(WeightSlabs::kAlign == 256U, "alignment is 256 bytes");
    check(WeightSlabs::kDirectBytes == 32U * kMiB, "direct threshold is half a slab");
}

void test_alignment_and_packing() {
    WeightSlabs slabs;
    Backend backend;
    auto alloc = [&](std::uint64_t n) { return backend(n); };
    const auto a = slabs.place(100U, alloc);
    const auto b = slabs.place(1U, alloc);
    const auto c = slabs.place(256U, alloc);
    const auto d = slabs.place(257U, alloc);
    const auto e = slabs.place(3U, alloc);
    check(backend.sizes.size() == 1U && backend.sizes[0] == WeightSlabs::kSlabBytes, "small images open one slab");
    check(a == backend.bases[0], "first image at the slab base");
    for (const auto p : {a, b, c, d, e}) check(p % 256U == 0U, "every image 256-byte aligned");
    check(b == a + 256U, "100 bytes take one unit");
    check(c == b + 256U, "1 byte takes one unit");
    check(d == c + 256U, "256 bytes take one unit");
    check(e == d + 512U, "257 bytes take two units");
    check(slabs.slabs() == 1U && slabs.direct() == 0U, "one slab, no direct image");
    check(slabs.requested_bytes() == 100U + 1U + 256U + 257U + 3U, "requested bytes are the image sizes");
    check(slabs.held_bytes() == WeightSlabs::kSlabBytes, "held bytes are the slab");
}

void test_spill_to_new_slab() {
    WeightSlabs slabs;
    Backend backend;
    auto alloc = [&](std::uint64_t n) { return backend(n); };
    // three 24 MiB images: two fill 48 MiB of the first slab, the third does not fit its 16 MiB tail
    const auto a = slabs.place(24U * kMiB, alloc);
    const auto b = slabs.place(24U * kMiB, alloc);
    const auto c = slabs.place(24U * kMiB, alloc);
    check(backend.sizes.size() == 2U, "the third image opens a second slab");
    check(a == backend.bases[0] && b == a + 24U * kMiB, "two images share the first slab");
    check(c == backend.bases[1], "the spilled image starts the second slab");
    // a small image fills the first slab's tail (first fit), not the second slab
    const auto d = slabs.place(1U * kMiB, alloc);
    check(d == b + 24U * kMiB, "a later small image takes the first slab's tail");
    check(slabs.slabs() == 2U && backend.sizes.size() == 2U, "no slab for an image that fits a tail");
    check(slabs.held_bytes() == 2U * WeightSlabs::kSlabBytes, "held bytes are two slabs");
    check(slabs.requested_bytes() == 73U * kMiB, "requested bytes sum");
}

void test_exact_fill() {
    WeightSlabs slabs;
    Backend backend;
    auto alloc = [&](std::uint64_t n) { return backend(n); };
    for (int i = 0; i < 4; ++i) (void)slabs.place(16U * kMiB, alloc);
    check(slabs.slabs() == 1U, "four 16 MiB images fill one slab exactly");
    (void)slabs.place(0U, alloc);
    check(slabs.slabs() == 2U, "the next image opens a slab");
}

void test_direct_bypass() {
    WeightSlabs slabs;
    Backend backend;
    auto alloc = [&](std::uint64_t n) { return backend(n); };
    const auto at32 = slabs.place(32U * kMiB, alloc);
    check(slabs.direct() == 0U && slabs.slabs() == 1U && at32 == backend.bases[0], "32 MiB goes to a slab");
    const auto big = slabs.place(32U * kMiB + 1U, alloc);
    check(slabs.direct() == 1U && slabs.slabs() == 1U, "32 MiB + 1 is a direct allocation");
    check(backend.sizes.back() == 32U * kMiB + 1U && big == backend.bases.back(), "direct size is the image size");
    const auto huge = slabs.place(200U * kMiB, alloc);
    check(slabs.direct() == 2U && huge == backend.bases.back() && backend.sizes.back() == 200U * kMiB,
          "an image above a slab is a direct allocation");
    const auto small = slabs.place(4096U, alloc);
    check(small == at32 + 32U * kMiB, "small images keep using the slab after a direct image");
    check(slabs.held_bytes() == WeightSlabs::kSlabBytes + 32U * kMiB + 1U + 200U * kMiB, "held = slab + direct images");
    check(slabs.requested_bytes() == 32U * kMiB + 32U * kMiB + 1U + 200U * kMiB + 4096U, "requested bytes sum");
}

void test_zero_bytes() {
    WeightSlabs slabs;
    Backend backend;
    auto alloc = [&](std::uint64_t n) { return backend(n); };
    const auto a = slabs.place(0U, alloc);
    const auto b = slabs.place(0U, alloc);
    check(a != 0U && b != 0U && a != b, "zero-byte images get distinct addresses");
    check(b == a + 256U, "a zero-byte image takes one aligned unit");
    check(slabs.requested_bytes() == 0U, "zero-byte images request nothing");
    check(backend.sizes.size() == 1U, "zero-byte images share the slab");
}

void test_expert_load_count() {
    // the load that exhausted the node: 22 MoE layers x 256 experts x 3 projections of a few MiB each
    WeightSlabs slabs;
    Backend backend;
    auto alloc = [&](std::uint64_t n) { return backend(n); };
    constexpr std::uint64_t image = 3U * kMiB + 512U * 1024U;  // 3.5 MiB
    constexpr unsigned images = 22U * 256U * 3U;
    for (unsigned i = 0; i < images; ++i) (void)slabs.place(image, alloc);
    const auto per_slab = WeightSlabs::kSlabBytes / image;
    const auto expect = (images + per_slab - 1U) / per_slab;
    check(slabs.slabs() == expect, "slab count is ceil(images / images per slab)");
    check(backend.sizes.size() == expect, "one backend allocation per slab");
    check(slabs.requested_bytes() == std::uint64_t{images} * image, "requested bytes of the expert load");
}

} // namespace

int main() {
    test_constants();
    test_alignment_and_packing();
    test_spill_to_new_slab();
    test_exact_fill();
    test_direct_bypass();
    test_zero_bytes();
    test_expert_load_count();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::puts("ernie weight slabs tests: ok");
    return 0;
}
