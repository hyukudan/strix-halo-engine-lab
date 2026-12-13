#include "strix/ds41_prefill.hpp"
#include <algorithm>
#include <memory>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
using hipStream_t = void*;
constexpr int hipMemcpyHostToDevice = 0;
int attempts = 0, fail_at = 0, live = 0;
constexpr int hipErrorOutOfMemory = 2;
int last_error = 0;
int hipGetLastError() { return std::exchange(last_error, 0); }
int hipMalloc(void** p, std::size_t bytes) {
    if (++attempts == fail_at) return last_error = hipErrorOutOfMemory;
    *p = std::malloc(bytes);
    if (*p == nullptr) return 1;
    ++live;
    return 0;
}
int hipFree(void* p) { if (p != nullptr) { --live; std::free(p); } return 0; }
int hipMemsetAsync(void* p, int value, std::size_t bytes, hipStream_t) { std::memset(p, value, bytes); return 0; }
int hipMemcpyAsync(void* dst, const void* src, std::size_t bytes, int, hipStream_t) { std::memcpy(dst, src, bytes); return 0; }
void check(int status, const char* message) { require(status == 0, message); }
#include "shared_dev.inc"

struct Scratch { Dev<float> sh_gate, sh_up; };
void allocate(Scratch& m) {
    constexpr unsigned kSharedFastRows = 2048U, I = 128U;
#include "shared_alloc.inc"
}
void scenario(bool growing) {
    Scratch m;
    if (growing) { m.sh_gate = Dev<float>(32); m.sh_up = Dev<float>(32); }
    auto* const old_gate = m.sh_gate.p;
    auto* const old_up = m.sh_up.p;
    const auto old_n = m.sh_gate.n;
    const int old_live = live;
    fail_at = attempts + 2;
    bool failed = false;
    try { allocate(m); } catch (const std::runtime_error&) { failed = true; }
    require(failed, "second allocation failure not exercised");
    const bool preserved = m.sh_gate.p == old_gate && m.sh_up.p == old_up && m.sh_gate.n == old_n &&
                           m.sh_up.n == old_n && live == old_live;
    fail_at = 0;
    allocate(m);
    require(m.sh_gate.p != nullptr && m.sh_up.p != nullptr && m.sh_gate.n == 2048U * 128U &&
            m.sh_up.n == m.sh_gate.n, "retry left incomplete shared scratch");
    require(preserved, "failed transaction changed scratch or leaked memory");
    const int allocated = attempts;
    allocate(m);
    require(attempts == allocated, "sufficient scratch allocated again");
}
void optional_growth() {
    namespace ds41 = strix::ds41;
    auto scratch = std::make_unique<Dev<float>>(32U);
    const auto* original = scratch->p;
    fail_at = attempts + 1;
    const auto make_moe = [](unsigned rows) { return std::make_unique<Dev<float>>(rows); };
    const auto grow = [&](std::size_t free_bytes) {
        constexpr unsigned desired_rows = 128U, bytes = desired_rows * sizeof(float);
        bool moe_growth_failed = false;
#include "optional_growth.inc"
        return !moe_growth_failed;
    };
    require(!grow(1024U) && attempts == fail_at, "optional growth failure was not exercised");
    require(scratch->p == original, "allocation pressure lost existing scratch");
    check(hipGetLastError(), "unpack rows inherited an allocation failure");
    last_error = 7;
    bool caught = false;
    try { clear_allocation_error(); } catch (const std::runtime_error&) { caught = true; }
    require(caught, "unrelated launch error swallowed");
    require(grow(1024U) && scratch->n == 128U, "next growth did not recover");
}
namespace slices {
constexpr unsigned kTopK = 3, kHidden = 64, kInter = 32, kExperts = 4;
struct Act { float limit; };
namespace routed {
struct Buffers { unsigned* plan; std::uint8_t* workspace; float* slots; unsigned* status; };
struct A8Rows { const std::int8_t* codes; const float* deltas; unsigned hidden; };
struct Trace {
    const unsigned* ids;
    const std::int8_t* codes;
    const float* deltas;
    float* slots;
    unsigned* status;
    unsigned rows = 0, calls = 0;
};
inline int pass(const unsigned* ids, unsigned n, unsigned cap, Trace& t, A8Rows x, Buffers b, std::size_t width) {
    require(n && n <= cap && x.hidden == kHidden, "pass exceeded voted window");
    require(ids == t.ids + t.rows * kTopK && x.codes == t.codes + t.rows * kHidden &&
            x.deltas == t.deltas + t.rows * (kHidden / 32U), "sliced IDs or A8 input rows are misaligned");
    require(b.slots == t.slots + t.rows * kTopK * width && b.status == t.status, "wrong slot or layer status");
    std::fill_n(b.slots, n * kTopK * width, 1.0F);
    t.rows += n;
    ++t.calls;
    return 0;
}
template<unsigned, unsigned>
int enqueue_owned(const unsigned* ids, unsigned n, unsigned cap, Trace& t, A8Rows x, Act, int, Buffers b, hipStream_t) {
    return pass(ids, n, cap, t, x, b, kHidden);
}
// ":down" A8 fallback: gate / up only, the slot rows take the activated h (kInter floats).
template<unsigned, unsigned>
int enqueue_owned_gate_up(const unsigned* ids, unsigned n, unsigned cap, Trace& t, A8Rows x, Act, int, Buffers b, hipStream_t) {
    return pass(ids, n, cap, t, x, b, kInter);
}
}  // namespace routed
void run(unsigned rows, unsigned window_, bool full) {
    const std::size_t unit = full ? kHidden : kInter;
    std::vector<unsigned> route(rows * kTopK);
    std::vector<std::int8_t> a8(rows * kHidden);
    std::vector<float> scales(rows * (kHidden / 32U)), out(rows * kTopK * unit + 2U, -1.0F);
    auto* ids = route.data();
    auto* codes = a8.data();
    auto* deltas = scales.data();
    auto* slots = out.data() + 1U;
    Dev<unsigned> status_(2U);
    unsigned plan[1]{};
    std::uint8_t workspace[1]{};
    constexpr unsigned layer = 1U;
    routed::Trace owned{ids, codes, deltas, slots, status_.p + layer};
    constexpr float limit = 0.0F;
    constexpr int image = 0;
    hipStream_t st = nullptr;
#include "w4a4_slices.inc"
    require(owned.rows == rows && owned.calls == (rows + window_ - 1U) / window_, "slices did not cover the pass");
    require(out.front() == -1.0F && out.back() == -1.0F &&
            std::all_of(out.begin() + 1, out.end() - 1, [](float v) { return v == 1.0F; }), "slice overrun or hole");
}
}  // namespace slices
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::strcmp(argv[1], "slices") == 0) {
            for (const bool full : {true, false})
                for (const auto n : {1U, 1024U, 2049U, 4096U, 15488U}) slices::run(n, 1024U, full);
            require(live == 0, "slice scratch leaked");
            return 0;
        }
        optional_growth();
        require(live == 0, "optional growth leaked");
        scenario(false);
        require(live == 0, "initial scratch leaked");
        scenario(true);
        require(live == 0, "grown scratch leaked");
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
