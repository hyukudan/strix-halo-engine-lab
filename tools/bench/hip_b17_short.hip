// Link with hip_ds41_formats.hip, hip_ds41_routes_fast.hip and hip_ds41_formats_mall_q2_nt.hip
// (-ffunction-sections -Wl,--gc-sections). Argument: two consecutive native w1/w2/w3 units.
#include <hip/hip_runtime.h>
#include "strix/moe/hip_b17_short.hpp"
#include "strix/hip_ds41_formats.hpp"
#include "../../src/moe_core/hip_e2m1.hpp"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <vector>

using namespace strix::ds41;
namespace {
void check(hipError_t e) { strix::hip_check(e, "b17 probe"); }
struct Arena {
    std::vector<void*> live;
    template<class T> T* alloc(std::size_t n) {
        T* p{};
        check(hipMalloc(&p, n * sizeof(T)));
        live.push_back(p);
        return p;
    }
    template<class T> T* upload(const std::vector<T>& v) {
        auto* p = alloc<T>(v.size());
        check(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
        return p;
    }
    ~Arena() { for (auto p : live) (void)hipFree(p); }
};

// Both projection paths share the unpacker. Check it independently for
// every combination of four nibbles, including both signed zeros.
__global__ void check_codes(unsigned* errors) {
    constexpr int magnitude[]{0, 1, 2, 3, 4, 6, 8, 12};
    const unsigned codes = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned input = 0, expected = 0;
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned n = (codes >> (4 * j)) & 15U;
        input |= n << (8 * j);
        const int m = magnitude[n & 7U];
        expected |= (static_cast<unsigned>((n & 8U) ? -m : m) & 255U) << (8 * j);
    }
    if (static_cast<unsigned>(strix::moe_core::e2m1_bytes(input)) != expected) atomicAdd(errors, 1U);
}

void run(unsigned rows, const char* bank, hipStream_t stream) {
    constexpr unsigned h = 5120, k = 2304, matrix = h * k / 32 * 17;
    Arena a;
    if (rows == 1) {
        auto* errors = a.upload<unsigned>({0});
        check_codes<<<256, 256, 0, stream>>>(errors);
        check(hipGetLastError());
        check(hipStreamSynchronize(stream));
        unsigned count{};
        check(hipMemcpy(&count, errors, sizeof(count), hipMemcpyDeviceToHost));
        if (count) throw std::runtime_error("packed E2M1 mismatch");
    }
    auto* ids = a.upload<unsigned>({0, 1, 2, 3, 4, 5, 6, 7});
    RoutesView routes{ids, a.upload<unsigned>({0, rows}), ids, ids, 1, rows};
    std::vector<signed char> x(rows * h);
    for (unsigned i = 0; i < x.size(); ++i) x[i] = static_cast<signed char>(int((i * 73 + i / 17) % 255) - 127);
    GateUpView g;
    g.gate = bank;
    g.up = bank + 2 * matrix;
    g.row_bytes = h / 32 * 17;
    g.hidden = h;
    g.inter = k;
    g.routes = routes;
    g.codes = a.upload(x);
    g.deltas = a.upload(std::vector<float>(rows * h / 32, 0.001F));
    g.gate_out = a.alloc<float>(rows * k);
    g.up_out = a.alloc<float>(rows * k);
    g.act_codes = a.alloc<signed char>(rows * k);
    g.act_deltas = a.alloc<float>(rows * k / 32);
    g.act_sums = a.alloc<int>(rows * k / 32);
    RoutesProductView d;
    d.weights = bank + matrix;
    d.row_bytes = k / 32 * 17;
    d.width = k;
    d.outputs = h;
    d.routes = routes;
    d.codes = g.act_codes;
    d.deltas = g.act_deltas;
    d.out = a.alloc<float>(rows * h);
    auto submit = [&](bool candidate) {
        if (candidate) return enqueue_short_b17(g, d, stream);
        enqueue_gate_up(WeightFormat::mxfp4, g, stream);
        enqueue_routes_product(WeightFormat::mxfp4, d, stream);
    };
    auto snapshot = [&] {
        check(hipStreamSynchronize(stream));
        std::vector<char> bytes;
        auto append = [&](auto* p, unsigned n) {
            const auto offset = bytes.size();
            bytes.resize(offset + n * sizeof(*p));
            check(hipMemcpy(bytes.data() + offset, p, n * sizeof(*p), hipMemcpyDeviceToHost));
            check(hipMemset(p, 0xff, n * sizeof(*p)));
        };
        append(g.gate_out, rows * k);
        append(g.up_out, rows * k);
        append(g.act_codes, rows * k);
        append(g.act_deltas, rows * k / 32);
        append(g.act_sums, rows * k / 32);
        append(d.out, rows * h);
        check(hipDeviceSynchronize());
        return bytes;
    };
    submit(false);
    const auto reference = snapshot();
    submit(true);
    auto result = snapshot();
    if (result != reference) throw std::runtime_error("short projection mismatch");
    result.back() ^= 1;
    if (result == reference) throw std::runtime_error("negative control failed");
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    // A cold id is published after the snapshot. Its hit pass must skip it,
    // then the miss pass must read the new physical slot.
    auto* slots = a.upload<int>({-1, -1});
    auto* ready = a.alloc<std::uint8_t>(3);
    g.resident.slot_of = slots;
    g.resident.slot_stride = 3 * matrix;
    g.resident.ready = ready;
    g.resident.hits = true;
    d.resident = g.resident;
    auto partition = [&](unsigned n, bool expected) {
        enqueue_resident_snapshot(g.resident, 2, ready, stream, ids, n);
        std::uint8_t hit{};
        check(hipMemcpyAsync(&hit, ready + 2, 1, hipMemcpyDeviceToHost, stream));
        check(hipStreamSynchronize(stream));
        if ((hit != 0) != expected) throw std::runtime_error("incorrect hit mask");
    };
    partition(1, false);
    check(hipMemset(slots, 0, sizeof(int)));
    check(hipDeviceSynchronize());
    submit(true);
    g.resident.hits = d.resident.hits = false;
    submit(true);
    if (snapshot() != reference) throw std::runtime_error("late landing mismatch");
    g.resident.hits = d.resident.hits = true;
    partition(2, false);
    partition(1, true);
#endif
    strix::moe_core::B17HitGraphs<1> cache;
    for (unsigned pass = 0; pass < 2; ++pass) {
        auto expected = reference;
#ifdef STRIX_HAVE_TIERSTREAM_HIP
        if (pass) {
            const int replacement = 1;
            check(hipMemcpy(slots, &replacement, sizeof(int), hipMemcpyHostToDevice));
            partition(1, true);
            submit(false);
            expected = snapshot();
            if (expected == reference) throw std::runtime_error("unchanged replacement");
        }
#endif
        const bool replay = cache.launch(rows - 1, {g, d}, stream, [&] { submit(true); });
        if (replay != (pass == 1) || snapshot() != expected) throw std::runtime_error("graph mismatch");
    }
    std::printf("R=%u exact=%zu bytes graph=pass\n", rows, reference.size());
    if (rows != 1 && rows != 6) return;
    g.resident = d.resident = {};
    g.gate_out = g.up_out = nullptr;
    hipEvent_t start{}, stop{};
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    for (bool b : {false, true}) for (int i = 0; i < 10; ++i) submit(b);
    for (int round = 0; round < 3; ++round) {
        for (bool b : {false, true, true, false}) {
            check(hipEventRecord(start, stream));
            for (int i = 0; i < 30; ++i) submit(b);
            check(hipEventRecord(stop, stream));
            check(hipEventSynchronize(stop));
            float ms{};
            check(hipEventElapsedTime(&ms, start, stop));
            std::printf("R=%u %s %.3f us\n", rows, b ? "short" : "baseline", ms * 1000 / 30);
        }
    }
    check(hipEventDestroy(start));
    check(hipEventDestroy(stop));
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    std::printf("%s wave=%d\n", prop.gcnArchName, prop.warpSize);
    if (!strix::moe_core::admits_short_b17(prop)) return 2;
    std::vector<char> bank(6 * 5120 * 2304 / 32 * 17);
    if (!std::ifstream(argv[1], std::ios::binary).read(bank.data(), static_cast<std::streamsize>(bank.size()))) return 2;
    Arena a;
    auto* weights = a.upload(bank);
    hipStream_t stream{};
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    for (unsigned rows = 1; rows <= 8; ++rows) run(rows, weights, stream);
    check(hipStreamDestroy(stream));
}
