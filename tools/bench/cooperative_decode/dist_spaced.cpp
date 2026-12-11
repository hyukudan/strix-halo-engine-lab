// Device producer -> checked link -> device consumer, without model weights.
#include "strix/device/hip_gate.hpp"
#include "strix/dist/communicator_hip.hpp"
#include "strix/dist/link_layout.hpp"
#include "strix/dist/open_transport.hpp"
#include "strix/hip_check.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using strix::hip_check;
using Clock = std::chrono::steady_clock;
constexpr std::array sizes{4U, 8U, 16U, 20U, 32U, 36U, 64U, 72U, 128U, 144U, 256U, 288U};
constexpr std::array gaps{0U, 50U, 100U, 250U, 500U, 1000U};
constexpr std::size_t capacity = sizes.back() * 1024U;

struct Buffers {
    hipStream_t stream{};
    hipEvent_t begin{}, end{};
    void* send{};
    void* recv{};
    void init() {
        hip_check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        hip_check(hipEventCreate(&begin));
        hip_check(hipEventCreate(&end));
        hip_check(hipMalloc(&send, capacity));
        hip_check(hipMalloc(&recv, capacity));
    }
    ~Buffers() {
        if (stream) (void)hipStreamSynchronize(stream);
        if (send) (void)hipFree(send);
        if (recv) (void)hipFree(recv);
        if (begin) (void)hipEventDestroy(begin);
        if (end) (void)hipEventDestroy(end);
        if (stream) (void)hipStreamDestroy(stream);
    }
};

struct Samples {
    std::vector<double> wall, gpu, idle;
    explicit Samples(unsigned n) { wall.reserve(n); gpu.reserve(n); idle.reserve(n); }
    static void report(const char* label, std::vector<double>& values) {
        std::sort(values.begin(), values.end());
        const auto p = [&](unsigned q) { return values[(values.size() * q - 1U) / 100U]; };
        std::printf(",\"%s_us\":{\"p50\":%.3f,\"p90\":%.3f,\"p99\":%.3f}", label, p(50), p(90), p(99));
    }
};

unsigned number(std::string_view value) {
    unsigned n{};
    const auto* last = value.data() + value.size();
    const auto result = std::from_chars(value.data(), last, n);
    if (result.ec != std::errc{} || result.ptr != last || n > 1000000U)
        throw std::invalid_argument("invalid benchmark count or rank");
    return n;
}
} // namespace

int main(int argc, char** argv) try {
    using namespace strix::dist;
    strix::device::bind_hip_main(argc, argv);
    unsigned rank = 2, count = 500, warmup = 20;
    std::string transport = "usb4auto";
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (++i == argc) throw std::invalid_argument("missing value");
        if (arg == "--rank") rank = number(argv[i]);
        else if (arg == "--samples") count = number(argv[i]);
        else if (arg == "--warmup") warmup = number(argv[i]);
        else if (arg == "--transport") transport = argv[i];
        else throw std::invalid_argument("unknown benchmark option");
    }
    if (rank > 1 || !count || (transport != "usb4auto" && transport != "usb4gpu"))
        throw std::invalid_argument("--rank 0|1 [--transport usb4auto|usb4gpu] [--samples N] [--warmup N]");
    OpenTransportOptions opts;
    opts.usb.rank = rank;
    auto opened = open_transport(transport, opts);
    const auto layout = classify_link(opened.usb4_topology.streams, bool(opened.direct)).key();
    std::fprintf(stderr, "%s layout=%s\n", opened.receipt.c_str(), layout.c_str());
    Buffers b;
    b.init();
    Communicator comm({rank, 2U, 1U, 0x53504331U}, std::move(opened.host), std::move(opened.direct), capacity);
    PairAbortOnUnwind guard(&comm.transport(), rank);
    const auto table = comm.route_text();
    const auto route_crc = crc32c(std::as_bytes(std::span(table.data(), table.size())));
    const std::array<unsigned, 5> config{count, warmup, static_cast<unsigned>(transport == "usb4gpu"),
                                         static_cast<unsigned>(comm.device_exchange() != nullptr), route_crc};
    auto peer = config;
    comm.exchange_host(std::as_bytes(std::span(config)), std::as_writable_bytes(std::span(peer)), {4, 0, 0});
    if (config != peer) throw std::runtime_error("benchmark configuration mismatch");
    std::fprintf(stderr, "routes=%s\n", table.c_str());
    std::vector<unsigned char> check(capacity);
    std::uint64_t seq = 0;
    for (bool roundtrip : {false, true}) for (auto kib : sizes) for (auto gap : gaps) {
        const std::size_t bytes = kib * 1024U;
        const auto& routes = comm.routes();
        const auto path = comm.host_routed(bytes) ? RoutePath::host : route_path(routes[route_index(routes, bytes)]);
        Samples samples(count);
        // Keep reporting and case transitions out of the measured idle interval.
        comm.exchange_host(std::as_bytes(std::span(config)), std::as_writable_bytes(std::span(peer)), {4, kib, ++seq});
        auto previous = Clock::now();
        for (unsigned i = 0; i < count + warmup; ++i) {
            if (gap) {
                const auto deadline = previous + std::chrono::microseconds(gap);
                if (gap > 150U) std::this_thread::sleep_until(deadline - std::chrono::microseconds(100));
                while (Clock::now() < deadline) {}
            }
            const auto start = Clock::now();
            const auto pattern = static_cast<unsigned char>((i + 91U * rank) % 251U);
            hip_check(hipMemsetAsync(b.send, pattern, bytes, b.stream));
            hip_check(hipEventRecord(b.begin, b.stream));
            if (roundtrip) {
                // Echo the received device bytes. No local host bounce outside the communicator.
                void* payload = rank == 0 ? b.send : b.recv;
                if (!comm.transfer(b.stream, rank == 0, payload, bytes, {2, kib, ++seq}) ||
                    !comm.transfer(b.stream, rank == 1, b.recv, bytes, {3, kib, ++seq}))
                    throw std::runtime_error("route lacks one-way transfer");
            } else {
                comm.exchange(b.stream, b.send, b.recv, bytes, {1, kib, ++seq});
            }
            hip_check(hipEventRecord(b.end, b.stream));
            hip_check(hipEventSynchronize(b.end));
            const auto done = Clock::now();
            float elapsed = 0;
            hip_check(hipEventElapsedTime(&elapsed, b.begin, b.end));
            if (i >= warmup) {
                using Us = std::chrono::duration<double, std::micro>;
                samples.wall.push_back(Us(done - start).count());
                samples.gpu.push_back(double(elapsed) * 1000.0);
                samples.idle.push_back(Us(start - previous).count());
            }
            previous = done;
        }
        comm.check_exchanges();
        hip_check(hipMemcpy(check.data(), b.recv, bytes, hipMemcpyDeviceToHost));
        const auto source = roundtrip ? 0U : 1U - rank;
        const auto expected = (count + warmup - 1U + 91U * source) % 251U;
        if (!std::all_of(check.begin(), check.begin() + static_cast<std::ptrdiff_t>(bytes),
                         [expected](unsigned char value) { return value == expected; }))
            throw std::runtime_error("received payload mismatch");
        std::printf("{\"rank\":%u,\"layout\":\"%s\",\"transport\":\"%s\",\"path\":\"%s\",\"operation\":\"%s\","
                    "\"kib\":%u,\"gap_us\":%u,\"samples\":%u,\"warmup\":%u",
                    rank, layout.c_str(), transport.c_str(), route_path_name(path), roundtrip ? "dispatch-return" : "exchange",
                    kib, gap, count, warmup);
        Samples::report("wall", samples.wall);
        Samples::report("gpu_exposed", samples.gpu);
        Samples::report("actual_gap", samples.idle);
        std::puts("}");
        std::fflush(stdout);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "spaced benchmark: %s\n", e.what());
    return 1;
}
