// Device producer -> checked link -> device consumer, without model weights.
#include "strix/device/hip_gate.hpp"
#include "strix/device/process_topology.hpp"
#include "strix/dist/cooperative_channel_hip.hpp"
#include "strix/dist/communicator_hip.hpp"
#include "strix/dist/link_layout.hpp"
#include "strix/dist/lockstep_link_hip.hpp"
#include "strix/dist/open_transport.hpp"
#include "strix/dist/replay_ring.hpp"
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
    hipEvent_t begin{}, computed{}, end{};
    void* send{};
    void* recv{};
    void init(std::size_t bytes = capacity) {
        hip_check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        hip_check(hipEventCreate(&begin));
        hip_check(hipEventCreate(&end));
        hip_check(hipEventCreate(&computed));
        hip_check(hipMalloc(&send, bytes));
        hip_check(hipMalloc(&recv, bytes));
    }
    ~Buffers() {
        if (computed) (void)hipEventDestroy(computed);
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

namespace coop = strix::dist::coop;
__global__ void send_pattern(coop::Transaction job, coop::Frame frame) {
    if (!threadIdx.x) *job.header = frame;
    for (unsigned j = threadIdx.x; j < frame.bytes / 4U; j += blockDim.x)
        static_cast<unsigned*>(job.tx.data)[j] = static_cast<unsigned>(frame.ticket) + j;
    coop::publish_frame(job.tx);
}

__global__ void compute_delay(std::uint64_t ticks) {
    const auto start = static_cast<std::uint64_t>(wall_clock64());
    while (static_cast<std::uint64_t>(wall_clock64()) - start < ticks) {}
}

__global__ void echo_pattern(coop::Frame frame, const unsigned* input, strix::dist::ProducerStage tx) {
    for (unsigned j = threadIdx.x; j < frame.reply_bytes / 4U; j += blockDim.x)
        static_cast<unsigned*>(tx.data)[j] = input[j % (frame.bytes / 4U)];
    coop::publish_frame(tx);
}

constexpr unsigned full_messages = 48U, tail_bytes = 128U;
constexpr unsigned messages = full_messages + 1U;

// Outside the timed interval, generate or check every word of every message.
// Separate slots catch missed writes, reordering and a stale short tail. The
// failure word remains set until this size band is checked on the host.
template<bool verify>
__global__ void pass_pattern(unsigned* tx, unsigned* rx, unsigned words, unsigned pass,
                             unsigned rank, unsigned* failure) {
    constexpr unsigned tail_words = tail_bytes / sizeof(unsigned);
    const auto n = full_messages * words + tail_words;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const unsigned expected = ((rank << 31U) | (pass << 6U) | (i / words)) ^ (i * 0x9e3779b9U);
        if constexpr (verify) {
            if (rx[i] != expected) atomicOr(failure, 1U);
        } else {
            tx[i] = expected;
            rx[i] = ~(expected ^ 0x80000000U);
        }
    }
}

// Measure a complete GPU pass. Subtract the programmed wall-clock work and
// amortize the exposed remainder (including dispatch gaps) over 49 messages.
int lockstep_ep2(unsigned rank, const std::string& transport, unsigned count, unsigned warmup) {
    using namespace strix::dist;
    constexpr std::array payloads{4608U, 16384U, 36864U, 65536U, 167936U, 331776U};
    OpenTransportOptions opts;
    opts.usb.rank = rank;
    auto opened = open_transport(transport, opts);
    const auto layout = classify_link(opened.usb4_topology.streams, bool(opened.direct)).key();
    std::fprintf(stderr, "%s layout=%s\n", opened.receipt.c_str(), layout.c_str());
    if (transport == "usb4gpu" && !opened.direct)
        throw std::runtime_error("lockstep benchmark requires the requested Direct rings");
    Buffers b;
    b.init(full_messages * payloads.back() + tail_bytes + sizeof(unsigned));
    lockstep::LockstepLink link(std::move(opened), rank, payloads.back(), b.stream);
    PairAbortOnUnwind guard(&link.transport(), rank);
    const auto& schedule = link.schedule();
    std::array<unsigned, 6U + payloads.size()> config{
        0x45503202U, count, warmup, unsigned(transport == "usb4gpu"), full_messages, tail_bytes};
    std::copy(payloads.begin(), payloads.end(), config.begin() + 6);
    auto peer = config;
    link.exchange_host(std::as_bytes(std::span(config)), std::as_writable_bytes(std::span(peer)));
    if (peer != config) throw std::runtime_error("lockstep benchmark configuration mismatch");
    int device{}, khz{};
    hip_check(hipGetDevice(&device));
    hip_check(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device));
    if (khz <= 0) throw std::runtime_error("missing GPU wall clock rate");
    auto* tx = static_cast<unsigned*>(b.send);
    auto* rx = static_cast<unsigned*>(b.recv);
    for (const auto bytes : payloads) {
        Samples samples(count);
        std::array<unsigned, messages> pass{};
        pass.fill(bytes);
        pass.back() = tail_bytes;
        const auto before = link.direct_stats();
        const auto exchanges = link.exchanges();
        const auto direct = link.direct_exchanges();
        const unsigned words = bytes / sizeof(unsigned);
        auto* failure = rx + full_messages * words + tail_bytes / sizeof(unsigned);
        hip_check(hipMemsetAsync(failure, 0, sizeof(unsigned), b.stream));
        for (unsigned i = 0; i < warmup + count; ++i) {
            pass_pattern<false><<<256, 256, 0, b.stream>>>(tx, rx, words, i, rank, failure);
            hip_check(hipGetLastError());
            hip_check(hipStreamSynchronize(b.stream));
            const auto start = Clock::now();
            hip_check(hipEventRecord(b.begin, b.stream));
            std::uint64_t work = 0;
            for (unsigned j = 0; j < messages; ++j) {
                const auto ticks = std::uint64_t(khz) * (150U + (j % 5U) * 50U) / 1000U;
                work += ticks;
                compute_delay<<<1, 64, 0, b.stream>>>(ticks);
                hip_check(hipGetLastError());
                const auto next = schedule.next_direct(pass, j, i + 1U < warmup + count);
                link.exchange(b.stream, tx + j * words, rx + j * words, pass[j], next,
                              {j == full_messages ? 3U : 2U, j, i});
            }
            hip_check(hipEventRecord(b.end, b.stream));
            hip_check(hipEventSynchronize(b.end));
            const auto elapsed = Clock::now() - start;
            link.check();
            if (i >= warmup) {
                float ms{};
                hip_check(hipEventElapsedTime(&ms, b.begin, b.end));
                samples.wall.push_back(std::chrono::duration<double, std::micro>(elapsed).count());
                samples.gpu.push_back(double(ms) * 1000.);
                samples.idle.push_back((samples.gpu.back() - double(work) * 1000. / khz) / messages);
            }
            pass_pattern<true><<<256, 256, 0, b.stream>>>(tx, rx, words, i, 1U - rank, failure);
            hip_check(hipGetLastError());
        }
        link.quiesce(b.stream);
        unsigned failed{};
        hip_check(hipMemcpy(&failed, failure, sizeof(failed), hipMemcpyDeviceToHost));
        if (failed) throw std::runtime_error("lockstep payload mismatch");
        const auto after = link.direct_stats();
        const auto gpu = link.direct_exchanges() - direct;
        const auto total = link.exchanges() - exchanges;
        const auto misses = after.prepost_misses - before.prepost_misses;
        const auto chunks = after.exchanges - before.exchanges;
        if (misses || (schedule.direct_capacity >= bytes && chunks != gpu))
            throw std::runtime_error("unexpected Direct scratch exchange in lockstep pass");
        std::printf("{\"rank\":%u,\"layout\":\"%s\",\"transport\":\"%s\",\"operation\":\"lockstep-ep2\","
                    "\"bytes\":%u,\"samples\":%u,\"warmup\":%u,\"channel_bytes\":%zu,\"direct_capacity\":%zu,"
                    "\"direct_calls\":%llu,\"channel_calls\":%llu,\"direct_chunks\":%llu,"
                    "\"preposted\":%llu,\"prepost_misses\":%llu,\"verified_messages\":%llu",
                    rank, layout.c_str(), transport.c_str(), bytes, count, warmup,
                    schedule.channel_bytes, schedule.direct_capacity,
                    static_cast<unsigned long long>(gpu), static_cast<unsigned long long>(total - gpu),
                    static_cast<unsigned long long>(chunks), static_cast<unsigned long long>(after.preposted - before.preposted),
                    static_cast<unsigned long long>(misses), static_cast<unsigned long long>(total));
        Samples::report("wall_total", samples.wall);
        Samples::report("gpu_total", samples.gpu);
        Samples::report("exposed_wire", samples.idle);
        std::puts("}");
        std::fflush(stdout);
    }
    return 0;
}

// The same pass as one recorded graph per phase (or eager with the replay
// options: a fixed gap, one payload size, a ring limit). Uniform payloads.
int lockstep_replay(unsigned rank, const std::string& transport, unsigned count, unsigned warmup, bool graph, bool burst,
                    unsigned gap_us, unsigned only_bytes, unsigned pulse, unsigned rings) {
    using namespace strix::dist;
    constexpr std::array sizes_to_test{4608U, 16384U, 36864U, 65536U, 167936U, 331776U};
    if (only_bytes && (only_bytes < 128U || only_bytes % 4U))
        throw std::invalid_argument("payload needs a 128-byte head and whole words");
    const std::span<const unsigned> payloads = only_bytes ? std::span<const unsigned>(&only_bytes, 1U)
                                                        : std::span<const unsigned>(sizes_to_test);
    if (rings && (transport != "usb4gpu" || rings > gpu_direct_max_links))
        throw std::invalid_argument("--rings needs an admitted direct ring count");
    OpenTransportOptions opts;
    opts.usb.rank = rank;
    opts.replay_coherent = graph;
    opts.direct_limit = rings;
    auto opened = open_transport(transport, opts);
    const auto layout = classify_link(opened.usb4_topology.streams, bool(opened.direct)).key();
    if (pulse && !opened.direct) throw std::invalid_argument("control pulse requires direct");
    std::fprintf(stderr, "%s layout=%s\n", opened.receipt.c_str(), layout.c_str());
    Buffers b;
    b.init(payloads.back());
    lockstep::LockstepLink link(std::move(opened), rank, payloads.back(), b.stream);
    PairAbortOnUnwind guard(&link.transport(), rank);
    const std::array config{count, warmup, unsigned(transport == "usb4gpu"), unsigned(graph), unsigned(burst),
                            gap_us, only_bytes, pulse, rings};
    auto peer = config;
    link.exchange_host(std::as_bytes(std::span(config)), std::as_writable_bytes(std::span(peer)));
    if (peer != config) throw std::runtime_error("lockstep benchmark configuration mismatch");
    int device{}, khz{};
    hip_check(hipGetDevice(&device));
    hip_check(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device));
    if (khz <= 0) throw std::runtime_error("missing GPU wall clock rate");
    std::unique_ptr<lockstep::LockstepGraph> replay;
    if (graph) replay = std::make_unique<lockstep::LockstepGraph>(link);
    if (pulse && !graph) throw std::invalid_argument("control pulse requires graph");
    link.configure_pulse(pulse);
    for (const auto bytes : payloads) {
        const auto initial = link.direct_stats();
        const auto initial_pulses = link.pulses();
        const auto before = link.exchanges();
        const auto captures = graph ? replay->captures() : 0U;
        std::array<std::uint64_t, 49> delays{};
        std::uint64_t work = 0;
        for (unsigned j = 0; j < delays.size() && !burst; ++j) {
            delays[j] = std::uint64_t(khz) * (gap_us ? gap_us : 150U + (j % 5U) * 50U) / 1000U;
            work += delays[j];
        }
        Samples samples(count);
        for (unsigned i = 0; i < warmup + count; ++i) {
            hip_check(hipMemsetAsync(b.send, int((i + rank) % 251U), bytes, b.stream));
            hip_check(hipEventRecord(b.begin, b.stream));
            const auto body = [&] {
                for (unsigned j = 0; j < delays.size(); ++j) {
                    if (!burst) {
                        compute_delay<<<1, 64, 0, b.stream>>>(delays[j]);
                        hip_check(hipGetLastError());
                    }
                    const auto next = j == 47U ? 128U : j == 48U && i + 1U == warmup + count ? 0U : bytes;
                    link.exchange(b.stream, b.send, b.recv, j == 48U ? 128U : bytes, next,
                                  {j == 48U ? 3U : 2U, j, i});
                }
            };
            const auto started = Clock::now();
            if (graph) replay->run(bytes, 1, delays.size(), body);
            else body();
            const auto enqueued = Clock::now();
            hip_check(hipEventRecord(b.end, b.stream));
            hip_check(hipEventSynchronize(b.end));
            link.check();
            if (i >= warmup) {
                float ms{};
                hip_check(hipEventElapsedTime(&ms, b.begin, b.end));
                samples.gpu.push_back(double(ms) * 1000.);
                samples.idle.push_back((samples.gpu.back() - double(work) * 1000. / khz) / 49.);
                samples.wall.push_back(std::chrono::duration<double, std::micro>(enqueued - started).count() / 49.);
            } else if (graph && i < kReplayRingEpochs * 2U) {
                std::vector<unsigned char> payload(bytes);
                hip_check(hipMemcpy(payload.data(), b.recv, bytes, hipMemcpyDeviceToHost));
                const auto expected = (i + 1U - rank) % 251U;
                if (!std::all_of(payload.begin(), payload.end(), [=](unsigned char v) { return v == expected; }))
                    throw std::runtime_error("replay phase payload mismatch");
            }
        }
        link.quiesce(b.stream);
        std::vector<unsigned char> check(bytes);
        hip_check(hipMemcpy(check.data(), b.recv, bytes, hipMemcpyDeviceToHost));
        const auto expected = (count + warmup - rank) % 251U;
        if (!std::all_of(check.begin(), check.end(), [expected](unsigned char v) { return v == expected; }))
            throw std::runtime_error("lockstep payload mismatch");
        std::printf("{\"rank\":%u,\"layout\":\"%s\",\"transport\":\"%s\",\"operation\":\"lockstep-ep2\","
                    "\"bytes\":%u,\"samples\":%u,\"warmup\":%u,\"prepost_misses\":%llu",
                    rank, layout.c_str(), transport.c_str(), bytes, count, warmup,
                    static_cast<unsigned long long>(link.prepost_misses()));
        std::printf(",\"gap_us\":%u,\"ring_limit\":%u,\"pulse_us\":%u,\"pulses\":%llu", gap_us, rings, pulse,
                    static_cast<unsigned long long>(link.pulses() - initial_pulses));
        const auto stats = link.direct_stats();
        const auto issued = link.exchanges() - before;
        if (issued != std::uint64_t{49} * (warmup + count) ||
            (graph && replay->captures() - captures != std::min(kReplayRingEpochs, warmup + count)))
            throw std::runtime_error("missing lockstep messages or phases");
        const auto us = 1e6 / static_cast<double>(issued);
        std::printf(",\"graph\":%u,\"burst\":%u,\"captures\":%u,\"messages\":%llu,"
                    "\"submit_us\":%.3f,\"rx_wait_us\":%.3f,\"preposted\":%llu,\"ring_tx_bytes\":[",
                    unsigned(graph), unsigned(burst), graph ? replay->captures() - captures : 0U,
                    static_cast<unsigned long long>(issued), (stats.submit - initial.submit) * us,
                    (stats.rx_wait - initial.rx_wait) * us,
                    static_cast<unsigned long long>(stats.preposted - initial.preposted));
        for (std::size_t j = 0; j < stats.ring_bytes.size(); ++j)
            std::printf("%s%llu", j ? "," : "", static_cast<unsigned long long>(stats.ring_bytes[j] - initial.ring_bytes[j]));
        std::printf("]");
        Samples::report("enqueue", samples.wall);
        Samples::report("gpu_total", samples.gpu);
        Samples::report("exposed_wire", samples.idle);
        std::puts("}");
        std::fflush(stdout);
    }
    return 0;
}

int asymmetric(unsigned rank, const std::string& transport, unsigned count, unsigned warmup, unsigned spin) {
    const auto& topo = strix::device::process_topology(static_cast<int>(rank), transport);
    auto opened = coop::open_cooperative_channel(&topo, rank, transport, false);
    strix::dist::PairAbortOnUnwind guard(opened.host.get(), rank);
    const auto layout = strix::dist::classify_link(opened.usb4_topology.streams, bool(opened.direct)).key();
    const auto direct = opened.direct ? opened.direct->capacity() : 0U;
    const std::array<std::uint64_t, 5> config{count, warmup, spin, direct, transport == "usb4gpu" ? 1U : 0U};
    auto peer = config;
    opened.host->exchange(std::as_bytes(std::span(config)), std::as_writable_bytes(std::span(peer)));
    if (peer != config) throw std::runtime_error("asymmetric benchmark configuration mismatch");
    Buffers b;
    b.init();
    int device{}, khz{};
    hip_check(hipGetDevice(&device));
    hip_check(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device));
    if (khz <= 0) throw std::runtime_error("missing GPU wall clock rate");
    const auto delay = [&](unsigned us, hipStream_t stream) {
        if (!us) return;
        compute_delay<<<1, 64, 0, stream>>>(static_cast<std::uint64_t>(khz) * us / 1000U);
        hip_check(hipGetLastError());
    };
    coop::HipAsyncChannel channel(opened, rank, capacity, spin);
    if (rank) {
        channel.serve(b.stream, [&](coop::Frame frame, const void* input, strix::dist::ProducerStage tx, hipStream_t queue) {
            if (frame.tag > 800U || frame.bytes % 4U || frame.reply_bytes % 4U)
                throw std::runtime_error("invalid overlap frame");
            delay(frame.tag, queue);
            echo_pattern<<<1, 256, 0, queue>>>(frame, static_cast<const unsigned*>(input), tx);
            hip_check(hipGetLastError());
        });
        return 0;
    }
    channel.start();
    struct Shape { unsigned tx, rx; };
    for (auto shape : {Shape{4096, 16}, Shape{8192, 32}, Shape{32768, 128}, Shape{73728, 256},
                       Shape{4096, 36864}, Shape{32768, 65536}, Shape{73728, 184320}, Shape{73728, 294912}}) {
        std::vector<double> empty;
        for (unsigned us : {0U, 50U, 100U, 200U, 400U, 800U}) {
            std::vector<double> residual, total;
            for (unsigned i = 0; i < warmup + count; ++i) {
                auto job = channel.reserve();
                const coop::Frame frame{job.tx.token, us, 1, shape.tx, shape.rx, 0, 0};
                hip_check(hipEventRecord(b.begin, b.stream));
                send_pattern<<<1, 256, 0, b.stream>>>(job, frame);
                hip_check(hipGetLastError());
                delay(us, b.stream);
                hip_check(hipEventRecord(b.computed, b.stream));
                channel.acquire(job, b.stream);
                hip_check(hipEventRecord(b.end, b.stream));
                hip_check(hipEventSynchronize(b.end));
                channel.check();
                if (i >= warmup) {
                    float ms{};
                    hip_check(hipEventElapsedTime(&ms, b.begin, b.end));
                    total.push_back(double(ms) * 1000.0);
                    hip_check(hipEventElapsedTime(&ms, b.computed, b.end));
                    residual.push_back(double(ms) * 1000.0);
                }
                if (i + 1U == warmup + count) {
                    const auto* words = static_cast<const unsigned*>(job.host_reply);
                    for (unsigned j = 0; j < shape.rx / 4U; ++j)
                        if (words[j] != static_cast<unsigned>(frame.ticket) + j % (shape.tx / 4U))
                            throw std::runtime_error("cooperative echo mismatch");
                }
            }
            if (!us) { empty = std::move(total); continue; }
            std::printf("{\"rank\":0,\"layout\":\"%s\",\"transport\":\"%s\",\"operation\":\"asymmetric-overlap\","
                        "\"tx_path\":\"%s\",\"rx_path\":\"%s\",\"tx_bytes\":%u,\"rx_bytes\":%u,\"compute_us\":%u,"
                        "\"idle_spin_us\":%u,\"samples\":%u,\"warmup\":%u", layout.c_str(), transport.c_str(),
                        shape.tx <= direct ? "direct" : "host", shape.rx <= direct ? "direct" : "host",
                        shape.tx, shape.rx, us, spin, count, warmup);
            Samples::report("gpu_exposed", empty);
            Samples::report("uncovered_link", residual);
            Samples::report("gpu_total", total);
            std::puts("}");
            std::fflush(stdout);
        }
    }
    channel.stop();
    return 0;
}
} // namespace

int main(int argc, char** argv) try {
    using namespace strix::dist;
    strix::device::bind_hip_main(argc, argv);
    unsigned rank = 2, count = 500, warmup = 20;
    std::string transport = "usb4auto", mode = "spaced";
    unsigned spin = 2000, gap_us = 0, only_bytes = 0, pulse = 0, rings = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (++i == argc) throw std::invalid_argument("missing value");
        if (arg == "--rank") rank = number(argv[i]);
        else if (arg == "--samples") count = number(argv[i]);
        else if (arg == "--warmup") warmup = number(argv[i]);
        else if (arg == "--mode") mode = argv[i];
        else if (arg == "--rings") rings = number(argv[i]);
        else if (arg == "--pulse") pulse = number(argv[i]);
        else if (arg == "--gap-us") gap_us = number(argv[i]);
        else if (arg == "--bytes") only_bytes = number(argv[i]);
        else if (arg == "--idle-spin-us") spin = number(argv[i]);
        else if (arg == "--transport") transport = argv[i];
        else throw std::invalid_argument("unknown benchmark option");
    }
    if (rank > 1 || !count || (transport != "usb4auto" && transport != "usb4gpu"))
        throw std::invalid_argument("--rank 0|1 [--transport usb4auto|usb4gpu] [--samples N] [--warmup N]");
    const bool replay_options = gap_us || only_bytes || pulse || rings;
    if (mode == "lockstep-ep2" && !replay_options) return lockstep_ep2(rank, transport, count, warmup);
    if (mode == "lockstep-ep2" || mode == "lockstep-graph" || mode == "lockstep-burst")
        return lockstep_replay(rank, transport, count, warmup, mode != "lockstep-ep2", mode == "lockstep-burst",
                               gap_us, only_bytes, pulse, rings);
    if (mode == "asymmetric-overlap") return asymmetric(rank, transport, count, warmup, spin);
    if (mode != "spaced") throw std::invalid_argument("--mode spaced|asymmetric-overlap|lockstep-ep2|lockstep-graph|lockstep-burst");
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
