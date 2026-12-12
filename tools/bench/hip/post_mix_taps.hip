// No-model identity and timing fixture for the actual resident HIP tap owner. Run via post_mix_ab.py.
// The synthetic five-column plane crosses a physical wrap. Reference values are computed on the host.
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/spec/dflash/post_mix_drafter.hpp"
#include "spec/dflash/post_mix_target.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
namespace df = strix::spec::dflash;
namespace tap = strix::spec::target_tap;
namespace gpu = df::device_ops::gpu;
using strix::spec::TargetTapPoint;
using df::device_ops::check;
using Input = strix::exec::DraftGraphInput;

constexpr unsigned hidden = 2048U, streams = 4U, window = 2048U, block = 8U, capacity = 8192U;
constexpr std::array<unsigned, 5U> layers{1U, 2U, 3U, 4U, 5U};
constexpr unsigned slots = df::post_mix_tap_ring(capacity, window, block);
constexpr unsigned width = hidden * static_cast<unsigned>(layers.size());
constexpr unsigned first = slots - window / 2U;
static_assert(first < slots && first + window > slots && first + window <= capacity);

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Stream {
    hipStream_t value{};
    Stream() { check(hipStreamCreateWithFlags(&value, hipStreamNonBlocking), "create stream"); }
    ~Stream() { (void)hipStreamDestroy(value); }
};

struct Event {
    hipEvent_t value{};
    Event() { check(hipEventCreate(&value), "create timing event"); }
    ~Event() { (void)hipEventDestroy(value); }
};

struct Graph {
    hipGraph_t graph{};
    hipGraphExec_t executable{};
    ~Graph() {
        if (executable) (void)hipGraphExecDestroy(executable);
        if (graph) (void)hipGraphDestroy(graph);
    }
};

void graph_check(const df::PostMixState& state, const std::vector<std::uint16_t>& reference) {
    const auto stream = state.stream();
    gpu::Buffer<Input> input(1U);
    gpu::Buffer<float> output(block * width);
    gpu::Buffer<unsigned> status(1U);
    const df::row_ops::WidenGraphTaps widen{input.data(), output.data(), width, status.data()};
    Graph g;
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "start graph");
    if (state.facts().tap_ring)
        df::device_ops::transform<true>(block * width, df::row_ops::WidenRingGraphTaps{widen, slots - 1U, block * width},
                                        stream, "record ring");
    else
        df::device_ops::transform<true>(block * width, widen, stream, "record flat");
    check(hipStreamEndCapture(stream, &g.graph), "end graph");
    check(hipGraphInstantiate(&g.executable, g.graph, nullptr, nullptr, 0), "instantiate graph");
    std::vector<float> wide(block * width);
    for (const auto [start, count] : std::array<std::array<unsigned, 2>, 4>{{
             {slots - 3U, block}, {slots - 2U, 5U}, {first + window - 1U, 1U}, {first, 0U}}}) {
        const Input descriptor{state.committed_taps().data(), start, count, start + count, 0U, true};
        check(hipMemsetAsync(status.data(), 0xff, sizeof(unsigned), stream), "seed graph failure");
        check(hipMemcpyAsync(input.data(), &descriptor, sizeof(Input), hipMemcpyHostToDevice, stream), "graph input");
        check(hipGraphLaunch(g.executable, stream), "run graph");
        unsigned word = 1U;
        check(hipMemcpyAsync(wide.data(), output.data(), wide.size() * sizeof(float), hipMemcpyDeviceToHost, stream),
              "download graph output");
        check(hipMemcpyAsync(&word, status.data(), sizeof(word), hipMemcpyDeviceToHost, stream), "graph status");
        gpu::synchronize(stream);
        require(word == 0U, "graph retained a stale failure");
        for (std::size_t i = 0U; i < wide.size(); ++i) {
            const auto v = i < count * width ? reference[(start - first) * width + i] : 0U;
            require(std::bit_cast<unsigned>(wide[i]) == (unsigned{v} << 16U), "wrapped graph or padded row mismatch");
        }
    }
}

template <class T>
void fixture(TargetTapPoint point, unsigned padding, unsigned iterations) {
    const unsigned elements = hidden * (point == TargetTapPoint::block_input ? 1U : streams);
    const unsigned pitch = elements + padding / static_cast<unsigned>(sizeof(T));
    constexpr unsigned delta = 16U;
    std::vector<T> host(std::size_t{pitch} * window + delta * layers.size());
    for (std::size_t i = 0U; i < host.size(); ++i) {
        const unsigned random = static_cast<unsigned>(i) * 2654435761U;
        const float value = static_cast<float>(static_cast<int>(random >> 13U) - 262144) / 65536.0F;
        if constexpr (std::is_same_v<T, float>) host[i] = value;
        else host[i] = tap::bits(value);
    }
    gpu::Buffer<T> source(host.size());
    check(hipMemcpy(source.data(), host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice), "upload rows");
    std::vector<std::uint16_t> reference(window * width), result(reference.size());
    for (unsigned r = 0U; r < window; ++r)
        for (unsigned t = 0U; t < layers.size(); ++t)
            for (unsigned c = 0U; c < hidden; ++c) {
                const T* const at = host.data() + r * pitch + t * delta + c;
                auto bits = tap::bits(*at);
                if (point == TargetTapPoint::post_mix_stream_mean) {
                    float sum = 0.0F;
                    for (unsigned s = 0U; s < streams; ++s) sum += tap::widen(at[s * hidden]);
                    bits = tap::bits(sum / static_cast<float>(streams));
                }
                reference[r * width + t * hidden + c] = bits;
            }

    Stream reader, producer, other;
    Event begin, end;
    std::array<std::unique_ptr<df::PostMixState>, 4U> states;
    std::array<std::vector<float>, 4U> samples;
    for (unsigned arm = 0U; arm < states.size(); ++arm) {
        df::PostMixFacts facts;
        facts.hidden = hidden;
        facts.streams = streams;
        facts.target_layers = layers.back() + 2U;
        facts.vocab = 1U;
        facts.tap_layers.assign(layers.begin(), layers.end());
        facts.point = point;
        facts.max_positions = capacity;
        facts.window = window;
        facts.tap_batch = (arm & 1U) != 0U;
        facts.tap_ring = (arm & 2U) ? slots : 0U;
        facts.draft_graph = true;
        states[arm] = std::make_unique<df::PostMixState>(facts, reader.value);
    }
    // Discard the first pass of every arm. The correctness pass alternates producers. Timed passes use one
    // producer so the HIP event interval measures the entire queue of copies, including any starvation.
    for (unsigned round = 0U; round <= iterations; ++round) {
        for (unsigned i = 0U; i < states.size(); ++i) {
            const auto arm = (i + round) % states.size();
            auto& state = *states[arm];
            state.begin_sequence();
            const auto launches = state.tap_launches();
            const auto pitched = state.pitched_launches();
            check(hipEventRecord(begin.value, producer.value), "start copies");
            for (unsigned t = 0U; t < layers.size(); ++t) {
                const auto stream = !round && (t & 1U) ? other.value : producer.value;
                for (unsigned r = 0U; r < window; ++r) {
                    const auto address = reinterpret_cast<std::uintptr_t>(source.data() + r * pitch + t * delta);
                    state.capture_step_row({layers[t], first + r, address, elements * sizeof(T), sizeof(T), 1U, stream});
                }
                state.finish_step();
            }
            check(hipEventRecord(end.value, producer.value), "finish copies");
            check(hipEventSynchronize(end.value), "wait for copies");
            float ms = 0.0F;
            check(hipEventElapsedTime(&ms, begin.value, end.value), "copy interval");
            if (round) samples[arm].push_back(ms);
            require(state.commit_through(first + window) && state.serves(first + window) && state.healthy(),
                    "tap ledger or producer order");
            const auto copies = layers.size() * (state.facts().tap_batch ? 1U : window);
            require(state.tap_launches() - launches == copies, "unexpected copy count");
            require(state.pitched_launches() - pitched == (state.facts().tap_batch && padding ? copies : 0U),
                    "unexpected pitched copy count");
            if (!round || round == iterations) {
                const auto plane = state.committed_taps();
                const auto n = state.facts().tap_ring ? window / 2U : window;
                check(hipMemcpy(result.data(), plane.data() + first * width, n * width * sizeof(std::uint16_t),
                                hipMemcpyDeviceToHost), "read first span");
                if (n != window)
                    check(hipMemcpy(result.data() + n * width, plane.data(), n * width * sizeof(std::uint16_t),
                                    hipMemcpyDeviceToHost), "read second span");
                require(result == reference, "tap plane differs from the host reference");
                graph_check(state, reference);
            }
        }
    }
    // Failure is sticky within a request. A following request clears it, including a start at a nonzero prefix.
    const T invalid = [] {
        if constexpr (std::is_same_v<T, float>) return std::numeric_limits<float>::infinity();
        else return static_cast<std::uint16_t>(0x7f80U);
    }();
    check(hipMemcpy(source.data(), &invalid, sizeof(T), hipMemcpyHostToDevice), "inject infinity");
    for (unsigned arm = 0U; arm < states.size(); ++arm) {
        auto& state = *states[arm];
        state.begin_sequence();
        // The sequence clear is on a different producer than the failing copy.
        state.capture(layers.back(), source.data() + pitch, sizeof(T), first, producer.value);
        for (unsigned r = 0U; r < block; ++r)
            state.capture_step_row({layers.front(), first + r, reinterpret_cast<std::uintptr_t>(source.data() + r * pitch),
                                    elements * sizeof(T), sizeof(T), 2U, other.value});
        state.finish_step();
        require(!state.healthy() && !state.healthy(), "non-finite tap accepted");
        state.begin_sequence();
        state.capture(layers.front(), source.data() + pitch, sizeof(T), first, producer.value);
        require(state.healthy() && !state.serves(first), "stale failure or history after a restart");
        auto& times = samples[arm];
        std::sort(times.begin(), times.end());
        const float median = (times[times.size() / 2U] + times[(times.size() - 1U) / 2U]) * 0.5F;
        std::printf("{\"point\":\"%s\",\"element_bytes\":%zu,\"padding\":%u,\"ring\":%u,\"batch\":%s,"
                    "\"rounds\":%u,\"copy_ms_median\":%.6f,\"identity\":\"EXACT\"}\n",
                    strix::spec::target_tap_point_name(point), sizeof(T), padding, state.facts().tap_ring,
                    state.facts().tap_batch ? "true" : "false", iterations, static_cast<double>(median));
    }
}
}  // namespace

int main(int argc, char** argv) try {
    unsigned iterations = 5U;
    if (argc == 2) {
        const std::string_view text(argv[1]);
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), iterations);
        require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() &&
                iterations > 0U && iterations <= 100U, "expected 1..100 timed rounds");
    } else require(argc == 1, "usage: post-mix-taps [rounds]");
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count < 1) return 77;
    require(count == 1, "make exactly one GPU visible to the fixture and engine");
    hipDeviceProp_t device{};
    check(hipGetDeviceProperties(&device, 0), "inspect device");
    const std::string_view arch(device.gcnArchName);
    require(arch.substr(0U, arch.find(':')) == "gfx1151" && device.warpSize == 32, "expected gfx1151 wave32");
    std::fprintf(stderr, "post-mix-device/v1 arch=%s name=\"%s\" wave=%d cu=%d bytes=%zu\n",
                 device.gcnArchName, device.name, device.warpSize, device.multiProcessorCount, device.totalGlobalMem);
    for (const auto point : {TargetTapPoint::block_input, TargetTapPoint::post_mix_stream0,
                             TargetTapPoint::post_mix_stream_mean})
        for (const unsigned padding : {0U, 256U}) {
            fixture<std::uint16_t>(point, padding, iterations);
            fixture<float>(point, padding, iterations);
        }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "post-mix fixture: %s\n", e.what());
    return 1;
}
