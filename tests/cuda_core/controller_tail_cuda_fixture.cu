// CONTROLLER TAIL fixture (sm_120a, no model): the two-launch controller tail (R1Forms.controller: norms + down, gate pair +
// controller + final norm) against the five-launch tail it replaces (pair norm, down, gate pair, controller, final norm),
// both lowered by exec::cuda_decode::lower_low_rank_controller_tail and bound through the production decode catalogue
// (same translation unit and flags as the engines' step programs).
//   identity: for every case the chain (forms: output split, the default mix) and the fused tail run on identical operands;
//             the output rows must be byte-identical. Cases: random operands over several magnitudes and epsilons, then
//             structured ones (zero weights, negative-zero weights, zero rows, a huge feature).
//   --bench N: graph replay of 96 controllers (distinct weights) per arm; prints us per controller.
// Device execution is an operator task: never registered with CTest.
#include "cuda/core/common.cuh"
#include "cuda/core/dense/bf16_rows.hpp"
#include "cuda/core/dense/controller_block_cuda.hpp"
#include "exec/catalog_cuda_decode.hpp"
#include "strix/cuda_core/norms.hpp"
#include "exec/cuda_decode_lowering.hpp"
#include "strix/device/runtime.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace decode = strix::exec::cuda_decode;
namespace native = strix::device::native;
using native::check;

constexpr unsigned kWidth = 2304U, kRank = 64U;
constexpr float kGuard = -1234.25F;

std::uint32_t next(std::uint32_t& seed) { return seed = seed * 1664525U + 1013904223U; }

float sample(std::uint32_t& seed, float scale) {
    return static_cast<float>(static_cast<int>(next(seed) >> 9U) - 4194304) * 0x1p-22F * scale;
}

std::uint16_t bf16_of(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
}

template <class T>
struct Device {
    T* data = nullptr;
    std::size_t count = 0;
    explicit Device(std::size_t n) : count(n) { check(cudaMalloc(reinterpret_cast<void**>(&data), n * sizeof(T)), "alloc"); }
    ~Device() { cudaFree(data); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void put(const std::vector<T>& values) {
        check(cudaMemcpy(data, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
        check(cudaDeviceSynchronize(), "uploaded");
    }
    std::vector<T> get() const {
        std::vector<T> values(count);
        check(cudaMemcpy(values.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return values;
    }
};

struct Weights {
    Device<std::uint16_t> down{std::size_t{kRank} * 2U * kWidth}, forget{std::size_t{kWidth} * kRank},
        gain{std::size_t{kWidth} * kRank}, scale{kWidth};
};

struct Case {
    const char* name;
    float down_sigma, gate_sigma, raw_scale, message_scale, epsilon;
    bool zero_down = false, negative_zero_gate = false, zero_raw = false, zero_message = false, huge = false;
};

void fill_weights(Weights& w, const Case& c, std::uint32_t seed) {
    std::vector<std::uint16_t> down(w.down.count), forget(w.forget.count), gain(w.gain.count), scale(w.scale.count);
    for (auto& v : down) v = c.zero_down ? std::uint16_t{0} : bf16_of(sample(seed, c.down_sigma));
    for (auto& v : forget) v = c.negative_zero_gate ? std::uint16_t{0x8000} : bf16_of(sample(seed, c.gate_sigma));
    for (auto& v : gain) v = c.negative_zero_gate ? std::uint16_t{0x8000} : bf16_of(sample(seed, c.gate_sigma));
    for (auto& v : scale) v = bf16_of(1.0F + sample(seed, 0.25F));
    w.down.put(down);
    w.forget.put(forget);
    w.gain.put(gain);
    w.scale.put(scale);
}

void fill_rows(Device<float>& raw, Device<float>& message, const Case& c, std::uint32_t seed) {
    std::vector<float> r(kWidth), m(kWidth);
    for (unsigned i = 0; i < kWidth; ++i) {
        r[i] = c.zero_raw ? 0.0F : sample(seed, i % 97U == 0U ? 8.0F * c.raw_scale : c.raw_scale);
        m[i] = c.zero_message ? 0.0F : sample(seed, c.message_scale);
    }
    if (c.huge) r[1234] = 4096.0F;
    raw.put(r);
    message.put(m);
}

void run(const strix::exec::KernelBinding& binding, cudaStream_t stream) { binding.fn(binding.args, binding.grid, stream); }

// One controller tail on the stream: the lowering decides the leaves.
void tail(const Weights& w, const Device<float>& raw, const Device<float>& message, Device<float>& output,
          Device<float>& scratch, float epsilon, decode::R1Forms forms, cudaStream_t stream, bool* fused_out = nullptr) {
    unsigned leaves = 0;
    bool fused = false;
    const auto add = [&](const auto& args, bool) {
        using Args = std::remove_cvref_t<decltype(args)>;
        ++leaves;
        if constexpr (std::is_same_v<Args, decode::ControllerTailDown>) fused = true;
        run(decode::bind(args), stream);
    };
    decode::lower_low_rank_controller_tail(kWidth, kRank, epsilon, std::span<const float>(raw.data, kWidth), message.data,
                                           std::span<float>(output.data, kWidth), std::span<float>(scratch.data, scratch.count),
                                           w.down.data, w.forget.data, w.gain.data, w.scale.data, add, forms);
    if (fused_out) *fused_out = fused;
    if (fused != forms.controller || leaves != (fused ? 2U : 5U)) throw std::runtime_error("unexpected tail leaves");
}

// Use the same grouped MMA3 and final norm as the eager controller.
struct GroupedReference {
    cudaStream_t queue;
    [[nodiscard]] cudaStream_t stream() const { return queue; }
    void check(cudaError_t status) const { native::check(status, "grouped controller reference"); }

    void dense(const float* input, unsigned width, unsigned rows,
               std::span<const strix::core::Bf16RowProjection> projections) {
        check(strix::cuda_core::enqueue_bf16_dense_rows(input, width, rows, projections, queue,
                                                       strix::cuda_core::DenseArith::mma3, nullptr));
    }

    void rms(const float* input, const std::uint16_t* scale, float* output, unsigned rows) {
        const strix::cuda_core::GroupedView shape{rows, 1U, kWidth};
        check(strix::cuda_core::rmsnorm_bf16(input, shape, scale, output, shape, 1e-6F, queue));
    }
};

void grouped_identity(const Weights& weights, cudaStream_t stream) {
    namespace mix = strix::core::residual_mix;
    namespace block = strix::core::controller_block;
    constexpr mix::LowRankController plan{kWidth, kRank, 2U, 1e-6F, true, true};
    const mix::ControllerWeights views{{}, weights.down.data, weights.forget.data, weights.gain.data, weights.scale.data};
    for (const auto rows : {2U, 8U, 16U}) {
        const auto elements = std::size_t{rows} * kWidth;
        Device<float> raw(elements), message(elements), reference(elements);
        Device<float> reference_scratch(plan.scratch_elements(rows)), fused_scratch(block::scratch_elements_for(rows, kWidth));
        std::uint32_t seed = 0x37A5U + rows;
        std::vector<float> raw_values(elements), messages(elements);
        for (auto& value : raw_values) value = sample(seed, 8.0F);
        for (auto& value : messages) value = sample(seed, 2.0F);
        raw.put(raw_values);
        message.put(messages);
        GroupedReference operations{stream};
        mix::enqueue_low_rank_controller_tail(plan, views, rows, {raw.data, elements}, {message.data, elements},
            {reference.data, elements}, {reference_scratch.data, reference_scratch.count}, operations);
        auto args = mix::detail::fused_controller_args(plan, views, rows, {raw.data, elements},
            nullptr, nullptr, message.data, raw.data, {fused_scratch.data, fused_scratch.count});
        args.norm_epsilon = plan.epsilon;
        check(strix::cuda_core::enqueue_controller_block(args, stream), "grouped controller");
        check(cudaStreamSynchronize(stream), "grouped controller sync");
        const auto expected = reference.get(), actual = raw.get();
        if (std::memcmp(expected.data(), actual.data(), elements * sizeof(float)) != 0)
            throw std::runtime_error("grouped controller output differs at " + std::to_string(rows) + " rows");
    }
    std::puts("controller-tail grouped identity: PASS rows=2,8,16");
}

void wide_controller(const Weights& weights, cudaStream_t stream) {
    namespace block = strix::core::controller_block;
    namespace cuda = strix::cuda_core;
    constexpr unsigned guard = 4U;
    const bool saved_pdl = cuda::pdl_enabled();
    for (const unsigned rows : {17U, 32U, 33U, 64U, 65U, 127U, 128U}) {
        const auto count = std::size_t{rows} * kWidth;
        const auto scratch_count = block::scratch_elements_for(rows, kWidth);
        Device<float> raw(count + 2U * guard), message(count), reference(count), scratch(scratch_count + 2U * guard);
        std::vector<float> raw_values(raw.count, kGuard), message_values(count);
        std::uint32_t seed = 0x37A5U + rows;
        for (auto& value : std::span(raw_values).subspan(guard, count)) value = sample(seed, 8.0F);
        for (auto& value : message_values) value = sample(seed, 2.0F);
        raw.put(raw_values);
        message.put(message_values);
        const block::Args wide{
            .raw = raw.data + guard, .message = message.data, .down = weights.down.data,
            .forget = weights.forget.data, .gain = weights.gain.data, .scale = weights.scale.data,
            .output = raw.data + guard, .rows = rows, .width = kWidth, .rank = kRank,
            .operand_epsilon = 1e-6F, .norm_epsilon = 1e-6F,
            .round_operands = true, .round_latent = true,
            .scratch = scratch.data + guard, .scratch_elements = scratch_count,
        };
        auto solo = wide;
        solo.rows = 1U;
        solo.scratch_elements = block::scratch_elements_for(1U, kWidth);
        cuda::pdl_enabled() = false;
        for (unsigned row = 0; row < rows; ++row) {
            const auto offset = std::size_t{row} * kWidth;
            solo.raw = wide.raw + offset;
            solo.message = wide.message + offset;
            solo.output = reference.data + offset;
            check(cuda::enqueue_controller_block(solo, stream), "singleton reference");
        }
        check(cudaStreamSynchronize(stream), "reference completion");
        const auto expected = reference.get();
        const std::vector<float> guard_scratch(scratch.count, kGuard);
        std::vector<float> eager;
        for (const bool pdl : {false, true}) {
            for (const bool graph : {false, true}) {
                raw.put(raw_values);
                scratch.put(guard_scratch);
                cuda::pdl_enabled() = pdl;
                cudaGraph_t captured = nullptr;
                cudaGraphExec_t executable = nullptr;
                if (graph) check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "wide capture");
                check(cuda::enqueue_controller_block(wide, stream, true), "wide controller");
                if (graph) {
                    check(cudaStreamEndCapture(stream, &captured), "wide end capture");
                    check(cudaGraphInstantiate(&executable, captured, 0), "wide instantiate");
                    check(cudaGraphLaunch(executable, stream), "wide replay");
                }
                check(cudaStreamSynchronize(stream), "wide completion");
                const auto actual = raw.get();
                if (graph) {
                    raw.put(raw_values);
                    check(cudaGraphLaunch(executable, stream), "wide scratch reuse");
                    check(cudaStreamSynchronize(stream), "wide replay completion");
                    if (const auto replay = raw.get(); std::memcmp(replay.data(), actual.data(),
                            actual.size() * sizeof(float)) != 0)
                        throw std::runtime_error("wide controller changed bytes on scratch reuse");
                    cudaGraphExecDestroy(executable);
                    cudaGraphDestroy(captured);
                }
                if (eager.empty()) eager = actual;
                else if (std::memcmp(eager.data(), actual.data(), actual.size() * sizeof(float)) != 0)
                    throw std::runtime_error("wide controller changed bytes across launch forms");
                const auto scratch_values = scratch.get();
                for (unsigned i = 0; i < guard; ++i) {
                    if (actual[i] != kGuard || actual[count + guard + i] != kGuard ||
                        scratch_values[i] != kGuard || scratch_values[scratch_count + guard + i] != kGuard)
                        throw std::runtime_error("wide controller wrote a guard word");
                }
            }
        }
        double squared_error = 0.0, squared_reference = 0.0;
        float max_error = 0.0F;
        for (std::size_t i = 0; i < count; ++i) {
            const float value = eager[guard + i], target = expected[i];
            if (!std::isfinite(value) || !std::isfinite(target))
                throw std::runtime_error("nonfinite wide controller");
            const double error = static_cast<double>(value) - static_cast<double>(target);
            squared_error += error * error;
            squared_reference += static_cast<double>(target) * static_cast<double>(target);
            max_error = std::max(max_error, std::abs(value - target));
        }
        const double relative_rms = std::sqrt(squared_error / squared_reference);
        if (max_error > 0.0625F || relative_rms > 0.006)
            throw std::runtime_error("wide controller differs from the singleton oracle at " + std::to_string(rows));
        std::printf("controller-tail Split-K: PASS rows=%u max_abs=%g relative_rms=%g\n",
                    rows, static_cast<double>(max_error), relative_rms);
    }
    cuda::pdl_enabled() = saved_pdl;
}

int identity() {
    const std::vector<Case> cases = {
        {"random-small", 0.02F, 0.1F, 1.0F, 0.5F, 1e-6F},
        {"random-wide", 0.05F, 0.3F, 24.0F, 3.0F, 1e-6F},
        {"random-eps5", 0.02F, 0.1F, 3.0F, 1.0F, 1e-5F},
        {"random-tiny", 0.001F, 0.01F, 0.01F, 0.01F, 1e-6F},
        {"random-large-gate", 0.1F, 2.0F, 8.0F, 8.0F, 1e-6F},
        {"zero-down", 0.02F, 0.1F, 1.0F, 0.5F, 1e-6F, true},
        {"negative-zero-gate", 0.02F, 0.1F, 1.0F, 0.5F, 1e-6F, false, true},
        {"zero-raw", 0.02F, 0.1F, 1.0F, 0.5F, 1e-6F, false, false, true},
        {"zero-message", 0.02F, 0.1F, 1.0F, 0.5F, 1e-6F, false, false, false, true},
        {"zero-rows", 0.02F, 0.1F, 1.0F, 0.5F, 1e-6F, false, false, true, true},
        {"huge-feature", 0.02F, 0.1F, 1.0F, 0.5F, 1e-6F, false, false, false, false, true},
    };
    const decode::R1Forms chain{.bank_tiled = true, .output_split = true};
    const decode::R1Forms plain{};
    decode::R1Forms fused = chain;
    fused.controller = true;
    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream), "stream");
    Weights w;
    Device<float> raw(kWidth), message(kWidth), a(kWidth), b(kWidth), c(kWidth);
    Device<float> scratch_a(4U * kWidth + kRank), scratch_b(4U * kWidth + kRank), scratch_c(4U * kWidth + kRank);
    unsigned runs = 0, failures = 0;
    for (const auto& cs : cases) {
        for (unsigned repeat = 0; repeat < (std::string(cs.name).rfind("random", 0) == 0 ? 16U : 2U); ++repeat) {
            const std::uint32_t seed = 0x9E3779B9U * (repeat + 1U) + 17U * static_cast<unsigned>(runs);
            fill_weights(w, cs, seed);
            fill_rows(raw, message, cs, seed ^ 0xABCDEF01U);
            const std::vector<float> guard(kWidth, kGuard);
            a.put(guard);
            b.put(guard);
            c.put(guard);
            tail(w, raw, message, a, scratch_a, cs.epsilon, chain, stream);
            tail(w, raw, message, b, scratch_b, cs.epsilon, fused, stream);
            tail(w, raw, message, c, scratch_c, cs.epsilon, plain, stream);
            check(cudaStreamSynchronize(stream), "arms");
            const auto x = a.get(), y = b.get(), z = c.get();
            unsigned bad = 0, bad_plain = 0;
            for (unsigned i = 0; i < kWidth; ++i) {
                bad += std::bit_cast<std::uint32_t>(x[i]) != std::bit_cast<std::uint32_t>(y[i]);
                bad_plain += std::bit_cast<std::uint32_t>(x[i]) != std::bit_cast<std::uint32_t>(z[i]);
            }
            if (bad != 0U || bad_plain != 0U) {
                std::printf("FAIL %s repeat %u: fused differs in %u words, plain chain in %u\n", cs.name, repeat, bad, bad_plain);
                ++failures;
            }
            ++runs;
        }
    }
    fill_weights(w, cases.front(), 17U);
    grouped_identity(w, stream);
    wide_controller(w, stream);
    cudaStreamDestroy(stream);
    if (failures != 0U) {
        std::printf("controller-tail identity: FAIL %u of %u\n", failures, runs);
        return 1;
    }
    std::printf("controller-tail identity: PASS runs=%u (fused == five-launch tail == unsplit chain, byte-identical)\n", runs);
    return 0;
}

void bench(unsigned reps) {
    constexpr unsigned kControllers = 96U;
    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream), "stream");
    std::vector<std::unique_ptr<Weights>> weights;
    const Case cs{"bench", 0.02F, 0.1F, 1.0F, 0.5F, 1e-6F};
    for (unsigned i = 0; i < kControllers; ++i) {
        weights.push_back(std::make_unique<Weights>());
        fill_weights(*weights.back(), cs, 100U + i);
    }
    Device<float> ping(kWidth), pong(kWidth), message(kWidth), scratch(4U * kWidth + kRank);
    fill_rows(ping, message, cs, 7U);
    const decode::R1Forms chain{.bank_tiled = true, .output_split = true};
    decode::R1Forms fused = chain;
    fused.controller = true;
    const auto arm = [&](decode::R1Forms forms) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "capture");
        for (unsigned i = 0; i < kControllers; ++i)
            tail(*weights[i], i % 2U == 0U ? ping : pong, message, i % 2U == 0U ? pong : ping, scratch, cs.epsilon, forms, stream);
        check(cudaStreamEndCapture(stream, &graph), "end capture");
        check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        for (unsigned i = 0; i < 20U; ++i) check(cudaGraphLaunch(exec, stream), "warm");
        check(cudaStreamSynchronize(stream), "warm done");
        const auto start = std::chrono::steady_clock::now();
        for (unsigned i = 0; i < reps; ++i) check(cudaGraphLaunch(exec, stream), "replay");
        check(cudaStreamSynchronize(stream), "replay done");
        const std::chrono::duration<double, std::micro> elapsed = std::chrono::steady_clock::now() - start;
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        return elapsed.count() / reps / kControllers;
    };
    // ABAB so slow drift (clocks, thermals) hits both arms alike.
    double base = 0.0, fast = 0.0;
    for (unsigned round = 0; round < 3U; ++round) {
        const double b = arm(chain), f = arm(fused);
        std::printf("round %u: chain %.2f us/controller, fused %.2f us/controller\n", round, b, f);
        base += b;
        fast += f;
    }
    std::printf("controller-tail bench: chain %.2f us/controller, fused %.2f us/controller (mean of 3 ABAB rounds, %u "
                "controllers per graph, %u replays)\n", base / 3.0, fast / 3.0, kControllers, reps);
    cudaStreamDestroy(stream);
}

void bench_wide(unsigned reps) {
    namespace mix = strix::core::residual_mix;
    namespace cuda = strix::cuda_core;
    constexpr unsigned visits = 48U;
    constexpr mix::LowRankController layout{kWidth, kRank, 2U, 1e-6F, true, true};
    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream), "wide bench stream");
    std::vector<std::unique_ptr<Weights>> weights;
    const Case cs{"bench", 0.02F, 0.1F, 1.0F, 0.5F, 1e-6F};
    for (unsigned i = 0; i < visits; ++i) {
        weights.push_back(std::make_unique<Weights>());
        fill_weights(*weights.back(), cs, 100U + i);
    }
    for (const unsigned rows : {17U, 32U, 64U, 128U}) {
        const auto count = std::size_t{rows} * kWidth;
        Device<float> raw(count), message(count), output(count), scratch(layout.scratch_elements(rows));
        std::vector<float> raw_values(count), message_values(count);
        std::uint32_t seed = 7U;
        for (auto& value : raw_values) value = sample(seed, cs.raw_scale);
        for (auto& value : message_values) value = sample(seed, cs.message_scale);
        raw.put(raw_values);
        message.put(message_values);
        const auto arm = [&](bool wide) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t executable = nullptr;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "wide bench capture");
            for (const auto& w : weights) {
                const mix::ControllerWeights views{{}, w->down.data, w->forget.data, w->gain.data, w->scale.data};
                const mix::ConstRows raw_rows{raw.data, count};
                const mix::MutableRows scratch_rows{scratch.data, scratch.count};
                if (wide) {
                    auto args = mix::detail::fused_controller_args(layout, views, rows, raw_rows, nullptr, nullptr,
                        message.data, output.data, scratch_rows.subspan(count));
                    args.norm_epsilon = layout.epsilon;
                    check(cuda::enqueue_controller_block(args, stream, true), "wide bench candidate");
                } else {
                    GroupedReference operations{stream};
                    mix::enqueue_low_rank_controller_tail(layout, views, rows, raw_rows, {message.data, count},
                        {output.data, count}, scratch_rows, operations);
                }
            }
            check(cudaStreamEndCapture(stream, &graph), "wide bench end capture");
            check(cudaGraphInstantiate(&executable, graph, 0), "wide bench instantiate");
            for (unsigned i = 0; i < 10U; ++i) check(cudaGraphLaunch(executable, stream), "wide bench warm");
            check(cudaStreamSynchronize(stream), "wide bench warmed");
            const auto start = std::chrono::steady_clock::now();
            for (unsigned i = 0; i < reps; ++i) check(cudaGraphLaunch(executable, stream), "wide bench replay");
            check(cudaStreamSynchronize(stream), "wide bench finished");
            const std::chrono::duration<double, std::micro> elapsed = std::chrono::steady_clock::now() - start;
            cudaGraphExecDestroy(executable);
            cudaGraphDestroy(graph);
            return elapsed.count() / reps / visits;
        };
        for (bool wide : {false, true, true, false})
            std::printf("controller-tail rows=%u arm=%s %.2f us/controller\n", rows,
                        wide ? "split-k" : "grouped", arm(wide));
    }
    cudaStreamDestroy(stream);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::string(argv[1]) == "--bench") {
            bench(argc >= 3 ? static_cast<unsigned>(std::atoi(argv[2])) : 200U);
            return 0;
        }
        if (argc >= 2 && std::string(argv[1]) == "--wide-bench") {
            bench_wide(50U);
            return 0;
        }
        return identity();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "controller-tail fixture: %s\n", error.what());
        return 1;
    }
}
