#include "moe_core/shared_router_gate.hpp"
#include "strix/hip_moe_route_launcher.hpp"

#include <hip/hip_runtime.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
constexpr std::uint32_t width = 2048U, experts = 256U, top_k = 8U, tokens = 64U;
void check(hipError_t error) {
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}

template <class T>
class Device {
public:
    explicit Device(std::size_t count) { check(hipMalloc(&data, count * sizeof(T))); }
    ~Device() { (void)hipFree(data); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    T* data = nullptr;
};

void validate_expanded_routes() {
    constexpr auto capacity = strix::moe::kMaxExpandedTopK + 1U;
    Device<float> live(experts), weights(capacity);
    Device<std::uint32_t> ids(capacity), status(1);
    std::array<float, experts> logits{};
    std::array<float, capacity> out{};
    std::array<std::uint32_t, capacity> selected{};
    for (const auto k : {10U, 12U, 16U}) {
        for (const auto scale : {strix::moe::NormScale::none, strix::moe::NormScale::eq4}) {
            const auto plan = strix::moe::resolve_expansion(top_k, k, experts, scale);
            for (const bool invalid : {false, true}) {
                // -inf in the tail must invalidate even an otherwise uniform selection.
                logits.back() = invalid ? -std::numeric_limits<float>::infinity() : 0.0F;
                out.fill(-17.0F);
                selected.fill(0xdeadbeefU);
                check(hipMemcpy(live.data, logits.data(), sizeof(logits), hipMemcpyHostToDevice));
                check(hipMemcpy(weights.data, out.data(), sizeof(out), hipMemcpyHostToDevice));
                check(hipMemcpy(ids.data, selected.data(), sizeof(selected), hipMemcpyHostToDevice));
                strix::router_validation_fixture_select(live.data, experts, k, ids.data, weights.data,
                                                        status.data, nullptr, nullptr, plan);
                std::uint32_t result = 2U;
                check(hipMemcpy(&result, status.data, sizeof(result), hipMemcpyDeviceToHost));
                check(hipMemcpy(out.data(), weights.data, sizeof(out), hipMemcpyDeviceToHost));
                check(hipMemcpy(selected.data(), ids.data, sizeof(selected), hipMemcpyDeviceToHost));
                if (result != static_cast<std::uint32_t>(invalid) || out[k] != -17.0F || selected[k] != 0xdeadbeefU)
                    throw std::runtime_error("expanded status or shared-gate boundary changed");
                const float expected = scale == strix::moe::NormScale::eq4 ? 0.125F : 1.0F / static_cast<float>(k);
                for (std::uint32_t i = 0; i < k; ++i) {
                    if (invalid ? (selected[i] != experts || out[i] != 0.0F)
                                : (selected[i] != i || !(std::abs(out[i] - expected) < 1e-7F)))
                        throw std::runtime_error("expanded FP32 route or invalid-row sentinel differs");
                }
            }
        }
    }
}

void validate_routes() {
    strix::moe_route_known_window_rows_launch({}, {});
    strix::moe_route_known_prefill_rows_launch({}, {});
    strix::launch_hip_mtp_route_rows({}, nullptr);

    std::array<float, experts> logits{};
    for (std::size_t i = 0; i < logits.size(); ++i)
        logits[i] = static_cast<float>(i / 2U) / 64.0F;  // tie breaking
    std::array<float, experts> poison;
    poison.fill(std::numeric_limits<float>::quiet_NaN());
    Device<float> live(experts), bad(experts), weights(2U * top_k);
    Device<std::uint32_t> ids(2U * top_k), status(3U);
    check(hipMemcpy(live.data, logits.data(), sizeof(logits), hipMemcpyHostToDevice));
    check(hipMemcpy(bad.data, poison.data(), sizeof(poison), hipMemcpyHostToDevice));
    hipStream_t stream = nullptr;
    hipGraph_t graph = nullptr;
    hipGraphExec_t executable = nullptr;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    const auto select = [&](const float* input, unsigned offset, std::uint32_t* local, std::uint32_t* aggregate) {
        strix::router_validation_fixture_select(input, experts, top_k,
            ids.data + offset, weights.data + offset, local, aggregate, stream);
    };
    select(live.data, 0U, nullptr, nullptr);
    select(live.data, top_k, status.data, nullptr);
    check(hipStreamSynchronize(stream));

    std::array<std::uint32_t, 2U * top_k> host_ids{};
    std::array<float, 2U * top_k> host_weights{};
    std::array<std::uint32_t, 3> host_status{};
    check(hipMemcpy(host_ids.data(), ids.data, sizeof(host_ids), hipMemcpyDeviceToHost));
    check(hipMemcpy(host_weights.data(), weights.data, sizeof(host_weights), hipMemcpyDeviceToHost));
    check(hipMemcpy(host_status.data(), status.data, sizeof(host_status), hipMemcpyDeviceToHost));
    if (host_status[0] != 0U || std::memcmp(host_ids.data(), host_ids.data() + top_k, top_k * sizeof(host_ids[0])) ||
        std::memcmp(host_weights.data(), host_weights.data() + top_k, top_k * sizeof(host_weights[0])))
        throw std::runtime_error("valid route selection changed");

    select(bad.data, 0U, status.data, nullptr);
    check(hipStreamSynchronize(stream));
    check(hipMemcpy(host_status.data(), status.data, sizeof(host_status[0]), hipMemcpyDeviceToHost));
    if (host_status[0] != 1U) throw std::runtime_error("eager invalid route bit missing");

    check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    select(bad.data, 0U, status.data, status.data + 2U);
    select(live.data, top_k, status.data + 1U, status.data + 2U);
    check(hipStreamEndCapture(stream, &graph));
    check(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0U));
    for (unsigned replay = 0U; replay < 2U; ++replay) {
        const std::uint32_t seed = 4U;
        check(hipMemcpy(status.data + 2U, &seed, sizeof(seed), hipMemcpyHostToDevice));
        check(hipGraphLaunch(executable, stream));
        check(hipStreamSynchronize(stream));
        check(hipMemcpy(host_status.data(), status.data, sizeof(host_status), hipMemcpyDeviceToHost));
        if (host_status != std::array<std::uint32_t, 3>{1U, 0U, 20U})
            throw std::runtime_error("graph lost the route error or an earlier bit");
    }
    check(hipGraphExecDestroy(executable));
    check(hipGraphDestroy(graph));
    check(hipStreamDestroy(stream));
    std::cout << "MoE route validation eager and graph passed\n";
}

struct Result {
    std::array<float, tokens> gates{};
    std::array<float, tokens * top_k> weights{};
    std::array<std::uint32_t, tokens * top_k> ids{};
};

struct Fixture {
    std::vector<float> router = std::vector<float>(width * experts);
    std::array<float, width> gate{};
    std::vector<std::uint16_t> activations = std::vector<std::uint16_t>(width * tokens);
};

Fixture fixture(const char* path) {
    Fixture data;
    if (path) {
        std::ifstream input(path, std::ios::binary);
        const auto read = [&](auto& v) {
            input.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(v[0])));
        };
        read(data.router);
        read(data.gate);
        read(data.activations);
        if (!input || input.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("expected F32 router, F32 gate, and 64 BF16 hidden rows");
    } else {
        std::uint32_t state = 0x4c32e5d7U;
        const auto sample = [&] {
            state = state * 1664525U + 1013904223U;
            return static_cast<float>(static_cast<int>(state >> 24U) - 128) / 1024.0F;
        };
        for (auto& v : data.router) v = sample();
        for (auto& v : data.gate) v = sample() + 0x1p-22F;
        for (auto& v : data.activations)
            v = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(sample()) >> 16U);
    }
    return data;
}

void run(const Fixture& data, bool bf16, std::string_view arm) {
    // The router keeps its own coefficient storage; the gate row is a separate per-load allocation
    // (SharedRouterGateLayout: the row only), as the launchers' binding publishes it.
    if (strix::moe_core::SharedRouterGateLayout::make(width).bytes != sizeof(data.gate))
        throw std::runtime_error("shared gate row layout differs from the fixture gate");
    std::vector<std::byte> packed(data.router.size() * (bf16 ? sizeof(std::uint16_t) : sizeof(float)));
    if (bf16) {
        for (std::size_t i = 0; i < data.router.size(); ++i) {
            const auto bits = std::bit_cast<std::uint32_t>(data.router[i]);
            if ((bits & 0xffffU) != 0U) throw std::runtime_error("fixture router is not exactly representable in BF16");
            const auto stored = static_cast<std::uint16_t>(bits >> 16U);
            std::memcpy(packed.data() + i * sizeof(stored), &stored, sizeof(stored));
        }
    } else {
        std::memcpy(packed.data(), data.router.data(), data.router.size() * sizeof(float));
    }
    Device<std::byte> weights(packed.size());
    Device<float> scalar(width), logits(experts), picked(tokens * (top_k + 1U));
    Device<std::uint32_t> ids(tokens * top_k);
    Device<std::uint16_t> hidden(data.activations.size());
    check(hipMemcpy(weights.data, packed.data(), packed.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(scalar.data, data.gate.data(), sizeof(data.gate), hipMemcpyHostToDevice));
    check(hipMemcpy(hidden.data, data.activations.data(), data.activations.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));
    const float* extra = scalar.data;  // the gate row

    const auto capture = [&](bool fused) {
        check(hipMemset(picked.data, 0xA5, tokens * (top_k + 1U) * sizeof(float)));
        for (std::uint32_t token = 0; token < tokens; ++token) {
            const auto* x = hidden.data + token * width;
            auto* selected = picked.data + token * (top_k + 1U);
            auto* gate = selected + top_k;
            strix::router_shared_gate_fixture_step(x, weights.data, bf16, logits.data, width, experts, top_k,
                ids.data + token * top_k, selected, fused ? extra : nullptr, fused ? gate : nullptr);
            if (!fused) strix::shared_gate_fixture_scalar(x, scalar.data, width, gate);
        }
        Result result;
        std::array<float, tokens * (top_k + 1U)> output{};
        check(hipMemcpy(output.data(), picked.data, sizeof(output), hipMemcpyDeviceToHost));
        check(hipMemcpy(result.ids.data(), ids.data, sizeof(result.ids), hipMemcpyDeviceToHost));
        for (std::uint32_t token = 0; token < tokens; ++token) {
            const auto* row = output.data() + token * (top_k + 1U);
            std::memcpy(result.weights.data() + token * top_k, row, top_k * sizeof(float));
            std::memcpy(result.gates.data() + token, row + top_k, sizeof(float));
        }
        return result;
    };
    if (arm == "compare") {
        const auto separate = capture(false), fused = capture(true);
        if (std::memcmp(separate.gates.data(), fused.gates.data(), sizeof(fused.gates)) != 0)
            throw std::runtime_error("scalar sigmoid bytes differ");
        if (separate.ids != fused.ids || std::memcmp(separate.weights.data(), fused.weights.data(), sizeof(fused.weights)) != 0)
            throw std::runtime_error("top-k result differs");
    } else {
        (void)capture(arm == "on");
    }
    std::cout << (bf16 ? "BF16" : "F32") << " " << arm << " " << tokens << " rows passed\n";
}

// Four-row verify windows: the router rows kernel with the shared gate trait against the window
// rows' scalar gate launch it replaces (gate bytes), and against itself without the trait (logits).
void run_rows(const Fixture& data, bool bf16, std::string_view arm) {
    constexpr std::uint32_t rows = 4U, windows = tokens / rows;
    // The router keeps its own coefficient storage; the gate row is a separate per-load allocation
    // (SharedRouterGateLayout: the row only), as the launchers' binding publishes it.
    if (strix::moe_core::SharedRouterGateLayout::make(width).bytes != sizeof(data.gate))
        throw std::runtime_error("shared gate row layout differs from the fixture gate");
    std::vector<std::byte> packed(data.router.size() * (bf16 ? sizeof(std::uint16_t) : sizeof(float)));
    for (std::size_t i = 0; i < data.router.size(); ++i) {
        const auto bits = std::bit_cast<std::uint32_t>(data.router[i]);
        if (!bf16) {
            std::memcpy(packed.data() + i * sizeof(bits), &bits, sizeof(bits));
            continue;
        }
        if ((bits & 0xffffU) != 0U) throw std::runtime_error("fixture router is not exactly representable in BF16");
        const auto stored = static_cast<std::uint16_t>(bits >> 16U);
        std::memcpy(packed.data() + i * sizeof(stored), &stored, sizeof(stored));
    }
    Device<std::byte> weights(packed.size());
    Device<float> scalar(width), logits(rows * experts), gates(tokens);
    Device<std::uint16_t> hidden(data.activations.size());
    check(hipMemcpy(weights.data, packed.data(), packed.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(scalar.data, data.gate.data(), sizeof(data.gate), hipMemcpyHostToDevice));
    check(hipMemcpy(hidden.data, data.activations.data(), data.activations.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));
    const float* extra = scalar.data;  // the gate row
    std::vector<float> plain(tokens * experts), fused(tokens * experts);
    const auto capture = [&](bool with_gate, std::vector<float>& out) {
        check(hipMemset(gates.data, 0xA5, tokens * sizeof(float)));
        for (std::uint32_t window = 0; window < windows; ++window) {
            const auto* x = hidden.data + window * rows * width;
            strix::router_shared_gate_rows_fixture_step(x, rows, weights.data, bf16, logits.data, width, experts,
                with_gate ? extra : nullptr, gates.data + window * rows);
            if (!with_gate) strix::shared_gate_rows_fixture_scalar(x, rows, scalar.data, width, gates.data + window * rows);
            check(hipMemcpy(out.data() + window * rows * experts, logits.data, rows * experts * sizeof(float),
                hipMemcpyDeviceToHost));
        }
        std::array<float, tokens> result{};
        check(hipMemcpy(result.data(), gates.data, sizeof(result), hipMemcpyDeviceToHost));
        return result;
    };
    if (arm == "compare") {
        const auto separate = capture(false, plain);
        const auto routed = capture(true, fused);
        if (std::memcmp(separate.data(), routed.data(), sizeof(routed)) != 0)
            throw std::runtime_error("window rows scalar sigmoid bytes differ");
        if (std::memcmp(plain.data(), fused.data(), plain.size() * sizeof(float)) != 0)
            throw std::runtime_error("window rows logits differ");
    } else {
        (void)capture(arm == "on", arm == "on" ? fused : plain);
    }
    std::cout << (bf16 ? "BF16" : "F32") << " " << arm << " " << windows << " four-row windows passed\n";
}
}

int main(int argc, char** argv) try {
    const std::string_view arm = argc > 1 ? argv[1] : "compare";
    if (argc == 2 && arm == "--route-validation") {
        validate_routes();
        validate_expanded_routes();
        return 0;
    }
    const std::string_view format = argc > 2 ? argv[2] : "both";
    if (argc > 4 || (arm != "compare" && arm != "off" && arm != "on") ||
        (format != "f32" && format != "bf16" && format != "both"))
        throw std::invalid_argument("usage: strix-hip-shared-router-gate-tests [compare|off|on] [f32|bf16|both] [layer.bin]");
    const auto data = fixture(argc > 3 ? argv[3] : nullptr);
    if (format != "bf16") {
        run(data, false, arm);
        run_rows(data, false, arm);
    }
    if (format != "f32") {
        run(data, true, arm);
        run_rows(data, true, arm);
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
