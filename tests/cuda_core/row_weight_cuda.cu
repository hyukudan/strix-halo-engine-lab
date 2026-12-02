#include "cuda/core/lowprec/row_weight.cuh"

#include "../lowprec_tensor_projection_device.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

namespace lp = strix::lowprec;
namespace gpu = strix::cuda::core::lowprec;
namespace scalar = strix::weight::scalar_float;
namespace half = strix::weight::ieee_half;

void require(bool pass, const char* text) {
    if (!pass) throw std::runtime_error(text);
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T>
class Device {
public:
    explicit Device(std::size_t count) { check(cudaMalloc(&data, count * sizeof(T))); }
    ~Device() { (void)cudaFree(data); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void put(std::span<const T> values) const {
        check(cudaMemcpy(data, values.data(), values.size_bytes(), cudaMemcpyHostToDevice));
    }
    void get(std::span<T> values) const {
        check(cudaMemcpy(values.data(), data, values.size_bytes(), cudaMemcpyDeviceToHost));
    }
    T* data{};
};

struct Graph {
    cudaStream_t stream{};
    cudaGraph_t capture{};
    cudaGraphExec_t execution{};
    Graph() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~Graph() {
        if (execution) (void)cudaGraphExecDestroy(execution);
        if (capture) (void)cudaGraphDestroy(capture);
        (void)cudaStreamDestroy(stream);
    }
};

template <std::size_t m = 3U>
void exercise(lp::Format a_format, lp::Operand b_operand, bool exercise_graph) {
    constexpr std::size_t n = 11U, k = m > 16U ? 96U : 35U;
    constexpr std::size_t a_pitch = k + (m > 16U ? 4U : 3U), b_pitch = k + (m > 16U ? 2U : 1U), out_pitch = n + 6U;
    constexpr float untouched = -1234.0F, cap = 7.0F;
    std::array<std::uint16_t, m * a_pitch> activation{};
    std::array<std::uint8_t, n * b_pitch> codes{};
    std::array<float, n * 2U> scales{};
    const bool fp8 = b_operand.format == lp::Format::fp8_e4m3;
    for (std::size_t row = 0; row < m; ++row)
        for (std::size_t col = 0; col < k; ++col) {
            const auto x = static_cast<float>(static_cast<int>((3U * row + col) % 7U) - 3) * 0.125F;
            if (a_format == lp::Format::bf16) activation[row * a_pitch + col] = scalar::bf16_encode(x);
            else require(half::encode_finite(x, activation[row * a_pitch + col]), "encode FP16 fixture");
        }
    for (std::size_t row = 0; row < n; ++row) {
        scales[row * 2U] = row == 0U ? 1.0F : std::ldexp(1.0F, -static_cast<int>(row % 3U + 3U));
        for (std::size_t col = 0; col < k; ++col)
            if (row != 0U)
                codes[row * b_pitch + col] = fp8
                    ? static_cast<std::uint8_t>((row * 17U + col * 13U) % 127U)
                    : static_cast<std::uint8_t>((row * 29U + col * 11U) % 256U);
    }
    if (!fp8) codes[k + 1U] = 0x80U;
    std::array<float, m * out_pitch> initial{};
    initial.fill(untouched);
    Device<std::uint16_t> da(activation.size());
    Device<std::uint8_t> db(codes.size());
    Device<float> ds(scales.size()), dy(initial.size()), scratch(m * n * 3U);
    da.put(activation);
    db.put(codes);
    ds.put(scales);
    Graph graph;
    const lp::GemmQContract contract{lp::Operand{a_format}, b_operand};
    const lp::GemmQArgs args{{da.data, nullptr, nullptr, nullptr, a_pitch * 2U},
        {db.data, ds.data, nullptr, nullptr, b_pitch, 0U, 2U * sizeof(float)},
        {dy.data, out_pitch * sizeof(float)}, m, n, k};

    const auto launch = [&](std::size_t splits, bool pdl, lp::RowWeightEpilogue epilogue, bool captured, bool reuse = false) {
        gpu::RowWeightLaunch binding;
        check(gpu::prepare_row_weight(contract, lp::row_weight_plan(m, n, k, splits), pdl, binding, reuse ? 1U : 0U));
        if (reuse) require(binding.reuse_producer != nullptr, "bind the paired warp producer");
        const auto identity = gpu::row_weight_execution_identity(binding, epilogue);
        const lp::Resolution<lp::GemmQContract> resolution{{contract, identity, lp::row_weight_matrix(contract),
            lp::Tier::fast, true, false, true}, lp::Body::native};
        const auto enqueue = [&] {
            return gpu::gemm_q_enqueue(resolution, args, graph.stream, binding,
                {scratch.data, binding.plan.scratch_bytes / sizeof(float)}, epilogue, cap);
        };
        dy.put(initial);
        if (splits > 1U && !captured)
            require(gpu::gemm_q_enqueue(resolution, args, graph.stream, binding, {}, epilogue, cap) ==
                    cudaErrorInvalidValue, "short split scratch");
        if (captured) {
            check(cudaStreamBeginCapture(graph.stream, cudaStreamCaptureModeThreadLocal));
            const auto status = enqueue();
            const auto end_status = cudaStreamEndCapture(graph.stream, &graph.capture);
            check(status);
            check(end_status);
            check(cudaGraphInstantiate(&graph.execution, graph.capture, 0U));
            check(cudaGraphLaunch(graph.execution, graph.stream));
        } else {
            check(enqueue());
        }
        check(cudaStreamSynchronize(graph.stream));
        std::array<float, m * out_pitch> actual{};
        dy.get(actual);
        return actual;
    };

    const auto a = launch(1U, false, lp::RowWeightEpilogue::raw, false);
    const auto b = launch(3U, false, lp::RowWeightEpilogue::raw, false);
    const auto c = launch(3U, true, lp::RowWeightEpilogue::raw, false);
    const auto soft = launch(3U, false, lp::RowWeightEpilogue::bf16_softcap, false);
    const auto replay = exercise_graph ? launch(3U, true, lp::RowWeightEpilogue::raw, true, m > 16U) : c;
    require(b == c && c == replay, "split reduction PDL and capture parity");
    if constexpr (m > 16U) {
        require(a == launch(1U, false, lp::RowWeightEpilogue::raw, false, true), "paired warp parity");
        require(b == launch(3U, false, lp::RowWeightEpilogue::raw, false, true), "paired warp split-K parity");
        require(soft == launch(3U, false, lp::RowWeightEpilogue::bf16_softcap, false, true), "paired warp epilogue parity");
    }
    const lp::Resolution<lp::GemmQContract> fallback{{contract, "mixed-test", lp::row_weight_matrix(contract),
        lp::Tier::fast, false, true, false, 0U, "bf16-widen-test", true}, lp::Body::dequant_bf16};
    dy.put(initial);
    check(gpu::gemm_q_enqueue(fallback, args, graph.stream, {}, {}));
    check(cudaStreamSynchronize(graph.stream));
    std::array<float, m * out_pitch> widened{};
    dy.get(widened);
    for (std::size_t row = 0; row < m; ++row) {
        for (std::size_t out = 0; out < out_pitch; ++out) {
            const auto i = row * out_pitch + out;
            if (out >= n) {
                require(a[i] == untouched && b[i] == untouched && soft[i] == untouched && widened[i] == untouched,
                        "pitched output tail");
                continue;
            }
            double dot = 0.0;
            for (std::size_t col = 0; col < k; ++col) {
                const auto bits = activation[row * a_pitch + col];
                const auto x = a_format == lp::Format::bf16 ? scalar::u2f(std::uint32_t{bits} << 16U) : half::decode(bits);
                const auto code = static_cast<int>(codes[out * b_pitch + col]);
                const float y = fp8 ? scalar::e4m3(static_cast<std::uint8_t>(code))
                                    : static_cast<float>(code < 128 ? code : code - 256);
                dot += double{x} * y;
            }
            const auto expected = static_cast<float>(dot * scales[out * 2U]);
            const auto capped = cap * std::tanh(scalar::bf16_round(expected) / cap);
            require(std::fabs(a[i] - expected) <= 0.0001F && std::fabs(b[i] - expected) <= 0.0001F &&
                    std::fabs(widened[i] - expected) <= 0.0001F && std::fabs(soft[i] - capped) <= 0.0001F,
                    "mixed row dot, widened fallback or epilogue");
        }
    }
}

// Compare the staged W8A8 tile to the incumbent warp tile with the same
// quantized operands. M=33 and N=71 cover both live tails, K=96 the K32 tail.
void exercise_wide_tile(lp::Operand weights, const Graph& graph) {
    constexpr std::size_t m = 33U, n = 71U, k = 96U, pitch = n + 5U;
    const bool int8 = weights == lp::int8_row_weight;
    const auto fill = [int8](auto& bytes, unsigned salt) {
        for (std::size_t i = 0U; i < bytes.size(); ++i) {
            auto code = static_cast<std::uint8_t>(i * 13U + i / 7U + salt);
            if (!int8 && (code & 0x7fU) == 0x7fU) --code;
            bytes[i] = code;
        }
    };
    std::array<std::uint8_t, m * k> a;
    std::array<std::uint8_t, n * k> b;
    fill(a, 29U);
    fill(b, 61U);
    std::array<float, m> a_scales;
    std::array<float, n> b_scales;
    for (std::size_t i = 0U; i < a_scales.size(); ++i) a_scales[i] = 0.001F * static_cast<float>(i + 1U);
    for (std::size_t i = 0U; i < b_scales.size(); ++i) b_scales[i] = 0.002F * static_cast<float>(i + 1U);
    Device<std::uint8_t> da(a.size()), db(b.size());
    Device<float> sa(a_scales.size()), sb(b_scales.size()), dy(m * pitch);
    da.put(a);
    db.put(b);
    sa.put(a_scales);
    sb.put(b_scales);
    const lp::GemmQArgs args{{.data = da.data, .scales = sa.data}, {.data = db.data, .scales = sb.data},
        {.data = dy.data, .row_stride_bytes = pitch * sizeof(float)}, m, n, k};
    gpu::RowWeightA8Launch tiled;
    check(gpu::prepare_row_weight_a8(weights, k, true, tiled));
    require(tiled.tiled != nullptr, "bind staged W8A8 tile");
    auto warp = tiled;
    warp.tiled = nullptr;
    constexpr float canary = -999.0F;
    const auto run = [&](const gpu::RowWeightA8Launch& launch, lp::RowWeightEpilogue epilogue) {
        std::array<float, m * pitch> actual;
        actual.fill(canary);
        dy.put(actual);
        check(gpu::enqueue_row_weight_a8(launch, args, graph.stream, epilogue, 7.0F));
        check(cudaStreamSynchronize(graph.stream));
        dy.get(actual);
        return actual;
    };
    for (const auto epilogue : {lp::RowWeightEpilogue::raw, lp::RowWeightEpilogue::bf16_softcap}) {
        const auto expected = run(warp, epilogue);
        const auto actual = run(tiled, epilogue);
        for (std::size_t row = 0U; row < m; ++row)
            for (std::size_t col = 0U; col < pitch; ++col) {
                const auto cell = row * pitch + col;
                require(std::bit_cast<std::uint32_t>(actual[cell]) == std::bit_cast<std::uint32_t>(expected[cell]),
                        "staged and warp W8A8 dot parity");
                if (col >= n) require(actual[cell] == canary, "staged W8A8 wrote beyond live vocabulary");
            }
    }
}

} // namespace

int main(int argc, char** argv) try {
    int devices{};
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    lp::DeviceCaps caps{};
    check(gpu::gemm_q_device(caps));
    if (!caps.supports(lp::MatrixClass::bf16)) return 77;
    if (caps.device == lp::Device::sm_120) {
        const Graph fixture;
        if (argc > 1) {
            const std::string_view mode(argv[1]);
            const bool row_w8 = mode == "--projection-bench-w8";
            if ((mode == "--projection-bench" || row_w8) && argc == 3) {
                strix::test::projection_bench(argv[2], fixture.stream, row_w8);
                return 0;
            }
            const bool q6 = mode == "--packed-head-q6";
            const bool w8a8_head = mode == "--packed-head-w8a8-bench";
            const bool bench = mode == "--packed-head-bench" || w8a8_head;
            if (!q6 && !bench && mode != "--packed-head")
                throw std::invalid_argument("expected --packed-head[-q6|-bench|-w8a8-bench] or "
                                            "--projection-bench[-w8] smoke|ab|ba");
            const auto format = q6 ? lp::TensorWeight::w6_group32 : lp::TensorWeight::int8_row;
            strix::test::packed_head_fixture(format, fixture.stream, bench, w8a8_head);
            return 0;
        }
        exercise_wide_tile(lp::int8_row_weight, fixture);
        exercise_wide_tile(lp::e4m3_row_weight, fixture);
        strix::test::tensor_projection_fixture(lp::TensorWeight::e4m3_row, fixture.stream, false,
                                               lp::TensorSchedule::attention);
        strix::test::tensor_projection_fixture(lp::TensorWeight::e4m3_row, fixture.stream, false,
                                               lp::TensorSchedule::attention, 1152U, false, true);
        strix::test::tensor_projection_fixture(lp::TensorWeight::e4m3_row, fixture.stream, true,
                                               lp::TensorSchedule::attention, 1152U, true, true);
        strix::test::tensor_projection_fixture(lp::TensorWeight::w6_group32, fixture.stream, false,
                                               lp::TensorSchedule::w6_attention_output, 1152U, true, true);
        strix::test::tensor_projection_fixture(lp::TensorWeight::w6_group32, fixture.stream, false,
                                               lp::TensorSchedule::w6_attention_output, 1184U, true);
        std::cout << "TENSOR_PROJECTION ATTENTION CANDIDATE CUDA PASS\n";
        strix::test::tensor_projection_fixture(lp::TensorWeight::int8_row, fixture.stream);
        strix::test::tensor_projection_fixture(lp::TensorWeight::e4m3_row, fixture.stream);
        strix::test::tensor_projection_fixture(lp::TensorWeight::int8_row, fixture.stream, true);
        strix::test::tensor_projection_fixture(lp::TensorWeight::e4m3_row, fixture.stream, true);
        strix::test::tensor_projection_fixture(lp::TensorWeight::w6_group32, fixture.stream, false,
                                               lp::TensorSchedule::w6_attention_output);
        strix::test::tensor_projection_fixture(lp::TensorWeight::w6_group32, fixture.stream, false,
                                               lp::TensorSchedule::w6_attention_output, 1184U);
        std::cout << "TENSOR_PROJECTION CUDA PASS\n";
    }
    exercise(lp::Format::bf16, lp::int8_row_weight, true);
    exercise(lp::Format::bf16, lp::e4m3_row_weight, false);
    exercise(lp::Format::fp16, lp::int8_row_weight, false);
    exercise(lp::Format::fp16, lp::e4m3_row_weight, false);
    exercise<33U>(lp::Format::bf16, lp::int8_row_weight, true);
    exercise<33U>(lp::Format::bf16, lp::e4m3_row_weight, false);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
