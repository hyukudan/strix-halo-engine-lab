// Run on a CUDA device with BF16 MMA and programmatic dependent launch support.
#include "cuda/core/dense/bf16_rows.hpp"
#include "cuda/core/dense/dense_mma.hpp"
#include "cuda/core/dense/q8_a8_packed.cuh"
#include "strix/core/rows_plan.hpp"
#include "strix/cuda_core/norms.hpp"
#include "strix/weight/registry.hpp"
#include "strix/numeric/declared.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace cc = strix::cuda_core;
namespace rows = strix::core::rows;
namespace weight = strix::weight;

namespace {

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T>
using DeviceBuffer = cc::UniqueHandle<T*, cudaFree>;

template <class T>
DeviceBuffer<T> upload(cudaStream_t stream, const std::vector<T>& values) {
    DeviceBuffer<T> result;
    const auto bytes = values.size() * sizeof(T);
    check_cuda(cudaMalloc(result.put(), bytes));
    // The test stream is nonblocking. Order copies on that stream and finish
    // each upload before its host storage (often a temporary) is destroyed.
    check_cuda(cudaMemcpyAsync(result.get(), values.data(), bytes, cudaMemcpyHostToDevice, stream));
    check_cuda(cudaStreamSynchronize(stream));
    return result;
}

struct Buffers {
    DeviceBuffer<unsigned char> w;
    DeviceBuffer<float> x, y, reference, residual;
};

std::vector<unsigned char> weights(cc::WeightFormat format, std::uint32_t out, std::uint32_t in, std::mt19937& rng) {
    if (format == cc::WeightFormat::bf16) {
        std::vector<unsigned char> result(static_cast<std::size_t>(out) * in * 2);
        for (std::size_t i = 0; i < result.size(); i += 2) {
            const auto bits = (rng() & 0x8000U) | (0x3980U + (rng() % 640U));
            result[i] = static_cast<unsigned char>(bits & 0xffU);
            result[i + 1] = static_cast<unsigned char>(bits >> 8);
        }
        return result;
    }
    std::vector<unsigned char> result(static_cast<std::size_t>(out) * (in / 32) * 34);
    for (std::size_t i = 0; i < result.size(); i += 34) {
        const auto scale = i % (17 * 34) == 0 ? 0U : (rng() & 0x8000U) | (0x1800U + rng() % 3072U);
        result[i] = static_cast<unsigned char>(scale & 0xffU);
        result[i + 1] = static_cast<unsigned char>(scale >> 8);
        for (unsigned c = 2; c < 34; ++c) result[i + c] = static_cast<unsigned char>(rng() & 0xffU);
    }
    return result;
}

std::vector<float> activations(std::size_t count, std::mt19937& rng) {
    std::vector<float> result(count);
    for (auto& value : result) {
        const auto mantissa = static_cast<std::int32_t>(rng() % 20000001U) - 10000000;
        value = static_cast<float>(mantissa) * 0x1p-23f;
    }
    return result;
}

// Nine rows select the incumbent NT=2 schedule. Its first rows must
// match both the compact decode tile and its separately rounded result.
void verify_q8_decode(cudaStream_t stream) {
    std::mt19937 rng(0x8100U);
    constexpr unsigned out = 32;
    for (unsigned in : {160U, 256U, 2304U, 4128U}) {
        const auto weights_device = upload(stream, weights(cc::WeightFormat::q8_0, out, in, rng));
        const auto input = upload(stream, activations(9 * in, rng));
        const cc::DenseWeight w{weights_device.get(), cc::WeightFormat::q8_0, out, in};
        std::vector<float> expected(9 * out), actual(8 * out);
        auto reference = upload(stream, expected);
        auto result = upload(stream, actual);
        float* y = result.get();
        check_cuda(cc::dense_rows(w, input.get(), reference.get(), 9, nullptr, stream, cc::DenseArith::mma1));
        check_cuda(cudaMemcpyAsync(expected.data(), reference.get(), expected.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        check_cuda(cudaStreamSynchronize(stream));
        for (unsigned live : {1U, 8U}) {
            for (bool round : {false, true}) {
                if (round)
                    check_cuda(cc::dense_q8_mma1_rows_round(&w, &y, 1, input.get(), live, stream));
                else
                    check_cuda(cc::dense_rows(w, input.get(), y, live, nullptr, stream, cc::DenseArith::mma1));
                check_cuda(cudaMemcpyAsync(actual.data(), y, live * out * sizeof(float), cudaMemcpyDeviceToHost, stream));
                check_cuda(cudaStreamSynchronize(stream));
                for (unsigned i = 0; i < live * out; ++i) {
                    const float value = round ? strix::numeric::round_to_bf16(expected[i]) : expected[i];
                    if (std::bit_cast<std::uint32_t>(actual[i]) != std::bit_cast<std::uint32_t>(value))
                        throw std::runtime_error("Q8 MMA1 decode differs from NT=2");
                }
            }
        }
    }
}

constexpr auto force_split = rows::Bf16KChainPolicy::force_multirow;
constexpr float canary = 0x1p20f;

void verify_scratch(std::span<float> work, unsigned row_count, cudaStream_t stream) {
    std::vector<float> values(work.size() + 2U);
    check_cuda(cudaMemcpyAsync(values.data(), work.data() - 1U, values.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    check_cuda(cudaStreamSynchronize(stream));
    if (values.front() != canary || values.back() != canary)
        throw std::runtime_error("fixed K chains wrote a scratch guard");
    for (std::size_t i = 0; i < work.size(); ++i) {
        const float cell = values[i + 1U];
        if (cell != canary && std::isfinite(cell)) continue;
        std::fprintf(stderr, "fixed K chains rows=%u scratch_cell=%zu bits=%08x\n",
                     row_count, i, std::bit_cast<std::uint32_t>(cell));
        throw std::runtime_error("fixed K chain scratch cell was not written with a finite partial");
    }
}

void run(cc::WeightFormat format, std::uint32_t row_count, const strix::device::Profile& device,
         cudaStream_t stream, bool verify = false, std::string_view order = {}) {
    const bool bf16 = format == cc::WeightFormat::bf16;
    const auto storage = bf16 ? weight::kBf16WeightStorage : weight::kQ8WeightStorage;
    constexpr std::array<std::uint32_t, rows::kMaxJobs> inputs{32, 256, 288, 512, 1056, 2304, 4096, 4352};
    std::array<Buffers, rows::kMaxJobs> buffers;
    std::array<rows::Job, rows::kMaxJobs> jobs{};
    std::mt19937 rng(0xd35e1234U);
    for (unsigned j = 0; j < rows::kMaxJobs; ++j) {
        auto& buf = buffers[j];
        const auto in = verify && row_count <= cc::kMaxBf16RowsSplitK ? std::max(inputs[j], 1024U) : inputs[j];
        const auto out = (j % 4 + 1) * 16;
        const auto count = static_cast<std::size_t>(row_count) * out;
        buf.w = upload(stream, weights(format, out, in, rng));
        buf.x = upload(stream, activations(static_cast<std::size_t>(row_count) * in, rng));
        const bool in_place = j == 5;
        buf.y = upload(stream, in_place ? activations(count, rng) : std::vector<float>(count, 0x1p20f));
        buf.reference = upload(stream, std::vector<float>(count, -0x1p20f));
        rows::ChainId epilogue = 0;
        const float* residual = nullptr;
        if (j % 3 == 1 || in_place) {
            epilogue = cc::kRowsAddResidual;
            if (!in_place) buf.residual = upload(stream, activations(count, rng));
            residual = in_place ? buf.y.get() : buf.residual.get();
        } else if (bf16 && j % 3 == 2) {
            epilogue = cc::kRowsRoundBf16;
        }
        jobs[j] = {{buf.w.get(), storage}, out, in, {buf.x.get()}, {buf.y.get()}, epilogue, {{residual}, {}}};
    }

    for (unsigned j = 0; j < rows::kMaxJobs; ++j) {
        const auto& job = jobs[j];
        const auto* residual = static_cast<const float*>(job.aux[0].data);
        for (unsigned first = 0; first < row_count;) {
            const unsigned count = verify ? 1U : row_count;
            const auto offset = std::size_t{first} * job.out;
            auto* reference = buffers[j].reference.get() + offset;
            const auto* input = buffers[j].x.get() + std::size_t{first} * job.in;
            if (job.epilogue == cc::kRowsRoundBf16) {
                const cc::DenseWeight w{job.w.data, format, job.out, job.in};
                check_cuda(cc::dense_bf16_mma3_rows_round(&w, &reference, 1, input, count, stream));
            } else {
                cc::MmaCall single{};
                single.w[0] = job.w.data;
                single.y[0] = reference;
                single.out[0] = job.out;
                single.n = 1;
                single.format = format;
                single.in = job.in;
                single.rows = count;
                single.x = input;
                single.residual = residual ? residual + offset : nullptr;
                check_cuda(cc::dense_mma_launch(single, stream));
            }
            first += count;
        }
    }

    const auto domain = verify ? rows::RowDomain::verify : rows::RowDomain::incumbent;
    const auto plan = rows::plan({jobs, row_count, 0, rows::Packing::fewest_launches, domain}, device);
    if (plan.launches().size() != 1 || plan.launches()[0].tiles.count != rows::kMaxJobs)
        throw std::runtime_error("fixture requires one eight-job launch");
    const auto scratch_size = verify ? cc::dense_mma3_rows_split_floats(plan, force_split) : 0U;
    if (order.empty() && verify && bf16 && row_count <= cc::kMaxBf16RowsSplitK &&
        scratch_size != std::size_t{row_count} * cc::kBf16RowsSplitChains * 320U)
        throw std::runtime_error("underfilled BF16 fixture did not plan fixed K chains");
    DeviceBuffer<float> scratch;
    std::span<float> work;
    if (scratch_size != 0U) {
        scratch = upload(stream, std::vector<float>(scratch_size + 2U, canary));
        work = {scratch.get() + 1U, scratch_size};
    }
    check_cuda(cc::dense_mma3_rows_grouped(plan, stream, verify, work, force_split));
    check_cuda(cudaStreamSynchronize(stream));
    if (!work.empty()) verify_scratch(work, row_count, stream);

    for (unsigned j = 0; j < rows::kMaxJobs; ++j) {
        const auto count = static_cast<std::size_t>(row_count) * jobs[j].out;
        const auto bytes = count * sizeof(float);
        std::vector<float> actual(count), reference(count);
        check_cuda(cudaMemcpy(actual.data(), buffers[j].y.get(), bytes, cudaMemcpyDeviceToHost));
        check_cuda(cudaMemcpy(reference.data(), buffers[j].reference.get(), bytes, cudaMemcpyDeviceToHost));
        for (std::size_t k = 0; k < count; ++k) {
            const auto a = std::bit_cast<std::uint32_t>(actual[k]);
            const auto b = std::bit_cast<std::uint32_t>(reference[k]);
            if (std::isfinite(reference[k]) && a == b) continue;
            std::fprintf(stderr, "FAIL %s rows=%u job=%u element=%zu grouped=%08x separate=%08x\n",
                         bf16 ? "BF16" : "Q8_0", row_count, j, k, a, b);
            throw std::runtime_error("grouped output differs");
        }
    }
    std::printf("PASS %s rows=%u jobs=%u grouped == separate (bitwise)\n",
                bf16 ? "BF16" : "Q8_0", row_count, rows::kMaxJobs);
    if (!order.empty()) {
        if (work.empty()) {
            std::printf("BF16_SPLIT order=%.*s rows=%u declined\n", static_cast<int>(order.size()), order.data(), row_count);
            return;
        }
        cc::UniqueHandle<cudaEvent_t, cudaEventDestroy> start, stop;
        check_cuda(cudaEventCreate(start.put()));
        check_cuda(cudaEventCreate(stop.put()));
        for (const bool split : {order == "ba", order == "ab"}) {
            const auto enqueue = [&] {
                check_cuda(cc::dense_mma3_rows_grouped(plan, stream, true, split ? work : std::span<float>{}, force_split));
            };
            constexpr unsigned iterations = 32U;
            enqueue();
            check_cuda(cudaEventRecord(start.get(), stream));
            for (unsigned sample = 0; sample < iterations; ++sample) enqueue();
            check_cuda(cudaEventRecord(stop.get(), stream));
            check_cuda(cudaEventSynchronize(stop.get()));
            float ms = 0.0F;
            check_cuda(cudaEventElapsedTime(&ms, start.get(), stop.get()));
            std::printf("BF16_SPLIT order=%.*s rows=%u arm=%s us=%.2f\n", static_cast<int>(order.size()), order.data(),
                        row_count, split ? "on" : "off", 1000.0 * ms / iterations);
        }
        check_cuda(cudaMemsetAsync(work.data(), 0xff, work.size_bytes(), stream));
        check_cuda(cc::dense_mma3_rows_grouped(plan, stream, true, work, force_split));
        verify_scratch(work, row_count, stream);
    }
}

template <class T>
void compare_device(const T* a, const T* b, std::size_t elements) {
    std::vector<T> actual(elements), expected(elements);
    const auto bytes = elements * sizeof(T);
    check_cuda(cudaMemcpy(actual.data(), a, bytes, cudaMemcpyDeviceToHost));
    check_cuda(cudaMemcpy(expected.data(), b, bytes, cudaMemcpyDeviceToHost));
    if (std::memcmp(actual.data(), expected.data(), bytes) != 0)
        throw std::runtime_error("device outputs differ bitwise");
}

void verify_split_dispatch(const strix::device::Profile& device, cudaStream_t stream, unsigned live) {
    constexpr unsigned in = 2304U, out = 384U;
    const std::size_t cells = live * out, needed = cells * cc::kBf16RowsSplitChains;
    std::mt19937 rng(0xbf160013U);
    const std::array x{upload(stream, activations(live * in, rng)), upload(stream, activations(live * in, rng))};
    const auto w = upload(stream, weights(cc::WeightFormat::bf16, out, in, rng));
    const auto outputs = std::vector<float>(cells + out, -11.0F);
    const std::array y{upload(stream, outputs), upload(stream, outputs)};
    const std::array ref{upload(stream, outputs), upload(stream, outputs)};
    const auto scratch_values = std::vector<float>(needed + 2U, canary);
    const auto scratch = upload(stream, scratch_values);
    const auto untouched = upload(stream, scratch_values);
    const std::span work{scratch.get() + 1U, needed};
    const auto enqueue = [&](unsigned i, float* output, cc::Bf16RowsSplit split) {
        const strix::core::Bf16RowProjection projection{reinterpret_cast<const std::uint16_t*>(w.get()), out, output, true};
        check_cuda(cc::enqueue_bf16_dense_rows(x[i].get(), in, live, {&projection, 1U}, stream, cc::DenseArith::mma3,
            nullptr, nullptr, strix::core::Bf16Operand::fp32, nullptr, strix::serve::ResidentDenseRows::automatic, split));
    };
    for (unsigned i = 0; i < x.size(); ++i) enqueue(i, ref[i].get(), {});
    for (const cc::Bf16RowsSplit decline : {cc::Bf16RowsSplit{&device, work},
                                          cc::Bf16RowsSplit{&device, work.first(needed - 1U), force_split}}) {
        check_cuda(cudaMemsetAsync(y[0].get(), 0, cells * sizeof(float), stream));
        enqueue(0, y[0].get(), decline);
        check_cuda(cudaStreamSynchronize(stream));
        compare_device(y[0].get(), ref[0].get(), cells + out);
        compare_device(scratch.get(), untouched.get(), scratch_values.size());
    }
    const auto poison = [&] {
        check_cuda(cudaMemsetAsync(work.data(), 0xff, work.size_bytes(), stream));
        for (const auto& output : y) check_cuda(cudaMemsetAsync(output.get(), 0xff, cells * sizeof(float), stream));
    };
    const auto check_pairs = [&] {
        verify_scratch(work, live, stream);
        for (unsigned i = 0; i < x.size(); ++i) compare_device(y[i].get(), ref[i].get(), cells + out);
    };
    const auto enqueue_pair = [&] {
        for (unsigned i = 0; i < x.size(); ++i) enqueue(i, y[i].get(), {&device, work, force_split});
    };
    for (bool pdl : {false, true}) {
        cc::set_programmatic_launch(pdl);
        poison();
        enqueue_pair();
        check_pairs();
        cc::UniqueHandle<cudaGraph_t, cudaGraphDestroy> graph;
        cc::UniqueHandle<cudaGraphExec_t, cudaGraphExecDestroy> exec;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        enqueue_pair();
        check_cuda(cudaStreamEndCapture(stream, graph.put()));
        std::size_t nodes = 0;
        check_cuda(cudaGraphGetNodes(graph.get(), nullptr, &nodes));
        if (nodes != 4U) throw std::runtime_error("expected two producer and fold pairs in the split-K graph");
        check_cuda(cudaGraphInstantiate(exec.put(), graph.get(), 0U));
        for (unsigned replay = 0; replay < 8U; ++replay) {
            poison();
            check_cuda(cudaGraphLaunch(exec.get(), stream));
            check_pairs();
        }
        std::printf("PASS CUDA split-K fallback and scratch reuse rows=%u pdl=%s (bitwise)\n", live, pdl ? "on" : "off");
    }
}

void verify_a8(cudaStream_t stream, unsigned live = 17U, std::string_view order = {}) {
    namespace packed = strix::cuda::core::dense;
    const unsigned in = order.empty() ? 768U : 2304U;
    const unsigned out = order.empty() ? 41U : 3072U;
    const unsigned pitch = in + 32U, groups = pitch / 32U;
    std::mt19937 rng(0xa8dec0deU);
    const auto x = upload(stream, activations(live * in, rng));
    const auto w = upload(stream, weights(cc::WeightFormat::q8_0, out, in, rng));
    const auto gain = upload(stream, std::vector<std::uint16_t>(in, 0x3f80));
    const auto norm = upload(stream, std::vector<float>(live * in, -11.0F));
    const auto norm_ref = upload(stream, std::vector<float>(live * in, -11.0F));
    const auto result = upload(stream, std::vector<float>((live + 1) * out, -11.0F));
    const auto result_ref = upload(stream, std::vector<float>((live + 1) * out, -11.0F));
    const auto codes = upload(stream, std::vector<std::int8_t>(live * pitch, -120));
    const auto codes_ref = upload(stream, std::vector<std::int8_t>(live * pitch, -120));
    const auto deltas = upload(stream, std::vector<float>(live * groups, -11.0F));
    const auto deltas_ref = upload(stream, std::vector<float>(live * groups, -11.0F));
    const auto sums = upload(stream, std::vector<std::int32_t>(live * groups, -11));
    const auto sums_ref = upload(stream, std::vector<std::int32_t>(live * groups, -11));
    const rows::A8WriteView activation{codes.get(), deltas.get(), sums.get(), live, in, pitch};
    const cc::Q8A8DecodeProjection projection{{w.get(), cc::WeightFormat::q8_0, out, in}, result.get()};
    const cc::GroupedView layout{live, 1U, in};
    constexpr float eps = 1.0e-6F;
    if (cc::enqueue_rms_bf16_q8_a8_decode(x.get(), gain.get(), norm.get(), eps, activation, {&projection, 1},
            weight::Exactness::legacy_bitwise, stream) != cudaErrorInvalidValue)
        throw std::runtime_error("A8 decode admitted an EXACT binding");
    const auto staged = [&] {
        check_cuda(cc::rmsnorm_bf16(x.get(), layout, gain.get(), norm_ref.get(), layout, eps, stream));
        check_cuda(packed::launch_quantize_a8(norm_ref.get(), live, in / 32U, in, codes_ref.get(), deltas_ref.get(),
                                             sums_ref.get(), pitch, stream));
        check_cuda(packed::launch_packed_q8_a8({w.get(), in / 32U * 34U, 0, out, out, 0, in,
            codes_ref.get(), deltas_ref.get(), live, pitch, result_ref.get(), out, false}, stream));
    };
    const auto fused = [&] {
        check_cuda(cc::enqueue_rms_bf16_q8_a8_decode(x.get(), gain.get(), norm.get(), eps, activation, {&projection, 1},
            weight::Exactness::fast, stream));
    };
    staged();
    fused();
    check_cuda(cudaStreamSynchronize(stream));
    compare_device(norm.get(), norm_ref.get(), live * in);
    compare_device(codes.get(), codes_ref.get(), live * pitch);
    compare_device(deltas.get(), deltas_ref.get(), live * groups);
    compare_device(sums.get(), sums_ref.get(), live * groups);
    compare_device(result.get(), result_ref.get(), (live + 1) * out);
    if (order.empty()) {
        std::puts("PASS CUDA decode A8 fused producer == staged (bitwise), EXACT declined");
        return;
    }

    cc::UniqueHandle<cudaEvent_t, cudaEventDestroy> start, stop;
    check_cuda(cudaEventCreate(start.put()));
    check_cuda(cudaEventCreate(stop.put()));
    const auto measure = [&](auto enqueue, const char* arm) {
        constexpr unsigned iterations = 32U;
        enqueue();
        check_cuda(cudaEventRecord(start.get(), stream));
        for (unsigned sample = 0U; sample < iterations; ++sample) enqueue();
        check_cuda(cudaEventRecord(stop.get(), stream));
        check_cuda(cudaEventSynchronize(stop.get()));
        float ms = 0.0F;
        check_cuda(cudaEventElapsedTime(&ms, start.get(), stop.get()));
        std::printf("A8_DECODE rows=%u arm=%s us=%.2f\n", live, arm, 1000.0 * ms / iterations);
    };
    if (order == "ab") {
        measure(staged, "staged");
        measure(fused, "fused");
    } else {
        measure(fused, "fused");
        measure(staged, "staged");
    }
    std::printf("A8_DECODE rows=%u producer_parity=PASS\n", live);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view order = argc == 3 && std::string_view(argv[1]) == "--a8-decode-bench" ? argv[2] : "";
        if (argc != 1 && order != "ab" && order != "ba")
            throw std::invalid_argument("expected --a8-decode-bench ab|ba");
        int ordinal = 0, units = 0;
        check_cuda(cudaGetDevice(&ordinal));
        check_cuda(cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, ordinal));
        strix::device::Profile device{};
        device.units = static_cast<std::uint32_t>(units);
        cc::UniqueHandle<cudaStream_t, cudaStreamDestroy> stream;
        check_cuda(cudaStreamCreateWithFlags(stream.put(), cudaStreamNonBlocking));
        if (!order.empty()) {
            for (const unsigned rows : {1U, 8U, 32U, 64U}) verify_a8(stream.get(), rows, order);
            return 0;
        }
        verify_q8_decode(stream.get());
        for (auto format : {cc::WeightFormat::bf16, cc::WeightFormat::q8_0})
            for (auto row_count : {1U, 2U, 4U, 8U, 16U, 24U, 32U}) run(format, row_count, device, stream.get());
        auto narrow_fixture = device;
        narrow_fixture.units = std::max(narrow_fixture.units, 64U);
        for (auto row_count : {1U, 2U, 4U, 5U, 8U, 9U, 13U, 16U, 17U, 32U, 64U})
            run(cc::WeightFormat::bf16, row_count, narrow_fixture, stream.get(), true);
        for (unsigned rows : {2U, 8U, 13U, 16U}) verify_split_dispatch(narrow_fixture, stream.get(), rows);
        std::puts("PASS CUDA fixed K chains == single CTA (bitwise)");
        for (const auto split_order : {"ab", "ba"})
            for (unsigned rows : {2U, 8U, 16U}) run(cc::WeightFormat::bf16, rows, device, stream.get(), true, split_order);
        verify_a8(stream.get());
        std::puts("PASS CUDA grouped MMA3 rows");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL CUDA grouped MMA3 rows: %s\n", e.what());
        return 1;
    }
}
