#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "low_bit_hip.hpp"
#include "core/iu4a4_dense.hpp"
#include "core/lowprec_hip/q8_a8_prefill.hpp"

#include <algorithm>
#include <stdexcept>

namespace strix::gemma4::prefill {
namespace {
namespace a4 = core::iu4a4_dense;

void checked(hipError_t error) {
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}

struct GemmaWeightSource {
    LinearView view;

    __device__ float requantise(unsigned column, unsigned block, unsigned outputs, auto codes) const {
        const auto first = block * core::iu4a4_rot::kBlock;
        const auto value = [&](unsigned k) { return gpu::coefficient(view, column, first + k); };
        return core::iu4a4_rot::requantise_values(value, block, column, outputs, codes);
    }
};
}  // namespace

void LowBitWeights::prepare(LowBit mode, const HostWeights& weights, gpu::Queue queue) {
    if (mode == LowBit::off) return;
    const auto& active = hip::arch::detail::current_device_caps();
    if (!low_bit_device(mode, lowprec::capabilities(lowprec::device_for_gfx(active.arch)), active.rdna3_refusal.empty()))
        throw std::invalid_argument("Gemma4 low-bit prefill requires a native RDNA3-layout integer WMMA device");
    const auto stream = static_cast<hipStream_t>(queue);
    mode_ = mode;
    const auto add = [&](LinearView matrix) {
        if (!uses(matrix, 16U)) return;
        if (mode_ == LowBit::iu4a4) {
            auto [it, inserted] = rotated_.try_emplace(matrix.data);
            if (!inserted) return;
            auto& image = it->second;
            image.codes.resize(a4::weight_code_bytes(matrix.inputs, matrix.outputs));
            image.steps.resize(a4::weight_step_bytes(matrix.inputs, matrix.outputs));
            a4::enqueue_requantise_source(GemmaWeightSource{matrix}, matrix.inputs, matrix.outputs,
                image.codes.as<std::uint8_t>(), image.steps.as<float>(), stream);
            checked(hipGetLastError());
            bytes_ += image.codes.size() + image.steps.size();
        }
        width_ = std::max(width_, matrix.inputs);
        ++count_;
    };
    add(weights.ple_model);
    for (const auto& layer : weights.layer)
        for (const auto matrix : {layer.q, layer.k, layer.v, layer.o, layer.gate, layer.up, layer.down,
                                  layer.ple_gate, layer.ple_projection}) add(matrix);
    if (count_ == 0U)
        throw std::invalid_argument("Gemma4 low-bit prefill found no eligible projection tensors for the requested format");
    if (mode_ == LowBit::iu4a4) checked(hipStreamSynchronize(stream));
}

bool LowBitWeights::uses(LinearView matrix, unsigned rows) const {
    return low_bit_linear(mode_, matrix, rows) != LowBit::off &&
           (mode_ != LowBit::q8_a8 || reinterpret_cast<std::uintptr_t>(matrix.data) % 4U == 0U);
}

void LowBitWeights::reserve(Scratch& scratch, unsigned rows) const {
    if (mode_ == LowBit::q8_a8) {
        scratch.codes.resize(std::size_t(q8_rows::kDenseA8WideRows) * width_);
        scratch.scales.resize(std::size_t(q8_rows::kDenseA8WideRows) * (width_ / 32U) * sizeof(float));
    } else if (mode_ == LowBit::iu4a4) {
        scratch.codes.resize(a4::act_code_bytes(rows, width_));
        scratch.scales.resize(a4::act_u_bytes(rows, width_));
        scratch.base.resize(a4::act_base_bytes(rows));
    }
}

void LowBitWeights::project(LinearView matrix, const float* input, float* output, unsigned rows,
                            Scratch& scratch, gpu::Queue queue, unsigned* failure) const {
    const auto stream = static_cast<hipStream_t>(queue);
    if (mode_ == LowBit::q8_a8) {
        q8_rows::launch_q8_a8_prefill(matrix.data, input, output, rows, matrix.inputs, matrix.outputs,
                                    {scratch.codes.as<std::int8_t>(), scratch.scales.as<float>()}, stream);
    } else {
        const auto& image = rotated_.at(matrix.data);
        const a4::Act act{scratch.codes.as<std::uint8_t>(), scratch.scales.as<std::uint32_t>(),
                          scratch.base.as<float>(), rows, matrix.inputs};
        a4::enqueue_quantise(input, matrix.inputs, act, stream);
        a4::enqueue_gemm(a4::Weights{image.codes.as<std::uint8_t>(), image.steps.as<float>(), matrix.inputs, matrix.outputs},
                         act, a4::OutCols{output, matrix.outputs, matrix.outputs / 16U}, stream);
    }
    checked(hipGetLastError());
    gpu::check_finite(output, std::size_t(rows) * matrix.outputs, failure, queue);
}

}  // namespace strix::gemma4::prefill
