// Load-time transcoding of GGUF tensors into the storage forms the RTX kernels take (see cuda_qwen_transcode.hpp).
#include "strix/cuda/qwen_transcode.hpp"
#include "strix/cuda/qwen_quant.cuh"

#include "../../core/dense/q8_0_encode.cuh"

#include <stdexcept>
#include <string>

namespace strix::cuda::transcode {
namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("transcode ") + what + ": " + cudaGetErrorString(e));
}

// quantize_row_q8_0_ref of ggml: d = amax / 127, id = d ? 1 / d : 0, d stored as FP16, q = roundf(x * id).
__global__ void to_q8_0_kernel(const std::uint8_t* src, std::uint32_t type, std::uint64_t groups, std::uint8_t* dst) {
    const std::uint64_t g = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    float v[32];
    const quant::Geometry geo = quant::geometry(type);
    const std::uint64_t per = geo.block_elements / 32U;
    quant::decode_group(type, src + (g / per) * geo.block_bytes, static_cast<unsigned>(g % per), v);
    core::encode_q8_0(v, dst + g * 34U);
}

__global__ void to_f32_kernel(const std::uint8_t* src, std::uint32_t type, std::uint64_t groups, float* dst) {
    const std::uint64_t g = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    const quant::Geometry geo = quant::geometry(type);
    const std::uint64_t per = geo.block_elements / 32U;
    quant::decode_group(type, src + (g / per) * geo.block_bytes, static_cast<unsigned>(g % per), dst + 32U * g);
}

}  // namespace

bool supported(std::uint32_t ggml_type) { return quant::geometry(ggml_type).block_elements != 0; }

std::uint64_t q8_0_bytes(std::uint64_t elements) { return elements / 32U * 34U; }

void to_q8_0(const void* src, std::uint32_t ggml_type, std::uint64_t elements, void* dst, cudaStream_t stream) {
    if (!supported(ggml_type) || elements % 32U) throw std::invalid_argument("transcode to Q8_0: unsupported type or size");
    const std::uint64_t groups = elements / 32U;
    to_q8_0_kernel<<<static_cast<unsigned>((groups + 255U) / 256U), 256, 0, stream>>>(static_cast<const std::uint8_t*>(src), ggml_type,
        groups, static_cast<std::uint8_t*>(dst));
    check(cudaGetLastError(), "q8_0 launch");
}

void to_f32(const void* src, std::uint32_t ggml_type, std::uint64_t elements, float* dst, cudaStream_t stream) {
    if (!supported(ggml_type) || elements % 32U) throw std::invalid_argument("transcode to F32: unsupported type or size");
    const std::uint64_t groups = elements / 32U;
    to_f32_kernel<<<static_cast<unsigned>((groups + 255U) / 256U), 256, 0, stream>>>(static_cast<const std::uint8_t*>(src), ggml_type,
        groups, dst);
    check(cudaGetLastError(), "f32 launch");
}

}  // namespace strix::cuda::transcode
