#include "strix/hip_token_sampling.hpp"
#include "strix/token_sampling.hpp"

#include <hip/hip_runtime.h>
#include <stdexcept>
#include <string>

namespace strix {
namespace {
#include "core/token_sampling_patch.inl"
std::uint64_t row_bytes(const ExecutionBufferAddress& row, std::uint32_t vocabulary) {
    const auto bytes = static_cast<std::uint64_t>(vocabulary) * sizeof(float);
    if (!row.address || row.bytes < bytes)
        throw std::invalid_argument("sampled logits row is smaller than the vocabulary");
    return bytes;
}
}  // namespace

void patch_hip_logits_row(const ExecutionBufferAddress& row, std::uint32_t vocabulary, void* stream,
                          const LogitPatch& patch) {
    if (!patch.size && patch.force == UINT32_MAX) return;
    (void)row_bytes(row, vocabulary);
    patch_target_logits<<<1, 32, 0, static_cast<hipStream_t>(stream)>>>(
        reinterpret_cast<float*>(row.address), vocabulary, patch);
    if (const auto status = hipGetLastError(); status != hipSuccess)
        throw std::runtime_error(hipGetErrorString(status));
}

void read_hip_logits_row(const ExecutionBufferAddress& row, std::uint32_t vocabulary, void* stream,
                         std::span<float> out) {
    const auto bytes = row_bytes(row, vocabulary);
    if (out.size() != vocabulary) throw std::invalid_argument("logits output must span the vocabulary");
    const auto check = [](hipError_t e, const char* what) {
        if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
    };
    const auto s = static_cast<hipStream_t>(stream);
    check(hipMemcpyAsync(out.data(), reinterpret_cast<const void*>(row.address), bytes, hipMemcpyDeviceToHost, s),
          "sampled logits readback");
    check(hipStreamSynchronize(s), "sampled logits readback completion");
}

void read_hip_logits_row(const ExecutionBufferAddress& row, std::uint32_t vocabulary, void* stream,
                         std::vector<float>& out) {
    (void)row_bytes(row, vocabulary);
    out.resize(vocabulary);
    read_hip_logits_row(row, vocabulary, stream, std::span(out));
}
}  // namespace strix
