#include <cuda_runtime.h>
#include "strix/cuda/core/rot_lut275.hpp"

namespace test_gpu {
using strix::cuda::core::rot_lut275::launch;
using Properties = cudaDeviceProp;
constexpr auto success = cudaSuccess, invalid = cudaErrorInvalidValue;
constexpr auto no_device = cudaErrorNoDevice, no_driver = cudaErrorInsufficientDriver;
constexpr auto h2d = cudaMemcpyHostToDevice, d2h = cudaMemcpyDeviceToHost;
inline auto properties(Properties* p) { return cudaGetDeviceProperties(p, 0); }
inline auto count(int* n) { return cudaGetDeviceCount(n); }
inline auto allocate(void** p, std::size_t n) { return cudaMalloc(p, n); }
inline void release(void* p) { (void)cudaFree(p); }
inline auto copy(void* dst, const void* src, std::size_t n, cudaMemcpyKind kind) { return cudaMemcpy(dst, src, n, kind); }
inline auto message(cudaError_t e) { return cudaGetErrorString(e); }
}  // namespace test_gpu

#define STRIX_PAIR_TEST_FORMAT rot_lut275
#define STRIX_PAIR_TEST_NAME "rot-lut275"
#include "../rot_lut325_device_tests.hpp"
