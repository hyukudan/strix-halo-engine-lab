#include <hip/hip_runtime.h>
#include "strix/hip_rot_lut325_launcher.hpp"

namespace test_gpu {
using strix::hip_rot_lut325::launch;
using Properties = hipDeviceProp_t;
constexpr auto success = hipSuccess, invalid = hipErrorInvalidValue;
constexpr auto no_device = hipErrorNoDevice, no_driver = hipErrorInsufficientDriver;
constexpr auto h2d = hipMemcpyHostToDevice, d2h = hipMemcpyDeviceToHost;
inline auto properties(Properties* p) { return hipGetDeviceProperties(p, 0); }
inline auto count(int* n) { return hipGetDeviceCount(n); }
inline auto allocate(void** p, std::size_t n) { return hipMalloc(p, n); }
inline void release(void* p) { (void)hipFree(p); }
inline auto copy(void* dst, const void* src, std::size_t n, hipMemcpyKind kind) { return hipMemcpy(dst, src, n, kind); }
inline auto message(hipError_t e) { return hipGetErrorString(e); }
}  // namespace test_gpu

#include "rot_lut325_device_tests.hpp"
