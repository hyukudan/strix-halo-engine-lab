#include "cuda/core/lowprec/kv_q_read.cuh"
#include "kv_q_read_cases.hpp"

namespace {
namespace lp = strix::lowprec;

struct Runtime {
    static void check(cudaError_t status) {
        if (status == cudaSuccess) return;
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(2);
    }

    template <class T>
    static T* allocate(std::size_t count) {
        void* data = nullptr;
        check(cudaMallocManaged(&data, count * sizeof(T)));
        return static_cast<T*>(data);
    }

    static void free(void* data) { check(cudaFree(data)); }
    static void synchronize() { check(cudaDeviceSynchronize()); }
    static void enqueue(const lp::KvQReadArgs& args, const lp::Resolution<lp::KvQReadContract>& plan) {
        check(strix::cuda::core::lowprec::kv_q_read::enqueue(args, plan, nullptr));
    }
};
} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    cudaDeviceProp prop{};
    Runtime::check(cudaGetDeviceProperties(&prop, 0));
    const auto caps = lp::capabilities(lp::device_for_sm(static_cast<unsigned>(prop.major),
                                                       static_cast<unsigned>(prop.minor)));
    using strix::cuda::core::lowprec::kv_q_read::supports_native;
    const bool int8 = supports_native(caps, lp::MatrixClass::int8);
    const bool fp8 = supports_native(caps, lp::MatrixClass::fp8_e4m3);
    const bool fp4 = supports_native(caps, lp::MatrixClass::nvfp4) &&
                     strix::cuda::arch::native_nvfp4_status() == cudaSuccess;
    const bool pass =
        kv_q_cases::exercise<Runtime>(lp::kv_q::int8_g16, lp::MatrixClass::int8, int8) &&
        kv_q_cases::exercise<Runtime>(lp::kv_q::int4_g16, lp::MatrixClass::iu4, false) &&
        kv_q_cases::exercise<Runtime>(lp::kv_q::fp8_token, lp::MatrixClass::fp8_e4m3, fp8) &&
        kv_q_cases::exercise<Runtime>(lp::kv_q::nvfp4, lp::MatrixClass::nvfp4, fp4);
    return pass ? 0 : 1;
}
