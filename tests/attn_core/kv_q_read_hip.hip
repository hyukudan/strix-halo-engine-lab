#include "attn_core/kv_q_read.hpp"
#include "kv_q_read_cases.hpp"

namespace {
namespace lp = strix::lowprec;

struct Runtime {
    static void check(hipError_t status) {
        if (status == hipSuccess) return;
        std::fprintf(stderr, "%s\n", hipGetErrorString(status));
        std::exit(2);
    }

    template <class T>
    static T* allocate(std::size_t count) {
        void* data = nullptr;
        check(hipMallocManaged(&data, count * sizeof(T)));
        return static_cast<T*>(data);
    }

    static void free(void* data) { check(hipFree(data)); }
    static void synchronize() { check(hipDeviceSynchronize()); }
    static void enqueue(const lp::KvQReadArgs& args, const lp::Resolution<lp::KvQReadContract>& plan) {
        check(strix::attn_core::kv_q_read::enqueue(args, plan, nullptr));
    }
};
} // namespace

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) return 77;
    hipDeviceProp_t props{};
    Runtime::check(hipGetDeviceProperties(&props, 0));
    const auto caps = lp::capabilities(lp::device_for_gfx(props.gcnArchName));
    const bool native = strix::attn_core::kv_q_read::supports_native(caps, lp::MatrixClass::iu8) &&
                        props.warpSize == 32;
    const bool pass =
        kv_q_cases::exercise<Runtime>(lp::kv_q::int8_g16, lp::MatrixClass::iu8, native) &&
        kv_q_cases::exercise<Runtime>(lp::kv_q::int4_g16, lp::MatrixClass::iu4, native) &&
        kv_q_cases::exercise<Runtime>(lp::kv_q::fp8_token, lp::MatrixClass::fp8_e4m3, false) &&
        kv_q_cases::exercise<Runtime>(lp::kv_q::nvfp4, lp::MatrixClass::nvfp4, false);
    return pass ? 0 : 1;
}
