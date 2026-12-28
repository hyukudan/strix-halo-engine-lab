#include "../src/hip/core/prefill_banks.hpp"
#include <array>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace {
constexpr unsigned bytes = 4096;
constexpr unsigned units = 8;

__global__ void verify(const unsigned char* slots, unsigned first, unsigned second, unsigned* error, bool gate) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned part = i / bytes % 3;
    if ((part != 1) != gate) return;
    const unsigned expert = i < 3 * bytes ? first : second;
    if (slots[i] != 3 * expert + part) atomicOr(error, 1U);
}

void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
}

int main() {
    const auto path = std::filesystem::current_path() / "prefill-banks-fixture.bin";
    {
        std::ofstream out(path, std::ios::binary);
        for (unsigned i = 0; i < units * 3; ++i) {
            std::array<char, bytes> page{};
            page.fill(static_cast<char>(i));
            out.write(page.data(), bytes);
        }
        if (!out) return 1;
    }
    const auto source = strix::moe::SubsetSource::open(path.string().c_str(), 0, bytes * 3, bytes * 3, units);
    std::filesystem::remove(path);
    strix::hip::core::PrefillBanks banks(bytes);
    unsigned* error = nullptr;
    check(hipMalloc(&error, sizeof(unsigned)));
    check(hipMemset(error, 0, sizeof(unsigned)));
    for (unsigned i = 0; i < units; ++i) {
        const std::array<unsigned, 2> ids{i, units - i - 1};
        banks.start(i % 3, source, ids);
        banks.consume(i % 3, nullptr, [&](const unsigned char* slots, auto down) {
            verify<<<6 * bytes / 256, 256>>>(slots, ids[0], ids[1], error, true);
            down.get();
            verify<<<6 * bytes / 256, 256>>>(slots, ids[0], ids[1], error, false);
            check(hipGetLastError());
        });
    }
    unsigned result = 0;
    check(hipMemcpy(&result, error, sizeof(unsigned), hipMemcpyDeviceToHost));
    check(hipFree(error));
    return result ? 1 : 0;
}
