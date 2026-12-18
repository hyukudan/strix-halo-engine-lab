// Standalone Linux HIP probe. Link with src/core/hip_tier_read.cpp using hipcc.
// Input is a read-only expert bank containing at least 320 contiguous units.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <system_error>
#include <thread>
#include <unistd.h>

extern "C" bool __wrap__ZN2ts9ring_readEmiPvmm(std::uint64_t, int, void*, std::uint64_t, std::uint64_t);

int main(int argc, char** argv) {
    constexpr std::size_t unit = 18800640, lanes = 8, count = 320;
    if (argc != 2) return 1;
    const int fd = ::open(argv[1], O_RDONLY | O_DIRECT);
    auto* host = static_cast<char*>(std::aligned_alloc(4096, unit * lanes));
    auto* reference = static_cast<char*>(std::aligned_alloc(4096, unit));
    if (fd < 0 || !host || !reference ||
        hipHostRegister(host, unit * lanes, hipHostRegisterMapped) != hipSuccess) return 2;
    void* device = nullptr;
    if (hipHostGetDevicePointer(&device, host, 0) != hipSuccess) return 3;
    auto read = [&](char* dst, std::size_t bytes, std::size_t offset) {
        if (!__wrap__ZN2ts9ring_readEmiPvmm(0, fd, dst, bytes, offset)) std::abort();
    };
    for (unsigned readers : {1u, 8u, 8u, 8u}) {
        std::thread threads[lanes];
        const auto start = std::chrono::steady_clock::now();
        for (unsigned i = 0; i < readers; ++i)
            threads[i] = std::thread([&, i] {
                for (std::size_t j = i; j < count; j += readers) read(host + i * unit, unit, j * unit);
            });
        for (unsigned i = 0; i < readers; ++i) threads[i].join();
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::printf("%u readers %.4f s %.3f GB/s\n", readers, seconds, count * unit / seconds / 1e9);
        for (unsigned i = 0; i < readers; ++i) {
            if (::pread(fd, reference, unit, (count - readers + i) * unit) != unit ||
                std::memcmp(reference, host + i * unit, unit)) return 4;
        }
    }
    if (hipMemset(device, 0, unit) != hipSuccess || hipDeviceSynchronize() != hipSuccess) return 5;
    read(host + 1, unit - 21, 13);
    if (::pread(fd, reference, unit, 0) != unit || std::memcmp(reference + 13, host + 1, unit - 21) ||
        host[0] || host[unit - 20]) return 6;
    if (hipHostUnregister(host) != hipSuccess) return 7;
    std::free(host);
    std::free(reference);
    ::close(fd);
    std::puts("byte and guard checks passed");
}
