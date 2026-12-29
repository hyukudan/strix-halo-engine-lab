#pragma once
#include "strix/cuda/core/staged_upload.hpp"
#include <future>
#include <memory>
#include <new>

namespace strix::cuda::core {
struct BankPlane {
    const PositionedFile *file;
    std::uint64_t offset;
    std::size_t bytes, destination;
};

// Read adjacent records together, including alignment slack for raw tensor
// offsets. Only workers touch scratch. The owner joins before reusing dst.
inline auto read_bank(std::vector<BankPlane> planes, unsigned char *dst,
                      std::size_t stride, std::size_t count, std::size_t workers) {
    std::vector<std::future<void>> tasks;
    if (!workers || !stride || planes.empty()) throw std::invalid_argument("invalid bank read");
    for (auto p : planes)
        if (!p.file || !p.bytes || p.bytes > stride || p.destination > stride - p.bytes)
            throw std::invalid_argument("invalid bank plane");
    const auto chunk = (std::max)(std::size_t{1}, (8U << 20) / stride);
    workers = (std::min)(workers, (count + chunk - 1) / chunk);
    for (std::size_t w = 0; w < workers; ++w) {
        tasks.emplace_back(std::async(std::launch::async, [=] {
            constexpr auto alignment = std::align_val_t{PositionedFile::kAlign};
            const auto capacity = chunk * stride + 2 * PositionedFile::kAlign;
            auto release = [](unsigned char *ptr) {
                ::operator delete(ptr, std::align_val_t{PositionedFile::kAlign});
            };
            std::unique_ptr<unsigned char, decltype(release)> scratch(
                static_cast<unsigned char *>(::operator new(capacity, alignment)), release);
            for (auto i = w * chunk; i < count; i += workers * chunk) {
                auto n = (std::min)(chunk, count - i);
                for (auto p : planes) {
                    auto out = dst + i * stride + p.destination;
                    auto offset = p.offset + i * p.bytes;
                    if (p.bytes == stride && !(reinterpret_cast<std::uintptr_t>(out) % PositionedFile::kAlign)
                        && !(offset % PositionedFile::kAlign)) {
                        p.file->read_exact(offset, n * stride, out);
                    } else {
                        p.file->read_exact(offset, n * p.bytes, scratch.get(), capacity);
                        for (std::size_t k = 0; k < n; ++k)
                            std::memcpy(out + k * stride, scratch.get() + k * p.bytes, p.bytes);
                    }
                }
            }
        }));
    }
    return tasks;
}
} // namespace strix::cuda::core
