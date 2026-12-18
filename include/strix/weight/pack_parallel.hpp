#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <thread>
#include <vector>

namespace strix::weight::detail {

// Independent file operations. Report failures in manifest order even if workers finish out of order.
template<class Work>
void parallel_pack_entries(std::size_t count, unsigned threads, Work work) {
    if (threads <= 1 || count <= 1) {
        for (std::size_t i = 0; i < count; ++i) work(i);
        return;
    }
    std::vector<std::exception_ptr> errors(count);
    std::atomic<std::size_t> next{0};
    const auto run = [&] {
        for (;;) {
            const auto i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= count) return;
            try {
                work(i);
            } catch (...) {
                errors[i] = std::current_exception();
            }
        }
    };
    {
        std::vector<std::jthread> workers;
        for (std::size_t i = 1; i < std::min<std::size_t>(threads, count); ++i) workers.emplace_back(run);
        run();
    }
    for (const auto& error : errors)
        if (error) std::rethrow_exception(error);
}

}  // namespace strix::weight::detail
