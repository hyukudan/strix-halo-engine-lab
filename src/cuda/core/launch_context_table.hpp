#pragma once

// The per-context table behind launch_smem.hpp, free of the CUDA SDK so host tests run the same code against a
// stand-in runtime.

#include <map>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <utility>

namespace strix::cuda_core::launch_smem {

// Id of the current CUDA context; empty when the runtime cannot name it.
using Context = std::optional<unsigned long long>;

namespace detail {

struct Limits {
    std::shared_mutex mutex;
    std::map<std::pair<unsigned long long, const void*>, int> entries;
};

inline Limits& limits() {
    static Limits cache;
    return cache;
}

}  // namespace detail

// The null symbol caches the device budget. Other keys cache a symbol's
// configured limit. A CUDA context reset always gets a different key.
//
// `setup(bytes)` returns the runtime's status, whose zero value is success (cudaSuccess). It runs under the
// exclusive lock, once per key for any number of host threads; a failed setup is not recorded, so the next caller
// runs it again. Without a context id nothing is recorded and every call runs setup.
template <class Setup>
auto context_value(Context context, const void* kernel, Setup setup, int& bytes) -> decltype(setup(bytes)) {
    using Status = decltype(setup(bytes));
    constexpr Status success{};
    if (!context) return setup(bytes);

    auto& cache = detail::limits();
    const auto key = std::pair{*context, kernel};
    {
        const std::shared_lock lock(cache.mutex);
        const auto found = cache.entries.find(key);
        if (found != cache.entries.end()) {
            bytes = found->second;
            return success;
        }
    }

    const std::lock_guard lock(cache.mutex);
    if (const auto found = cache.entries.find(key); found != cache.entries.end()) {
        bytes = found->second;
        return success;
    }
    const auto status = setup(bytes);
    if (status == success) cache.entries.emplace(key, bytes);
    return status;
}

}  // namespace strix::cuda_core::launch_smem
