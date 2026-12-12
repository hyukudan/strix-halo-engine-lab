#pragma once
// Host-only fault injection double. Never a substitute for compiling/running oneAPI.
#include <cstddef>
#include <array>
#include <cstdint>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <deque>
#include <memory>
#include <new>
#include <cstring>
#include <cmath>

namespace sycl {
struct exception : std::runtime_error { exception() : std::runtime_error("injected SYCL failure") {} };
using exception_list = std::vector<std::exception_ptr>;
namespace test {
enum class Fault { none, construct, info, device_alloc, shared_alloc, host_alloc, release, copy, submit, wait };
inline Fault fault = Fault::none;
inline bool async_wait = false, async_destroy = false, null_alloc = false;
inline int live = 0, delivered = 0, missing_handler = 0, info_calls = 0;
inline char storage = 0;
inline void fail(Fault at) { if (fault == at) throw exception{}; }
struct DeviceInfo {
    std::string pci = "0000:03:00.0";
    unsigned char uuid = 1;
    std::uint32_t vendor = 0x8086U, id = 0xe200U;
    bool level_zero = true, usm = true;
};
inline std::vector<DeviceInfo> devices{DeviceInfo{}};
inline unsigned enumerations = 0;
// Optional deferred execution for ordering/retirement tests; fault tests stay inert.
struct Work {
    DeviceInfo selected;
    std::deque<std::function<void()>> pending;
    std::size_t submitted=0,completed=0;
    std::size_t waits=0, copies=0, kernels=0, allocations=0, releases=0;
    std::size_t copy_bytes=0, largest_allocation=0;
    std::size_t fail_copy=0, fail_kernel=0, fail_wait=0, fail_from_wait=0;
};
inline bool execute=false, have_device=true;
inline std::uint64_t global_bytes = 1ULL << 32, max_allocation_bytes = 1ULL << 31;
inline std::vector<std::shared_ptr<Work>> queues;
inline void submit(const std::shared_ptr<Work>& work,std::function<void()> action) {
    work->pending.push_back(std::move(action)); ++work->submitted;
}
inline void drain(const std::shared_ptr<Work>& work,std::size_t until) {
    while(work->completed<until) {
        auto action=std::move(work->pending.front()); work->pending.pop_front();
        action(); ++work->completed;
    }
}
}
namespace info {
enum class device_type { gpu };
namespace device {
struct name { using type = std::string; };
struct vendor_id { using type = std::uint32_t; };
struct max_compute_units { using type = std::uint32_t; };
struct global_mem_size { using type = std::uint64_t; };
struct max_mem_alloc_size { using type = std::uint64_t; };
struct local_mem_size { using type = std::uint64_t; };
}
}
namespace ext::intel::info::device {
struct device_id { using type = std::uint32_t; };
struct uuid { using type = std::array<unsigned char, 16>; };
struct pci_address { using type = std::string; };
}
namespace property::queue { struct in_order {}; }
enum class backend { ext_oneapi_level_zero, opencl };
enum class aspect { ext_intel_device_id, ext_intel_device_info_uuid, ext_intel_pci_address, usm_device_allocations };
struct device {
    test::DeviceInfo facts;
    static std::vector<device> get_devices(info::device_type) {
        ++test::enumerations;
        if (!test::have_device) return {};
        std::vector<device> result;
        for (const auto& entry : test::devices) result.push_back({entry});
        return result;
    }
    backend get_backend() const { return facts.level_zero ? backend::ext_oneapi_level_zero : backend::opencl; }
    bool has(aspect a) const {
        if (a == aspect::ext_intel_pci_address) return !facts.pci.empty();
        if (a == aspect::usm_device_allocations) return facts.usm;
        return true;
    }
    template<class T> typename T::type get_info() const {
        if (test::fault == test::Fault::info && ++test::info_calls == 3) throw exception{};
        if constexpr (std::is_same_v<T, info::device::global_mem_size>) return test::global_bytes;
        else if constexpr (std::is_same_v<T, info::device::max_mem_alloc_size>) return test::max_allocation_bytes;
        else if constexpr (std::is_same_v<T, info::device::vendor_id>) return facts.vendor;
        else if constexpr (std::is_same_v<T, info::device::name>) return "Test GPU";
        else if constexpr (std::is_same_v<T, ext::intel::info::device::device_id>) return facts.id;
        else if constexpr (std::is_same_v<T, ext::intel::info::device::pci_address>) return facts.pci;
        else if constexpr (std::is_same_v<T, ext::intel::info::device::uuid>) return {facts.uuid};
        else if constexpr (std::is_arithmetic_v<typename T::type>) return static_cast<typename T::type>(0xe200U);
        else return typename T::type{};
    }
};
template<int N> struct range {
    std::size_t rows, columns;
    explicit range(std::size_t x, std::size_t y = 1) : rows(x), columns(y) {}
};
template<int N> struct id {
    std::size_t row, column;
    std::size_t operator[](std::size_t axis) const { return axis == 0 ? row : column; }
};
class queue {
    std::shared_ptr<test::Work> work_=std::make_shared<test::Work>();
    std::function<void(exception_list)> handler_;
    void deliver() {
        ++test::delivered;
        if (!handler_) { ++test::missing_handler; throw exception{}; } // Never terminate the test runner.
        handler_({std::make_exception_ptr(exception{})});
    }
public:
    test::Work& work() const { return *work_; }
    queue(const device&, property::queue::in_order) { test::fail(test::Fault::construct); ++test::live; test::queues.push_back(work_); }
    template<class H> queue(const device& d, H handler, property::queue::in_order)
        : handler_(std::move(handler)) {
        test::fail(test::Fault::construct);
        work_->selected = d.facts;
        ++test::live;
        test::queues.push_back(work_);
    }
    ~queue() noexcept {
        if (test::async_destroy) {
            try { deliver(); } catch (...) { /* recorded by delivered; test checks handler presence */ }
        }
        --test::live;
    }
    void wait_and_throw() {
        if (++work_->waits == work_->fail_wait) throw exception{};
        if (work_->fail_from_wait && work_->waits >= work_->fail_from_wait) throw exception{};
        test::fail(test::Fault::wait);
        if(test::execute) test::drain(work_,work_->submitted);
        if (test::async_wait) { test::async_wait = false; deliver(); }
    }
    void memcpy(void* dst, const void* src, std::size_t bytes) {
        test::fail(test::Fault::copy);
        if (work_->copies + 1 == work_->fail_copy) throw exception{};
        ++work_->copies;
        work_->copy_bytes += bytes;
        if(test::execute) test::submit(work_,[=] { std::memcpy(dst,src,bytes); });
    }
    template<int N, class F> void parallel_for(range<N> extent, F action) {
        test::fail(test::Fault::submit);
        if (work_->kernels + 1 == work_->fail_kernel) throw exception{};
        ++work_->kernels;
        if (test::execute) test::submit(work_, [=] {
            for (std::size_t x = 0; x < extent.rows; ++x)
                for (std::size_t y = 0; y < extent.columns; ++y)
                    action(id<N>{x, y});
        });
    }
};
inline void* allocation(test::Fault kind) {
    test::fail(kind);
    return test::null_alloc ? nullptr : &test::storage;
}
inline void* malloc_device(std::size_t, queue&) { return allocation(test::Fault::device_alloc); }
inline void* aligned_alloc_device(std::size_t alignment, std::size_t bytes, queue& q) {
    auto* dummy = allocation(test::Fault::device_alloc);
    if (!dummy || !test::execute) return dummy;
    if (alignment != 64) throw exception{};
    auto* result = ::operator new(bytes, std::align_val_t{64});
    ++q.work().allocations;
    if (bytes > q.work().largest_allocation) q.work().largest_allocation = bytes;
    return result;
}
inline void* malloc_shared(std::size_t, queue&) { return allocation(test::Fault::shared_alloc); }
inline void* malloc_host(std::size_t, queue&) { return allocation(test::Fault::host_alloc); }
inline void free(void* data, queue& q) {
    test::fail(test::Fault::release);
    if (data && data != &test::storage) {
        ++q.work().releases;
        ::operator delete(data, std::align_val_t{64});
    }
}
using std::exp;
using std::isfinite;
using std::sqrt;
} // namespace sycl
