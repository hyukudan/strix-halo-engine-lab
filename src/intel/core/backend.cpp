#include "backend.hpp"
#include "intel/weight/source.hpp"

#if defined(STRIX_HAVE_SYCL) && STRIX_HAVE_SYCL
#include "strix/device/intel_enumerator.hpp"

#include "backend_sycl.hpp"
#if defined(STRIX_HAVE_SYCL_MATRIX)
#include "xmx_sycl.hpp"
#endif
#include <atomic>
#include <exception>
#include <memory>
#include <utility>
#endif

namespace strix::intel {

const char* status_name(Status status) noexcept {
    switch (status) {
        case Status::ok: return "ok";
        case Status::not_built: return "not_built";
        case Status::unsupported: return "unsupported";
        case Status::invalid: return "invalid";
        default: return "device_error";
    }
}

#if defined(STRIX_HAVE_SYCL) && STRIX_HAVE_SYCL
namespace {
struct AsyncFailure {
    std::atomic_bool failed{false}, recorded{false};
    std::exception_ptr first;

    void remember(sycl::exception_list& errors) noexcept {
        if (errors.size() == 0 || failed.exchange(true, std::memory_order_relaxed)) return;
        // Only the first handler writes the exception. A racing wait can see
        // failure immediately and only reads the payload after publication.
        first = *errors.begin();
        recorded.store(true, std::memory_order_release);
    }
};

struct QueueState {
    // The handler owns its state too, including while the SYCL queue is destroyed.
    std::shared_ptr<AsyncFailure> failure = std::make_shared<AsyncFailure>();
    sycl::queue queue;
    explicit QueueState(const sycl::device& d)
        : queue(d, [error = failure](sycl::exception_list errors) noexcept {
              error->remember(errors);
          }, sycl::property::queue::in_order{}) {}
};
QueueState* q(Queue queue) { return static_cast<QueueState*>(queue.impl); }

template <class F> Status status_boundary(F&& action) noexcept {
    try {
        return action();
    } catch (...) {
        // Includes SYCL exceptions and host allocation/resource failures.
        return Status::device_error;
    }
}
} // namespace

sycl::queue& detail::native_queue(Queue queue) { return q(queue)->queue; }

Capabilities detail::capabilities(const sycl::device& d) {
    Capabilities caps;
    if (d.has(sycl::aspect::ext_intel_device_id))
        caps.arch = device::intel_arch_from_device_id(d.get_info<sycl::ext::intel::info::device::device_id>());
    caps.compute_units = d.get_info<sycl::info::device::max_compute_units>();
    caps.global_bytes = d.get_info<sycl::info::device::global_mem_size>();
    caps.max_allocation_bytes = d.get_info<sycl::info::device::max_mem_alloc_size>();
    caps.local_bytes = d.get_info<sycl::info::device::local_mem_size>();
    caps.integrated = device::intel_arch_integrated(caps.arch);
#if defined(STRIX_HAVE_SYCL_MATRIX)
    caps.xmx = query_xmx(d);
    if (caps.xmx) caps.subgroup = arch::xe2::kSubgroup;
#endif
    caps.device_usm = d.has(sycl::aspect::usm_device_allocations);
    return caps;
}

void detail::create_native_queue(Queue& queue, const sycl::device& d) {
    queue.impl = new QueueState(d);
}

bool sycl_built() noexcept { return true; }

Status open_queue(int ordinal, Queue* queue, Capabilities* caps) {
    if (!queue || queue->impl || ordinal < 0) return Status::invalid;
    return status_boundary([&] {
        int seen = 0;
        for (const auto& d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
            if (d.get_backend() != sycl::backend::ext_oneapi_level_zero || seen++ != ordinal) continue;
            if (!device::intel_level_zero(d)) return Status::unsupported;
            auto fresh = caps ? detail::capabilities(d) : Capabilities{};
            detail::create_native_queue(*queue, d);
            if (caps) *caps = std::move(fresh);
            return Status::ok;
        }
        return Status::unsupported;
    });
}

void close_queue(Queue& queue) noexcept {
    delete q(queue);
    queue.impl = nullptr;
}

Status allocate(Queue queue, MemoryKind kind, std::size_t bytes, void** out) {
    if (out) *out = nullptr;
    if (!q(queue) || !out) return Status::invalid;
    return status_boundary([&] {
        switch (kind) {
            case MemoryKind::device: *out = sycl::malloc_device(bytes, q(queue)->queue); break;
            case MemoryKind::shared: *out = sycl::malloc_shared(bytes, q(queue)->queue); break;
            case MemoryKind::host: *out = sycl::malloc_host(bytes, q(queue)->queue); break;
            default: return Status::invalid;
        }
        return *out ? Status::ok : Status::device_error;
    });
}

Status release(Queue queue, void* pointer) {
    if (!q(queue)) return Status::invalid;
    return status_boundary([&] {
        sycl::free(pointer, q(queue)->queue);
        return Status::ok;
    });
}

Status copy(Queue queue, void* dst, const void* src, std::size_t bytes) {
    if (!q(queue)) return Status::invalid;
    return status_boundary([&] {
        q(queue)->queue.memcpy(dst, src, bytes);
        return Status::ok;
    });
}

detail::Completion detail::wait_queue(Queue queue) noexcept {
    if (!q(queue)) return {Status::invalid, false, {}};
    try {
        q(queue)->queue.wait_and_throw();
        const auto& failure = *q(queue)->failure;
        if (!failure.failed.load(std::memory_order_relaxed)) return {Status::ok, true, {}};
        return {Status::device_error, true, failure.recorded.load(std::memory_order_acquire)
            ? failure.first : std::exception_ptr{}};
    } catch (...) {
        return {Status::device_error, false, std::current_exception()};
    }
}

Status synchronize(Queue queue) { return detail::wait_queue(queue).status; }

Status enqueue_dense_q8a8(Queue queue, const dense::Q8A8View& view) {
    if (!q(queue)) return Status::invalid;
    if (!::strix::weight::intel::validate_view(view)) return Status::unsupported;
    const dense::Q8A8View v = view;
    return status_boundary([&] {
        q(queue)->queue.parallel_for(sycl::range<2>(v.rows, v.count), [=](sycl::id<2> i) {
            dense::q8a8_cell(v, static_cast<std::uint32_t>(i[0]), static_cast<std::uint32_t>(i[1]));
        });
        return Status::ok;
    });
}
#else
// Build without SYCL: the interface exists and binds nothing, as src/device/hip_gate_none.cpp does for HIP.
bool sycl_built() noexcept { return false; }
Status open_queue(int, Queue* queue, Capabilities*) {
    if (queue) queue->impl = nullptr;
    return Status::not_built;
}
void close_queue(Queue& queue) noexcept { queue.impl = nullptr; }
Status allocate(Queue, MemoryKind, std::size_t, void** out) {
    if (out) *out = nullptr;
    return Status::not_built;
}
Status release(Queue, void*) { return Status::not_built; }
Status copy(Queue, void*, const void*, std::size_t) { return Status::not_built; }
Status synchronize(Queue) { return Status::not_built; }
Status enqueue_dense_q8a8(Queue, const dense::Q8A8View& view) {
    return ::strix::weight::intel::validate_view(view) ? Status::not_built : Status::unsupported;
}
#endif

} // namespace strix::intel
