#pragma once

#include "backend.hpp"
#include <exception>
#include <sycl/sycl.hpp>

namespace strix::intel::detail {

// For shared Intel kernel bodies only. The public resource handle is opaque.
sycl::queue& native_queue(Queue queue);
// Both entry points use the same capability queries and in-order queue.
// The caller selects an Intel Level Zero device before creating a context.
[[nodiscard]] Capabilities capabilities(const sycl::device& device);
void create_native_queue(Queue& queue, const sycl::device& device);

// A returned wait establishes completion even when the async handler
// reported a device error. A throwing wait gives no such lifetime guarantee.
struct Completion {
    Status status;
    bool completed;
    std::exception_ptr error;
};
[[nodiscard]] Completion wait_queue(Queue queue) noexcept;

} // namespace strix::intel::detail
