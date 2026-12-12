#pragma once

#include "backend.hpp"
#include <sycl/sycl.hpp>

namespace strix::intel::detail {

// For shared Intel kernel bodies only. The public resource handle is opaque.
sycl::queue& native_queue(Queue queue);

// A returned wait establishes completion even when the async handler
// reported a device error. A throwing wait gives no such lifetime guarantee.
struct Completion {
    Status status;
    bool completed;
};
[[nodiscard]] Completion wait_queue(Queue queue) noexcept;

} // namespace strix::intel::detail
