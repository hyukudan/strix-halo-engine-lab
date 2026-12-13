#include "runtime.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

namespace strix::metal::detail {
namespace {

using core::gpu_port::refuse;

std::size_t buffer_limit(const DeviceInfo& device, std::size_t requested) {
    if (!device.max_buffer_bytes) refuse("Metal", "missing buffer length limit");
    if (!requested) requested = device.recommended_working_set;
    if (!requested) refuse("Metal", "missing working set and explicit buffer budget");
    return device.recommended_working_set ? std::min(requested, device.recommended_working_set) : requested;
}

bool aligned(const Storage& storage, std::size_t alignment) {
    return storage.data && reinterpret_cast<std::uintptr_t>(storage.data) % alignment == 0;
}

bool overlaps(const View& a, const View& b) {
    if (a.storage->identity != b.storage->identity) return false;
    return a.offset <= b.offset ? b.offset - a.offset < a.bytes : a.offset - b.offset < b.bytes;
}

} // namespace

std::size_t select_device(std::span<const DeviceInfo> devices, const Options& options) {
    std::optional<std::size_t> match;
    if (options.registry_id == 0) refuse("Metal", "invalid registry ID");
    for (std::size_t i = 0; i < devices.size(); ++i) {
        const auto& d = devices[i];
        if (options.registry_id && d.registry_id != *options.registry_id) continue;
        if (!d.max_threads || !d.max_buffer_bytes) continue;
        if (options.require_apple_gpu && (!d.unified_memory || d.apple_family < 7)) continue;
        if (match) refuse("Metal", "ambiguous registry ID");
        match = i;
        if (!options.registry_id) break;
    }
    if (!match) refuse("Metal", devices.empty() ? "no device found" : "no eligible compute device found");
    return *match;
}

// Check native identities even when two distinct session handles refer to
// the same backing. Comparing just output against input misses input/scale.
void validate_bindings(const Dispatch& dispatch) {
    // The shaders use uint coordinates. Padded lanes also need representable
    // positions before their bounds guard can run.
    constexpr auto max = std::numeric_limits<std::uint32_t>::max();
    if (!dispatch.groups_x || dispatch.groups_x > max || !dispatch.groups_y || dispatch.groups_y > max ||
        !dispatch.threads || dispatch.threads > max)
        throw std::invalid_argument("invalid Metal grid dimensions");
    if ((dispatch.kernel == Kernel::rms || dispatch.kernel == Kernel::gather || dispatch.kernel == Kernel::rope) &&
        dispatch.groups_x > max / dispatch.threads)
        throw std::overflow_error("Metal grid position overflow");
    for (std::size_t i = 0; i < dispatch.buffers.size(); ++i) {
        const auto& region = dispatch.buffers[i];
        if (i == 0 && dispatch.kernel == Kernel::gather) continue;
        const auto& allocation = region.storage;
        if (!allocation || !allocation->identity || !aligned(*allocation, alignof(float)) ||
            region.offset % alignof(float) || !region.bytes || region.offset > allocation->bytes ||
            region.bytes > allocation->bytes - region.offset)
            throw std::invalid_argument("invalid Metal buffer range or alignment");
        for (std::size_t j = 0; j < i; ++j) {
            const auto& other = dispatch.buffers[j];
            if (other.storage && overlaps(region, other))
                throw std::invalid_argument("overlapping Metal buffer arguments");
        }
    }
}

Runtime::Runtime(std::unique_ptr<Driver> driver, const Options& options)
    : driver_(std::move(driver)), options_(options), budget_(buffer_limit(driver_->info, options.buffer_budget)) {
    initialize_queue();
}

session::MemoryBudget Runtime::memory_budget() const {
    auto available = budget_ - *reserved_;
    if (const auto ceiling = driver_->info.recommended_working_set) {
        // currentAllocatedSize includes our own buffers and other Metal
        // resources. Apply both ceilings without charging the leases twice.
        const auto live = driver_->allocated_bytes();
        available = std::min(available, ceiling - std::min(live, ceiling));
    }
    return {budget_, *reserved_, available, 0, 0, false};
}

std::shared_ptr<Storage> Runtime::allocate_storage(std::size_t bytes) {
    if (!bytes || bytes > driver_->info.max_buffer_bytes) refuse("Metal", "device buffer length exceeded");
    auto available = memory_budget().available;
    if (bytes > available) {
        for (auto& slot : pool_)
            if (slot.use_count() == 1) slot.reset();
        if (unit_scale_.use_count() == 1) unit_scale_.reset();
        available = memory_budget().available;
        if (bytes > available) throw std::length_error("Metal buffer budget exhausted");
    }
    auto storage = driver_->allocate(bytes);
    if (!storage || !storage->identity || !storage->data || storage->bytes < bytes || storage->account)
        throw std::runtime_error("Metal: invalid shared allocation");
    if (storage->bytes > available) throw std::length_error("Metal allocation exceeds budget");
    storage->account = reserved_;
    *reserved_ += storage->bytes;
    return storage;
}

std::shared_ptr<session::detail::BufferState> Runtime::allocate_buffer(std::size_t bytes, std::size_t alignment) {
    auto buffer = std::make_shared<Buffer>();
    // Match the exact size. A small long-lived lease of a larger idle slot
    // must not pin excess bytes and make a later allocation fail its budget.
    // A live lease, including one in a dispatch, has another strong reference.
    std::shared_ptr<Storage>* replace = nullptr;
    if (options_.reuse_staging) {
        for (auto& slot : pool_) {
            if (slot.use_count() > 1) continue;
            if (slot && slot->bytes == bytes && aligned(*slot, alignment)) {
                buffer->storage = slot;
                break;
            }
            if (!replace || !slot || (*replace && slot->bytes > (*replace)->bytes)) replace = &slot;
        }
    }
    if (!buffer->storage) {
        if (replace) replace->reset();
        buffer->storage = allocate_storage(bytes);
        if (!aligned(*buffer->storage, alignment)) refuse("Metal", "mapped buffer alignment unavailable");
        if (replace) *replace = buffer->storage;
    }
    buffer->mapped = buffer->storage->data;
    return buffer;
}

View Runtime::view(const BoundBuffer& bound) {
    return {static_cast<const Buffer&>(*bound.state).storage, bound.offset, bound.bytes};
}

void Runtime::check_rms_norm(const RmsNormParameters& params, std::size_t bytes) const {
    if (bytes > driver_->info.max_buffer_bytes) refuse("Metal", "RMSNorm exceeds device buffer limits");
    const auto scale = params.use_scale ? params.width * sizeof(float) : sizeof(float);
    if (scale > budget_ || bytes > (budget_ - scale) / 2)
        throw std::length_error("Metal RMSNorm exceeds buffer budget");
}

void Runtime::launch_rms_norm(const RmsNormParameters& params, const BoundBuffer& input,
                              const BoundBuffer& scale, const BoundBuffer& output) {
    const auto command = rms(params, options_.reference_rms, view(input), view(scale), view(output));
    validate_bindings(command);
    driver_->submit({&command, 1});
}

Dispatch Runtime::rms(const RmsNormParameters& params, RmsMode mode, View input, View scale, View output) {
    if (!params.use_scale) {
        // The common port uses the input slice as a sentinel. Never pass that
        // alias to a second device argument, even when the branch is dead.
        if (!unit_scale_) {
            unit_scale_ = allocate_storage(sizeof(float));
            constexpr float one = 1.0F;
            std::memcpy(unit_scale_->data, &one, sizeof(one));
        }
        scale = {unit_scale_, 0, sizeof(float)};
    }
    Kernel kernel;
    switch (mode) {
    case RmsMode::scalar:
    case RmsMode::packed_rows: kernel = Kernel::rms; break;
    case RmsMode::ordered_columns: kernel = Kernel::columns; break;
    case RmsMode::wave32: kernel = Kernel::wave32; break;
    default: refuse("Metal", "unknown RMSNorm mode");
    }
    Dispatch op{kernel, {std::move(input), std::move(scale), std::move(output)}, params};
    const auto limits = driver_->limits(kernel);
    const auto width = core::gpu_port::subgroup_width(limits.simd_width);
    if (!limits.max_threads) refuse("Metal", "RMSNorm pipeline unavailable");
    op.groups_x = params.rows;
    if (mode == RmsMode::wave32) {
        // 32 is part of the arithmetic, independent of the hardware SIMD width.
        if (limits.max_threads < 32) refuse("Metal", "32-lane RMSNorm unavailable");
        op.threads = 32;
    } else if (mode != RmsMode::scalar && width && *width <= limits.max_threads) {
        op.threads = *width;
        if (mode == RmsMode::packed_rows) op.groups_x = 1 + (params.rows - 1) / op.threads;
    } else if (mode == RmsMode::ordered_columns) {
        // The control does not rely on a live broadcast source.
        op.kernel = Kernel::rms;
        if (!driver_->limits(op.kernel).max_threads) refuse("Metal", "scalar RMSNorm unavailable");
    }
    return op;
}

void Runtime::execute_plan(session::ExecutionPlan& plan) {
    auto* batch = dynamic_cast<Batch*>(&plan);
    if (!batch) refuse("Metal", "family execution plan unavailable");
    auto& queue = checked(batch->queue);
    if (batch->commands.empty()) throw std::invalid_argument("empty Metal batch");
    // Keep descriptor capacity on the serialized backend, but release all
    // resource leases on both completion and validation/driver exceptions.
    struct Release {
        std::vector<Dispatch>& ops;
        ~Release() { ops.clear(); }
    } release{dispatches_};
    dispatches_.reserve(batch->commands.size());
    for (const auto& command : batch->commands) {
        auto op = std::visit([this](const auto& item) { return bind(item); }, command);
        validate_bindings(op);
        dispatches_.push_back(std::move(op));
    }
    // All views and pipelines are admitted before the first command. Keep
    // leases through completion, and poison only on an execution failure.
    run(queue, [&] { driver_->submit(dispatches_); });
}

} // namespace strix::metal::detail
