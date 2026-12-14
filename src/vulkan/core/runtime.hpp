#pragma once

// Host-side admission, pool and completion policies. No loader or SDK required.
#include "backend.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::vulkan::detail {

using core::gpu_port::RmsNormParameters;
using core::gpu_port::refuse;

static_assert(offsetof(RmsNormParameters, width) == 0 && offsetof(RmsNormParameters, rows) == 4 &&
              offsetof(RmsNormParameters, use_scale) == 8 && offsetof(RmsNormParameters, epsilon) == 12);

struct Limits {
    std::uint32_t rows, bytes;
    void check(const RmsNormParameters& params, std::size_t extent) const {
        if (params.rows > rows || extent > bytes)
            refuse("Vulkan", "RMSNorm exceeds device dispatch or buffer limits");
    }
};

struct Dispatch {
    std::size_t input, scale, output;
    RmsNormParameters params;
    bool dependency;
};

// A single-assignment plan rules out read-before-write, aliasing and
// write-after-read hazards. A global compute barrier covers all earlier writes.
inline std::vector<Dispatch> plan(std::span<const Tensor> tensors, std::span<const RmsStep> steps, Limits limits) {
    if (tensors.empty() || steps.empty()) throw std::invalid_argument("Vulkan: empty batch");
    if (steps.size() > UINT32_MAX / 3U) throw std::overflow_error("Vulkan: descriptor count");
    std::vector<std::size_t> producer(tensors.size());  // one-based, zero for external inputs
    std::vector<bool> used(tensors.size());
    for (const auto& t : tensors) {
        if (!t.elements || (t.access != Access::input && t.access != Access::intermediate && t.access != Access::output))
            throw std::invalid_argument("Vulkan: invalid tensor");
        if (t.elements > limits.bytes / sizeof(float)) refuse("Vulkan", "tensor exceeds storage buffer range");
    }
    const auto source = [&](std::size_t i) {
        if (i >= tensors.size() || (tensors[i].access != Access::input && !producer[i]))
            throw std::invalid_argument("Vulkan: missing batch input or producer");
        used[i] = true;
        return tensors[i].elements;
    };
    std::vector<Dispatch> result;
    result.reserve(steps.size());
    std::size_t visible = 0;
    for (const auto& step : steps) {
        const auto x = step.input, y = step.output;
        if (y >= tensors.size() || tensors[y].access == Access::input || producer[y])
            throw std::invalid_argument("Vulkan: invalid or repeated batch output");
        const auto w = step.scale == RmsStep::no_scale ? x : step.scale;
        const auto scale = step.scale == RmsStep::no_scale ? 0U : source(w);
        const auto params = core::gpu_port::rms_norm_parameters(source(x), scale, tensors[y].elements,
                                                                step.width, step.epsilon);
        limits.check(params, tensors[y].elements * sizeof(float));
        const bool dependency = std::max(producer[x], producer[w]) > visible;
        if (dependency) visible = result.size();
        result.push_back({x, w, y, params, dependency});
        producer[y] = result.size();
    }
    for (std::size_t i = 0; i < tensors.size(); ++i)
        if (tensors[i].access == Access::output ? !producer[i] : !used[i])
            throw std::invalid_argument("Vulkan: unused input, temporary or unwritten output");
    return result;
}

enum class Role { automatic, mapped, local, staging };
struct MemoryType {
    std::uint64_t available;
    bool local, visible, coherent, cached;
};

inline std::optional<std::uint32_t> memory_type(std::span<const MemoryType> types, std::uint32_t mask,
                                               std::uint64_t bytes, Role role) {
    int best = -1;
    std::optional<std::uint32_t> index;
    for (std::uint32_t i = 0; i < types.size() && i < 32U; ++i) {
        const auto& t = types[i];
        if (!(mask & (1U << i)) || t.available < bytes) continue;
        if (role == Role::local && !t.local) continue;
        if ((role == Role::mapped || role == Role::staging) && !t.visible) continue;
        if (!t.local && !t.visible) continue;
        // Prefer visible device-local storage. Transfer buffers favor cached
        // host access and leave local-only memory for the compute bindings.
        const int score = role == Role::staging ? 4 * t.cached + 2 * t.coherent + !t.local :
                          role == Role::local ? !t.visible :
                          8 * t.local + 4 * t.visible + 2 * t.coherent + t.cached;
        if (score > best) {
            index = i;
            best = score;
        }
    }
    return index;
}

// Heap size is an upper bound. Retry only an explicit allocation refusal,
// visiting each compatible type at most once in the same preference order.
template<class Allocate>
std::optional<std::uint32_t> try_memory(std::span<const MemoryType> types, std::uint32_t mask,
                                        std::uint64_t bytes, Role role, Allocate allocate) {
    while (const auto candidate = memory_type(types, mask, bytes, role)) {
        if (allocate(*candidate)) return candidate;
        mask &= ~(1U << *candidate);
    }
    return {};
}

// The pool owns one reference. A lease is unavailable for reuse while a
// logical buffer, resident batch or submitted command holds another. Discard
// an undersized idle allocation before growing to bound the idle population.
template<class Block>
class BufferPool {
    std::vector<std::shared_ptr<Block>> blocks_;
public:
    template<class Create>
    std::shared_ptr<Block> acquire(std::size_t bytes, bool host, Statistics& stats, Create create) {
        if (!bytes) throw std::invalid_argument("Vulkan: empty allocation");
        auto best = blocks_.end(), small = blocks_.end();
        for (auto it = blocks_.begin(); it != blocks_.end(); ++it) {
            if (it->use_count() != 1 || (*it)->host != host) continue;
            const auto capacity = (*it)->capacity;
            if (capacity >= bytes) {
                if (best == blocks_.end() || capacity < (*best)->capacity) best = it;
            } else if (small == blocks_.end() || capacity < (*small)->capacity) {
                small = it;
            }
        }
        if (best != blocks_.end()) {
            ++stats.pool_hits;
            return *best;
        }
        if (small != blocks_.end()) blocks_.erase(small);
        auto block = create(bytes, host);
        blocks_.push_back(block);
        return block;
    }
    void trim() {
        std::erase_if(blocks_, [](const auto& p) { return p.use_count() == 1; });
    }
};

struct Completion {
    int status;
    bool retired;  // signalled or device lost
};

// One synchronous in-flight slot. A failed submit never owns work. After a
// successful submit, only a known completion permits releasing the leases.
// Poison survives a later successful drain, so callers cannot read stale data.
template<class Slot>
class FencedSlot {
    std::unique_ptr<Slot> slot_;
    bool pending_ = false, poisoned_ = false;

    int wait() noexcept {
        const auto result = slot_->wait();
        if (result.retired) {
            pending_ = false;
            slot_->retire();
        }
        return result.status;
    }
public:
    explicit FencedSlot(std::unique_ptr<Slot> slot) : slot_(std::move(slot)) {}
    ~FencedSlot() {
        drain();
        // Destroying in-use descriptors, memory, or the device is unsafe.
        if (pending_) (void)slot_.release();
    }
    void drain() noexcept { if (pending_) (void)wait(); }
    void check() const {
        if (poisoned_ || pending_) throw std::logic_error("Vulkan: command queue poisoned or busy");
    }
    template<class Submit, class Publish>
    void run(Submit submit, Publish publish) {
        check();
        try {
            submit(*slot_);
        } catch (...) {
            poisoned_ = true;
            slot_->retire();
            throw;
        }
        pending_ = true;
        poisoned_ = true;
        const int status = wait();
        if (status != 0 || pending_)
            throw std::runtime_error("Vulkan: wait for command fence failed (VkResult " + std::to_string(status) + ")");
        publish();
        poisoned_ = false;
    }
};

// Bind the logical extent, never the capacity of a recycled allocation.
template<class Block>
struct Binding {
    std::shared_ptr<Block> block;
    std::size_t bytes;
    Access access;
    bool dirty = false;
};

template<class Executor>
class Batch final : public RmsBatch {
    std::shared_ptr<Executor> owner_;
    std::vector<Dispatch> commands_;
    std::vector<Binding<typename Executor::Storage>> bindings_;
    std::vector<bool> initialized_;
    bool complete_ = false;

public:
    Batch(std::shared_ptr<Executor> owner, std::span<const Tensor> tensors, std::span<const RmsStep> steps)
        : owner_(std::move(owner)), commands_(plan(tensors, steps, owner_->limits())), initialized_(tensors.size()) {
        bindings_.reserve(tensors.size());
        for (const auto& t : tensors) {
            const auto bytes = t.elements * sizeof(float);
            bindings_.push_back({owner_->acquire(bytes, t.access != Access::intermediate), bytes, t.access});
        }
    }
    void write(std::size_t index, std::span<const float> data) override {
        owner_->check();
        auto& b = bindings_.at(index);
        if (b.access != Access::input || data.size() != b.bytes / sizeof(float))
            throw std::invalid_argument("Vulkan: invalid batch write");
        complete_ = false;
        std::memcpy(b.block->mapped(), data.data(), b.bytes);
        owner_->stats().host_writes += b.bytes;
        b.dirty = true;
        initialized_[index] = true;
    }
    void execute() override {
        owner_->check();
        complete_ = false;
        for (std::size_t i = 0; i < bindings_.size(); ++i)
            if (bindings_[i].access == Access::input && !initialized_[i])
                throw std::logic_error("Vulkan: uninitialized batch input");
        owner_->execute(bindings_, commands_);
        for (auto& b : bindings_) b.dirty = false;
        complete_ = true;
    }
    void read(std::size_t index, std::span<float> data) const override {
        owner_->check();
        const auto& b = bindings_.at(index);
        if (b.access != Access::output || data.size() != b.bytes / sizeof(float))
            throw std::invalid_argument("Vulkan: invalid batch read");
        if (!complete_) throw std::logic_error("Vulkan: no completed batch result");
        std::memcpy(data.data(), b.block->mapped(), b.bytes);
        owner_->stats().host_reads += b.bytes;
    }
};

} // namespace strix::vulkan::detail
