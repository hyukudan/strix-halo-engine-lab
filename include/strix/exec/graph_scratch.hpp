#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace strix::exec {

// Device scratch whose address is baked into recorded graphs. One execution owner holds it (never a
// process global); it is sized to the admitted maximum before any graph is recorded. If a larger size is
// ever needed the order is fixed:
//   1. refuse while a graph is being recorded (the new address could not be bound by the open recording);
//   2. allocate the replacement (a failed allocation leaves the old buffer, generation and graphs untouched);
//   3. quiesce (the caller drains in-flight replays of the old address);
//   4. bump the generation and invalidate every graph that references it, enclosing graphs included, by
//      calling `invalidate(generation)`; graph keys that carry generation() can never match the old value again;
//   5. only then release the old buffer.
// The allocator is injected (device malloc / free in production, a recorder in host tests):
//   void* allocate(std::size_t bytes);  void release(void* data);
template <class Allocator>
class GraphScratch {
public:
    explicit GraphScratch(Allocator allocator = {}) : allocator_(std::move(allocator)) {}
    GraphScratch(const GraphScratch&) = delete;
    GraphScratch& operator=(const GraphScratch&) = delete;
    // The owner clears every dependent graph before this runs (members declared after the scratch destroy first).
    ~GraphScratch() { release_current(); }

    [[nodiscard]] void* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::uint64_t generation() const noexcept { return generation_; }
    void recording(bool active) noexcept { recording_ = active; }

    // Returns true when the buffer was replaced.
    template <class Quiesce, class Invalidate>
    bool reserve(std::size_t bytes, Quiesce&& quiesce, Invalidate&& invalidate) {
        if (bytes <= capacity_) return false;
        if (recording_) throw std::runtime_error("graph scratch cannot grow while a graph is recording");
        void* fresh = allocator_.allocate(bytes);
        void* stale = data_;
        bool bumped = false;
        try {
            quiesce();
            ++generation_;
            bumped = true;
            invalidate(generation_);
        } catch (...) {
            try { allocator_.release(fresh); } catch (...) {}
            // Nothing was published: keys keep their meaning. Only a bump that happened is undone (a throwing quiesce
            // never bumped, and undoing it anyway would move the generation backwards onto a retired key).
            if (bumped) --generation_;
            throw;
        }
        data_ = fresh;
        capacity_ = bytes;
        if (stale) allocator_.release(stale);
        return true;
    }

    // First allocation before any graph exists: no quiesce or invalidation is needed.
    bool reserve(std::size_t bytes) {
        return reserve(bytes, [] {}, [](std::uint64_t) {});
    }

private:
    void release_current() noexcept {
        if (data_) {
            try { allocator_.release(data_); } catch (...) {}
        }
        data_ = nullptr;
        capacity_ = 0U;
    }

    Allocator allocator_;
    void* data_ = nullptr;
    std::size_t capacity_ = 0U;
    std::uint64_t generation_ = 0U;
    bool recording_ = false;
};

}  // namespace strix::exec
