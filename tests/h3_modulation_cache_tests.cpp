#include "strix/exec/modulation_cache.hpp"

#include <bit>
#include <cassert>
#include <memory>

namespace {
struct CpuBuffer {
    inline static unsigned allocations = 0;
    std::unique_ptr<std::uint16_t[]> data;
    std::size_t bytes = 0;

    void alloc(std::size_t n) {
        ++allocations;
        bytes = n + 16; // Capacity can exceed the requested payload.
        data = std::make_unique<std::uint16_t[]>(bytes / 2);
    }

    template<class T>
    T* as() const { return data.get(); }
};
}

int main() {
    strix::exec::ModulationCache<CpuBuffer, 6, 16> cache;
    auto get = [&](float t) { return cache.acquire(2, {1.f, t}, 50, 6, 8); };
    auto* first = get(0.f);
    assert(first && !first->ready && get(0.f) == first);
    auto* base = first->plane(0, 0);
    for (std::size_t i = 0; i < 300; ++i) {
        auto* plane = first->plane(i / 6, i % 6);
        assert(plane == base + i * 48);
        plane[47] = static_cast<std::uint16_t>(i);
    }
    first->ready = true;
    assert(get(-0.f) != first);
    const float nan = std::bit_cast<float>(0x7fc00001U);
    auto* nan_entry = get(nan);
    assert(get(nan) == nan_entry && get(std::bit_cast<float>(0x7fc00002U)) != nan_entry);
    assert(cache.acquire(1, {1.f, 0.f}, 50, 6, 8) != first);
    assert(cache.acquire(2, {1.f, 0.f}, 50, 3, 8) != first);
    assert(CpuBuffer::allocations == 6);
    for (unsigned i = 1; i <= 10; ++i) {
        auto* entry = get(static_cast<float>(i));
        assert(entry && !entry->ready && CpuBuffer::allocations == 6 + i);
        entry->ready = true;
    }
    assert(cache.capacity_bytes() == 16 * (300 * 48 * 2 + 16) - 300 * 24 * 2);
    assert(!get(11.f));
    for (unsigned i = 0; i <= 10; ++i) assert(get(static_cast<float>(i))->ready);
    assert(CpuBuffer::allocations == 16 && get(0.f) == first);
    assert(first->plane(49, 5) == base + 299 * 48 && first->plane(49, 5)[47] == 299);
    cache.clear();
    assert(cache.capacity_bytes() == 0);
    assert(!get(0.f)->ready && CpuBuffer::allocations == 17);
}
