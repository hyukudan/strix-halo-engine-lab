#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace strix::exec {

// One fixed allocation per timestep key. A full cache leaves the caller on scratch.
template<class Buffer, std::size_t Planes, std::size_t Limit>
class ModulationCache {
    static_assert(Planes > 0 && Limit > 0);
    static_assert(sizeof(float) == sizeof(std::uint32_t));

public:
    struct Entry {
        Buffer arena;
        std::vector<std::uint32_t> bits;
        std::uint32_t nt;
        std::size_t blocks;
        std::size_t rows;
        std::size_t width;
        bool ready = false;

        std::uint16_t* plane(std::size_t block, std::size_t index) const {
            return arena.template as<std::uint16_t>() + (block * Planes + index) * rows * width;
        }
    };

    Entry* acquire(std::uint32_t nt, const std::vector<float>& times,
                   std::size_t blocks, std::size_t rows, std::size_t width) {
        for (auto& entry : entries_) {
            if (entry.nt == nt && entry.blocks == blocks && entry.rows == rows &&
                entry.width == width && entry.bits.size() == times.size() &&
                (times.empty() || std::memcmp(entry.bits.data(), times.data(),
                                              times.size() * sizeof(float)) == 0))
                return &entry;
        }
        if (entries_.size() == Limit) return nullptr;

        std::size_t bytes = sizeof(std::uint16_t);
        for (auto dim : {blocks, Planes, rows, width}) {
            if (!dim || dim > (std::numeric_limits<std::size_t>::max)() / bytes) return nullptr;
            bytes *= dim;
        }
        if (entries_.empty()) entries_.reserve(Limit);
        Entry entry{{}, {}, nt, blocks, rows, width};
        entry.bits.resize(times.size());
        if (!times.empty()) std::memcpy(entry.bits.data(), times.data(), times.size() * sizeof(float));
        entry.arena.alloc(bytes);
        entries_.push_back(std::move(entry));
        return &entries_.back();
    }

    std::uint64_t capacity_bytes() const {
        std::uint64_t total = 0;
        for (const auto& entry : entries_) total += entry.arena.bytes;
        return total;
    }

    void clear() { entries_.clear(); }

private:
    std::vector<Entry> entries_;
};

} // namespace strix::exec
