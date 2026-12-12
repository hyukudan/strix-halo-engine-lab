#pragma once

#include "core/weight_load_queue.hpp"

#include <cstddef>
#include <limits>
#include <type_traits>

namespace strix::core {

// Bind a group of adjacent tensors to one device allocation and one queue
// ticket. Each fill owns its inputs until it finishes on the read worker.
// View variables live only through bind(). No references to them cross the
// submission boundary. The owner keeps the allocation through publication.
class WeightUploadBatch {
public:
    template<class T, class Fill>
    void append(T*& view, std::size_t count, Fill fill) {
        static_assert(std::is_trivially_copyable_v<T>);
        if (count == 0 || count > (std::numeric_limits<std::size_t>::max() - bytes_) / sizeof(T))
            throw std::invalid_argument("weight batch size");
        if (bytes_ % alignof(T) != 0) throw std::invalid_argument("weight batch alignment");
        const auto offset = bytes_;
        binds_.emplace_back([offset, &view](std::uint8_t* device) { view = reinterpret_cast<T*>(device + offset); });
        fills_.emplace_back([offset, fill = std::move(fill)](std::uint8_t* image) { fill(image + offset); });
        bytes_ += count * sizeof(T);
    }

    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] WeightLoadManifest bind(void* allocation) && {
        if (bytes_ == 0 || !allocation) throw std::invalid_argument("empty weight batch");
        WeightLoadManifest m;
        m.scratch(bytes_);
        m.upload(0, bytes_, allocation);
        m.convert([fills = std::move(fills_)](std::uint8_t* image) {
            for (const auto& fill : fills) fill(image);
        });
        for (const auto& assign : binds_) assign(static_cast<std::uint8_t*>(allocation));
        binds_.clear();
        bytes_ = 0;
        return m;
    }

private:
    std::size_t bytes_ = 0;
    std::vector<std::function<void(std::uint8_t*)>> binds_, fills_;
};

}  // namespace strix::core
