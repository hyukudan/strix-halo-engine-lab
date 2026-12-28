#pragma once

#include "strix/session/kv_virtual_pool.hpp"

#include <algorithm>
#include <stdexcept>

namespace strix::attn {

// Run again after servicing misses. Only the I/O list is sorted. Re-indexing
// by the original winners preserves duplicates and every reduction position.
struct KvResidentView {
    std::span<const std::uint32_t> misses, slots;

    static KvResidentView gather(std::span<const std::uint32_t> selected,
                                 std::span<const session::KvDirEntry> entries,
                                 std::span<std::uint32_t> miss_ids,
                                 std::span<std::uint32_t> physical,
                                 session::BailoutMailbox& mailbox, std::uint32_t layer) {
        if (selected.size() > miss_ids.size() || selected.size() > physical.size() ||
            selected.size() > UINT32_MAX)
            throw std::length_error("KV selection exceeds union reservation");
        std::size_t count = 0;
        for (std::size_t i = 0; i < selected.size(); ++i) {
            const auto id = selected[i];
            if (id >= entries.size() || entries[id].state == session::KvState::PROVISIONAL)
                throw std::out_of_range("unsealed KV winner");
            const auto& e = entries[id];
            if (e.state == session::KvState::COLD || e.state == session::KvState::LOADING) {
                miss_ids[count++] = id;
                physical[i] = session::kv_no_slot;
            } else {
                physical[i] = e.slot;
            }
        }
        auto ids = miss_ids.first(count);
        std::ranges::sort(ids);
        const auto unique = std::ranges::unique(ids).begin() - ids.begin();
        mailbox = {static_cast<std::uint32_t>(unique), layer, {}};
        return {ids.first(mailbox.miss_count), physical.first(selected.size())};
    }
};

} // namespace strix::attn
