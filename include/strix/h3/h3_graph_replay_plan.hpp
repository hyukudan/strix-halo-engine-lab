#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <list>
#include <utility>
#include <optional>
#include <string>
#include <vector>

namespace strix::h3::graph {

enum class Backend { unknown, cuda, hip };
enum class Mode { unknown, image, video };

// Structural equality is authoritative. Never compare raw object bytes or a hash alone.
// Supply resolved identities, including LoRA order/scales and quant decoder version.
// "none" is an explicit identity. Empty required identities disable capture.
struct Key {
    Backend backend{};
    Mode mode{};
    std::uint32_t width{}, height{}, frames{}, steps{};
    std::uint32_t latent_frames{}, audio_rows{}, text_rows{};
    std::string model, lora, quant;
    // Ordered keyframes and references (kind, latent dimensions, positions).
    std::string conditioning;
    // Include sampler, block range, guidance, modulation segments, kernel choices
    // and exact bits of any baked scalars. Mutable inputs use stable buffers.
    std::string forward_plan;

    bool operator==(const Key&) const = default;

    bool complete() const {
        return (backend == Backend::cuda || backend == Backend::hip) &&
               (mode == Mode::video || (mode == Mode::image && frames == 1 &&
                 latent_frames == 1 && audio_rows == 0 && width % 32 == 0 && height % 32 == 0)) &&
               width && height && frames && steps && latent_frames &&
               !model.empty() && !lora.empty() && !quant.empty() &&
               !conditioning.empty() && !forward_plan.empty();
    }
};

// One slot per captured pointer in fixed ABI order, including weights and scratch.
// Change generation on allocation reuse, even when the allocator returns the same address.
struct Buffer {
    std::uintptr_t address{};
    std::size_t bytes{};
    std::uint64_t generation{};
    bool operator==(const Buffer&) const = default;
};

struct Request {
    Key key;
    std::vector<Buffer> buffers;
    // Set only after validating the complete shape and fixed control flow.
    bool static_shape = false;

    bool eligible() const {
        return static_shape && key.complete() && !buffers.empty() &&
               std::all_of(buffers.begin(), buffers.end(), [](const Buffer& b) {
                   return b.address && b.bytes && b.generation;
               });
    }
};

enum class Action { eager, capture, replay };

// Host metadata only. One serialized owner per device/context. Keep allocations
// live through completion and retire displaced executables after outstanding work.
// The caller owns native graphs and must invalidate metadata when dropping them.
class ReplayPlan {
    std::size_t limit_;
    std::list<Request> entries_;  // most recently used first

    auto find(const Key& key) {
        return std::find_if(entries_.begin(), entries_.end(),
                            [&](const Request& r) { return r.key == key; });
    }

public:
    explicit ReplayPlan(std::size_t limit) : limit_(limit) {}

    Action lookup(const Request& r) {
        if (!limit_ || !r.eligible()) return Action::eager;
        auto it = find(r.key);
        if (it == entries_.end() || it->buffers != r.buffers) return Action::capture;
        entries_.splice(entries_.begin(), entries_, it);
        return Action::replay;
    }

    // Call only after successful capture. Failed captures leave the old entry
    // intact. Return the displaced key (including same-key replacement).
    std::optional<Key> captured(const Request& r) {
        if (!limit_ || !r.eligible()) return std::nullopt;
        auto old = find(r.key);
        entries_.push_front(r);
        if (old == entries_.end()) {
            if (entries_.size() <= limit_) return std::nullopt;
            old = std::prev(entries_.end());
        }
        Key retired = std::move(old->key);
        entries_.erase(old);
        return retired;
    }

    void clear() { entries_.clear(); }
    std::size_t size() const { return entries_.size(); }
};

}  // namespace strix::h3::graph
