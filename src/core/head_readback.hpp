#pragma once

#include "core/resident_greedy.hpp"
#include "strix/core/head_readback.hpp"

#include <optional>

namespace strix::core {

// The score matrix and the greedy reducer stay resident across steps.
// The caller supplies the host ranges for this particular step only.
class HeadReadback {
public:
    HeadReadback(unsigned capacity, unsigned width, bool compact) : width_(width) {
        if (compact) greedy_.emplace(capacity, width);
    }
    [[nodiscard]] bool compact() const noexcept { return greedy_.has_value(); }

    void read(const float* logits, std::span<std::uint32_t> ids, device::native::Stream stream,
              std::span<const ScoreReadback> copies = {}) {
        Reader reader{greedy_ ? &*greedy_ : nullptr, {logits, ids.size() * width_}, width_, stream};
        read_head_rows(reader, width_, ids, copies, compact() ? nullptr : &host_logits_);
    }

private:
    struct Reader {
        ResidentGreedy* greedy;
        std::span<const float> logits;
        unsigned width;
        device::native::Stream stream;

        void reduce() const { greedy->enqueue(logits, stream); }
        void copy(std::size_t first, std::span<float> out) const {
            device::native::copy(out.data(), logits.data() + first * width, out.size_bytes(),
                                 device::native::device_to_host, stream);
        }
        void wait() const { device::native::synchronize(stream); }
        [[nodiscard]] std::uint32_t token(std::size_t row) const { return greedy->token(row); }
    };

    std::optional<ResidentGreedy> greedy_;
    std::vector<float> host_logits_;
    unsigned width_;
};

}  // namespace strix::core
