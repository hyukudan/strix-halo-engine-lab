#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace strix::h3::vae {

// A decoder owns both slots. Each enqueue must retain its input until the
// transfer finishes. Cancel also covers a partially submitted enqueue.
struct ImageTilePipeline {
    virtual ~ImageTilePipeline() = default;
    virtual void enqueue(unsigned slot, const std::vector<float>& input, int ny, int nx) = 0;
    virtual std::vector<float> collect(unsigned slot) = 0;
    virtual void cancel() noexcept = 0;
};

// Pull tiles in canonical order from one contiguous range (possibly a rank's
// share). Submit the next tile before waiting for this one, including when
// the range starts at an odd index. The final pull drains the remaining slot.
class ImageTileCursor {
    ImageTilePipeline& pipe_;
    std::size_t next_ = 0;
    bool pending_ = false;
public:
    explicit ImageTileCursor(ImageTilePipeline& pipe) : pipe_(pipe) {}
    ImageTileCursor(const ImageTileCursor&) = delete;
    ImageTileCursor& operator=(const ImageTileCursor&) = delete;
    ~ImageTileCursor() { if (pending_) pipe_.cancel(); }

    template<class Submit>
    std::vector<float> pull(std::size_t index, std::size_t end, Submit submit) {
        if (index >= end || (pending_ && index != next_))
            throw std::logic_error("image VAE: invalid tile sequence");
        const unsigned slot = unsigned(index & 1U);
        const bool queued = pending_;
        pending_ = true;
        if (!queued) submit(index, slot);
        next_ = index + 1;
        if (next_ < end) submit(next_, slot ^ 1U);
        auto pixels = pipe_.collect(slot);
        pending_ = next_ < end;
        return pixels;
    }
};

}  // namespace strix::h3::vae
