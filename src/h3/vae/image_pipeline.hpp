#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace strix::h3::vae {

// A decoder owns `depth()` ring slots. Each enqueue must retain its input until
// the transfer finishes. Cancel also covers a partially submitted enqueue.
struct ImageTilePipeline {
    virtual ~ImageTilePipeline() = default;
    virtual unsigned depth() const noexcept { return 2; }
    virtual void enqueue(unsigned slot, const std::vector<float>& input, int ny, int nx) = 0;
    virtual std::vector<float> collect(unsigned slot) = 0;
    virtual void cancel() noexcept = 0;
};

// Pull tiles in canonical order from one contiguous range (possibly a rank's
// share). Keep up to `pipe.depth()` tiles submitted ahead before waiting for
// the oldest tile, including when the range starts at an odd index. The final
// pulls drain the remaining slots.
class ImageTileCursor {
    ImageTilePipeline& pipe_;
    unsigned depth_ = 2;
    std::size_t first_ = 0;
    std::size_t next_ = 0;
    std::size_t in_flight_ = 0;
public:
    explicit ImageTileCursor(ImageTilePipeline& pipe) : pipe_(pipe), depth_(pipe.depth() ? pipe.depth() : 1U) {}
    ImageTileCursor(const ImageTileCursor&) = delete;
    ImageTileCursor& operator=(const ImageTileCursor&) = delete;
    ~ImageTileCursor() { if (in_flight_) pipe_.cancel(); }

    template<class Submit>
    std::vector<float> pull(std::size_t index, std::size_t end, Submit submit) {
        if (index >= end || (in_flight_ && index != first_))
            throw std::logic_error("image VAE: invalid tile sequence");
        if (!in_flight_) {
            first_ = index;
            next_ = index;
        }
        while (in_flight_ < depth_ && next_ < end) {
            const std::size_t sub = next_;
            const unsigned slot = unsigned(sub % depth_);
            ++next_;
            ++in_flight_;
            submit(sub, slot);
        }
        auto pixels = pipe_.collect(unsigned(index % depth_));
        --in_flight_;
        ++first_;
        return pixels;
    }
};

}  // namespace strix::h3::vae
