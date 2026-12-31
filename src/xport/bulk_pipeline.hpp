#pragma once

#include "strix/dist/transport.hpp"

namespace strix::xport {

// BulkChannel sends contiguous slot slices in order. Only those slices can
// outlive exchange(). Hello, rendezvous and separate CRC records cannot.
class BulkPipeline {
public:
    BulkPipeline(dist::Transport& transport, dist::link::PipelinedExchange* pipeline,
                 std::span<const std::byte> payload)
        : transport_(transport), pipeline_(pipeline), remaining_(payload) {}
    BulkPipeline(const BulkPipeline&) = delete;
    BulkPipeline& operator=(const BulkPipeline&) = delete;
    ~BulkPipeline() { cancel(); }

    void exchange(std::span<const std::byte> out, std::span<std::byte> in) {
        if (!pipeline_ || remaining_.empty() || out.data() != remaining_.data()) {
            transport_.exchange(out, in);
            return;
        }
        // The joined form appends its identity to the last slice.
        const bool last = out.size() >= remaining_.size();
        pending_ = true;
        pipeline_->exchange_pipelined(out, in, last, nullptr);
        if (last) {
            // Before the final slab or RX flag can unblock slot reuse.
            pipeline_->settle_pipelined();
            pending_ = false;
            remaining_ = {};
        } else {
            remaining_ = remaining_.subspan(out.size());
        }
    }

    void cancel() noexcept {
        if (!pending_) return;
        try { transport_.abort("bulk pipeline interrupted"); } catch (...) {}
        pipeline_->release_pipelined();
        pending_ = false;
    }

private:
    dist::Transport& transport_;
    dist::link::PipelinedExchange* pipeline_;
    std::span<const std::byte> remaining_;
    bool pending_ = false;
};

} // namespace strix::xport
