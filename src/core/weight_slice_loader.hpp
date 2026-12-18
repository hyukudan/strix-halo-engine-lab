#pragma once

#include "strix/weight/resident_slices.hpp"
#include "weight_load_queue.hpp"
#include "weight/resident_source.hpp"

#include <list>
#include <memory>
#include <span>

namespace strix::core {

// Feed an indexed shard into the common staged loader using the same source
// handle that admitted its header. This retains stale-source checks in the
// reader and works for both file-backed and mapped weights.
class WeightSliceLoader {
public:
    explicit WeightSliceLoader(WeightUploader& uploader, WeightLoadOptions options,
                               bool positioned = startup_upload_pipeline_enabled())
        : positioned_(positioned), queue_(uploader, options), tickets_(queue_) {}

    void load(const weight::Slice& slice, std::span<std::uint8_t> destination) {
        if (!slice.source || destination.size() != slice.range.bytes ||
            slice.range.offset > slice.source->size() ||
            slice.range.bytes > slice.source->size() - slice.range.offset) {
            throw std::invalid_argument("weight load: inconsistent slice and destination");
        }
        if (destination.empty()) return;
        auto reader = std::ranges::find_if(sources_, [&](const auto& source) { return source.get() == slice.source.get(); });
        if (reader == sources_.end()) reader = sources_.emplace(sources_.end(), slice.source, positioned_);
        tickets_.load(*reader, slice.range.offset, slice.range.bytes, destination.data());
    }

    void ready() {
        tickets_.flush();
        queue_.publish();
    }

    // A resident plan can also be submitted range by range by placement code.
    void load_resident(const weight::ResidentSlicePlan& plan, std::span<std::uint8_t> storage) {
        plan.require_storage(storage);
        for (const auto& range : plan.ranges())
            load(range.source, storage.subspan(range.destination_offset, range.bytes));
        ready();
    }

    [[nodiscard]] WeightLoadStats stats() const { return queue_.stats(); }

private:
    class Reader final : public WeightSource {
    public:
        Reader(std::shared_ptr<const weight::Source> source, bool positioned)
            : source_(std::move(source)),
              positioned_(positioned),
              alignment_(positioned ? weight::resident_source_alignment(*source_) : 1U) {}
        [[nodiscard]] const weight::Source* get() const { return source_.get(); }
        [[nodiscard]] std::uint64_t alignment() const override { return alignment_; }
        std::uint64_t read(std::uint64_t offset, std::uint64_t bytes, std::uint8_t* destination) const override {
            const std::uint64_t total = source_->size();
            if (offset >= total || bytes == 0U) return 0U;
            const std::uint64_t take = std::min<std::uint64_t>(bytes, total - offset);
            const weight::ByteRange range{offset, take};
            const std::span<std::byte> out{reinterpret_cast<std::byte*>(destination), static_cast<std::size_t>(take)};
            const auto status = positioned_ ? weight::read_for_resident_load(*source_, range, out) : source_->read(range, out);
            if (!status) throw std::runtime_error("weight load: " + status.detail);
            return take;
        }
    private:
        std::shared_ptr<const weight::Source> source_;
        bool positioned_;
        std::uint64_t alignment_ = 1U;
    };

    bool positioned_;
    std::list<Reader> sources_;  // Readers outlive worker drain on success or failure.
    WeightLoadQueue queue_;
    WeightRangeTickets tickets_;
};

}  // namespace strix::core
