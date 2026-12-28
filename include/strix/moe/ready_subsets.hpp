#pragma once

#include <tierstream/subset_lease.hpp>
#include <array>
#include <chrono>
#include <future>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace strix::moe {

// Preserve the checkpoint layout in staging. All offsets are relative to one unit.
struct SubsetSpan { std::uint64_t offset, bytes; };
struct SubsetSource {
    std::shared_ptr<ts_mfile> file;
    std::uint64_t offset, stride;

    static SubsetSource open(const char* path, std::uint64_t base, std::uint64_t step,
                             std::uint64_t bytes, unsigned count, const char* dirs = nullptr,
                             unsigned readers = 0) {
        ts_mfile* f = nullptr;
        ts_mfile_options options{};
        ts_mfile_options_defaults(&options);
        if (readers) options.drive_readers = readers;
        if (ts_mfile_open(path, dirs, &options, &f) != TS_OK) throw std::runtime_error(ts_last_error());
        SubsetSource source{{f, ts_mfile_close}, base, step};
        const auto size = ts_mfile_size(f);
        if (!count || !bytes || step < bytes || base > size || size-base < bytes ||
            count-1 > (size-base-bytes)/step) throw std::invalid_argument("invalid subset extent");
        return source;
    }
};

// One generation per physical buffer, including across layers. Producers publish
// host bytes only. The submitting thread owns device events and launches.
class ReadySubsets {
    using Stage = ts::SubsetStage;
    struct Lane {
        ts::SubsetSlot slot;
        std::uint64_t generation{};
        unsigned group{};
        ts::SubsetLease gu{}, full{};
        std::future<void> reader;
        explicit Lane(unsigned i) : slot(i) {}
    };
    std::array<Lane, 2> lanes{Lane(0), Lane(1)};
public:
    // Jobs are union indices, never completion ranks. submit() must retain
    // original contribution indices and record a consumer fence after Down.
    template<class Read, class Submit, class Complete, class Hits>
    void run(const std::vector<unsigned>& jobs, std::uint64_t bytes, std::uint64_t gu_bytes,
             Read read, Submit submit, Complete complete, Hits hits) {
        std::size_t next = 0, pending = jobs.size();
        bool started = false;
        try {
            do {
                bool progress = false;
                for (auto& lane : lanes) {
                    if (!lane.generation && next < jobs.size()) {
                        lane.group = jobs[next++];
                        lane.gu = lane.full = {};
                        lane.generation = lane.slot.begin(bytes, gu_bytes);
                        if (!lane.generation) throw std::logic_error("busy subset slot");
                        lane.reader = std::async(std::launch::async, [&lane, &read, gu_bytes, this] {
                            const unsigned i = unsigned(&lane - lanes.data());
                            for (auto stage : {Stage::GU_READY, Stage::FULL_READY}) {
                                if (!gu_bytes && stage == Stage::GU_READY) continue;
                                if (!lane.slot.load(lane.generation, stage, [&](std::uint64_t expected) {
                                    return read(i, lane.group, stage, expected);
                                })) throw std::runtime_error("short subset read");
                            }
                        });
                    }
                }
                if (!started) { hits(); started = true; }
                for (auto& lane : lanes) {
                    const auto gen = lane.generation;
                    if (!gen) continue;
                    if (lane.reader.valid() && lane.reader.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
                        lane.reader.get();
                    if (!lane.gu.generation && lane.slot.acquire(gen, Stage::GU_READY, lane.gu)) {
                        submit(lane.group, lane.gu);
                        progress = true;
                    }
                    if (lane.gu.generation && !lane.full.generation && lane.slot.acquire(gen, Stage::FULL_READY, lane.full)) {
                        submit(lane.group, lane.full);
                        progress = true;
                    }
                    if (lane.full.generation && complete(lane.full.slot)) {
                        if (lane.reader.valid()) lane.reader.get();
                        if (!lane.slot.release(lane.gu) || !lane.slot.release(lane.full) || !lane.slot.retire(gen))
                            throw std::logic_error("stale subset generation");
                        lane.generation = 0;
                        --pending;
                        progress = true;
                    }
                }
                if (!progress && pending) std::this_thread::yield();
            } while (pending);
        } catch (...) {
            // Terminal failure. Drain readers before read's captures expire.
            for (auto& lane : lanes) if (lane.reader.valid()) lane.reader.wait();
            throw;
        }
    }
};

inline std::uint64_t read_subset(const SubsetSource& source, unsigned expert, unsigned char* dst,
                                 const std::vector<SubsetSpan>& spans, std::uint64_t expected) {
    std::vector<ts_mfile_io> reads;
    std::uint64_t total = 0;
    for (auto [off, n] : spans) {
        if (off > source.stride || n > source.stride-off || n > expected-total) return 0;
        reads.push_back({dst+off, source.offset + source.stride*expert + off, n});
        total += n;
    }
    return total == expected && ts_mfile_preadv(source.file.get(), reads.data(), unsigned(reads.size())) == TS_OK ? total : 0;
}
} // namespace strix::moe
