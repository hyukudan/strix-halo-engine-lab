#pragma once
// Portable positional reads of a large model file (POSIX pread / Win32 ReadFile), optionally unbuffered (O_DIRECT /
// FILE_FLAG_NO_BUFFERING: the page cache stays with whoever else uses the machine), from a pool of worker threads.
// Two uses on the deepseek41 prefill: byte ranges of routed-expert tensors streamed into pinned staging buffers, and
// the random 264-byte Engram rows (each read as the aligned 4 KiB page(s) holding it).
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>
#include "strix/ds41_weight_read_options.hpp"
#ifdef STRIX_HAVE_TIERSTREAM_MFILE
#include "strix_stream/ss.h"
#endif

namespace strix::ds41 {

// One caller at a time: read_range / read_records from two threads need two FileReader objects.
class FileReader {
public:
    // direct: unbuffered reads (offsets, sizes and destinations aligned to `alignment`; read_range handles unaligned
    // requests through a bounce page).
    explicit FileReader(const std::filesystem::path& path, bool direct = true, unsigned threads = 8);
    FileReader(const std::filesystem::path& path, bool direct, unsigned threads, const WeightReadOptions& options);
    ~FileReader();
    FileReader(const FileReader&) = delete;
    FileReader& operator=(const FileReader&) = delete;

    [[nodiscard]] std::uint64_t size() const noexcept { return size_; }
    [[nodiscard]] bool direct() const noexcept { return direct_; }
    [[nodiscard]] bool uring_io() const noexcept;
    static constexpr std::size_t alignment = 4096;

    // Bytes [offset, offset + bytes) into dst, split into pieces of `piece` bytes read by the pool in parallel; blocks
    // until every piece is in. Multi mode sends the aligned middle in one call for the session to split by drive.
    // Unaligned head / tail pieces go through a bounce page when direct or multi.
    void read_range(std::uint64_t offset, std::size_t bytes, void* dst, std::size_t piece = std::size_t{8} << 20);

    // Gather of `count` records of `record` bytes at file offsets offsets[i] into out + i * record (records do not
    // cross a 4 KiB page boundary more than once). Every distinct page is read once, in file order (records sharing a
    // page, and repeated records, cost one read), or taken from the page cache.
    // per_job: records (pages with the cache) one pool job reads in turn (32 for prompt batches; 1 spreads a decode
    // step's few records over the pool so their latencies overlap).
    void read_records(std::span<const std::uint64_t> offsets, std::size_t record, std::uint8_t* out, std::size_t per_job = 32);
    // The same gather issued from the calling thread as one deep async queue (Windows overlapped I/O with pooled events
    // and page dedup; Linux io_uring with 4 KiB LBA coalescing, falling back to read_records with one record per job if
    // io_uring is unavailable).
    void read_records_queued(std::span<const std::uint64_t> offsets, std::size_t record, std::uint8_t* out);
    // read_records_queued over consecutive stages: records [ends[s-1], ends[s]) form stage s (ends ascending, the last
    // = offsets.size()). On Windows a bounded rolling overlapped queue deduplicates 4 KiB/8 KiB page spans across all
    // stages (small and wide jobs alike) with pooled events and bounce ring reuse; on Linux (io_uring) stages share
    // the ring up to its depth with 4 KiB LBA coalescing. stage_done(s) runs as soon as stage
    // s's records are in `out`, in stage order (the same bytes as one read_records_queued per stage; overlapping the
    // stages' latencies when one_queue is active). The request is refused as a whole before any
    // read is issued when record is 0 or larger than `alignment` or the slices overflow (std::invalid_argument), or a
    // record does not lie inside the file (std::out_of_range). An error stops the callbacks and is thrown after every
    // issued read has completed (also when the error or a callback exception ends the call early).
    void read_records_queued_staged(std::span<const std::uint64_t> offsets, std::size_t record, std::uint8_t* out,
                                    std::span<const std::size_t> ends, const std::function<void(std::size_t stage)>& stage_done);
    // An LRU cache of the pages read_records reads, kept across calls (bytes rounded down to pages; 0: none).
    void set_page_cache(std::size_t bytes);

    struct Stats {
        std::uint64_t bytes = 0, reads = 0;
        double seconds = 0.0;  // wall time inside read_range / read_records
        double issue_seconds = 0.0;  // read_records_queued: time spent issuing the reads (ReadFile calls)
        std::uint64_t records = 0, pages = 0, page_hits = 0;  // read_records: distinct records, distinct pages, cached
    };
    [[nodiscard]] Stats stats() const;
    [[nodiscard]] bool multi() const noexcept;
    [[nodiscard]] std::string multi_stats_json() const;
#ifdef STRIX_HAVE_TIERSTREAM_MFILE
    [[nodiscard]] ss_mfile_counters multi_counters() const;
#endif

private:
    void run_parallel(std::size_t jobs, const std::function<void(std::size_t job, std::uint8_t* page)>& body);
    void pread_exact(std::uint64_t offset, std::size_t bytes, void* dst);
    void pread_page(std::uint64_t offset, std::size_t bytes, std::uint8_t* dst);
    void worker();

    std::filesystem::path path_;
    bool direct_ = true;
    std::uint64_t size_ = 0;
#ifdef STRIX_HAVE_TIERSTREAM_MFILE
    ss_mfile* mfile_ = nullptr;
    // multi mode: the covering read of a range whose destination is not aligned like its offset (grow-only)
    std::uint8_t* bounce_ = nullptr;
    std::size_t bounce_bytes_ = 0;
    std::vector<ss_mfile_io> queued_ios_;
    void read_range_multi(std::uint64_t offset, std::size_t bytes, std::uint8_t* out);
    std::uint8_t* bounce(std::size_t bytes);
#endif
#ifdef _WIN32
    void* handle_ = nullptr;
    struct WinQueueState;
    std::unique_ptr<WinQueueState> win_queue_;
#else
    int fd_ = -1;
    struct UringState;
    std::unique_ptr<UringState> uring_;
    bool uring_tried_ = false;
    bool ensure_uring();
#endif
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable wake_, done_;
    const std::function<void(std::size_t, std::uint8_t*)>* job_ = nullptr;
    std::size_t job_count_ = 0, next_job_ = 0, finished_ = 0;
    std::uint64_t generation_ = 0;
    bool stop_ = false;
    std::string error_;
    Stats stats_;
    // page cache: slots of 4 KiB in one aligned block, an index by page offset, an intrusive LRU list
    std::uint8_t* cache_mem_ = nullptr;
    std::size_t cache_slots_ = 0;
    std::vector<std::uint64_t> slot_page_;
    std::vector<std::uint32_t> lru_prev_, lru_next_, slot_stamp_;
    std::uint32_t lru_head_ = 0, lru_tail_ = 0, stamp_ = 0;
    struct PageIndex;
    std::unique_ptr<PageIndex> index_;
};

}  // namespace strix::ds41
