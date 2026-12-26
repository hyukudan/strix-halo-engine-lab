#include "strix/file_snapshot.hpp"
#include "strix/ds41_file_reader.hpp"
#include "strix/env_flags.hpp"
#include "core/direct_row_fetch.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <exception>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strix::ds41 {
namespace {

struct AlignedFree {
    void operator()(std::uint8_t* p) const noexcept {
#ifdef _WIN32
        _aligned_free(p);
#else
        std::free(p);
#endif
    }
};
using AlignedPage = std::unique_ptr<std::uint8_t, AlignedFree>;
AlignedPage aligned_alloc_bytes(std::size_t bytes) {
#ifdef _WIN32
    auto* p = static_cast<std::uint8_t*>(_aligned_malloc(bytes, FileReader::alignment));
#else
    void* raw = nullptr;
    if (posix_memalign(&raw, FileReader::alignment, bytes) != 0) raw = nullptr;
    auto* p = static_cast<std::uint8_t*>(raw);
#endif
    if (p == nullptr) throw std::bad_alloc();
    return AlignedPage(p);
}

#ifdef _WIN32
// One positional read on an overlapped handle, waited for: the bytes read (0 at the end of the file).
std::size_t read_at(HANDLE h, std::uint64_t offset, void* dst, std::size_t bytes) {
    thread_local HANDLE event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(offset & 0xffffffffULL);
    ov.OffsetHigh = static_cast<DWORD>(offset >> 32U);
    ov.hEvent = event;
    DWORD got = 0;
    if (!ReadFile(h, dst, static_cast<DWORD>(bytes), nullptr, &ov)) {
        const DWORD e = GetLastError();
        if (e == ERROR_HANDLE_EOF) return 0;
        if (e != ERROR_IO_PENDING) throw std::runtime_error("ReadFile failed, error " + std::to_string(e));
    }
    if (!GetOverlappedResult(h, &ov, &got, TRUE)) {
        const DWORD e = GetLastError();
        if (e == ERROR_HANDLE_EOF) return 0;
        throw std::runtime_error("ReadFile failed, error " + std::to_string(e));
    }
    return got;
}
#endif

}  // namespace

#ifdef _WIN32
struct FileReader::WinQueueState {
    static constexpr std::size_t kInitialTableSize = 4096;  // power of 2; load <= 50%
    static constexpr std::size_t kMaxInFlight = 1024;       // power of 2; bounded live IRPs, events, and 8 MiB bounce
    static constexpr std::size_t kSlotMask = kMaxInFlight - 1U;
    static constexpr std::uint32_t kNoRead = 0xffffffffU;
    static constexpr std::uint32_t kNoRec = 0xffffffffU;
    struct PageSlot {
        std::uint64_t page = 0;
        std::uint32_t read = kNoRead;
        std::uint32_t gen = 0;
    };
    struct PlannedRead {
        std::uint64_t base = 0;
        std::uint32_t span = 0;
        DWORD want = 0;
    };
    std::vector<HANDLE> events;
    AlignedPage bounce;
    std::size_t bounce_bytes = 0;
    std::vector<OVERLAPPED> ov;
    std::vector<PlannedRead> plan;
    std::vector<std::uint32_t> read_rec_head;
    std::vector<std::uint32_t> read_rec_tail;
    std::vector<std::uint32_t> rec_next;
    std::vector<std::size_t> stage_read_end;
    std::vector<PageSlot> page_table = std::vector<PageSlot>(kInitialTableSize);
    std::size_t table_mask = kInitialTableSize - 1U;
    unsigned table_shift = 52U;  // 64 - log2(kInitialTableSize)
    std::size_t page_entries = 0;
    std::uint32_t page_gen = 0;

    ~WinQueueState() {
        for (HANDLE e : events)
            if (e != nullptr) CloseHandle(e);
    }
    void reset_pages() noexcept {
        page_entries = 0;
        if (++page_gen == 0U) {
            for (auto& s : page_table) s.gen = 0U;
            page_gen = 1U;
        }
    }
    std::size_t hash_page(std::uint64_t page) const noexcept {
        return static_cast<std::size_t>(((page >> 12U) * 0x9e3779b97f4a7c15ULL) >> table_shift) & table_mask;
    }
    void grow_pages() {
        const std::size_t new_size = page_table.size() * 2U;
        if (new_size <= page_table.size()) throw std::bad_alloc();
        std::vector<PageSlot> next(new_size);
        const std::size_t new_mask = new_size - 1U;
        const unsigned new_shift = table_shift > 0U ? table_shift - 1U : 0U;
        const std::uint32_t gen = page_gen;
        for (const auto& s : page_table) {
            if (s.gen != gen) continue;
            std::size_t idx = static_cast<std::size_t>(((s.page >> 12U) * 0x9e3779b97f4a7c15ULL) >> new_shift) & new_mask;
            while (next[idx].gen == gen) idx = (idx + 1U) & new_mask;
            next[idx] = s;
        }
        page_table.swap(next);
        table_mask = new_mask;
        table_shift = new_shift;
    }
    std::uint32_t page_find(std::uint64_t page) const noexcept {
        std::size_t idx = hash_page(page);
        while (page_table[idx].gen == page_gen) {
            if (page_table[idx].page == page) return page_table[idx].read;
            idx = (idx + 1U) & table_mask;
        }
        return kNoRead;
    }
    void page_set(std::uint64_t page, std::uint32_t read) {
        if ((page_entries + 1U) * 2U > page_table.size()) grow_pages();
        std::size_t idx = hash_page(page);
        while (page_table[idx].gen == page_gen) {
            if (page_table[idx].page == page) {
                page_table[idx].read = read;
                return;
            }
            idx = (idx + 1U) & table_mask;
        }
        page_table[idx] = {page, read, page_gen};
        ++page_entries;
    }
    void append_rec(std::uint32_t u, std::uint32_t k) noexcept {
        rec_next[k] = kNoRec;
        if (read_rec_head[u] == kNoRec) {
            read_rec_head[u] = read_rec_tail[u] = k;
        } else {
            rec_next[read_rec_tail[u]] = k;
            read_rec_tail[u] = k;
        }
    }
    std::uint8_t* ensure_bounce(std::size_t bytes) {
        if (bytes > bounce_bytes) {
            bounce = aligned_alloc_bytes(bytes);
            bounce_bytes = bytes;
        }
        return bounce.get();
    }
};
#else
struct FileReader::UringState {
    std::unique_ptr<core::DirectRowFetcher> fetcher;
    std::vector<core::RowFetch> rows;
    std::vector<std::size_t> chunk_ends;
};

bool FileReader::ensure_uring() {
#ifdef STRIX_HAVE_TIERSTREAM_MFILE
    if (mfile_ != nullptr) return false;
#endif
    if (fd_ < 0) return false;
    if (!uring_tried_) {
        uring_tried_ = true;
        if (envcfg::flag("STRIX_DS41_ENGRAM_URING", true, EnvFlagMatch::exact)) {
            const unsigned depth = envcfg::number<unsigned>("STRIX_DS41_ENGRAM_URING_DEPTH", 512U, 0U, 4096U);
            if (depth != 0U) {
                if (auto f = core::DirectRowFetcher::make(fd_, depth)) {
                    uring_ = std::make_unique<UringState>();
                    uring_->fetcher = std::move(f);
                }
            }
        }
    }
    return uring_ && uring_->fetcher && uring_->fetcher->usable();
}
#endif

FileReader::FileReader(const std::filesystem::path& path, bool direct, unsigned threads)
    : FileReader(path, direct, threads, WeightReadOptions{}) {}

FileReader::FileReader(const std::filesystem::path& path, bool direct, unsigned threads, const WeightReadOptions& options)
    : path_(path), direct_(direct) {
    options.require_supported(path);
#ifdef STRIX_HAVE_TIERSTREAM_MFILE
    if (options.has_secondary(path)) {
        if (options.drive_readers == 0 || options.drive_readers > 32)
            throw std::invalid_argument("--drive-readers must be an integer in 1..32");
        if (options.weight_verify != "cached" && options.weight_verify != "always")
            throw std::invalid_argument("weight verification must be cached or always");
        ss_mfile_options opt;
        ss_mfile_options_defaults(&opt);
        opt.direct_io = direct ? 1 : 0;
        opt.drive_readers = options.drive_readers;
        opt.verify_mode = options.weight_verify == "always" ? SS_MFILE_VERIFY_ALWAYS : SS_MFILE_VERIFY_CACHED;
        opt.primary_sha256 = options.primary_sha256.empty() ? nullptr : options.primary_sha256.c_str();
        const auto utf8 = path.u8string();
        if (ss_mfile_open(reinterpret_cast<const char*>(utf8.c_str()), options.weight_dirs.c_str(), &opt, &mfile_) != SS_OK)
            throw std::runtime_error(std::string("multi-location open: ") + ss_last_error());
        if (ss_mfile_alignment(mfile_) != alignment) {
            ss_mfile_close(mfile_);
            mfile_ = nullptr;
            throw std::runtime_error("multi-location file alignment must be 4096");
        }
        if (const char* report = ss_mfile_open_report(mfile_); report && *report)
            std::fprintf(stderr, "weight streaming: %s\n", report);
        if (ss_mfile_multi(mfile_)) {
            size_ = ss_mfile_size(mfile_);
            try {
                for (unsigned i = 0; i < std::max(1U, threads); ++i) threads_.emplace_back([this] { worker(); });
            } catch (...) {
                { std::lock_guard<std::mutex> lock(mutex_); stop_ = true; }
                wake_.notify_all();
                for (auto& t : threads_) t.join();
                ss_mfile_close(mfile_);
                throw;
            }
            return;
        }
        ss_mfile_close(mfile_);
        mfile_ = nullptr;
    }
#endif
#ifdef _WIN32
    // overlapped handle: synchronous handles serialize every read on the file object, so the pool's threads would
    // run at queue depth 1; each read waits on its own event instead
    const DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | (direct ? FILE_FLAG_NO_BUFFERING : FILE_FLAG_SEQUENTIAL_SCAN);
    HANDLE h = CreateFileW(path.wstring().c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path.string());
    handle_ = h;
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(h, &sz)) throw std::runtime_error("cannot size " + path.string());
    size_ = static_cast<std::uint64_t>(sz.QuadPart);
#else
    fd_ = ::open(path.c_str(), O_RDONLY | (direct ? O_DIRECT : 0));
    if (fd_ < 0 && direct) {  // a filesystem without O_DIRECT (9p, tmpfs): buffered reads
        fd_ = ::open(path.c_str(), O_RDONLY);
        direct_ = false;
    }
    if (fd_ < 0) throw std::runtime_error("cannot open " + path.string());
    strix::LoaderCapture::record(path, fd_);
    struct stat st {};
    if (::fstat(fd_, &st) != 0) throw std::runtime_error("cannot stat " + path.string());
    size_ = static_cast<std::uint64_t>(st.st_size);
#endif
    for (unsigned i = 0; i < std::max(1U, threads); ++i) threads_.emplace_back([this] { worker(); });
}

FileReader::~FileReader() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    wake_.notify_all();
    for (auto& t : threads_) t.join();
    if (cache_mem_ != nullptr) AlignedPage free_cache(cache_mem_);
#ifdef STRIX_HAVE_TIERSTREAM_MFILE
    if (bounce_ != nullptr) AlignedPage free_bounce(bounce_);
#endif
#ifdef STRIX_HAVE_TIERSTREAM_MFILE
    if (mfile_ != nullptr) ss_mfile_close(mfile_);
#endif
#ifdef _WIN32
    win_queue_.reset();
    if (handle_ != nullptr) CloseHandle(static_cast<HANDLE>(handle_));
#else
    uring_.reset();
    if (fd_ >= 0) ::close(fd_);
#endif
}

FileReader::Stats FileReader::stats() const { return stats_; }

bool FileReader::uring_io() const noexcept {
#ifdef _WIN32
    return false;
#else
    return uring_ && uring_->fetcher && uring_->fetcher->usable();
#endif
}

bool FileReader::multi() const noexcept {
#ifdef STRIX_HAVE_TIERSTREAM_MFILE
    return mfile_ != nullptr;
#else
    return false;
#endif
}

#ifdef STRIX_HAVE_TIERSTREAM_MFILE
ss_mfile_counters FileReader::multi_counters() const {
    ss_mfile_counters c{};
    c.struct_size = sizeof(c);
    if (mfile_ && ss_mfile_get_counters(mfile_, &c) != SS_OK)
        throw std::runtime_error(std::string("multi-location counters: ") + ss_last_error());
    return c;
}
#endif

std::string FileReader::multi_stats_json() const {
    if (!multi()) return "null";
#ifdef STRIX_HAVE_TIERSTREAM_MFILE
    const auto c = multi_counters();
    std::ostringstream j;
    j << "{\"locations\":[";
    for (unsigned i = 0; i < c.locations; ++i)
        j << (i ? "," : "") << "{\"bytes\":" << c.bytes[i] << ",\"reads\":" << c.reads[i]
          << ",\"busy_seconds\":" << double(c.busy_ns[i]) / 1e9 << "}";
    j << "],\"fallback_bytes\":" << c.fallback_bytes << ",\"demoted_chunks\":" << c.demoted_chunks
      << ",\"verify_fail\":" << c.verify_fail << ",\"read_errors\":" << c.read_errors
      << ",\"verified_bytes\":" << c.verified_bytes << ",\"verify_seconds\":" << double(c.verify_ns) / 1e9
      << ",\"disabled_mask\":" << c.disabled_mask << ",\"direct_mask\":" << c.direct_mask
      << ",\"verify_mode\":\"" << (c.verify_mode == SS_MFILE_VERIFY_ALWAYS ? "always" :
                                    c.verify_mode == SS_MFILE_VERIFY_OFF ? "off" : "cached") << "\"}";
    return j.str();
#else
    return "null";
#endif
}

void FileReader::pread_exact(std::uint64_t offset, std::size_t bytes, void* dst) {
#ifdef STRIX_HAVE_TIERSTREAM_MFILE
    if (mfile_) {
        std::uint64_t got = 0;
        if (ss_mfile_pread(mfile_, dst, bytes, offset, &got) != SS_OK || got != bytes)
            throw std::runtime_error(std::string("multi-location read: ") + ss_last_error());
        return;
    }
#endif
    auto* out = static_cast<std::uint8_t*>(dst);
    while (bytes > 0) {
        const std::size_t want = std::min<std::size_t>(bytes, std::size_t{1} << 30);
#ifdef _WIN32
        const std::size_t n = read_at(static_cast<HANDLE>(handle_), offset, out, want);
        if (n == 0) throw std::runtime_error("read failed at " + std::to_string(offset) + " of " + path_.string());
#else
        const ssize_t got = ::pread(fd_, out, want, static_cast<off_t>(offset));
        if (got <= 0) throw std::runtime_error("read failed at " + std::to_string(offset) + " of " + path_.string());
        const auto n = static_cast<std::size_t>(got);
#endif
        out += n;
        offset += n;
        bytes -= n;
    }
}

// Aligned pages [offset, offset + bytes) of which only the part before the end of the file must arrive (an unbuffered
// read of a whole page at the end of the file returns the bytes that exist).
void FileReader::pread_page(std::uint64_t offset, std::size_t bytes, std::uint8_t* dst) {
    const std::uint64_t want = std::min<std::uint64_t>(bytes, size_ - offset);
#ifdef STRIX_HAVE_TIERSTREAM_MFILE
    if (mfile_) {
        std::uint64_t got = 0;
        if (ss_mfile_pread(mfile_, dst, bytes, offset, &got) != SS_OK || got < want)
            throw std::runtime_error(std::string("multi-location page read: ") + ss_last_error());
        return;
    }
#endif
    std::uint64_t done = 0;
    while (done < want) {
#ifdef _WIN32
        const std::uint64_t at = offset + done;
        const std::size_t got = read_at(static_cast<HANDLE>(handle_), at, dst + done, static_cast<std::size_t>(bytes - done));
        if (got == 0) throw std::runtime_error("page read failed at " + std::to_string(at) + " of " + path_.string());
        done += got;
#else
        const ssize_t got = ::pread(fd_, dst + done, bytes - done, static_cast<off_t>(offset + done));
        if (got <= 0) throw std::runtime_error("page read failed at " + std::to_string(offset + done) + " of " + path_.string());
        done += static_cast<std::uint64_t>(got);
#endif
    }
}

void FileReader::worker() {
    AlignedPage page = aligned_alloc_bytes(2 * alignment);
    std::uint64_t seen = 0;
    for (;;) {
        std::size_t job = 0;
        const std::function<void(std::size_t, std::uint8_t*)>* body = nullptr;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [&] { return stop_ || (generation_ != seen && next_job_ < job_count_); });
            if (stop_) return;
            job = next_job_++;
            body = job_;
            if (next_job_ >= job_count_) seen = generation_;
        }
        try {
            (*body)(job, page.get());
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (error_.empty()) error_ = e.what();
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (++finished_ == job_count_) done_.notify_all();
        }
    }
}

void FileReader::run_parallel(std::size_t jobs, const std::function<void(std::size_t, std::uint8_t*)>& body) {
    if (jobs == 0) return;
    std::unique_lock<std::mutex> lock(mutex_);
    job_ = &body;
    job_count_ = jobs;
    next_job_ = 0;
    finished_ = 0;
    error_.clear();
    ++generation_;
    wake_.notify_all();
    done_.wait(lock, [&] { return finished_ == job_count_; });
    job_ = nullptr;
    if (!error_.empty()) throw std::runtime_error(error_);
}

void FileReader::read_range(std::uint64_t offset, std::size_t bytes, void* dst, std::size_t piece) {
    if (bytes == 0) return;
    if (multi() && (offset > size_ || bytes > size_ - offset)) throw std::runtime_error("multi-location range beyond EOF");
    if (offset + bytes > size_) throw std::runtime_error("read beyond the end of " + path_.string());
    const auto t0 = std::chrono::steady_clock::now();
    auto* out = static_cast<std::uint8_t*>(dst);
#ifdef STRIX_HAVE_TIERSTREAM_MFILE
    if (mfile_) {
        read_range_multi(offset, bytes, out);
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.bytes += bytes;
        stats_.reads += 1;
        stats_.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return;
    }
#endif
    piece = std::max<std::size_t>(alignment, piece / alignment * alignment);
    // aligned middle [a0, a1) read straight into dst when dst is aligned the same way; the rest through pages
    const bool aligned_dst = (reinterpret_cast<std::uintptr_t>(out) % alignment) == (offset % alignment);
    std::uint64_t a0 = offset, a1 = offset + bytes;
    if (direct_ || multi()) {
        a0 = (offset + alignment - 1U) / alignment * alignment;
        a1 = (offset + bytes) / alignment * alignment;
        if (!aligned_dst || a1 <= a0) a0 = a1 = offset;  // everything through the bounce pages
    }
    const std::size_t middle = static_cast<std::size_t>(a1 - a0), pieces = multi() ? (middle ? 1U : 0U) : (middle + piece - 1U) / piece;
    // unaligned bytes: [offset, a0) and [a1, offset + bytes), page by page
    std::vector<std::uint64_t> pages;
    if (direct_ || multi()) {
        for (std::uint64_t p = offset / alignment * alignment; p < a0; p += alignment) pages.push_back(p);
        for (std::uint64_t p = a1 / alignment * alignment; p < offset + bytes; p += alignment)
            if (pages.empty() || pages.back() != p) pages.push_back(p);
    }
    const std::function<void(std::size_t, std::uint8_t*)> body = [&](std::size_t job, std::uint8_t* page) {
        if (job < pieces) {
            const std::uint64_t at = a0 + std::uint64_t{job} * piece;
            const std::size_t n = multi() ? middle : std::min<std::size_t>(piece, static_cast<std::size_t>(a1 - at));
            pread_exact(at, n, out + (at - offset));
            return;
        }
        if (!direct_ && !multi()) return;
        const std::uint64_t p = pages[job - pieces];
        pread_page(p, alignment, page);
        const std::uint64_t lo = std::max(p, offset), hi = std::min(p + alignment, offset + bytes);
        for (std::uint64_t b = lo; b < hi; ++b)
            if (b < a0 || b >= a1) out[b - offset] = page[b - p];
    };
    if (!direct_ && !multi()) {
        // buffered: plain pieces over the whole range
        const std::size_t all = (bytes + piece - 1U) / piece;
        const std::function<void(std::size_t, std::uint8_t*)> plain = [&](std::size_t job, std::uint8_t*) {
            const std::uint64_t at = offset + std::uint64_t{job} * piece;
            pread_exact(at, std::min<std::size_t>(piece, static_cast<std::size_t>(offset + bytes - at)), out + (at - offset));
        };
        run_parallel(all, plain);
    } else {
        if (multi()) {
            AlignedPage page = aligned_alloc_bytes(alignment);
            for (std::size_t job = 0; job < pieces + pages.size(); ++job) body(job, page.get());
        } else {
            run_parallel(pieces + pages.size(), body);
        }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    stats_.bytes += bytes;
    stats_.reads += pieces + pages.size();
    stats_.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

#ifdef STRIX_HAVE_TIERSTREAM_MFILE
// One request to the session for the whole range (it splits per drive and keeps every drive busy): the aligned middle
// straight into dst plus the head / tail pages, all in flight at once, or, when dst is not aligned like the offset, the
// covering aligned range into the bounce buffer and copied out.
void FileReader::read_range_multi(std::uint64_t offset, std::size_t bytes, std::uint8_t* out) {
    const std::uint64_t c0 = offset / alignment * alignment, c1 = (offset + bytes + alignment - 1U) / alignment * alignment;
    const bool aligned_dst = (reinterpret_cast<std::uintptr_t>(out) % alignment) == (offset % alignment);
    const std::uint64_t a0 = (offset + alignment - 1U) / alignment * alignment, a1 = (offset + bytes) / alignment * alignment;
    if (aligned_dst && a1 > a0) {
        std::uint8_t* pages = bounce(2U * alignment);
        ss_mfile_io io[3];
        std::uint32_t n = 0;
        io[n++] = ss_mfile_io{out + (a0 - offset), a0, a1 - a0};
        const bool head = c0 < a0, tail = a1 < c1;
        if (head) io[n++] = ss_mfile_io{pages, c0, alignment};
        if (tail) io[n++] = ss_mfile_io{pages + alignment, a1, alignment};
        if (ss_mfile_preadv(mfile_, io, n) != SS_OK) throw std::runtime_error(std::string("multi-location read: ") + ss_last_error());
        if (head) std::memcpy(out, pages + (offset - c0), static_cast<std::size_t>(a0 - offset));
        if (tail) std::memcpy(out + (a1 - offset), pages + alignment, static_cast<std::size_t>(offset + bytes - a1));
        return;
    }
    std::uint8_t* cover = bounce(static_cast<std::size_t>(c1 - c0));
    std::uint64_t got = 0;
    if (ss_mfile_pread(mfile_, cover, c1 - c0, c0, &got) != SS_OK || got < offset + bytes - c0)
        throw std::runtime_error(std::string("multi-location read: ") + ss_last_error());
    std::memcpy(out, cover + (offset - c0), bytes);
}

std::uint8_t* FileReader::bounce(std::size_t bytes) {
    if (bytes > bounce_bytes_) {
        if (bounce_ != nullptr) AlignedPage old(bounce_);
        bounce_ = nullptr;
        bounce_bytes_ = 0;
        bounce_ = aligned_alloc_bytes(bytes).release();
        bounce_bytes_ = bytes;
    }
    return bounce_;
}
#endif

struct FileReader::PageIndex {
    std::unordered_map<std::uint64_t, std::uint32_t> slot;  // page offset -> cache slot
    AlignedPage scratch;
    std::size_t scratch_bytes = 0;
};

namespace {
constexpr std::uint32_t kNil = 0xffffffffU;
}  // namespace

void FileReader::set_page_cache(std::size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (cache_mem_ != nullptr) AlignedPage old(cache_mem_);
    cache_mem_ = nullptr;
    cache_slots_ = bytes / alignment;
    index_ = std::make_unique<PageIndex>();
    slot_page_.assign(cache_slots_, ~std::uint64_t{0});
    lru_prev_.assign(cache_slots_, kNil);
    lru_next_.assign(cache_slots_, kNil);
    slot_stamp_.assign(cache_slots_, 0);
    lru_head_ = lru_tail_ = kNil;
    if (cache_slots_ == 0) return;
    cache_mem_ = aligned_alloc_bytes(cache_slots_ * alignment).release();
    // list in slot order: head 0 (most recent) ... tail (least recent)
    for (std::size_t k = 0; k < cache_slots_; ++k) {
        lru_prev_[k] = k == 0 ? kNil : static_cast<std::uint32_t>(k - 1);
        lru_next_[k] = k + 1 == cache_slots_ ? kNil : static_cast<std::uint32_t>(k + 1);
    }
    lru_head_ = 0;
    lru_tail_ = static_cast<std::uint32_t>(cache_slots_ - 1);
}

void FileReader::read_records(std::span<const std::uint64_t> offsets, std::size_t record, std::uint8_t* out, std::size_t per_job) {
    if (offsets.empty()) return;
    if (multi()) {
        if (record == 0 || record > alignment) throw std::invalid_argument("read_records: invalid record size");
        for (const auto off : offsets)
            if (off > size_ || record > size_ - off) throw std::runtime_error("multi-location record beyond EOF");
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (record > alignment) throw std::invalid_argument("read_records: records larger than a page");
    // every distinct record once (repeated n-grams read the same rows), in file order, then copied to its requests
    std::vector<std::uint32_t> order(offsets.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = static_cast<std::uint32_t>(i);
    std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) { return offsets[a] < offsets[b]; });
    std::vector<std::uint32_t> firsts;  // positions in `order` where a new offset starts
    for (std::size_t i = 0; i < order.size(); ++i)
        if (i == 0 || offsets[order[i]] != offsets[order[i - 1]]) firsts.push_back(static_cast<std::uint32_t>(i));
    firsts.push_back(static_cast<std::uint32_t>(order.size()));
    const std::size_t unique = firsts.size() - 1U;
    for (std::size_t u = 0; u < unique; ++u)
        if (offsets[order[firsts[u]]] + record > size_) throw std::runtime_error("record beyond the end of " + path_.string());

    per_job = std::max<std::size_t>(1, per_job);
    if (cache_slots_ == 0) {
        // no cache: jobs of per_job distinct records in file order, each read into the worker's page and copied out at
        // once (a record on the page the job read last reuses it: one read per distinct page of the job)
        std::atomic<std::uint64_t> pages_read{0};
        const std::function<void(std::size_t, std::uint8_t*)> body = [&](std::size_t job, std::uint8_t* page) {
            const std::size_t end = std::min(unique, (job + 1U) * per_job);
            std::uint64_t have = ~std::uint64_t{0};
            for (std::size_t u = job * per_job; u < end; ++u) {
                const std::uint64_t off = offsets[order[firsts[u]]];
                std::uint8_t* first = out + std::size_t{order[firsts[u]]} * record;
                const std::uint64_t p = off / alignment * alignment;
                const bool two = static_cast<std::size_t>(off + record - p) > alignment;
                if (p != have || two) {
                    if (direct_ || multi()) pread_page(p, two ? 2U * alignment : alignment, page);
                    else pread_exact(p, static_cast<std::size_t>(std::min<std::uint64_t>(two ? 2U * alignment : alignment, size_ - p)), page);
                    pages_read += two ? 2U : 1U;
                    have = two ? ~std::uint64_t{0} : p;
                }
                std::memcpy(first, page + (off - p), record);
                for (std::size_t i = firsts[u] + 1U; i < firsts[u + 1U]; ++i) std::memcpy(out + std::size_t{order[i]} * record, first, record);
            }
        };
        run_parallel((unique + per_job - 1U) / per_job, body);
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.bytes += pages_read * alignment;
        stats_.reads += pages_read;
        stats_.records += unique;
        stats_.pages += pages_read;
        stats_.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return;
    }
    auto unlink = [&](std::uint32_t k) {
        if (lru_prev_[k] != kNil) lru_next_[lru_prev_[k]] = lru_next_[k];
        else lru_head_ = lru_next_[k];
        if (lru_next_[k] != kNil) lru_prev_[lru_next_[k]] = lru_prev_[k];
        else lru_tail_ = lru_prev_[k];
    };
    auto touch = [&](std::uint32_t k) {  // to the head (most recent)
        if (k == lru_head_) return;
        unlink(k);
        lru_prev_[k] = kNil;
        lru_next_[k] = lru_head_;
        if (lru_head_ != kNil) lru_prev_[lru_head_] = k;
        lru_head_ = k;
        if (lru_tail_ == kNil) lru_tail_ = k;
    };

    // batches of records whose distinct pages fit kBatchPages: each page gets a place (a cache slot, or the batch's
    // scratch), the missing pages are read in parallel, then the records are copied out
    constexpr std::size_t kBatchPages = 16384;
    std::uint64_t pages_total = 0, hits_total = 0;
    ++stamp_;
    std::vector<std::uint64_t> pages;    // distinct page offsets of the batch, ascending
    std::vector<std::uint8_t*> where;    // their bytes
    std::vector<std::uint32_t> to_read;  // indices into pages
    for (std::size_t u0 = 0; u0 < unique;) {
        pages.clear();
        std::size_t u1 = u0;
        for (; u1 < unique; ++u1) {
            const std::uint64_t off = offsets[order[firsts[u1]]];
            const std::uint64_t p0 = off / alignment * alignment, p1 = (off + record - 1U) / alignment * alignment;
            const std::size_t add = (pages.empty() || pages.back() != p0 ? 1U : 0U) + (p1 != p0 ? 1U : 0U);
            if (pages.size() + add > kBatchPages) break;
            if (pages.empty() || pages.back() != p0) pages.push_back(p0);
            if (p1 != p0) pages.push_back(p1);
        }
        where.assign(pages.size(), nullptr);
        to_read.clear();
        std::size_t scratch_used = 0;
        for (std::size_t k = 0; k < pages.size(); ++k) {
            if (cache_slots_ != 0) {
                const auto it = index_->slot.find(pages[k]);
                if (it != index_->slot.end()) {
                    touch(it->second);
                    slot_stamp_[it->second] = stamp_;
                    where[k] = cache_mem_ + std::size_t{it->second} * alignment;
                    ++hits_total;
                    continue;
                }
                const std::uint32_t victim = lru_tail_;
                if (slot_stamp_[victim] != stamp_) {  // not a page of this call: reuse its slot
                    if (slot_page_[victim] != ~std::uint64_t{0}) index_->slot.erase(slot_page_[victim]);
                    slot_page_[victim] = pages[k];
                    index_->slot[pages[k]] = victim;
                    slot_stamp_[victim] = stamp_;
                    touch(victim);
                    where[k] = cache_mem_ + std::size_t{victim} * alignment;
                    to_read.push_back(static_cast<std::uint32_t>(k));
                    continue;
                }
            }
            if (scratch_used == 0U) {
                const std::size_t need = (pages.size() - k) * alignment;
                if (need > index_->scratch_bytes) {
                    index_->scratch = aligned_alloc_bytes(need);
                    index_->scratch_bytes = need;
                }
            }
            where[k] = index_->scratch.get() + (scratch_used++) * alignment;
            to_read.push_back(static_cast<std::uint32_t>(k));
        }
        pages_total += pages.size();
        const std::function<void(std::size_t, std::uint8_t*)> read_body = [&](std::size_t job, std::uint8_t*) {
            const std::size_t end = std::min(to_read.size(), (job + 1U) * per_job);
            for (std::size_t q = job * per_job; q < end; ++q) {
                const std::uint32_t k = to_read[q];
                if (direct_ || multi()) pread_page(pages[k], alignment, where[k]);
                else pread_exact(pages[k], static_cast<std::size_t>(std::min<std::uint64_t>(alignment, size_ - pages[k])), where[k]);
            }
        };
        run_parallel((to_read.size() + per_job - 1U) / per_job, read_body);
        // copy out: the batch's pages are ascending, and so are its records
        std::size_t k = 0;
        for (std::size_t u = u0; u < u1; ++u) {
            const std::uint64_t off = offsets[order[firsts[u]]];
            const std::uint64_t p0 = off / alignment * alignment;
            while (pages[k] != p0) ++k;
            std::uint8_t* first = out + std::size_t{order[firsts[u]]} * record;
            const std::size_t in0 = static_cast<std::size_t>(off - p0), n0 = std::min<std::size_t>(record, alignment - in0);
            std::memcpy(first, where[k] + in0, n0);
            if (n0 < record) std::memcpy(first + n0, where[k + 1U], record - n0);
            for (std::size_t i = firsts[u] + 1U; i < firsts[u + 1U]; ++i) std::memcpy(out + std::size_t{order[i]} * record, first, record);
        }
        u0 = u1;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    stats_.bytes += (pages_total - hits_total) * alignment;
    stats_.reads += pages_total - hits_total;
    stats_.records += unique;
    stats_.pages += pages_total;
    stats_.page_hits += hits_total;
    stats_.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void FileReader::read_records_queued(std::span<const std::uint64_t> offsets, std::size_t record, std::uint8_t* out) {
    if (offsets.empty()) return;
#ifdef STRIX_HAVE_TIERSTREAM_MFILE
    if (mfile_) {
        if (record == 0 || record > alignment) throw std::invalid_argument("read_records_queued: invalid record size");
        const auto t0 = std::chrono::steady_clock::now();
        if (offsets.size() > UINT32_MAX) throw std::invalid_argument("too many queued records");
        if (offsets.size() > SIZE_MAX / (2U * alignment)) throw std::invalid_argument("queued records too large");
        auto* pages = bounce(offsets.size() * 2U * alignment);
        auto& ios = queued_ios_;
        ios.clear();
        ios.reserve(offsets.size());
        for (std::size_t i = 0; i < offsets.size(); ++i) {
            const auto off = offsets[i];
            if (off > size_ || record > size_ - off) throw std::runtime_error("record beyond the end of " + path_.string());
            const auto base = off / alignment * alignment;
            ios.push_back({pages + i * 2U * alignment, base, off + record - base > alignment ? 2U * alignment : alignment});
        }
        if (ss_mfile_preadv(mfile_, ios.data(), static_cast<std::uint32_t>(ios.size())) != SS_OK)
            throw std::runtime_error(std::string("multi-location queued read: ") + ss_last_error());
        for (std::size_t i = 0; i < offsets.size(); ++i)
            std::memcpy(out + i * record, pages + i * 2U * alignment + offsets[i] % alignment, record);
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.bytes += offsets.size() * record;
        stats_.reads += offsets.size();
        stats_.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return;
    }
#endif
#ifdef _WIN32
    // every record's page(s) as one overlapped read issued from this thread (queue depth = unique pages, pooled events),
    // then all waited for
    const std::size_t ends[1] = {offsets.size()};
    read_records_queued_staged(offsets, record, out, ends, nullptr);
#else
    if (ensure_uring()) {
        const std::size_t ends[1] = {offsets.size()};
        read_records_queued_staged(offsets, record, out, ends, nullptr);
        return;
    }
    read_records(offsets, record, out, 1);
#endif
}

void FileReader::read_records_queued_staged(std::span<const std::uint64_t> offsets, std::size_t record, std::uint8_t* out,
                                            std::span<const std::size_t> ends, const std::function<void(std::size_t stage)>& stage_done) {
    if (ends.empty() || ends.back() != offsets.size()) throw std::invalid_argument("read_records_queued_staged: stage ends");
    for (std::size_t s = 1; s < ends.size(); ++s)
        if (ends[s] < ends[s - 1U]) throw std::invalid_argument("read_records_queued_staged: stage ends not ascending");
    // the whole request is checked before any read is issued: every record fits one bounce slice of two pages, the
    // slices' total size is representable and every record lies inside the file (no wrap of off + record)
    if (record == 0 || record > alignment) throw std::invalid_argument("read_records_queued_staged: invalid record size");
    if (offsets.size() > SIZE_MAX / (2U * alignment) || offsets.size() >= UINT32_MAX)
        throw std::invalid_argument("read_records_queued_staged: queued records too large");
    for (const auto off : offsets)
        if (off > size_ || record > size_ - off) throw std::out_of_range("read_records_queued_staged: record beyond the end of the file");
#if defined(_WIN32)
#ifdef STRIX_HAVE_TIERSTREAM_MFILE
    const bool one_queue = mfile_ == nullptr;
#else
    const bool one_queue = true;
#endif
#else
    const bool one_queue = ensure_uring();
#endif
    if (!one_queue) {  // one read_records_queued per stage (no overlap across stages)
        std::size_t at = 0;
        for (std::size_t s = 0; s < ends.size(); ++s) {
            read_records_queued(offsets.subspan(at, ends[s] - at), record, out + at * record);
            at = ends[s];
            if (stage_done) stage_done(s);
        }
        return;
    }
#ifdef _WIN32
    // Deduplicate 4 KiB / 8 KiB aligned page spans across all stages in stage order and drive a bounded rolling
    // overlapped window (<= kMaxInFlight live IRPs, pooled Win32 events, and <= 8 MiB aligned bounce ring).
    // Each completed read immediately scatters its bytes to every dependent record in `out` so its slot can be
    // refilled without draining across batch or stage boundaries; stage_done(s) fires as soon as stage s's last
    // required read completes while later stages remain in flight.
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t n = offsets.size();
    if (!win_queue_) win_queue_ = std::make_unique<WinQueueState>();
    auto& wq = *win_queue_;
    wq.reset_pages();
    wq.plan.clear();
    wq.read_rec_head.clear();
    wq.read_rec_tail.clear();
    wq.rec_next.resize(n);
    wq.stage_read_end.resize(ends.size());
    std::size_t cur_stage = 0;
    while (cur_stage < ends.size() && ends[cur_stage] == 0U) wq.stage_read_end[cur_stage++] = 0U;
    for (std::size_t k = 0; k < n; ++k) {
        const std::uint64_t off = offsets[k];  // validated above: off + record <= size_
        const std::uint64_t p0 = off & ~(std::uint64_t{alignment} - 1ULL);
        const bool two = (off + record - p0) > alignment;
        std::uint32_t u = WinQueueState::kNoRead;
        if (!two) {
            u = wq.page_find(p0);
            if (u == WinQueueState::kNoRead) {
                u = static_cast<std::uint32_t>(wq.plan.size());
                wq.plan.push_back({p0, static_cast<std::uint32_t>(alignment), 0});
                wq.read_rec_head.push_back(WinQueueState::kNoRec);
                wq.read_rec_tail.push_back(WinQueueState::kNoRec);
                wq.page_set(p0, u);
            }
        } else {
            const std::uint64_t p1 = p0 + alignment;
            const std::uint32_t u0 = wq.page_find(p0);
            if (u0 != WinQueueState::kNoRead && wq.plan[u0].base == p0) {
                u = u0;
                if (wq.plan[u].span == alignment) {
                    wq.plan[u].span = static_cast<std::uint32_t>(2U * alignment);
                    if (wq.page_find(p1) == WinQueueState::kNoRead) wq.page_set(p1, u);
                }
            } else {
                const std::uint32_t u1 = wq.page_find(p1);
                if (u1 != WinQueueState::kNoRead && wq.plan[u1].base == p1 && wq.plan[u1].span == alignment) {
                    u = u1;
                    wq.plan[u].base = p0;
                    wq.plan[u].span = static_cast<std::uint32_t>(2U * alignment);
                    if (u0 == WinQueueState::kNoRead) wq.page_set(p0, u);
                } else {
                    u = static_cast<std::uint32_t>(wq.plan.size());
                    wq.plan.push_back({p0, static_cast<std::uint32_t>(2U * alignment), 0});
                    wq.read_rec_head.push_back(WinQueueState::kNoRec);
                    wq.read_rec_tail.push_back(WinQueueState::kNoRec);
                    if (u0 == WinQueueState::kNoRead) wq.page_set(p0, u);
                    if (u1 == WinQueueState::kNoRead) wq.page_set(p1, u);
                }
            }
        }
        wq.append_rec(u, static_cast<std::uint32_t>(k));
        while (cur_stage < ends.size() && ends[cur_stage] == k + 1U) wq.stage_read_end[cur_stage++] = wq.plan.size();
    }
    const std::size_t num_reads = wq.plan.size();
    const std::size_t slot_count = std::min(num_reads, WinQueueState::kMaxInFlight);
    std::uint8_t* pages = slot_count ? wq.ensure_bounce(slot_count * 2U * alignment) : nullptr;
    if (wq.ov.size() < slot_count) wq.ov.resize(slot_count);
    // Owns the issued requests: every exit (also exceptional) cancels and waits for the reads still outstanding
    // across the active ring slots [waited, issued) before returning, keeping pooled events and bounce pages intact.
    struct Requests {
        HANDLE file;
        std::vector<OVERLAPPED>& ov;
        std::size_t issued = 0, waited = 0;
        Requests(HANDLE h, std::vector<OVERLAPPED>& o) : file(h), ov(o) {}
        Requests(const Requests&) = delete;
        Requests& operator=(const Requests&) = delete;
        ~Requests() {
            if (waited < issued) CancelIoEx(file, nullptr);
            for (std::size_t i = waited; i < issued; ++i) {
                DWORD got = 0;
                (void)GetOverlappedResult(file, &ov[i & WinQueueState::kSlotMask], &got, TRUE);
            }
        }
    };
    Requests req(static_cast<HANDLE>(handle_), wq.ov);
    // failures while reads are outstanding are recorded as codes; their messages are formatted after every read is in
    enum class Fail { none, event, issue, wait, short_read } fail = Fail::none;
    DWORD fail_code = 0;
    while (wq.events.size() < slot_count) {
        HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (ev == nullptr) {
            fail = Fail::event;
            fail_code = GetLastError();
            break;
        }
        wq.events.push_back(ev);
    }
    const auto issue_one = [&](std::size_t u) -> bool {
        const std::size_t slot = u & WinQueueState::kSlotMask;
        auto& pr = wq.plan[u];
        pr.want = static_cast<DWORD>(std::min<std::uint64_t>(pr.span, size_ - pr.base));
        wq.ov[slot] = OVERLAPPED{};
        wq.ov[slot].Offset = static_cast<DWORD>(pr.base & 0xffffffffULL);
        wq.ov[slot].OffsetHigh = static_cast<DWORD>(pr.base >> 32U);
        wq.ov[slot].hEvent = wq.events[slot];
        if (!ReadFile(req.file, pages + slot * 2U * alignment, direct_ ? static_cast<DWORD>(pr.span) : pr.want, nullptr,
                      &wq.ov[slot])) {
            const DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) {
                fail = Fail::issue;
                fail_code = e;
                return false;  // this request was not queued: it is not waited for
            }
        }
        ++req.issued;
        return true;
    };
    const auto issue_t0 = std::chrono::steady_clock::now();
    if (fail == Fail::none) {
        for (std::size_t u = 0; u < slot_count; ++u)
            if (!issue_one(u)) break;
    }
    double issue = std::chrono::duration<double>(std::chrono::steady_clock::now() - issue_t0).count();
    std::size_t stage = 0;
    std::exception_ptr callback_error;
    // stages whose required reads are all <= done_reads are complete (no error so far)
    const auto finish_stages = [&](std::size_t done_reads) {
        while (stage < ends.size() && wq.stage_read_end[stage] <= done_reads && fail == Fail::none && !callback_error) {
            try {
                if (stage_done) stage_done(stage);
            } catch (...) {
                callback_error = std::current_exception();
            }
            ++stage;
        }
    };
    if (fail == Fail::none) finish_stages(0);  // empty leading stages (or all-empty batch)
    for (std::size_t u = 0; u < num_reads && fail == Fail::none && !callback_error; ++u) {
        const std::size_t slot = u & WinQueueState::kSlotMask;
        DWORD got = 0;
        const BOOL ok = GetOverlappedResult(req.file, &wq.ov[slot], &got, TRUE);
        const DWORD e = ok ? 0 : GetLastError();
        req.waited = u + 1U;
        if (!ok) {
            fail = Fail::wait;
            fail_code = e;
            break;
        }
        if (got < wq.plan[u].want) {
            fail = Fail::short_read;
            break;
        }
        const std::uint8_t* src = pages + slot * 2U * alignment;
        const std::uint64_t base = wq.plan[u].base;
        for (std::uint32_t k = wq.read_rec_head[u]; k != WinQueueState::kNoRec; k = wq.rec_next[k])
            std::memcpy(out + std::size_t{k} * record, src + (offsets[k] - base), record);
        if (req.issued < num_reads) {
            const auto refill_t0 = std::chrono::steady_clock::now();
            const bool issued_ok = issue_one(req.issued);
            issue += std::chrono::duration<double>(std::chrono::steady_clock::now() - refill_t0).count();
            if (!issued_ok) break;
        }
        finish_stages(u + 1U);
    }
    switch (fail) {
    case Fail::none: break;
    case Fail::event: throw std::runtime_error("CreateEventW failed, error " + std::to_string(fail_code));
    case Fail::issue:
    case Fail::wait: throw std::runtime_error("ReadFile failed, error " + std::to_string(fail_code));
    case Fail::short_read: throw std::runtime_error("short record read in " + path_.string());
    }
    if (callback_error) std::rethrow_exception(callback_error);
    std::lock_guard<std::mutex> lock(mutex_);
    stats_.bytes += n * record;
    stats_.reads += num_reads;
    stats_.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    stats_.issue_seconds += issue;
#else
    const auto t0 = std::chrono::steady_clock::now();
    if (offsets.empty()) {
        for (std::size_t s = 0; s < ends.size(); ++s)
            if (stage_done) stage_done(s);
        return;
    }
    const std::size_t cap = std::max<std::size_t>(1U, uring_->fetcher->capacity());
    auto& rows = uring_->rows;
    auto& chunk_ends = uring_->chunk_ends;
    if (ends.size() == 1U || offsets.size() <= cap) {
        rows.resize(offsets.size());
        for (std::size_t i = 0; i < offsets.size(); ++i)
            rows[i] = {offsets[i], static_cast<std::uint32_t>(record), fd_};
        core::RowFetchStats fs;
        uring_->fetcher->fetch_staged(
            rows, ends,
            [&](std::uint32_t i, const std::uint8_t* p) { std::memcpy(out + std::size_t{i} * record, p, record); },
            [&](std::size_t s) { if (stage_done) stage_done(s); }, &fs);
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.bytes += offsets.size() * record;
        stats_.reads += fs.reads;
        stats_.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return;
    }
    // Wide multi-stage job (> ring depth): pack consecutive stages up to the ring capacity into each staged fetch
    // so stages overlap and coalesce 4 KiB pages on the io_uring ring while still releasing earlier stages promptly
    // (a single stage wider than the ring runs as one rolling fetch on the ring).
    std::uint64_t total_reads = 0;
    std::size_t s0 = 0;
    while (s0 < ends.size()) {
        const std::size_t first = s0 ? ends[s0 - 1U] : 0U;
        std::size_t s1 = s0 + 1U;
        while (s1 < ends.size() && (ends[s1] - first) <= cap) ++s1;
        const std::size_t last = ends[s1 - 1U];
        const std::size_t count = last - first;
        if (count == 0U) {
            for (std::size_t s = s0; s < s1; ++s)
                if (stage_done) stage_done(s);
        } else if (s1 - s0 == 1U) {
            rows.resize(count);
            for (std::size_t i = 0; i < count; ++i)
                rows[i] = {offsets[first + i], static_cast<std::uint32_t>(record), fd_};
            core::RowFetchStats fs;
            uring_->fetcher->fetch(
                rows,
                [&](std::uint32_t i, const std::uint8_t* p) { std::memcpy(out + (first + i) * record, p, record); },
                &fs);
            total_reads += fs.reads;
            if (stage_done) stage_done(s0);
        } else {
            rows.resize(count);
            for (std::size_t i = 0; i < count; ++i)
                rows[i] = {offsets[first + i], static_cast<std::uint32_t>(record), fd_};
            chunk_ends.resize(s1 - s0);
            for (std::size_t j = 0; j < s1 - s0; ++j)
                chunk_ends[j] = ends[s0 + j] - first;
            core::RowFetchStats fs;
            uring_->fetcher->fetch_staged(
                rows, chunk_ends,
                [&](std::uint32_t i, const std::uint8_t* p) { std::memcpy(out + (first + i) * record, p, record); },
                [&](std::size_t j) { if (stage_done) stage_done(s0 + j); }, &fs);
            total_reads += fs.reads;
        }
        s0 = s1;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    stats_.bytes += offsets.size() * record;
    stats_.reads += total_reads;
    stats_.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
#endif
}

}  // namespace strix::ds41
