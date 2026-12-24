#include "strix/engram/row_reader.hpp"
#include "strix/engram/spec.hpp"
#include "strix/env_flags.hpp"
#include "strix/file_snapshot.hpp"
#include "core/direct_row_fetch.hpp"

#include <chrono>
#include <algorithm>
#include <fstream>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <string>

#include <unordered_map>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <malloc.h>
#include <sys/stat.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strix::engram {
namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

constexpr std::uint64_t page_size = 4096;

// Positional read (pread; thread-safe on a shared descriptor) and page-aligned buffers.
#if defined(_WIN32)
// Native Windows: open with FILE_FLAG_OVERLAPPED so concurrent worker threads issue true parallel
// positional NVMe reads without serializing on a synchronous FILE_OBJECT lock or racing on its
// shared event/file-pointer state. FILE_FLAG_NO_BUFFERING is the O_DIRECT analogue (offsets,
// lengths and buffers page aligned, as the direct path reads whole pages).
int open_rows_file(const std::filesystem::path& file, bool direct) {
    const DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED |
                        (direct ? FILE_FLAG_NO_BUFFERING : 0U);
    const HANDLE h = ::CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE) return -1;
    const int fd = ::_open_osfhandle(reinterpret_cast<intptr_t>(h), _O_RDONLY | _O_BINARY);
    if (fd < 0) ::CloseHandle(h);
    return fd;
}
long long read_at(int fd, std::uint8_t* out, std::size_t bytes, std::uint64_t offset) {
    struct ThreadEvent {
        HANDLE h = nullptr;
        ThreadEvent() : h(::CreateEventW(nullptr, TRUE, FALSE, nullptr)) {}
        ~ThreadEvent() {
            if (h != nullptr) ::CloseHandle(h);
        }
        ThreadEvent(const ThreadEvent&) = delete;
        ThreadEvent& operator=(const ThreadEvent&) = delete;
    };
    thread_local ThreadEvent ev;
    if (ev.h == nullptr) return -1;
    ::ResetEvent(ev.h);
    OVERLAPPED at{};
    at.Offset = static_cast<DWORD>(offset & 0xffffffffU);
    at.OffsetHigh = static_cast<DWORD>(offset >> 32U);
    at.hEvent = ev.h;
    DWORD got = 0;
    const auto handle = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
    if (!::ReadFile(handle, out, static_cast<DWORD>(bytes), &got, &at)) {
        const DWORD err = ::GetLastError();
        if (err == ERROR_HANDLE_EOF) return 0;
        if (err != ERROR_IO_PENDING) return -1;
        if (!::GetOverlappedResult(handle, &at, &got, TRUE)) {
            if (::GetLastError() == ERROR_HANDLE_EOF) return static_cast<long long>(got);
            return -1;
        }
    }
    return static_cast<long long>(got);
}
std::uint8_t* alloc_pages(std::size_t bytes) { return static_cast<std::uint8_t*>(::_aligned_malloc(bytes, page_size)); }
void free_pages(std::uint8_t* p) { ::_aligned_free(p); }
void close_fd(int fd) { ::_close(fd); }
#else
long long read_at(int fd, std::uint8_t* out, std::size_t bytes, std::uint64_t offset) {
    return static_cast<long long>(::pread(fd, out, bytes, static_cast<off_t>(offset)));
}
std::uint8_t* alloc_pages(std::size_t bytes) {
    void* raw = nullptr;
    return ::posix_memalign(&raw, page_size, bytes) == 0 ? static_cast<std::uint8_t*>(raw) : nullptr;
}
void free_pages(std::uint8_t* p) { std::free(p); }
void close_fd(int fd) { ::close(fd); }
#endif

} // namespace

struct RowReader::OpenFile {
    std::filesystem::path path;
    int fd = -1;
    bool direct = false;
    std::uint64_t file_bytes = 0;
    OpenFile() = default;
    ~OpenFile() {
        if (fd >= 0) close_fd(fd);
    }
    OpenFile(const OpenFile&) = delete;
    OpenFile& operator=(const OpenFile&) = delete;
};

struct RowReader::RingState {
    std::unique_ptr<core::DirectRowFetcher> fetcher;
    std::vector<core::RowFetch> rows;
};

namespace {
// Pack (file_index, byte_offset) into one 64-bit cache key: up to 256 distinct shard files and 64 PiB per file.
// Keeps PayloadCache::Entry identical in size to a raw uint64_t offset so cache capacity is unchanged for single-file readers.
std::uint64_t make_cache_key(std::uint32_t file_index, std::uint64_t offset) {
    if (file_index >= 256U || (offset >> 56U) != 0ULL) {
        throw std::out_of_range("Engram cache key out of range");
    }
    return (static_cast<std::uint64_t>(file_index) << 56U) | offset;
}
}  // namespace

// One open reader owns the file identities. Model files must remain immutable for its lifetime,
// as for resident weights. (file_index, absolute byte offset) deduplicates overlapping table aliases
// within the same file while keeping tables in distinct shard files disjoint.
// Fixed open-addressed index: no per-row allocations or tombstones, and all storage fits budget.
struct RowReader::PayloadCache {
    struct Entry {
        std::uint64_t offset = 0;
        bool referenced = false;
    };
    static constexpr std::size_t kMaxCapacity = std::size_t{1} << 29U;  // up to 536M entries (~64+ GiB)
    std::size_t row_bytes = 0;
    std::vector<Entry> entries;
    // Uninitialized payload slab so multi-GiB caches demand-page only slots actually populated.
    std::unique_ptr<std::uint8_t[]> payload;  // [slot][row_bytes]
    std::vector<std::uint32_t> index;  // slot + 1; zero = empty
    std::size_t used = 0, hand = 0;
    std::uint64_t evictions = 0;

    // Budgeted bytes of one entry: offset, payload and flag, 8-byte aligned (a {u64, row, bool} record).
    static std::size_t entry_bytes(std::size_t row) { return (sizeof(std::uint64_t) + row + 1U + 7U) & ~std::size_t{7}; }
    std::uint8_t* bytes(std::size_t slot) { return payload.get() + slot * row_bytes; }

    PayloadCache(std::uint64_t budget, std::size_t row) : row_bytes(row) {
        // At most four index words per entry after rounding the table up to a power of two.
        const std::size_t capacity = static_cast<std::size_t>(
            std::min<std::uint64_t>(budget / (entry_bytes(row) + 16U), kMaxCapacity));
        if (capacity == 0) return;
        std::size_t size = 1;
        while (size < 2U * capacity) size *= 2U;
        entries.resize(capacity);
        payload = std::unique_ptr<std::uint8_t[]>(new std::uint8_t[capacity * row]);
        index.resize(size);
    }
    std::size_t bucket(std::uint64_t offset) const {
        // Mix all offset bits; row-sized strides otherwise leave the low bits unbalanced.
        offset ^= offset >> 30U; offset *= 0xbf58476d1ce4e5b9ULL;
        offset ^= offset >> 27U; offset *= 0x94d049bb133111ebULL;
        offset ^= offset >> 31U;
        return static_cast<std::size_t>(offset) & (index.size() - 1U);
    }
    bool get(std::uint64_t offset, std::uint8_t* out) {
        if (entries.empty()) return false;
        std::size_t p = bucket(offset);
        while (index[p] != 0U) {
            auto& e = entries[index[p] - 1U];
            if (e.offset == offset) {
                e.referenced = true;
                std::memcpy(out, bytes(index[p] - 1U), row_bytes);
                return true;
            }
            p = (p + 1U) & (index.size() - 1U);
        }
        return false;
    }
    void erase(std::uint64_t offset) {
        const auto mask = index.size() - 1U;
        std::size_t hole = bucket(offset);
        while (entries[index[hole] - 1U].offset != offset) hole = (hole + 1U) & mask;
        std::size_t p = (hole + 1U) & mask;
        while (index[p] != 0U) {
            const auto home = bucket(entries[index[p] - 1U].offset);
            if (((hole - home) & mask) < ((p - home) & mask)) {
                index[hole] = index[p];
                hole = p;
            }
            p = (p + 1U) & mask;
        }
        index[hole] = 0U;
    }
    // Cold insertion starts with referenced = false (probationary CLOCK) unless initially_referenced is requested.
    // Returns true if a new entry was inserted, false if the key was already present (and promoted to referenced).
    bool put(std::uint64_t offset, const std::uint8_t* src, bool initially_referenced = false) {
        if (entries.empty()) return false;
        const auto mask = index.size() - 1U;
        std::size_t probe = bucket(offset);
        while (index[probe] != 0U) {
            auto& existing = entries[index[probe] - 1U];
            if (existing.offset == offset) {
                existing.referenced = true;
                return false;
            }
            probe = (probe + 1U) & mask;
        }
        std::size_t slot = used;
        if (used < entries.size()) ++used;
        else {
            while (entries[hand].referenced) {
                entries[hand].referenced = false;
                hand = (hand + 1U) % entries.size();
            }
            slot = hand;
            hand = (hand + 1U) % entries.size();
            erase(entries[slot].offset);
            ++evictions;
        }
        auto& e = entries[slot];
        e.offset = offset;
        e.referenced = initially_referenced;
        std::memcpy(bytes(slot), src, row_bytes);
        std::size_t p = bucket(offset);
        while (index[p] != 0U) p = (p + 1U) & mask;
        index[p] = static_cast<std::uint32_t>(slot + 1U);
        return true;
    }
};

RowReader::RowReader(const std::filesystem::path& file, std::vector<Table> tables, const ReaderOptions& options)
    : row_bytes_(options.row_bytes), tables_(std::move(tables)) {
    init(&file, options);
}

RowReader::RowReader(std::vector<Table> tables, const ReaderOptions& options)
    : row_bytes_(options.row_bytes), tables_(std::move(tables)) {
    init(nullptr, options);
}

void RowReader::init(const std::filesystem::path* default_file, const ReaderOptions& options) {
    const unsigned threads = options.threads;
    const bool direct_io = options.direct_io, ring = options.ring_io;
    const unsigned depth = options.ring_depth;
    const std::uint64_t payload_cache_bytes = options.payload_cache_bytes;
    // A row spans at most two pages of the direct path's page buffer.
    require(threads >= 1 && threads <= 256 && !tables_.empty() && row_bytes_ >= 1U && row_bytes_ <= page_size,
            "Engram reader configuration");
    cache_i8_bf16_ = options.cache_i8_bf16;
    if (cache_i8_bf16_) {
        require(row_bytes_ >= 2U && (row_bytes_ % 2U) == 0U, "Engram i8_bf16 cache codec requires even BF16 row_bytes");
        output_row_bytes_ = row_bytes_ / 2U + 2U;
    } else {
        output_row_bytes_ = row_bytes_;
    }
    if (payload_cache_bytes != 0U) {
        try { cache_ = std::make_unique<PayloadCache>(payload_cache_bytes, output_row_bytes_); }
        catch (const std::bad_alloc&) { cache_.reset(); }  // an optional cache never prevents loading
        if (cache_ && cache_->entries.empty()) cache_.reset();
    }
    table_file_.resize(tables_.size(), 0U);
    const auto open_or_find = [&](const std::filesystem::path& p) -> std::uint32_t {
        require(!p.empty(), "Engram table has no backing file");
        for (std::size_t i = 0; i < files_.size(); ++i)
            if (files_[i]->path == p) return static_cast<std::uint32_t>(i);
        auto of = std::make_unique<OpenFile>();
        of->path = p;
#if defined(_WIN32)
        if (direct_io) {
            of->fd = open_rows_file(p, true);
            of->direct = of->fd >= 0;
        }
        if (of->fd < 0) of->fd = open_rows_file(p, false);
        if (of->fd < 0)
            throw std::runtime_error("Engram reader cannot open the model file: Win32 error " + std::to_string(::GetLastError()));
        struct _stat64 st{};
        if (::_fstat64(of->fd, &st) != 0) throw std::runtime_error("Engram reader cannot stat the model file");
#else
        if (direct_io) {
            of->fd = ::open(p.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
            of->direct = of->fd >= 0;
        }
        if (of->fd < 0) of->fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (of->fd < 0) throw std::runtime_error("Engram reader cannot open the model file: " + std::string(std::strerror(errno)));
        strix::LoaderCapture::record(p, of->fd);
        struct stat st{};
        if (::fstat(of->fd, &st) != 0) throw std::runtime_error("Engram reader cannot stat the model file");
#endif
        of->file_bytes = static_cast<std::uint64_t>(st.st_size);
        const auto idx = static_cast<std::uint32_t>(files_.size());
        files_.push_back(std::move(of));
        return idx;
    };
    for (std::size_t ti = 0; ti < tables_.size(); ++ti) {
        const auto& t = tables_[ti];
        const std::filesystem::path& target = t.file.empty()
            ? (default_file ? *default_file : t.file)
            : t.file;
        const auto fi = open_or_find(target);
        table_file_[ti] = fi;
        const auto fbytes = files_[fi]->file_bytes;
        if (t.rows == 0 || t.file_offset > fbytes || t.rows > (fbytes - t.file_offset) / row_bytes_) {
            throw std::invalid_argument("Engram table lies outside the model file");
        }
    }
    direct_ = !files_.empty();
    bool any_direct = false;
    for (const auto& f : files_) {
        direct_ = direct_ && f->direct;
        any_direct = any_direct || f->direct;
    }
    if (any_direct && ring && depth != 0U) {
        if (auto fetcher = core::DirectRowFetcher::make(depth)) {
            ring_ = std::make_unique<RingState>();
            ring_->fetcher = std::move(fetcher);
        }
    }
    const bool all_ring = direct_ && ring_ && ring_->fetcher && ring_->fetcher->usable();
    thread_count_ = threads;
    // Avoid spawning idle worker threads (and their per-thread page buffers) when io_uring is active on every file;
    // workers are still lazily spawned if a non-ring fallback read is ever needed.
    if (!all_ring) ensure_workers();
}

void RowReader::ensure_workers() {
    if (!threads_.empty()) return;
    threads_.reserve(thread_count_);
    for (unsigned i = 0; i < thread_count_; ++i) threads_.emplace_back([this] { worker(); });
}

RowReader::~RowReader() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    wake_.notify_all();
    for (auto& t : threads_) t.join();
    if (cache_) {
        const auto s = stats();
        std::fprintf(stderr, "engram_payload_cache requests=%llu hits=%llu misses=%llu duplicates=%llu hit_bytes=%llu duplicate_bytes=%llu read_bytes=%llu output_bytes=%llu capacity=%llu entries=%llu storage_bytes=%llu evictions=%llu committed=%llu discarded_spec=%llu\n",
                     static_cast<unsigned long long>(s.requests), static_cast<unsigned long long>(s.payload_hits),
                     static_cast<unsigned long long>(s.payload_misses), static_cast<unsigned long long>(s.batch_duplicates),
                     static_cast<unsigned long long>(s.payload_hit_bytes), static_cast<unsigned long long>(s.duplicate_bytes),
                     static_cast<unsigned long long>(s.page_bytes), static_cast<unsigned long long>(s.output_bytes),
                     static_cast<unsigned long long>(s.cache_capacity), static_cast<unsigned long long>(s.cache_entries),
                     static_cast<unsigned long long>(s.cache_storage_bytes), static_cast<unsigned long long>(s.cache_evictions),
                     static_cast<unsigned long long>(s.committed_inserts), static_cast<unsigned long long>(s.discarded_spec_misses));
    }
    ring_.reset();
    files_.clear();
}

bool RowReader::ring_io() const {
    std::lock_guard<std::mutex> lock(read_mutex_);
    return direct_ && ring_ && ring_->fetcher && ring_->fetcher->usable();
}

std::size_t RowReader::worker_threads() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return threads_.size();
}

void RowReader::write_decoded_row(const std::uint8_t* disk_src, std::uint8_t* out_dst) const {
    if (!cache_i8_bf16_) {
        std::memcpy(out_dst, disk_src, output_row_bytes_);
        return;
    }
    encode_bf16_row_to_i8_bf16(std::span<const std::uint8_t>(disk_src, row_bytes_),
                               std::span<std::uint8_t>(out_dst, output_row_bytes_),
                               row_bytes_ / 2U);
}

void RowReader::read_one(const RowRequest& r, std::uint8_t* out, std::uint8_t* page) {
    if (r.table >= tables_.size() || r.row >= tables_[r.table].rows) throw std::out_of_range("Engram row out of range");
    const OpenFile& f = *files_[table_file_[r.table]];
    const std::uint64_t offset = tables_[r.table].file_offset + r.row * row_bytes_;
    if (!f.direct) {
        std::uint8_t* const dst = cache_i8_bf16_ ? page : out;
        std::size_t got = 0;
        while (got < row_bytes_) {
            const auto n = read_at(f.fd, dst + got, row_bytes_ - got, offset + got);
            if (n <= 0) throw std::runtime_error("Engram row read failed");
            got += static_cast<std::size_t>(n);
        }
        if (cache_i8_bf16_) write_decoded_row(page, out);
        page_reads_.fetch_add(1, std::memory_order_relaxed);
        page_bytes_.fetch_add(row_bytes_, std::memory_order_relaxed);
        return;
    }
    const std::uint64_t first = offset & ~(page_size - 1);
    const std::uint64_t last = (offset + row_bytes_ + page_size - 1) & ~(page_size - 1);
    const std::size_t length = static_cast<std::size_t>(last - first);  // one or two pages
    // Safetensors shards need not end on a 4 KiB page boundary; direct I/O on the final page legitimately
    // returns (file_bytes - first) < length up to EOF while still covering [offset, offset + row_bytes_).
    const std::size_t expected = static_cast<std::size_t>(std::min<std::uint64_t>(last, f.file_bytes) - first);
    std::size_t got = 0;
    while (got < expected) {
        const auto n = read_at(f.fd, page + got, length - got, first + got);
        if (n <= 0) throw std::runtime_error("Engram row direct read failed");
        got += static_cast<std::size_t>(n);
        if (got < expected && (got % page_size) != 0U) {
            throw std::runtime_error("Engram direct read returned a partial page");
        }
    }
    if (first + got < offset + row_bytes_) {
        throw std::runtime_error("Engram direct read truncated before row end");
    }
    write_decoded_row(page + (offset - first), out);
    page_reads_.fetch_add(1, std::memory_order_relaxed);
    page_bytes_.fetch_add(got, std::memory_order_relaxed);
}

void RowReader::worker() {
    auto* page = alloc_pages(2 * page_size);
    if (page == nullptr) std::abort();
    std::uint64_t seen = 0;
    for (;;) {
        std::span<const RowRequest> batch;
        std::uint8_t* out = nullptr;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            // A late worker must not capture an already completed, empty batch: its next_
            // fetch could otherwise consume an index after the caller starts a new batch.
            wake_.wait(lock, [&] { return stop_ || (generation_ != seen && !batch_.empty()); });
            if (stop_) break;
            seen = generation_;
            batch = batch_;
            out = out_;
            ++active_;
        }
        std::size_t done = 0;
        std::string error;
        for (;;) {
            const std::size_t i = next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= batch.size()) break;
            try {
                const auto dest = destinations_.empty() ? i : destinations_[i];
                read_one(batch[i], out + dest * output_row_bytes_, page);
            } catch (const std::exception& e) {
                if (error.empty()) error = e.what();
            }
            ++done;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            finished_ += done;
            --active_;
            if (!error.empty() && !failed_) { failed_ = true; error_ = error; }
        }
        done_.notify_all();
    }
    free_pages(page);
}

void RowReader::read(std::span<const RowRequest> requests, std::span<std::uint8_t> out) {
    read_impl(requests, out, false, 1U, 0U);
}

void RowReader::read_speculative(std::span<const RowRequest> requests, std::span<std::uint8_t> out,
                                 std::size_t token_stride, std::uint32_t token_base) {
    require(token_stride != 0U, "Engram speculative token stride");
    read_impl(requests, out, true, token_stride, token_base);
}

void RowReader::read_impl(std::span<const RowRequest> requests, std::span<std::uint8_t> out,
                          bool speculative, std::size_t token_stride, std::uint32_t token_base) {
    std::lock_guard<std::mutex> caller(read_mutex_);
    require(out.size() == requests.size() * output_row_bytes_, "Engram read output size");
    if (requests.empty()) return;
    const auto start = std::chrono::steady_clock::now();
    std::vector<RowRequest> misses;
    std::vector<std::size_t> destinations, canonical;
    std::uint64_t hits = 0, duplicates = 0;
    if (cache_) {
        std::unordered_map<std::uint64_t, std::size_t> seen;
        seen.reserve(requests.size());
        canonical.resize(requests.size());
        // Validate before consulting the cache or waking workers, including cached table aliases.
        for (const auto& r : requests)
            if (r.table >= tables_.size() || r.row >= tables_[r.table].rows) throw std::out_of_range("Engram row out of range");
        for (std::size_t i = 0; i < requests.size(); ++i) {
            const auto& r = requests[i];
            const std::uint64_t key = make_cache_key(table_file_[r.table], tables_[r.table].file_offset + r.row * row_bytes_);
            const auto [it, unique] = seen.emplace(key, i);
            canonical[i] = it->second;
            if (!unique) { ++duplicates; continue; }
            if (cache_->get(key, out.data() + i * output_row_bytes_)) ++hits;
            else { misses.push_back(r); destinations.push_back(i); }
        }
    }
    const std::span<const RowRequest> todo = cache_ ? std::span<const RowRequest>(misses) : requests;
    bool fetched = false;
    if (!todo.empty()) {
        bool can_ring = ring_ && ring_->fetcher && ring_->fetcher->usable();
        for (std::size_t i = 0; i < todo.size(); ++i) {
            const auto& r = todo[i];
            if (r.table >= tables_.size() || r.row >= tables_[r.table].rows) throw std::out_of_range("Engram row out of range");
            if (can_ring && !files_[table_file_[r.table]]->direct) can_ring = false;
        }
        if (can_ring) {
            auto& rows = ring_->rows;
            rows.resize(todo.size());
            for (std::size_t i = 0; i < todo.size(); ++i) {
                const auto& r = todo[i];
                const std::uint32_t fi = table_file_[r.table];
                rows[i] = {tables_[r.table].file_offset + r.row * row_bytes_,
                           static_cast<std::uint32_t>(row_bytes_), files_[fi]->fd};
            }
            core::RowFetchStats fs;
            try {
                ring_->fetcher->fetch(rows, [&](std::uint32_t i, const std::uint8_t* p) {
                    write_decoded_row(p, out.data() + (destinations.empty() ? i : destinations[i]) * output_row_bytes_);
                }, &fs);
            } catch (const std::runtime_error& e) {
                throw std::runtime_error(std::string("Engram batch read failed: ") + e.what());
            }
            page_reads_.fetch_add(fs.rows, std::memory_order_relaxed);
            page_bytes_.fetch_add(fs.read_bytes, std::memory_order_relaxed);
            fetched = true;
        }
    }
    std::unique_lock<std::mutex> lock(mutex_);
    batch_ = fetched ? std::span<const RowRequest>() : todo;
    destinations_ = destinations;
    out_ = out.data();
    finished_ = 0;
    failed_ = false;
    error_.clear();
    next_.store(0, std::memory_order_relaxed);
    if (!batch_.empty()) {
        ensure_workers();
        ++generation_;
        wake_.notify_all();
    }
    // Every request is counted once, and no worker may still hold this batch when read() returns.
    done_.wait(lock, [&] { return finished_ == batch_.size() && active_ == 0; });
    batch_ = {};
    destinations_ = {};
    out_ = nullptr;
    if (failed_) throw std::runtime_error("Engram batch read failed: " + error_);
    if (cache_) {
        if (!speculative) {
            for (std::size_t j = 0; j < misses.size(); ++j) {
                const auto& r = misses[j];
                const std::uint64_t key = make_cache_key(table_file_[r.table], tables_[r.table].file_offset + r.row * row_bytes_);
                if (cache_->put(key, out.data() + destinations[j] * output_row_bytes_, false)) ++stats_.committed_inserts;
            }
        } else {
            constexpr std::size_t kMaxStagedMisses = 65536U;
            staged_misses_.reserve(std::min(kMaxStagedMisses, staged_misses_.size() + misses.size()));
            for (std::size_t j = 0; j < misses.size(); ++j) {
                if (staged_misses_.size() >= kMaxStagedMisses) {
                    ++stats_.discarded_spec_misses;
                    continue;
                }
                const auto& r = misses[j];
                const std::size_t dest = destinations[j];
                const std::uint64_t key = make_cache_key(table_file_[r.table], tables_[r.table].file_offset + r.row * row_bytes_);
                const std::uint32_t tok_idx = token_base + static_cast<std::uint32_t>(dest / token_stride);
                const std::uint32_t col_idx = static_cast<std::uint32_t>(dest % token_stride);
                const std::size_t pay_off = staged_payload_.size();
                const std::uint8_t* src = out.data() + dest * output_row_bytes_;
                staged_payload_.insert(staged_payload_.end(), src, src + output_row_bytes_);
                staged_misses_.push_back(StagedMiss{key, tok_idx, col_idx, pay_off});
            }
        }
        for (std::size_t i = 0; i < requests.size(); ++i)
            if (canonical[i] != i) std::memcpy(out.data() + i * output_row_bytes_, out.data() + canonical[i] * output_row_bytes_, output_row_bytes_);
    }
    stats_.requests += requests.size();
    stats_.payload_hits += hits;
    stats_.payload_misses += misses.size();
    stats_.batch_duplicates += duplicates;
    ++stats_.batches;
    stats_.output_bytes += out.size();
    stats_.busy_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void RowReader::commit_speculative(std::uint32_t kept_tokens, std::uint32_t hot_prefix_cols) {
    std::lock_guard<std::mutex> caller(read_mutex_);
    if (!cache_) {
        staged_misses_.clear();
        staged_payload_.clear();
        return;
    }
    for (const auto& m : staged_misses_) {
        if (m.token_index < kept_tokens) {
            const bool hot = m.column_index < hot_prefix_cols;
            if (cache_->put(m.key, staged_payload_.data() + m.payload_offset, hot)) ++stats_.committed_inserts;
        } else {
            ++stats_.discarded_spec_misses;
        }
    }
    staged_misses_.clear();
    staged_payload_.clear();
}

void RowReader::commit_speculative_mask(std::span<const std::uint8_t> keep_token, std::uint32_t hot_prefix_cols) {
    std::lock_guard<std::mutex> caller(read_mutex_);
    if (!cache_) {
        staged_misses_.clear();
        staged_payload_.clear();
        return;
    }
    for (const auto& m : staged_misses_) {
        if (m.token_index < keep_token.size() && keep_token[m.token_index] != 0U) {
            const bool hot = m.column_index < hot_prefix_cols;
            if (cache_->put(m.key, staged_payload_.data() + m.payload_offset, hot)) ++stats_.committed_inserts;
        } else {
            ++stats_.discarded_spec_misses;
        }
    }
    staged_misses_.clear();
    staged_payload_.clear();
}

void RowReader::discard_speculative() {
    std::lock_guard<std::mutex> caller(read_mutex_);
    stats_.discarded_spec_misses += staged_misses_.size();
    staged_misses_.clear();
    staged_payload_.clear();
}

bool RowReader::payload_cache() const noexcept { return cache_ && !cache_->entries.empty(); }

ReaderStats RowReader::stats() const {
    std::lock_guard<std::mutex> caller(read_mutex_);
    auto s = stats_;
    s.page_reads = page_reads_.load();
    s.page_bytes = page_bytes_.load();
    s.payload_hit_bytes = s.payload_hits * output_row_bytes_;
    s.duplicate_bytes = s.batch_duplicates * output_row_bytes_;
    s.staged_spec_misses = staged_misses_.size();
    if (cache_) {
        s.cache_capacity = cache_->entries.size();
        s.cache_entries = cache_->used;
        s.cache_storage_bytes = cache_->entries.size() * PayloadCache::entry_bytes(output_row_bytes_) + cache_->index.size() * sizeof(std::uint32_t);
        s.cache_evictions = cache_->evictions;
    }
    return s;
}

std::uint64_t available_host_memory_bytes() noexcept {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (::GlobalMemoryStatusEx(&ms)) return static_cast<std::uint64_t>(ms.ullAvailPhys);
    return 0U;
#else
    std::ifstream info("/proc/meminfo");
    std::string key, unit;
    std::uint64_t kib = 0;
    while (info >> key >> kib >> unit) {
        if (key == "MemAvailable:") return kib * 1024ULL;
    }
    return 0U;
#endif
}

std::uint64_t compute_payload_cache_budget(std::uint64_t available_bytes, std::uint64_t default_mib,
                                           const PayloadCacheBudgetPolicy& policy) noexcept {
    if (default_mib == 0U) return 0U;
    const std::uint64_t default_bytes = default_mib << 20U;
    if (available_bytes == 0U) return default_bytes;
    const std::uint64_t fallback = std::min<std::uint64_t>(available_bytes / 64ULL, default_bytes);
    if (available_bytes <= policy.headroom_bytes) return fallback;
    const std::uint64_t usable = available_bytes - policy.headroom_bytes;
    const double frac = std::clamp(policy.free_fraction, 0.0, 1.0);
    const auto scaled = static_cast<std::uint64_t>(static_cast<double>(available_bytes) * frac);
    const std::uint64_t cap = std::min<std::uint64_t>(policy.max_bytes, usable);
    const std::uint64_t floor = std::min<std::uint64_t>(policy.min_bytes, cap);
    return std::max<std::uint64_t>(fallback, std::clamp(scaled, floor, cap));
}

std::uint64_t default_payload_cache_budget(std::uint64_t default_mib) {
    constexpr std::uint64_t kMaxOverrideMib = 65536U;  // 64 GiB explicit override cap
    const std::uint64_t available = available_host_memory_bytes();
    const std::uint64_t auto_bytes = compute_payload_cache_budget(available, default_mib);
    const std::uint64_t auto_mib = auto_bytes >> 20U;
    const char* primary_raw = ::strix::envcfg::lookup_unrecorded("STRIX_ENGRAM_PAYLOAD_CACHE_MIB");
    const bool has_primary = primary_raw != nullptr && primary_raw[0] != '\0';
    const char* alias_raw = ::strix::envcfg::lookup_unrecorded("STRIX_ENGRAM_CACHE_MIB");
    const bool has_alias = !has_primary && alias_raw != nullptr && alias_raw[0] != '\0';
    if (has_primary || has_alias) {
        const char* env_name = has_primary ? "STRIX_ENGRAM_PAYLOAD_CACHE_MIB" : "STRIX_ENGRAM_CACHE_MIB";
        const auto mib = ::strix::envcfg::number<std::uint64_t>(env_name, auto_mib, 0U, kMaxOverrideMib);
        if (mib == 0U) return 0U;
        const std::uint64_t requested = mib << 20U;
        return available != 0U ? std::min<std::uint64_t>(requested, available) : requested;
    }
    (void)::strix::envcfg::number<std::uint64_t>("STRIX_ENGRAM_PAYLOAD_CACHE_MIB", auto_mib, 0U, kMaxOverrideMib);
    return auto_bytes;
}

bool cache_i8_bf16_enabled() {
    return ::strix::envcfg::strict_flag("STRIX_ENGRAM_CACHE_I8", false);
}

} // namespace strix::engram
