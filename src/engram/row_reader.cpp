#include "strix/engram/row_reader.hpp"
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
// Native Windows: the descriptor wraps a file handle opened with CreateFileW; FILE_FLAG_NO_BUFFERING is the
// O_DIRECT analogue (offsets, lengths and buffers page aligned, as the direct path reads whole pages), and
// ReadFile with an OVERLAPPED offset on a synchronous handle is a positional read like pread.
int open_rows_file(const std::filesystem::path& file, bool direct) {
    const DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | (direct ? FILE_FLAG_NO_BUFFERING : 0U);
    const HANDLE h = ::CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE) return -1;
    const int fd = ::_open_osfhandle(reinterpret_cast<intptr_t>(h), _O_RDONLY | _O_BINARY);
    if (fd < 0) ::CloseHandle(h);
    return fd;
}
long long read_at(int fd, std::uint8_t* out, std::size_t bytes, std::uint64_t offset) {
    OVERLAPPED at{};
    at.Offset = static_cast<DWORD>(offset & 0xffffffffU);
    at.OffsetHigh = static_cast<DWORD>(offset >> 32U);
    DWORD got = 0;
    const auto handle = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
    if (!::ReadFile(handle, out, static_cast<DWORD>(bytes), &got, &at)) return -1;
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
    std::unique_ptr<core::DirectRowFetcher> fetcher;
    OpenFile() = default;
    ~OpenFile() {
        fetcher.reset();
        if (fd >= 0) close_fd(fd);
    }
    OpenFile(const OpenFile&) = delete;
    OpenFile& operator=(const OpenFile&) = delete;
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
    std::size_t row_bytes = 0;
    std::vector<Entry> entries;
    std::vector<std::uint8_t> payload;  // [slot][row_bytes]
    std::vector<std::uint32_t> index;  // slot + 1; zero = empty
    std::size_t used = 0, hand = 0;
    std::uint64_t evictions = 0;

    // Budgeted bytes of one entry: offset, payload and flag, 8-byte aligned (a {u64, row, bool} record).
    static std::size_t entry_bytes(std::size_t row) { return (sizeof(std::uint64_t) + row + 1U + 7U) & ~std::size_t{7}; }
    std::uint8_t* bytes(std::size_t slot) { return payload.data() + slot * row_bytes; }

    PayloadCache(std::uint64_t budget, std::size_t row) : row_bytes(row) {
        // At most four index words per entry after rounding the table up to a power of two.
        const std::size_t capacity = static_cast<std::size_t>(std::min<std::uint64_t>(budget / (entry_bytes(row) + 16U), 1U << 25U));
        if (capacity == 0) return;
        std::size_t size = 1;
        while (size < 2U * capacity) size *= 2U;
        entries.resize(capacity);
        payload.resize(capacity * row);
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
    void put(std::uint64_t offset, const std::uint8_t* src) {
        if (entries.empty()) return;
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
        e.offset = offset; e.referenced = true;
        std::memcpy(bytes(slot), src, row_bytes);
        std::size_t p = bucket(offset);
        while (index[p] != 0U) p = (p + 1U) & (index.size() - 1U);
        index[p] = static_cast<std::uint32_t>(slot + 1U);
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
    if (payload_cache_bytes != 0U) {
        try { cache_ = std::make_unique<PayloadCache>(payload_cache_bytes, row_bytes_); }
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
        if (of->direct && ring && depth != 0U) of->fetcher = core::DirectRowFetcher::make(of->fd, depth);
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
    bool all_ring = !files_.empty();
    for (const auto& f : files_) {
        direct_ = direct_ && f->direct;
        all_ring = all_ring && f->fetcher && f->fetcher->usable();
    }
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
        std::fprintf(stderr, "engram_payload_cache requests=%llu hits=%llu misses=%llu duplicates=%llu hit_bytes=%llu duplicate_bytes=%llu read_bytes=%llu output_bytes=%llu capacity=%llu entries=%llu storage_bytes=%llu evictions=%llu\n",
                     static_cast<unsigned long long>(s.requests), static_cast<unsigned long long>(s.payload_hits),
                     static_cast<unsigned long long>(s.payload_misses), static_cast<unsigned long long>(s.batch_duplicates),
                     static_cast<unsigned long long>(s.payload_hit_bytes), static_cast<unsigned long long>(s.duplicate_bytes),
                     static_cast<unsigned long long>(s.page_bytes), static_cast<unsigned long long>(s.output_bytes),
                     static_cast<unsigned long long>(s.cache_capacity), static_cast<unsigned long long>(s.cache_entries),
                     static_cast<unsigned long long>(s.cache_storage_bytes), static_cast<unsigned long long>(s.cache_evictions));
    }
    files_.clear();
}

bool RowReader::ring_io() const {
    std::lock_guard<std::mutex> lock(read_mutex_);
    if (files_.empty()) return false;
    for (const auto& f : files_)
        if (!f->fetcher || !f->fetcher->usable()) return false;
    return true;
}

std::size_t RowReader::worker_threads() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return threads_.size();
}

void RowReader::read_one(const RowRequest& r, std::uint8_t* out, std::uint8_t* page) {
    if (r.table >= tables_.size() || r.row >= tables_[r.table].rows) throw std::out_of_range("Engram row out of range");
    const OpenFile& f = *files_[table_file_[r.table]];
    const std::uint64_t offset = tables_[r.table].file_offset + r.row * row_bytes_;
    if (!f.direct) {
        std::size_t got = 0;
        while (got < row_bytes_) {
            const auto n = read_at(f.fd, out + got, row_bytes_ - got, offset + got);
            if (n <= 0) throw std::runtime_error("Engram row read failed");
            got += static_cast<std::size_t>(n);
        }
        page_reads_.fetch_add(1, std::memory_order_relaxed);
        page_bytes_.fetch_add(row_bytes_, std::memory_order_relaxed);
        return;
    }
    const std::uint64_t first = offset & ~(page_size - 1);
    const std::uint64_t last = (offset + row_bytes_ + page_size - 1) & ~(page_size - 1);
    const std::size_t length = static_cast<std::size_t>(last - first);  // one or two pages
    std::size_t got = 0;
    while (got < length) {
        const auto n = read_at(f.fd, page + got, length - got, first + got);
        if (n <= 0) throw std::runtime_error("Engram row direct read failed");
        got += static_cast<std::size_t>(n);
        if (got % page_size) throw std::runtime_error("Engram direct read returned a partial page");
    }
    std::memcpy(out, page + (offset - first), row_bytes_);
    page_reads_.fetch_add(1, std::memory_order_relaxed);
    page_bytes_.fetch_add(length, std::memory_order_relaxed);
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
                read_one(batch[i], out + dest * row_bytes_, page);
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
    std::lock_guard<std::mutex> caller(read_mutex_);
    require(out.size() == requests.size() * row_bytes_, "Engram read output size");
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
            if (cache_->get(key, out.data() + i * row_bytes_)) ++hits;
            else { misses.push_back(r); destinations.push_back(i); }
        }
    }
    const std::span<const RowRequest> todo = cache_ ? std::span<const RowRequest>(misses) : requests;
    bool fetched = false;
    if (!todo.empty()) {
        bool all_ring = true;
        bool single_file = true;
        std::uint32_t first_fi = 0U;
        for (std::size_t i = 0; i < todo.size(); ++i) {
            const auto& r = todo[i];
            if (r.table >= tables_.size() || r.row >= tables_[r.table].rows) throw std::out_of_range("Engram row out of range");
            const std::uint32_t fi = table_file_[r.table];
            if (i == 0U) first_fi = fi;
            else if (fi != first_fi) single_file = false;
            if (!files_[fi]->fetcher || !files_[fi]->fetcher->usable()) all_ring = false;
        }
        if (all_ring) {
            if (single_file) {
                std::vector<core::RowFetch> rows(todo.size());
                for (std::size_t i = 0; i < todo.size(); ++i) {
                    const auto& r = todo[i];
                    rows[i] = {tables_[r.table].file_offset + r.row * row_bytes_, static_cast<std::uint32_t>(row_bytes_)};
                }
                core::RowFetchStats fs;
                try {
                    files_[first_fi]->fetcher->fetch(rows, [&](std::uint32_t i, const std::uint8_t* p) {
                        std::memcpy(out.data() + (destinations.empty() ? i : destinations[i]) * row_bytes_, p, row_bytes_);
                    }, &fs);
                } catch (const std::runtime_error& e) {
                    throw std::runtime_error(std::string("Engram batch read failed: ") + e.what());
                }
                page_reads_.fetch_add(fs.rows, std::memory_order_relaxed);
                page_bytes_.fetch_add(fs.read_bytes, std::memory_order_relaxed);
            } else {
                for (std::size_t fi = 0; fi < files_.size(); ++fi) {
                    std::vector<core::RowFetch> rows;
                    std::vector<std::size_t> dests;
                    for (std::size_t i = 0; i < todo.size(); ++i) {
                        const auto& r = todo[i];
                        if (table_file_[r.table] != fi) continue;
                        rows.push_back({tables_[r.table].file_offset + r.row * row_bytes_, static_cast<std::uint32_t>(row_bytes_)});
                        dests.push_back(destinations.empty() ? i : destinations[i]);
                    }
                    if (rows.empty()) continue;
                    core::RowFetchStats fs;
                    try {
                        files_[fi]->fetcher->fetch(rows, [&](std::uint32_t j, const std::uint8_t* p) {
                            std::memcpy(out.data() + dests[j] * row_bytes_, p, row_bytes_);
                        }, &fs);
                    } catch (const std::runtime_error& e) {
                        throw std::runtime_error(std::string("Engram batch read failed: ") + e.what());
                    }
                    page_reads_.fetch_add(fs.rows, std::memory_order_relaxed);
                    page_bytes_.fetch_add(fs.read_bytes, std::memory_order_relaxed);
                }
            }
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
        for (std::size_t j = 0; j < misses.size(); ++j) {
            const auto& r = misses[j];
            cache_->put(make_cache_key(table_file_[r.table], tables_[r.table].file_offset + r.row * row_bytes_),
                        out.data() + destinations[j] * row_bytes_);
        }
        for (std::size_t i = 0; i < requests.size(); ++i)
            if (canonical[i] != i) std::memcpy(out.data() + i * row_bytes_, out.data() + canonical[i] * row_bytes_, row_bytes_);
    }
    stats_.requests += requests.size();
    stats_.payload_hits += hits;
    stats_.payload_misses += misses.size();
    stats_.batch_duplicates += duplicates;
    ++stats_.batches;
    stats_.output_bytes += out.size();
    stats_.busy_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

bool RowReader::payload_cache() const noexcept { return cache_ && !cache_->entries.empty(); }

ReaderStats RowReader::stats() const {
    std::lock_guard<std::mutex> caller(read_mutex_);
    auto s = stats_;
    s.page_reads = page_reads_.load();
    s.page_bytes = page_bytes_.load();
    s.payload_hit_bytes = s.payload_hits * row_bytes_;
    s.duplicate_bytes = s.batch_duplicates * row_bytes_;
    if (cache_) {
        s.cache_capacity = cache_->entries.size();
        s.cache_entries = cache_->used;
        s.cache_storage_bytes = cache_->entries.size() * PayloadCache::entry_bytes(row_bytes_) + cache_->index.size() * sizeof(std::uint32_t);
        s.cache_evictions = cache_->evictions;
    }
    return s;
}

std::uint64_t default_payload_cache_budget(std::uint64_t default_mib) {
    const auto mib = ::strix::envcfg::number<std::uint64_t>("STRIX_ENGRAM_PAYLOAD_CACHE_MIB", default_mib, 0U, 8192U);
    if (mib == 0U) return 0U;
    std::uint64_t budget = mib << 20U;
#if !defined(_WIN32)
    std::ifstream info("/proc/meminfo");
    std::string key, unit;
    std::uint64_t kib = 0;
    while (info >> key >> kib >> unit) {
        if (key == "MemAvailable:") {
            budget = std::min<std::uint64_t>(budget, (kib * 1024ULL) / (mib > 2048U ? 1ULL : 64ULL));
            break;
        }
    }
#endif
    return budget;
}

} // namespace strix::engram
