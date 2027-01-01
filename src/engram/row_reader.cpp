#include "strix/engram/row_reader.hpp"
#include "strix/engram/spec.hpp"
#include "strix/env_flags.hpp"
#include "strix/file_snapshot.hpp"
#include "core/direct_row_fetch.hpp"

#include <chrono>
#include <algorithm>
#include <cmath>
#include <fstream>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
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
    // Set bit 0 on hEvent so a fallback read on a handle bound to an IOCP never posts a stale completion packet.
    at.hEvent = reinterpret_cast<HANDLE>(reinterpret_cast<std::uintptr_t>(ev.h) | std::uintptr_t{1});
    DWORD got = 0;
    const auto handle = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
    if (handle == nullptr || handle == INVALID_HANDLE_VALUE) return -1;
    if (!::ReadFile(handle, out, static_cast<DWORD>(bytes), nullptr, &at)) {
        const DWORD err = ::GetLastError();
        if (err == ERROR_HANDLE_EOF) return 0;
        if (err != ERROR_IO_PENDING) return -1;
        if (::WaitForSingleObject(ev.h, INFINITE) != WAIT_OBJECT_0) {
            (void)::CancelIoEx(handle, &at);
            DWORD dummy = 0U;
            unsigned spins = 0U;
            while (!HasOverlappedIoCompleted(&at)) {
                (void)::GetOverlappedResult(handle, &at, &dummy, FALSE);
                if (HasOverlappedIoCompleted(&at)) break;
                if (++spins < 64U) {
                    ::SwitchToThread();
                } else {
                    ::Sleep(1U);
                }
            }
            return -1;
        }
    }
    if (!::GetOverlappedResult(handle, &at, &got, FALSE)) {
        if (::GetLastError() == ERROR_HANDLE_EOF) return static_cast<long long>(got);
        return -1;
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
    int buffered_fd = -1;
    bool direct = false;
    std::uint64_t file_bytes = 0;
    OpenFile() = default;
    ~OpenFile() {
        if (buffered_fd >= 0) close_fd(buffered_fd);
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
        std::uint16_t hits = 0;        // saturating hit counter [0, 65535] inside former 7-byte padding
        std::uint8_t referenced = 0;   // CLOCK second-chance bit (0 or 1)
        std::uint8_t spec_only = 0;    // 1 iff inserted only from a rejected speculative draft (evict first)
    };
    static_assert(sizeof(Entry) == 16U);
    static constexpr std::size_t kMaxCapacity = std::size_t{1} << 29U;  // up to 536M entries (~64+ GiB)
    std::size_t row_bytes = 0;
    std::vector<Entry> entries;
    // Uninitialized payload slab so multi-GiB caches demand-page only slots actually populated.
    std::unique_ptr<std::uint8_t[]> payload;  // [slot][row_bytes]
    std::vector<std::uint32_t> index;  // slot + 1; zero = empty
    std::size_t used = 0, hand = 0;
    std::size_t spec_only_count = 0;
    std::uint64_t evictions = 0;

    // Reusable per-batch flat open-addressed dedupe table & scratch buffers (serialized by RowReader::read_mutex_).
    // Generation-stamped O(1) reset eliminates per-batch heap allocations & memset on hot decode/verify batches.
    struct DedupeSlot {
        std::uint64_t key = 0;
        std::size_t first_idx = 0;
        std::uint32_t gen = 0;
    };
    static constexpr std::size_t kMinDedupeTable = 1024U;
    std::vector<DedupeSlot> dedupe_table;
    std::uint32_t dedupe_gen = 0;
    std::vector<RowRequest> scratch_misses;
    std::vector<std::uint64_t> scratch_miss_keys;
    std::vector<std::size_t> scratch_destinations;
    std::vector<std::size_t> scratch_canonical;

    static std::size_t hash_key(std::uint64_t k) noexcept {
        k ^= k >> 30U; k *= 0xbf58476d1ce4e5b9ULL;
        k ^= k >> 27U; k *= 0x94d049bb133111ebULL;
        k ^= k >> 31U;
        return static_cast<std::size_t>(k);
    }

    void prepare_dedupe(std::size_t n) {
        const std::size_t need = std::max(kMinDedupeTable, n * 2U);
        if (dedupe_table.size() < need) {
            std::size_t sz = kMinDedupeTable;
            while (sz < need) sz <<= 1U;
            dedupe_table.assign(sz, DedupeSlot{});
            dedupe_gen = 0U;
        }
        if (++dedupe_gen == 0U) {
            for (auto& sl : dedupe_table) sl.gen = 0U;
            dedupe_gen = 1U;
        }
        scratch_misses.clear();
        scratch_miss_keys.clear();
        scratch_destinations.clear();
        scratch_canonical.resize(n);
    }

    std::pair<std::size_t, bool> dedupe_insert(std::uint64_t key, std::size_t idx) noexcept {
        const std::size_t mask = dedupe_table.size() - 1U;
        std::size_t p = hash_key(key) & mask;
        const std::uint32_t g = dedupe_gen;
        for (;;) {
            auto& sl = dedupe_table[p];
            if (sl.gen != g) {
                sl.key = key;
                sl.first_idx = idx;
                sl.gen = g;
                return {idx, true};
            }
            if (sl.key == key) {
                return {sl.first_idx, false};
            }
            p = (p + 1U) & mask;
        }
    }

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
        dedupe_table.resize(kMinDedupeTable);
        scratch_misses.reserve(512U);
        scratch_miss_keys.reserve(512U);
        scratch_destinations.reserve(512U);
        scratch_canonical.reserve(512U);
    }
    std::size_t bucket(std::uint64_t offset) const {
        // Mix all offset bits; row-sized strides otherwise leave the low bits unbalanced.
        offset ^= offset >> 30U; offset *= 0xbf58476d1ce4e5b9ULL;
        offset ^= offset >> 27U; offset *= 0x94d049bb133111ebULL;
        offset ^= offset >> 31U;
        return static_cast<std::size_t>(offset) & (index.size() - 1U);
    }
    bool get(std::uint64_t offset, std::uint8_t* out, bool speculative = false) {
        if (entries.empty()) return false;
        std::size_t p = bucket(offset);
        while (index[p] != 0U) {
            auto& e = entries[index[p] - 1U];
            if (e.offset == offset) {
                if (speculative && e.spec_only != 0U) {
                    // Do not promote hits/referenced or clear spec_only on a speculative hit:
                    // a row drafted and rejected repeatedly must stay score == 0 and snapshot-excluded.
                } else {
                    if (e.spec_only != 0U) {
                        e.spec_only = 0U;
                        --spec_only_count;
                    }
                    e.referenced = 1U;
                    e.hits = static_cast<std::uint16_t>(e.hits + static_cast<std::uint16_t>(e.hits < 0xFFFFU));
                }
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
    // Reserves or locates a slot without copying payload; sets inserted = true iff a new entry was allocated.
    std::uint8_t* reserve_slot(std::uint64_t offset, bool initially_referenced, bool& inserted) {
        inserted = false;
        if (entries.empty()) return nullptr;
        const auto mask = index.size() - 1U;
        std::size_t probe = bucket(offset);
        while (index[probe] != 0U) {
            const std::size_t existing_slot = index[probe] - 1U;
            auto& existing = entries[existing_slot];
            if (existing.offset == offset) {
                if (existing.spec_only != 0U) {
                    existing.spec_only = 0U;
                    --spec_only_count;
                }
                existing.referenced = 1U;
                existing.hits =
                    static_cast<std::uint16_t>(existing.hits + static_cast<std::uint16_t>(existing.hits < 0xFFFFU));
                return bytes(existing_slot);
            }
            probe = (probe + 1U) & mask;
        }
        std::size_t slot = used;
        if (used < entries.size()) ++used;
        else {
            bool evicted_spec = false;
            if (spec_only_count != 0U) {
                const std::size_t n = entries.size();
                for (std::size_t step = 0U; step < n; ++step) {
                    const std::size_t cand = (hand + step) % n;
                    if (entries[cand].spec_only != 0U) {
                        slot = cand;
                        hand = (cand + 1U) % n;
                        --spec_only_count;
                        evicted_spec = true;
                        break;
                    }
                }
            }
            if (!evicted_spec) {
                while (entries[hand].referenced != 0U) {
                    entries[hand].referenced = 0U;
                    if (entries[hand].hits > 1U) {
                        entries[hand].hits = static_cast<std::uint16_t>((entries[hand].hits + 1U) >> 1U);
                    }
                    hand = (hand + 1U) % entries.size();
                }
                slot = hand;
                hand = (hand + 1U) % entries.size();
            }
            erase(entries[slot].offset);
            ++evictions;
        }
        auto& e = entries[slot];
        e.offset = offset;
        e.hits = initially_referenced ? 1U : 0U;
        e.referenced = initially_referenced ? 1U : 0U;
        e.spec_only = 0U;
        std::size_t p = bucket(offset);
        while (index[p] != 0U) p = (p + 1U) & mask;
        index[p] = static_cast<std::uint32_t>(slot + 1U);
        inserted = true;
        return bytes(slot);
    }
    // Cold insertion starts with referenced = false (probationary CLOCK) unless initially_referenced is requested.
    // Returns true if a new entry was inserted, false if the key was already present (and promoted to referenced).
    bool put(std::uint64_t offset, const std::uint8_t* src, bool initially_referenced = false) {
        bool inserted = false;
        std::uint8_t* const dst = reserve_slot(offset, initially_referenced, inserted);
        if (inserted && dst != nullptr) {
            std::memcpy(dst, src, row_bytes);
        }
        return inserted;
    }
    // Insert a cold (hits = 0, referenced = 0) entry without ever evicting, and only while occupancy
    // is strictly below 90% of capacity so rejected speculative drafts cannot displace committed rows.
    // Never modifies hits/referenced of an existing entry (preserves snapshot hotness determinism).
    bool put_if_headroom(std::uint64_t offset, const std::uint8_t* src) {
        if (entries.empty()) return false;
        const std::uint64_t cap = static_cast<std::uint64_t>(entries.size());
        if (static_cast<std::uint64_t>(used) * 10ULL >= cap * 9ULL) return false;
        const auto mask = index.size() - 1U;
        std::size_t probe = bucket(offset);
        while (index[probe] != 0U) {
            if (entries[index[probe] - 1U].offset == offset) return false;
            probe = (probe + 1U) & mask;
        }
        const std::size_t slot = used++;
        auto& e = entries[slot];
        e.offset = offset;
        e.hits = 0U;
        e.referenced = 0U;
        e.spec_only = 1U;
        ++spec_only_count;
        index[probe] = static_cast<std::uint32_t>(slot + 1U);
        std::memcpy(bytes(slot), src, row_bytes);
        return true;
    }
    void clear() noexcept {
        std::fill(index.begin(), index.end(), 0U);
        used = 0U;
        hand = 0U;
        spec_only_count = 0U;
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
    require(std::isfinite(options.adaptive_direct.min_misses_per_page) &&
                options.adaptive_direct.min_misses_per_page >= 0.0,
            "Engram adaptive direct policy configuration");
    adaptive_direct_ = options.adaptive_direct;
    cache_i8_bf16_ = options.cache_i8_bf16;
    engram_stats_enabled_ = engram_stats_enabled();
    cache_spec_rejected_ = cache_spec_rejected_enabled();
    disk_row_scale_ = options.disk_row_scale;
    if (options.snapshot.has_value()) {
        snapshot_opts_ = *options.snapshot;
        if (snapshot_opts_.max_bytes == 0ULL) {
            snapshot_opts_.load_path.clear();
            snapshot_opts_.save_path.clear();
        }
    } else {
        snapshot_opts_ = resolve_snapshot_options(payload_cache_bytes);
    }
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
            bool prepared = true;
            for (const auto& f : files_) {
                if (f->direct && !fetcher->prepare_fd(f->fd)) {
                    prepared = false;
                    break;
                }
            }
            if (prepared) {
                ring_ = std::make_unique<RingState>();
                ring_->fetcher = std::move(fetcher);
            }
        }
    }
    const bool all_ring = direct_ && ring_ && ring_->fetcher && ring_->fetcher->usable();
    ring_usable_.store(all_ring, std::memory_order_release);
    thread_count_ = threads;
    // Avoid spawning idle worker threads (and their per-thread page buffers) when io_uring is active on every file;
    // workers are still lazily spawned if a non-ring fallback read is ever needed.
    if (!all_ring) ensure_workers();
    if (cache_ && !snapshot_opts_.load_path.empty() && snapshot_opts_.max_bytes != 0ULL) {
        const auto loaded = load_snapshot_unlocked(snapshot_opts_.load_path, snapshot_opts_.max_bytes);
        if (!loaded.ok && !loaded.missing) {
            std::fprintf(stderr, "engram_hot_snapshot action=ignore path=%s reason=\"%s\"\n",
                         snapshot_opts_.load_path.string().c_str(), loaded.error.c_str());
        }
    }
    publish_stats_locked();
    if (options.async_prefetch && options.async_prefetch_queue_depth != 0U && async_prefetch_enabled()) {
        prefetcher_ = std::make_unique<AsyncPrefetcher>(options.async_prefetch_queue_depth);
    }
}

void RowReader::ensure_workers() {
    if (!threads_.empty()) return;
    threads_.reserve(thread_count_);
    for (unsigned i = 0; i < thread_count_; ++i) threads_.emplace_back([this] { worker(); });
    worker_thread_count_.store(threads_.size(), std::memory_order_release);
}

bool RowReader::ensure_buffered_fds(std::span<const RowRequest> todo) noexcept {
    for (const auto& r : todo) {
        OpenFile& f = *files_[table_file_[r.table]];
        if (!f.direct || f.buffered_fd >= 0) continue;
#if defined(_WIN32)
        f.buffered_fd = open_rows_file(f.path, false);
#else
        f.buffered_fd = ::open(f.path.c_str(), O_RDONLY | O_CLOEXEC);
#endif
        if (f.buffered_fd < 0) return false;
    }
    return true;
}

bool RowReader::classify_buffered_batch(std::span<const RowRequest> todo,
                                        std::span<const std::uint64_t> unique_keys) {
    if (adaptive_direct_.mode != DirectIoMode::adaptive) return false;
    if (todo.size() < adaptive_direct_.min_unique_misses) return false;
    bool any_direct = false;
    for (const auto& r : todo) {
        if (files_[table_file_[r.table]]->direct) {
            any_direct = true;
            break;
        }
    }
    if (!any_direct) return false;

    adaptive_keys_.clear();
    if (!unique_keys.empty()) {
        adaptive_keys_.assign(unique_keys.begin(), unique_keys.end());
    } else {
        adaptive_keys_.reserve(todo.size());
        for (const auto& r : todo) {
            adaptive_keys_.push_back(make_cache_key(table_file_[r.table], offset_of(r)));
        }
    }
    std::sort(adaptive_keys_.begin(), adaptive_keys_.end());
    if (unique_keys.empty()) {
        adaptive_keys_.erase(std::unique(adaptive_keys_.begin(), adaptive_keys_.end()), adaptive_keys_.end());
    }
    const std::size_t unique_misses = adaptive_keys_.size();
    if (unique_misses < adaptive_direct_.min_unique_misses) return false;

    // Keys are sorted by (file_index, offset) and row_bytes_ <= 4096 is constant across all rows,
    // so each row's 4 KiB page span [p0, p1] has non-decreasing endpoints; one linear pass counts
    // the exact number of distinct 4 KiB pages touched by O_DIRECT.
    std::size_t distinct_pages = 0U;
    std::uint32_t prev_fi = 0xFFFFFFFFU;
    std::uint64_t prev_page = 0ULL;
    for (const std::uint64_t key : adaptive_keys_) {
        const std::uint32_t fi = static_cast<std::uint32_t>(key >> 56U);
        const std::uint64_t off = key & 0x00FFFFFFFFFFFFFFULL;
        const std::uint64_t p0 = off >> 12U;
        const std::uint64_t p1 = (off + static_cast<std::uint64_t>(row_bytes_) - 1ULL) >> 12U;
        if (fi != prev_fi) {
            prev_fi = fi;
            ++distinct_pages;
            prev_page = p0;
            if (p1 > prev_page) {
                ++distinct_pages;
                prev_page = p1;
            }
        } else {
            if (p0 > prev_page) {
                ++distinct_pages;
                prev_page = p0;
            }
            if (p1 > prev_page) {
                ++distinct_pages;
                prev_page = p1;
            }
        }
    }
    const AdaptiveBatchMetrics metrics{
        .unique_misses = unique_misses,
        .distinct_pages = distinct_pages,
        .row_bytes = row_bytes_,
    };
    return should_use_buffered_read(adaptive_direct_, metrics);
}

RowReader::~RowReader() {
    if (prefetcher_) {
        prefetcher_->stop();
        prefetcher_.reset();
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    wake_.notify_all();
    for (auto& t : threads_) t.join();
    if (cache_ && !snapshot_opts_.save_path.empty() && snapshot_opts_.max_bytes != 0ULL) {
        const bool clean_same_path = (snapshot_opts_.load_path == snapshot_opts_.save_path) &&
                                     (stats_.snapshot_loaded_entries > 0ULL) &&
                                     (stats_.committed_inserts == 0ULL) &&
                                     (stats_.payload_misses == 0ULL);
        if (!clean_same_path && cache_->used > 0U) {
            const auto saved = save_snapshot_unlocked(snapshot_opts_.save_path, snapshot_opts_.max_bytes);
            if (!saved.ok) {
                std::fprintf(stderr, "engram_hot_snapshot action=save_failed path=%s reason=\"%s\"\n",
                             snapshot_opts_.save_path.string().c_str(), saved.error.c_str());
            }
        }
    }
    if (engram_stats_enabled_) {
        const auto s = stats();
        const double lock_wait_ms = static_cast<double>(s.lock_wait_ns) * 1e-6;
        const double io_ms = static_cast<double>(s.io_ns) * 1e-6;
        const double hit_pct = s.hit_rate() * 100.0;
        std::fprintf(stderr,
                     "engram_stats calls=%llu hits=%llu misses=%llu page_reads=%llu lock_wait_ms=%.3f io_ms=%.3f hit_rate=%.2f%%\n",
                     static_cast<unsigned long long>(s.batches),
                     static_cast<unsigned long long>(s.payload_hits),
                     static_cast<unsigned long long>(s.payload_misses),
                     static_cast<unsigned long long>(s.page_reads),
                     lock_wait_ms, io_ms, hit_pct);
    }
    if (cache_) {
        const auto s = stats();
        std::fprintf(stderr, "engram_payload_cache requests=%llu hits=%llu misses=%llu duplicates=%llu hit_bytes=%llu duplicate_bytes=%llu read_bytes=%llu output_bytes=%llu capacity=%llu entries=%llu storage_bytes=%llu evictions=%llu committed=%llu discarded_spec=%llu snap_loaded=%llu snap_saved=%llu spec_rejected_inserts=%llu\n",
                     static_cast<unsigned long long>(s.requests), static_cast<unsigned long long>(s.payload_hits),
                     static_cast<unsigned long long>(s.payload_misses), static_cast<unsigned long long>(s.batch_duplicates),
                     static_cast<unsigned long long>(s.payload_hit_bytes), static_cast<unsigned long long>(s.duplicate_bytes),
                     static_cast<unsigned long long>(s.page_bytes), static_cast<unsigned long long>(s.output_bytes),
                     static_cast<unsigned long long>(s.cache_capacity), static_cast<unsigned long long>(s.cache_entries),
                     static_cast<unsigned long long>(s.cache_storage_bytes), static_cast<unsigned long long>(s.cache_evictions),
                     static_cast<unsigned long long>(s.committed_inserts), static_cast<unsigned long long>(s.discarded_spec_misses),
                     static_cast<unsigned long long>(s.snapshot_loaded_entries), static_cast<unsigned long long>(s.snapshot_saved_entries),
                     static_cast<unsigned long long>(s.spec_rejected_inserts));
    }
    ring_.reset();
    files_.clear();
}

bool RowReader::ring_io() const {
    return ring_usable_.load(std::memory_order_acquire);
}

std::size_t RowReader::worker_threads() const {
    return worker_thread_count_.load(std::memory_order_acquire);
}

void RowReader::publish_stats_locked() noexcept {
    ReaderStats s = stats_;
    s.payload_hit_bytes = s.payload_hits * output_row_bytes_;
    s.duplicate_bytes = s.batch_duplicates * output_row_bytes_;
    s.staged_spec_misses = staged_misses_.size();
    if (cache_) {
        s.cache_capacity = cache_->entries.size();
        s.cache_entries = cache_->used;
        s.cache_storage_bytes = cache_->entries.size() * PayloadCache::entry_bytes(output_row_bytes_) +
                                cache_->index.size() * sizeof(std::uint32_t);
        s.cache_evictions = cache_->evictions;
    }
    std::lock_guard<std::mutex> lock(stats_mutex_);
    published_stats_ = s;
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

void RowReader::read_one(const RowRequest& r, std::uint8_t* out, std::uint8_t* page, bool force_buffered) {
    if (r.table >= tables_.size() || r.row >= tables_[r.table].rows) throw std::out_of_range("Engram row out of range");
    const OpenFile& f = *files_[table_file_[r.table]];
    const std::uint64_t offset = tables_[r.table].file_offset + r.row * row_bytes_;
    const bool use_direct = f.direct && !(force_buffered && f.buffered_fd >= 0);
    if (!use_direct) {
        const int fd = f.direct ? f.buffered_fd : f.fd;
        std::uint8_t* const dst = cache_i8_bf16_ ? page : out;
        std::size_t got = 0;
        while (got < row_bytes_) {
            const auto n = read_at(fd, dst + got, row_bytes_ - got, offset + got);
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
        bool buffered = false;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            // A late worker must not capture an already completed, empty batch: its next_
            // fetch could otherwise consume an index after the caller starts a new batch.
            wake_.wait(lock, [&] { return stop_ || (generation_ != seen && !batch_.empty()); });
            if (stop_) break;
            seen = generation_;
            batch = batch_;
            out = out_;
            buffered = batch_buffered_;
            ++active_;
        }
        std::size_t done = 0;
        std::string error;
        for (;;) {
            const std::size_t i = next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= batch.size()) break;
            try {
                const auto dest = destinations_.empty() ? i : destinations_[i];
                read_one(batch[i], out + dest * output_row_bytes_, page, buffered);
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
    read_impl(requests, out, false, 1U, 0U, {});
}

void RowReader::read_speculative(std::span<const RowRequest> requests, std::span<std::uint8_t> out,
                                 std::size_t token_stride, std::uint32_t token_base) {
    require(token_stride != 0U, "Engram speculative token stride");
    read_impl(requests, out, true, token_stride, token_base, {});
}

void RowReader::read_speculative(std::span<const RowRequest> requests, std::span<std::uint8_t> out,
                                 std::size_t token_stride, std::span<const std::uint32_t> token_indices) {
    require(token_stride != 0U, "Engram speculative token stride");
    if (!requests.empty()) {
        const std::size_t need_tokens = ((requests.size() - 1U) / token_stride) + 1U;
        require(token_indices.size() >= need_tokens, "Engram speculative token_indices too short");
    }
    read_impl(requests, out, true, token_stride, 0U, token_indices);
}

void RowReader::read_impl(std::span<const RowRequest> requests, std::span<std::uint8_t> out,
                          bool speculative, std::size_t token_stride, std::uint32_t token_base,
                          std::span<const std::uint32_t> token_indices) {
    std::uint64_t lock_wait_ns = 0ULL;
    std::unique_lock<std::mutex> caller(read_mutex_, std::defer_lock);
    if (engram_stats_enabled_) {
        if (!caller.try_lock()) {
            const auto t_lock = std::chrono::steady_clock::now();
            caller.lock();
            lock_wait_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t_lock).count());
        }
    } else {
        caller.lock();
    }
    require(out.size() == requests.size() * output_row_bytes_, "Engram read output size");
    if (speculative && !token_indices.empty()) {
        const std::size_t need_tokens = requests.empty() ? 0U : (((requests.size() - 1U) / token_stride) + 1U);
        require(token_indices.size() >= need_tokens, "Engram speculative token_indices too short");
    }
    if (requests.empty()) return;
    const auto start = std::chrono::steady_clock::now();
    std::uint64_t hits = 0, duplicates = 0;
    std::span<const RowRequest> todo = requests;
    std::span<const std::size_t> dest_span{};
    if (cache_) {
        // Validate before consulting the cache or waking workers, including cached table aliases.
        for (const auto& r : requests)
            if (r.table >= tables_.size() || r.row >= tables_[r.table].rows) throw std::out_of_range("Engram row out of range");
        cache_->prepare_dedupe(requests.size());
        auto& misses = cache_->scratch_misses;
        auto& miss_keys = cache_->scratch_miss_keys;
        auto& destinations = cache_->scratch_destinations;
        auto& canonical = cache_->scratch_canonical;
        for (std::size_t i = 0; i < requests.size(); ++i) {
            const auto& r = requests[i];
            const std::uint64_t key = make_cache_key(table_file_[r.table], tables_[r.table].file_offset + r.row * row_bytes_);
            const auto [first_idx, unique] = cache_->dedupe_insert(key, i);
            canonical[i] = first_idx;
            if (!unique) { ++duplicates; continue; }
            if (cache_->get(key, out.data() + i * output_row_bytes_, speculative)) ++hits;
            else { misses.push_back(r); miss_keys.push_back(key); destinations.push_back(i); }
        }
        todo = std::span<const RowRequest>(misses);
        dest_span = std::span<const std::size_t>(destinations);
    }
    constexpr std::size_t kMaxStagedMisses = 65536U;
    bool fetched = false;
    bool ring_cache_handled = false;
    bool use_buffered = false;
    bool batch_has_direct = false;
    std::uint64_t io_ns = 0ULL;
    if (!todo.empty()) {
        bool can_ring = ring_ && ring_->fetcher && ring_->fetcher->usable();
        for (std::size_t i = 0; i < todo.size(); ++i) {
            const auto& r = todo[i];
            if (r.table >= tables_.size() || r.row >= tables_[r.table].rows) throw std::out_of_range("Engram row out of range");
            const bool f_direct = files_[table_file_[r.table]]->direct;
            batch_has_direct = batch_has_direct || f_direct;
            if (can_ring && !f_direct) can_ring = false;
        }
        if (batch_has_direct && adaptive_direct_.mode == DirectIoMode::adaptive) {
            const std::span<const std::uint64_t> unique_keys =
                cache_ ? std::span<const std::uint64_t>(cache_->scratch_miss_keys)
                       : std::span<const std::uint64_t>{};
            if (classify_buffered_batch(todo, unique_keys) && ensure_buffered_fds(todo)) {
                use_buffered = true;
                can_ring = false;
            }
        }
        if (can_ring) {
            const auto t_io = engram_stats_enabled_ ? std::chrono::steady_clock::now()
                                                    : std::chrono::steady_clock::time_point{};
            auto& rows = ring_->rows;
            rows.resize(todo.size());
            for (std::size_t i = 0; i < todo.size(); ++i) {
                const auto& r = todo[i];
                const std::uint32_t fi = table_file_[r.table];
                rows[i] = {tables_[r.table].file_offset + r.row * row_bytes_,
                           static_cast<std::uint32_t>(row_bytes_), files_[fi]->fd};
            }
            const std::size_t stage_ends[1] = {rows.size()};
            core::RowFetchStats fs;
            if (cache_ && !speculative) {
                const auto& miss_keys = cache_->scratch_miss_keys;
                std::uint64_t ring_committed = 0U;
                try {
                    ring_->fetcher->fetch_staged(
                        rows, stage_ends,
                        [&](std::uint32_t i, const std::uint8_t* p) {
                            std::uint8_t* const out_dst = out.data() + dest_span[i] * output_row_bytes_;
                            bool inserted = false;
                            std::uint8_t* const cache_dst = cache_->reserve_slot(miss_keys[i], false, inserted);
                            if (inserted && cache_dst != nullptr) {
                                ++ring_committed;
                                if (!cache_i8_bf16_) {
                                    std::memcpy(out_dst, p, output_row_bytes_);
                                    std::memcpy(cache_dst, p, output_row_bytes_);
                                } else {
                                    write_decoded_row(p, cache_dst);
                                    std::memcpy(out_dst, cache_dst, output_row_bytes_);
                                }
                            } else {
                                write_decoded_row(p, out_dst);
                            }
                        },
                        [&](std::size_t) { ring_cache_handled = true; }, &fs);
                } catch (const std::runtime_error& e) {
                    ring_usable_.store(direct_ && ring_ && ring_->fetcher && ring_->fetcher->usable(),
                                       std::memory_order_release);
                    if (ring_committed != 0U) {
                        stats_.committed_inserts += ring_committed;
                        publish_stats_locked();
                    }
                    throw std::runtime_error(std::string("Engram batch read failed: ") + e.what());
                } catch (...) {
                    ring_usable_.store(direct_ && ring_ && ring_->fetcher && ring_->fetcher->usable(),
                                       std::memory_order_release);
                    if (ring_committed != 0U) {
                        stats_.committed_inserts += ring_committed;
                        publish_stats_locked();
                    }
                    throw;
                }
                stats_.committed_inserts += ring_committed;
            } else if (cache_ && speculative) {
                const auto& miss_keys = cache_->scratch_miss_keys;
                const std::size_t old_misses_sz = staged_misses_.size();
                const std::size_t old_payload_sz = staged_payload_.size();
                const std::size_t avail_stage =
                    (old_misses_sz < kMaxStagedMisses) ? (kMaxStagedMisses - old_misses_sz) : 0U;
                const std::size_t to_stage = std::min(avail_stage, todo.size());
                try {
                    staged_misses_.resize(old_misses_sz + to_stage);
                    staged_payload_.resize(old_payload_sz + to_stage * output_row_bytes_);
                    ring_->fetcher->fetch_staged(
                        rows, stage_ends,
                        [&](std::uint32_t i, const std::uint8_t* p) {
                            const std::size_t dest = dest_span[i];
                            std::uint8_t* const out_dst = out.data() + dest * output_row_bytes_;
                            if (i < to_stage) {
                                const std::size_t pay_off = old_payload_sz + std::size_t{i} * output_row_bytes_;
                                std::uint8_t* const stage_dst = staged_payload_.data() + pay_off;
                                if (!cache_i8_bf16_) {
                                    std::memcpy(out_dst, p, output_row_bytes_);
                                    std::memcpy(stage_dst, p, output_row_bytes_);
                                } else {
                                    write_decoded_row(p, stage_dst);
                                    std::memcpy(out_dst, stage_dst, output_row_bytes_);
                                }
                                const std::size_t local_tok = dest / token_stride;
                                const std::uint32_t tok_idx = token_indices.empty()
                                    ? (token_base + static_cast<std::uint32_t>(local_tok))
                                    : token_indices[local_tok];
                                const std::uint32_t col_idx = static_cast<std::uint32_t>(dest % token_stride);
                                staged_misses_[old_misses_sz + i] = StagedMiss{miss_keys[i], tok_idx, col_idx, pay_off};
                            } else {
                                write_decoded_row(p, out_dst);
                            }
                        },
                        [&](std::size_t) { ring_cache_handled = true; }, &fs);
                } catch (const std::runtime_error& e) {
                    staged_misses_.resize(old_misses_sz);
                    staged_payload_.resize(old_payload_sz);
                    ring_usable_.store(direct_ && ring_ && ring_->fetcher && ring_->fetcher->usable(),
                                       std::memory_order_release);
                    throw std::runtime_error(std::string("Engram batch read failed: ") + e.what());
                } catch (...) {
                    staged_misses_.resize(old_misses_sz);
                    staged_payload_.resize(old_payload_sz);
                    ring_usable_.store(direct_ && ring_ && ring_->fetcher && ring_->fetcher->usable(),
                                       std::memory_order_release);
                    throw;
                }
                stats_.discarded_spec_misses += (todo.size() - to_stage);
            } else {
                try {
                    ring_->fetcher->fetch_staged(
                        rows, stage_ends,
                        [&](std::uint32_t i, const std::uint8_t* p) {
                            write_decoded_row(p, out.data() + (dest_span.empty() ? i : dest_span[i]) * output_row_bytes_);
                        },
                        [](std::size_t) {}, &fs);
                } catch (const std::runtime_error& e) {
                    ring_usable_.store(direct_ && ring_ && ring_->fetcher && ring_->fetcher->usable(),
                                       std::memory_order_release);
                    throw std::runtime_error(std::string("Engram batch read failed: ") + e.what());
                } catch (...) {
                    ring_usable_.store(direct_ && ring_ && ring_->fetcher && ring_->fetcher->usable(),
                                       std::memory_order_release);
                    throw;
                }
            }
            ring_usable_.store(direct_ && ring_ && ring_->fetcher && ring_->fetcher->usable(),
                               std::memory_order_release);
            page_reads_.fetch_add(fs.reads, std::memory_order_relaxed);
            page_bytes_.fetch_add(fs.read_bytes, std::memory_order_relaxed);
            if (engram_stats_enabled_) {
                io_ns += static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t_io).count());
            }
            fetched = true;
        }
    }
    // Skip mutex_ acquisition on 100% cache hits and ring-IO batches (zero worker handoff needed).
    if (!fetched && !todo.empty()) {
        const auto t_io = engram_stats_enabled_ ? std::chrono::steady_clock::now()
                                                : std::chrono::steady_clock::time_point{};
        {
            std::unique_lock<std::mutex> lock(mutex_);
            ensure_workers();
            batch_ = todo;
            destinations_ = dest_span;
            out_ = out.data();
            batch_buffered_ = use_buffered;
            finished_ = 0;
            failed_ = false;
            error_.clear();
            next_.store(0, std::memory_order_relaxed);
            ++generation_;
            wake_.notify_all();
            // Every request is counted once, and no worker may still hold this batch when read() returns.
            done_.wait(lock, [&] { return finished_ == batch_.size() && active_ == 0; });
            batch_ = {};
            destinations_ = {};
            out_ = nullptr;
            batch_buffered_ = false;
            if (failed_) throw std::runtime_error("Engram batch read failed: " + error_);
        }
        if (engram_stats_enabled_) {
            io_ns += static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t_io).count());
        }
    }
    std::size_t miss_count = 0U;
    if (cache_) {
        const auto& misses = cache_->scratch_misses;
        const auto& miss_keys = cache_->scratch_miss_keys;
        const auto& destinations = cache_->scratch_destinations;
        const auto& canonical = cache_->scratch_canonical;
        miss_count = misses.size();
        if (!ring_cache_handled) {
            if (!speculative) {
                for (std::size_t j = 0; j < misses.size(); ++j) {
                    if (cache_->put(miss_keys[j], out.data() + destinations[j] * output_row_bytes_, false)) {
                        ++stats_.committed_inserts;
                    }
                }
            } else {
                const std::size_t avail =
                    (staged_misses_.size() < kMaxStagedMisses) ? (kMaxStagedMisses - staged_misses_.size()) : 0U;
                const std::size_t to_stage = std::min(avail, misses.size());
                staged_misses_.reserve(staged_misses_.size() + to_stage);
                staged_payload_.reserve(staged_payload_.size() + to_stage * output_row_bytes_);
                for (std::size_t j = 0; j < misses.size(); ++j) {
                    if (staged_misses_.size() >= kMaxStagedMisses) {
                        ++stats_.discarded_spec_misses;
                        continue;
                    }
                    const std::size_t dest = destinations[j];
                    const std::size_t local_tok = dest / token_stride;
                    const std::uint32_t tok_idx = token_indices.empty()
                        ? (token_base + static_cast<std::uint32_t>(local_tok))
                        : token_indices[local_tok];
                    const std::uint32_t col_idx = static_cast<std::uint32_t>(dest % token_stride);
                    const std::size_t pay_off = staged_payload_.size();
                    const std::uint8_t* src = out.data() + dest * output_row_bytes_;
                    staged_payload_.insert(staged_payload_.end(), src, src + output_row_bytes_);
                    staged_misses_.push_back(StagedMiss{miss_keys[j], tok_idx, col_idx, pay_off});
                }
            }
        }
        if (duplicates != 0U) {
            for (std::size_t i = 0; i < requests.size(); ++i)
                if (canonical[i] != i) std::memcpy(out.data() + i * output_row_bytes_, out.data() + canonical[i] * output_row_bytes_, output_row_bytes_);
        }
    }
    stats_.requests += requests.size();
    stats_.payload_hits += hits;
    stats_.payload_misses += miss_count;
    stats_.batch_duplicates += duplicates;
    ++stats_.batches;
    if (!todo.empty()) {
        if (use_buffered) {
            ++stats_.adaptive_buffered_batches;
        } else if (batch_has_direct) {
            ++stats_.adaptive_direct_batches;
        }
    }
    stats_.output_bytes += out.size();
    stats_.lock_wait_ns += lock_wait_ns;
    stats_.io_ns += io_ns;
    stats_.busy_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    publish_stats_locked();
}

void RowReader::commit_speculative(std::uint32_t kept_tokens, std::uint32_t hot_prefix_cols) {
    std::lock_guard<std::mutex> caller(read_mutex_);
    if (!cache_) {
        staged_misses_.clear();
        staged_payload_.clear();
        publish_stats_locked();
        return;
    }
    for (const auto& m : staged_misses_) {
        if (m.token_index < kept_tokens) {
            const bool hot = m.column_index < hot_prefix_cols;
            if (cache_->put(m.key, staged_payload_.data() + m.payload_offset, hot)) ++stats_.committed_inserts;
        } else {
            if (cache_spec_rejected_ && cache_->put_if_headroom(m.key, staged_payload_.data() + m.payload_offset)) {
                ++stats_.spec_rejected_inserts;
            }
            ++stats_.discarded_spec_misses;
        }
    }
    staged_misses_.clear();
    staged_payload_.clear();
    publish_stats_locked();
}

void RowReader::commit_speculative_mask(std::span<const std::uint8_t> keep_token, std::uint32_t hot_prefix_cols) {
    std::lock_guard<std::mutex> caller(read_mutex_);
    if (!cache_) {
        staged_misses_.clear();
        staged_payload_.clear();
        publish_stats_locked();
        return;
    }
    for (const auto& m : staged_misses_) {
        if (m.token_index < keep_token.size() && keep_token[m.token_index] != 0U) {
            const bool hot = m.column_index < hot_prefix_cols;
            if (cache_->put(m.key, staged_payload_.data() + m.payload_offset, hot)) ++stats_.committed_inserts;
        } else {
            if (cache_spec_rejected_ && cache_->put_if_headroom(m.key, staged_payload_.data() + m.payload_offset)) {
                ++stats_.spec_rejected_inserts;
            }
            ++stats_.discarded_spec_misses;
        }
    }
    staged_misses_.clear();
    staged_payload_.clear();
    publish_stats_locked();
}

void RowReader::discard_speculative() {
    std::lock_guard<std::mutex> caller(read_mutex_);
    if (cache_ && cache_spec_rejected_) {
        for (const auto& m : staged_misses_) {
            if (cache_->put_if_headroom(m.key, staged_payload_.data() + m.payload_offset)) {
                ++stats_.spec_rejected_inserts;
            }
        }
    }
    stats_.discarded_spec_misses += staged_misses_.size();
    staged_misses_.clear();
    staged_payload_.clear();
    publish_stats_locked();
}

std::uint64_t RowReader::prefetch_async(PrefetchKey key, std::vector<RowRequest> requests,
                                        std::span<std::uint8_t> out,
                                        std::size_t token_stride, std::uint32_t token_base) {
    require(out.size() == requests.size() * output_row_bytes_, "Engram prefetch output size");
    if (key.speculative) {
        require(token_stride != 0U, "Engram speculative token stride");
    }
    if (requests.empty()) return 0ULL;
    if (!prefetcher_) {
        if (key.speculative) {
            read_speculative(requests, out, token_stride, token_base);
        } else {
            read(requests, out);
        }
        return 0ULL;
    }
    return prefetcher_->prefetch(
        key,
        [this, reqs = std::move(requests), out, token_stride, token_base](const PrefetchKey& k) {
            if (k.speculative) {
                read_speculative(reqs, out, token_stride, token_base);
            } else {
                read(reqs, out);
            }
        });
}

std::optional<std::uint64_t> RowReader::try_prefetch_cache(PrefetchKey key, std::vector<RowRequest> requests) {
    require(!key.speculative, "Engram cache-warm prefetch must be non-speculative");
    if (!prefetcher_ || !cache_ || requests.empty()) return std::nullopt;
    return prefetcher_->try_prefetch(
        key,
        [this, reqs = std::move(requests)](const PrefetchKey&) {
            std::vector<std::uint8_t> scratch(reqs.size() * output_row_bytes_);
            read(reqs, scratch);
        });
}

AsyncPrefetcher::WaitStatus RowReader::wait_prefetch_layer(std::uint32_t layer) {
    return prefetcher_ ? prefetcher_->wait_for_layer(layer) : AsyncPrefetcher::WaitStatus::completed;
}

bool RowReader::is_prefetch_layer_ready(std::uint32_t layer) const noexcept {
    return prefetcher_ ? prefetcher_->is_layer_ready(layer) : true;
}

void RowReader::wait_prefetch_idle() {
    if (prefetcher_) prefetcher_->wait_idle();
}

std::size_t RowReader::cancel_prefetch(bool wait_in_flight) noexcept {
    return prefetcher_ ? prefetcher_->cancel(wait_in_flight) : 0U;
}

std::size_t RowReader::cancel_speculative_prefetch(bool wait_in_flight) noexcept {
    return prefetcher_ ? prefetcher_->cancel_speculative(wait_in_flight) : 0U;
}

AsyncPrefetcher::IdleGuard RowReader::prefetch_idle_guard(bool cancel_pending) noexcept {
    return AsyncPrefetcher::IdleGuard(prefetcher_.get(), cancel_pending);
}

bool RowReader::async_prefetch_active() const noexcept {
    return prefetcher_ != nullptr;
}

AsyncPrefetcherStats RowReader::prefetch_stats() const noexcept {
    return prefetcher_ ? prefetcher_->stats() : AsyncPrefetcherStats{};
}

SnapshotGeometry RowReader::snapshot_geometry() const {
    SnapshotGeometry g{};
    g.disk_row_bytes = row_bytes_;
    g.payload_row_bytes = output_row_bytes_;
    g.row_scale = cache_i8_bf16_ ? RowScale::i8_bf16_per_row : disk_row_scale_;
    g.tables.reserve(tables_.size());
    for (std::size_t t = 0U; t < tables_.size(); ++t) {
        g.tables.push_back(SnapshotTableView{tables_[t].rows, static_cast<std::uint32_t>(t)});
    }
    g.model_digest = snapshot_opts_.model_digest;
    return g;
}

SnapshotLoadResult RowReader::load_snapshot_unlocked(const std::filesystem::path& path,
                                                     std::uint64_t max_bytes) noexcept {
    SnapshotLoadResult res{};
    if (!cache_ || cache_->entries.empty()) {
        res.error = "payload cache disabled";
        return res;
    }
    try {
        struct PrepareCtx {
            RowReader* self = nullptr;
            bool prepared = false;
        } ctx{this, false};

        auto prepare_fn = [](void* raw_ctx, std::span<const std::uint64_t> packed_keys) -> std::uint8_t* {
            auto* c = static_cast<PrepareCtx*>(raw_ctx);
            auto* self = c->self;
            auto* cache = self->cache_.get();
            if (packed_keys.size() > cache->entries.size()) return nullptr;

            cache->clear();
            c->prepared = true;
            const std::size_t mask = cache->index.size() - 1U;
            for (std::size_t i = 0U; i < packed_keys.size(); ++i) {
                const std::uint64_t pk = packed_keys[i];
                const std::uint8_t tbl = unpack_snapshot_table(pk);
                const std::uint64_t row = unpack_snapshot_row(pk);
                const std::uint8_t heat = unpack_snapshot_heat(pk);
                const std::uint32_t fi = self->table_file_[tbl];
                const std::uint64_t off = self->tables_[tbl].file_offset + row * self->row_bytes_;
                if (fi >= 256U || (off >> 56U) != 0ULL) {
                    cache->clear();
                    return nullptr;
                }
                const std::uint64_t cache_key = (static_cast<std::uint64_t>(fi) << 56U) | off;
                std::size_t p = cache->bucket(cache_key);
                while (cache->index[p] != 0U) {
                    if (cache->entries[cache->index[p] - 1U].offset == cache_key) {
                        cache->clear();
                        return nullptr;
                    }
                    p = (p + 1U) & mask;
                }
                auto& e = cache->entries[i];
                e.offset = cache_key;
                e.referenced = 1U;
                e.hits = std::max<std::uint16_t>(1U, static_cast<std::uint16_t>(heat >> 1U));
                e.spec_only = 0U;
                cache->index[p] = static_cast<std::uint32_t>(i + 1U);
            }
            cache->used = packed_keys.size();
            cache->hand = 0U;
            cache->spec_only_count = 0U;
            return cache->payload.get();
        };

        const auto geom = snapshot_geometry();
        res = read_hot_snapshot(path, geom, static_cast<std::uint64_t>(cache_->entries.size()), max_bytes,
                                prepare_fn, &ctx);
        if (!res.ok) {
            if (ctx.prepared) cache_->clear();
        } else {
            stats_.snapshot_loaded_entries = res.loaded_entries;
        }
    } catch (const std::exception& e) {
        cache_->clear();
        res.ok = false;
        res.error = e.what();
    } catch (...) {
        cache_->clear();
        res.ok = false;
        res.error = "unknown exception loading hot snapshot";
    }
    publish_stats_locked();
    return res;
}

SnapshotSaveResult RowReader::save_snapshot_unlocked(const std::filesystem::path& path,
                                                     std::uint64_t max_bytes) noexcept {
    SnapshotSaveResult res{};
    if (!cache_ || cache_->entries.empty()) {
        res.error = "payload cache disabled";
        return res;
    }
    if (max_bytes == 0ULL) {
        res.error = "snapshot budget is zero";
        return res;
    }
    try {
        const auto geom = snapshot_geometry();
        const std::uint64_t max_entries = snapshot_max_entries_for_budget(
            max_bytes, static_cast<std::uint32_t>(tables_.size()), output_row_bytes_);
        const std::size_t cap_entries =
            static_cast<std::size_t>(std::min<std::uint64_t>(max_entries, cache_->used));

        auto score_of = [&](std::size_t slot) noexcept -> std::uint16_t {
            const auto& e = cache_->entries[slot];
            const std::uint32_t raw =
                (static_cast<std::uint32_t>(e.hits) << 1U) | static_cast<std::uint32_t>(e.referenced != 0U);
            return static_cast<std::uint16_t>(std::min<std::uint32_t>(65535U, raw));
        };
        auto key_of = [&](std::size_t slot, std::uint64_t& packed_out) noexcept -> bool {
            const auto& e = cache_->entries[slot];
            const std::uint32_t fi = static_cast<std::uint32_t>(e.offset >> 56U);
            const std::uint64_t off = e.offset & 0x00FFFFFFFFFFFFFFULL;
            for (std::size_t t = 0U; t < tables_.size(); ++t) {
                if (table_file_[t] != fi) continue;
                const std::uint64_t base = tables_[t].file_offset;
                const std::uint64_t span_bytes = tables_[t].rows * static_cast<std::uint64_t>(row_bytes_);
                if (off >= base && (off - base) < span_bytes && ((off - base) % row_bytes_) == 0ULL) {
                    const std::uint64_t row = (off - base) / row_bytes_;
                    const std::uint8_t heat =
                        static_cast<std::uint8_t>(std::clamp<std::uint32_t>(e.hits, 1U, 255U));
                    packed_out = pack_snapshot_key(heat, static_cast<std::uint8_t>(t), row);
                    return true;
                }
            }
            return false;
        };

        const auto winners = select_hot_snapshot_winners(cache_->used, cap_entries, score_of, key_of);
        res = write_hot_snapshot(path, geom, winners, cache_->payload.get(), cache_->entries.size());
        if (res.ok) {
            stats_.snapshot_saved_entries = res.saved_entries;
        }
    } catch (const std::exception& e) {
        res.ok = false;
        res.error = e.what();
    } catch (...) {
        res.ok = false;
        res.error = "unknown exception saving hot snapshot";
    }
    publish_stats_locked();
    return res;
}

SnapshotLoadResult RowReader::load_snapshot(const std::filesystem::path& path,
                                            std::optional<std::uint64_t> max_bytes) {
    std::lock_guard<std::mutex> caller(read_mutex_);
    const std::uint64_t budget = max_bytes.has_value()
        ? *max_bytes
        : (snapshot_opts_.max_bytes != 0ULL ? snapshot_opts_.max_bytes : (kSnapshotDefaultMaxMiB << 20U));
    return load_snapshot_unlocked(path, budget);
}

SnapshotSaveResult RowReader::save_snapshot(const std::filesystem::path& path,
                                            std::optional<std::uint64_t> max_bytes) {
    std::lock_guard<std::mutex> caller(read_mutex_);
    const std::uint64_t budget = max_bytes.has_value()
        ? *max_bytes
        : (snapshot_opts_.max_bytes != 0ULL ? snapshot_opts_.max_bytes : (kSnapshotDefaultMaxMiB << 20U));
    return save_snapshot_unlocked(path, budget);
}

bool RowReader::payload_cache() const noexcept { return cache_ && !cache_->entries.empty(); }

ReaderStats RowReader::stats() const {
    ReaderStats s{};
    {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        s = published_stats_;
    }
    s.page_reads = page_reads_.load(std::memory_order_relaxed);
    s.page_bytes = page_bytes_.load(std::memory_order_relaxed);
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

bool async_prefetch_enabled() {
    return ::strix::envcfg::strict_flag("STRIX_ENGRAM_ASYNC_PREFETCH", true);
}

bool engram_stats_enabled() {
    return ::strix::envcfg::strict_flag("STRIX_ENGRAM_STATS", false);
}

bool cache_spec_rejected_enabled() {
    return ::strix::envcfg::strict_flag("STRIX_ENGRAM_CACHE_SPEC_REJECTED", true);
}

bool should_use_buffered_read(const AdaptiveDirectPolicy& policy,
                              const AdaptiveBatchMetrics& metrics) noexcept {
    if (policy.mode != DirectIoMode::adaptive) return false;
    if (metrics.unique_misses == 0U || metrics.row_bytes == 0U) return false;
    if (metrics.unique_misses < policy.min_unique_misses) return false;
    const std::size_t pages = std::max<std::size_t>(metrics.distinct_pages, 1U);
    const double misses_per_page =
        static_cast<double>(metrics.unique_misses) / static_cast<double>(pages);
    if (policy.min_misses_per_page > 0.0 && misses_per_page >= policy.min_misses_per_page) {
        return true;
    }
    if (policy.cold_sweep_misses != 0U && metrics.unique_misses >= policy.cold_sweep_misses &&
        metrics.row_bytes < page_size) {
        return true;
    }
    return false;
}

AdaptiveDirectPolicy default_adaptive_direct_policy() {
    AdaptiveDirectPolicy p{};
    if (::strix::envcfg::strict_flag("STRIX_ENGRAM_ADAPTIVE_DIRECT", false)) {
        p.mode = DirectIoMode::adaptive;
    }
    p.min_unique_misses = ::strix::envcfg::number<std::size_t>(
        "STRIX_ENGRAM_ADAPTIVE_MIN_MISSES", p.min_unique_misses, 1U, 1048576U);
    p.min_misses_per_page = ::strix::envcfg::number<double>(
        "STRIX_ENGRAM_ADAPTIVE_MIN_DENSITY", p.min_misses_per_page, 0.0, 4096.0);
    p.cold_sweep_misses = ::strix::envcfg::number<std::size_t>(
        "STRIX_ENGRAM_ADAPTIVE_COLD_SWEEP_MISSES", p.cold_sweep_misses, 0U, 16777216U);
    return p;
}

} // namespace strix::engram
