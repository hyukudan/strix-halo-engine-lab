#pragma once
// Rows of an on-disk table fetched with one deep queue of direct reads (shared: any engine whose row tables stay on
// the disk). The caller names byte ranges of a direct/unbuffered descriptor; the fetcher sorts them by (fd, offset),
// reads each distinct page run once (rows that share or touch pages are coalesced into one read of at most slot_pages
// pages), keeps `depth` reads in flight on one OS async queue driven by the calling thread (Linux io_uring or Windows
// IOCP + OVERLAPPED ReadFile + GetQueuedCompletionStatusEx; no worker threads, no context switch per row), and hands
// every row's bytes to the caller's sink. The bytes are the file's: a consumer gets the same rows as with one
// positional read per row. make() returns null where the async queue cannot be set up (unsupported OS, io_uring
// disabled by policy/seccomp, or non-overlapped Windows handle), and the caller keeps its own read path.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) && __has_include(<linux/io_uring.h>)
#define STRIX_DIRECT_ROW_FETCH_URING 1
#include <atomic>
#include <cerrno>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#elif defined(_WIN32) && !defined(STRIX_DIRECT_ROW_FETCH_URING)
#define STRIX_DIRECT_ROW_FETCH_WIN_IOCP 1
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <malloc.h>
#include <windows.h>
#endif

#if defined(STRIX_DIRECT_ROW_FETCH_URING) || defined(STRIX_DIRECT_ROW_FETCH_WIN_IOCP)
#define STRIX_DIRECT_ROW_FETCH_ACTIVE 1
#endif

namespace strix::core {

struct RowFetch {
    std::uint64_t offset = 0;  // absolute byte offset of the row
    std::uint32_t bytes = 0;   // row length (at most (slot_pages - 1) pages)
    int fd = -1;               // optional per-row descriptor (< 0 uses the fetcher's default fd)
};
struct RowFetchStats {
    std::uint64_t reads = 0, read_bytes = 0, rows = 0, shared = 0;  // shared: rows served by another row's read
};

class DirectRowFetcher {
public:
    static constexpr std::uint64_t page = 4096;
    static constexpr std::uint32_t slot_pages = 2;

    // null: no async queue on this system. depth: reads in flight (a power of two is not required).
    // Lifetime contract: any fd bound via make(), prepare_fd(), or fetch()/fetch_staged() must remain
    // open and outlive this DirectRowFetcher (never closed or recycled while the fetcher exists).
    static std::unique_ptr<DirectRowFetcher> make(int fd, unsigned depth) {
#ifdef STRIX_DIRECT_ROW_FETCH_ACTIVE
        if (fd < 0 || depth == 0U || depth > 4096U) return nullptr;
        std::unique_ptr<DirectRowFetcher> f(new DirectRowFetcher());
        if (!f->open(fd, depth)) return nullptr;
        return f;
#else
        (void)fd;
        (void)depth;
        return nullptr;
#endif
    }
    // Multi-FD queue: each RowFetch supplies its own descriptor (fd >= 0).
    static std::unique_ptr<DirectRowFetcher> make(unsigned depth) {
#ifdef STRIX_DIRECT_ROW_FETCH_ACTIVE
        if (depth == 0U || depth > 4096U) return nullptr;
        std::unique_ptr<DirectRowFetcher> f(new DirectRowFetcher());
        if (!f->open(-1, depth)) return nullptr;
        return f;
#else
        (void)depth;
        return nullptr;
#endif
    }
    DirectRowFetcher(const DirectRowFetcher&) = delete;
    DirectRowFetcher& operator=(const DirectRowFetcher&) = delete;
    ~DirectRowFetcher() { close_ring(); }
    [[nodiscard]] bool usable() const noexcept { return ring_ready(); }
    [[nodiscard]] unsigned capacity() const noexcept {
#ifdef STRIX_DIRECT_ROW_FETCH_ACTIVE
        return static_cast<unsigned>(groups_.size());
#else
        return 0U;
#endif
    }
    // Pre-validate and bind an fd to the async queue (multi-FD setup). On Windows IOCP this verifies
    // FILE_FLAG_OVERLAPPED and associates the handle with the completion port once; returns false if the
    // handle is unsuitable so the caller can fall back before issuing I/O.
    // The caller must keep every bound fd open for the entire lifetime of this DirectRowFetcher.
    [[nodiscard]] bool prepare_fd(int fd) noexcept {
#if defined(STRIX_DIRECT_ROW_FETCH_WIN_IOCP)
        if (!ring_ready() || fd < 0) return false;
        const BoundHandle* bh = resolve_bound(fd);
        return bh != nullptr && bh->iocp_bound;
#elif defined(STRIX_DIRECT_ROW_FETCH_URING)
        return ring_ready() && fd >= 0;
#else
        (void)fd;
        return false;
#endif
    }

    // sink(i, p): row i's bytes at p (valid during the call only). One caller at a time. Throws on a read error, after
    // every read in flight has completed (the ring is reusable, including after a sink exception).
    // A fatal ring-entry error drains consumed submissions and disables the ring.
    template <class Sink> void fetch(std::span<const RowFetch> rows, Sink&& sink, RowFetchStats* stats = nullptr) {
        const std::size_t ends[1] = {rows.size()};
        fetch_impl<false>(rows, ends, std::forward<Sink>(sink), [](std::size_t) {}, stats);
    }

    // Staged fetch over consecutive row ranges [ends[s-1], ends[s]): submits all stages into the shared queue, coalesces
    // 4 KiB page runs per descriptor across stages, and invokes stage_done(s) in ascending stage order as soon as all
    // rows of stage s have been delivered (while later stages remain in flight).
    template <class Sink, class StageDone>
    void fetch_staged(std::span<const RowFetch> rows, std::span<const std::size_t> ends, Sink&& sink,
                      StageDone&& stage_done, RowFetchStats* stats = nullptr) {
        if (ends.empty() || ends.back() != rows.size()) throw std::invalid_argument("row fetch: stage ends");
        for (std::size_t s = 1U; s < ends.size(); ++s)
            if (ends[s] < ends[s - 1U]) throw std::invalid_argument("row fetch: stage ends");
        if (ends.size() == 1U) {
            fetch(rows, std::forward<Sink>(sink), stats);
            stage_done(std::size_t{0});
            return;
        }
        if (rows.empty()) {
            for (std::size_t s = 0U; s < ends.size(); ++s) stage_done(s);
            if (stats) *stats = RowFetchStats{};
            return;
        }
        fetch_impl<true>(rows, ends, std::forward<Sink>(sink), std::forward<StageDone>(stage_done), stats);
    }

private:
    DirectRowFetcher() = default;
#ifdef STRIX_DIRECT_ROW_FETCH_ACTIVE
    struct Group {
        int fd = -1;
        std::size_t begin = 0, end = 0;  // order_ range
        std::uint64_t first = 0;         // page-aligned file offset
        std::uint32_t length = 0;        // whole pages
        std::uint32_t min_bytes = 0;     // highest (row.offset + row.bytes) - first (supports EOF partial page)
        std::uint64_t stage_mask = 0;    // staged mode: bitmask of stages covered by this group (when <= 64 stages)
        std::uint32_t first_stage = 0;
    };

    int fd_of(std::span<const RowFetch> rows, std::uint32_t i) const noexcept {
        return rows[i].fd >= 0 ? rows[i].fd : fd_;
    }

    template <bool Staged>
    void prepare_order_and_stages(std::span<const RowFetch> rows, std::span<const std::size_t> ends) {
        const std::uint64_t slot_bytes = slot_pages * page;
        for (const auto& r : rows) {
            const int rfd = r.fd >= 0 ? r.fd : fd_;
            if (rfd < 0) throw std::invalid_argument("row fetch: fd");
            if (r.bytes == 0U || r.bytes > slot_bytes - page) throw std::invalid_argument("row fetch: row size");
        }
        order_.resize(rows.size());
        std::iota(order_.begin(), order_.end(), std::uint32_t{0});
        std::sort(order_.begin(), order_.end(), [&](std::uint32_t a, std::uint32_t b) {
            const int fa = fd_of(rows, a), fb = fd_of(rows, b);
            return fa != fb ? fa < fb : rows[a].offset < rows[b].offset;
        });
        if constexpr (Staged) {
            row_stage_.resize(rows.size());
            stage_rem_rows_.resize(ends.size());
            stage_in_flight_.assign(ends.size(), 0U);
            std::size_t prev = 0U;
            for (std::size_t s = 0U; s < ends.size(); ++s) {
                stage_rem_rows_[s] = ends[s] - prev;
                for (std::size_t i = prev; i < ends[s]; ++i) row_stage_[i] = static_cast<std::uint32_t>(s);
                prev = ends[s];
            }
        }
    }

    template <bool Staged>
    Group build_next_group(std::span<const RowFetch> rows, std::size_t& next, bool track_stage_groups,
                           std::size_t stage_count) {
        const std::uint64_t slot_bytes = slot_pages * page;
        // one group: rows on the same fd in offset order whose page runs overlap or touch, within one slot
        Group g;
        g.fd = fd_of(rows, order_[next]);
        g.begin = next;
        const RowFetch& first_r = rows[order_[next]];
        g.first = first_r.offset & ~(page - 1U);
        std::uint64_t need_end = first_r.offset + first_r.bytes;
        std::uint64_t last = (need_end + page - 1U) & ~(page - 1U);
        for (++next; next < rows.size(); ++next) {
            if (fd_of(rows, order_[next]) != g.fd) break;
            const RowFetch& r = rows[order_[next]];
            const std::uint64_t r_end = r.offset + r.bytes;
            const std::uint64_t r_last = (r_end + page - 1U) & ~(page - 1U);
            if ((r.offset & ~(page - 1U)) > last || r_last - g.first > slot_bytes) break;
            need_end = std::max(need_end, r_end);
            last = std::max(last, r_last);
        }
        g.end = next;
        g.length = static_cast<std::uint32_t>(last - g.first);
        g.min_bytes = static_cast<std::uint32_t>(need_end - g.first);
        if constexpr (Staged) {
            if (track_stage_groups) {
                std::uint64_t mask = 0ULL;
                std::uint32_t first_st = static_cast<std::uint32_t>(stage_count);
                for (std::size_t k = g.begin; k < g.end; ++k) {
                    const std::uint32_t st = row_stage_[order_[k]];
                    mask |= (std::uint64_t{1} << st);
                    if (st < first_st) first_st = st;
                }
                g.stage_mask = mask;
                g.first_stage = first_st;
                for (std::uint32_t st = first_st; st < 64U; ++st) {
                    const std::uint64_t rem = mask >> st;
                    if (rem == 0ULL) break;
                    if ((rem & 1ULL) != 0ULL) ++stage_in_flight_[st];
                }
            }
        } else {
            (void)track_stage_groups;
            (void)stage_count;
        }
        return g;
    }

    template <bool Staged>
    void release_group_stages(const Group& g, bool track_stage_groups) noexcept {
        if constexpr (Staged) {
            if (track_stage_groups && g.stage_mask != 0ULL) {
                for (std::uint32_t st = g.first_stage; st < 64U; ++st) {
                    const std::uint64_t rem = g.stage_mask >> st;
                    if (rem == 0ULL) break;
                    if ((rem & 1ULL) != 0ULL) --stage_in_flight_[st];
                }
            }
        } else {
            (void)g;
            (void)track_stage_groups;
        }
    }
#endif

#ifdef STRIX_DIRECT_ROW_FETCH_URING
    template <bool Staged, class Sink, class StageDone>
    void fetch_impl(std::span<const RowFetch> rows, std::span<const std::size_t> ends, Sink&& sink,
                    StageDone&& stage_done, RowFetchStats* stats) {
        if (rows.empty()) return;
        if (!usable()) throw std::runtime_error("row fetch: ring unavailable");
        const std::uint64_t slot_bytes = slot_pages * page;
        prepare_order_and_stages<Staged>(rows, ends);
        std::size_t next_stage = 0U;
        const bool track_stage_groups = Staged && ends.size() <= 64U;
        std::size_t next = 0, in_flight = 0;
        bool failed = false;
        std::exception_ptr delivery_error;
        RowFetchStats s;
        const auto flush_stages = [&]() {
            if constexpr (Staged) {
                while (!failed && next_stage < ends.size() && stage_rem_rows_[next_stage] == 0U) {
                    const std::size_t s_done = next_stage++;
                    try { stage_done(s_done); }
                    catch (...) { delivery_error = std::current_exception(); failed = true; }
                }
            }
        };
        const auto deliver = [&](const Group& g, const std::uint8_t* data) {
            for (std::size_t k = g.begin; k < g.end; ++k) {
                const std::uint32_t idx = order_[k];
                const RowFetch& r = rows[idx];
                sink(idx, data + (r.offset - g.first));
                if constexpr (Staged) --stage_rem_rows_[row_stage_[idx]];
            }
        };
        flush_stages();  // release any leading empty stages before issuing I/O
        unsigned pending = 0;  // queued in the submission ring, not yet taken by the kernel
        while ((!failed && next < rows.size()) || in_flight != 0U) {
            while (!failed && next < rows.size() && !free_.empty()) {
                const Group g = build_next_group<Staged>(rows, next, track_stage_groups, ends.size());
                const unsigned slot = free_.back();
                free_.pop_back();
                groups_[slot] = g;
                const unsigned idx = tail_ & sq_mask_;
                io_uring_sqe& e = sqes_[idx];
                std::memset(&e, 0, sizeof e);
                e.opcode = IORING_OP_READ;
                e.fd = g.fd;
                e.addr = reinterpret_cast<std::uint64_t>(buffers_ + std::size_t{slot} * slot_bytes);
                e.len = g.length;
                e.off = g.first;
                e.user_data = slot;
                sq_array_[idx] = idx;
                ++tail_;
                ++pending;
                ++in_flight;
                ++s.reads;
                s.read_bytes += g.length;
                s.shared += g.end - g.begin - 1U;
            }
            sq_tail_->store(tail_, std::memory_order_release);
            unsigned want = 1U;
            if (failed || next == rows.size()) {
                want = static_cast<unsigned>(in_flight);
                if constexpr (Staged) {
                    if (!failed && next_stage < ends.size()) {
                        if (track_stage_groups) {
                            const std::size_t needed = stage_in_flight_[next_stage];
                            want = static_cast<unsigned>(std::min(in_flight, std::max<std::size_t>(1U, needed)));
                        } else if (next_stage + 1U < ends.size()) {
                            want = 1U;
                        }
                    }
                }
            }
            const long rc = ::syscall(SYS_io_uring_enter, ring_, pending, want, IORING_ENTER_GETEVENTS, nullptr, 0);
            if (rc < 0 && errno != EINTR && errno != EAGAIN && errno != EBUSY) {
                // No SQPOLL: only enter consumes submissions. The SQ head also accounts for partial consumption
                // on an error. CQ publication needs no further enter; retain slots until every consumed read ends.
                const int error = errno;
                in_flight -= tail_ - sq_head_->load(std::memory_order_acquire);
                while (in_flight != 0U) {
                    const unsigned head = cq_head_->load(std::memory_order_relaxed);
                    const unsigned end = cq_tail_->load(std::memory_order_acquire);
                    in_flight -= end - head;
                    cq_head_->store(end, std::memory_order_release);
                    if (in_flight != 0U) std::this_thread::yield();
                }
                close_ring();
                if (delivery_error) std::rethrow_exception(delivery_error);
                throw std::runtime_error("row fetch: io_uring_enter: " + std::string(std::strerror(error)));
            }
            pending = tail_ - sq_head_->load(std::memory_order_acquire);
            unsigned head = cq_head_->load(std::memory_order_relaxed);
            const unsigned ctail = cq_tail_->load(std::memory_order_acquire);
            for (; head != ctail; ++head) {
                const io_uring_cqe& c = cqes_[head & cq_mask_];
                const auto slot = static_cast<unsigned>(c.user_data);
                const Group g = groups_[slot];
                std::uint8_t* data = buffers_ + std::size_t{slot} * slot_bytes;
                --in_flight;
                release_group_stages<Staged>(g, track_stage_groups);
                bool ok = c.res >= 0 && static_cast<std::uint32_t>(c.res) >= g.min_bytes;
                if (!ok && !failed) {  // short read or error: the plain positional read decides
                    std::size_t got = 0;
                    while (got < g.length) {
                        const auto n = ::pread(g.fd, data + got, g.length - got, static_cast<off_t>(g.first + got));
                        if (n < 0 && errno == EINTR) continue;
                        if (n <= 0) break;
                        got += static_cast<std::size_t>(n);
                    }
                    ok = got >= g.min_bytes;
                }
                if (ok && !failed) {
                    try { deliver(g, data); }
                    catch (...) { delivery_error = std::current_exception(); failed = true; }
                }
                else failed = true;
                free_.push_back(slot);
            }
            cq_head_->store(head, std::memory_order_release);
            flush_stages();
            if (failed) {
                // Withdraw queued but unconsumed entries; no new I/O after a delivery/read failure.
                while (pending != 0U) {
                    --tail_;
                    free_.push_back(static_cast<unsigned>(sqes_[tail_ & sq_mask_].user_data));
                    --pending;
                    --in_flight;
                }
                sq_tail_->store(tail_, std::memory_order_release);
            }
        }
        s.rows = rows.size();
        if (delivery_error) std::rethrow_exception(delivery_error);
        if (failed) throw std::runtime_error("row fetch: direct read failed");
        if (stats) *stats = s;
    }
    bool ring_ready() const noexcept { return ring_ >= 0; }
    bool open(int fd, unsigned depth) {
        io_uring_params p{};
        ring_ = static_cast<int>(::syscall(SYS_io_uring_setup, depth, &p));
        if (ring_ < 0) return false;
        sq_bytes_ = p.sq_off.array + p.sq_entries * sizeof(unsigned);
        cq_bytes_ = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
        sqe_bytes_ = p.sq_entries * sizeof(io_uring_sqe);
        sq_ = map(sq_bytes_, IORING_OFF_SQ_RING);
        cq_ = map(cq_bytes_, IORING_OFF_CQ_RING);
        sqes_ = static_cast<io_uring_sqe*>(static_cast<void*>(map(sqe_bytes_, IORING_OFF_SQES)));
        // every read in flight owns a slot, and the completion ring holds at least as many entries as the submission
        // ring, so completions never overflow
        const unsigned slots = std::min({depth, p.sq_entries, p.cq_entries});
        buffers_ = static_cast<std::uint8_t*>(std::aligned_alloc(page, std::size_t{slots} * slot_pages * page));
        if (!sq_ || !cq_ || !sqes_ || !buffers_) {
            close_ring();
            return false;
        }
        sq_head_ = reinterpret_cast<std::atomic<unsigned>*>(sq_ + p.sq_off.head);
        sq_tail_ = reinterpret_cast<std::atomic<unsigned>*>(sq_ + p.sq_off.tail);
        sq_mask_ = *reinterpret_cast<unsigned*>(sq_ + p.sq_off.ring_mask);
        sq_array_ = reinterpret_cast<unsigned*>(sq_ + p.sq_off.array);
        cq_head_ = reinterpret_cast<std::atomic<unsigned>*>(cq_ + p.cq_off.head);
        cq_tail_ = reinterpret_cast<std::atomic<unsigned>*>(cq_ + p.cq_off.tail);
        cq_mask_ = *reinterpret_cast<unsigned*>(cq_ + p.cq_off.ring_mask);
        cqes_ = reinterpret_cast<io_uring_cqe*>(cq_ + p.cq_off.cqes);
        tail_ = sq_tail_->load(std::memory_order_relaxed);
        fd_ = fd;
        groups_.resize(slots);
        for (unsigned i = 0; i < slots; ++i) free_.push_back(i);
        return true;
    }
    std::uint8_t* map(std::size_t bytes, std::uint64_t offset) {
        void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_, static_cast<off_t>(offset));
        return p == MAP_FAILED ? nullptr : static_cast<std::uint8_t*>(p);
    }
    void close_ring() noexcept {
        if (sq_) ::munmap(sq_, sq_bytes_);
        if (cq_) ::munmap(cq_, cq_bytes_);
        if (sqes_) ::munmap(sqes_, sqe_bytes_);
        if (ring_ >= 0) ::close(ring_);
        std::free(buffers_);
        sq_ = cq_ = nullptr;
        sqes_ = nullptr;
        buffers_ = nullptr;
        ring_ = -1;
    }
    int ring_ = -1;
    std::uint8_t *sq_ = nullptr, *cq_ = nullptr;
    io_uring_sqe* sqes_ = nullptr;
    io_uring_cqe* cqes_ = nullptr;
    std::size_t sq_bytes_ = 0, cq_bytes_ = 0, sqe_bytes_ = 0;
    std::atomic<unsigned>*sq_head_ = nullptr, *sq_tail_ = nullptr, *cq_head_ = nullptr, *cq_tail_ = nullptr;
    unsigned* sq_array_ = nullptr;
    unsigned sq_mask_ = 0, cq_mask_ = 0, tail_ = 0;
#elif defined(STRIX_DIRECT_ROW_FETCH_WIN_IOCP)
    enum class HandleMode : std::uint8_t {
        unsupported = 0,
        disk_sync = 1,
        disk_overlapped = 2,
    };

    struct BoundHandle {
        int fd = -1;
        HANDLE handle = INVALID_HANDLE_VALUE;
        bool iocp_bound = false;
        bool overlapped = false;
    };

    // Wait until a specific OVERLAPPED IRP's IO_STATUS_BLOCK leaves STATUS_PENDING.
    // Unlike GetOverlappedResult(..., TRUE) with ov.hEvent == nullptr (which waits on the file handle and
    // can return as soon as any unrelated IRP on that handle completes), this guarantees this exact IRP
    // has finished touching its OVERLAPPED and DMA buffer before they are freed or unwound.
    static void drain_overlapped(HANDLE h, OVERLAPPED& ov) noexcept {
        if (h == nullptr || h == INVALID_HANDLE_VALUE) return;
        DWORD dummy = 0U;
        unsigned spins = 0U;
        while (!HasOverlappedIoCompleted(&ov)) {
            (void)::GetOverlappedResult(h, &ov, &dummy, FALSE);
            if (HasOverlappedIoCompleted(&ov)) break;
            if (++spins < 64U) {
                ::SwitchToThread();
            } else {
                ::Sleep(1U);
            }
        }
    }

    static void cancel_and_drain_overlapped(HANDLE h, OVERLAPPED& ov) noexcept {
        if (h == nullptr || h == INVALID_HANDLE_VALUE) return;
        (void)::CancelIoEx(h, &ov);
        drain_overlapped(h, ov);
    }

    // Query NT FileModeInformation (class 16) via ntdll.dll (no link dependency) to classify disk handles.
    // Returns HandleMode::unsupported (fail closed) for non-disk handles or whenever probing fails, so an
    // overlapped handle can never be misclassified as synchronous and handed an undrained stack OVERLAPPED.
    static HandleMode probe_handle_mode(HANDLE h) noexcept {
        if (h == nullptr || h == INVALID_HANDLE_VALUE) return HandleMode::unsupported;
        if (::GetFileType(h) != FILE_TYPE_DISK) return HandleMode::unsupported;
        struct IoStatusBlock {
            union {
                long status;
                void* pointer;
            };
            std::uintptr_t information;
        };
        struct FileModeInfo {
            unsigned long mode;
        };
        using NtQueryInformationFileFn = long(__stdcall*)(HANDLE, IoStatusBlock*, void*, unsigned long, unsigned long);
        static const NtQueryInformationFileFn query_fn = []() noexcept -> NtQueryInformationFileFn {
            HMODULE ntdll = ::GetModuleHandleW(L"ntdll.dll");
            if (!ntdll) return nullptr;
            const FARPROC raw = ::GetProcAddress(ntdll, "NtQueryInformationFile");
            if (!raw) return nullptr;
            NtQueryInformationFileFn fn = nullptr;
            static_assert(sizeof(raw) == sizeof(fn));
            std::memcpy(&fn, &raw, sizeof(fn));
            return fn;
        }();
        if (!query_fn) return HandleMode::unsupported;
        IoStatusBlock iosb{};
        FileModeInfo info{};
        constexpr unsigned long kFileModeInformation = 16UL;
        constexpr unsigned long kFileSynchronousIoAlert = 0x00000010UL;
        constexpr unsigned long kFileSynchronousIoNonalert = 0x00000020UL;
        const long st = query_fn(h, &iosb, &info, static_cast<unsigned long>(sizeof(info)), kFileModeInformation);
        if (st < 0) return HandleMode::unsupported;
        const bool is_sync = (info.mode & (kFileSynchronousIoAlert | kFileSynchronousIoNonalert)) != 0UL;
        return is_sync ? HandleMode::disk_sync : HandleMode::disk_overlapped;
    }

    // Aligned synchronous positional fallback for short/failed IOCP reads or verified synchronous disk handles.
    // Preserves 4 KiB offset, length, and buffer alignment required by FILE_FLAG_NO_BUFFERING.
    static bool read_group_sync(const BoundHandle& bh, std::uint8_t* data, const Group& g) noexcept {
        if (bh.handle == nullptr || bh.handle == INVALID_HANDLE_VALUE) return false;
        if (bh.overlapped) {
            struct ThreadEvent {
                HANDLE h = nullptr;
                ThreadEvent() noexcept : h(::CreateEventW(nullptr, TRUE, FALSE, nullptr)) {}
                ~ThreadEvent() noexcept {
                    if (h != nullptr) ::CloseHandle(h);
                }
                ThreadEvent(const ThreadEvent&) = delete;
                ThreadEvent& operator=(const ThreadEvent&) = delete;
            };
            thread_local ThreadEvent ev;
            if (ev.h == nullptr) return false;
            std::size_t got = 0U;
            while (got < g.length) {
                if ((got % page) != 0U) break;
                ::ResetEvent(ev.h);
                OVERLAPPED ov{};
                const std::uint64_t off = g.first + got;
                ov.Offset = static_cast<DWORD>(off & 0xffffffffULL);
                ov.OffsetHigh = static_cast<DWORD>(off >> 32U);
                // Low bit 1 prevents ReadFile from posting a completion packet to iocp_ on a bound handle.
                ov.hEvent = reinterpret_cast<HANDLE>(reinterpret_cast<std::uintptr_t>(ev.h) | std::uintptr_t{1});
                DWORD n = 0U;
                if (!::ReadFile(bh.handle, data + got, static_cast<DWORD>(g.length - got), nullptr, &ov)) {
                    const DWORD err = ::GetLastError();
                    if (err == ERROR_HANDLE_EOF) break;
                    if (err != ERROR_IO_PENDING) return got >= g.min_bytes;
                    if (::WaitForSingleObject(ev.h, INFINITE) != WAIT_OBJECT_0) {
                        cancel_and_drain_overlapped(bh.handle, ov);
                        return false;
                    }
                }
                if (!::GetOverlappedResult(bh.handle, &ov, &n, FALSE)) {
                    const DWORD err = ::GetLastError();
                    if (err == ERROR_HANDLE_EOF) {
                        got += static_cast<std::size_t>(n);
                        break;
                    }
                    return got >= g.min_bytes;
                }
                if (n == 0U) break;
                got += static_cast<std::size_t>(n);
            }
            return got >= g.min_bytes;
        }
        std::size_t got = 0U;
        while (got < g.length) {
            if ((got % page) != 0U) break;
            OVERLAPPED ov{};
            const std::uint64_t off = g.first + got;
            ov.Offset = static_cast<DWORD>(off & 0xffffffffULL);
            ov.OffsetHigh = static_cast<DWORD>(off >> 32U);
            DWORD n = 0U;
            if (!::ReadFile(bh.handle, data + got, static_cast<DWORD>(g.length - got), &n, &ov)) {
                const DWORD err = ::GetLastError();
                if (err == ERROR_HANDLE_EOF) break;
                if (err == ERROR_IO_PENDING) {
                    // Defense-in-depth: never unwind stack OVERLAPPED if a recycled handle is overlapped.
                    cancel_and_drain_overlapped(bh.handle, ov);
                    return false;
                }
                return got >= g.min_bytes;
            }
            if (n == 0U) break;
            got += static_cast<std::size_t>(n);
        }
        return got >= g.min_bytes;
    }

    // Resolve and cache the OS handle + IOCP binding for `fd`.
    // Contract: every bound `fd` must outlive this DirectRowFetcher. Windows aggressively recycles both CRT
    // fd numbers and OS HANDLE values after close, so comparing (fd, handle) only detects reuse onto a
    // different OS HANDLE value and cannot detect closing an fd and reopening a new file on the same HANDLE.
    // Fails closed (returns nullptr) for non-disk handles or whenever NtQueryInformationFile probing fails.
    const BoundHandle* resolve_bound(int fd) noexcept {
        if (fd < 0) return nullptr;
        const auto h = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
        if (h == nullptr || h == INVALID_HANDLE_VALUE) return nullptr;
        for (std::size_t i = 0U; i < bound_.size(); ++i) {
            if (bound_[i].fd == fd) {
                if (bound_[i].handle == h) return &bound_[i];
                // Best-effort guard when a CRT fd number is reopened on a distinct OS handle value.
                const HandleMode mode = probe_handle_mode(h);
                if (mode == HandleMode::unsupported) {
                    bound_[i] = bound_.back();
                    bound_.pop_back();
                    return nullptr;
                }
                const bool ov = (mode == HandleMode::disk_overlapped);
                bool bound_ok = false;
                if (ov && iocp_ != nullptr) {
                    const HANDLE res = ::CreateIoCompletionPort(
                        h, iocp_, static_cast<ULONG_PTR>(static_cast<std::uintptr_t>(fd)), 0U);
                    bound_ok = (res != nullptr);
                }
                bound_[i] = BoundHandle{fd, h, bound_ok, ov};
                return &bound_[i];
            }
        }
        const HandleMode mode = probe_handle_mode(h);
        if (mode == HandleMode::unsupported) return nullptr;
        const bool ov = (mode == HandleMode::disk_overlapped);
        bool bound_ok = false;
        if (ov && iocp_ != nullptr) {
            const HANDLE res = ::CreateIoCompletionPort(
                h, iocp_, static_cast<ULONG_PTR>(static_cast<std::uintptr_t>(fd)), 0U);
            bound_ok = (res != nullptr);
        }
        try {
            bound_.push_back(BoundHandle{fd, h, bound_ok, ov});
            return &bound_.back();
        } catch (...) {
            return nullptr;
        }
    }

    template <bool Staged, class Sink, class StageDone>
    void fetch_impl(std::span<const RowFetch> rows, std::span<const std::size_t> ends, Sink&& sink,
                    StageDone&& stage_done, RowFetchStats* stats) {
        if (rows.empty()) return;
        if (!usable()) throw std::runtime_error("row fetch: ring unavailable");
        const std::uint64_t slot_bytes = slot_pages * page;
        prepare_order_and_stages<Staged>(rows, ends);
        std::size_t next_stage = 0U;
        const bool track_stage_groups = Staged && ends.size() <= 64U;
        std::size_t next = 0U, in_flight = 0U;
        bool failed = false;
        std::exception_ptr delivery_error;
        RowFetchStats s;
        const auto flush_stages = [&]() {
            if constexpr (Staged) {
                while (!failed && next_stage < ends.size() && stage_rem_rows_[next_stage] == 0U) {
                    const std::size_t s_done = next_stage++;
                    try { stage_done(s_done); }
                    catch (...) { delivery_error = std::current_exception(); failed = true; }
                }
            }
        };
        const auto deliver = [&](const Group& g, const std::uint8_t* data) {
            for (std::size_t k = g.begin; k < g.end; ++k) {
                const std::uint32_t idx = order_[k];
                const RowFetch& r = rows[idx];
                sink(idx, data + (r.offset - g.first));
                if constexpr (Staged) --stage_rem_rows_[row_stage_[idx]];
            }
        };
        flush_stages();  // release any leading empty stages before issuing I/O
        while ((!failed && next < rows.size()) || in_flight != 0U) {
            while (!failed && next < rows.size() && !free_.empty()) {
                const Group g = build_next_group<Staged>(rows, next, track_stage_groups, ends.size());
                const unsigned slot = free_.back();
                free_.pop_back();
                groups_[slot] = g;
                std::uint8_t* data = buffers_ + std::size_t{slot} * slot_bytes;
                ++s.reads;
                s.read_bytes += g.length;
                s.shared += g.end - g.begin - 1U;

                const BoundHandle* bh = resolve_bound(g.fd);
                if (!bh) {
                    release_group_stages<Staged>(g, track_stage_groups);
                    free_.push_back(slot);
                    failed = true;
                    break;
                }
                if (!bh->iocp_bound) {
                    // Safe synchronous fallback if a multi-FD caller supplies a non-overlapped handle
                    // (or a handle already associated with another completion port).
                    release_group_stages<Staged>(g, track_stage_groups);
                    const bool ok = read_group_sync(*bh, data, g);
                    if (ok && !failed) {
                        try { deliver(g, data); }
                        catch (...) { delivery_error = std::current_exception(); failed = true; }
                    } else {
                        failed = true;
                    }
                    free_.push_back(slot);
                    flush_stages();
                    continue;
                }

                OVERLAPPED& ov = overlapped_[slot];
                std::memset(&ov, 0, sizeof(ov));
                ov.Offset = static_cast<DWORD>(g.first & 0xffffffffULL);
                ov.OffsetHigh = static_cast<DWORD>(g.first >> 32U);
                slot_handle_[slot] = bh->handle;
                const BOOL issued = ::ReadFile(bh->handle, data, g.length, nullptr, &ov);
                if (issued || ::GetLastError() == ERROR_IO_PENDING) {
                    // Without FILE_SKIP_COMPLETION_PORT_ON_SUCCESS, both synchronous TRUE and ERROR_IO_PENDING
                    // post a completion packet to iocp_.
                    ++in_flight;
                } else {
                    // Immediate ReadFile error (e.g. ERROR_HANDLE_EOF) does not queue an IOCP completion.
                    slot_handle_[slot] = INVALID_HANDLE_VALUE;
                    release_group_stages<Staged>(g, track_stage_groups);
                    const bool ok = !failed && read_group_sync(*bh, data, g);
                    if (ok && !failed) {
                        try { deliver(g, data); }
                        catch (...) { delivery_error = std::current_exception(); failed = true; }
                    } else {
                        failed = true;
                    }
                    free_.push_back(slot);
                    flush_stages();
                }
            }

            if (in_flight == 0U) {
                flush_stages();
                continue;
            }

            ULONG removed = 0U;
            const ULONG want_max = static_cast<ULONG>(std::min<std::size_t>(completions_.size(), in_flight));
            if (!::GetQueuedCompletionStatusEx(iocp_, completions_.data(), want_max, &removed, INFINITE, FALSE)) {
                const DWORD err = ::GetLastError();
                if (err == WAIT_TIMEOUT || err == WAIT_IO_COMPLETION) continue;
                // Fatal IOCP failure: cancel every in-flight IRP first, then drain each slot until
                // HasOverlappedIoCompleted(&overlapped_[slot]) is true before releasing buffers_ / overlapped_.
                for (std::size_t slot = 0U; slot < groups_.size(); ++slot) {
                    if (slot_handle_[slot] != INVALID_HANDLE_VALUE) {
                        (void)::CancelIoEx(slot_handle_[slot], &overlapped_[slot]);
                    }
                }
                for (std::size_t slot = 0U; slot < groups_.size(); ++slot) {
                    if (slot_handle_[slot] != INVALID_HANDLE_VALUE) {
                        drain_overlapped(slot_handle_[slot], overlapped_[slot]);
                        slot_handle_[slot] = INVALID_HANDLE_VALUE;
                    }
                }
                close_ring();
                if (delivery_error) std::rethrow_exception(delivery_error);
                throw std::runtime_error("row fetch: GetQueuedCompletionStatusEx: Win32 error " + std::to_string(err));
            }

            const auto base_addr = reinterpret_cast<std::uintptr_t>(overlapped_.data());
            const auto span_bytes = overlapped_.size() * sizeof(OVERLAPPED);
            for (ULONG c = 0U; c < removed; ++c) {
                const OVERLAPPED_ENTRY& entry = completions_[c];
                if (entry.lpOverlapped == nullptr) continue;
                const auto ov_addr = reinterpret_cast<std::uintptr_t>(entry.lpOverlapped);
                if (ov_addr < base_addr || ov_addr - base_addr >= span_bytes ||
                    ((ov_addr - base_addr) % sizeof(OVERLAPPED)) != 0U) {
                    continue;
                }
                const auto slot = static_cast<unsigned>((ov_addr - base_addr) / sizeof(OVERLAPPED));
                slot_handle_[slot] = INVALID_HANDLE_VALUE;
                const Group g = groups_[slot];
                std::uint8_t* data = buffers_ + std::size_t{slot} * slot_bytes;
                --in_flight;
                release_group_stages<Staged>(g, track_stage_groups);

                // OVERLAPPED::Internal holds the completed NTSTATUS (0 = STATUS_SUCCESS, 0xC0000011 = STATUS_END_OF_FILE).
                const auto ntstatus = static_cast<long>(entry.lpOverlapped->Internal);
                constexpr long kStatusEndOfFile = static_cast<long>(0xC0000011UL);
                bool ok = (ntstatus >= 0L || ntstatus == kStatusEndOfFile) &&
                          entry.dwNumberOfBytesTransferred >= g.min_bytes;
                if (!ok && !failed) {
                    const BoundHandle* bh = resolve_bound(g.fd);
                    ok = bh != nullptr && read_group_sync(*bh, data, g);
                }
                if (ok && !failed) {
                    try { deliver(g, data); }
                    catch (...) { delivery_error = std::current_exception(); failed = true; }
                } else {
                    failed = true;
                }
                free_.push_back(slot);
            }
            flush_stages();
        }
        s.rows = rows.size();
        if (delivery_error) std::rethrow_exception(delivery_error);
        if (failed) throw std::runtime_error("row fetch: direct read failed");
        if (stats) *stats = s;
    }

    bool ring_ready() const noexcept { return iocp_ != nullptr && buffers_ != nullptr; }

    bool open(int fd, unsigned depth) {
        iocp_ = ::CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0U, 1U);
        if (iocp_ == nullptr) return false;
        buffers_ = static_cast<std::uint8_t*>(::_aligned_malloc(std::size_t{depth} * slot_pages * page, page));
        if (buffers_ == nullptr) {
            close_ring();
            return false;
        }
        if (fd >= 0) {
            const BoundHandle* bh = resolve_bound(fd);
            if (!bh || !bh->iocp_bound) {
                close_ring();
                return false;
            }
        }
        fd_ = fd;
        groups_.resize(depth);
        overlapped_.resize(depth);
        slot_handle_.assign(depth, INVALID_HANDLE_VALUE);
        completions_.resize(depth);
        free_.clear();
        free_.reserve(depth);
        for (unsigned i = 0U; i < depth; ++i) free_.push_back(i);
        return true;
    }

    void close_ring() noexcept {
        if (iocp_ != nullptr) {
            ::CloseHandle(iocp_);
            iocp_ = nullptr;
        }
        if (buffers_ != nullptr) {
            ::_aligned_free(buffers_);
            buffers_ = nullptr;
        }
        bound_.clear();
        groups_.clear();
        overlapped_.clear();
        slot_handle_.clear();
        completions_.clear();
        free_.clear();
    }

    HANDLE iocp_ = nullptr;
    std::vector<BoundHandle> bound_;
    std::vector<OVERLAPPED> overlapped_;
    std::vector<HANDLE> slot_handle_;
    std::vector<OVERLAPPED_ENTRY> completions_;
#else
    template <bool Staged, class Sink, class StageDone>
    void fetch_impl(std::span<const RowFetch> rows, std::span<const std::size_t> ends, Sink&& sink,
                    StageDone&& stage_done, RowFetchStats* stats) {
        (void)rows;
        (void)ends;
        (void)sink;
        (void)stage_done;
        (void)stats;
        throw std::logic_error("row fetch: no ring on this system");
    }
    bool ring_ready() const noexcept { return false; }
    void close_ring() noexcept {}
#endif

#ifdef STRIX_DIRECT_ROW_FETCH_ACTIVE
    int fd_ = -1;
    std::uint8_t* buffers_ = nullptr;
    std::vector<Group> groups_;
    std::vector<unsigned> free_;
    std::vector<std::uint32_t> order_;
    std::vector<std::uint32_t> row_stage_;
    std::vector<std::size_t> stage_rem_rows_;
    std::vector<std::size_t> stage_in_flight_;
#endif
};

}  // namespace strix::core
