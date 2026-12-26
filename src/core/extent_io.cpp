#include "strix/tier/extent_io.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <future>
#include <new>
#include <stdexcept>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#ifdef STRIX_HAVE_LIBURING
#include <liburing.h>
#endif
#endif

namespace strix::tier {
namespace {
std::size_t blocks_per_extent(std::size_t bytes) {
    if (bytes == 4608) return 8;
    if (bytes == extent_page || bytes == 8192) return 1;
    throw std::invalid_argument("unsupported extent record size");
}
} // namespace
ExtentSlice map_block(std::uint64_t id, std::size_t record_bytes) {
    const auto count = blocks_per_extent(record_bytes);
    const auto size = count * record_bytes;
    const auto extent = id / count;
    if (extent >= INT64_MAX / size) throw std::overflow_error("extent beyond file offset limit");
    return {extent, extent * size, static_cast<std::size_t>(id % count) * record_bytes, record_bytes};
}

ExtentPlan plan_extents(std::span<const std::uint64_t> ids, std::size_t record_bytes, double max_read_amplification) {
    blocks_per_extent(record_bytes);
    if (!std::isfinite(max_read_amplification) || max_read_amplification < 1)
        throw std::invalid_argument("invalid read amplification");
    std::vector<std::uint64_t> sorted(ids.begin(), ids.end());
    std::ranges::sort(sorted);
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    ExtentPlan plan;
    std::uint64_t useful = 0;
    for (auto id : sorted) {
        const auto block = map_block(id, record_bytes);
        const auto start = block.extent_offset + block.offset;
        const auto first = start / extent_page * extent_page;
        const auto end = (start + record_bytes + extent_page - 1) / extent_page * extent_page;
        plan.logical_bytes += record_bytes;
        if (!plan.reads.empty()) {
            auto &prev = plan.reads.back();
            const auto length = end - prev.offset;
            if (first <= prev.offset + prev.length ||
                static_cast<double>(length) <= max_read_amplification * static_cast<double>(useful + record_bytes)) {
                useful += record_bytes;
                prev.length = length;
                continue;
            }
        }
        plan.reads.push_back({first, end - first});
        useful = record_bytes;
    }
    for (auto range : plan.reads)
        plan.physical_bytes += range.length;
    return plan;
}

namespace {
std::error_code os_error() {
#ifdef _WIN32
    return {static_cast<int>(GetLastError()), std::system_category()};
#else
    return {errno, std::generic_category()};
#endif
}

struct Slab {
    std::byte *data = nullptr;
    std::size_t capacity = 0, length = 0;
    SlabState state = SlabState::FREE;
    ExtentTicket ticket{};
    bool cancelled = false, writing = false, locked = false;
    std::future<void> task;
#ifdef STRIX_HAVE_LIBURING
    io_uring ring{};
    bool initialized = false, broken = false;
#endif

    void allocate(std::size_t bytes, ExtentStats &receipt) {
#ifdef _WIN32
        void *mem = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!mem) throw std::system_error(os_error(), "extent slab alloc");
        data = static_cast<std::byte *>(mem);
        if (VirtualLock(data, bytes)) {
            locked = true;
            receipt.pinned = true;
        } else if (!receipt.pin_fallback) {
            receipt.pin_fallback = os_error();
        }
#else
        void *mem = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) throw std::system_error(os_error(), "extent slab alloc");
        data = static_cast<std::byte *>(mem);
        if (mlock(data, bytes) == 0) {
            locked = true;
            receipt.pinned = true;
        } else if (!receipt.pin_fallback) {
            receipt.pin_fallback = os_error();
        }
#endif
        capacity = bytes;
    }
    ~Slab() {
        if (task.valid()) task.wait();
#ifdef STRIX_HAVE_LIBURING
        if (initialized) io_uring_queue_exit(&ring);
#endif
        if (data && capacity) {
#ifdef _WIN32
            if (locked) VirtualUnlock(data, capacity);
            VirtualFree(data, 0, MEM_RELEASE);
#else
            if (locked) munlock(data, capacity);
            munmap(data, capacity);
#endif
        }
    }
};

struct File {
#ifdef _WIN32
    HANDLE handle = INVALID_HANDLE_VALUE;
    ~File() {
        if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
    }
    bool open(const std::filesystem::path &path, bool direct, bool read_only) {
        handle = CreateFileW(path.c_str(), GENERIC_READ | (read_only ? 0U : GENERIC_WRITE), FILE_SHARE_READ, nullptr,
                             read_only ? OPEN_EXISTING : OPEN_ALWAYS,
                             FILE_FLAG_OVERLAPPED | (direct ? FILE_FLAG_NO_BUFFERING : 0U), nullptr);
        return handle != INVALID_HANDLE_VALUE;
    }
    void transfer(Slab &slab, std::uint64_t offset) const {
        OVERLAPPED op{};
        op.Offset = static_cast<DWORD>(offset);
        op.OffsetHigh = static_cast<DWORD>(offset >> 32);
        op.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!op.hEvent) throw std::system_error(os_error(), "extent event");
        const auto bytes = static_cast<DWORD>(slab.length);
        DWORD done = 0;
        const BOOL ok = slab.writing ? WriteFile(handle, slab.data, bytes, nullptr, &op)
                                     : ReadFile(handle, slab.data, bytes, nullptr, &op);
        std::error_code error;
        if (!ok && GetLastError() != ERROR_IO_PENDING)
            error = os_error();
        else if (!GetOverlappedResult(handle, &op, &done, TRUE))
            error = os_error();
        CloseHandle(op.hEvent);
        if (error) throw std::system_error(error, "extent transfer");
        if (done != bytes) throw std::runtime_error("short extent transfer");
    }
#else
    int fd = -1;
    bool direct_mode = false;
    ~File() {
        if (fd >= 0) close(fd);
    }
    bool open(const std::filesystem::path &path, bool direct, bool read_only) {
        int flags = read_only ? O_RDONLY : O_RDWR | O_CREAT;
#ifdef O_DIRECT
        if (direct) flags |= O_DIRECT;
#else
        if (direct) {
            errno = ENOTSUP;
            return false;
        }
#endif
        fd = ::open(path.c_str(), flags | O_CLOEXEC, 0600);
        if (fd >= 0) direct_mode = direct;
        return fd >= 0;
    }
    void transfer(Slab &slab, std::uint64_t offset) const {
        if (offset > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()) ||
            slab.length > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()) - offset)
            throw std::overflow_error("extent offset");
        std::size_t total = 0;
        while (total < slab.length) {
            const std::size_t remaining = slab.length - total;
            const std::uint64_t cur_offset = offset + total;
            std::byte *cur_ptr = slab.data + total;
            ssize_t done = 0;
#ifdef STRIX_HAVE_LIBURING
            if (slab.broken) throw std::runtime_error("extent queue unavailable after failure");
            if (slab.initialized) {
                auto &ring = slab.ring;
                auto *entry = io_uring_get_sqe(&ring);
                if (!entry) throw std::runtime_error("extent queue full");
                const auto size = static_cast<unsigned>(remaining);
                if (slab.writing)
                    io_uring_prep_write(entry, fd, cur_ptr, size, cur_offset);
                else
                    io_uring_prep_read(entry, fd, cur_ptr, size, cur_offset);
                int result = io_uring_submit(&ring);
                io_uring_cqe *completion = nullptr;
                if (result == 1) {
                    do {
                        result = io_uring_wait_cqe(&ring, &completion);
                    } while (result == -EINTR);
                }
                if (!completion) {
                    io_uring_queue_exit(&ring);
                    slab.initialized = false;
                    slab.broken = true;
                    throw std::system_error(result < 0 ? -result : EIO, std::generic_category(), "extent queue");
                }
                done = completion->res;
                io_uring_cqe_seen(&ring, completion);
                if (done < 0)
                    throw std::system_error(static_cast<int>(-done), std::generic_category(), "extent completion");
            } else
#endif
            {
                const auto pos = static_cast<off_t>(cur_offset);
                do {
                    done = slab.writing ? pwrite(fd, cur_ptr, remaining, pos) : pread(fd, cur_ptr, remaining, pos);
                } while (done < 0 && errno == EINTR);
                if (done < 0) throw std::system_error(os_error(), "extent transfer");
            }
            if (done == 0 || (direct_mode && (static_cast<std::size_t>(done) % extent_page != 0)))
                throw std::runtime_error("short extent transfer");
            total += static_cast<std::size_t>(done);
        }
    }
#endif
};
} // namespace

struct ExtentIo::Impl {
    File file;
    ExtentStats receipt;
    std::uint64_t serial = 0;
    bool read_only = false;
    std::array<Slab, 2> slabs;

    Slab &require(ExtentTicket ticket, SlabState expected) {
        auto &slab = slabs.at(ticket.slot);
        if (slab.ticket != ticket || slab.state != expected) throw std::logic_error("invalid extent ticket or state");
        return slab;
    }
    ExtentTicket submit(ExtentRange range, std::uint32_t generation, const std::byte *input) {
        if (!range.length || range.length > slabs.front().capacity || range.length % extent_page ||
            range.offset % extent_page || range.offset > INT64_MAX - range.length)
            throw std::invalid_argument("invalid extent range or slab capacity");
        for (std::size_t i = 0; i < slabs.size(); ++i) {
            auto &slab = slabs[i];
            if (slab.state != SlabState::FREE) continue;
            slab.ticket = {i, generation, ++serial};
            slab.length = static_cast<std::size_t>(range.length);
            slab.writing = input != nullptr;
            slab.cancelled = false;
            if (input) std::memcpy(slab.data, input, slab.length);
            slab.task = std::async(std::launch::async, [this, &slab, range] { file.transfer(slab, range.offset); });
            slab.state = SlabState::IO_ACTIVE;
            return slab.ticket;
        }
        throw std::runtime_error("no free extent slab");
    }
};

ExtentIo::ExtentIo(const std::filesystem::path &path, std::size_t slab_bytes, bool direct, bool read_only)
    : impl_(std::make_unique<Impl>()) {
    if (!slab_bytes || slab_bytes % extent_page || slab_bytes > INT32_MAX)
        throw std::invalid_argument("invalid extent slab size");
    auto &stats = impl_->receipt;
    impl_->read_only = read_only;
    for (auto &slab : impl_->slabs)
        slab.allocate(slab_bytes, stats);
    stats.direct_requested = direct;
    if (direct) {
        stats.direct = impl_->file.open(path, true, read_only);
        if (!stats.direct) stats.direct_fallback = os_error();
    }
    if (!stats.direct && !impl_->file.open(path, false, read_only))
        throw std::system_error(os_error(), "open extent file");
#ifdef STRIX_HAVE_LIBURING
    for (auto &slab : impl_->slabs) {
        const int rc = io_uring_queue_init(1, &slab.ring, 0);
        if (rc < 0) {
            stats.uring_fallback = {-rc, std::generic_category()};
            for (auto &prior : impl_->slabs) {
                if (prior.initialized) io_uring_queue_exit(&prior.ring);
                prior.initialized = false;
            }
            break;
        }
        slab.initialized = true;
    }
    stats.uring = !stats.uring_fallback;
#elif defined(__linux__)
    stats.uring_fallback = std::make_error_code(std::errc::not_supported);
#endif
}
ExtentIo::~ExtentIo() {
    for (auto &slab : impl_->slabs) {
        if (slab.task.valid()) slab.task.wait();
    }
}
ExtentTicket ExtentIo::read(ExtentRange range, std::uint32_t generation) {
    return impl_->submit(range, generation, nullptr);
}
ExtentTicket ExtentIo::write(std::uint64_t offset, std::span<const std::byte> data, std::uint32_t generation) {
    if (impl_->read_only) throw std::logic_error("read-only extent file");
    return impl_->submit({offset, data.size()}, generation, data.data());
}
void ExtentIo::cancel(std::uint32_t generation) {
    for (auto &slab : impl_->slabs) {
        if (slab.state == SlabState::FREE || slab.ticket.generation != generation || slab.cancelled) continue;
        slab.cancelled = true;
        ++impl_->receipt.cancelled;
        if (slab.state == SlabState::READY) slab.state = SlabState::FREE;
    }
}
bool ExtentIo::wait(ExtentTicket ticket) {
    auto &slab = impl_->require(ticket, SlabState::IO_ACTIVE);
    auto &stats = impl_->receipt;
    try {
        slab.task.get();
    } catch (...) {
        ++stats.failed;
        slab.state = SlabState::FREE;
        throw;
    }
    (slab.writing ? stats.written_bytes : stats.read_bytes) += slab.length;
    slab.state = slab.cancelled || slab.writing ? SlabState::FREE : SlabState::READY;
    return !slab.cancelled;
}
std::span<const std::byte> ExtentIo::begin_copy(ExtentTicket ticket) {
    auto &slab = impl_->require(ticket, SlabState::READY);
    slab.state = SlabState::GPU_COPY_ACTIVE;
    return {slab.data, slab.length};
}
void ExtentIo::finish_copy(ExtentTicket ticket) {
    impl_->require(ticket, SlabState::GPU_COPY_ACTIVE).state = SlabState::FREE;
}
SlabState ExtentIo::state(std::size_t slot) const { return impl_->slabs.at(slot).state; }
ExtentStats ExtentIo::stats() const { return impl_->receipt; }
} // namespace strix::tier
