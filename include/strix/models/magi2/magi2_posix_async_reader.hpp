#pragma once

#include "strix/models/magi2/magi2_geometry.hpp"

#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <new>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strix::magi2 {

inline constexpr Bytes io_alignment = 4096;
constexpr Bytes io_floor(Bytes n) { return n - n % io_alignment; }
constexpr Bytes io_ceil(Bytes n) {
    if (n > UINT64_MAX - (io_alignment - 1))
        throw std::overflow_error("aligned extent");
    return io_floor(n + io_alignment - 1);
}

// Backends return the number of valid bytes (short final page allowed).
// Each source may refer to a different shard. Keep descriptors alive through I/O.
using ExpertRead = std::function<std::size_t(int, Bytes, std::byte*, std::size_t)>;

#if defined(__unix__) || defined(__APPLE__)
class PosixExpertFile {
    int fd_;
public:
    explicit PosixExpertFile(const char* path, bool direct = false) {
        int flags = O_RDONLY | O_CLOEXEC;
#if defined(__linux__) && defined(O_DIRECT)
        if (direct) flags |= O_DIRECT;
#else
        if (direct) throw std::invalid_argument("direct reads unavailable");
#endif
        fd_ = ::open(path, flags);
        if (fd_ < 0) throw std::system_error(errno, std::generic_category(), "open");
    }
    PosixExpertFile(const PosixExpertFile&) = delete;
    PosixExpertFile& operator=(const PosixExpertFile&) = delete;
    ~PosixExpertFile() { ::close(fd_); }
    int fd() const { return fd_; }
};

inline std::size_t expert_pread(int fd, Bytes offset, std::byte* dst, std::size_t size) {
    constexpr auto limit = static_cast<Bytes>((std::numeric_limits<off_t>::max)());
    if (offset > limit || size > limit - offset) throw std::overflow_error("pread offset");
    std::size_t done = 0;
    while (done < size) {
        const auto n = ::pread(fd, dst + done, size - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::system_error(errno, std::generic_category(), "pread");
        }
        if (!n) break;
        done += static_cast<std::size_t>(n);
        if (done % io_alignment) break; // don't issue an unaligned direct retry
    }
    return done;
}
#endif

// One scheduler owns tickets. A worker drains confirmed misses first, then
// speculative reads, FIFO within each class. Depth includes ready/pinned slots.
// Finish all consumers and their fences before destroying the reader.
class PosixAsyncReader {
public:
    struct Key {
        unsigned layer, head, expert;
        bool operator==(const Key&) const = default;
    };
    struct Source {
        int fd;
        Bytes offset;
        bool operator==(const Source&) const = default;
    };
    using Sources = std::array<Source, span_bytes.size()>;
    using Ticket = Bytes;
    // Nonblocking event query, called under lock. Must cover all assigned rows.
    using Fence = std::function<bool(Ticket)>;

private:
    struct alignas(io_alignment) Buffer { std::byte data[slot_bytes]; };
    enum class State { empty, queued, reading, ready, failed };
    struct Slot {
        Key key{};
        Sources sources{};
        Ticket id{};
        Bytes rows{};
        bool confirmed{};
        State state{};
        std::exception_ptr error;
    };
    std::vector<Slot> slots_;
    std::unique_ptr<Buffer[]> buffers_;
    std::unique_ptr<Buffer> scratch_;
    ExpertRead read_;
    Fence fence_;
    Ticket last_{};
    std::mutex mutex_;
    std::condition_variable changed_;
    bool stopping_{};
    std::thread worker_;

    Slot& lookup(Ticket id) {
        for (auto& s : slots_)
            if (id && s.id == id) return s;
        throw std::invalid_argument("expired expert ticket");
    }

    Slot* next() {
        Slot* best = nullptr;
        for (auto& s : slots_) {
            if (s.state != State::queued) continue;
            if (!best || (s.confirmed != best->confirmed ? s.confirmed : s.id < best->id))
                best = &s;
        }
        return best;
    }

    void load(const Sources& sources, Buffer& buffer) {
        for (std::size_t i = 0; i < sources.size(); ++i) {
            const auto [fd, offset] = sources[i];
            const auto start = io_floor(offset);
            const auto skip = offset - start;
            const auto needed = skip + span_bytes[i];
            const auto length = io_ceil(needed);
            if (start > UINT64_MAX - length) throw std::overflow_error("expert extent");
            auto* dst = buffer.data + slot_offsets[i];
            // Shard headers can shift a projection off a page boundary.
            if (skip && !scratch_) scratch_.reset(new Buffer);
            auto* target = skip ? scratch_->data : dst;
            if (read_(fd, start, target, length) < needed)
                throw std::runtime_error("short expert read");
            if (skip) std::memcpy(dst, target + skip, span_bytes[i]);
        }
    }

    void run() {
        std::unique_lock lock(mutex_);
        for (;;) {
            changed_.wait(lock, [&] { return stopping_ || next(); });
            auto* s = next();
            if (!s) return;
            s->state = State::reading;
            auto& buffer = buffers_[static_cast<std::size_t>(s - slots_.data())];
            lock.unlock();
            std::exception_ptr error;
            try { load(s->sources, buffer); }
            catch (...) { error = std::current_exception(); }
            lock.lock();
            s->error = error;
            s->state = error ? State::failed : State::ready;
            changed_.notify_all();
        }
    }

public:
    // On Linux an io_uring adapter can supply ExpertRead and await its CQE
    // on the worker before returning. No dependency on liburing or HIP.
    PosixAsyncReader(std::size_t depth, ExpertRead read, Fence fence = {})
        : slots_(depth), buffers_(new Buffer[depth]), read_(std::move(read)),
          fence_(std::move(fence)) {
        if (!depth || !read_) throw std::invalid_argument("invalid reader configuration");
        worker_ = std::thread([this] { run(); });
    }
    ~PosixAsyncReader() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        changed_.notify_all();
        worker_.join();
    }

    // Zero rows means speculative. Duplicate assignments share one ticket
    // even at capacity. Evict explicitly to make room after backpressure.
    std::optional<Ticket> submit(Key key, const Sources& sources, Bytes rows = 1) {
        std::lock_guard lock(mutex_);
        Slot* free_slot = nullptr;
        for (auto& s : slots_) {
            if (!s.id) {
                if (!free_slot) free_slot = &s;
            } else if (s.key == key) {
                if (s.sources != sources) throw std::invalid_argument("conflicting expert ranges");
                if (rows > UINT64_MAX - s.rows) throw std::overflow_error("expert rows");
                s.rows += rows;
                s.confirmed |= rows != 0;
                return s.id;
            }
        }
        if (!free_slot) return {};
        if (last_ == UINT64_MAX) throw std::overflow_error("expert ticket");
        *free_slot = Slot{key, sources, ++last_, rows, rows != 0, State::queued, {}};
        changed_.notify_all();
        return last_;
    }

    // Packed bytes remain valid until successful eviction.
    const std::byte* wait(Ticket id) {
        std::unique_lock lock(mutex_);
        auto& s = lookup(id);
        changed_.wait(lock, [&] { return s.state == State::ready || s.state == State::failed; });
        if (s.error) std::rethrow_exception(s.error);
        return buffers_[static_cast<std::size_t>(&s - slots_.data())].data;
    }

    void complete(Ticket id, Bytes rows = 1) {
        std::lock_guard lock(mutex_);
        auto& s = lookup(id);
        if (s.state != State::ready || !rows || rows > s.rows)
            throw std::logic_error("invalid expert completion");
        s.rows -= rows;
    }

    bool evict(Ticket id) {
        std::lock_guard lock(mutex_);
        auto& s = lookup(id);
        // Failed reads never published bytes, so their assignments are cancelled.
        if (s.state != State::failed &&
            (s.state != State::ready || s.rows || (fence_ && !fence_(id)))) return false;
        s = {};
        return true;
    }
};
} // namespace strix::magi2
