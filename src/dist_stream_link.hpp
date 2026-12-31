#pragma once

// Integrity of one USB4 host stream (a byte stream between the two ranks).
//
// The link below the stream can lose a whole frame without any error on either side (the NHI reports damaged frames,
// but a packet dropped on the way never arrives), so a byte stream with a hole either stalls (the tail never comes)
// or shifts every later byte into the wrong message. Every byte of the host path therefore travels in units:
//
//   DATA    header (sequence number, message size and offset, payload CRC32C, header CRC32C) + payload (one piece)
//   ACK     cumulative: the receiver accepted every piece before `seq`
//   NACK    the receiver saw damage (bad header, payload CRC, a gap in the sequence, or a unit that stopped arriving)
//           and wants every piece again from `seq`
//   RESYNC  the sender's answer to a NACK: the resend round `epoch` starts here, at piece `seq`
//
// The receiver accepts pieces strictly in order, so a lost frame costs one NACK and a resend from the damaged piece
// (go-back-N) and never reaches the caller. After a NACK the receiver drops bytes until it finds the RESYNC of a
// newer round (headers are found by magic + header CRC at any byte offset). A sender keeps every piece until it is
// acknowledged: in the caller's buffer while the call lasts, then (if the peer has not acknowledged it within a short
// linger, i.e. the peer is not receiving yet) in a copy, so `send` keeps its meaning (it returns when the bytes are
// handed over, not when the peer has read them). A piece that needs more than `attempts` resends is a hard error,
// and so is damage to a small message sent without a copy (see begin_send). A message is never sent without a copy
// behind pieces that are still resendable: everything from the oldest unacknowledged retained piece on can be sent again.
//
// Threads: at most one sending and one receiving thread per link (the transport's contract), and either may pump the
// other direction (a sender reads ACKs, a receiver writes ACKs). Locks: no thread ever blocks on tx_mutex_ or rx_mutex_
// while it holds the other; ctl_mutex_ is a leaf. Link::Exclusive (the eager loop's guard) owns both side locks at once,
// taken with try_lock only, and then drives the whole exchange without taking any lock again.
//
// Message digests: every piece's CRC-32C is computed once, where the piece is sent or accepted. The link folds those
// piece CRCs into the CRC-32C of the whole message (crc_append: one carry-less multiply per piece, no second pass over
// the payload), so a layer above can compare whole-message checksums without reading the bytes again.

#include "strix/dist/communicator.hpp"
#include "strix/env_flags.hpp"
#include "xport/crc32c_fold.hpp"

#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::dist::link {

inline constexpr std::uint64_t unit_magic = 0x31544e55584e5453ULL;  // "STNXUNT1"
inline constexpr std::uint32_t kind_data = 1U, kind_ack = 2U, kind_nack = 3U, kind_resync = 4U, kind_abort = 5U;
inline constexpr std::uint32_t flag_ack = 1U;   // DATA: kept by the sender until acknowledged (resendable)
inline constexpr std::uint32_t flag_lazy = 2U;  // DATA: nobody waits for this ACK: it may ride on the next unit out

struct Unit {
    std::uint64_t magic = unit_magic;
    std::uint32_t kind = 0;
    std::uint32_t flags = 0;
    std::uint64_t seq = 0;      // DATA: piece number; ACK: pieces accepted (cumulative); NACK / RESYNC: next piece
    std::uint64_t epoch = 0;    // RESYNC: resend round (increasing per direction); NACK: the last round received
    std::uint64_t message = 0;  // DATA: bytes of the message the piece belongs to
    std::uint64_t offset = 0;   // DATA: offset of the piece in that message
    std::uint32_t size = 0;     // DATA: payload bytes after the header
    std::uint32_t payload_crc = 0;
    std::uint32_t attempt = 0;  // DATA: 0 first transmission, n the n-th resend of this piece
    std::uint32_t header_crc = 0;
};
static_assert(sizeof(Unit) == 64);

// What a stream errno means for the pair (the transport's failure texts).
inline std::string errno_text(int error) {
    switch (error) {
    case ENODEV: return "ENODEV: the stream device is gone (link unplugged or controller reset)";
    case ETIMEDOUT: return "ETIMEDOUT: the driver timed out (peer or domain gone)";
    case ENXIO: return "ENXIO: no stream attached (peer service gone)";
    case ENOMEM: return "ENOMEM: the driver could not allocate the stream rings (memory pressure)";
    case EPIPE: return "EPIPE: the peer closed the stream (its rank failed or exited)";
    case ECONNRESET: return "ECONNRESET: the peer closed the stream (its rank failed or exited)";
    default: return std::strerror(error);
    }
}

inline std::uint32_t unit_crc(const Unit& u) noexcept {
    return crc32c(std::span<const std::byte>(reinterpret_cast<const std::byte*>(&u), offsetof(Unit, header_crc)));
}
inline Unit sealed(Unit u) noexcept {
    u.header_crc = unit_crc(u);
    return u;
}
inline bool valid(const Unit& u) noexcept {
    if (u.magic != unit_magic || u.kind < kind_data || u.kind > kind_abort || u.header_crc != unit_crc(u)) return false;
    if (u.kind == kind_abort) {
        const auto notice = pair::decode_failure(u.flags);
        return notice && notice->rank < pair::Failure::unknown_rank && u.size == 0U && u.seq == 0U && u.epoch == 0U &&
               u.message == 0U && u.offset == 0U && u.payload_crc == 0U && u.attempt == 0U;
    }
    return u.kind != kind_data || (u.offset <= u.message && u.size <= u.message - u.offset);
}

// ---- CRC-32C of a run from the CRC-32Cs of its parts (GF(2) arithmetic modulo the Castagnoli generator) ----
// a * b modulo the generator, reflected (bit 31 is x^0): one carry-less multiply and one CRC32 step where the CPU has
// them, else the bit loop of xport::crc32c_multiply. Same value either way (tests compare them).
#if defined(__x86_64__)
__attribute__((target("pclmul,sse4.2"))) inline std::uint32_t gf_multiply_clmul(std::uint32_t a, std::uint32_t b) noexcept {
    // The 63-bit carry-less product, moved up one bit, is a * b as a reflected 64-bit polynomial H * x^32 + L (H: the
    // low word). CRC32 of H from a zero register is (H * x^32) mod P.
    const __m128i product = _mm_clmulepi64_si128(_mm_cvtsi32_si128(static_cast<int>(a)), _mm_cvtsi32_si128(static_cast<int>(b)), 0x00);
    const auto v = static_cast<std::uint64_t>(_mm_cvtsi128_si64(product)) << 1U;
    return _mm_crc32_u32(0U, static_cast<std::uint32_t>(v)) ^ static_cast<std::uint32_t>(v >> 32U);
}
#endif
inline std::uint32_t gf_multiply(std::uint32_t a, std::uint32_t b) noexcept {
#if defined(__x86_64__)
    static const bool fast = __builtin_cpu_supports("pclmul") && __builtin_cpu_supports("sse4.2");
    if (fast) return gf_multiply_clmul(a, b);
#endif
    return xport::crc32c_multiply(a, b);
}
// x^(8 * bytes) modulo the generator (xport::crc32c_shift): the factor that moves a CRC past `bytes` following bytes.
inline std::uint32_t crc_shift(std::uint64_t bytes) noexcept {
    static const auto powers = [] {  // x^(8 * 2^i)
        std::array<std::uint32_t, 64> t{};
        std::uint32_t power = 0x00800000U;
        for (auto& p : t) {
            p = power;
            power = xport::crc32c_multiply(power, power);
        }
        return t;
    }();
    std::uint32_t result = 0x80000000U;  // x^0
    for (unsigned bit = 0; bytes != 0U; bytes >>= 1U, ++bit)
        if ((bytes & 1U) != 0U) result = result == 0x80000000U ? powers[bit] : gf_multiply(result, powers[bit]);
    return result;
}
// crc(A || B) from crc(A), crc(B) and shift = crc_shift(|B|).
inline std::uint32_t crc_append(std::uint32_t head, std::uint32_t tail, std::uint32_t shift) noexcept {
    return gf_multiply(shift, head) ^ tail;
}

// CRC-32C of part_0 || part_1 || ... from the parts' CRCs and sizes (a striped message from its streams' digests):
// one multiply per part after the first, no payload access. Zero parts: the CRC of the empty run.
inline std::uint32_t crc_concat(std::span<const std::uint32_t> crcs, std::span<const std::size_t> bytes) noexcept {
    std::uint32_t crc = 0;
    for (std::size_t k = 0; k < crcs.size(); ++k) crc = k == 0U ? crcs[k] : crc_append(crc, crcs[k], crc_shift(bytes[k]));
    return crc;
}

// What a verified exchange knows about its two messages without reading them again: the CRC-32C of everything sent
// and of everything received, folded from the piece CRCs the links computed over the caller's own buffers.
struct ExchangeDigests {
    std::uint32_t tx_crc32c = 0;
    std::uint32_t rx_crc32c = 0;
    bool verified = false;  // every byte went through a link in place and both digests are complete
};
// The part of a transport that moves messages over integrity links (the USB4 host path). A layer above finds it with
// dynamic_cast on its Transport; a transport without it keeps the checks of that layer unchanged.
class VerifiedExchange {
public:
    // exchange() / exchange_eager() (eager_bytes as there, 0: none) that also reports the digests of `out` and `in`.
    // `resendable`: `out` is kept until acknowledged whatever the transport's small-message policy (a record that
    // closes a run of chunks must be as repairable as the chunks).
    virtual void exchange_verified(std::span<const std::byte> out, std::span<std::byte> in, std::size_t eager_bytes,
                                   ExchangeDigests* digests, bool resendable) = 0;
    // The same exchange for a run of bulk chunks: it returns when `out` is handed to the driver and `in` has arrived,
    // without waiting for the peer's acknowledgement of `out`. `out` is not copied: it must stay unchanged until
    // settle_pipelined() returns. `last`: no further chunk follows before the settle (its acknowledgement is not delayed).
    virtual void exchange_pipelined(std::span<const std::byte> out, std::span<std::byte> in, bool last, ExchangeDigests* digests) = 0;
    // Every pipelined chunk is acknowledged by the peer (or the transport failed by name): the buffers are the caller's again.
    virtual void settle_pipelined() = 0;
    // The owner of the pipelined buffers is about to free them: after a failure (no settle) no thread of the transport
    // reads them once this returns.
    virtual void release_pipelined() noexcept = 0;

protected:
    ~VerifiedExchange() = default;
};

struct Options {
    std::size_t piece = std::size_t{256} << 10U;       // payload bytes per DATA unit
    std::chrono::milliseconds timeout{120000};         // no progress at all: the peer is gone
    std::chrono::milliseconds loss{1000};              // a unit that stops arriving half-way: a lost frame
    std::chrono::milliseconds ack{4000};               // everything written, no acknowledgement: resend (doubles)
    std::chrono::microseconds linger{2000};            // send(): wait this long for the ACK before keeping a copy
    std::size_t retain_cap = std::size_t{64} << 20U;   // copies kept for unacknowledged pieces, at most
    unsigned attempts = 4;                             // resends of one piece after damage, then a hard error
    bool spin = false;                                 // busy-wait instead of poll()
};

// A failure of the stream (the message names the stream, the piece and what was seen).
struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct PeerAbort : Error {
    explicit PeerAbort(pair::Failure cause)
        : Error("peer rank " + std::to_string(cause.rank) + " aborted: " + pair::failure_name(cause.reason)), failure(cause) {}
    pair::Failure failure;
};
// The transport was aborted (another stream failed or the owner gave up): leave at once.
struct Stopped {};

// The sending thread and the receiving thread of a link count on separate cache lines.
struct Counters {
    alignas(64) std::atomic<std::uint64_t> pieces_out{0};  // the send side's line starts here
    std::atomic<std::uint64_t> bytes_out{0}, resends{0}, resent_bytes{0}, retained{0}, ack_timeouts{0};
    alignas(64) std::atomic<std::uint64_t> pieces_in{0};  // the receive side's lines start here
    std::atomic<std::uint64_t> bytes_in{0}, crc_failures{0}, header_failures{0}, losses{0}, gaps{0}, duplicates{0}, nacks_out{0},
        nacks_in{0};
};
static_assert(sizeof(Counters) == 192 && offsetof(Counters, pieces_in) == 64);
// A counter with one writer at a time (its side lock is held): no locked read-modify-write on the data path.
inline void tally(std::atomic<std::uint64_t>& counter, std::uint64_t n = 1U) noexcept {
    counter.store(counter.load(std::memory_order_relaxed) + n, std::memory_order_relaxed);
}

class Link {
public:
    using clock = std::chrono::steady_clock;

    Link(int fd, std::string name, Options options, const std::atomic<bool>* abort = nullptr)
        : fd_(fd), name_(std::move(name)), opt_(options), abort_(abort) {
        if (opt_.piece == 0U || opt_.piece > (std::size_t{1} << 30U)) opt_.piece = std::size_t{256} << 10U;
        if (opt_.attempts == 0U) opt_.attempts = 1U;
        piece_shift_ = crc_shift(opt_.piece);
        discard_.resize(std::size_t{64} << 10U);
        last_rx_ = clock::now();
        last_ack_change_ = last_rx_;
    }
    Link(const Link&) = delete;
    Link& operator=(const Link&) = delete;

    void arm_integrity_fault(Usb4IntegrityFault fault) {
        std::lock_guard lock(tx_mutex_);
        if (integrity_fault_) throw std::logic_error("USB4 link already has an armed diagnostic fault");
        integrity_fault_ = fault;
    }
    bool integrity_fault_pending() {
        std::lock_guard lock(tx_mutex_);
        return integrity_fault_.has_value();
    }

    void set_abort(const std::atomic<bool>* abort) noexcept { abort_ = abort; }
    [[nodiscard]] const std::string& name() const noexcept { return name_; }
    [[nodiscard]] const Counters& counters() const noexcept { return counters_; }

    // A single nonblocking write at a unit boundary. The caller closes the stream even if the notice cannot fit.
    void try_abort(pair::Failure failure) noexcept {
        std::unique_lock lock(tx_mutex_, std::try_to_lock);
        if (!lock.owns_lock() || (cur_.busy && cur_.done != 0U)) return;
        Unit u;
        u.kind = kind_abort;
        u.flags = pair::encode_failure(failure);
        u = sealed(u);
        struct stat descriptor{};
        if (::fstat(fd_, &descriptor) < 0) return;
        // Device streams use write(). Sockets need MSG_NOSIGNAL if the peer
        // already closed. A failed notice leaves the descriptor close as the signal.
        if (S_ISSOCK(descriptor.st_mode)) (void)::send(fd_, &u, sizeof u, MSG_DONTWAIT | MSG_NOSIGNAL);
        else {
            [[maybe_unused]] const ssize_t written = ::write(fd_, &u, sizeof u);
        }
    }

    // ---- Stepping interface (the transport's eager loop drives several links on one thread) ----

    // Queues a message. Pieces go out with flag_ack (kept until acknowledged) when `retain` is set or when a retained
    // message is still queued ahead (the pieces from the oldest unacknowledged one on must stay resendable as one run: a
    // resend round or a damage report that starts in a retained chunk also covers what follows it); otherwise without,
    // and the caller's buffer is only read until send_written() (damage to such a piece is reported, not repaired).
    // `copy`: keep a copy at once (the caller's buffer is released when the call returns); without it a retained
    // message stays in the caller's buffer until keep_copies() (the blocking send does that before it returns).
    //
    // A message that is not retained is never copied. Alone on the link and at most one piece long it does not enter
    // the queue either (the unit is built straight from the caller's buffer). A message not asked to be retained that
    // arrives behind a retained one is retained with a copy taken here (it is small: the eager path), as before.
    void begin_send(std::span<const std::byte> message, bool retain, bool copy = false) {
        std::lock_guard lock(tx_mutex_);
        begin_send_locked(message, retain, copy, false, false);
    }
    // Every piece of the last begun message was handed to the driver at least once.
    [[nodiscard]] bool send_written() {
        std::lock_guard lock(tx_mutex_);
        return written_through_ >= sent_through_target_;
    }
    void begin_receive(std::span<std::byte> message) {
        std::lock_guard lock(rx_mutex_);
        begin_receive_locked(message);
    }
    [[nodiscard]] bool received() {
        std::lock_guard lock(rx_mutex_);
        return posted_complete_;
    }
    // CRC-32C of the last begun message, folded from its piece CRCs (computed over the caller's buffer when each piece
    // was first built). Empty until every piece was built once.
    [[nodiscard]] std::optional<std::uint32_t> sent_digest() {
        std::lock_guard lock(tx_mutex_);
        return sent_digest_locked();
    }
    // CRC-32C of the last received message, folded from the CRCs of the accepted pieces (computed over the posted buffer).
    [[nodiscard]] std::optional<std::uint32_t> received_digest() {
        std::lock_guard lock(rx_mutex_);
        return received_digest_locked();
    }
    // One non-blocking pass over both directions. need_rx: wait for the receive side lock (a receiver); else try it.
    // Returns whether any byte moved. Sets rx_busy() when another thread holds the receive side.
    bool progress(bool need_rx, bool* rx_busy = nullptr) {
        if (abort_ && abort_->load(std::memory_order_acquire)) throw Stopped{};
        bool moved = false;
        if (rx_busy) *rx_busy = false;
        {
            std::unique_lock lock(rx_mutex_, std::defer_lock);
            if (need_rx) lock.lock();
            else if (!lock.try_lock() && rx_busy) *rx_busy = true;
            // While another thread of this link sleeps in poll() for input, it is the only reader (bytes taken here would
            // not wake it): this thread waits for its news (bump) instead.
            if (lock.owns_lock() && !polling_.load()) moved |= pump_rx(false);
        }
        moved |= step_tx(rx_trylock_ && need_rx && moved);
        return moved;
    }
    // The eager caller holds the link out of the service thread. When progress
    // stops, it must also check for a completely lost unit or acknowledgement.
    bool progress_eager(bool need_rx) {
        const bool moved = progress(need_rx);
        if (!moved) check_ack_timeout();
        return moved;
    }
    // The eager loop's wait takes the same poll ownership as wait_round: while one thread sleeps in poll() on this
    // descriptor no other thread pumps its input (progress() skips pump_rx), so input the eager caller waits for
    // always wakes its poll. Without it a second thread on the link (a stream writer, a mux sender) could take those
    // bytes and leave the eager caller asleep for a whole poll slice on an empty descriptor.
    //   news(): read before a progress pass. claim_poll(seen): `changed` (something moved since `seen`: progress
    //   again, do not sleep), `claimed` (this thread is the poller until end_poll()), `other` (another thread polls:
    //   wait_news() for its return instead of polling the same descriptor).
    [[nodiscard]] std::uint64_t news() const noexcept { return gen_.load(); }
    enum class PollClaim { changed, claimed, other };
    [[nodiscard]] PollClaim claim_poll(std::uint64_t seen) {
        std::lock_guard lock(rx_mutex_);  // no pump runs between this check and the flag
        if (gen_.load() != seen) return PollClaim::changed;
        return polling_.exchange(true) ? PollClaim::other : PollClaim::claimed;
    }
    void end_poll() {
        polling_.store(false);
        bump();
    }
    void wait_news(std::uint64_t seen, std::chrono::milliseconds slice) {
        waiters_.fetch_add(1);
        {
            std::unique_lock c(ctl_mutex_);
            ctl_cv_.wait_for(c, slice, [&] { return gen_.load() != seen; });
        }
        waiters_.fetch_sub(1);
    }
    // Events worth polling for: POLLIN always (acknowledgements, data), POLLOUT while a unit waits for the driver.
    [[nodiscard]] short events() {
        std::lock_guard lock(tx_mutex_);
        return static_cast<short>(POLLIN | (tx_pending() ? POLLOUT : 0));
    }
    [[nodiscard]] bool retaining() {
        std::lock_guard lock(tx_mutex_);
        return !queue_.empty();
    }
    // events() for the service thread: 0 while a caller holds the send side (it drives the link itself).
    [[nodiscard]] short service_events() {
        std::unique_lock lock(tx_mutex_, std::try_to_lock);
        if (!lock.owns_lock()) return 0;
        return static_cast<short>(POLLIN | (tx_pending() ? POLLOUT : 0));
    }
    [[nodiscard]] int fd() const noexcept { return fd_; }
    // A calling thread drives this link (blocking send/receive, or the eager loop) while the guard lives: the service
    // thread leaves it alone.
    class Use {
    public:
        explicit Use(Link& l) noexcept : l_(&l) { l_->users_.fetch_add(1); }
        Use(Use&& o) noexcept : l_(std::exchange(o.l_, nullptr)) {}
        Use(const Use&) = delete;
        Use& operator=(const Use&) = delete;
        Use& operator=(Use&&) = delete;
        ~Use() {
            if (!l_) return;
            l_->users_.fetch_sub(1);
            l_->bump();  // a thread that waited for this one's pump now pumps itself
        }

    private:
        Link* l_;
    };
    [[nodiscard]] Use hold() noexcept { return Use(*this); }
    [[nodiscard]] bool in_use() const noexcept { return users_.load() > 0; }

    // The eager loop's guard: a Use (the service thread keeps off) that also tries to own the link outright. A thread
    // that both sends and receives on a link is its only data thread (the contract above); with both side locks held it
    // is the only thread in the link at all, so one exchange costs two uncontended lock acquisitions per stream
    // (try_lock: never a wait, never a lock order) and then no lock, no queue entry and no allocation: a one-piece
    // message goes out in one writev() from the caller's buffer and comes in with one readv() into the posted one.
    // The same protocol code runs underneath (step_tx / pump_rx), so repair, control units and error texts are those
    // of the shared path. When another thread is inside the link (the service pass, a poller) the guard is a plain Use
    // and every call takes the locks as before. release() gives the locks back before the caller sleeps in poll().
    class Exclusive {
    public:
        // own: try to take the link outright (an exchange); false: a plain Use (a one-way call).
        Exclusive(Link& l, bool own) noexcept : l_(&l) {
            l_->users_.fetch_add(1);
            if (own) (void)acquire();
        }
        Exclusive(const Exclusive&) = delete;
        Exclusive& operator=(const Exclusive&) = delete;
        ~Exclusive() {
            release();
            l_->users_.fetch_sub(1);
            l_->bump();  // a thread that waited for this one's pump now pumps itself
        }
        [[nodiscard]] bool owned() const noexcept { return owned_; }
        // A service pass that started before this guard may still be inside: a few tries, then the shared path.
        bool acquire() noexcept {
            if (owned_) return true;
            for (unsigned attempt = 0; attempt < 256U; ++attempt) {
                if (l_->tx_mutex_.try_lock()) {
                    if (l_->rx_mutex_.try_lock()) {
                        // A thread asleep in poll() on this descriptor is its only reader (progress() keeps that rule).
                        if (!l_->polling_.load()) return owned_ = true;
                        l_->rx_mutex_.unlock();
                        l_->tx_mutex_.unlock();
                        return false;
                    }
                    l_->tx_mutex_.unlock();
                }
#if defined(__x86_64__)
                __builtin_ia32_pause();
#endif
            }
            return false;
        }
        void release() noexcept {
            if (!owned_) return;
            owned_ = false;
            l_->rx_mutex_.unlock();
            l_->tx_mutex_.unlock();
        }
        void begin_send(std::span<const std::byte> message, bool retain, bool copy) {
            if (owned_) l_->begin_send_locked(message, retain, copy, false, false);
            else l_->begin_send(message, retain, copy);
        }
        void begin_receive(std::span<std::byte> message) {
            if (owned_) l_->begin_receive_locked(message);
            else l_->begin_receive(message);
        }
        // progress_eager(): one non-blocking pass over both directions, and the acknowledgement clock when nothing moved.
        bool progress(bool need_rx) {
            if (!owned_) return l_->progress_eager(need_rx);
            if (l_->abort_ && l_->abort_->load(std::memory_order_acquire)) throw Stopped{};
            bool moved = l_->pump_rx(true);
            moved |= l_->step_tx_locked(true);
            if (!moved) l_->check_ack_timeout_locked();
            return moved;
        }
        [[nodiscard]] bool send_written() { return owned_ ? l_->written_through_ >= l_->sent_through_target_ : l_->send_written(); }
        [[nodiscard]] bool received() { return owned_ ? l_->posted_complete_ : l_->received(); }
        [[nodiscard]] std::optional<std::uint32_t> sent_digest() { return owned_ ? l_->sent_digest_locked() : l_->sent_digest(); }
        [[nodiscard]] std::optional<std::uint32_t> received_digest() {
            return owned_ ? l_->received_digest_locked() : l_->received_digest();
        }

    private:
        Link* l_;
        bool owned_ = false;
    };

    // ---- Blocking interface (stream threads, the open probe) ----

    // Returns once every piece is acknowledged, or after the linger with a copy of what is not (bounded by retain_cap).
    void send(std::span<const std::byte> message) {
        if (message.empty()) return;
        const auto use = hold();
        begin_send(message, true);
        auto deadline = clock::now() + opt_.timeout;
        while (!send_written()) wait_round(false, deadline, "write");
        const auto end = sent_through_target_;
        const auto linger_end = clock::now() + opt_.linger;
        for (;;) {
            {
                std::lock_guard lock(ctl_mutex_);
                if (acked_ >= end) break;
            }
            if (clock::now() >= linger_end) {
                std::lock_guard lock(tx_mutex_);
                if (retained_bytes() + message.size() <= opt_.retain_cap) {
                    keep_copies(false);
                    break;
                }
            }
            wait_round(false, deadline, "acknowledgement");
        }
        std::lock_guard lock(tx_mutex_);
        release_acked();
        // Whatever of this call is still user-backed (acknowledged meanwhile or not) must not outlive it. Pipelined
        // chunks queued ahead are not this call's: they stay in their owner's slab until settle() (never copied here).
        keep_copies(false);
    }
    void receive(std::span<std::byte> message) {
        if (message.empty()) return;
        const auto use = hold();
        begin_receive(message);
        auto deadline = clock::now() + opt_.timeout;
        while (!received()) wait_round(true, deadline, "read");
        // Hand the acknowledgement to the driver now unless a sender of this rank will (it writes at unit boundaries).
        for (int i = 0; i < 64 && urgent_control() && !sender_active(); ++i) {
            if (!step_tx()) wait_io(POLLOUT, std::chrono::milliseconds(1));
        }
    }
    // A bulk chunk of a run: returns once every piece is handed to the driver, without the acknowledgement wait of
    // send() and without a copy. The message stays resendable from the caller's buffer (pinned there: no later call
    // on this link copies it), which must not change until settle() returns. Its acknowledgement rides on the peer's
    // next unit (flag_lazy) unless this is the `last` chunk before the settle.
    void send_pipelined(std::span<const std::byte> message, bool last) {
        if (message.empty()) return;
        const auto use = hold();
        {
            std::lock_guard lock(tx_mutex_);
            begin_send_locked(message, true, false, !last, true);
        }
        auto deadline = clock::now() + opt_.timeout;
        while (!send_written()) wait_round(false, deadline, "write");
    }
    // Every piece handed over so far is acknowledged (a named error after the no-progress timeout): nothing of this link
    // refers to a send_pipelined() buffer any more.
    void settle() {
        const auto use = hold();
        std::uint64_t end = 0;
        {
            std::lock_guard lock(tx_mutex_);
            end = retained_end_;  // a later message without flag_ack is never acknowledged on its own
        }
        auto deadline = clock::now() + opt_.timeout;
        for (;;) {
            {
                std::lock_guard lock(ctl_mutex_);
                if (acked_ >= end) break;
            }
            wait_round(false, deadline, "acknowledgement");
        }
        std::lock_guard lock(tx_mutex_);
        release_acked();
        // Every piece is acknowledged. A chunk can still be queued for the length of one unit (a resend of it is being
        // written): that remainder is copied, so nothing refers to the caller's buffer after this returns.
        keep_copies(true);
    }
    // Something for the transport's service thread: retained pieces (ACKs to read, a lost tail to resend), control
    // units to write, or a resend the peer asked for. A link whose send side is held is being driven: not now.
    [[nodiscard]] bool needs_service() {
        if (in_use()) return false;
        if (control_pending()) return true;
        std::unique_lock lock(tx_mutex_, std::try_to_lock);
        return lock.owns_lock() && !queue_.empty();
    }
    // Non-blocking: acknowledgements and requests for retained pieces, so a peer that waits for a resend gets it even
    // when this rank's next transfers use other streams. Links a calling thread is driving are left to it (a second
    // reader would take the bytes that thread waits for in poll()).
    void service() {
        if (!needs_service()) return;
        // An eager caller that arrived meanwhile owns both sides for its whole exchange: the link is left to it
        // (try_lock, so this thread goes on to the other links instead of waiting here).
        {
            std::unique_lock lock(rx_mutex_, std::try_to_lock);
            if (!lock.owns_lock()) return;
            if (abort_ && abort_->load(std::memory_order_acquire)) throw Stopped{};
            if (!polling_.load()) (void)pump_rx(false);
        }
        std::unique_lock lock(tx_mutex_, std::try_to_lock);
        if (!lock.owns_lock()) return;
        if (abort_ && abort_->load(std::memory_order_acquire)) throw Stopped{};
        (void)step_tx_locked();
        check_ack_timeout_locked();
    }
    // Before close: give the peer the retained pieces it still needs (bounded).
    void drain(std::chrono::milliseconds budget) noexcept {
        try {
            const auto end = clock::now() + budget;
            while (retaining() && clock::now() < end) {
                if (!progress(false)) wait_io(POLLIN, std::chrono::milliseconds(5));
                check_ack_timeout();
                std::lock_guard lock(tx_mutex_);
                release_acked();
            }
        } catch (...) {
        }
    }
    [[nodiscard]] std::string summary() const {
        const auto v = [](const std::atomic<std::uint64_t>& a) { return a.load(std::memory_order_relaxed); };
        std::ostringstream out;
        out << name_ << " pieces out " << v(counters_.pieces_out) << " in " << v(counters_.pieces_in) << ", resends " << v(counters_.resends)
            << " (" << v(counters_.resent_bytes) << " B), crc failures " << v(counters_.crc_failures) << ", header failures "
            << v(counters_.header_failures) << ", losses " << v(counters_.losses) << ", gaps " << v(counters_.gaps) << ", duplicates "
            << v(counters_.duplicates) << ", nacks out " << v(counters_.nacks_out) << " in " << v(counters_.nacks_in) << ", ack timeouts "
            << v(counters_.ack_timeouts) << ", retained " << v(counters_.retained) << " B";
        return out.str();
    }
    [[nodiscard]] bool clean() const noexcept {
        return !counters_.resends.load() && !counters_.crc_failures.load() && !counters_.header_failures.load() && !counters_.losses.load() &&
               !counters_.gaps.load() && !counters_.duplicates.load() && !counters_.nacks_out.load() && !counters_.nacks_in.load() &&
               !counters_.ack_timeouts.load();
    }
    [[nodiscard]] std::string state() {
        std::ostringstream out;
        std::uint64_t acked = 0;
        {
            std::lock_guard lock(ctl_mutex_);
            acked = acked_;
        }
        // A report never waits for a thread that is driving the link (an eager exchange owns both sides).
        if (std::unique_lock lock(tx_mutex_, std::try_to_lock); lock.owns_lock())
            out << "tx next " << next_seq_ << " cursor " << send_seq_ << " acked " << acked << " queued " << queue_.size();
        else
            out << "tx next " << next_seq_ << " acked " << acked << " (send side busy)";
        if (std::unique_lock lock(rx_mutex_, std::try_to_lock); lock.owns_lock())
            out << ", rx expected " << expected_ << " mode " << (mode_ == Mode::header ? "header" : mode_ == Mode::payload ? "payload" : "scan")
                << (parked_ ? " parked" : "");
        else
            out << ", rx (receive side busy)";
        return out.str();
    }

private:
    enum class Mode { header, payload, scan };
    struct TxMessage {
        std::uint64_t first = 0, pieces = 0;
        std::span<const std::byte> data;
        std::vector<std::byte> owned;
        bool ack = false, user = false, lazy = false;
        bool pinned = false;  // a pipelined chunk: stays in the caller's buffer until settle() (keep_copies(false) skips it)
    };
    struct TxUnit {
        std::array<Unit, 2> heads{};  // [0] a lazy ACK riding in front (when nheads == 2), then the unit's header
        std::size_t nheads = 1;
        std::span<const std::byte> payload;
        std::size_t done = 0;
        bool busy = false;
        bool data = false;
        std::uint64_t seq = 0;
    };

    [[noreturn]] void fail(const std::string& what) const { throw Error("usb4 stream " + name_ + ": " + what); }
    std::string piece_text(std::uint64_t seq) const { return "piece " + std::to_string(seq); }
    [[noreturn]] void fail_unrepairable(std::uint64_t seq) const {
        fail("the peer lost or received damaged " + piece_text(seq) +
             " of a small message sent without a copy (not repairable; STRIX_DIST_USB4_EAGER=0 sends every message resendable)");
    }

    // ---- send side (tx_mutex_ held) ----
    // `lazy_retained`, `pinned`: send_pipelined() (the acknowledgement may ride on the peer's next unit; the message is
    // never copied before settle()).
    void begin_send_locked(std::span<const std::byte> message, bool retain, bool copy, bool lazy_retained, bool pinned) {
        sent_through_target_ = next_seq_;
        tx_digest_ = 0;
        tx_digest_first_ = tx_digest_next_ = tx_digest_end_ = next_seq_;
        if (message.empty()) return;
        // Acknowledged messages leave now: a queue that only looks busy (its ACK arrived, nothing was written since)
        // must not make this message wait for an acknowledgement of its own.
        release_acked();
        const std::uint64_t pieces = (message.size() + opt_.piece - 1U) / opt_.piece;
        tx_digest_end_ = next_seq_ + pieces;
        // Behind a retained message that is still queued (unacknowledged, or its acknowledgement not yet seen) nothing
        // goes out unretained: a damage report or a resend round that starts in that message runs through this one too,
        // and it must be there to send again. The copy is taken now; nobody waits for its acknowledgement here.
        bool behind_retained = false;
        if (!retain)
            for (const auto& q : queue_) behind_retained |= q.ack;
        if (behind_retained) {
            retain = true;
            copy = true;
        }
        if (!retain && !copy && pieces == 1U && queue_.empty() && send_seq_ == next_seq_ && !direct_on_) {
            direct_ = message;  // step_tx builds the unit at its next unit boundary, after pending control
            direct_seq_ = next_seq_;
            direct_on_ = true;
            next_seq_ += 1U;
            sent_through_target_ = next_seq_;
            return;
        }
        TxMessage m;
        m.first = next_seq_;
        m.pieces = pieces;
        m.ack = retain;
        m.user = true;
        m.data = message;
        m.lazy = (copy && retain) || lazy_retained;  // eager copies and pipelined chunks: the call returns once written
        m.pinned = pinned;
        if (retain && copy) {  // a small resendable message: keep a copy now (the caller's buffer is released at return)
            m.owned.assign(message.begin(), message.end());
            m.data = m.owned;
            m.user = false;
            m.pinned = false;
            tally(counters_.retained, m.data.size());
        }
        next_seq_ += m.pieces;
        sent_through_target_ = next_seq_;
        if (m.ack) retained_end_ = next_seq_;
        queue_.push_back(std::move(m));
    }
    [[nodiscard]] std::optional<std::uint32_t> sent_digest_locked() const {
        if (tx_digest_next_ != tx_digest_end_) return std::nullopt;
        return tx_digest_;
    }
    // The CRC of a piece about to be sent joins the digest of the last begun message the first time the piece is built
    // (a resend of it, or of an older message, changes nothing).
    void fold_sent(std::uint64_t seq, std::uint32_t crc, std::size_t bytes) {
        if (seq != tx_digest_next_ || seq >= tx_digest_end_) return;
        tx_digest_ = seq == tx_digest_first_ ? crc : crc_append(tx_digest_, crc, bytes == opt_.piece ? piece_shift_ : crc_shift(bytes));
        ++tx_digest_next_;
    }
    bool tx_pending() const {
        return cur_.busy || send_seq_ < next_seq_ || ctl_ack_out_.load(std::memory_order_relaxed) ||
               ctl_nack_out_.load(std::memory_order_relaxed) || ctl_resend_.load(std::memory_order_relaxed);
    }
    bool sender_active() {
        std::lock_guard lock(tx_mutex_);
        return cur_.busy || send_seq_ < next_seq_;
    }
    bool urgent_control() const {
        return ctl_ack_out_.load(std::memory_order_relaxed) || ctl_nack_out_.load(std::memory_order_relaxed) ||
               ctl_resend_.load(std::memory_order_relaxed);
    }
    bool control_pending() const {
        return ctl_ack_out_.load(std::memory_order_relaxed) || ctl_nack_out_.load(std::memory_order_relaxed) ||
               ctl_resend_.load(std::memory_order_relaxed) || ctl_lazy_ack_.load(std::memory_order_relaxed);
    }
    std::size_t retained_bytes() const {
        std::size_t total = 0;
        for (const auto& m : queue_)
            if (!m.user) total += m.data.size();
        return total;
    }
    // Copies every user-backed message still queued (the caller's buffer is about to be released). Pinned messages
    // (pipelined chunks) belong to another caller's buffer, which outlives this call: only settle() (`unpin`) takes them.
    void keep_copies(bool unpin) {
        for (auto& m : queue_) {
            if (!m.user || (m.pinned && !unpin)) continue;
            m.pinned = false;
            const auto* old_begin = m.data.data();
            m.owned.assign(m.data.begin(), m.data.end());
            m.data = m.owned;
            m.user = false;
            tally(counters_.retained, m.data.size());
            if (cur_.busy && cur_.data && !cur_.payload.empty() && cur_.payload.data() >= old_begin &&
                cur_.payload.data() < old_begin + m.owned.size())
                cur_.payload = std::span<const std::byte>(m.owned.data() + (cur_.payload.data() - old_begin), cur_.payload.size());
        }
    }
    void release_acked() {
        if (queue_.empty()) return;
        std::uint64_t acked = 0;
        {
            std::lock_guard lock(ctl_mutex_);
            acked = acked_;
        }
        while (!queue_.empty()) {
            auto& m = queue_.front();
            const auto end = m.first + m.pieces;
            const bool written = written_through_ >= end && !(cur_.busy && cur_.data && cur_.seq < end);
            // Pieces without flag_ack leave once written (nothing will acknowledge them alone).
            if (!(written && (!m.ack ? true : acked >= end))) break;
            for (auto it = attempts_.begin(); it != attempts_.end() && it->first < end;) it = attempts_.erase(it);
            // The first write may be complete while a timeout replay is
            // still writing its RESYNC or a duplicate. Never leave the
            // replay cursor pointing into the prefix released by a late ACK.
            send_seq_ = std::max(send_seq_, end);
            queue_.pop_front();
        }
    }
    const TxMessage* find(std::uint64_t seq) const {
        for (const auto& m : queue_)
            if (seq >= m.first && seq < m.first + m.pieces) return &m;
        return nullptr;
    }
    // Writes what it can (one unit at a time, whole units only). Returns whether bytes moved.
    std::optional<Usb4IntegrityFault> integrity_fault_;  // protected by tx_mutex_

    // The writer holds tx_mutex_ and excludes on_control() via ctl_mutex_
    // (or both side locks for an exclusive, unretained send).
    void advance_written(std::uint64_t seq) {
        written_through_ = std::max(written_through_, seq + 1U);
        // The acknowledgement clock starts when the tail is written; it only runs while something is queued.
        if (written_through_ >= next_seq_ && !queue_.empty()) last_ack_change_ = clock::now();
    }
    // A pending lazy ACK rides in front of the DATA unit just started, in the same writev.
    void ride_lazy_ack() {
        if (!ctl_lazy_ack_.load(std::memory_order_acquire)) return;
        std::lock_guard c(ctl_mutex_);
        if (ctl_lazy_ack_.exchange(false, std::memory_order_acq_rel)) {
            Unit a;
            a.kind = kind_ack;
            a.seq = lazy_value_;
            cur_.heads[1] = cur_.heads[0];
            cur_.heads[0] = sealed(a);
            cur_.nheads = 2;
        }
    }

    bool step_tx(bool may_defer = false) {
        std::unique_lock lock(tx_mutex_, std::defer_lock);
        if (may_defer && !urgent_control()) {
            const auto seen = news();
            if (lock.try_lock()) return step_tx_locked();
            // Only a productive RX pass can defer, so the caller cannot sleep
            // on this miss. Recheck for control or a concurrent completion.
            // An idle pass always takes TX before the poll/news handshake.
            if (!urgent_control() && news() == seen) return false;
        }
        lock.lock();
        return step_tx_locked();
    }
    bool step_tx_locked(bool exclusive = false) {
        bool moved = false;
        for (;;) {
            if (cur_.busy) {
                const std::size_t head = cur_.nheads * sizeof(Unit);
                const std::size_t total = head + cur_.payload.size();
                std::array<iovec, 2> iov{};
                int count = 1;
                if (cur_.done < head) {
                    iov[0] = iovec{reinterpret_cast<std::byte*>(cur_.heads.data()) + cur_.done, head - cur_.done};
                    if (!cur_.payload.empty()) {
                        iov[1] = iovec{const_cast<std::byte*>(cur_.payload.data()), cur_.payload.size()};
                        count = 2;
                    }
                } else {
                    const auto off = cur_.done - head;
                    iov[0] = iovec{const_cast<std::byte*>(cur_.payload.data() + off), cur_.payload.size() - off};
                }
                // A peer can ACK the last bytes before writev returns. Serialize
                // this one nonblocking write and its watermark with ACK credit.
                // Exclusive already owns RX and TX. With an empty queue it
                // also has no shared acknowledgement clock to update.
                std::unique_lock control(ctl_mutex_, std::defer_lock);
                if (cur_.data && !(exclusive && queue_.empty())) control.lock();
                const auto n = ::writev(fd_, iov.data(), count);
                if (n < 0) {
                    if (errno == EAGAIN || errno == EINTR) return moved;
                    fail("write: " + errno_text(errno));
                }
                if (n == 0) fail("write returned 0");
                moved = true;
                last_tx_ = clock::now();
                cur_.done += static_cast<std::size_t>(n);
                if (cur_.done < total) continue;
                cur_.busy = false;
                if (cur_.data) advance_written(cur_.seq);
                if (control.owns_lock()) control.unlock();
                bump();  // a writer waiting for send_written() while another thread wrote its unit
                if (cur_.data) {
                    tally(counters_.pieces_out);
                    tally(counters_.bytes_out, cur_.payload.size());
                }
                release_acked();
                continue;
            }
            // Unit boundary: control first (the peer may be waiting on it), then resends, then new pieces.
            if (ctl_nack_out_.load(std::memory_order_acquire)) {
                Unit u;
                u.kind = kind_nack;
                {
                    std::lock_guard c(ctl_mutex_);
                    u.seq = nack_seq_;
                    u.epoch = nack_epoch_;
                    ctl_nack_out_.store(false, std::memory_order_release);
                }
                start_unit(sealed(u), {}, false, 0);
                continue;
            }
            if (ctl_ack_out_.load(std::memory_order_acquire)) {
                Unit u;
                u.kind = kind_ack;
                {
                    std::lock_guard c(ctl_mutex_);
                    u.seq = ack_value_;
                    ctl_ack_out_.store(false, std::memory_order_release);
                    ctl_lazy_ack_.store(false, std::memory_order_release);
                }
                start_unit(sealed(u), {}, false, 0);
                continue;
            }
            if (ctl_lazy_ack_.load(std::memory_order_acquire) && send_seq_ >= next_seq_.load()) {
                std::lock_guard c(ctl_mutex_);
                if (clock::now() - lazy_since_ >= std::chrono::milliseconds(1)) {
                    ctl_lazy_ack_.store(false, std::memory_order_release);
                    ack_value_ = std::max(ack_value_, lazy_value_);
                    ctl_ack_out_.store(true, std::memory_order_release);
                    continue;
                }
            }
            if (ctl_resend_.load(std::memory_order_acquire)) {
                std::uint64_t from = 0;
                bool damage = false;
                {
                    std::lock_guard c(ctl_mutex_);
                    // An ACK can overtake a pending timeout before we even
                    // build RESYNC. Acknowledged prefixes need no replay.
                    from = std::max(resend_from_, acked_);
                    damage = resend_damage_;
                    ctl_resend_.store(false, std::memory_order_release);
                }
                if (from > next_seq_) fail("the peer asks for " + piece_text(from) + ", beyond the last sent (" + std::to_string(next_seq_.load()) + ")");
                if (from < send_seq_) {
                    const auto* m = find(from);
                    if (!m) fail_unrepairable(from);
                    // Everything from `from` on is sent again. A retained message only has retained messages behind it
                    // (begin_send_locked), so the whole span is resendable when its first piece is.
                    if (!m->ack) fail_unrepairable(from);
                    if (damage && ++attempts_[from] > opt_.attempts)
                        fail(piece_text(from) + " still damaged after " + std::to_string(opt_.attempts) + " resends (the link loses data steadily)");
                }
                Unit u;
                u.kind = kind_resync;
                u.epoch = ++tx_epoch_;
                u.seq = from;
                start_unit(sealed(u), {}, false, 0);
                if (from < send_seq_) {
                    std::uint64_t bytes = 0, pieces = 0;
                    for (auto s = from; s < send_seq_; ++s)
                        if (const auto* m = find(s)) {
                            bytes += piece_span(*m, s).size();
                            ++pieces;
                        }
                    tally(counters_.resends, pieces);
                    tally(counters_.resent_bytes, bytes);
                    send_seq_ = from;
                }
                continue;
            }
            if (direct_on_ && send_seq_ == direct_seq_) {
                // A one-piece message alone on the link, not retained: the unit comes straight from the caller's buffer.
                Unit u;
                u.kind = kind_data;
                u.seq = send_seq_;
                u.message = direct_.size();
                u.size = static_cast<std::uint32_t>(direct_.size());
                u.payload_crc = crc32c(direct_);  // the vector (VPCLMULQDQ) provider from 1 KiB where the CPU has it
                fold_sent(send_seq_, u.payload_crc, direct_.size());
                start_unit(sealed(u), direct_, true, send_seq_);
                ride_lazy_ack();
                direct_on_ = false;
                direct_ = {};
                ++send_seq_;
                continue;
            }
            if (send_seq_ < next_seq_) {
                const auto* m = find(send_seq_);
                if (!m) fail("internal: " + piece_text(send_seq_) + " is not queued");
                const auto payload = piece_span(*m, send_seq_);
                Unit u;
                u.kind = kind_data;
                u.flags = (m->ack ? flag_ack : 0U) | (m->lazy ? flag_lazy : 0U);
                u.seq = send_seq_;
                u.message = m->data.size();
                u.offset = (send_seq_ - m->first) * opt_.piece;
                u.size = static_cast<std::uint32_t>(payload.size());
                u.payload_crc = crc32c(payload);  // the vector (VPCLMULQDQ) provider from 1 KiB where the CPU has it
                fold_sent(send_seq_, u.payload_crc, payload.size());
                const auto it = attempts_.find(send_seq_);
                u.attempt = it == attempts_.end() ? 0U : it->second;
                if (integrity_fault_ && m->ack) {
                    const auto fault = *integrity_fault_;
                    integrity_fault_.reset();
                    if (fault == Usb4IntegrityFault::lost_piece) {
                        // Leave the original bytes queued for normal retransmission.
                        // As with a driver losing a write, advance only the sender's write cursor.
                        {
                            std::lock_guard c(ctl_mutex_);
                            advance_written(send_seq_++);
                        }
                        bump();
                        moved = true;
                        continue;
                    }
                    u.payload_crc ^= 1U;
                }
                start_unit(sealed(u), payload, true, send_seq_);
                ride_lazy_ack();
                ++send_seq_;
                continue;
            }
            return moved;
        }
    }
    std::span<const std::byte> piece_span(const TxMessage& m, std::uint64_t seq) const {
        const auto offset = static_cast<std::size_t>(seq - m.first) * opt_.piece;
        return m.data.subspan(offset, std::min(opt_.piece, m.data.size() - offset));
    }
    void start_unit(const Unit& header, std::span<const std::byte> payload, bool data, std::uint64_t seq) {
        cur_.heads[0] = header;
        cur_.nheads = 1;
        cur_.payload = payload;
        cur_.done = 0;
        cur_.busy = true;
        cur_.data = data;
        cur_.seq = seq;
    }

    // ---- receive side (rx_mutex_ held) ----
    void begin_receive_locked(std::span<std::byte> message) {
        posted_ = message;
        posted_on_ = !message.empty();
        posted_complete_ = message.empty();
        rx_digest_ = 0;
        rx_digest_complete_ = message.empty();
    }
    [[nodiscard]] std::optional<std::uint32_t> received_digest_locked() const {
        if (!rx_digest_complete_) return std::nullopt;
        return rx_digest_;
    }
    // Bytes already read but not yet parsed (after a scan) come first.
    long read_some(std::byte* into, std::size_t size) {
        if (carry_pos_ < carry_.size()) {
            const auto n = std::min(size, carry_.size() - carry_pos_);
            std::memcpy(into, carry_.data() + carry_pos_, n);
            carry_pos_ += n;
            if (carry_pos_ == carry_.size()) {
                carry_.clear();
                carry_pos_ = 0;
            }
            return static_cast<long>(n);
        }
        const auto n = ::read(fd_, into, size);
        if (n == 0) fail("the peer closed the stream (its rank failed or exited)");
        if (n < 0) {
            if (errno == EAGAIN || errno == EINTR) return -1;
            fail("read: " + errno_text(errno));
        }
        last_rx_ = clock::now();
        return static_cast<long>(n);
    }
    void lazy_ack() {
        std::lock_guard c(ctl_mutex_);
        lazy_value_ = expected_;
        if (!ctl_lazy_ack_.exchange(true, std::memory_order_acq_rel)) lazy_since_ = clock::now();
    }
    void request_ack() {
        std::lock_guard c(ctl_mutex_);
        ack_value_ = expected_;
        ctl_ack_out_.store(true, std::memory_order_release);
    }
    // Damage seen: ask for everything again from the expected piece and drop bytes until the sender's RESYNC.
    void start_scan(std::span<const std::byte> already, const char* why) {
        mode_ = Mode::scan;
        parked_ = false;
        scan_.assign(already.begin(), already.end());
        scan_since_ = clock::now();
        if (++nack_rounds_ > opt_.attempts + 2U)
            fail("cannot repair " + piece_text(expected_) + " after " + std::to_string(nack_rounds_ - 1U) + " requests (last: " + why + ")");
        tally(counters_.nacks_out);
        std::lock_guard c(ctl_mutex_);
        nack_seq_ = expected_;
        nack_epoch_ = rx_epoch_;
        ctl_nack_out_.store(true, std::memory_order_release);
    }
    void on_control(const Unit& u) {
        if (u.kind == kind_ack) {
            std::lock_guard c(ctl_mutex_);
            if (u.seq > written_through_) fail("acknowledgement beyond the last written piece");
            if (u.seq > acked_) {
                acked_ = u.seq;
                last_ack_change_ = clock::now();
                ack_wait_ = opt_.ack;
            }
        } else if (u.kind == kind_nack) {
            tally(counters_.nacks_in);
            std::lock_guard c(ctl_mutex_);
            if (!ctl_resend_.load(std::memory_order_relaxed) || u.seq < resend_from_) resend_from_ = u.seq;
            resend_damage_ = true;
            ctl_resend_.store(true, std::memory_order_release);
        }
        bump();
    }
    // Scan mode: look for a valid unit header at any offset; a RESYNC of a newer round ends the scan.
    bool scan() {
        bool moved = false;
        for (;;) {
            const auto keep = scan_.size();
            scan_.resize(keep + (std::size_t{64} << 10U));
            const auto n = read_some(scan_.data() + keep, scan_.size() - keep);
            scan_.resize(keep + (n > 0 ? static_cast<std::size_t>(n) : 0U));
            if (n > 0) moved = true;
            std::size_t p = 0;
            while (p + sizeof(Unit) <= scan_.size()) {
                if (std::memcmp(scan_.data() + p, &unit_magic, sizeof unit_magic) != 0) {
                    ++p;
                    continue;
                }
                Unit u;
                std::memcpy(&u, scan_.data() + p, sizeof u);
                if (!valid(u)) {
                    ++p;
                    continue;
                }
                if (u.kind == kind_abort) throw PeerAbort(*pair::decode_failure(u.flags));
                if (u.kind == kind_ack || u.kind == kind_nack) {
                    on_control(u);
                    p += sizeof(Unit);
                    continue;
                }
                if (u.kind == kind_resync && u.epoch > rx_epoch_) {
                    rx_epoch_ = u.epoch;
                    // What follows the RESYNC is the next unit: parse it normally.
                    std::vector<std::byte> rest(scan_.begin() + static_cast<std::ptrdiff_t>(p + sizeof(Unit)), scan_.end());
                    rest.insert(rest.end(), carry_.begin() + static_cast<std::ptrdiff_t>(carry_pos_), carry_.end());
                    carry_ = std::move(rest);
                    carry_pos_ = 0;
                    scan_.clear();
                    mode_ = Mode::header;
                    hdone_ = 0;
                    return true;
                }
                p += 1;
            }
            // Keep the bytes that may start a header cut by the read.
            const auto tail = std::min<std::size_t>(scan_.size(), sizeof(Unit) - 1U);
            scan_.erase(scan_.begin(), scan_.end() - static_cast<std::ptrdiff_t>(tail));
            if (n <= 0) break;
        }
        if (clock::now() - scan_since_ > 2 * opt_.loss) {  // the RESYNC (or our NACK) was lost too: ask again
            const std::vector<std::byte> kept = scan_;
            start_scan(kept, "no resend arrived");
        }
        return moved;
    }
    // `owner`: the caller owns the whole link (Exclusive) and waits for the posted message only: once that is complete
    // it returns instead of asking the driver for the unit after it (a read that would come back empty).
    bool pump_rx(bool owner) {
        bool moved = false;
        // Silence only counts while somebody watches: after a gap without pumping, the loss clocks restart.
        const auto entered = clock::now();
        if (entered - last_pump_ > opt_.loss / 4) {
            last_rx_ = entered;
            if (mode_ == Mode::scan) scan_since_ = entered;
        }
        last_pump_ = entered;
        for (;;) {
            if (mode_ == Mode::scan) {
                const bool m = scan();
                moved |= m;
                if (mode_ == Mode::scan) return moved;
                continue;
            }
            if (mode_ == Mode::header) {
                if (parked_) {
                    if (!posted_on_ || posted_complete_) return moved;
                    parked_ = false;
                    if (!start_data()) continue;
                    continue;
                }
                std::size_t spec = 0, spec_at = 0;
                const auto n = read_header(spec, spec_at);
                if (n < 0) return check_loss(moved);
                moved = true;
                hdone_ += static_cast<std::size_t>(n);
                if (hdone_ < sizeof(Unit)) continue;
                hdone_ = 0;
                if (spec) settle_speculation(spec, spec_at);
                if (!valid(hbuf_)) {
                    tally(counters_.header_failures);
                    const std::span<const std::byte> bytes(reinterpret_cast<const std::byte*>(&hbuf_) + 1, sizeof(Unit) - 1U);
                    start_scan(bytes, "bad unit header");
                    continue;
                }
                if (hbuf_.kind == kind_abort) throw PeerAbort(*pair::decode_failure(hbuf_.flags));
                if (hbuf_.kind == kind_ack || hbuf_.kind == kind_nack) {
                    on_control(hbuf_);
                    continue;
                }
                if (hbuf_.kind == kind_resync) {
                    if (hbuf_.epoch > rx_epoch_) rx_epoch_ = hbuf_.epoch;
                    continue;
                }
                unit_ = hbuf_;
                if (unit_.seq < expected_) {  // a resend of a piece already accepted (its ACK was late or lost)
                    tally(counters_.duplicates);
                    discarding_ = true;
                    pdone_ = 0;
                    mode_ = Mode::payload;
                    continue;
                }
                if (unit_.seq > expected_) {
                    tally(counters_.gaps);
                    start_scan({}, "a piece is missing");
                    continue;
                }
                if (in_size_ == 0U) {
                    if (unit_.offset != 0U) {
                        tally(counters_.gaps);
                        start_scan({}, "a message started mid-way");
                        continue;
                    }
                    if (!posted_on_ || posted_complete_) {  // the next message, before this rank asks for it: wait here
                        parked_ = true;
                        return moved;
                    }
                }
                if (!start_data()) continue;
                pdone_ = std::exchange(spec_payload_, std::size_t{0});
                continue;
            }
            // payload
            const auto want = static_cast<std::size_t>(unit_.size) - pdone_;
            if (want) {
                std::byte* into = discarding_ ? discard_.data() : posted_.data() + unit_.offset + pdone_;
                const auto n = read_some(into, discarding_ ? std::min(want, discard_.size()) : want);
                if (n < 0) return check_loss(moved);
                moved = true;
                pdone_ += static_cast<std::size_t>(n);
                if (pdone_ < unit_.size) continue;
            }
            mode_ = Mode::header;
            if (discarding_) {
                discarding_ = false;
                if (unit_.flags & flag_ack) request_ack();
                continue;
            }
            const auto piece = std::span<const std::byte>(posted_.data() + unit_.offset, unit_.size);
            const auto piece_crc = crc32c(piece);  // the vector (VPCLMULQDQ) provider from 1 KiB where the CPU has it
            if (piece_crc != unit_.payload_crc) {
                tally(counters_.crc_failures);
                if (!(unit_.flags & flag_ack))  // the sender kept no copy: say so now instead of asking in vain
                    fail("damaged " + piece_text(unit_.seq) + " (payload CRC) of a small message sent without a copy: not repairable "
                         "(STRIX_DIST_USB4_SMALL_RESEND=0)");
                start_scan({}, "payload CRC mismatch");
                continue;
            }
            ++expected_;
            nack_rounds_ = 0;
            // The accepted piece's CRC (computed here, over the posted buffer) joins the digest of the message.
            rx_digest_ = in_done_ == 0U ? piece_crc
                                        : crc_append(rx_digest_, piece_crc, unit_.size == opt_.piece ? piece_shift_ : crc_shift(unit_.size));
            in_done_ += unit_.size;
            tally(counters_.pieces_in);
            tally(counters_.bytes_in, unit_.size);
            const bool complete = in_done_ == in_size_;
            if (complete) {
                in_size_ = 0;
                in_done_ = 0;
                posted_complete_ = true;
                posted_on_ = false;
                rx_digest_complete_ = true;
            }
            if (unit_.flags & flag_ack) {
                if (unit_.flags & flag_lazy) lazy_ack();
                else request_ack();
            }
            bump();
            if (owner && complete && carry_pos_ >= carry_.size()) return moved;
        }
    }
    // Reads (the rest of) a unit header. With a receive posted and nothing carried over, one readv also reads what follows
    // the header straight into the place the next expected piece of the posted message goes (most units are that piece):
    // `spec` bytes landed at posted_[spec_at...]; settle_speculation() keeps them or hands them to carry_.
    long read_header(std::size_t& spec, std::size_t& spec_at) {
        auto* head = reinterpret_cast<std::byte*>(&hbuf_) + hdone_;
        const std::size_t want = sizeof(Unit) - hdone_;
        if (carry_pos_ < carry_.size() || !posted_on_ || posted_complete_) return read_some(head, want);
        spec_at = in_size_ ? static_cast<std::size_t>(in_done_) : 0U;
        const std::size_t room = std::min(posted_.size() - spec_at, opt_.piece);
        std::array<iovec, 2> iov{iovec{head, want}, iovec{posted_.data() + spec_at, room}};
        const auto n = ::readv(fd_, iov.data(), room ? 2 : 1);
        if (n == 0) fail("the peer closed the stream (its rank failed or exited)");
        if (n < 0) {
            if (errno == EAGAIN || errno == EINTR) return -1;
            fail("read: " + errno_text(errno));
        }
        last_rx_ = clock::now();
        if (static_cast<std::size_t>(n) <= want) return static_cast<long>(n);
        spec = static_cast<std::size_t>(n) - want;
        return static_cast<long>(want);
    }
    void settle_speculation(std::size_t spec, std::size_t spec_at) {
        const Unit& u = hbuf_;
        const bool ours = valid(u) && u.kind == kind_data && u.seq == expected_ && u.offset == spec_at &&
                          (in_size_ == 0U ? u.message == posted_.size() : u.message == in_size_);
        const std::size_t keep = ours ? std::min<std::size_t>(spec, u.size) : 0U;
        if (spec > keep)  // the next unit(s) began in the posted bytes: parse them from carry_
            carry_.assign(posted_.data() + spec_at + keep, posted_.data() + spec_at + spec);
        carry_pos_ = 0;
        spec_payload_ = keep;
    }
    // The DATA unit in unit_ (expected piece) goes into the posted message. False when it was refused (scan started).
    bool start_data() {
        if (in_size_ == 0U) {
            if (unit_.message != posted_.size())
                fail("message size mismatch: the peer sends " + std::to_string(unit_.message) + " bytes, this rank expects " +
                     std::to_string(posted_.size()) + " (" + piece_text(unit_.seq) + ")");
            in_size_ = unit_.message;
            in_done_ = 0;
        } else if (unit_.message != in_size_ || unit_.offset != in_done_) {
            tally(counters_.gaps);
            start_scan({}, "a piece out of place");
            return false;
        }
        pdone_ = 0;
        discarding_ = false;
        mode_ = Mode::payload;
        return true;
    }
    // Nothing to read now. Half a unit that stops arriving is a lost frame: ask for a resend.
    bool check_loss(bool moved) {
        const bool mid_unit = (mode_ == Mode::header && hdone_ > 0U) || mode_ == Mode::payload;
        if (!moved && mid_unit && clock::now() - last_rx_ > opt_.loss) {
            tally(counters_.losses);
            hdone_ = 0;
            discarding_ = false;
            start_scan({}, "a unit stopped arriving (lost frame)");
            return true;
        }
        return moved;
    }

    // ---- waiting ----
    void wait_io(short events, std::chrono::milliseconds slice) {
        if (opt_.spin) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
            return;
        }
        pollfd p{fd_, events, 0};
        (void)::poll(&p, 1, static_cast<int>(slice.count()));
    }
    // Everything written, retained pieces unacknowledged for a while: resend from the first one (the tail, or its
    // ACK, was lost). Backs off; not counted as damage (a peer that is only slow to read must not fail).
    void check_ack_timeout(bool may_defer = false) {
        std::uint64_t first = 0;
        {
            std::unique_lock lock(tx_mutex_, std::defer_lock);
            if (may_defer) {
                if (!lock.try_lock()) return;
            } else lock.lock();
            if (queue_.empty() || send_seq_ < next_seq_.load() || cur_.busy) return;
            first = queue_.front().first;  // pieces before it left the queue: written without a copy, or acknowledged
        }
        arm_ack_resend(first);
    }
    void check_ack_timeout_locked() {  // tx_mutex_ held
        if (queue_.empty() || send_seq_ < next_seq_.load() || cur_.busy) return;
        arm_ack_resend(queue_.front().first);
    }
    void arm_ack_resend(std::uint64_t first) {
        std::lock_guard c(ctl_mutex_);
        if (acked_ >= next_seq_.load() || clock::now() - last_ack_change_ < ack_wait_) return;
        counters_.ack_timeouts.fetch_add(1, std::memory_order_relaxed);  // under ctl_mutex_, from either side
        last_ack_change_ = clock::now();
        ack_wait_ = std::min(ack_wait_ * 2, opt_.timeout);
        const auto from = std::max(acked_, first);
        if (!ctl_resend_.load(std::memory_order_relaxed) || from < resend_from_) resend_from_ = from;
        resend_damage_ = false;
        ctl_resend_.store(true, std::memory_order_release);
    }
    // One round of a blocking call: progress, then wait for the stream or for the other thread's pump.
    // Several threads may drive one link (a stream's writer and reader). One of them at a time sleeps in poll() and is
    // then the only reader of the descriptor; the others sleep on the condition variable until a pump, a written unit
    // or the poller's return changes something (bump), or poll() themselves for write room only.
    void wait_round(bool need_rx, clock::time_point& deadline, const char* what) {
        const auto seen = gen_.load();
        const bool moved = progress(need_rx);
        check_ack_timeout(rx_trylock_ && need_rx && moved);
        const auto now = clock::now();
        if (moved) {
            deadline = now + opt_.timeout;
            return;
        }
        if (now >= deadline) fail(std::string(what) + ": no progress within " + std::to_string(opt_.timeout.count()) + " ms (" + state() + ")");
        if (opt_.spin) {
            wait_io(POLLIN, std::chrono::milliseconds(0));
            return;
        }
        const auto slice = std::chrono::duration_cast<std::chrono::milliseconds>(std::min<clock::duration>(deadline - now, std::chrono::milliseconds(20))) +
                           std::chrono::milliseconds(1);
        bool poller = false;
        {
            std::lock_guard lock(rx_mutex_);  // no pump runs between this check and the flag
            if (gen_.load() != seen) return;
            poller = !polling_.exchange(true);
        }
        if (poller) {
            const short ev = events();
            if (gen_.load() == seen) wait_io(ev, slice);  // a unit written meanwhile (no rx lock) must not sleep here
            polling_.store(false);
            bump();
            return;
        }
        if (events() & POLLOUT) {  // write room is not taken by another thread's poll
            wait_io(POLLOUT, std::chrono::milliseconds(1));
            return;
        }
        waiters_.fetch_add(1);
        {
            std::unique_lock c(ctl_mutex_);
            ctl_cv_.wait_for(c, slice, [&] { return gen_.load() != seen; });
        }
        waiters_.fetch_sub(1);
    }
    // Something changed (input pumped, a unit written, a poller returned, a user left): waiters re-check.
    void bump() {
        gen_.fetch_add(1);
        if (waiters_.load() == 0) return;
        { std::lock_guard c(ctl_mutex_); }
        ctl_cv_.notify_all();
    }

    // Read-mostly after construction.
    int fd_;
    std::string name_;
    Options opt_;
    const bool rx_trylock_ = envcfg::flag("STRIX_DIST_HOST_RX_TRYLOCK", false);
    const std::atomic<bool>* abort_ = nullptr;
    std::uint32_t piece_shift_ = 0;  // crc_shift(opt_.piece)
    Counters counters_;              // its own two lines (send side, receive side)

    // The four zones below start on their own cache line: a link's sender and receiver are different threads on the
    // striped path, and the control and waiting words are touched by both.

    // send side (tx_mutex_)
    alignas(64) std::mutex tx_mutex_;
    std::deque<TxMessage> queue_;
    std::atomic<std::uint64_t> next_seq_{0};
    std::uint64_t send_seq_ = 0, written_through_ = 0, sent_through_target_ = 0, tx_epoch_ = 0;
    std::map<std::uint64_t, unsigned> attempts_;
    TxUnit cur_;
    clock::time_point last_tx_{};
    std::span<const std::byte> direct_;  // a one-piece message that goes out without a queue entry (begin_send_locked)
    std::uint64_t direct_seq_ = 0;
    bool direct_on_ = false;
    std::uint64_t retained_end_ = 0;     // one past the last piece sent with flag_ack
    // digest of the last begun message: pieces [first, end), folded through next
    std::uint64_t tx_digest_first_ = 0, tx_digest_next_ = 0, tx_digest_end_ = 0;
    std::uint32_t tx_digest_ = 0;

    // control (ctl_mutex_, leaf)
    alignas(64) std::mutex ctl_mutex_;
    std::condition_variable ctl_cv_;
    std::atomic<bool> ctl_ack_out_{false}, ctl_nack_out_{false}, ctl_resend_{false}, ctl_lazy_ack_{false};
    std::uint64_t acked_ = 0, ack_value_ = 0, nack_seq_ = 0, nack_epoch_ = 0, resend_from_ = 0, lazy_value_ = 0;
    clock::time_point lazy_since_{};
    bool resend_damage_ = false;
    clock::time_point last_ack_change_{};
    std::chrono::milliseconds ack_wait_{opt_.ack};

    // waiting (wait_round): change counter, the poll() owner flag, sleepers on ctl_cv_, threads driving the link
    alignas(64) std::atomic<std::uint64_t> gen_{0};
    std::atomic<bool> polling_{false};
    std::atomic<int> waiters_{0}, users_{0};

    // receive side (rx_mutex_)
    alignas(64) std::mutex rx_mutex_;
    std::uint32_t rx_digest_ = 0;  // digest of the message being received (complete: of the last received one)
    bool rx_digest_complete_ = false;
    Mode mode_ = Mode::header;
    Unit hbuf_{}, unit_{};
    std::size_t hdone_ = 0, pdone_ = 0;
    bool discarding_ = false, parked_ = false;
    std::vector<std::byte> discard_, carry_, scan_;
    std::size_t carry_pos_ = 0, spec_payload_ = 0;
    std::uint64_t expected_ = 0, rx_epoch_ = 0, in_size_ = 0, in_done_ = 0;
    unsigned nack_rounds_ = 0;
    std::span<std::byte> posted_;
    bool posted_on_ = false, posted_complete_ = false;
    clock::time_point last_rx_{}, scan_since_{}, last_pump_{};
};

}  // namespace strix::dist::link
