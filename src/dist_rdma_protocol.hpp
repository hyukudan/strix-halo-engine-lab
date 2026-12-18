#pragma once

// The RoCE v2 backend's wire rules (src/dist_rdma.cpp), kept free of rdma-core and HIP so that they build and are
// tested on every machine (tests/dist_rdma_protocol_tests.cpp), with or without RDMA hardware. The backend itself
// compiles for real only where rdma-core is present; what lives here is what both ranks must compute identically,
// or what a peer's data is checked against, so a change here changes the protocol: both ranks run the same build.

#include "strix/env_flags.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace strix::dist::rdma_protocol {

using Gid = std::array<std::uint8_t, 16>;

// ---- link rate decoding ---------------------------------------------------------------------------------------------

// Nominal integer Gb/s from ibv_port_attr active_width and active_speed (ibv_query_port); 0 for unknown or
// fractional rates (e.g. 1X SDR = 2.5 Gb/s), matching LinkLayout's whole-Gb/s contract.
[[nodiscard]] inline unsigned rdma_port_link_gbps(std::uint8_t active_width, std::uint8_t active_speed) noexcept {
    unsigned lanes = 0;
    switch (active_width) {
    case 1U: lanes = 1U; break;   // IBV_WIDTH_1X
    case 2U: lanes = 4U; break;   // IBV_WIDTH_4X
    case 4U: lanes = 8U; break;   // IBV_WIDTH_8X
    case 8U: lanes = 12U; break;  // IBV_WIDTH_12X
    case 16U: lanes = 2U; break;  // IBV_WIDTH_2X
    default: return 0U;
    }
    switch (active_speed) {
    case 1U: return (lanes % 2U == 0U) ? (lanes * 5U) / 2U : 0U;  // SDR: 2.5 Gb/s per lane
    case 2U: return lanes * 5U;    // DDR: 5 Gb/s
    case 4U:                       // QDR: 10 Gb/s
    case 8U: return lanes * 10U;   // FDR10: 10 Gb/s
    case 16U: return lanes * 14U;  // FDR: 14 Gb/s
    case 32U: return lanes * 25U;  // EDR: 25 Gb/s (1X=25G, 2X=50G, 4X=100G)
    case 64U: return lanes * 50U;  // HDR: 50 Gb/s (1X=50G, 2X=100G, 4X=200G)
    case 128U: return lanes * 100U; // NDR: 100 Gb/s (1X=100G, 2X=200G, 4X=400G)
    default: return 0U;
    }
}

// ---- device and GID selection ---------------------------------------------------------------------------------------

// The GID of an IPv4 address as RoCE v2 stores it (IPv4-mapped IPv6, ::ffff:a.b.c.d); nothing for anything but a
// dotted quad of four decimal fields 0..255 without leading zeros (what inet_pton accepts for AF_INET).
inline std::optional<Gid> ipv4_mapped_gid(std::string_view address) {
    Gid gid{};
    gid[10] = 0xffU;
    gid[11] = 0xffU;
    std::size_t at = 0;
    for (int field = 0; field < 4; ++field) {
        if (field > 0) {
            if (at >= address.size() || address[at] != '.') return std::nullopt;
            ++at;
        }
        const std::size_t first = at;
        unsigned value = 0;
        while (at < address.size() && address[at] >= '0' && address[at] <= '9' && at - first < 3) {
            value = value * 10U + static_cast<unsigned>(address[at] - '0');
            ++at;
        }
        const std::size_t digits = at - first;
        if (digits == 0 || value > 255U || (digits > 1 && address[first] == '0')) return std::nullopt;
        gid[static_cast<std::size_t>(12 + field)] = static_cast<std::uint8_t>(value);
    }
    if (at != address.size()) return std::nullopt;
    return gid;
}

// One line of /sys/class/infiniband/<dev>/ports/1/gids/<n>: eight colon-separated groups of four hex digits.
inline std::optional<Gid> parse_sysfs_gid(std::string_view text) {
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.remove_suffix(1);
    if (text.size() != 39) return std::nullopt;
    Gid gid{};
    for (std::size_t word = 0; word < 8; ++word) {
        if (word > 0 && text[word * 5 - 1] != ':') return std::nullopt;
        unsigned value = 0;
        for (std::size_t digit = 0; digit < 4; ++digit) {
            const char c = text[word * 5 + digit];
            unsigned nibble = 0;
            if (c >= '0' && c <= '9') nibble = static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') nibble = static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') nibble = static_cast<unsigned>(c - 'A' + 10);
            else return std::nullopt;
            value = (value << 4U) | nibble;
        }
        gid[word * 2] = static_cast<std::uint8_t>(value >> 8U);
        gid[word * 2 + 1] = static_cast<std::uint8_t>(value & 0xffU);
    }
    return gid;
}

struct GidEntry {
    int index = 0;
    Gid gid{};
    std::string type;  // gid_attrs/types/<n>: "RoCE v2", "IB/RoCE v1", ...
};

// The entry to use from one device's GID table: only RoCE v2 entries count (an address can appear under RoCE v1 at
// another index); a forced index (STRIX_RDMA_GID_INDEX, >= 0) picks that index, else the entry whose GID is `want`.
inline std::optional<std::size_t> pick_gid(std::span<const GidEntry> table, const Gid& want, int forced_index) {
    for (std::size_t i = 0; i < table.size(); ++i) {
        if (table[i].type != "RoCE v2") continue;
        if (forced_index >= 0 ? table[i].index == forced_index : table[i].gid == want) return i;
    }
    return std::nullopt;
}

// ---- host transport -------------------------------------------------------------------------------------------------

// The immediate of every message write: the sender's sequence in the low 30 bits (the receiver compares them with
// its own 64-bit count modulo 2^30); bit 31: big path (the receiver acknowledges it); bit 30: zero-copy (written into
// the caller's registered buffer); neither: a message-window slot.
inline constexpr std::uint32_t kImmSequence = 0x3fffffffU;
inline constexpr std::uint32_t kImmDirect = 0x40000000U;
inline constexpr std::uint32_t kImmBig = 0x80000000U;

enum class HostPath { window, big, direct };

constexpr std::uint32_t host_imm(std::uint64_t sequence, HostPath path) noexcept {
    const auto low = static_cast<std::uint32_t>(sequence & kImmSequence);
    return path == HostPath::big ? (low | kImmBig) : path == HostPath::direct ? (low | kImmDirect) : low;
}
constexpr HostPath host_path(std::uint32_t imm) noexcept {
    return (imm & kImmDirect) != 0 ? HostPath::direct : (imm & kImmBig) != 0 ? HostPath::big : HostPath::window;
}
constexpr bool host_sequence_matches(std::uint32_t imm, std::uint64_t expected) noexcept {
    return (imm & kImmSequence) == static_cast<std::uint32_t>(expected & kImmSequence);
}

// Size-aware wait spin: spin on short waits (decode collectives, control votes) where CQ polling saves
// completion-channel wake-up latency, and block immediately on large transfers (> max_bytes) whose wire time
// is milliseconds so CPU spinning does not steal APU power budget from the GPU. max_bytes == 0 spins at every
// size (the incumbent behaviour). kSpinMaxBytes is the default of STRIX_RDMA_SPIN_MAX_KIB.
inline constexpr std::size_t kSpinMaxBytes = std::size_t{1} << 20U;  // 1 MiB
[[nodiscard]] constexpr long effective_spin_us(long spin_us, std::size_t bytes,
                                               std::size_t max_bytes = kSpinMaxBytes) noexcept {
    return (spin_us > 0 && (max_bytes == 0 || bytes <= max_bytes)) ? spin_us : 0;
}

// STRIX_RDMA_SPIN_MAX_KIB (default 1024 = kSpinMaxBytes; 0 = spin at every size): the largest message, in KiB,
// whose completion wait spins for STRIX_RDMA_SPIN_US before blocking. Returns bytes; 0 means no cap.
[[nodiscard]] inline std::size_t spin_max_bytes_from_env() {
    return envcfg::number<std::size_t>("STRIX_RDMA_SPIN_MAX_KIB", kSpinMaxBytes >> 10U, 0, std::size_t{1} << 21U)
           << 10U;
}

// Low-CPU grant wait cap for large zero-copy transfers (> window_slot_bytes) where falling back to the
// synchronous big path costs multiple large host memcpys plus an acknowledgement round trip.
// kLargeDirectGrantWaitMs is the default of STRIX_RDMA_DIRECT_LARGE_WAIT_MS.
inline constexpr long kLargeDirectGrantWaitMs = 50L;
// STRIX_RDMA_DIRECT_LARGE_WAIT_MS (default 50; 0 = off, the incumbent behaviour): how long such an exchange parks
// for the peer's grant after the STRIX_RDMA_DIRECT_WAIT_US spin (which, at 0, turns this wait off as well).
[[nodiscard]] inline long direct_large_wait_ms_from_env() {
    return envcfg::number<long>("STRIX_RDMA_DIRECT_LARGE_WAIT_MS", kLargeDirectGrantWaitMs, 0, 10000);
}
// The bound of that wait: 0 (no wait) when either switch is off, else the configured wait capped by the
// transport timeout.
[[nodiscard]] constexpr long large_direct_grant_wait_ms(long configured_ms, long direct_wait_us,
                                                        long timeout_ms) noexcept {
    if (configured_ms <= 0 || direct_wait_us <= 0 || timeout_ms <= 0) return 0;
    return configured_ms < timeout_ms ? configured_ms : timeout_ms;
}
[[nodiscard]] constexpr bool should_wait_large_direct_grant(std::size_t out_bytes, std::size_t in_bytes,
                                                            std::size_t window_slot_bytes, std::uint64_t grant,
                                                            std::uint64_t sequence) noexcept {
    return out_bytes > 0 && out_bytes == in_bytes && out_bytes > window_slot_bytes && grant >= sequence;
}

// Big-path chunking for messages larger than the registered RDMA slot (slot_bytes). Both ranks agree on
// slot_bytes during handshake, so chunk boundaries match without changing the wire protocol.
[[nodiscard]] constexpr std::size_t big_chunk_bytes(std::size_t remaining, std::size_t slot_bytes) noexcept {
    return (slot_bytes == 0 || remaining <= slot_bytes) ? remaining : slot_bytes;
}
[[nodiscard]] constexpr std::size_t big_chunk_count(std::size_t bytes, std::size_t slot_bytes) noexcept {
    return (bytes == 0 || slot_bytes == 0) ? 1U : 1U + (bytes - 1U) / slot_bytes;
}
[[nodiscard]] constexpr bool is_valid_big_chunk(bool big_path, std::size_t received_bytes, std::size_t remaining,
                                                std::size_t slot_bytes, bool continuation = false) noexcept {
    if (continuation && !big_path) return false;
    if (received_bytes == remaining) return true;
    return big_path && slot_bytes > 0 && received_bytes == slot_bytes && received_bytes < remaining;
}

// What the handshake compares; the environment can differ per rank, so a mismatch must fail at open, by name.
struct HostConfig {
    std::uint32_t version = 0;
    std::uint64_t slot_bytes = 0;         // STRIX_RDMA_SLOT_MIB
    std::uint32_t window_slots = 0;       // STRIX_RDMA_WINDOW_SLOTS; 0 = window disabled (STRIX_RDMA_WINDOW_MIB=0)
    std::uint64_t window_slot_bytes = 0;  // STRIX_RDMA_WINDOW_MIB
    std::uint32_t direct = 0;             // STRIX_RDMA_DIRECT (register_direct is collective)
};

// Empty when the two ranks can talk, else why not, naming the setting to align.
inline std::string host_config_mismatch(const HostConfig& mine, const HostConfig& theirs) {
    const auto n = [](auto v) { return std::to_string(v); };
    if (theirs.version != mine.version)
        return "RDMA protocol version mismatch: this rank " + n(mine.version) + ", the peer " + n(theirs.version);
    if (theirs.slot_bytes != mine.slot_bytes)
        return "RDMA slot mismatch: this rank " + n(mine.slot_bytes) + " bytes, the peer " + n(theirs.slot_bytes) +
               "; STRIX_RDMA_SLOT_MIB must match on both ranks";
    if ((theirs.window_slots != 0) != (mine.window_slots != 0))
        return "RDMA window mismatch: the window is enabled on one rank only (this rank " + n(mine.window_slots) +
               " slots, the peer " + n(theirs.window_slots) + "; STRIX_RDMA_WINDOW_MIB must be the same on both ranks)";
    if (mine.window_slots != 0 && theirs.window_slots != mine.window_slots)
        return "RDMA window slot-count mismatch: this rank " + n(mine.window_slots) + ", the peer " +
               n(theirs.window_slots) + "; STRIX_RDMA_WINDOW_SLOTS must match on both ranks";
    if (mine.window_slots != 0 && theirs.window_slot_bytes != mine.window_slot_bytes)
        return "RDMA window slot-size mismatch: this rank " + n(mine.window_slot_bytes) + ", the peer " +
               n(theirs.window_slot_bytes) + "; STRIX_RDMA_WINDOW_MIB must match on both ranks";
    if (theirs.direct != mine.direct)
        return std::string("RDMA zero-copy setting mismatch: this rank ") + (mine.direct ? "on" : "off") + ", the peer " +
               (theirs.direct ? "on" : "off") + "; STRIX_RDMA_DIRECT must match on both ranks";
    return {};
}

// ---- GPU-direct device exchange -------------------------------------------------------------------------------------

// Pipelining: a message of at least kGpuMinSplit bytes moves as max(2, ceil(bytes / target)) even parts, each a
// multiple of 4 KiB, at most kGpuMaxParts (the immediate's part field); the last part takes the remainder. Measured:
// fewer, even parts beat many small ones (each costs a wait and a copy on the stream), and two beat one (the first
// part's copy-out overlaps the second's transfer). target 0: one write per message.
inline constexpr std::size_t kGpuMaxParts = 127;
inline constexpr std::size_t kGpuMinSplit = std::size_t{32} << 10U;

constexpr std::size_t gpu_part_size(std::size_t bytes, std::size_t target) noexcept {
    if (target == 0 || bytes < kGpuMinSplit) return bytes;
    std::size_t parts = std::max<std::size_t>(2, (bytes + target - 1) / target);
    parts = std::min(parts, kGpuMaxParts);
    return ((bytes + parts - 1) / parts + 4095) & ~std::size_t{4095};
}
constexpr std::uint32_t gpu_part_count(std::size_t bytes, std::size_t target) noexcept {
    const std::size_t part = gpu_part_size(bytes, target);
    return part == 0 ? 1U : static_cast<std::uint32_t>((bytes + part - 1) / part);
}

// Queue sizes for the GPU-direct queue pair, so that a part never waits for a posted receive (an RNR retry costs
// milliseconds): the peer may have every granted slot's parts in flight, depth x kGpuMaxParts receives, and this rank
// as many payload writes plus one inline header per message and the grant writes. Never below the sizes measured at
// the default depth.
struct GpuQueueDepths {
    std::uint32_t send = 0, receive = 0, completion = 0;
};
constexpr GpuQueueDepths gpu_queue_depths(std::uint32_t depth) noexcept {
    const auto parts = static_cast<std::uint32_t>(depth * kGpuMaxParts);
    const std::uint32_t send = std::max<std::uint32_t>(1024, parts + depth + 64);
    const std::uint32_t receive = std::max<std::uint32_t>(640, parts + 16);
    return {send, receive, std::max<std::uint32_t>(2048, std::max(send, receive))};
}

// The immediate of each part's write: the sequence's low 24 bits, then a last-part bit, then the part index.
struct GpuImm {
    std::uint32_t sequence24 = 0, part = 0;
    bool last = false;
};
constexpr std::uint32_t gpu_imm(std::uint64_t sequence, std::uint32_t part, bool last) noexcept {
    return static_cast<std::uint32_t>(((sequence & 0xffffffU) << 8U) | (last ? 0x80U : 0U) | (part & 0x7fU));
}
constexpr GpuImm gpu_imm_fields(std::uint32_t imm) noexcept { return {imm >> 8U, imm & 0x7fU, (imm & 0x80U) != 0}; }
// Whether a write is the one the receiver expects next: part `part` of its exchange `sequence`.
constexpr bool gpu_imm_expected(std::uint32_t imm, std::uint64_t sequence, std::uint32_t part) noexcept {
    const GpuImm f = gpu_imm_fields(imm);
    return f.sequence24 == static_cast<std::uint32_t>(sequence & 0xffffffU) && f.part == part;
}

// A page and its registration, held as a pair or not at all. A page whose registration fails is freed again, so the
// next attempt allocates and registers anew; a page found without a registration is registered before it is used.
// True: both exist. `registration_of(page)` returns null on failure, `free_page(page)` releases a page.
template <class Page, class Registration, class Allocate, class Register, class Free>
[[nodiscard]] bool acquire_registered(Page*& page, Registration*& registration, Allocate&& allocate, Register&& registration_of,
                                      Free&& free_page) {
    if (page != nullptr && registration != nullptr) return true;
    if (page == nullptr) page = allocate();
    registration = page != nullptr ? registration_of(page) : nullptr;
    if (registration != nullptr) return true;
    if (page != nullptr) free_page(page);
    page = nullptr;
    return false;
}

// Undoes what an attempt acquired unless the attempt commits: a return or an exception on the way (a peer that
// declines, a transport that fails during the agreement) runs `undo` once.
template <class Undo> class Rollback {
public:
    explicit Rollback(Undo undo) : undo_(std::move(undo)) {}
    ~Rollback() {
        if (armed_) undo_();
    }
    Rollback(const Rollback&) = delete;
    Rollback& operator=(const Rollback&) = delete;
    void commit() noexcept { armed_ = false; }

private:
    Undo undo_;
    bool armed_ = true;
};

// The progress words a device stream waits on (rx_flag, tx_done, the published parts) only rise, and a failure
// raises them to the top value so every wait ends. A cancellation is signalled from another thread while the progress
// thread may be publishing: raise_flag keeps whichever is larger, so a word that was poisoned stays poisoned.
inline constexpr std::uint64_t kGpuFlagPoison = ~std::uint64_t{0};
inline void raise_flag(std::uint64_t& word, std::uint64_t value) noexcept {
    std::atomic_ref<std::uint64_t> shared(word);
    std::uint64_t seen = shared.load(std::memory_order_acquire);
    while (seen < value && !shared.compare_exchange_weak(seen, value, std::memory_order_release, std::memory_order_acquire)) {}
}

// A progress thread that is joined exactly once, whoever asks first: the retirement of a cancelled exchange or the
// owner's destructor, possibly on different threads. `wake` makes the thread's body return; it runs before the join
// under the same lock, so every caller returns only after the thread has ended.
class JoinOnce {
public:
    JoinOnce() = default;
    JoinOnce(const JoinOnce&) = delete;
    JoinOnce& operator=(const JoinOnce&) = delete;
    template <class Body> void start(Body&& body) {
        const std::lock_guard<std::mutex> lock(mutex_);
        thread_ = std::thread(std::forward<Body>(body));
    }
    // True: this call ended the thread. False: it had already ended, or never started.
    template <class Wake> bool join(Wake&& wake) noexcept {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (!thread_.joinable()) return false;
        wake();
        thread_.join();
        return true;
    }

private:
    std::mutex mutex_;
    std::thread thread_;
};

// The receiver's published part count: finish() copies part k of the stream of parts out once the count reaches
// k. A message's last part is held back until its header has been checked, so work that waits for the last part
// (all later work on the stream) runs only after the check.
class GpuPartCount {
public:
    void arrived(bool last) {
        ++arrived_;
        if (last) unchecked_ends_.push_back(arrived_);
    }
    // The oldest fully arrived message passed its header check; false if no message was waiting for one.
    bool checked() {
        if (unchecked_ends_.empty()) return false;
        unchecked_ends_.pop_front();
        return true;
    }
    [[nodiscard]] std::uint64_t published() const noexcept {
        return unchecked_ends_.empty() ? arrived_ : unchecked_ends_.front() - 1;
    }

private:
    std::uint64_t arrived_ = 0;
    std::deque<std::uint64_t> unchecked_ends_;  // cumulative part counts at the end of each unchecked message
};

// Caller buffers kept registered for sends straight from them (RdmaGpuDirect), bounded to `capacity` entries. An
// entry is one allocation: its range and buffer id, its registration (`Handle`), and the last exchange sent from it.
// A registration may be released only once the NIC has finished reading the buffer, which the host can tell: the
// progress thread publishes the last exchange whose send completed (`sent_through`). At capacity the least recently
// used entry with no send in flight makes room; when every entry still has one, nothing is admitted and the caller
// takes the copy path for that exchange. An allocation that could not be registered is remembered as `failed` (it has
// no registration to release) so it is not tried again on every send. One thread only (the exchange's caller).
template <class Handle> class SendRegionCache {
public:
    struct Entry {
        std::uintptr_t base = 0;
        std::size_t size = 0;
        unsigned long long id = 0;
        Handle handle{};
        bool failed = false;
        std::uint64_t last_send = 0;  // the last exchange sent from this buffer (0: none yet)
        std::uint64_t used = 0;       // recency
    };
    explicit SendRegionCache(std::size_t capacity) : capacity_(std::max<std::size_t>(capacity, 1U)) {}
    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::uint64_t evictions() const noexcept { return evictions_; }

    // The entry of exactly this allocation, or null. The pointer is valid until the next call that changes the cache.
    [[nodiscard]] Entry* find(std::uintptr_t base, std::size_t size, unsigned long long id) noexcept {
        for (auto& entry : entries_)
            if (entry.base == base && entry.size == size && entry.id == id) {
                entry.used = ++tick_;
                return &entry;
            }
        return nullptr;
    }
    // A new allocation at [base, base + size): every entry overlapping it belongs to a buffer that was freed.
    template <class Release> void drop_overlapping(std::uintptr_t base, std::size_t size, Release&& release) {
        std::erase_if(entries_, [&](Entry& entry) {
            if (entry.base >= base + size || base >= entry.base + entry.size) return false;
            if (!entry.failed) release(entry.handle);
            return true;
        });
    }
    // A new entry for this allocation, marked failed until the caller stores its registration. Null: the cache is
    // full and every entry has a send in flight (last_send > sent_through); nothing was released.
    template <class Release>
    [[nodiscard]] Entry* admit(std::uintptr_t base, std::size_t size, unsigned long long id, std::uint64_t sent_through,
                               Release&& release) {
        if (entries_.size() >= capacity_) {
            auto victim = entries_.end();
            for (auto it = entries_.begin(); it != entries_.end(); ++it)
                if ((it->failed || it->last_send <= sent_through) && (victim == entries_.end() || it->used < victim->used))
                    victim = it;
            if (victim == entries_.end()) return nullptr;
            if (!victim->failed) release(victim->handle);
            entries_.erase(victim);
            ++evictions_;
        }
        entries_.push_back(Entry{base, size, id, Handle{}, true, 0U, ++tick_});
        return &entries_.back();
    }
    template <class Release> void clear(Release&& release) {
        for (auto& entry : entries_)
            if (!entry.failed) release(entry.handle);
        entries_.clear();
    }

private:
    std::size_t capacity_;
    std::vector<Entry> entries_;
    std::uint64_t tick_ = 0, evictions_ = 0;
};

// The 64-byte identity header written inline ahead of each message; the receiver compares the peer's with its own
// exchange before publishing it.
struct GpuHeader {
    std::uint64_t magic, sequence, bytes, plan, request;
    std::uint32_t tag, layer;
    std::uint64_t pad[2];
};
static_assert(sizeof(GpuHeader) == 64);
inline constexpr std::uint64_t kGpuHeaderMagic = 0x4447524d44524753ULL;  // "SGRDMRGD"

constexpr bool same_exchange(const GpuHeader& peer, const GpuHeader& mine) noexcept {
    return peer.magic == kGpuHeaderMagic && peer.magic == mine.magic && peer.sequence == mine.sequence &&
           peer.bytes == mine.bytes && peer.plan == mine.plan && peer.request == mine.request && peer.tag == mine.tag &&
           peer.layer == mine.layer;
}

struct GpuConfig {
    std::uint32_t depth = 0;       // STRIX_RDMA_GPU_DEPTH
    std::uint64_t slot_bytes = 0;  // STRIX_RDMA_GPU_SLOT_MIB
    std::uint64_t stride = 0;      // slot_bytes rounded up to 4 KiB
    std::uint64_t part_bytes = 0;  // STRIX_RDMA_GPU_PART_KIB
};

// Empty when the two ranks' GPU-direct settings agree, else why not, naming the setting to align.
inline std::string gpu_config_mismatch(const GpuConfig& mine, const GpuConfig& theirs) {
    const auto n = [](auto v) { return std::to_string(v); };
    if (theirs.depth != mine.depth || theirs.slot_bytes != mine.slot_bytes || theirs.stride != mine.stride)
        return "rdma gpu-direct: depth or slot size differ between the ranks (this rank " + n(mine.depth) + " x " +
               n(mine.slot_bytes) + ", the peer " + n(theirs.depth) + " x " + n(theirs.slot_bytes) +
               "; STRIX_RDMA_GPU_DEPTH / STRIX_RDMA_GPU_SLOT_MIB must match)";
    if (theirs.part_bytes != mine.part_bytes)
        return "rdma gpu-direct: part size differs between the ranks (this rank " + n(mine.part_bytes) +
               " bytes, the peer " + n(theirs.part_bytes) + "; STRIX_RDMA_GPU_PART_KIB must match)";
    return {};
}

} // namespace strix::dist::rdma_protocol
