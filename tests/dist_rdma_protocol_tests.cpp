// The RoCE v2 backend's rules, without RDMA hardware, rdma-core or a GPU (src/dist_rdma.cpp builds for real only
// where rdma-core is present, so these are what the public CI sees of it):
//  - device and GID selection: an IPv4 address as its RoCE v2 GID, the sysfs GID text, and the choice of entry
//    (RoCE v2 only; a forced index; no match);
//  - the host transport's immediate: sequence and path round-trip, and the always-on sequence check modulo 2^30;
//  - the handshake: every setting both ranks must share (zero-copy included) fails at open by name when they differ;
//  - GPU-direct pipelining: the parts cover every message exactly, in 4 KiB multiples, within the immediate's part
//    field; the part immediates round-trip; a message's last part stays unpublished until its header check; queue
//    sizes cover every granted slot's parts; the identity header and the setup check;
//  - the decode Channel's zero-copy grant never lets the peer into an RX slot whose consumers have not retired;
//  - the opt-in zero-copy calls on Transport: a backend without them declines and exchange_direct is plain
//    exchange(), and the borrowing wrapper forwards every one of them (a wrapper that drops them would turn
//    zero-copy off without any other symptom).

#include "dist_rdma_protocol.hpp"
#include "xport/borrowed_transport.hpp"
#include "xport/zero_copy_grant.hpp"

#include "strix/dist/transport.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace rp = strix::dist::rdma_protocol;

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}
bool mentions(const std::string& text, const std::string& word) { return text.find(word) != std::string::npos; }

void set_env(const char* key, const char* value) {
#ifdef _WIN32
    (void)_putenv_s(key, value ? value : "");
#else
    if (value) (void)::setenv(key, value, 1);
    else (void)::unsetenv(key);
#endif
}

void test_gid() {
    const auto gid = rp::ipv4_mapped_gid("192.0.2.7");
    expect(gid.has_value(), "a dotted quad parses");
    if (gid) {
        const rp::Gid want{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 192, 0, 2, 7};
        expect(*gid == want, "an IPv4 address maps to ::ffff:a.b.c.d");
    }
    expect(rp::ipv4_mapped_gid("0.0.0.0").has_value() && rp::ipv4_mapped_gid("255.255.255.255").has_value(), "the range ends parse");
    for (const char* bad : {"", "1.2.3", "1.2.3.4.5", "256.0.0.1", "01.2.3.4", "1.2.3.4 ", " 1.2.3.4", "a.b.c.d", "::1", "1..2.3", "1.2.3.", "1234.1.1.1"})
        expect(!rp::ipv4_mapped_gid(bad).has_value(), std::string("not an IPv4 address: '") + bad + "'");

    const auto parsed = rp::parse_sysfs_gid("0000:0000:0000:0000:0000:ffff:c000:0207\n");
    expect(parsed.has_value() && gid && *parsed == *gid, "the sysfs GID text of an IPv4-mapped address parses to the same GID");
    const auto link_local = rp::parse_sysfs_gid("fe80:0000:0000:0000:0a1B:2c3d:4e5f:6a7b");
    expect(link_local.has_value() && (*link_local)[0] == 0xfe && (*link_local)[1] == 0x80 && (*link_local)[9] == 0x1b &&
               (*link_local)[15] == 0x7b, "hex digits of either case parse, in byte order");
    for (const char* bad : {"", "fe80::1", "fe80:0000:0000:0000:0000:0000:0000", "fe80:0000:0000:0000:0000:0000:0000:000g",
                            "fe80-0000:0000:0000:0000:0000:0000:0000"})
        expect(!rp::parse_sysfs_gid(bad).has_value(), std::string("not a sysfs GID: '") + bad + "'");

    if (!gid || !link_local) return;
    const std::vector<rp::GidEntry> table{
        {0, *link_local, "IB/RoCE v1"}, {1, *link_local, "RoCE v2"}, {2, *gid, "IB/RoCE v1"}, {3, *gid, "RoCE v2"}, {4, *gid, ""}};
    const auto picked = rp::pick_gid(table, *gid, -1);
    expect(picked.has_value() && table[*picked].index == 3, "the address's RoCE v2 entry is chosen, not its RoCE v1 entry");
    const auto forced = rp::pick_gid(table, *gid, 1);
    expect(forced.has_value() && table[*forced].index == 1, "a forced index picks that index whatever its address");
    expect(!rp::pick_gid(table, *gid, 2).has_value(), "a forced index of a RoCE v1 entry is not taken");
    const auto other = rp::ipv4_mapped_gid("198.51.100.1");
    expect(other && !rp::pick_gid(table, *other, -1).has_value(), "an address with no entry picks nothing");
}

void test_host_immediate() {
    for (const std::uint64_t s : {std::uint64_t{1}, std::uint64_t{0x3fffffff}, std::uint64_t{0x40000000}, std::uint64_t{0x123456789}}) {
        for (const rp::HostPath path : {rp::HostPath::window, rp::HostPath::big, rp::HostPath::direct}) {
            const std::uint32_t imm = rp::host_imm(s, path);
            expect(rp::host_path(imm) == path, "the path survives the immediate (sequence " + std::to_string(s) + ")");
            expect(rp::host_sequence_matches(imm, s), "the receiver's own count matches its sequence (sequence " + std::to_string(s) + ")");
            expect(!rp::host_sequence_matches(imm, s + 1) && !rp::host_sequence_matches(imm, s - 1),
                   "a neighbouring count does not match (sequence " + std::to_string(s) + ")");
        }
    }
    expect(rp::host_sequence_matches(rp::host_imm(5, rp::HostPath::big), 5 + (std::uint64_t{1} << 30)),
           "the check is modulo 2^30: the path bits never leak into the sequence");
}

void test_host_handshake() {
    const rp::HostConfig mine{3, 256U << 20U, 4, 4U << 20U, 1};
    expect(rp::host_config_mismatch(mine, mine).empty(), "identical settings connect");
    auto theirs = mine;
    theirs.version = 1;
    expect(mentions(rp::host_config_mismatch(mine, theirs), "version"), "a protocol version mismatch is named");
    theirs = mine;
    theirs.slot_bytes = 128U << 20U;
    expect(mentions(rp::host_config_mismatch(mine, theirs), "STRIX_RDMA_SLOT_MIB"), "a slot size mismatch names its setting");
    theirs = mine;
    theirs.window_slots = 0;
    theirs.window_slot_bytes = 0;
    expect(mentions(rp::host_config_mismatch(mine, theirs), "STRIX_RDMA_WINDOW_MIB"), "a window on one rank only names its setting");
    theirs = mine;
    theirs.window_slots = 8;
    expect(mentions(rp::host_config_mismatch(mine, theirs), "STRIX_RDMA_WINDOW_SLOTS"), "a window slot-count mismatch names its setting");
    theirs = mine;
    theirs.direct = 0;
    expect(mentions(rp::host_config_mismatch(mine, theirs), "STRIX_RDMA_DIRECT"),
           "a zero-copy mismatch names its setting (register_direct is collective: one rank alone would hang)");
    theirs = mine;
    theirs.window_slot_bytes = 8U << 20U;
    expect(mentions(rp::host_config_mismatch(mine, theirs), "STRIX_RDMA_WINDOW_MIB"), "a window slot-size mismatch names its setting");
    rp::HostConfig off = mine;
    off.window_slots = 0;
    off.window_slot_bytes = 0;
    rp::HostConfig off_other = off;
    off_other.window_slot_bytes = 4U << 20U;  // the size is irrelevant while the window is off on both ranks
    expect(rp::host_config_mismatch(off, off_other).empty(), "with the window off on both ranks its size is not compared");
}

void test_gpu_parts() {
    const std::size_t targets[] = {0, 4U << 10U, 64U << 10U, 96U << 10U, 1U << 20U};
    const std::size_t sizes[] = {0, 1, 64, 20480, (32U << 10U) - 1, 32U << 10U, 40960, 89088, 163840, 262144,
                                 1048576, 8U << 20U, (8U << 20U) + 1, 22020096, 64U << 20U};
    for (const std::size_t target : targets) {
        for (const std::size_t bytes : sizes) {
            const std::string at = " (" + std::to_string(bytes) + " bytes, target " + std::to_string(target) + ")";
            const std::size_t part = rp::gpu_part_size(bytes, target);
            const std::uint32_t parts = rp::gpu_part_count(bytes, target);
            expect(parts >= 1 && parts <= rp::kGpuMaxParts, "the part count fits the immediate's part field" + at);
            expect(bytes == 0 || static_cast<std::size_t>(parts - 1) * part < bytes, "no part is empty" + at);
            expect(static_cast<std::size_t>(parts) * part >= bytes, "the parts cover the whole message" + at);
            if (target == 0 || bytes < rp::kGpuMinSplit) {
                expect(parts == 1 && part == bytes, "below the split threshold, or with pipelining off, one write" + at);
            } else {
                expect(parts >= 2, "a split message has at least two parts (the first's copy-out overlaps the second)" + at);
                expect(part % 4096 == 0, "parts are 4 KiB multiples" + at);
            }
        }
    }
    expect(rp::gpu_part_count(163840, 96U << 10U) == 2 && rp::gpu_part_size(163840, 96U << 10U) == 81920,
           "160 KB at the default target moves as two 80 KiB parts (the measured best)");

    for (const std::uint64_t s : {std::uint64_t{1}, std::uint64_t{0xffffff}, std::uint64_t{0x1000000}, std::uint64_t{0x123456789}}) {
        for (const std::uint32_t part : {0U, 1U, 126U}) {
            for (const bool last : {false, true}) {
                const std::uint32_t imm = rp::gpu_imm(s, part, last);
                const rp::GpuImm f = rp::gpu_imm_fields(imm);
                expect(f.part == part && f.last == last, "part and last survive the immediate");
                expect(rp::gpu_imm_expected(imm, s, part), "the receiver expecting this part accepts it");
                expect(!rp::gpu_imm_expected(imm, s + 1, part) && !rp::gpu_imm_expected(imm, s, part + 1),
                       "the wrong exchange or the wrong part is refused");
                expect(rp::gpu_imm_expected(imm, s + (std::uint64_t{1} << 24), part), "the sequence check is modulo 2^24");
            }
        }
    }

    for (const std::uint32_t depth : {2U, 4U, 8U, 32U}) {
        const rp::GpuQueueDepths q = rp::gpu_queue_depths(depth);
        expect(q.receive >= depth * rp::kGpuMaxParts, "receives cover every granted slot's parts (depth " + std::to_string(depth) + ")");
        expect(q.send >= depth * (rp::kGpuMaxParts + 1), "sends cover every slot's parts and header (depth " + std::to_string(depth) + ")");
        expect(q.completion >= q.send && q.completion >= q.receive, "completion queues hold every work request (depth " + std::to_string(depth) + ")");
    }
}

void test_gpu_part_publication() {
    rp::GpuPartCount count;
    expect(count.published() == 0 && !count.checked(), "nothing published, nothing to check");
    count.arrived(false);
    count.arrived(false);
    expect(count.published() == 2, "parts before the last are published as they land");
    count.arrived(true);
    expect(count.published() == 2, "the last part waits for the header check");
    count.arrived(false);
    count.arrived(true);
    expect(count.published() == 2, "a later message's parts wait behind an unchecked earlier message");
    expect(count.checked() && count.published() == 4, "the check releases the first message and the next one's parts up to its own last");
    expect(count.checked() && count.published() == 5, "the second check releases the rest");
    expect(!count.checked(), "no message is left to check");
    std::uint64_t previous = 0;
    rp::GpuPartCount monotone;
    for (int i = 0; i < 1000; ++i) {
        monotone.arrived(i % 3 == 2);
        if (i % 7 == 0) (void)monotone.checked();
        expect(monotone.published() >= previous, "the published count never goes back");
        previous = monotone.published();
    }
}

void test_gpu_header_and_setup() {
    const rp::GpuHeader mine{rp::kGpuHeaderMagic, 7, 163840, 3, 11, 5, 42, {0, 0}};
    expect(rp::same_exchange(mine, mine), "the same exchange matches");
    auto peer = mine;
    peer.magic = 0;
    expect(!rp::same_exchange(peer, mine), "a header without the magic does not match");
    for (int field = 0; field < 6; ++field) {
        peer = mine;
        switch (field) {
        case 0: ++peer.sequence; break;
        case 1: ++peer.bytes; break;
        case 2: ++peer.plan; break;
        case 3: ++peer.request; break;
        case 4: ++peer.tag; break;
        default: ++peer.layer; break;
        }
        expect(!rp::same_exchange(peer, mine), "an exchange differing in field " + std::to_string(field) + " does not match");
    }

    const rp::GpuConfig config{4, 8U << 20U, 8U << 20U, 96U << 10U};
    expect(rp::gpu_config_mismatch(config, config).empty(), "identical GPU-direct settings connect");
    auto other = config;
    other.depth = 8;
    expect(mentions(rp::gpu_config_mismatch(config, other), "STRIX_RDMA_GPU_DEPTH"), "a depth mismatch names its setting");
    other = config;
    other.part_bytes = 64U << 10U;
    expect(mentions(rp::gpu_config_mismatch(config, other), "STRIX_RDMA_GPU_PART_KIB"),
           "a part size mismatch fails at setup, by name (the ranks would split messages differently)");
}

void test_channel_grant() {
    // RX sequence q lands in physical slot (q - 1) % slots; it may be written once the previous occupant, q - slots,
    // has retired (q - slots <= released), or when q is the exchange being published (the channel invariant).
    for (unsigned slots = 2; slots <= 9; ++slots) {
        for (std::uint64_t sequence = 1; sequence <= 40; ++sequence) {
            for (std::uint64_t released = 0; released < sequence; ++released) {
                const std::uint64_t grant = strix::xport::zero_copy_grant(sequence, released, slots);
                expect(grant >= sequence, "the exchange being published is always granted");
                for (std::uint64_t q = sequence + 1; q <= grant; ++q)
                    expect(q <= released + slots, "a granted RX sequence's slot has retired (slots " + std::to_string(slots) +
                                                       ", sequence " + std::to_string(sequence) + ", released " +
                                                       std::to_string(released) + ", granted " + std::to_string(q) + ")");
            }
        }
    }
}

// A host transport that records the zero-copy calls it receives (and copies `out` into `in` for an exchange).
class RecordingTransport final : public strix::dist::Transport {
public:
    void send(std::span<const std::byte>) override {}
    void receive(std::span<std::byte>) override {}
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        ++exchanges;
        std::copy(out.begin(), out.end(), in.begin());
    }
    int register_direct(std::span<const std::byte> tx, std::span<std::byte> rx) override {
        registered_tx = tx.size();
        registered_rx = rx.size();
        return 3;
    }
    void unregister_direct(int id) override { unregistered = id; }
    [[nodiscard]] bool direct_capable() const noexcept override { return true; }
    void exchange_direct(std::span<const std::byte> out, std::span<std::byte> in, std::uint64_t s, std::uint64_t g,
                         bool r) override {
        ++direct;
        sequence = s;
        grant = g;
        reuse_ordered = r;
        exchange(out, in);
    }
    [[nodiscard]] std::string name() const override { return "recording"; }
    int exchanges = 0, direct = 0, unregistered = -1;
    std::size_t registered_tx = 0, registered_rx = 0;
    std::uint64_t sequence = 0, grant = 0;
    bool reuse_ordered = false;
};
class PlainTransport final : public strix::dist::Transport {
public:
    void send(std::span<const std::byte>) override {}
    void receive(std::span<std::byte>) override {}
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        ++exchanges;
        std::copy(out.begin(), out.end(), in.begin());
    }
    [[nodiscard]] std::string name() const override { return "plain"; }
    int exchanges = 0;
};

void test_direct_calls() {
    std::vector<std::byte> tx(64, std::byte{7}), rx(64);
    PlainTransport plain;
    expect(!plain.direct_capable() && plain.register_direct(tx, rx) == -1, "a backend without zero-copy declines it");
    plain.exchange_direct(tx, rx, 1, 1);
    expect(plain.exchanges == 1 && rx == tx, "exchange_direct on a backend without zero-copy is plain exchange()");

    RecordingTransport recording;
    strix::xport::BorrowedTransport<> borrowed(recording);
    expect(borrowed.direct_capable(), "the borrowing wrapper forwards direct_capable()");
    expect(borrowed.register_direct(tx, std::span<std::byte>(rx).first(32)) == 3 && recording.registered_tx == 64 &&
               recording.registered_rx == 32, "the borrowing wrapper forwards register_direct() and its regions");
    std::fill(rx.begin(), rx.end(), std::byte{0});
    borrowed.exchange_direct(tx, rx, 41, 44, true);
    expect(recording.direct == 1 && recording.sequence == 41 && recording.grant == 44 && recording.reuse_ordered && rx == tx,
           "the borrowing wrapper forwards exchange_direct() with its sequence, grant and reuse ordering");
    borrowed.exchange_direct(tx, rx, 42, 44);
    expect(recording.direct == 2 && !recording.reuse_ordered, "exchange_direct() defaults to waiting for the send (reuse_ordered false)");
    borrowed.unregister_direct(3);
    expect(recording.unregistered == 3, "the borrowing wrapper forwards unregister_direct()");
}

} // namespace

// The zero-copy registration's resources (RdmaTransport::register_direct), over a counting stand-in for the
// allocator and the NIC. The grant page and its registration exist as a pair or not at all: a registration that
// fails rolls the page back and the next attempt succeeds from scratch. The per-attempt registrations are released
// when the agreement with the peer declines or throws, and kept when it commits.
void test_direct_registration_rollback() {
    struct Nic {
        int pages = 0, registrations = 0, allocations = 0, attempts = 0;
        int fail_registrations = 0;  // the next n registrations fail
    } nic;
    struct Page {};
    struct Mr { Page* page; };
    Page* page = nullptr;
    Mr* mr = nullptr;
    const auto acquire = [&] {
        return rp::acquire_registered(
            page, mr,
            [&] {
                ++nic.pages;
                ++nic.allocations;
                return new Page;
            },
            [&](Page* p) -> Mr* {
                ++nic.attempts;
                if (nic.fail_registrations > 0) {
                    --nic.fail_registrations;
                    return nullptr;
                }
                ++nic.registrations;
                return new Mr{p};
            },
            [&](Page* p) {
                --nic.pages;
                delete p;
            });
    };
    nic.fail_registrations = 1;
    expect(!acquire(), "a failed registration fails the acquisition");
    expect(page == nullptr && mr == nullptr && nic.pages == 0, "the page of a failed registration is rolled back");
    expect(acquire() && page != nullptr && mr != nullptr && mr->page == page, "the retry allocates and registers again");
    expect(nic.allocations == 2 && nic.attempts == 2 && nic.pages == 1 && nic.registrations == 1, "one page, one registration live");
    Page* const kept_page = page;
    Mr* const kept_mr = mr;
    expect(acquire() && page == kept_page && mr == kept_mr && nic.allocations == 2 && nic.attempts == 2,
           "a held pair is reused without touching the allocator or the NIC");
    // The state the old code could be left in, a page without a registration: it is registered before it is used ...
    delete mr;
    mr = nullptr;
    --nic.registrations;
    expect(acquire() && page == kept_page && mr != nullptr && nic.allocations == 2 && nic.attempts == 3,
           "a page found without a registration is registered, not assumed registered");
    // ... and released when that registration fails as well.
    delete mr;
    mr = nullptr;
    --nic.registrations;
    nic.fail_registrations = 1;
    expect(!acquire() && page == nullptr && mr == nullptr && nic.pages == 0 && nic.registrations == 0,
           "a page whose registration fails again is released");
    expect(acquire() && nic.pages == 1 && nic.registrations == 1, "and the next attempt holds a full pair");
    delete mr;
    delete page;

    // The attempt's own registrations (the caller's TX and RX regions).
    int live = 0;
    const auto attempt = [&](bool agree, bool exchange_throws) {
        int tx = 0, rx = 0;
        rp::Rollback rollback([&] {
            live -= tx + rx;
            tx = rx = 0;
        });
        tx = rx = 1;
        live += 2;
        if (exchange_throws) throw std::runtime_error("transport failed during the agreement");
        if (!agree) return false;
        rollback.commit();
        return true;
    };
    expect(!attempt(false, false) && live == 0, "a declined agreement releases the attempt's registrations");
    bool threw = false;
    try {
        (void)attempt(true, true);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    expect(threw && live == 0, "an agreement exchange that throws releases them as well");
    expect(attempt(true, false) && live == 2, "an agreed registration keeps them");
}

// The bounded cache of caller buffers registered for direct sends (rp::SendRegionCache, RdmaGpuDirect::tx_region):
// never more than its capacity, the least recently used idle entry makes room, and a region whose send the NIC has
// not completed is never released.
void test_send_region_cache() {
    std::vector<int> released;
    const auto release = [&](int handle) { released.push_back(handle); };
    rp::SendRegionCache<int> cache(3U);
    const auto add = [&](std::uintptr_t base, int handle, std::uint64_t sequence, std::uint64_t sent_through) {
        auto* entry = cache.admit(base, 0x1000U, base, sent_through, release);
        if (entry == nullptr) return false;
        entry->handle = handle;
        entry->failed = false;
        entry->last_send = sequence;
        return true;
    };
    expect(add(0x10000U, 1, 1U, 0U) && add(0x20000U, 2, 2U, 0U) && add(0x30000U, 3, 3U, 0U) && cache.size() == 3U,
           "regions are admitted up to the capacity");
    // Full, and the sends of all three are still in flight (tx_done = 0): nothing may be released.
    expect(!add(0x40000U, 4, 4U, 0U) && cache.size() == 3U && released.empty() && cache.evictions() == 0U,
           "a full cache of busy regions admits nothing and releases nothing");
    // Sends 1 and 2 completed. Region 1 is then used again (exchange 5), so region 2 is the least recently used idle one.
    auto* first = cache.find(0x10000U, 0x1000U, 0x10000U);
    expect(first != nullptr && first->handle == 1, "an admitted region is found again by range and buffer id");
    if (first != nullptr) first->last_send = 5U;
    expect(add(0x40000U, 4, 6U, 2U) && released == std::vector<int>{2} && cache.size() == 3U && cache.evictions() == 1U,
           "the least recently used region whose send completed makes room");
    expect(cache.find(0x20000U, 0x1000U, 0x20000U) == nullptr && cache.find(0x10000U, 0x1000U, 0x10000U) != nullptr,
           "the evicted region is gone, the busy one stays");
    // tx_done = 3: region 3 is idle, regions 1 (send 5) and 4 (send 6) are not, whatever their recency.
    expect(add(0x50000U, 5, 7U, 3U) && released == std::vector<int>{2, 3}, "only an idle region is evicted");
    expect(!add(0x60000U, 6, 8U, 4U) && released.size() == 2U, "regions with sends past tx_done are kept");
    // A poisoned tx_done (a failed exchange) means nothing is in flight.
    expect(add(0x60000U, 6, 8U, rp::kGpuFlagPoison) && released.size() == 3U && cache.size() == 3U, "after a failure every region is idle");
    // A long run of new allocations stays within the capacity and releases every registration it replaces.
    released.clear();
    for (std::uint64_t s = 9U; s < 209U; ++s) {
        const auto base = static_cast<std::uintptr_t>(0x100000U + s * 0x10000U);
        expect(add(base, static_cast<int>(s), s, s - 1U), "a new allocation is admitted once the earlier sends completed");
        if (cache.size() > cache.capacity()) {
            expect(false, "the cache grew past its capacity");
            break;
        }
    }
    expect(cache.size() == 3U && released.size() == 200U, "200 new allocations: 3 kept, 200 registrations released");

    // An allocation that could not be registered is remembered without a registration: evicting it releases nothing.
    rp::SendRegionCache<int> mixed(2U);
    released.clear();
    auto* failed = mixed.admit(0x1000U, 0x100U, 1U, 0U, release);
    expect(failed != nullptr && failed->failed, "a new entry is failed until its registration is stored");
    auto* good = mixed.admit(0x2000U, 0x100U, 2U, 0U, release);
    if (good != nullptr) {
        good->handle = 7;
        good->failed = false;
        good->last_send = 9U;
    }
    expect(mixed.admit(0x3000U, 0x100U, 3U, 0U, release) != nullptr && released.empty() && mixed.size() == 2U,
           "a failed entry makes room and has nothing to release");
    expect(mixed.find(0x2000U, 0x100U, 2U) != nullptr, "the registered, busy entry was kept");
    // A reallocated range: every overlapping entry belongs to a freed buffer.
    mixed.drop_overlapping(0x2080U, 0x1000U, release);
    expect(released == std::vector<int>{7} && mixed.size() == 0U, "entries overlapping a new allocation are released");
    rp::SendRegionCache<int> last(0U);
    expect(last.capacity() == 1U, "a cache holds at least one region");
    auto* only = last.admit(0x1000U, 0x100U, 1U, 0U, release);
    if (only != nullptr) {
        only->handle = 11;
        only->failed = false;
    }
    released.clear();
    last.clear(release);
    expect(released == std::vector<int>{11} && last.size() == 0U, "clearing releases every registration");
}

// The two-phase cancellation of the GPU-direct exchange (RdmaGpuDirect: signal_cancel / retire_cancelled), on the
// pieces it is built from. A progress word poisoned by a cancellation from another thread stays poisoned whatever
// the progress thread publishes around it, and the progress thread is joined once, by whoever asks first, with every
// caller returning only after it ended.
void test_gpu_cancellation() {
    std::uint64_t word = 0;
    rp::raise_flag(word, 7U);
    rp::raise_flag(word, 5U);
    expect(word == 7U, "a progress word only rises");
    rp::raise_flag(word, rp::kGpuFlagPoison);
    rp::raise_flag(word, 9U);
    expect(word == rp::kGpuFlagPoison, "a poisoned word stays poisoned under a later publication");
    for (unsigned round = 0; round < 200U; ++round) {  // the same against a publisher that is running
        alignas(8) std::uint64_t shared = 0;
        std::atomic<bool> go{false};
        std::thread publisher([&] {
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            for (std::uint64_t s = 1; s <= 2000U; ++s) rp::raise_flag(shared, s);
        });
        go.store(true, std::memory_order_release);
        rp::raise_flag(shared, rp::kGpuFlagPoison);  // signal_cancel on another thread
        const bool poisoned_at_once = std::atomic_ref<std::uint64_t>(shared).load() == rp::kGpuFlagPoison;
        publisher.join();
        if (!poisoned_at_once || shared != rp::kGpuFlagPoison) {
            expect(false, "a cancellation raced by the publisher left the word at " + std::to_string(shared));
            break;
        }
    }

    {   // retirement: the worker leaves only when woken, and is joined when join() returns
        rp::JoinOnce worker;
        std::atomic<bool> stop{false}, ended{false};
        std::atomic<unsigned> wakes{0};
        const auto wake = [&] {
            ++wakes;
            stop.store(true, std::memory_order_release);
        };
        expect(!worker.join(wake) && wakes.load() == 0U, "nothing to join before the worker started");
        worker.start([&] {
            while (!stop.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::microseconds(50));
            std::this_thread::sleep_for(std::chrono::milliseconds(20));  // work still in hand when it is asked to stop
            ended.store(true, std::memory_order_release);
        });
        // retire_cancelled() and the destructor at the same time: one of them joins, both return after the end.
        std::atomic<unsigned> joined{0}, returned_early{0};
        const auto retire = [&] {
            if (worker.join(wake)) ++joined;
            if (!ended.load(std::memory_order_acquire)) ++returned_early;
        };
        std::thread first(retire), second(retire);
        first.join();
        second.join();
        expect(joined.load() == 1U && wakes.load() == 1U, "the worker is woken and joined exactly once");
        expect(returned_early.load() == 0U, "every retirement returns only after the worker ended");
        expect(!worker.join(wake) && wakes.load() == 1U, "a later retirement (the destructor's) is a no-op");
    }
    {   // an owner that never started its worker (a declined setup) retires without one
        rp::JoinOnce idle;
        bool woke = false;
        expect(!idle.join([&] { woke = true; }) && !woke, "no worker: nothing woken, nothing joined");
    }
}

void test_port_link_gbps() {
    expect(rp::rdma_port_link_gbps(1U, 32U) == 25U, "1X EDR = 25 Gb/s");
    expect(rp::rdma_port_link_gbps(16U, 32U) == 50U, "2X EDR = 50 Gb/s");
    expect(rp::rdma_port_link_gbps(2U, 32U) == 100U, "4X EDR = 100 Gb/s");
    expect(rp::rdma_port_link_gbps(16U, 64U) == 100U, "2X HDR = 100 Gb/s");
    expect(rp::rdma_port_link_gbps(2U, 64U) == 200U, "4X HDR = 200 Gb/s");
    expect(rp::rdma_port_link_gbps(1U, 128U) == 100U, "1X NDR = 100 Gb/s");
    expect(rp::rdma_port_link_gbps(16U, 128U) == 200U, "2X NDR = 200 Gb/s");
    expect(rp::rdma_port_link_gbps(2U, 128U) == 400U, "4X NDR = 400 Gb/s");
    expect(rp::rdma_port_link_gbps(2U, 4U) == 40U, "4X QDR = 40 Gb/s");
    expect(rp::rdma_port_link_gbps(1U, 4U) == 10U, "1X QDR = 10 Gb/s");
    expect(rp::rdma_port_link_gbps(2U, 16U) == 56U, "4X FDR = 56 Gb/s");
    expect(rp::rdma_port_link_gbps(2U, 1U) == 10U, "4X SDR = 10 Gb/s");
    expect(rp::rdma_port_link_gbps(4U, 2U) == 40U, "8X DDR = 40 Gb/s");
    expect(rp::rdma_port_link_gbps(8U, 8U) == 120U, "12X FDR10 = 120 Gb/s");
    expect(rp::rdma_port_link_gbps(1U, 2U) == 5U, "1X DDR = 5 Gb/s");
    expect(rp::rdma_port_link_gbps(2U, 8U) == 40U, "4X FDR10 = 40 Gb/s");
    expect(rp::rdma_port_link_gbps(1U, 1U) == 0U, "1X SDR (2.5 Gb/s) is fractional -> 0");
    expect(rp::rdma_port_link_gbps(0U, 32U) == 0U, "unknown width -> 0");
    expect(rp::rdma_port_link_gbps(1U, 0U) == 0U, "unknown speed -> 0");
}

void test_spin_direct_and_chunking() {
    // Size-aware wait spin: spins at or below 1 MiB, blocks immediately above 1 MiB.
    expect(rp::effective_spin_us(300, 0) == 300, "0-byte message spins");
    expect(rp::effective_spin_us(300, 64) == 300, "small decode message spins");
    expect(rp::effective_spin_us(300, rp::kSpinMaxBytes) == 300, "exact 1 MiB threshold spins");
    expect(rp::effective_spin_us(300, rp::kSpinMaxBytes + 1) == 0, "above 1 MiB blocks immediately");
    expect(rp::effective_spin_us(300, std::size_t{332} << 20U) == 0, "332 MiB prefill transfer blocks");
    expect(rp::effective_spin_us(0, 64) == 0, "spin_us=0 disables spinning for all sizes");
    expect(rp::effective_spin_us(300, std::size_t{332} << 20U, 0) == 300, "max_bytes=0 disables size cap");

    // Large direct grant wait predicate.
    constexpr std::size_t kWin = std::size_t{4} << 20U;
    expect(rp::should_wait_large_direct_grant(kWin + 1, kWin + 1, kWin, 10, 10), "large symmetric self-granted waits");
    expect(rp::should_wait_large_direct_grant(std::size_t{332} << 20U, std::size_t{332} << 20U, kWin, 12, 10),
           "332 MiB with grant > seq waits");
    expect(!rp::should_wait_large_direct_grant(kWin, kWin, kWin, 10, 10), "window-sized transfer uses short spin");
    expect(!rp::should_wait_large_direct_grant(kWin + 1, kWin + 2, kWin, 10, 10), "asymmetric sizes do not wait");
    expect(!rp::should_wait_large_direct_grant(kWin + 1, kWin + 1, kWin, 9, 10), "ungranted local seq does not wait");
    expect(!rp::should_wait_large_direct_grant(0, 0, 0, 1, 1), "empty transfer does not wait");
    expect(rp::should_wait_large_direct_grant(65536, 65536, 0, 5, 5), "window disabled treats any nonzero as big");

    // Big-path chunking arithmetic & validation.
    constexpr std::size_t kSlot = std::size_t{256} << 20U;
    constexpr std::size_t k332 = 332595328U;
    expect(rp::big_chunk_count(0, kSlot) == 1U, "0 bytes is 1 chunk");
    expect(rp::big_chunk_count(kSlot, kSlot) == 1U, "exact slot size is 1 chunk");
    expect(rp::big_chunk_count(k332, kSlot) == 2U, "332.6 MB over 256 MiB is 2 chunks");
    expect(rp::big_chunk_bytes(k332, kSlot) == kSlot, "first chunk is full slot");
    expect(rp::big_chunk_bytes(k332 - kSlot, kSlot) == k332 - kSlot, "second chunk is remainder");
    expect(rp::big_chunk_count(kSlot * 2 + 1, kSlot) == 3U, "512 MiB + 1 is 3 chunks");
    expect(rp::big_chunk_count(~std::size_t{0}, kSlot) == 1U + ((~std::size_t{0} - 1U) / kSlot),
           "big_chunk_count does not overflow near SIZE_MAX");

    expect(rp::is_valid_big_chunk(true, kSlot, k332, kSlot), "full slot big-path chunk accepted");
    expect(rp::is_valid_big_chunk(true, k332 - kSlot, k332 - kSlot, kSlot, true), "final big-path continuation accepted");
    expect(rp::is_valid_big_chunk(false, k332, k332, kSlot, false), "single full-size direct write accepted");
    expect(!rp::is_valid_big_chunk(false, k332 - kSlot, k332 - kSlot, kSlot, true),
           "non-big-path continuation (window or direct) rejected mid-chunk");
    expect(!rp::is_valid_big_chunk(false, kSlot, k332, kSlot), "non-big-path short chunk rejected");
    expect(!rp::is_valid_big_chunk(true, kSlot - 1, k332, kSlot), "short non-final big chunk rejected");
    expect(!rp::is_valid_big_chunk(true, kSlot + 1, k332, kSlot), "oversized chunk rejected");
}

// The two runtime switches of the size-aware spin and the large direct grant wait: defaults, the off value that
// restores the incumbent behaviour, explicit values, and strict parsing (a bad value names the variable).
void test_spin_and_large_wait_switches() {
    set_env("STRIX_RDMA_SPIN_MAX_KIB", nullptr);
    expect(rp::spin_max_bytes_from_env() == rp::kSpinMaxBytes, "STRIX_RDMA_SPIN_MAX_KIB unset: 1 MiB cap");
    set_env("STRIX_RDMA_SPIN_MAX_KIB", "0");
    const std::size_t off = rp::spin_max_bytes_from_env();
    expect(off == 0, "STRIX_RDMA_SPIN_MAX_KIB=0: no cap");
    expect(rp::effective_spin_us(10, std::size_t{332} << 20U, off) == 10, "STRIX_RDMA_SPIN_MAX_KIB=0 spins at every size");
    set_env("STRIX_RDMA_SPIN_MAX_KIB", "4096");
    const std::size_t four = rp::spin_max_bytes_from_env();
    expect(four == std::size_t{4} << 20U, "STRIX_RDMA_SPIN_MAX_KIB=4096: 4 MiB cap");
    expect(rp::effective_spin_us(10, std::size_t{4} << 20U, four) == 10, "a 4 MiB window message spins under a 4 MiB cap");
    expect(rp::effective_spin_us(10, (std::size_t{4} << 20U) + 1, four) == 0, "above the 4 MiB cap blocks at once");
    set_env("STRIX_RDMA_SPIN_MAX_KIB", "lots");
    bool threw = false;
    try { (void)rp::spin_max_bytes_from_env(); } catch (const std::invalid_argument& e) {
        threw = mentions(e.what(), "STRIX_RDMA_SPIN_MAX_KIB");
    }
    expect(threw, "a malformed STRIX_RDMA_SPIN_MAX_KIB fails by name");
    set_env("STRIX_RDMA_SPIN_MAX_KIB", nullptr);

    set_env("STRIX_RDMA_DIRECT_LARGE_WAIT_MS", nullptr);
    expect(rp::direct_large_wait_ms_from_env() == rp::kLargeDirectGrantWaitMs, "STRIX_RDMA_DIRECT_LARGE_WAIT_MS unset: 50 ms");
    set_env("STRIX_RDMA_DIRECT_LARGE_WAIT_MS", "0");
    expect(rp::direct_large_wait_ms_from_env() == 0, "STRIX_RDMA_DIRECT_LARGE_WAIT_MS=0 reads as off");
    set_env("STRIX_RDMA_DIRECT_LARGE_WAIT_MS", "200");
    expect(rp::direct_large_wait_ms_from_env() == 200, "STRIX_RDMA_DIRECT_LARGE_WAIT_MS=200");
    set_env("STRIX_RDMA_DIRECT_LARGE_WAIT_MS", "-1");
    threw = false;
    try { (void)rp::direct_large_wait_ms_from_env(); } catch (const std::invalid_argument& e) {
        threw = mentions(e.what(), "STRIX_RDMA_DIRECT_LARGE_WAIT_MS");
    }
    expect(threw, "an out-of-range STRIX_RDMA_DIRECT_LARGE_WAIT_MS fails by name");
    set_env("STRIX_RDMA_DIRECT_LARGE_WAIT_MS", nullptr);

    // The wait bound: off when either switch is off, else capped by the transport timeout.
    expect(rp::large_direct_grant_wait_ms(50, 5, 30000) == 50, "default: 50 ms wait");
    expect(rp::large_direct_grant_wait_ms(0, 5, 30000) == 0, "STRIX_RDMA_DIRECT_LARGE_WAIT_MS=0: no wait");
    expect(rp::large_direct_grant_wait_ms(50, 0, 30000) == 0, "STRIX_RDMA_DIRECT_WAIT_US=0 also turns the wait off");
    expect(rp::large_direct_grant_wait_ms(50, 5, 20) == 20, "the wait never outlasts the transport timeout");
    expect(rp::large_direct_grant_wait_ms(50, 5, 0) == 0, "no timeout budget: no wait");
}

int main() try {
    test_port_link_gbps();
    test_spin_direct_and_chunking();
    test_spin_and_large_wait_switches();
    test_gid();
    test_host_immediate();
    test_host_handshake();
    test_gpu_parts();
    test_gpu_part_publication();
    test_gpu_header_and_setup();
    test_channel_grant();
    test_direct_calls();
    test_gpu_cancellation();
    test_direct_registration_rollback();
    test_send_region_cache();
    if (failures != 0) {
        std::cerr << failures << " RDMA protocol check(s) failed\n";
        return 1;
    }
    std::cout << "dist rdma protocol tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "dist rdma protocol tests: " << e.what() << '\n';
    return 1;
}
