// Setup of the GPU-direct exchange over real USB4 streams in gpu_direct mode, and the DMA-BUF arenas.
#include "strix/env_flags.hpp"
#include "dist/export_fd.hpp"
#include "dist/usb4_driver_state.hpp"
#include "dist/usb4_sysfs.hpp"
#include "dist_pairing_rules.hpp"
#include "strix/dist/gpu_direct_parts.hpp"
#include "strix/dist/communicator.hpp"
#include "strix/dist/gpu_direct.hpp"
#include "strix/dist/transport_spec.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <set>
#include <cerrno>
#include <optional>
#include <system_error>
#include <thread>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <array>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::dist {
namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("gpu-direct setup: " + what); }
void check(hipError_t e, const char* what) {
    if (e != hipSuccess) fail(std::string(what) + ": " + hipGetErrorString(e));
}
// "69323804-a1a7-9067-ffff-ffffffffffff" -> 16 bytes in printed order.
std::array<std::uint8_t, 16> parse_uuid(const std::string& text) {
    std::array<std::uint8_t, 16> out{};
    std::string hex;
    for (const char ch : text) if (std::isxdigit(static_cast<unsigned char>(ch))) hex += ch;
    if (hex.size() != 32U) return out;
    for (std::size_t i = 0; i < 16U; ++i) out[i] = static_cast<std::uint8_t>(std::stoul(hex.substr(2U * i, 2U), nullptr, 16));
    return out;
}
// The same identifier in the printed order or with the first three fields byte-swapped (the two uuid layouts).
bool same_uuid(const std::uint8_t* a, const std::array<std::uint8_t, 16>& b) {
    if (std::memcmp(a, b.data(), 16) == 0) return true;
    std::array<std::uint8_t, 16> s = b;
    std::reverse(s.begin(), s.begin() + 4);
    std::reverse(s.begin() + 4, s.begin() + 6);
    std::reverse(s.begin() + 6, s.begin() + 8);
    return std::memcmp(a, s.data(), 16) == 0;
}

// Fixed-size control message over the host transport (both ranks send the same size).
constexpr std::size_t message_bytes = 4096;
std::string swap_text(Transport& control, const std::string& mine) {
    if (mine.size() >= message_bytes) fail("control message too long");
    std::vector<std::byte> out(message_bytes + sizeof(Trailer)), in(message_bytes + sizeof(Trailer));
    std::memcpy(out.data(), mine.data(), mine.size());
    control.exchange(out, in);
    const auto* chars = reinterpret_cast<const char*>(in.data());
    const auto length = strnlen(chars, message_bytes);
    if (length == message_bytes || !std::all_of(chars + length, chars + message_bytes, [](char c) { return !c; }))
        fail("malformed control message padding");
    return std::string(chars, length);
}
std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> out;
    std::stringstream in(text);
    for (std::string line; std::getline(in, line);) if (!line.empty()) out.push_back(line);
    return out;
}

struct ArenaFd {
    int fd = -1;
    sgu_buffer description{};
    bool identified = false;

    bool same_file() const noexcept {
        struct stat st{};
        return ::fstat(fd, &st) == 0 && static_cast<std::uint64_t>(st.st_dev) == description.fd_device &&
               static_cast<std::uint64_t>(st.st_ino) == description.fd_inode;
    }
    void require_current() const {
        const int flags = ::fcntl(fd, F_GETFD);
        if (!identified || flags < 0 || !(flags & FD_CLOEXEC) || !same_file())
            fail("DMA-BUF descriptor changed or lost close-on-exec");
    }
    ~ArenaFd() {
        // Never close somebody else's replacement for a stale descriptor.
        if (fd >= 0 && (!identified || same_file())) (void)::close(fd);
    }
    void bind(void* pointer, std::size_t bytes, std::uint64_t generation) {
        check(hipMemGetHandleForAddressRange(&fd, reinterpret_cast<hipDeviceptr_t>(pointer), bytes, hipMemRangeHandleTypeDmaBufFd, 0),
              "DMA-BUF export of an arena (hipMemGetHandleForAddressRange)");
        if (fd < 0) fail("DMA-BUF export returned no descriptor");
        transport::protect_export_fd(fd, [](int f) { return ::fcntl(f, F_GETFD); },
                                     [](int f, int flags) { return ::fcntl(f, F_SETFD, flags); });
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !st.st_ino) fail("fstat of an exported DMA-BUF failed");
        description.fd = fd;
        description.full_bytes = description.window_bytes = bytes;
        description.allocation_generation = generation;
        description.fd_device = static_cast<std::uint64_t>(st.st_dev);
        description.fd_inode = static_cast<std::uint64_t>(st.st_ino);
        identified = true;
    }
};
struct ArenaOwner {
    void* tx = nullptr;
    void* rx = nullptr;
    ArenaFd tx_fd, rx_fd;
    bool initializing = false;
    ~ArenaOwner() {
        if (initializing && hipStreamSynchronize(nullptr) != hipSuccess) {
            std::fputs("gpu-direct: arena initialization retirement failed, storage quarantined\n", stderr);
            return;
        }
        if (tx) (void)hipFree(tx);
        if (rx) (void)hipFree(rx);
    }
};

// Opens one gpu_direct stream (non-blocking open, bounded EAGAIN retry), checks its endpoint identity (QUERY: the
// peer must be the host of the stream's cable in sysfs) and exports its arenas.
struct OpenedLink {
    GpuDirectLink link;
    sgu_query query{};
    std::string driver;
};
struct PreflightState {
    static constexpr std::int64_t kUnchecked = std::numeric_limits<std::int64_t>::min();
    std::atomic<bool> cached{false};
    std::atomic<std::int64_t> last_check_ns{kUnchecked};
};

OpenedLink open_link(const Usb4LayoutStream& stream, const Usb4AutoOptions& options, const GpuDirectSetup& setup, std::uint64_t generation) {
    const std::string cfg = stream.configfs;
    // ConfigFS gpu_direct is verified during setup (including EAGAIN open retries) and re-verified on unexpected
    // ioctl errors or session recovery. Once setup completes, the real-time hot path skips opening/reading
    // /sys/kernel/config/.../gpu_direct unless STRIX_DIST_GPU_PREFLIGHT_MS > 0 opts into periodic re-checks.
    const std::uint64_t recheck_ms = envcfg::number<std::uint64_t>("STRIX_DIST_GPU_PREFLIGHT_MS", 0U, 0U, 60000U);
    auto preflight_state = std::make_shared<PreflightState>();
    const auto preflight = [cfg, preflight_state, recheck_ms] {
        if (preflight_state->cached.load(std::memory_order_acquire)) {
            if (recheck_ms == 0U) return;
            const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now().time_since_epoch())
                                    .count();
            const auto last_ns = preflight_state->last_check_ns.load(std::memory_order_relaxed);
            if (last_ns != PreflightState::kUnchecked &&
                now_ns - last_ns < static_cast<std::int64_t>(recheck_ms) * 1000000LL)
                return;
            if (usb4::read_text(cfg + "/gpu_direct") != "1") {
                preflight_state->last_check_ns.store(PreflightState::kUnchecked, std::memory_order_relaxed);
                preflight_state->cached.store(false, std::memory_order_release);
                throw std::runtime_error("gpu-direct: " + cfg + " is no longer in gpu_direct mode");
            }
            preflight_state->last_check_ns.store(now_ns, std::memory_order_relaxed);
            return;
        }
        const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count();
        const auto last_ns = preflight_state->last_check_ns.load(std::memory_order_relaxed);
        if (last_ns != PreflightState::kUnchecked && now_ns - last_ns < 100000000LL) return;
        if (usb4::read_text(cfg + "/gpu_direct") != "1")
            throw std::runtime_error("gpu-direct: " + cfg + " is no longer in gpu_direct mode");
        preflight_state->last_check_ns.store(now_ns, std::memory_order_relaxed);
    };
    // The open is non-blocking: a stream whose peer end is not ready yet answers EAGAIN at once (0019), so
    // retry for a bounded time; any other error fails.
    std::optional<transport::GpuQueueIo> opened;
    const auto open_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (!opened) {
        try {
            opened = transport::open_linux_gpu_queue(stream.device, preflight);
        } catch (const std::system_error& e) {
            if (e.code().value() != EAGAIN && e.code().value() != EINTR) throw;
            if (std::chrono::steady_clock::now() > open_deadline) fail(stream.device + ": open kept answering EAGAIN for 60 s");
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }
    OpenedLink out;
    out.driver = usb4_driver_state(cfg, usb4::read_text);
    std::fprintf(stderr, "gpu-direct %s %s\n", stream.key.c_str(), out.driver.c_str());
    auto io = std::move(*opened);
    auto& q = out.query;
    q.fence.abi_major = SGU_ABI_MAJOR;
    q.fence.abi_minor = SGU_ABI_MINOR;
    const auto r = io.ioctl_call(SGU_IOC_QUERY, &q);
    if (r.result != 0) fail(stream.device + ": QUERY failed (errno " + std::to_string(r.error) + "): not a gpu_direct stream of this driver?");
    if (q.fence.abi_major != SGU_ABI_MAJOR || q.fence.abi_minor != SGU_ABI_MINOR ||
        q.fence.abi_cookie != SGU_ABI_COOKIE || q.frame_bytes != SGU_FRAME_BYTES ||
        q.ring_frames < 32U || q.ring_frames > SGU_MAX_FRAMES)
        fail(stream.device + ": unsupported QUERY ABI or ring geometry");
    if (q.state != SGU_STATE_OPEN)
        fail(stream.device + ": the stream's GPU session is in state " + std::to_string(q.state) +
             " (not open): a previous session did not end cleanly; restart both ranks, or ask for a controller reset if it persists");
    // The peer of this stream must be the host of its cable.
    const auto peer_id = parse_uuid(usb4::read_text(options.sysfs + "/" + stream.xdomain + "/unique_id"));
    if (!same_uuid(q.fence.peer_uuid, peer_id)) fail(stream.device + ": the stream's peer is not the host of cable " + stream.xdomain);
    // Setup verified gpu_direct mode and opened/queried the stream: cache preflight on the real-time hot path.
    // Unexpected ioctl errors (excluding EAGAIN/EINTR) and session recovery clear the cache so verify() re-reads ConfigFS.
    preflight_state->cached.store(true, std::memory_order_release);
    if (io.ioctl_owned) {
        auto base_owned = std::move(io.ioctl_owned);
        io.ioctl_owned = [base_owned = std::move(base_owned), preflight_state](unsigned long command, void* argument) {
            const auto res = base_owned(command, argument);
            if (res.result < 0 && res.error != EAGAIN && res.error != EINTR) {
                preflight_state->last_check_ns.store(PreflightState::kUnchecked, std::memory_order_relaxed);
                preflight_state->cached.store(false, std::memory_order_release);
            }
            return res;
        };
    }
    if (io.ioctl_call) {
        auto base_call = std::move(io.ioctl_call);
        io.ioctl_call = [base_call = std::move(base_call), preflight_state](unsigned long command, void* argument) {
            if (command == SGU_IOC_RECOVER) {
                preflight_state->last_check_ns.store(PreflightState::kUnchecked, std::memory_order_relaxed);
                preflight_state->cached.store(false, std::memory_order_release);
            }
            const auto res = base_call(command, argument);
            if (res.result < 0 && res.error != EAGAIN && res.error != EINTR) {
                preflight_state->last_check_ns.store(PreflightState::kUnchecked, std::memory_order_relaxed);
                preflight_state->cached.store(false, std::memory_order_release);
            } else if (command == SGU_IOC_ARM && res.result == 0 && res.error == 0) {
                preflight_state->cached.store(true, std::memory_order_release);
            }
            return res;
        };
    }
    auto& link = out.link;
    link.name = stream.device;
    link.io = std::move(io);
    std::memcpy(link.expected.local.data(), q.fence.local_uuid, 16);
    std::memcpy(link.expected.peer.data(), q.fence.peer_uuid, 16);
    link.expected.ring_frames = q.ring_frames;
    link.expected.depth = setup.depth;
    link.expected.terminal = transport::GpuQueueTerminal::kernel_header;
    // gpu-lean is an engine transport policy gate, not a driver feature; QUERY/QUEUE capability checks still apply.
    // With exclusive descriptor ownership, FD and pool identity are checked at session transitions, on the next hot
    // operation after 100 ms and before unexpected ioctl errors (except EAGAIN/EINTR); no EVENT is asked while nothing is
    // in flight. Operation identity, fences and every reply field are checked on every call either way.
    // STRIX_DIST_GPU_QUEUE_LEAN=0: every PREPARE/SUBMIT/EVENT/RETIRE re-checks the descriptor around the ioctl.
    static const bool lean = envcfg::flag("STRIX_DIST_GPU_QUEUE_LEAN", true);
    link.expected.lean = lean && transport_has(options.transport_capabilities, gpu_queue_lean);
    link.arena = export_gpu_direct_arena(std::size_t{q.ring_frames} * SGU_FRAME_BYTES, generation, setup.replay_coherent);
    return out;
}
std::string hex16(const std::uint8_t* b) {
    static const char* d = "0123456789abcdef";
    std::string out;
    for (int i = 0; i < 16; ++i) { out += d[b[i] >> 4U]; out += d[b[i] & 15U]; }
    return out;
}
std::atomic<std::uint64_t> last_epoch{0};
std::uint64_t wall_clock_ns() {
    const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    if (now <= 0) fail("invalid session clock");
    return std::max(last_epoch.load(), static_cast<std::uint64_t>(now));
}
std::uint64_t random64() {
    std::random_device random;
    return ((static_cast<std::uint64_t>(random()) << 32U) ^ random()) | 1U;
}


std::string word(std::istream& in) {
    std::string value;
    if (!(in >> value)) fail("incomplete peer record");
    return value;
}
void end_record(std::istream& in) {
    std::string extra;
    if (in >> extra) fail("unexpected field in peer record");
}
std::uint64_t number(std::istream& in, std::uint64_t maximum = UINT64_MAX) {
    const auto text = word(in);
    std::uint64_t value = 0;
    const auto* end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value > maximum) fail("invalid number in peer record");
    return value;
}
void agree(Transport& control, const std::string& record) {
    if (swap_text(control, record) != record) fail("peer disagreed on " + record);
}
void warn_completion_mismatch(Transport& control, std::uint32_t rank, std::uint32_t peer_rank,
                              const std::vector<std::string>& driver_states, bool order_independent) {
    std::vector<std::string> modes;
    modes.reserve(driver_states.size());
    for (const auto& state : driver_states) modes.push_back(usb4_completion_mode(state));
    if (order_independent) std::sort(modes.begin(), modes.end());
    std::string mine;
    for (std::size_t i = 0; i < modes.size(); ++i) {
        if (i) mine += ",";
        mine += modes[i];
    }
    const auto theirs = swap_text(control, "completion " + mine);
    const std::string peer = theirs.starts_with("completion ") ? theirs.substr(11) : theirs;
    if (peer != mine) {
        std::fprintf(stderr,
                     "gpu-direct WARNING: completion mode mismatch across ranks (rank %u: %s, rank %u: %s); "
                     "set matching gpu_poll before trusting A/B latency or throughput results\n",
                     rank, mine.c_str(), peer_rank, peer.c_str());
    }
}

struct Session {
    std::uint64_t epoch = 0, pool = 0, nonce = 0;
    std::string text() const { return std::to_string(epoch) + " " + std::to_string(pool) + " " + std::to_string(nonce); }
};
struct DirectPolicy {
    bool spread = envcfg::flag("STRIX_DIST_GPU_SPREAD_CABLES", false, EnvFlagMatch::exact);
    bool cable_shares = envcfg::flag("STRIX_DIST_GPU_CABLE_SHARES", false, EnvFlagMatch::exact);
    bool weighted;

    // Mixed layouts weight each ring by default. All-Direct keeps equal
    // parts unless weighting or active cable shares are explicitly requested.
    explicit DirectPolicy(bool mixed) : weighted(envcfg::flag("STRIX_DIST_GPU_WEIGHTED", mixed || cable_shares)) {
        if (!weighted) cable_shares = false;
    }
    std::string text() const {
        return "schedule 1 spread " + std::to_string(spread) + " weighted " + std::to_string(weighted) +
               " cable_shares " + std::to_string(cable_shares);
    }
    GpuDirectOptions options(const Session& session, const GpuDirectSetup& setup) const {
        return {.epoch = session.epoch, .pool_identity = session.pool, .timeout = setup.timeout,
                .weighted = weighted, .cable_shares = cable_shares};
    }
};

std::uint32_t rate_mbps(double gbps) {
    return gbps > 0 && gbps <= UINT32_MAX / 1000U ? static_cast<std::uint32_t>(std::lround(gbps * 1000.0)) : 0U;
}

// Compare the entire vector only after both ends name the same physical
// rings in the same order. No partial agreement on individual measurements.
void agree_weights(Transport& control, std::vector<std::uint32_t>& weights) {
    std::string record = "weights";
    for (auto weight : weights) record += " " + std::to_string(weight);
    // Unknown rates only affect a cut that actually uses those rings.
    if (swap_text(control, record) != record) std::fill(weights.begin(), weights.end(), 0U);
}

void validate_setup(const Usb4AutoOptions& usb, const GpuDirectSetup& setup) {
    const bool bad_rank = (usb.peer == unspecified_peer && usb.rank > 1U) ||
                          usb.rank == unspecified_peer || usb.peer_rank() == usb.rank;
    if (bad_rank || setup.depth < 2 || setup.depth > SGU_MAX_QUEUE_DEPTH || !setup.max_streams ||
        setup.max_streams > gpu_direct_max_links || setup.timeout.count() <= 0)
        fail("invalid rank, depth, stream limit or timeout");
}
Session agree_session(Transport& control, std::uint32_t rank, const GpuDirectSetup& setup, std::uint64_t clock,
                      std::uint64_t peer_clock, const std::string& inventory, const DirectPolicy& policy) {
    // All lengths and names come from our bounded inventory. Compare the
    // complete peer manifest before opening a single DMA-BUF.
    const std::string manifest = " ABI " + std::to_string(SGU_ABI_COOKIE) + " " + std::to_string(SGU_ABI_MAJOR) +
        "." + std::to_string(SGU_ABI_MINOR) + " depth " + std::to_string(setup.depth) +
        " max " + std::to_string(setup.max_streams) + " route " + std::to_string(configured_device_route_identity()) +
        " " + policy.text() + " " + inventory;
    const auto floor = std::max(clock, peer_clock);
    if (!peer_clock || floor >= UINT64_MAX - 1U) fail("invalid peer clock or epoch exhausted");
    Session mine;
    if (!rank) {
        auto prior = last_epoch.load();
        do {
            if (prior >= UINT64_MAX - 1U) fail("session epoch exhausted");
            mine.epoch = std::max(floor, prior) + 1U;
        } while (!last_epoch.compare_exchange_weak(prior, mine.epoch));
        mine.pool = random64();
        mine.nonce = random64();
    }
    const auto peer = swap_text(control, "SGPD2 " + mine.text() + manifest);
    std::istringstream input(peer);
    if (word(input) != "SGPD2") fail("wrong peer plan version");
    const Session other{number(input), number(input), number(input)};
    if (peer != "SGPD2 " + other.text() + manifest) fail("peer manifest differs");
    if (rank == 0) {
        if (other.epoch || other.pool || other.nonce) fail("both ranks proposed a session");
    } else {
        if (other.epoch <= floor || other.epoch == UINT64_MAX || !other.pool || !other.nonce) fail("invalid session from rank 0");
        mine = other;
        auto prior = last_epoch.load();
        while (prior < mine.epoch && !last_epoch.compare_exchange_weak(prior, mine.epoch)) {}
    }
    agree(control, "session " + mine.text() + manifest);
    return mine;
}

// Validate the physical binding on both setup paths, including a full
// peer-index permutation, before the first payload or latency probe.
struct Binding {
    std::vector<std::size_t> order;
    std::vector<std::string> peer_keys;
    std::vector<std::uint32_t> rates_mbps;
};
Binding bind_rings(GpuDirectLinks& exchange, std::uint32_t rank, Transport& control, const std::vector<GpuDirectRing>& rings,
                   std::uint64_t nonce, bool mapped, GpuDirectBootstrapOptions options = {}) {
    const auto count = rings.size();
    const bool legacy_pair = options.peer_rank == unspecified_peer;
    if (!count || count > gpu_direct_max_links || count != exchange.link_count() ||
        (legacy_pair && rank > 1U) || rank == unspecified_peer || !nonce)
        fail("invalid HELLO session");
    const std::uint32_t peer_rank = legacy_pair ? 1U - rank : options.peer_rank;
    if (peer_rank == rank) fail("invalid HELLO session");
    const bool is_lower = rank < peer_rank;
    if (!options.rates_mbps.empty() && options.rates_mbps.size() != count) fail("one rate required per ring");
    const auto route = std::to_string(configured_device_route_identity());
    agree(control, "HELLO " + std::to_string(nonce) + " " + std::to_string(count) + " route " + route +
                   " spread " + std::to_string(options.spread_cables) + " rates " + std::to_string(options.rates_mbps.size()));
    std::vector<std::string> hello;
    for (std::size_t j = 0; j < count; ++j) {
        const auto& r = rings[j];
        std::ostringstream h;
        h << "SGPD-HELLO " << rank << ' ' << j << ' ' << nonce << ' ' << r.local_id << ' ' << r.peer_id << ' ' << r.stream << ' ' << r.key_token();
        hello.push_back(h.str());
    }
    const auto got = exchange.hello(hello, std::chrono::milliseconds(15000));
    if (got.size() != count) fail("incomplete set of HELLOs");
    Binding result;
    result.order.assign(count, count);
    result.peer_keys.resize(count);
    // Both peers describe the same map, lower-rank position -> higher-rank
    // position. Only the higher rank needs that permutation for its local reorder.
    std::array<bool, gpu_direct_max_links> seen{};
    std::vector<std::size_t> higher_position(count);
    for (std::size_t j = 0; j < count; ++j) {
        const auto& r = rings[j];
        std::istringstream h(got[j]);
        if (word(h) != "SGPD-HELLO" || number(h, unspecified_peer - 1U) != peer_rank) fail(r.name + ": invalid HELLO rank");
        const auto index = static_cast<std::size_t>(number(h, count - 1U));
        if (number(h) != nonce) fail(r.name + ": the HELLO is not from this session");
        if (word(h) != r.peer_id || word(h) != r.local_id) fail(r.name + ": the HELLO's endpoints do not match this stream's QUERY identity");
        const auto stream = word(h), key = word(h);
        end_record(h);
        if (mapped && (index != j || stream != r.stream)) fail(r.name + ": unexpected mapped ring in HELLO");
        if (seen[index]) fail("duplicated peer ring in HELLO");
        seen[index] = true;
        const auto lower_position = is_lower ? j : index;
        higher_position[lower_position] = is_lower ? index : j;
        result.order[lower_position] = j;
        result.peer_keys[j] = key + (stream != r.stream ? " (named " + stream + " there)" : "");
    }
    std::ostringstream mapping;
    mapping << "binding " << nonce;
    for (auto position : higher_position) mapping << ' ' << position;
    agree(control, mapping.str());
    exchange.reorder(result.order);
    if (!options.rates_mbps.empty()) {
        for (auto j : result.order) result.rates_mbps.push_back(options.rates_mbps[j]);
        agree_weights(control, result.rates_mbps);
        exchange.set_weights(result.rates_mbps);
    }
    // Compare canonical cable groups only after putting both ranks into the
    // same physical order. This also covers min_part, slot and prepost policy.
    agree(control, "parameters " + exchange.parameters() + " route " + route);
    return result;
}
} // namespace

GpuDirectArena export_gpu_direct_arena(std::size_t window_bytes, std::uint64_t generation, bool replay_coherent) {
    if (!window_bytes || window_bytes % SGU_FRAME_BYTES || window_bytes > SGU_MAX_IMPORTED_BYTES / 2U ||
        !generation || generation == UINT64_MAX)
        fail("bad arena extent or generation");
    auto owner = std::make_shared<ArenaOwner>();
    // A native graph can keep both exported arenas cached across dispatches.
    // The ordinary release/acquire on a *different* coherent sequence word
    // does not invalidate RX lines or write back TX lines for external DMA.
    const auto allocate = [&](void** data) {
        return replay_coherent ? hipExtMallocWithFlags(data, window_bytes, hipDeviceMallocUncached)
                               : hipMalloc(data, window_bytes);
    };
    check(allocate(&owner->tx), "TX arena");
    check(allocate(&owner->rx), "RX arena");
    owner->initializing = true;
    check(hipMemset(owner->tx, 0, window_bytes), "TX arena");
    check(hipMemset(owner->rx, 0, window_bytes), "RX arena");
    check(hipStreamSynchronize(nullptr), "arena initialization");
    owner->initializing = false;
    owner->tx_fd.bind(owner->tx, window_bytes, generation);
    owner->rx_fd.bind(owner->rx, window_bytes, generation + 1U);
    GpuDirectArena arena;
    arena.replay_coherent = replay_coherent;
    arena.tx = owner->tx;
    arena.rx = owner->rx;
    arena.pool.tx = owner->tx_fd.description;
    arena.pool.rx = owner->rx_fd.description;
    arena.pool.lifetime = owner;
    arena.pool.require_current = [owner] { owner->tx_fd.require_current(); owner->rx_fd.require_current(); };
    // These are the exporter's only GPU writes. The exchange adds its
    // own proof covering all later users before importing the pool.
    arena.pool.gpu_quiescent = [owner] { return !owner->initializing; };
    return arena;
}

std::unique_ptr<DeviceExchange> usb4_gpu_direct(const Usb4AutoOptions& options, const Usb4Topology& topology, Transport& control,
                                                GpuDirectSetup setup, std::string* receipt) {
    validate_setup(options, setup);
    const DirectPolicy policy(true);
    // 1. This rank's gpu_direct streams (attached now), and its cable map: rank-0 index of each host stream ->
    //    this rank's XDomain of that stream.
    std::vector<Usb4LayoutStream> gpu;
    for (auto& st : usb4_layout_streams(options))
        if (st.gpu_direct && st.attached) gpu.push_back(st);
    std::ostringstream mine;
    for (const auto& s : topology.streams) mine << "host " << s.rank0_index << ' ' << s.xdomain << '\n';
    for (const auto& s : gpu) mine << "gpu " << s.xdomain << ' ' << s.stream << '\n';
    const auto clock = wall_clock_ns();
    mine << "clock " << clock << '\n';
    const auto theirs = swap_text(control, mine.str());
    // 2. Cable map local XDomain -> peer XDomain, through the host streams both ranks paired.
    std::map<std::uint32_t, std::string> peer_host;
    std::uint64_t peer_clock = 0;
    std::vector<std::pair<std::string, std::string>> peer_gpu;
    for (const auto& line : split_lines(theirs)) {
        std::istringstream in(line);
        const auto kind = word(in);
        if (kind == "clock" && !peer_clock) peer_clock = number(in);
        else if (kind == "host") {
            const auto idx = static_cast<std::uint32_t>(number(in, UINT32_MAX));
            if (!peer_host.emplace(idx, word(in)).second) fail("duplicate peer host stream");
        } else if (kind == "gpu") {
            const auto xdomain = word(in);
            peer_gpu.emplace_back(xdomain, word(in));
        } else fail("unexpected peer inventory record");
        end_record(in);
    }
    std::map<std::string, std::string> cable, inverse;
    for (const auto& stream : topology.streams) {
        const auto it = peer_host.find(stream.rank0_index);
        if (it == peer_host.end() || cable.emplace(stream.xdomain, it->second).first->second != it->second ||
            inverse.emplace(it->second, stream.xdomain).first->second != stream.xdomain)
            fail("inconsistent peer cable map");
    }
    if (peer_host.size() != topology.streams.size()) fail("peer host stream count differs");
    // 3. Pairs: my (X, dataN) with the peer's (cable[X], dataN); ordered by rank 0's (XDomain, stream name).
    struct Pair { Usb4LayoutStream local; std::string peer_xdomain; std::string order; };
    std::vector<Pair> pairs;
    std::vector<std::string> unpaired;
    for (const auto& s : gpu) {
        const auto it = cable.find(s.xdomain);
        const bool peer_has = it != cable.end() &&
            std::find(peer_gpu.begin(), peer_gpu.end(), std::make_pair(it->second, s.stream)) != peer_gpu.end();
        if (!peer_has) { unpaired.push_back(s.key + " " + s.device + (it == cable.end() ? " (no host stream on its cable to pair through)" : " (the peer's end is not in gpu_direct mode)")); continue; }
        pairs.push_back({s, it->second, (options.link_rank() == 0U ? s.xdomain : it->second) + "/" + s.stream});
    }
    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) { return a.order < b.order; });
    if (policy.spread) {
        std::vector<std::string> domains;
        for (const auto& p : pairs) domains.push_back(p.order.substr(0, p.order.find('/')));
        std::vector<Pair> spread;
        for (auto i : rules::spread_cables(domains, true)) spread.push_back(std::move(pairs[i]));
        pairs = std::move(spread);
    }
    if (pairs.size() > setup.max_streams) pairs.resize(setup.max_streams);
    std::string inventory = "paired " + std::to_string(pairs.size());
    for (const auto& p : pairs) inventory += " " + p.order;
    const auto session = agree_session(control, options.link_rank(), setup, clock, peer_clock, inventory, policy);
    if (pairs.empty()) {
        std::string why = "no USB4 stream is in gpu_direct mode on both ranks";
        for (const auto& u : unpaired) why += "; unpaired: " + u;
        fail(why + ". Streams enter gpu_direct mode through their configfs attribute (root), which this code never writes.");
    }
    // Host pairing already supplied rates for these XDomains.
    std::vector<std::uint32_t> weights;
    for (const auto& p : pairs) {
        double gbps = 0.0;
        for (const auto& stream : topology.streams)
            if (stream.xdomain == p.local.xdomain) gbps = std::max(gbps, stream.link_gbps);
        weights.push_back(rate_mbps(gbps));
    }
    agree_weights(control, weights);
    // 5. Open, check the endpoint identity, export arenas, then import and arm (inside gpu_direct_exchange).
    std::vector<GpuDirectLink> links;
    std::ostringstream text;
    if (setup.replay_coherent) text << "uncached arenas, ";
    text << "gpu-direct: " << pairs.size() << " stream(s), epoch " << std::hex << session.epoch << std::dec << ", " << policy.text();
    std::vector<GpuDirectRing> rings;
    std::vector<std::string> driver_states;
    std::map<std::string, std::uint32_t> groups;
    std::uint64_t generation = 1;
    for (std::size_t j = 0; j < pairs.size(); ++j) {
        const auto& p = pairs[j];
        auto opened = open_link(p.local, options, setup, generation);
        auto& q = opened.query;
        auto link = std::move(opened.link);
        link.weight = weights[j];
        link.cable = groups.emplace(p.local.xdomain, static_cast<std::uint32_t>(j + 1U)).first->second;
        rings.push_back({p.local.key + " " + p.local.device, p.local.stream, hex16(q.fence.local_uuid), hex16(q.fence.peer_uuid)});
        driver_states.push_back(opened.driver);
        generation += 2U;
        text << "; " << p.local.key << ' ' << p.local.device << " <-> peer " << p.peer_xdomain << '/' << p.local.stream << " (" << q.ring_frames
             << " frames, cable rate " << link.weight << " Mb/s, " << opened.driver << ")";
        links.push_back(std::move(link));
    }
    warn_completion_mismatch(control, options.rank, options.peer_rank(), driver_states, false);
    for (const auto& u : unpaired) text << "; not used: " << u;
    auto exchange = gpu_direct_exchange(std::move(links), policy.options(session, setup));
    agree(control, "armed " + session.text() + " " + exchange->parameters());
    (void)bind_rings(*exchange, options.rank, control, rings, session.nonce, true, {false, {}, options.peer});
    agree(control, "ready " + session.text());
    exchange->warmup();
    agree(control, "warmup " + session.text());
    if (receipt) *receipt = text.str() + "; " + exchange->name() + "; " + exchange->parameters();
    return exchange;
}

std::string gpu_direct_bootstrap(GpuDirectLinks& exchange, std::uint32_t rank, Transport& control, const std::vector<GpuDirectRing>& rings,
                                 std::uint64_t nonce, GpuDirectBootstrapOptions options) {
    const auto binding = bind_rings(exchange, rank, control, rings, nonce, false, options);
    const auto& order = binding.order;
    const auto& peer_key = binding.peer_keys;
    // 5. Latency ranking: 64-byte round trips on every ring; rank 0 orders the rings by p50 and both apply it.
    const auto rtt = exchange.round_trip_us(16, 64);
    if (rtt.size() != rings.size()) fail("invalid set of latency measurements");
    std::vector<std::size_t> by_latency(rtt.size());
    for (std::size_t j = 0; j < by_latency.size(); ++j) by_latency[j] = j;
    std::stable_sort(by_latency.begin(), by_latency.end(), [&](auto x, auto y) { return rtt[x] < rtt[y]; });
    if (options.spread_cables) {
        std::vector<std::string> domains;
        for (auto j : by_latency) {
            const auto key = rings[order[j]].key_token();
            const auto service = key.substr(0, key.find('/'));
            domains.push_back(service.substr(0, service.rfind('.')));
        }
        const auto prior = by_latency;
        std::size_t k = 0;
        for (auto j : rules::spread_cables(domains, true)) by_latency[k++] = prior[j];
    }
    std::ostringstream ranking;
    for (auto j : by_latency) ranking << j << ' ';
    const auto peer_ranking = swap_text(control, ranking.str());
    const std::uint32_t peer_rank = options.peer_rank == unspecified_peer ? 1U - rank : options.peer_rank;
    std::istringstream rk(rank < peer_rank ? ranking.str() : peer_ranking);
    std::vector<std::size_t> final_order;
    std::string chosen = "order";
    for (std::size_t k = 0; k < rings.size(); ++k) {
        const auto j = static_cast<std::size_t>(number(rk, rings.size() - 1U));
        if (std::find(final_order.begin(), final_order.end(), j) != final_order.end()) fail("duplicate ring in agreed order");
        final_order.push_back(j);
        chosen += " " + std::to_string(j);
    }
    end_record(rk);
    agree(control, chosen);
    std::ostringstream text;
    std::vector<std::string> ordered_names;
    for (std::size_t j = 0; j < rings.size(); ++j) ordered_names.push_back(rings[order[j]].name + " <-> peer " + peer_key[order[j]]);
    for (auto j : final_order) {
        if (j >= ordered_names.size()) fail("bad ring order from rank 0");
        char us[32];
        std::snprintf(us, sizeof us, "%.1f", rtt[j]);
        text << "; " << ordered_names[j] << " (64 B round trip p50 " << us << " us here";
        if (!binding.rates_mbps.empty()) {
            if (binding.rates_mbps[j]) text << ", cable rate " << binding.rates_mbps[j] << " Mb/s";
            else text << ", cable rate unknown";
        }
        text << ')';
    }
    exchange.reorder(final_order);
    agree(control, "ready " + std::to_string(nonce) + " " + exchange.parameters());
    return text.str();
}

std::unique_ptr<DeviceExchange> usb4_gpu_direct_all(const Usb4AutoOptions& options, Transport& control, GpuDirectSetup setup, std::string* receipt) {
    validate_setup(options, setup);
    const DirectPolicy policy(false);
    // 1. Inventory: this rank's gpu_direct streams, in a fixed local order; the clock for a fresh epoch.
    std::vector<Usb4LayoutStream> gpu;
    for (auto& st : usb4_layout_streams(options))
        if (st.gpu_direct && st.attached) gpu.push_back(st);
    std::sort(gpu.begin(), gpu.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
    // max_streams applies after the bootstrap (to the agreed latency order): the local key order differs between
    // the hosts, so cutting this list would keep different rings at the two ends.
    if (gpu.size() > gpu_direct_max_links) fail("too many GPU rings to bootstrap");
    const auto clock = wall_clock_ns();
    std::ostringstream mine;
    mine << gpu.size() << ' ' << clock;
    for (const auto& st : gpu) mine << ' ' << st.stream;
    std::istringstream in(swap_text(control, mine.str()));
    const auto peer_count = number(in, gpu_direct_max_links);
    const auto peer_clock = number(in);
    std::vector<std::string> peer_names, names;
    for (std::size_t j = 0; j < peer_count; ++j) peer_names.push_back(word(in));
    end_record(in);
    for (const auto& st : gpu) names.push_back(st.stream);
    std::sort(names.begin(), names.end());
    std::sort(peer_names.begin(), peer_names.end());
    if (gpu.empty() || names != peer_names) fail("the ranks have different or empty sets of gpu_direct streams");
    std::string inventory = "all " + std::to_string(names.size());
    for (const auto& name : names) inventory += " " + name;
    const auto session = agree_session(control, options.link_rank(), setup, clock, peer_clock, inventory, policy);
    // 3. Open, check, export, import and arm every stream; both ranks armed before any TX.
    std::vector<GpuDirectLink> links;
    std::vector<std::string> local_id, peer_id;
    std::map<std::string, std::uint32_t> groups;
    std::vector<std::uint32_t> rates;
    std::vector<std::string> driver_states;
    std::string settings;
    std::uint64_t generation = 1;
    for (const auto& st : gpu) {
        auto opened = open_link(st, options, setup, generation);
        generation += 2U;
        local_id.push_back(hex16(opened.query.fence.local_uuid));
        peer_id.push_back(hex16(opened.query.fence.peer_uuid));
        driver_states.push_back(opened.driver);
        settings += "; " + st.key + " " + opened.driver;
        const auto [group, first] = groups.emplace(st.xdomain, static_cast<std::uint32_t>(links.size() + 1U));
        opened.link.cable = group->second;
        if (policy.weighted) {
            // Sample each XDomain once. HELLO establishes the common
            // physical order before the rates become exchange weights.
            rates.push_back(first ? rate_mbps(usb4::link_gbps(options.sysfs, st.xdomain)) : rates[group->second - 1U]);
        }
        links.push_back(std::move(opened.link));
    }
    warn_completion_mismatch(control, options.rank, options.peer_rank(), driver_states, true);
    auto exchange = gpu_direct_exchange(std::move(links), policy.options(session, setup));
    agree(control, "armed " + session.text());
    std::vector<GpuDirectRing> rings;
    for (std::size_t j = 0; j < gpu.size(); ++j) rings.push_back({gpu[j].key + " " + gpu[j].device, gpu[j].stream, local_id[j], peer_id[j]});
    std::ostringstream text;
    text << "gpu-direct over every ring: " << gpu.size() << " stream(s), epoch " << std::hex << session.epoch << std::dec
         << ", " << policy.text() << (policy.spread ? ", rings by cable and latency" : ", rings by latency");
    text << gpu_direct_bootstrap(*exchange, options.rank, control, rings, session.nonce, {policy.spread, rates, options.peer});
    if (setup.max_streams < gpu.size()) {
        exchange->keep(setup.max_streams);
        text << "; using the first " << setup.max_streams << " ring(s)";
    }
    agree(control, "active " + exchange->parameters());
    exchange->warmup();
    agree(control, "warmup " + session.text());
    if (receipt) *receipt = text.str() + settings + "; " + exchange->name() + "; " + exchange->parameters();
    return exchange;
}

std::size_t usb4_gpu_direct_streams(const Usb4AutoOptions& options, Transport& control, std::string* why) {
    std::size_t mine = 0;
    for (const auto& st : usb4_layout_streams(options))
        if (st.gpu_direct && st.attached) ++mine;
    const auto theirs = swap_text(control, "gpu_direct streams " + std::to_string(mine));
    std::istringstream record(theirs);
    if (word(record) != "gpu_direct" || word(record) != "streams") fail("wrong peer stream inventory");
    const auto peer = static_cast<std::size_t>(number(record, UINT32_MAX));
    end_record(record);
    if ((!mine || !peer) && why)
        *why = "no USB4 stream in gpu_direct mode on " + std::string(!mine && !peer ? "either rank" : !mine ? "this rank" : "the peer");
    return std::min(mine, peer);
}

} // namespace strix::dist
