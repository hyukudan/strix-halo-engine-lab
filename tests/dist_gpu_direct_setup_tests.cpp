// Exercise the real setup and control records with a local layout, a
// synthetic peer, ordinary file descriptors and no USB4 or HIP device.
#include "dist/export_fd.hpp"
#include "dist/usb4_driver_state.hpp"
#include "strix/dist/communicator.hpp"
#include "strix/dist/gpu_direct.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <thread>
#include <unistd.h>

namespace {
using namespace strix::dist;
namespace fs = std::filesystem;
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class F> void refuses(F run) {
    try { run(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("missing setup refusal");
}

std::vector<Usb4LayoutStream> layout;
std::vector<std::string> selected;
std::vector<std::uint32_t> groups;
std::string bad_hello;
std::uint64_t last_epoch = 0;
unsigned hello_count = 0, warmup_count = 0;
strix::transport::GpuQueueSyscall owned_ioctl_reply{0, 0};

struct Control : Transport {
    std::string corrupt, response, flip;
    std::string name() const override { return "script"; }
    void send(std::span<const std::byte>) override { throw std::logic_error("unexpected send"); }
    void receive(std::span<std::byte>) override { throw std::logic_error("unexpected receive"); }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        require(out.size() == in.size() && out.size() == 4096 + sizeof(Trailer), "control ABI changed");
        std::string record(reinterpret_cast<const char*>(out.data()));
        if (record.starts_with("SGPD2 ")) {
            record = "SGPD2 0 0 0" + record.substr(record.find(" ABI "));
            if (!flip.empty()) {
                const auto where = record.find(flip);
                if (where == std::string::npos) throw std::logic_error("schedule field missing from manifest");
                auto& value = record.at(where + flip.size());
                value = value == '0' ? '1' : '0';
            }
        }
        if (record.starts_with("host ")) {
            // The opposite cable numbering must not affect the agreed prefix.
            std::replace(record.begin(), record.end(), '-', 'x');
            for (std::size_t k = 1; k < record.size(); ++k) if (record[k] == 'x') {
                record[k - 1] = record[k - 1] == '0' ? '1' : '0';
                record[k] = '-';
            }
        }
        if (!corrupt.empty() && record.starts_with(corrupt)) record = response;
        std::memcpy(in.data(), record.data(), record.size());
    }
};

struct Links : GpuDirectLinks {
    std::vector<GpuDirectLink> links;
    GpuDirectOptions options;
    std::size_t capacity() const noexcept override { return 1U << 18U; }
    void start(hipStream_t, const void*, std::size_t, const ExchangeIdentity&) override { throw std::logic_error("unexpected start"); }
    void finish(hipStream_t, void*) override { throw std::logic_error("unexpected finish"); }
    std::string name() const override { return "simulated"; }
    DeviceExchangeStats stats() const override { return {}; }
    std::string failure() const override { return {}; }
    std::size_t link_count() const noexcept override { return links.size(); }
    std::string link_name(std::size_t j) const override { return links.at(j).name; }
    std::string parameters() const override { return "wire 1 test geometry"; }
    void reorder(const std::vector<std::size_t>& order) override {
        auto prior = std::move(links);
        links.clear();
        for (auto k : order) links.push_back(std::move(prior.at(k)));
    }
    void set_weights(std::span<const std::uint32_t> weights) override {
        require(weights.size() == links.size(), "incomplete rate vector");
        for (std::size_t j = 0; j < weights.size(); ++j) links[j].weight = weights[j];
    }
    void keep(std::size_t n) override { links.resize(n); }
    void warmup() override { ++warmup_count; }
    std::vector<double> round_trip_us(std::size_t, std::size_t) override {
        std::vector<double> times(links.size());
        std::iota(times.begin(), times.end(), 1.0);
        return times;
    }
    std::vector<std::string> hello(const std::vector<std::string>& mine, std::chrono::milliseconds) override {
        ++hello_count;
        std::vector<std::string> reply;
        for (const auto& text : mine) {
            std::istringstream input(text);
            std::string magic, rank, index, nonce, local, peer, stream, key;
            input >> magic >> rank >> index >> nonce >> local >> peer >> stream >> key;
            if (bad_hello == "endpoint") peer = local;
            if (bad_hello == "nonce") nonce = "0";
            if (bad_hello == "duplicate") index = "0";
            if (bad_hello == "rank") rank = "1";
            reply.push_back(magic + (rank == "0" ? " 1 " : " 0 ") + index + " " + nonce + " " + peer + " " + local +
                            " " + stream + " " + key + (bad_hello == "trailing" ? " bad" : ""));
        }
        return reply;
    }
};

// Both ranks run the real bootstrap. Control records cross unchanged,
// while each HELLO travels on its physical wire, in both directions.
struct PeerControl final : Control {
    std::barrier<>* both{};
    PeerControl* peer{};
    std::vector<std::byte> record;
    std::string binding;
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        record.assign(out.begin(), out.end());
        const std::string text(reinterpret_cast<const char*>(record.data()));
        if (text.starts_with("binding ")) binding = text;
        both->arrive_and_wait();
        require(peer->record.size() == in.size(), "peer record size");
        std::copy(peer->record.begin(), peer->record.end(), in.begin());
        both->arrive_and_wait();
    }
};

struct CrossedLinks final : Links {
    std::barrier<>* both{};
    CrossedLinks* peer{};
    std::vector<std::size_t> remote;
    std::vector<std::string> sent;
    std::vector<std::string> hello(const std::vector<std::string>& mine, std::chrono::milliseconds) override {
        sent = mine;
        both->arrive_and_wait();
        std::vector<std::string> got;
        for (auto j : remote) got.push_back(peer->sent.at(j));
        return got;
    }
};

void crossed_rings(const std::vector<std::size_t>& crossed, bool mismatch, bool rate_mismatch = false,
                   std::array<unsigned, 2> ranks = {0U, 1U}, bool explicit_peer = false) {
    std::barrier both(2);
    std::array<PeerControl, 2> control;
    std::array<CrossedLinks, 2> links;
    std::array<std::string, 2> errors;
    const unsigned lower_side = ranks[0] < ranks[1] ? 0U : 1U;
    const unsigned higher_side = 1U - lower_side;
    links[higher_side].remote = crossed;
    links[lower_side].remote.resize(crossed.size());
    for (std::size_t j = 0; j < crossed.size(); ++j) links[lower_side].remote.at(crossed[j]) = j;
    // Each side still sees a permutation, but the mappings disagree.
    if (mismatch) std::swap(links[higher_side].remote[0], links[higher_side].remote[1]);
    const auto run = [&](unsigned side) {
        const unsigned rank = ranks[side];
        const unsigned peer_rank = ranks[1U - side];
        const bool is_higher = side == higher_side;
        auto& local = links[side];
        local.both = control[side].both = &both;
        local.peer = &links[1U - side];
        control[side].peer = &control[1U - side];
        std::vector<GpuDirectRing> rings;
        std::vector<std::uint32_t> rates;
        for (std::size_t j = 0; j < crossed.size(); ++j) {
            const auto physical = is_higher ? crossed[j] : j;
            const auto wire = std::to_string(physical);
            rates.push_back(physical % 2U ? 20000U : 40000U);
            local.links.emplace_back().name = wire;
            rings.push_back({wire, "data" + std::to_string(j), is_higher ? "B" : "A", is_higher ? "A" : "B"});
        }
        if (is_higher && rate_mismatch) rates.front() = 10000U;
        GpuDirectBootstrapOptions opts{false, rates};
        if (explicit_peer) opts.peer_rank = peer_rank;
        try { (void)gpu_direct_bootstrap(local, rank, control[side], rings, 42, opts); }
        catch (const std::exception& e) { errors[side] = e.what(); }
        both.arrive_and_drop();
    };
    std::thread peer(run, 1U);
    run(0U);
    peer.join();
    if (mismatch) {
        for (const auto& error : errors)
            require(error.find("peer disagreed on binding") != std::string::npos, "accepted inconsistent physical mappings");
        return;
    }
    std::string expected = "binding 42";
    for (auto j : links[lower_side].remote) expected += " " + std::to_string(j);
    for (unsigned side : {0U, 1U}) {
        require(errors[side].empty() && control[side].binding == expected, "crossed binding must be lower rank to higher rank");
        for (std::size_t j = 0; j < crossed.size(); ++j) {
            require(links[side].link_name(j) == std::to_string(j), "crossed physical wire reordered incorrectly");
            require(links[side].links[j].weight == (rate_mismatch ? 0U : (j % 2U ? 20000U : 40000U)),
                    "rates must be agreed in physical order or disabled on both ranks");
        }
    }
}

void driver_state() {
    const std::string mod = "/sys/module/thunderbolt_stream/parameters/";
    std::map<std::string, std::string> values{{"cfg/gpu_poll", "-1"}, {mod + "gpu_poll", "Y"}, {mod + "gpu_poll_budget", "256"},
        {mod + "gpu_stall_ms", "0"}, {"/sys/module/thunderbolt/parameters/clx", "N"}};
    const auto observe = [&] { return usb4_driver_state("cfg", [&](const std::string& path) { return values[path]; }); };
    const auto state = observe();
    for (const auto* item : {"config.gpu_poll=-1", "module.gpu_poll=Y", "completion_inferred=poll", "module.gpu_stall_ms=0",
                             "module.gpu_poll_budget=256", "thunderbolt.clx=N", "config.throttling=unknown", "config.latency_qos_us=unknown"})
        require(state.find(item) != std::string::npos, "missing driver attribute");
    require(state.find("completion=") == std::string::npos, "claimed session completion mode");
    values["cfg/gpu_poll"] = "0";
    values["/sys/module/thunderbolt/parameters/clx"] = "1";
    require(observe().find("completion_inferred=IRQ") != std::string::npos &&
            observe().find("WARNING: IRQ") != std::string::npos && observe().find("WARNING: CLx") != std::string::npos,
            "IRQ or CLx misconfiguration went unreported");
    require(usb4_completion_mode(state) == "poll", "completion mode poll parse");
    require(usb4_completion_mode(observe()) == "IRQ", "completion mode IRQ parse");
    values.clear();
    require(observe().find("completion_inferred=unknown") != std::string::npos, "invented driver mode");
    require(usb4_completion_mode(observe()) == "unknown", "completion mode unknown parse");
    require(usb4_completion_mode("no field here") == "unknown", "completion mode missing parse");
}

void descriptor() {
    const auto get = [](int) { return 0; };
    refuses([&] { strix::transport::protect_export_fd(1, get, [](int, int) { return -1; }); });
    refuses([&] { strix::transport::protect_export_fd(1, get, [](int, int) { return 0; }); });
    refuses([] { (void)export_gpu_direct_arena(4096, UINT64_MAX); });
    // An uncached replay arena keeps the same extent, generation and descriptor checks.
    refuses([] { (void)export_gpu_direct_arena(4096, UINT64_MAX, true); });
    refuses([] { (void)export_gpu_direct_arena(4095, 1, true); });
    {
        auto uncached = export_gpu_direct_arena(4096, 1, true);
        require(uncached.replay_coherent && !export_gpu_direct_arena(4096, 3).replay_coherent, "replay arena kind");
        require(uncached.pool.gpu_quiescent(), "replay arena initialization not retired");
        uncached.pool.require_current();
    }
    int replaced = -1;
    {
        auto arena = export_gpu_direct_arena(4096, 1);
        const auto tx = arena.pool.tx.fd;
        require((::fcntl(tx, F_GETFD) & FD_CLOEXEC) != 0, "CLOEXEC not set");
        arena.pool.require_current();
        require(::fcntl(tx, F_SETFD, 0) == 0, "clear CLOEXEC");
        refuses([&] { arena.pool.require_current(); });
        require(::fcntl(tx, F_SETFD, FD_CLOEXEC) == 0, "restore CLOEXEC");
        replaced = arena.pool.rx.fd;
        require(::dup2(tx, replaced) == replaced && ::fcntl(replaced, F_SETFD, FD_CLOEXEC) == 0, "replace descriptor");
        refuses([&] { arena.pool.require_current(); });
    }
    require(::close(replaced) == 0, "closed a foreign replacement descriptor");
}

void setup() {
    constexpr auto spread = "STRIX_DIST_GPU_SPREAD_CABLES";
    constexpr auto shares = "STRIX_DIST_GPU_CABLE_SHARES";
    constexpr auto weighted = "STRIX_DIST_GPU_WEIGHTED";
    for (auto key : {spread, shares, weighted}) ::unsetenv(key);
    char name[] = "usb4-test-XXXXXX";
    require(::mkdtemp(name) != nullptr, "layout directory");
    const fs::path root(name);
    Usb4AutoOptions usb;
    usb.sysfs = root.string();
    Usb4Topology topology;
    for (const std::string cable : {"0-1", "1-1"}) {
        fs::create_directory(root / cable);
        std::ofstream(root / cable / "unique_id") << "02000000-0000-0000-0000-000000000000";
        std::ofstream(root / cable / "rx_speed") << "20.0 Gb/s";
        std::ofstream(root / cable / "rx_lanes") << 2;
        std::ofstream(root / cable / "tx_speed") << "20.0 Gb/s";
        std::ofstream(root / cable / "tx_lanes") << (cable == "0-1" ? 2 : 1);
        Usb4StreamPair pair;
        pair.xdomain = cable;
        pair.rank0_index = static_cast<std::uint32_t>(topology.streams.size());
        pair.link_gbps = cable == "0-1" ? 40 : 20;
        topology.streams.push_back(pair);
        for (const std::string stream : {"data0", "data1"}) {
            const auto key = cable + ".0/" + stream;
            const auto cfg = root / key;
            fs::create_directories(cfg);
            std::ofstream(cfg / "gpu_direct") << '1';
            std::ofstream(cfg / "gpu_poll") << '1';
            layout.push_back({key, cable + ".0", stream, key, cfg.string(), cable, true, true});
        }
    }
    Control peer;
    std::string receipt;
    const auto open = [&](unsigned count) { return usb4_gpu_direct(usb, topology, peer, {4, count}, &receipt); };
    const auto all = [&](unsigned count) { return usb4_gpu_direct_all(usb, peer, {4, count}, &receipt); };
    const auto inspect = [](const auto& device) -> const Links& { return dynamic_cast<const Links&>(*device); };
    const auto incumbent = [&] {
        auto mixed = open(2);
        require(selected == std::vector<std::string>{"0-1.0/data0", "0-1.0/data1"}, "mixed prefix changed");
        require(inspect(mixed).options.weighted && !inspect(mixed).options.cable_shares, "mixed ring weighting changed");
        require(receipt.find("completion_inferred=poll") != std::string::npos, "mixed layout skipped driver receipt");
        auto direct = all(2);
        require(inspect(direct).link_count() == 2 && inspect(direct).link_name(1) == "0-1.0/data1", "latency prefix changed");
        require(!inspect(direct).options.weighted && !inspect(direct).options.cable_shares, "all-Direct default split changed");
    };
    incumbent();
    require(hello_count == 2 && warmup_count == 2, "layout skipped HELLO or warmup");
    for (auto field : {" spread ", " weighted ", " cable_shares "}) {
        peer.flip = field;
        refuses([&] { (void)open(1); });
        refuses([&] { (void)all(1); });
    }
    peer.flip.clear();
    ::setenv(spread, "1", 1);
    (void)open(2);
    require(selected == std::vector<std::string>{"0-1.0/data0", "1-1.0/data0"}, "truncated before spreading");
    {
        auto mixed = open(3);
        require(groups == std::vector<std::uint32_t>{1, 2, 1}, "ring-to-cable binding");
        require(inspect(mixed).links[1].weight == 20000 && !inspect(mixed).options.cable_shares, "spread changed ring weighting");
        auto direct = all(2);
        require(inspect(direct).link_name(1) == "1-1.0/data0" && !inspect(direct).options.weighted, "latency spread or split");
    }
    ::setenv(weighted, "1", 1);
    {
        auto direct = all(3);
        const auto& active = inspect(direct);
        require(active.options.weighted && !active.options.cable_shares && active.links[0].weight == 40000 &&
                active.links[1].weight == 20000 && active.links[2].weight == 40000, "asymmetric XDomain rates or RTT reorder");
        require(receipt.find("cable rate 40000 Mb/s") != std::string::npos && receipt.find("cable rate 20000 Mb/s") != std::string::npos,
                "missing all-Direct rate receipt");
    }
    ::unsetenv(weighted);
    ::setenv(shares, "1", 1);
    {
        auto mixed = open(3), direct = all(3);
        require(inspect(mixed).options.cable_shares && inspect(direct).options.cable_shares &&
                inspect(direct).options.weighted && inspect(direct).links[1].weight == 20000, "cable shares not enabled");
        require(receipt.find("spread 1 weighted 1 cable_shares 1") != std::string::npos, "missing scheduling policy");
    }
    ::setenv(spread, "0", 1);
    require(inspect(all(2)).link_name(1) == "0-1.0/data1", "shares implied spreading");
    fs::remove(root / "1-1" / "tx_speed");
    require(inspect(all(4)).links[2].weight == 0 && receipt.find("cable rate unknown") != std::string::npos,
            "missing speed invented a rate");
    ::setenv(weighted, "0", 1);
    require(!inspect(open(3)).options.cable_shares && !inspect(all(3)).options.weighted, "weighting off ignored");
    ::unsetenv(weighted);
    ::setenv(shares, "0", 1);
    incumbent();
    const auto warmups_before_faults = warmup_count;
    for (const auto* phase : {"host ", "SGPD2 ", "session ", "armed ", "HELLO ", "binding ", "parameters ", "ready "}) {
        peer.corrupt = phase;
        peer.response = "SGPD2 0 0 0 ABI wrong route paired 18446744073709551615";
        refuses([&] { (void)open(2); });
    }
    require(warmup_count == warmups_before_faults, "failed setup must not invoke warmup");
    peer.corrupt = "warmup ";
    peer.response = "warmup mismatch";
    refuses([&] { (void)open(2); });
    refuses([&] { (void)all(2); });
    require(warmup_count == warmups_before_faults + 2U, "post-warmup agreement must run after warmup() and refuse peer mismatch");
    peer.corrupt = "4 ";
    for (const auto* record : {"-1 1", "18446744073709551615 1", "4 0 x", "4 1 data0 data0 data1 data1 extra"}) {
        peer.response = record;
        refuses([&] { (void)usb4_gpu_direct_all(usb, peer, {}); });
    }
    peer.corrupt = "gpu_direct streams ";
    peer.response = "gpu_direct streams 1junk";
    refuses([&] { (void)usb4_gpu_direct_streams(usb, peer); });
    peer.corrupt.clear();
    for (const auto* fault : {"endpoint", "rank", "nonce", "duplicate", "trailing"}) {
        bad_hello = fault;
        refuses([&] { (void)open(2); });
    }
    bad_hello.clear();
    // Hot-path preflight caching (W2-10): verified once at setup, cached on the real-time hot path,
    // and invalidated immediately on unexpected ioctl errors (excluding EAGAIN/EINTR) or SGU_IOC_RECOVER.
    {
        ::unsetenv("STRIX_DIST_GPU_PREFLIGHT_MS");
        const auto cfg_file = root / "0-1.0/data0/gpu_direct";
        std::ofstream(cfg_file) << '1';
        owned_ioctl_reply = {0, 0};
        auto live = open(1);
        const auto& io = inspect(live).links.at(0).io;
        // Flip ConfigFS off after setup: hot-path ioctl_owned and require_current must NOT re-read ConfigFS.
        std::ofstream(cfg_file) << '0';
        require(io.ioctl_owned(SGU_IOC_SUBMIT, nullptr).result == 0, "cached hot-path ioctl_owned must succeed");
        io.require_current();
        // EAGAIN / EINTR are normal non-blocking answers and must keep the hot-path cache warm.
        owned_ioctl_reply = {-1, EAGAIN};
        require(io.ioctl_owned(SGU_IOC_EVENT, nullptr).error == EAGAIN, "EAGAIN preserved");
        io.require_current();
        owned_ioctl_reply = {-1, EINTR};
        require(io.ioctl_owned(SGU_IOC_EVENT, nullptr).error == EINTR, "EINTR preserved");
        io.require_current();
        // An unexpected ioctl error must invalidate the cache so the immediate verify() re-reads ConfigFS.
        owned_ioctl_reply = {-1, EIO};
        require(io.ioctl_owned(SGU_IOC_EVENT, nullptr).error == EIO, "EIO preserved");
        refuses([&] { io.require_current(); });
        // Restoring ConfigFS + SGU_IOC_RECOVER -> SGU_IOC_ARM re-verifies and re-caches.
        std::ofstream(cfg_file) << '1';
        owned_ioctl_reply = {0, 0};
        require(io.ioctl_call(SGU_IOC_RECOVER, nullptr).result == 0, "RECOVER succeeds when gpu_direct=1");
        require(io.ioctl_call(SGU_IOC_ARM, nullptr).result == 0, "ARM re-caches preflight");
        std::ofstream(cfg_file) << '0';
        require(io.ioctl_owned(SGU_IOC_SUBMIT, nullptr).result == 0, "re-cached after ARM");
        // SGU_IOC_RECOVER must always re-read ConfigFS and fail when gpu_direct=0.
        refuses([&] { (void)io.ioctl_call(SGU_IOC_RECOVER, nullptr); });
        // Explicit STRIX_DIST_GPU_PREFLIGHT_MS>0 opts back into periodic ConfigFS re-reads.
        std::ofstream(cfg_file) << '1';
        ::setenv("STRIX_DIST_GPU_PREFLIGHT_MS", "1", 1);
        auto periodic = open(1);
        const auto& pio = inspect(periodic).links.at(0).io;
        std::ofstream(cfg_file) << '0';
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        refuses([&] { (void)pio.ioctl_owned(SGU_IOC_SUBMIT, nullptr); });
        ::unsetenv("STRIX_DIST_GPU_PREFLIGHT_MS");
        std::ofstream(cfg_file) << '1';
    }
    fs::remove_all(root);
}
} // namespace

hipError_t hipMemGetHandleForAddressRange(int* fd, hipDeviceptr_t, std::size_t, unsigned, unsigned) {
    int ends[2]{};
    if (::pipe(ends)) return hipErrorOutOfMemory;
    *fd = ends[0];
    ::close(ends[1]);
    return hipSuccess;
}
namespace strix::transport {
GpuQueueIo open_linux_gpu_queue(const std::string&, std::function<void()> preflight) {
    preflight();
    GpuQueueIo io;
    io.require_current = preflight;
    io.ioctl_call = [preflight](unsigned long cmd, void* arg) {
        preflight();
        if (cmd == SGU_IOC_RECOVER || cmd == SGU_IOC_ARM) return GpuQueueSyscall{0, 0};
        require(cmd == SGU_IOC_QUERY, "unexpected ioctl");
        auto& q = *static_cast<sgu_query*>(arg);
        q.fence.abi_cookie = SGU_ABI_COOKIE;
        q.fence.local_uuid[0] = 1;
        q.fence.peer_uuid[0] = 2;
        q.frame_bytes = SGU_FRAME_BYTES;
        q.ring_frames = 256;
        q.state = SGU_STATE_OPEN;
        return GpuQueueSyscall{0, 0};
    };
    io.ioctl_owned = [preflight](unsigned long, void*) {
        preflight();
        return owned_ioctl_reply;
    };
    return io;
}
} // namespace strix::transport

namespace strix::dist {
std::vector<Usb4LayoutStream> usb4_layout_streams(const Usb4AutoOptions&) { return layout; }
std::unique_ptr<GpuDirectLinks> gpu_direct_exchange(std::vector<GpuDirectLink> links, GpuDirectOptions options) {
    require(options.epoch > last_epoch && options.pool_identity, "stale session");
    last_epoch = options.epoch;
    selected.clear();
    groups.clear();
    for (auto& link : links) {
        link.arena.pool.require_current();
        selected.push_back(link.name);
        groups.push_back(link.cable);
    }
    auto mock = std::make_unique<Links>();
    mock->options = options;
    mock->links = std::move(links);
    return mock;
}
} // namespace strix::dist
int main() {
    crossed_rings({2, 0, 3, 1}, false);
    crossed_rings({1, 2, 0}, false);
    crossed_rings({2, 0, 3, 1}, true);
    crossed_rings({2, 0, 3, 1}, false, true);
    // N-rank ring edges (e.g., 4x Strix ring edges 2<->3 and wrap-around 3<->0).
    crossed_rings({2, 0, 3, 1}, false, false, {2U, 3U}, true);
    crossed_rings({1, 2, 0}, false, false, {3U, 0U}, true);
    driver_state();
    descriptor();
    setup();
}
