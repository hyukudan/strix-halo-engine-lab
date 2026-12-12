// Exercise the real setup and control records with a local layout, a
// synthetic peer, ordinary file descriptors and no USB4 or HIP device.
#include "dist/export_fd.hpp"
#include "dist/usb4_driver_state.hpp"
#include "strix/dist/communicator.hpp"
#include "strix/dist/gpu_direct.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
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
unsigned hello_count = 0;

struct Control final : Transport {
    std::string corrupt, response;
    std::string name() const override { return "script"; }
    void send(std::span<const std::byte>) override { throw std::logic_error("unexpected send"); }
    void receive(std::span<std::byte>) override { throw std::logic_error("unexpected receive"); }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        require(out.size() == in.size() && out.size() == 4096 + sizeof(Trailer), "control ABI changed");
        std::string record(reinterpret_cast<const char*>(out.data()));
        if (record.starts_with("SGPD2 ")) record = "SGPD2 0 0 0" + record.substr(record.find(" ABI "));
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

struct Links final : GpuDirectLinks {
    std::vector<GpuDirectLink> links;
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
    void keep(std::size_t n) override { links.resize(n); }
    std::vector<double> round_trip_us(std::size_t, std::size_t) override { return {1, 2, 3, 4}; }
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
    values.clear();
    require(observe().find("completion_inferred=unknown") != std::string::npos, "invented driver mode");
}

void descriptor() {
    const auto get = [](int) { return 0; };
    refuses([&] { strix::transport::protect_export_fd(1, get, [](int, int) { return -1; }); });
    refuses([&] { strix::transport::protect_export_fd(1, get, [](int, int) { return 0; }); });
    refuses([] { (void)export_gpu_direct_arena(4096, UINT64_MAX); });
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
    char name[] = "usb4-test-XXXXXX";
    require(::mkdtemp(name) != nullptr, "layout directory");
    const fs::path root(name);
    Usb4AutoOptions usb;
    usb.sysfs = root.string();
    Usb4Topology topology;
    for (const std::string cable : {"0-1", "1-1"}) {
        fs::create_directory(root / cable);
        std::ofstream(root / cable / "unique_id") << "02000000-0000-0000-0000-000000000000";
        Usb4StreamPair pair;
        pair.xdomain = cable;
        pair.rank0_index = static_cast<std::uint32_t>(topology.streams.size());
        pair.link_gbps = 40;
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
    (void)open(2);
    require(selected == std::vector<std::string>{"0-1.0/data0", "1-1.0/data0"}, "truncated before spreading");
    require(hello_count == 1 && receipt.find("completion_inferred=poll") != std::string::npos, "mixed layout skipped HELLO or driver receipt");
    (void)open(3);
    require(groups == std::vector<std::uint32_t>{1, 2, 1}, "ring-to-cable binding");
    auto all = usb4_gpu_direct_all(usb, peer, {4, 2}, &receipt);
    const auto& active = dynamic_cast<const Links&>(*all);
    require(active.link_count() == 2 && active.link_name(1) == "1-1.0/data0", "all-Direct RTT order stacked a cable");
    for (const auto* phase : {"host ", "SGPD2 ", "session ", "armed ", "HELLO ", "binding ", "parameters ", "ready "}) {
        peer.corrupt = phase;
        peer.response = "SGPD2 0 0 0 ABI wrong route paired 18446744073709551615";
        refuses([&] { (void)open(2); });
    }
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
    io.ioctl_call = [](unsigned long cmd, void* arg) {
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
    mock->links = std::move(links);
    return mock;
}
} // namespace strix::dist
int main() {
    driver_state();
    descriptor();
    setup();
}
