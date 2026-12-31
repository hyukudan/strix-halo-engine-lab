#include "strix/models/magi2/magi2_ep2_session.hpp"

#include <charconv>
#include <fstream>
#include <future>
#include <iostream>

namespace {
using namespace std::chrono_literals;
using namespace strix::magi2;
using namespace strix::magi2::sharding;
using namespace strix::numeric::bf16_bits;
namespace dist = strix::dist;
namespace fs = std::filesystem;

// Match magi2_build_rank_pack: replicated fixed tensors, all experts cold.
constexpr uma::Plan plan{2, 0, fixed_bytes, 0};
constexpr auto gate = QualityGate::evaluate_bf16_partials_v1;
constexpr auto timeout = 15s;
constexpr auto usage =
    "CPU EP2 wire qualification only (synthetic branches, no inference).\n"
    "strix-magi2-ep2 --self-test [--steps N]\n"
    "strix-magi2-ep2 --rank 0|1 [--world-size 2] [--steps N] --rank-pack-dir DIR\n"
    "  (--listen-port PORT | --peer HOST:PORT)\n"
    "  Rank 0 also requires --prompt-features FILE (raw bytes) --out FILE (receipt).\n";

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Options {
    unsigned rank = 2;
    int steps = 1;
    std::uint16_t port = 0;
    bool test = false;
    std::string peer;
    fs::path dir, prompt, out;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view key = argv[i];
        if (key == "--self-test") { o.test = true; continue; }
        check(++i < argc, "missing option value");
        const std::string value = argv[i];
        check(!value.empty() && !value.starts_with("--"), "invalid option value");
        auto number = [&] {
            int n{};
            const auto end = value.data() + value.size();
            const auto [p, ec] = std::from_chars(value.data(), end, n);
            check(ec == std::errc{} && p == end && n >= 0, "invalid integer");
            return n;
        };
        if (key == "--rank") {
            check(o.rank == 2 && number() <= 1, "expected one rank 0 or 1");
            o.rank = static_cast<unsigned>(number());
        } else if (key == "--world-size") check(number() == 2, "world size must be 2");
        else if (key == "--steps") o.steps = number();
        else if (key == "--peer") {
            (void)dist::split_host_port(value);
            o.peer = value;
        } else if (key == "--listen-port") {
            const int port = number();
            check(port > 0 && port <= 65535, "invalid port");
            o.port = static_cast<std::uint16_t>(port);
        } else if (key == "--rank-pack-dir") o.dir = value;
        else if (key == "--prompt-features") o.prompt = value;
        else if (key == "--out") o.out = value;
        else throw std::invalid_argument("unknown option " + std::string(key));
    }
    check(o.steps > 0, "steps must be positive");
    if (o.test) {
        check(o.rank == 2 && !o.port && o.peer.empty() && o.dir.empty() &&
              o.prompt.empty() && o.out.empty(), "self-test takes no rank, endpoints or files");
    } else {
        check(o.rank < 2, "rank required");
        if (o.rank) check(o.prompt.empty() && o.out.empty(), "prompt and output are rank 0 only");
        else check(!o.prompt.empty() && !o.out.empty(), "rank 0 requires prompt and output");
        check(!o.dir.empty() && (o.port != 0) == o.peer.empty(), "need pack and one endpoint");
    }
    return o;
}

struct Fixture {
    unsigned rank;
    RankShard shard() const { return rank_shard(plan, rank); }
};

struct Probe {
    unsigned rank;
    std::vector<std::uint8_t> features;
    std::array<Bytes, 2> banks{};
    std::array<std::uint16_t, router_heads + 1> scratch{};
    unsigned encoded{}, decoded{}, written{}, finished{}, branches{};

    void encode_text() { check(!rank && !encoded++, "unexpected text hook"); }
    void decode_turbovaed() { check(!rank && !decoded++, "unexpected VAE hook"); }
    void write_video() { check(!rank && decoded && !written++, "unexpected output hook"); }
    std::span<std::uint8_t> conditioning() { return features; }

    auto prepare_sweep(const auto& pack, const SweepScheduler& schedule, unsigned step) {
        check(step == finished, "step order");
        banks.fill(0);
        return schedule.run([this, shard = pack.shard()](auto keys, Bytes bank, std::stop_token) {
            for (auto key : keys) check(shard.offset(key) < shard.expert_payload, "bad shard offset");
            banks.at(bank) = keys.front() / experts_per_layer + 1;
        });
    }

    // Positive integers keep every intermediate sum <= 256, exact in BF16.
    unsigned term(unsigned h, unsigned step, unsigned block, Phase phase) const {
        const auto seed = features[(step + block) % features.size()];
        return 1 + (seed + step + block + h + (phase == Phase::ffn)) % 13;
    }
    auto& partial(unsigned step, unsigned block, Phase phase, Range heads) {
        check(block == branches / 2 && phase == (branches % 2 ? Phase::ffn : Phase::attention),
              "branch order");
        if (block >= dit::first_moe && block < dit::first_moe + moe_layers) {
            const auto layer = block - dit::first_moe;
            check(banks[layer % 2] == layer + 1, "missing sweep bank");
        }
        scratch.fill(0);
        float sum = 0;
        for (auto h = heads.begin; h < heads.end; ++h) {
            const auto x = static_cast<float>(term(h, step, block, phase));
            scratch[h] = float_to_bf16(x);
            sum += x;
        }
        scratch.back() = float_to_bf16(sum);
        return scratch;
    }
    void apply(unsigned step, unsigned block, Phase phase, std::span<const std::uint16_t> result) {
        unsigned sum = 0;
        for (unsigned h = 0; h < router_heads; ++h) {
            const unsigned x = term(h, step, block, phase);
            check(result[h] == float_to_bf16(static_cast<float>(x)), "head mismatch");
            sum += x;
        }
        check(result.back() == float_to_bf16(static_cast<float>(sum)), "16-head sum mismatch");
        ++branches;
    }
    void finish_step(unsigned step) {
        check(step == finished && branches == 2 * dit::layers, "incomplete step");
        branches = 0;
        ++finished;
    }
};

void run(Ep2Transport& link, int steps, const auto& pack, std::vector<std::uint8_t> features) {
    Probe probe{link.rank(), std::move(features)};
    Ep2Session{2, link.rank(), steps}.run(link, plan, pack, probe);
    const unsigned expected = 1 - link.rank();
    check(probe.finished == static_cast<unsigned>(steps) && probe.encoded == expected &&
          probe.decoded == expected && probe.written == expected, "rank lifecycle mismatch");
}

void loopback(int steps) {
    dist::StreamListener listener("127.0.0.1", 0, "EP2");
    const auto peer = "127.0.0.1:" + std::to_string(listener.port());
    Ep2Transport root(dist::stream_connect(peer, timeout, "EP2"), 0, timeout, gate);
    Ep2Transport worker(listener.accept(timeout), 1, timeout, gate);
    auto task = std::async(std::launch::async, [&] {
        run(worker, steps, Fixture{1}, {0, 0});
    });
    run(root, steps, Fixture{0}, {17, 42});
    task.get();
}

void qualify(const Options& o, const std::string& receipt) {
    const auto shard = rank_shard(plan, o.rank);
    RankPack pack(plan, o.rank, shard.first_head, shard.head_count, o.dir / "experts.bin",
                  o.dir / "fixed.bin", shard.expert_payload + shard.fixed_payload);
    constexpr auto limit = 64u << 20;
    std::vector<std::uint8_t> features;
    if (!o.rank) {
        const auto size = fs::file_size(o.prompt);
        check(size && size <= limit, "expected 1 byte to 64 MiB prompt features");
        features.resize(size);
        std::ifstream input(o.prompt, std::ios::binary);
        check(bool(input.read(reinterpret_cast<char*>(features.data()),
                              static_cast<std::streamsize>(size))), "cannot read features");
        check(!fs::exists(o.out), "receipt already exists");
    }
    const auto fd = o.port ? dist::StreamListener("0.0.0.0", o.port, "EP2").accept(timeout)
                           : dist::stream_connect(o.peer, timeout, "EP2");
    Ep2Transport link(fd, o.rank, timeout, gate);
    std::array<std::uint8_t, 4> frame{};
    for (unsigned i = 0; i < frame.size(); ++i)
        frame[i] = static_cast<std::uint8_t>(features.size() >> (8 * i));
    link.broadcast(0, frame);
    unsigned length = 0;
    for (unsigned i = 0; i < frame.size(); ++i)
        length |= static_cast<unsigned>(frame[i]) << (8 * i);
    check(length && length <= limit, "invalid feature length");
    // The transport requires even payload sizes, including opaque conditioning.
    features.resize(length + length % 2);
    run(link, o.steps, pack, std::move(features));
    if (!o.rank) {
        std::ofstream output(o.out);
        output << receipt;
        output.close();
        check(bool(output), "cannot write receipt");
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    const auto o = parse(argc, argv);
    const auto receipt = "MAGI-2 EP2 CPU synthetic sums PASS heads=16 blocks=40 steps=" +
                         std::to_string(o.steps) + " rank1_text=0 rank1_vae=0\n";
    if (o.test) loopback(o.steps);
    else qualify(o, receipt);
    std::cout << receipt;
    return 0;
} catch (const std::exception& e) {
    std::cerr << "strix-magi2-ep2: " << e.what() << '\n' << usage;
    return 1;
}
