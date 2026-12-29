#include "strix/models/magi2/magi2_ep2_session.hpp"

#include <cassert>
#include <future>

using namespace std::chrono_literals;
using namespace strix::dist;
using namespace strix::magi2;
using namespace strix::magi2::sharding;
using namespace strix::numeric::bf16_bits;

namespace {
constexpr auto plan = uma::plan(uma::Layout::split);
constexpr auto gate = QualityGate::evaluate_bf16_partials_v1;
struct HostPack {
    unsigned rank;
    RankShard shard() const { return rank_shard(plan, rank); }
};

struct Host {
    unsigned rank;
    unsigned encoded{}, decoded{}, written{}, branches{}, finished{}, uploads{};
    std::array<std::uint8_t, 2> features{};
    std::array<std::uint16_t, 2> scratch{};
    std::array<Bytes, 2> banks{};

    void encode_text() { ++encoded; features = {42, 17}; }
    std::span<std::uint8_t> conditioning() { return features; }
    void decode_turbovaed() { assert(finished == 3); ++decoded; }
    void write_video() { assert(decoded == 1); ++written; }

    template<class Pack>
    auto prepare_sweep(const Pack& pack, const SweepScheduler& schedule, unsigned step) {
        assert(features[0] == 42 && features[1] == 17 && step == finished);
        const auto shard = pack.shard();
        for (auto key : schedule.pinned()) assert(shard.offset(key) < shard.expert_payload);
        return schedule.run([this, shard](auto keys, Bytes bank, std::stop_token) {
            for (auto key : keys) assert(shard.offset(key) < shard.expert_payload);
            banks.at(bank) = keys.front() / experts_per_layer + 1;
            ++uploads;
        });
    }

    // Integer inputs and both branch sums are exactly representable in BF16.
    static float sum(Range heads, unsigned step, unsigned block, Phase phase) {
        float total = 0;
        for (unsigned h = heads.begin; h < heads.end; ++h)
            total += static_cast<float>((h + block + step + (phase == Phase::ffn)) % 13 + 1);
        return total;
    }
    auto& partial(unsigned step, unsigned block, Phase phase, Range heads) {
        assert(heads.begin == rank * 8 && heads.end == rank * 8 + 8);
        assert(step == finished && block == branches / 2 % 40);
        assert(phase == (branches % 2 ? Phase::ffn : Phase::attention));
        if (block >= 2 && block < 38) assert(banks[block % 2] == block - 1);
        scratch = {float_to_bf16(sum(heads, step, block, phase)),
                   float_to_bf16(static_cast<float>(branches % 100 + rank))};
        return scratch;
    }
    void apply(unsigned step, unsigned block, Phase phase, std::span<const std::uint16_t> result) {
        assert(bf16_to_float(result[0]) == sum({0, 16}, step, block, phase));
        assert(bf16_to_float(result[1]) == static_cast<float>(2 * (branches % 100) + 1));
        ++branches;
    }
    void finish_step(unsigned step) {
        assert(step == finished && branches == (step + 1) * 80);
        ++finished;
    }
};

template<class Error, class F>
void rejects(F f) {
    try { f(); } catch (const Error&) { return; }
    assert(false);
}

struct Pair {
    StreamListener listener{"127.0.0.1", 0, "EP2 session"};
    Ep2Transport a{stream_connect("127.0.0.1:" + std::to_string(listener.port()), 3s, "EP2"), 0, 3s, gate};
    Ep2Transport b{listener.accept(3s), 1, 3s, gate};
};
}

// Compile the file-backed binding too, without allocating a checkpoint.
template void strix::magi2::sharding::Ep2Session::run<RankPack, Host>(
    Ep2Transport&, const uma::Plan&, const RankPack&, Host&, std::span<const uma::Counts>) const;

int main() {
    for (auto bad : {Ep2Session{1, 0, 3}, {3, 0, 3}, {2, 2, 3}, {2, 1, 3}, {2, 0, 0}, {2, 0, -1}}) {
        Pair p;
        Host host{0};
        rejects<std::invalid_argument>([&] { bad.run(p.a, plan, HostPack{0}, host); });
    }
    {
        Pair p;
        Host host{0};
        rejects<std::invalid_argument>([&] { Ep2Session{2, 0, 3}.run(p.a, plan, HostPack{1}, host); });
    }
    for (int steps : {2, 3}) {
        Pair p;
        Host root{0}, worker{1};
        auto peer = std::async(std::launch::async, [&] {
            Ep2Session{2, 1, steps}.run(p.b, plan, HostPack{1}, worker);
        });
        auto run = [&] { Ep2Session{2, 0, 3}.run(p.a, plan, HostPack{0}, root); };
        if (steps != 3) {
            rejects<StreamError>(run);
            rejects<StreamError>([&] { peer.get(); });
            assert(!root.encoded && !root.branches && !worker.branches);
        } else {
            run();
            peer.get();
            assert(root.encoded == 1 && root.decoded == 1 && root.written == 1);
            for (auto* host : {&root, &worker})
                assert(host->finished == 3 && host->branches == 240 && host->uploads == 108);
        }
        assert(!worker.encoded && !worker.decoded && !worker.written);
    }
}
