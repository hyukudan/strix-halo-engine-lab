#include "strix/models/magi2/magi2_ep2_transport.hpp"

#include <future>
#include <thread>

using namespace strix::magi2::sharding;
using namespace std::chrono_literals;
using namespace strix::dist;

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("EP2 transport assertion");
}
template<class F>
void fails(F f) {
    try { f(); } catch (const StreamError&) { return; }
    require(false);
}
constexpr auto gate = QualityGate::evaluate_bf16_partials_v1;
}

int main() {
    StreamListener listener("127.0.0.1", 0, "EP2");
    auto connect_peer = [&] {
        return stream_connect("127.0.0.1:" + std::to_string(listener.port()), 2s, "EP2");
    };
    {
        Ep2Transport a(connect_peer(), 0, 3s, gate), b(listener.accept(2s), 1, 3s, gate);
        std::vector<std::uint16_t> x(3000000, 0x3f80), y(x.size(), 0x4000);
        auto peer = std::async(std::launch::async, [&] {
            b.reduce(1, 2, Phase::attention, y);
            b.reduce(1, 2, Phase::ffn, y);
            fails([&] { b.reduce(2, 0, Phase::attention, y); });
        });
        a.reduce(1, 2, Phase::attention, x);
        require(x == std::vector<std::uint16_t>(x.size(), 0x4040));
        a.reduce(1, 2, Phase::ffn, x);
        fails([&] { a.reduce(3, 0, Phase::attention, x); });
        peer.get();
        require(x == y && x == std::vector<std::uint16_t>(x.size(), 0x40c0));
    }
    for (bool cancel : {false, true}) {
        std::stop_source stop;
        Ep2Transport a(connect_peer(), 0, cancel ? 5s : 50ms, gate, stop.get_token());
        Ep2Transport b(listener.accept(2s), 1, 2s, gate);
        std::uint16_t x = 1;
        std::jthread trigger([&] {
            if (cancel) {
                std::this_thread::sleep_for(30ms);
                stop.request_stop();
            }
        });
        auto start = std::chrono::steady_clock::now();
        fails([&] { a.reduce(0, 0, Phase::ffn, {&x, 1}); });
        require(std::chrono::steady_clock::now() - start < 2s);
        fails([&] { b.reduce(0, 0, Phase::ffn, {&x, 1}); });
        require(x == 1);
    }
    try {
        Ep2Transport refused(connect_peer(), 0, 2s, QualityGate::unset);
        require(false);
    } catch (const std::invalid_argument&) {}
}
