#include "deepseek41/serve/decode_wire.hpp"
#include "xport/ds41_adapter.hpp"
#include "strix/ds41_layer.hpp"
#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
#include <vector>

namespace {
using Candidate = strix::ds41::ArgmaxCandidate;
struct Tag { std::uint32_t kind, layer; std::uint64_t request; };
void require(bool condition) {
    if (!condition) throw std::runtime_error("DS41 adapter fixture failed");
}
struct FakeCommunicator {
    std::span<const Candidate> peer;
    std::vector<std::byte> sent;
    std::vector<unsigned> calls;
    std::size_t payload_bytes = 0, messages = 0;
    Tag observed_tag{};
    unsigned observed_stream = 0;
    void start(unsigned call_stream, void* payload, std::size_t payload_size, const Tag& call_tag) {
        require(payload_size == peer.size_bytes());
        observed_stream = call_stream;
        observed_tag = call_tag;
        const auto* payload_begin = static_cast<const std::byte*>(payload);
        sent.insert(sent.end(), payload_begin, payload_begin + payload_size);
        payload_bytes += payload_size;
        ++messages;
        calls.push_back(1);
    }
    void finish(unsigned call_stream, void* destination) {
        require(call_stream == observed_stream);
        std::memcpy(destination, peer.data(), peer.size_bytes());
        calls.push_back(2);
    }
    // The former call site's exact start/finish contract.
    void exchange(unsigned call_stream, void* payload, void* destination,
                  std::size_t payload_size, const Tag& call_tag) {
        start(call_stream, payload, payload_size, call_tag);
        finish(call_stream, destination);
    }
};

// Independent host rendering of the unchanged device combine rule. Explicit
// expected winners below keep a shared comparator mistake from hiding a tie bug.
Candidate combine(const Candidate& rank_zero, const Candidate& rank_one) {
    Candidate winner = (rank_one.value > rank_zero.value ||
        (rank_one.value == rank_zero.value && rank_one.index < rank_zero.index)) ? rank_one : rank_zero;
    winner.finite = rank_zero.finite & rank_one.finite;
    return winner;
}
void decode_wire_test() {
    using namespace strix::deepseek41::batch_forward_detail;
    using F = strix::xport::ExchangeFormat;
    using T = strix::profile::Name;
    for (auto tier : {T::standard, T::quality, T::fast, T::turbo}) {
        for (auto raw : {"", "fp32", "f32"}) require(parse_ds41_decode_wire(raw, tier, false) == F::f32);
    }
    require(parse_ds41_decode_wire("bf16", T::fast, false) == F::bf16);
    const auto fmt = agree_decode_wire("i8b64", T::turbo, false, [](std::uint32_t word) { return word; });
    require(fmt == F::i8b64);
    for (auto rows : {1U, 8U, 16U}) {
        const auto plan = strix::xport::plan_pair_join(fmt, rows, 5120, 1U << 20);
        require(plan.format == fmt && plan.bytes == rows * 5440U);
    }
    auto rejected = [](const char* raw, T tier, bool baseline, std::uint32_t peer, std::uint32_t expected) {
        unsigned calls = 0;
        std::uint32_t sent = 0;
        try {
            agree_decode_wire(raw, tier, baseline, [&](std::uint32_t word) {
                ++calls;
                sent = word;
                return peer;
            });
        } catch (const std::exception&) {
            require(calls == 1 && sent == expected);
            return;
        }
        require(false);
    };
    const auto i8 = static_cast<std::uint32_t>(fmt);
    rejected("i8b64", T::turbo, false, 0, i8);
    rejected("fp32", T::turbo, false, i8, 0);
    rejected("i8b64", T::turbo, false, UINT32_MAX, i8);
    rejected("i8b64", T::fast, false, i8, UINT32_MAX);
    rejected("i8b64", T::standard, false, i8, UINT32_MAX);
    rejected("i8b64", T::turbo, true, i8, UINT32_MAX);
    rejected("i4b64", T::turbo, false, i8, UINT32_MAX);

    require(!decode_wire_needs_peer_settle(F::f32));
    require(!decode_wire_needs_peer_settle(F::bf16));
    require(decode_wire_needs_peer_settle(F::i8b64));

    // f32 and bf16 incur zero peer-exchange overhead.
    {
        unsigned local_calls = 0, wire_calls = 0;
        settle_decode_wire_pair(F::f32, 1U, [&] { ++local_calls; }, [&](std::uint32_t w) { ++wire_calls; return w; });
        require(local_calls == 0U && wire_calls == 0U);

        strix::xport::PackedInvalidGate bf16_gate("ds41", F::bf16);
        std::uint32_t bf16_counter = 0U;
        settle_decode_wire_pair(F::bf16, 2U, [&] { bf16_gate.settle(bf16_counter, 2U); },
                                [&](std::uint32_t w) { ++wire_calls; return w; });
        require(wire_calls == 0U && bf16_gate.checks() == 1U && bf16_gate.discarded() == 0U);
    }

    // i8b64 exchanges a 4-byte verdict symmetrically so both ranks discard a single-rank NaN/Inf together.
    {
        strix::xport::PackedInvalidGate g0("ds41", F::i8b64);
        strix::xport::PackedInvalidGate g1("ds41", F::i8b64);
        auto run_pair = [&](std::uint32_t& c0, std::uint32_t& c1, std::uint64_t step) {
            std::array<std::uint32_t, 2> sent{UINT32_MAX, UINT32_MAX};
            std::array<std::string, 2> err;
            auto settle_rank = [&](unsigned r, strix::xport::PackedInvalidGate& g, std::uint32_t& c,
                                   std::uint32_t peer_flag) {
                try {
                    settle_decode_wire_pair(F::i8b64, step, [&] { g.settle(c, step); },
                                            [&](std::uint32_t local_flag) {
                                                sent[r] = local_flag;
                                                return peer_flag;
                                            });
                } catch (const std::runtime_error& e) {
                    err[r] = e.what();
                }
            };
            const std::uint32_t flag0 = c0 != 0U ? 1U : 0U;
            const std::uint32_t flag1 = c1 != 0U ? 1U : 0U;
            settle_rank(0U, g0, c0, flag1);
            settle_rank(1U, g1, c1, flag0);
            require(sent[0] == flag0 && sent[1] == flag1);
            return err;
        };

        std::uint32_t c0 = 0U, c1 = 0U;
        auto err = run_pair(c0, c1, 10U);
        require(err[0].empty() && err[1].empty() && c0 == 0U && c1 == 0U);

        // Single-rank invalid on rank 0: both ranks throw and rank 0 clears its counter.
        c0 = 3U; c1 = 0U;
        err = run_pair(c0, c1, 11U);
        require(c0 == 0U && c1 == 0U);
        require(err[0].find("3 pack lane") != std::string::npos);
        require(err[1].find("peer discarded step 11") != std::string::npos);

        // Single-rank invalid on rank 1: both ranks throw and rank 1 clears its counter.
        c0 = 0U; c1 = 5U;
        err = run_pair(c0, c1, 12U);
        require(c0 == 0U && c1 == 0U);
        require(err[0].find("peer discarded step 12") != std::string::npos);
        require(err[1].find("5 pack lane") != std::string::npos);

        // Both ranks invalid: both throw their local errors and clear their counters.
        c0 = 2U; c1 = 4U;
        err = run_pair(c0, c1, 13U);
        require(c0 == 0U && c1 == 0U);
        require(err[0].find("2 pack lane") != std::string::npos);
        require(err[1].find("4 pack lane") != std::string::npos);

        // Next clean step succeeds on both ranks.
        err = run_pair(c0, c1, 14U);
        require(err[0].empty() && err[1].empty());
    }
}
void run() {
    decode_wire_test();
    constexpr float infinity = std::numeric_limits<float>::infinity();
    const std::array<Candidate, 8> rank_zero{{
        {3, 9, 1}, {1, 2, 1}, {4, 9, 1}, {4, 2, 1},
        {-0.0F, 7, 1}, {-infinity, 0xffffffffU, 1}, {2, 3, 0}, {0.0F, 5, 1}}};
    const std::array<Candidate, 8> rank_one{{
        {1, 2, 1}, {3, 9, 1}, {4, 2, 1}, {4, 9, 1},
        {0.0F, 7, 1}, {-infinity, 0xffffffffU, 0}, {1, 2, 1}, {-0.0F, 2, 1}}};
    const std::array<std::uint32_t, 8> expected_indices{{9, 9, 2, 2, 7, 0xffffffffU, 3, 2}};
    const std::array<std::uint32_t, 8> expected_finite{{1, 1, 1, 1, 1, 0, 0, 1}};
    // Both ranks, the decode size (one row), and a multi-row payload. Repeated
    // requests exercise communicator reuse and preservation of tag/request bytes.
    for (unsigned rank_id = 0; rank_id < 2; ++rank_id) {
        for (const std::size_t row_count : {std::size_t{1}, rank_zero.size()}) {
            const auto& own = rank_id == 0 ? rank_zero : rank_one;
            const auto& peer = rank_id == 0 ? rank_one : rank_zero;
            FakeCommunicator legacy{std::span<const Candidate>(peer.data(), row_count), {}, {}};
            FakeCommunicator adapted{std::span<const Candidate>(peer.data(), row_count), {}, {}};
            for (std::uint64_t request_id = 0; request_id < 8; ++request_id) {
                std::array<Candidate, 8> local = own, legacy_remote{}, adapted_remote{};
                const Tag call_tag{3, 0, request_id};
                legacy.exchange(17, local.data(), legacy_remote.data(), row_count * sizeof(Candidate), call_tag);
                strix::xport::ds41_exchange_argmax(adapted, 17U, local.data(), adapted_remote.data(), row_count, call_tag);
                require(legacy.sent == adapted.sent && legacy.calls == adapted.calls);
                require(legacy.payload_bytes == adapted.payload_bytes && legacy.messages == adapted.messages);
                require(adapted.messages == request_id + 1 && adapted.payload_bytes == (request_id + 1) * row_count * sizeof(Candidate));
                require(adapted.observed_stream == 17 && adapted.observed_tag.kind == 3 &&
                        adapted.observed_tag.layer == 0 && adapted.observed_tag.request == request_id);
                require(std::memcmp(legacy_remote.data(), adapted_remote.data(), row_count * sizeof(Candidate)) == 0);
                require(std::memcmp(local.data(), own.data(), sizeof(local)) == 0);
                for (std::size_t row_id = 0; row_id < row_count; ++row_id) {
                    const auto legacy_winner = rank_id == 0 ? combine(local[row_id], legacy_remote[row_id]) :
                                                               combine(legacy_remote[row_id], local[row_id]);
                    const auto adapted_winner = rank_id == 0 ? combine(local[row_id], adapted_remote[row_id]) :
                                                                combine(adapted_remote[row_id], local[row_id]);
                    require(std::memcmp(&legacy_winner, &adapted_winner, sizeof(Candidate)) == 0);
                    require(adapted_winner.index == expected_indices[row_id] && adapted_winner.finite == expected_finite[row_id]);
                    if (row_id == 4) require(std::memcmp(&adapted_winner.value, &rank_zero[4].value, sizeof(float)) == 0);
                }
            }
        }
    }
}
} // namespace
int main() {
    try { run(); std::cout << "DS41 adapter: candidates, ties, bytes, messages and call order passed\n"; }
    catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
