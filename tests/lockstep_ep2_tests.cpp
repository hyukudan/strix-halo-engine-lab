#include "strix/dist/lockstep_ep.hpp"
#include "strix/spec/verify/pair_round.hpp"
#include <bit>
#include <random>
#include <stdexcept>

namespace {
using namespace strix::dist::lockstep;
void require(bool ok) {
    if (!ok) throw std::runtime_error("lockstep EP2 invariant");
}
void partitions() {
    static_assert(exact_slot_cap(1, 8) == 4 && exact_slot_cap(8, 8) == 36);
    static_assert(wire_bytes(WireMode::exact_slots, 8, 2304, 8) == 331840);
    static_assert(wire_bytes(WireMode::fast_fp32_reduce, 8, 2304, 8) == 73728);
    static_assert(wire_bytes(WireMode::fast_bf16_reduce, 1, 2304, 8) == 4608);
    static_assert(head_bytes(1) == 64 && head_bytes(8) == 128);
    std::mt19937 rng(3921);
    for (unsigned trial = 0; trial < 100000; ++trial) {
        const unsigned rows = 1U + trial % 16U, k = 8, delta = trial % 3U, n = rows * k;
        std::array<unsigned, 128> masks{};
        const unsigned pool = k + static_cast<unsigned>(rng() % 121U);
        for (unsigned row = 0; row < rows; ++row) {
            for (unsigned slot = 0; slot < k;) {
                auto& mask = masks[rng() % pool];
                if (mask & (1U << row)) continue;
                mask |= 1U << row;
                ++slot;
            }
        }
        unsigned left = 0, right = 0, base = 0, best = n + delta;
        for (auto mask : masks) {
            const unsigned count = static_cast<unsigned>(std::popcount(mask));
            if (left_of_cut(base, count, n, delta)) left += count;
            best = std::min(best, std::max(base + delta, n - base));
            base += count;
        }
        // Independent reverse walk with the same tie convention.
        for (auto it = masks.rbegin(); it != masks.rend(); ++it) {
            const unsigned count = static_cast<unsigned>(std::popcount(*it));
            if (!left_of_cut(base - count, count, n, delta)) right += count;
            base -= count;
        }
        require(left + right == n && std::max(left + delta, right) == best);
        require(best <= exact_slot_cap(rows, k, delta));
        for (unsigned j = 0; j < n; ++j) {
            const unsigned code = owner_slot(j, left);
            require((code >> 16U) == unsigned(j >= left));
            require((code & 65535U) == (j < left ? j : j - left));
        }
    }
}
void candidates() {
    constexpr unsigned char text[] = "hello";
    static_assert(fnv1a_32(text, 5) == 0x4f9f2cabU);
    const auto t = ticket(7, fnv1a_32(text, 5));
    unsigned char changed[] = "hello";
    changed[3] ^= 1U;
    require(t != ticket(7, fnv1a_32(changed, 5)) && t != ticket(8, fnv1a_32(text, 5)));
    require(winner({2, 4, t}, {2, 3, t}).id == 3 && winner({3, 4, t}, {2, 3, t}).id == 4);
    for (float a : {0.F, -0.F, 1.F, std::bit_cast<float>(0x7fc00001U)}) {
        for (float b : {-0.F, -1.F, std::bit_cast<float>(0x7fc00002U)}) {
            const auto fold = [](unsigned rank, const float* local, const float* peer) {
                return std::bit_cast<unsigned>(*rank_part(0, rank, local, peer) + *rank_part(1, rank, local, peer));
            };
            require(rank_part(0, 1, &b, &a) == &a && rank_part(1, 1, &b, &a) == &b);
            require(fold(0, &a, &b) == fold(1, &b, &a));
        }
    }
}
void commands() {
    namespace pr = strix::spec::pair_round;
    auto exchange = pr::compact_verify_exchange([](auto out, auto in) {
        require(out.size() == 64 && in.size() == 64);
        std::copy(out.begin(), out.end(), in.begin());
    });
    pr::Message msg;
    msg.header.round = 17;
    msg.commit = 6;
    msg.tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    for (unsigned rows : {8U, 0U}) {
        msg.rows = rows;
        msg.position = rows ? 0 : 12345678901ULL;
        auto raw = pr::encode(msg), peer = pr::encode({});
        exchange(raw.data(), peer.data());
        const auto m = pr::decode(peer);
        require(m.rows == rows && m.commit == 6 && m.header.round == 17 && m.position == msg.position);
        if (rows) require(m.tokens == msg.tokens);
    }
}
} // namespace
int main() {
    partitions();
    candidates();
    commands();
}
