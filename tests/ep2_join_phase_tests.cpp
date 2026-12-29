#include "strix/core/ep2_join_phase.hpp"

using namespace strix::core;
using Phase = Ep2JoinPhase;
using Wire = Ep2Join::Wire;

constexpr bool boundaries() {
    for (unsigned c = 1; c <= 64; ++c) {
        for (unsigned t = 0; t <= 129; ++t) {
            Ep2Join j{Phase::Decode, c, t, 1, 256, Wire::int8_g256, true};
            if (j.uses_prefill_exchange() || j.valid_shape() != (t == c)) return false;
            j.phase = Phase::VerifyK1;
            if (j.uses_prefill_exchange() || j.valid_shape() != (t == 2 * c)) return false;
            j.phase = Phase::Prefill;
            if (!j.uses_prefill_exchange() || j.valid_shape() != (t != 0)) return false;
        }
        for (auto phase : {Phase::Decode, Phase::VerifyK1}) {
            const unsigned rows = phase == Phase::Decode ? c : 2 * c;
            Ep2Join j{phase, c, rows, 2, 256, Wire::int8_g256, true};
            const auto bytes = rows * 256 + ((rows + 1) / 2) * 4;
            Ep2JoinRank a{0, j, bytes}, b{1, j, bytes + 1};
            if (j.payload_bytes() != bytes || !ep2_join_agrees(a, b) ||
                !ep2_join_agrees(b, a)) return false;
            --a.capacity_bytes;
            if (ep2_join_agrees(a, b) || ep2_join_agrees(b, a)) return false;
        }
    }
    return true;
}

constexpr bool agreement() {
    constexpr Ep2Join j{Phase::VerifyK1, 8, 16, 3, 512, Wire::int8_g256, true};
    constexpr Ep2JoinRank a{0, j, 65536};
    auto mismatch = [&](Ep2Join other) { return !ep2_join_agrees(a, {1, other, 65536}); };
    if (ep2_join_agrees(a, a) || ep2_join_agrees(a, {2, j, 65536})) return false;
    auto b = j;
    b.phase = Phase::Prefill;
    if (!mismatch(b)) return false;
    b.phase = Phase::Decode;
    b.active_c = 16;
    if (!mismatch(b)) return false;
    b = j;
    ++b.tag;
    if (!mismatch(b)) return false;
    b = j;
    b.elements_per_row *= 2;
    if (!mismatch(b)) return false;
    b = j;
    b.direct = false;
    if (!mismatch(b)) return false;
    b.wire = Wire::bf16;
    auto peer = b;
    peer.wire = Wire::fp32;
    return !ep2_join_agrees({0, b, 65536}, {1, peer, 65536});
}

constexpr bool validation() {
    Ep2Join j{Phase::Decode, 1, 1, 4, 512, Wire::fp32, false};
    if (j.payload_bytes() != 2048) return false;
    j.wire = Wire::bf16;
    if (j.payload_bytes() != 1024) return false;
    j.direct = true;
    if (j.payload_bytes()) return false;
    j.direct = false;
    j.phase = Phase::Prefill;
    if (j.payload_bytes()) return false;
    j.wire = Wire::int8_g256;
    if (j.payload_bytes() != 516) return false;
    for (unsigned c : {0U, 65U}) {
        j.active_c = c;
        if (j.payload_bytes()) return false;
    }
    j.active_c = 1;
    for (unsigned width : {0U, 255U, 257U}) {
        j.elements_per_row = width;
        if (ep2_join_agrees({0, j, 4096}, {1, j, 4096})) return false;
    }
    j.elements_per_row = std::numeric_limits<std::size_t>::max() / 2 + 1;
    j.rows = 2;
    if (j.payload_bytes()) return false;
    j = {Phase::Decode, 1, 1, 1, 512, Wire::f16, false};
    if (j.payload_bytes()) return false;
    j.wire = static_cast<Wire>(99);
    if (j.payload_bytes()) return false;
    j.wire = Wire::fp32;
    j.phase = static_cast<Phase>(99);
    return !j.payload_bytes();
}

static_assert(agreement() && validation());

int main() {
    return boundaries() && agreement() && validation() ? 0 : 1;
}
