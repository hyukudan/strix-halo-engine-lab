// Host checks of the LDS input stage of the MT8 PIPE core (src/moe_core/pipe_input_stage.hpp, policy kLdsInput):
// the copy covers every A byte of a K step once, every fragment receives the bytes of the global load it replaces, the
// double-buffer schedule of item_pipe_run never reads a buffer in the barrier phase that writes it, and every 16-byte
// LDS access of a wave is free of bank conflicts (with a row-major negative control that the model must catch).
#include "moe_core/pipe_input_stage.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using strix::moe_core::PipeInputStage;
using Stage = PipeInputStage<8U>;

static_assert(Stage::kThreads == 128U, "one row per thread of the 128-thread PIPE CTA");
static_assert(Stage::kHalfBytes == 2048U && Stage::kBufferBytes == 4096U && Stage::kBytes == 8192U);
static_assert(Stage::copy_slot(0U, 0U) == 0U && Stage::copy_slot(0U, 127U) == 127U * 16U);
static_assert(Stage::copy_slot(1U, 5U) == 4096U + 80U);
static_assert(Stage::fragment_slot(1U, 3U, 21U) == 4096U + (48U + 5U) * 16U);
static_assert(Stage::global_offset(17U, 96U) == 96U * 512U + 32U);
static_assert(Stage::slot(0U, 1U, 7U, 15U) + 16U == Stage::kBufferBytes);

struct Rng {
    std::uint64_t s;
    std::uint8_t next() {
        s ^= s << 13U;
        s ^= s >> 7U;
        s ^= s << 17U;
        return static_cast<std::uint8_t>(s >> 32U);
    }
};

// Each copying thread writes its two 16-byte halves; every slot of a buffer is written exactly once.
template <unsigned MT> bool coverage() {
    using S = PipeInputStage<MT>;
    bool ok = true;
    for (unsigned buffer = 0U; buffer < 2U; ++buffer) {
        std::vector<unsigned> hits(S::kBufferBytes / S::kChunk, 0U);
        for (unsigned t = 0U; t < S::kThreads; ++t)
            for (unsigned half = 0U; half < 2U; ++half) {
                const std::uint32_t at = S::copy_slot(buffer, t) + half * S::kHalfBytes;
                if (at % S::kChunk != 0U || at < buffer * S::kBufferBytes || at >= (buffer + 1U) * S::kBufferBytes) ok = false;
                else ++hits[(at - buffer * S::kBufferBytes) / S::kChunk];
            }
        for (const unsigned h : hits) ok = ok && h == 1U;
    }
    return ok;
}

// The incumbent: lane `lane` of every wave loads bytes [32 (lane % 16), +32) of A tile (m, k), tile-major at
// (m tiles_k + k) 512. The stage: thread t copies its row of step k from global_offset(t) + 512 k, and the lane reads
// slots fragment_slot (+ kHalfBytes). Both must give the same 32 bytes for every wave, lane and tile.
bool fragments_bitwise(unsigned tiles_k, std::uint64_t seed) {
    const unsigned mt = 8U;
    std::vector<std::uint8_t> global(static_cast<std::size_t>(mt) * tiles_k * 512U);
    Rng rng{seed};
    for (auto& b : global) b = rng.next();
    std::vector<std::uint8_t> lds(Stage::kBytes, 0U);
    bool ok = true;
    for (unsigned k = 0U; k < tiles_k; ++k) {
        const unsigned buffer = k & 1U;
        for (unsigned t = 0U; t < Stage::kThreads; ++t) {
            const std::size_t src = static_cast<std::size_t>(Stage::global_offset(t, tiles_k)) + static_cast<std::size_t>(k) * 512U;
            for (unsigned half = 0U; half < 2U; ++half)
                for (unsigned b = 0U; b < 16U; ++b)
                    lds[Stage::copy_slot(buffer, t) + half * Stage::kHalfBytes + b] = global[src + 16U * half + b];
        }
        for (unsigned wave = 0U; wave < 4U; ++wave)
            for (unsigned lane = 0U; lane < 32U; ++lane)
                for (unsigned m = 0U; m < mt; ++m) {
                    const std::size_t want = (static_cast<std::size_t>(m) * tiles_k + k) * 512U + (lane % 16U) * 32U;
                    for (unsigned b = 0U; b < 32U; ++b) {
                        const std::uint32_t at = Stage::fragment_slot(buffer, m, lane) + (b / 16U) * Stage::kHalfBytes + b % 16U;
                        ok = ok && lds[at] == global[want + b];
                    }
                }
    }
    return ok;
}

// item_pipe_run's schedule over K steps [begin, end): prologue store of `begin` to buffer 0, barrier; step k reads
// buffer (k - begin) & 1, stores step min(k + 1, end - 1) to the other buffer, barrier. A buffer must never be both
// read and written in one barrier phase, and each read must see the step it expects.
bool schedule_race_free(int begin, int end) {
    int content[2] = {-1, -1};
    int write_phase[2] = {-1, -1}, read_phase[2] = {-1, -1};
    int phase = 0;
    bool ok = true;
    auto write = [&](unsigned b, int step) {
        ok = ok && read_phase[b] != phase;
        write_phase[b] = phase;
        content[b] = step;
    };
    auto read = [&](unsigned b, int step) {
        ok = ok && write_phase[b] != phase && content[b] == step;
        read_phase[b] = phase;
    };
    if (begin < end) {
        write(0U, begin);
        ++phase;
    }
    for (int k = begin; k < end; ++k) {
        const unsigned buffer = static_cast<unsigned>(k - begin) & 1U;
        read(buffer, k);         // bank 0 before the decode
        read(buffer, k);         // bank 1 after it
        write(buffer ^ 1U, k + 1 < end ? k + 1 : k);
        ++phase;
    }
    // After the loop the caller may reuse the stage (dense drain): no read is pending in the current phase.
    ok = ok && read_phase[0] != phase && read_phase[1] != phase;
    return ok;
}

// Bank model: `banks` 4-byte banks; a wave's 16-byte accesses are serviced banks / 4 lanes per cycle. Within such a
// group two lanes conflict when they touch different dwords of one bank (the same dword is a broadcast).
template <class Addr> unsigned conflicts(unsigned banks, Addr addr) {
    const unsigned group = banks / 4U;
    unsigned bad = 0U;
    for (unsigned g0 = 0U; g0 < 32U; g0 += group) {
        std::array<long long, 64> owner{};
        owner.fill(-1);
        for (unsigned lane = g0; lane < g0 + group; ++lane)
            for (unsigned d = 0U; d < 4U; ++d) {
                const std::uint32_t dword = addr(lane) / 4U + d;
                const unsigned bank = dword % banks;
                if (owner[bank] < 0) owner[bank] = static_cast<long long>(dword);
                else if (owner[bank] != static_cast<long long>(dword)) ++bad;
            }
    }
    return bad;
}

bool banks_clean(unsigned banks) {
    unsigned bad = 0U;
    for (unsigned buffer = 0U; buffer < 2U; ++buffer)
        for (unsigned half = 0U; half < 2U; ++half) {
            for (unsigned wave = 0U; wave < 4U; ++wave)
                bad += conflicts(banks, [&](unsigned lane) {
                    return Stage::copy_slot(buffer, 32U * wave + lane) + half * Stage::kHalfBytes;
                });
            for (unsigned m = 0U; m < 8U; ++m)
                bad += conflicts(banks, [&](unsigned lane) { return Stage::fragment_slot(buffer, m, lane) + half * Stage::kHalfBytes; });
        }
    return bad == 0U;
}

// Negative control: rows stored whole (32 bytes at (16 m + r) 32): the copy store of a wave strides 32 bytes.
bool row_major_caught(unsigned banks) {
    unsigned bad = 0U;
    for (unsigned half = 0U; half < 2U; ++half)
        bad += conflicts(banks, [&](unsigned lane) { return lane * 32U + half * 16U; });
    return bad > 0U;
}

}  // namespace

int main() {
    const bool cover = coverage<1U>() && coverage<4U>() && coverage<7U>() && coverage<8U>();
    bool bitwise = true;
    for (const unsigned tiles_k : {1U, 2U, 3U, 96U, 384U}) bitwise = bitwise && fragments_bitwise(tiles_k, 0x9E3779B97F4A7C15ULL + tiles_k);
    bool sched = true;
    for (int begin = 0; begin < 4; ++begin)
        for (int end = begin; end < begin + 9; ++end) sched = sched && schedule_race_free(begin, end);
    sched = sched && schedule_race_free(0, 96) && schedule_race_free(0, 384);
    const bool banks = banks_clean(32U) && banks_clean(64U);
    const bool control = row_major_caught(32U) && row_major_caught(64U);
    std::printf("pipe input stage: coverage %s, fragments bitwise %s, schedule race-free %s, banks %s, control %s\n",
                cover ? "PASS" : "FAIL", bitwise ? "PASS" : "FAIL", sched ? "PASS" : "FAIL", banks ? "PASS" : "FAIL",
                control ? "caught" : "MISSED");
    const bool ok = cover && bitwise && sched && banks && control;
    std::printf("moe pipe input stage tests: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
