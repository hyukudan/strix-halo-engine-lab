// HC out16 input preload and one-barrier schedule (core/hc_out16_form.hpp, Out16PreloadForm; forms 4 and 5 of
// STRIX_QPF2K_HC_OUT16_FORM), host-pure contracts:
//  - the preload stages exactly the stream bits the form-3 epilogue loads: every epilogue read of the LDS stage returns
//    the uint16 the scalar 2-byte load returns (rows clamped to count - 1), for all four streams, both feature blocks,
//    boundary row counts and several rank-block counts; every stage slot is written once per stream, before the
//    stream's last stage barrier;
//  - the 16-byte vectors are aligned and contiguous in LDS and coalesced in global memory, and the epilogue read
//    pattern is bank-conflict free;
//  - the stage schedule (leading_barrier, a_buffer) has no LDS race: no read and write of one buffer between the same
//    two barriers;
//  - selection: 4 and 5 run only with the packed image and an admitted recompute call, else form 3;
//  - negative controls: an unswizzled stage, an epilogue reading without the writer's swizzle, a floored per-stage
//    vector count, a dropped stream-start barrier and a single A buffer under one barrier are each rejected by the
//    same checks.

#include "core/hc_out16_form.hpp"
#include "core/hc_recompute.hpp"

#include <cstdint>
#include <cstdio>
#include <set>
#include <vector>

namespace {
namespace hc = strix::core::hc;

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

using Form3 = hc::Out16Form<4U, true, true>;
using Form4 = hc::Out16PreloadForm<4U, true, false>;
using Form5 = hc::Out16PreloadForm<4U, true, true>;
constexpr unsigned kPitch = 40U;  // WideGeometry::stage_pitch

// ---- static shape --------------------------------------------------------------------------------------------------
// LDS: form 3 25,600 B; form 4 + the 16 KiB stage; form 5 + a second A buffer. All under the 64 KiB a block may hold;
// on a 128 KiB WGP form 4 keeps three resident blocks and form 5 two.
static_assert(Form3::lds_bytes(kPitch) == 25600U && Form4::lds_bytes(kPitch) == 41984U && Form5::lds_bytes(kPitch) == 47104U);
static_assert(Form5::lds_bytes(kPitch) <= 65536U && 131072U / Form4::lds_bytes(kPitch) == 3U &&
              131072U / Form5::lds_bytes(kPitch) == 2U);
static_assert(Form4::input_vectors == 8U && Form4::input_halves == 64U * 128U && Form4::input_bytes == 16384U);
// Qwen4 (rank 256, 8 stages): one vector per thread and stage; Flash Next (rank 320, 10 stages) too; rank 128 two.
static_assert(Form4::input_vectors_per_stage(8U) == 1U && Form4::input_vectors_per_stage(10U) == 1U &&
              Form4::input_vectors_per_stage(4U) == 2U && Form4::input_vectors_per_stage(3U) == 3U);
// The plain forms keep their schedule and traits; the preload forms keep form 3's maps.
static_assert(!Form3::preload && !Form3::one_barrier && Form3::a_buffers == 1U && Form3::leading_barrier(1U, 3U) &&
              Form3::a_buffer(5U) == 0U);
static_assert(Form4::preload && !Form4::one_barrier && Form4::a_buffers == 1U && Form4::leading_barrier(0U, 3U) &&
              Form4::a_buffer(5U) == 0U);
static_assert(Form5::preload && Form5::one_barrier && Form5::a_buffers == 2U && !Form5::leading_barrier(0U, 0U) &&
              Form5::leading_barrier(1U, 0U) && !Form5::leading_barrier(1U, 1U) && Form5::a_buffer(5U) == 1U);
static_assert(Form4::rows == Form3::rows && Form4::low_loads == Form3::low_loads && Form4::row_groups(1090U) == Form3::row_groups(1090U) &&
              Form4::low_row(77U, 1U) == Form3::low_row(77U, 1U) && Form5::acc_row(3U, 7U, 31U) == Form3::acc_row(3U, 7U, 31U));

// ---- selection -----------------------------------------------------------------------------------------------------
static_assert(hc::kOut16ScheduleMax == 5U);
static_assert(hc::out16_selection(4U, true, false, true) == hc::Out16Selection{4U, true, true, true, false} &&
              hc::out16_selection(5U, true, false, true) == hc::Out16Selection{4U, true, true, true, true});
// Without the packed image or the admission, 4 and 5 are form 3; a fixed-layout call keeps the incumbent.
static_assert(hc::out16_selection(4U, false, false, true) == hc::out16_selection(3U, false, false) &&
              hc::out16_selection(5U, false, false, true) == hc::out16_selection(3U, false, false) &&
              hc::out16_selection(4U, true, false, false) == hc::out16_selection(3U, true, false) &&
              hc::out16_selection(5U, true, false, false) == hc::out16_selection(3U, true, false) &&
              hc::out16_selection(5U, true, true, true).incumbent() && hc::out16_selection(6U, true, false, true).incumbent());
// Forms 0..3 select what they selected before (the admission does not reach them).
static_assert(hc::out16_selection(3U, true, false, true) == hc::Out16Selection{4U, true, true} &&
              hc::out16_selection(2U, true, false, true) == hc::Out16Selection{2U, true, true} &&
              hc::out16_selection(1U, true, false, true) == hc::Out16Selection{2U, false, true} &&
              hc::out16_selection(0U, true, false, true).incumbent());
// Admission: 16-byte aligned rows and stride and whole 128-feature blocks.
static_assert(hc::Out16Vec8Stage::aligned_for_vec8(4096U, 16384U, 2048U) &&
              !hc::Out16Vec8Stage::aligned_for_vec8(4098U, 16384U, 2048U) &&
              !hc::Out16Vec8Stage::aligned_for_vec8(4096U, 16386U, 2048U) && !hc::Out16Vec8Stage::aligned_for_vec8(4096U, 16384U, 2112U));

// ---- preload contents ----------------------------------------------------------------------------------------------
// The checks below take a policy with the form's maps, so a sabotaged policy (negative control) runs the same check.
struct Form4Maps {
    static constexpr unsigned rows = Form4::rows, threads = Form4::threads, input_vectors = Form4::input_vectors;
    static constexpr unsigned row(unsigned tid, unsigned v) { return Form4::input_row(tid, v); }
    static constexpr unsigned chunk(unsigned tid) { return Form4::input_chunk(tid); }
    static constexpr unsigned half(unsigned r, unsigned f) { return Form4::input_half(r, f); }
    static constexpr unsigned read_half(unsigned r, unsigned f) { return Form4::input_half(r, f); }
    static constexpr unsigned per_stage(unsigned rank_blocks) { return Form4::input_vectors_per_stage(rank_blocks); }
};
// Negative controls: an unswizzled stage (bank conflicts), an epilogue reading without the writer's swizzle, and a
// per-stage vector count that leaves vectors unissued when the stage count does not divide them.
struct Unswizzled : Form4Maps {
    static constexpr unsigned half(unsigned r, unsigned f) { return r * 128U + f; }
    static constexpr unsigned read_half(unsigned r, unsigned f) { return r * 128U + f; }
};
struct ReaderUnswizzled : Form4Maps {
    static constexpr unsigned read_half(unsigned r, unsigned f) { return r * 128U + f; }
};
struct FloorPerStage : Form4Maps {
    static constexpr unsigned per_stage(unsigned rank_blocks) { return Form4::input_vectors / rank_blocks; }
};

// Stream rows as the recompute view holds them: row r at r * stride_halves, stream s at s * hidden.
struct Streams {
    unsigned count, hidden, stride;
    std::vector<std::uint16_t> data;
    Streams(unsigned c, unsigned h, unsigned extra) : count(c), hidden(h), stride(4U * h + extra), data(std::size_t{c} * stride) {
        std::uint32_t x = 0x2545f491U ^ c;
        for (auto& v : data) {
            x = x * 1664525U + 1013904223U;
            v = static_cast<std::uint16_t>(x >> 16U);
        }
    }
    // The form-3 epilogue's scalar load: input[s * hidden + feature0 + c * 16] of row min(row0 + at, count - 1).
    std::uint16_t scalar(unsigned row, unsigned s, unsigned feature) const {
        const unsigned r = row < count ? row : count - 1U;
        return data[std::size_t{r} * stride + std::size_t{s} * hidden + feature];
    }
};

// One CTA and stream: run the kernel's stage loop (loads of stage j stored at stage j), then compare every epilogue
// read with the scalar load. Returns false on the first mismatch, double write, missing slot or misaligned vector.
template <class P>
bool preload_matches(const Streams& in, unsigned row0, unsigned fb, unsigned s, unsigned rank_blocks) {
    constexpr unsigned kUnset = 0x10000U;
    std::vector<std::uint32_t> stage(P::rows * 128U, kUnset);
    const unsigned per_stage = P::per_stage(rank_blocks);
    for (unsigned j = 0; j < rank_blocks; ++j)
        for (unsigned tid = 0; tid < P::threads; ++tid)
            for (unsigned q = 0; q < per_stage; ++q) {
                const unsigned v = j * per_stage + q;
                if (v >= P::input_vectors) continue;
                const unsigned row = P::row(tid, v), f0 = P::chunk(tid) * 8U;
                const unsigned at = P::half(row, f0);
                if (at % 8U != 0U || at + 8U > stage.size()) return false;  // 16-byte aligned vector inside the stage
                for (unsigned i = 0; i < 8U; ++i) {
                    if (P::half(row, f0 + i) != at + i) return false;   // contiguous in LDS
                    if (stage[at + i] != kUnset) return false;          // written once per stream
                    stage[at + i] = in.scalar(row0 + row, s, fb * 128U + f0 + i);
                }
            }
    for (const auto v : stage)
        if (v == kUnset) return false;
    for (unsigned t = 0; t < Form4::row_tiles; ++t)
        for (unsigned e = 0; e < 8U; ++e)
            for (unsigned wave = 0; wave < 4U; ++wave)
                for (unsigned c = 0; c < 2U; ++c)
                    for (unsigned lane = 0; lane < 32U; ++lane) {
                        const unsigned at = hc::Out16Vec8Stage::read_row(t, e, lane);
                        const unsigned feature = Form4::acc_feature(wave, c, lane);
                        if (feature != wave * 32U + lane % 16U + c * 16U) return false;  // feature0 - 128 fb + 16 c
                        if (stage[P::read_half(at, feature)] != in.scalar(row0 + at, s, fb * 128U + feature)) return false;
                    }
    return true;
}

template <class P>
bool call_matches(unsigned count, unsigned rank_blocks) {
    const unsigned hidden = 256U;  // two 128-feature blocks
    const Streams in(count, hidden, 24U);
    for (unsigned g = 0; g < Form4::row_groups(count); ++g)
        for (unsigned fb = 0; fb < hidden / 128U; ++fb)
            for (unsigned s = 0; s < 4U; ++s)
                if (!preload_matches<P>(in, g * Form4::rows, fb, s, rank_blocks)) return false;
    return true;
}

// Each stage's global loads: per wave, 32 lanes of 16 bytes covering two whole 256-byte row segments.
bool loads_coalesced(unsigned rank_blocks) {
    const unsigned per_stage = Form4::input_vectors_per_stage(rank_blocks);
    for (unsigned v = 0; v < Form4::input_vectors && v < per_stage * rank_blocks; ++v)
        for (unsigned wave = 0; wave < 4U; ++wave) {
            std::set<unsigned> bytes;
            for (unsigned lane = 0; lane < 32U; ++lane) {
                const unsigned tid = wave * 32U + lane;
                const unsigned row = Form4::input_row(tid, v);
                if (row != Form4::input_row(wave * 32U, v) + lane / 16U) return false;
                bytes.insert(row * 256U + Form4::input_chunk(tid) * 16U);
            }
            if (bytes.size() != 32U || *bytes.rbegin() - *bytes.begin() != 31U * 16U) return false;
        }
    return true;
}

// The epilogue's ds_read_u16 of (t, e, c) across a wave: distinct dwords on distinct banks (Banks x 4 bytes).
template <class P, unsigned Banks>
bool reads_conflict_free() {
    for (unsigned t = 0; t < Form4::row_tiles; ++t)
        for (unsigned e = 0; e < 8U; ++e)
            for (unsigned wave = 0; wave < 4U; ++wave)
                for (unsigned c = 0; c < 2U; ++c) {
                    std::set<unsigned> dwords, banks;
                    for (unsigned lane = 0; lane < 32U; ++lane) {
                        const unsigned dword = P::read_half(hc::Out16Vec8Stage::read_row(t, e, lane), Form4::acc_feature(wave, c, lane)) / 2U;
                        if (dwords.insert(dword).second) banks.insert(dword % Banks);
                    }
                    if (banks.size() != dwords.size()) return false;
                }
    return true;
}

// ---- stage schedule race model -------------------------------------------------------------------------------------
// Every wave runs the same program; an access is (phase = barriers before it, resource, write). Two accesses of one
// resource race when one writes and both sit in the same phase (no barrier orders them across waves). Writes of one
// phase go to disjoint per-thread slots, so write/write in a phase is not a race.
enum Resource : unsigned { b0, b1, a0, a1, input_stage, inverse_pad };
struct Access {
    unsigned phase;
    Resource resource;
    bool write;
};
template <class S>
std::vector<Access> program(unsigned streams, unsigned rank_blocks) {
    std::vector<Access> out;
    unsigned phase = 0;
    out.push_back({phase, inverse_pad, true});  // qpf2k_hc_load_padded_inverse, then __syncthreads
    ++phase;
    for (unsigned s = 0; s < streams; ++s) {
        for (unsigned j = 0; j < rank_blocks; ++j) {
            if (S::leading_barrier(s, j)) ++phase;
            const auto b = static_cast<Resource>(b0 + (j & 1U));
            const auto a = static_cast<Resource>(a0 + S::a_buffer(j));
            out.push_back({phase, b, true});
            out.push_back({phase, a, true});
            if (S::preload) out.push_back({phase, input_stage, true});
            ++phase;
            out.push_back({phase, b, false});
            out.push_back({phase, a, false});
        }
        out.push_back({phase, inverse_pad, false});
        out.push_back({phase, input_stage, false});
    }
    return out;
}
template <class S>
bool race_free(unsigned streams, unsigned rank_blocks) {
    const auto p = program<S>(streams, rank_blocks);
    for (const auto& w : p)
        if (w.write)
            for (const auto& r : p)
                if (!r.write && r.resource == w.resource && r.phase == w.phase) return false;
    return true;
}
template <class S>
unsigned barriers_per_stream(unsigned rank_blocks) {
    unsigned n = 0;
    for (unsigned j = 0; j < rank_blocks; ++j) n += (S::leading_barrier(1U, j) ? 1U : 0U) + 1U;
    return n;
}
// Negative controls of the schedule: form 5 without the stream-start barrier; one barrier with a single A buffer.
struct NoStreamBarrier : Form5 {
    static constexpr bool leading_barrier(unsigned, unsigned) noexcept { return false; }
};
struct SingleABuffer : Form5 {
    static constexpr unsigned a_buffer(unsigned) noexcept { return 0U; }
};

void preload_tests() {
    // Row counts: one partial group (1, 8, 31, 63), whole groups (64, 128, 1024), partial last groups (65, 100, 1090),
    // and rows % 32 in {8, 16, 24}.
    for (const unsigned count : {1U, 8U, 31U, 63U, 64U, 65U, 100U, 128U, 136U, 144U, 152U, 1024U, 1090U})
        for (const unsigned rank_blocks : {8U, 10U, 4U, 3U}) {
            if (!call_matches<Form4Maps>(count, rank_blocks)) {
                std::fprintf(stderr, "  count %u rank_blocks %u\n", count, rank_blocks);
                expect(false, "preload: every epilogue read equals the form-3 scalar stream load (all streams)");
            }
        }
    for (const unsigned rank_blocks : {8U, 10U, 4U, 3U})
        expect(loads_coalesced(rank_blocks), "preload: each stage's loads are whole 256-byte row segments per wave");
    expect(reads_conflict_free<Form4Maps, 32U>() && reads_conflict_free<Form4Maps, 64U>(),
           "preload: the epilogue's LDS reads are bank-conflict free");

    // Schedules: forms 3, 4 and 5 are race-free for even and odd stage counts.
    for (const unsigned rank_blocks : {8U, 10U, 5U, 3U, 1U}) {
        expect(race_free<Form3>(4U, rank_blocks), "schedule: form 3 is race-free");
        expect(race_free<Form4>(4U, rank_blocks), "schedule: form 4 is race-free");
        expect(race_free<Form5>(4U, rank_blocks), "schedule: form 5 is race-free");
    }
    expect(barriers_per_stream<Form3>(8U) == 16U && barriers_per_stream<Form4>(8U) == 16U && barriers_per_stream<Form5>(8U) == 9U,
           "schedule: form 5 runs 9 barriers per stream (Qwen4) instead of 16");

    // Negative controls: the same checks reject each sabotage.
    int rejected = 0;
    rejected += call_matches<Unswizzled>(100U, 8U) && !reads_conflict_free<Unswizzled, 32U>();  // right bits, conflicts
    rejected += !call_matches<ReaderUnswizzled>(100U, 8U);
    rejected += call_matches<FloorPerStage>(100U, 8U) && !call_matches<FloorPerStage>(100U, 3U);
    rejected += !race_free<NoStreamBarrier>(4U, 8U);
    rejected += !race_free<SingleABuffer>(4U, 8U);
    expect(rejected == 5, "negative controls: unswizzled stage, reader without the swizzle, floored per-stage count, dropped "
                          "stream barrier and single A buffer are all rejected");
    std::printf("hc out16 preload: negative controls rejected %d/5\n", rejected);
}

}  // namespace

int main() {
    preload_tests();
    if (failures != 0) return 1;
    std::puts("hc out16 preload tests PASS");
    return 0;
}
