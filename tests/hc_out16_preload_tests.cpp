// HC out16 input preload (core/hc_out16_form.hpp, Out16PreloadForm; form 4 of STRIX_QPF2K_HC_OUT16_FORM), host-pure
// contracts:
//  - the preload stages exactly the stream bits the form-3 epilogue loads: every epilogue read of the LDS stage returns
//    the uint16 the scalar 2-byte load returns (rows clamped to count - 1), for all four streams, both feature blocks,
//    boundary row counts and the admitted rank-block counts; with one vector per thread and stage (vector v at stage
//    v) every stage slot is written once per stream, before the stream's last stage barrier;
//  - the 16-byte vectors are aligned and contiguous in LDS and coalesced in global memory, and the epilogue read
//    pattern is bank-conflict free;
//  - the stage schedule (form 3's two barriers per stage, the input written beside the lows, one B buffer instead of
//    form 3's two) has no LDS race;
//  - selection and admission: 4 runs only with the packed image, an admitted recompute call and a geometry of at
//    least input_vectors stages, else form 3; unset (the default) runs 4 under the same conditions, else form 0;
//  - negative controls: an unswizzled stage, an epilogue reading without the writer's swizzle, a dropped last vector,
//    a stage count below the admission, the input written after the stage barrier, a dropped stream-start barrier and
//    the single B buffer without its leading barrier are each rejected by the same checks.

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
using Form4 = hc::Out16PreloadForm<4U, true>;
constexpr unsigned kPitch = 40U;  // WideGeometry::stage_pitch

// ---- static shape --------------------------------------------------------------------------------------------------
// LDS: form 3 25,600 B (two B buffers); form 4 one B buffer + the 16 KiB stage = 31,744 B, four resident blocks on a
// 128 KiB WGP (with form 3's second B buffer it was 41,984 B and three).
static_assert(Form3::b_buffers == 2U && Form4::b_buffers == 1U);
static_assert(Form3::lds_bytes(kPitch) == 25600U && Form4::lds_bytes(kPitch) == 31744U &&
              131072U / Form4::lds_bytes(kPitch) == 4U && Form4::lds_bytes(kPitch) + 10240U == 41984U);
static_assert(Form4::input_vectors == 8U && Form4::input_halves == 64U * 128U && Form4::input_bytes == 16384U);
// Qwen4 (rank 256, 8 stages) and Flash Next (rank 320, 10 stages) are admitted: one vector per thread and stage.
static_assert(Form4::admits_rank_blocks(8U) && Form4::admits_rank_blocks(10U) && !Form4::admits_rank_blocks(7U) &&
              !Form4::admits_rank_blocks(4U));
// Qwen4 issues a vector at every stage (no runtime condition); Flash Next's stages 8 and 9 issue none.
static_assert(Form4::input_due(0U, 8U) && Form4::input_due(7U, 8U) && Form4::input_due(7U, 10U) &&
              !Form4::input_due(8U, 10U) && !Form4::input_due(9U, 10U));
// The plain forms carry no preload; the preload form keeps form 3's maps.
static_assert(!Form3::preload && Form4::preload && Form4::lds_barrier && Form4::packed_up);
static_assert(Form4::rows == Form3::rows && Form4::low_loads == Form3::low_loads && Form4::row_groups(1090U) == Form3::row_groups(1090U) &&
              Form4::low_row(77U, 1U) == Form3::low_row(77U, 1U) && Form4::acc_row(3U, 7U, 31U) == Form3::acc_row(3U, 7U, 31U));

// ---- selection -----------------------------------------------------------------------------------------------------
static_assert(hc::kOut16ScheduleMax == 4U);
static_assert(hc::out16_selection(4U, true, false, true) == hc::Out16Selection{4U, true, true, true});
// Without the packed image or the admission, 4 is form 3; a fixed-layout call keeps the incumbent; 5 is no form.
static_assert(hc::out16_selection(4U, false, false, true) == hc::out16_selection(3U, false, false) &&
              hc::out16_selection(4U, true, false, false) == hc::out16_selection(3U, true, false) &&
              hc::out16_selection(4U, true, true, true).incumbent() && hc::out16_selection(5U, true, false, true).incumbent());
// Forms 0..3 select what they selected before (the admission does not reach them).
static_assert(hc::out16_selection(3U, true, false, true) == hc::Out16Selection{4U, true, true} &&
              hc::out16_selection(2U, true, false, true) == hc::Out16Selection{2U, true, true} &&
              hc::out16_selection(1U, true, false, true) == hc::Out16Selection{2U, false, true} &&
              hc::out16_selection(0U, true, false, true).incumbent());
// Unset (kOut16ScheduleAuto, the default): form 4 exactly where all its conditions hold, the incumbent elsewhere
// (never form 3 or the Q8-decode forms).
static_assert(hc::out16_selection(hc::kOut16ScheduleAuto, true, false, true) == hc::out16_selection(4U, true, false, true) &&
              hc::out16_selection(hc::kOut16ScheduleAuto, false, false, true).incumbent() &&
              hc::out16_selection(hc::kOut16ScheduleAuto, true, false, false).incumbent() &&
              hc::out16_selection(hc::kOut16ScheduleAuto, true, true, true).incumbent() &&
              hc::out16_selection(hc::kOut16ScheduleAuto, false, true, false).incumbent());
// Admission: 16-byte aligned rows and stride and whole 128-feature blocks.
static_assert(hc::Out16Vec8Stage::aligned_for_vec8(4096U, 16384U, 2048U) &&
              !hc::Out16Vec8Stage::aligned_for_vec8(4098U, 16384U, 2048U) &&
              !hc::Out16Vec8Stage::aligned_for_vec8(4096U, 16386U, 2048U) && !hc::Out16Vec8Stage::aligned_for_vec8(4096U, 16384U, 2112U));

// ---- preload contents ----------------------------------------------------------------------------------------------
// The checks below take a policy with the form's maps, so a sabotaged policy (negative control) runs the same check.
struct Form4Maps {
    static constexpr unsigned rows = Form4::rows, threads = Form4::threads;
    static constexpr unsigned row(unsigned tid, unsigned v) { return Form4::input_row(tid, v); }
    static constexpr unsigned chunk(unsigned tid) { return Form4::input_chunk(tid); }
    static constexpr unsigned half(unsigned r, unsigned f) { return Form4::input_half(r, f); }
    static constexpr unsigned read_half(unsigned r, unsigned f) { return Form4::input_half(r, f); }
    static constexpr bool due(unsigned stage, unsigned rank_blocks) { return Form4::input_due(stage, rank_blocks); }
};
// Negative controls: an unswizzled stage (bank conflicts), an epilogue reading without the writer's swizzle, and a
// due map that drops the last vector of a stream longer than the vector count.
struct Unswizzled : Form4Maps {
    static constexpr unsigned half(unsigned r, unsigned f) { return r * 128U + f; }
    static constexpr unsigned read_half(unsigned r, unsigned f) { return r * 128U + f; }
};
struct ReaderUnswizzled : Form4Maps {
    static constexpr unsigned read_half(unsigned r, unsigned f) { return r * 128U + f; }
};
struct DropLastVector : Form4Maps {
    static constexpr bool due(unsigned stage, unsigned rank_blocks) {
        return rank_blocks == Form4::input_vectors || stage + 1U < Form4::input_vectors;
    }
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

// One CTA and stream: run the kernel's stage loop (stage j loads and stores vector j when due), then compare every
// epilogue read with the scalar load. Returns false on the first mismatch, double write, missing slot or misaligned
// vector.
template <class P>
bool preload_matches(const Streams& in, unsigned row0, unsigned fb, unsigned s, unsigned rank_blocks) {
    constexpr unsigned kUnset = 0x10000U;
    std::vector<std::uint32_t> stage(P::rows * 128U, kUnset);
    for (unsigned j = 0; j < rank_blocks; ++j) {
        if (!P::due(j, rank_blocks)) continue;
        if (j >= Form4::input_vectors) return false;  // a vector the CTA does not have
        for (unsigned tid = 0; tid < P::threads; ++tid) {
            const unsigned row = P::row(tid, j), f0 = P::chunk(tid) * 8U;
            const unsigned at = P::half(row, f0);
            if (at % 8U != 0U || at + 8U > stage.size()) return false;  // 16-byte aligned vector inside the stage
            for (unsigned i = 0; i < 8U; ++i) {
                if (P::half(row, f0 + i) != at + i) return false;   // contiguous in LDS
                if (stage[at + i] != kUnset) return false;          // written once per stream
                stage[at + i] = in.scalar(row0 + row, s, fb * 128U + f0 + i);
            }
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
bool loads_coalesced() {
    for (unsigned v = 0; v < Form4::input_vectors; ++v)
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
enum Resource : unsigned { b0, b1, a0, input_stage, inverse_pad };
struct Access {
    unsigned phase;
    Resource resource;
    bool write;
};
// The kernel's schedule: a leading barrier, the stage's LDS writes (up, low and, when due, the input vector), the
// stage barrier, the fragment reads; the epilogue reads the inverses and the input stage after the last stage.
// `b_buffers` B buffers (stage j writes buffer j % b_buffers).
template <unsigned BBuffers>
struct Schedule {
    static constexpr unsigned b_buffers = BBuffers;
    static constexpr bool leading_barrier(unsigned, unsigned) { return true; }
    static constexpr bool input_before_stage_barrier = true;
};
using KernelSchedule = Schedule<Form4::b_buffers>;
using Form3Schedule = Schedule<Form3::b_buffers>;
// Negative controls of the schedule: no barrier before a stream's first stage (the input stage is overwritten while the
// previous stream's epilogue reads it), and the input written after the stage barrier.
struct NoStreamBarrier : KernelSchedule {
    static constexpr bool leading_barrier(unsigned, unsigned stage) { return stage != 0U; }
};
struct InputAfterBarrier : KernelSchedule {
    static constexpr bool input_before_stage_barrier = false;
};
// One B buffer needs every stage's leading barrier (the second buffer is what would let a one-barrier stage skip it).
struct SingleBNoLeadingBarrier : KernelSchedule {
    static constexpr bool leading_barrier(unsigned s, unsigned stage) { return s == 0U && stage == 0U; }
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
            const auto b = static_cast<Resource>(b0 + j % S::b_buffers);
            const bool due = Form4::input_due(j, rank_blocks);
            out.push_back({phase, b, true});
            out.push_back({phase, a0, true});
            if (due && S::input_before_stage_barrier) out.push_back({phase, input_stage, true});
            ++phase;
            if (due && !S::input_before_stage_barrier) out.push_back({phase, input_stage, true});
            out.push_back({phase, b, false});
            out.push_back({phase, a0, false});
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

void preload_tests() {
    // Row counts: one partial group (1, 8, 31, 63), whole groups (64, 128, 1024), partial last groups (65, 100, 1090),
    // and rows % 32 in {8, 16, 24}; the admitted stage counts (Qwen4 8, Flash Next 10).
    for (const unsigned count : {1U, 8U, 31U, 63U, 64U, 65U, 100U, 128U, 136U, 144U, 152U, 1024U, 1090U})
        for (const unsigned rank_blocks : {8U, 10U}) {
            if (!call_matches<Form4Maps>(count, rank_blocks)) {
                std::fprintf(stderr, "  count %u rank_blocks %u\n", count, rank_blocks);
                expect(false, "preload: every epilogue read equals the form-3 scalar stream load (all streams)");
            }
        }
    expect(loads_coalesced(), "preload: each stage's loads are whole 256-byte row segments per wave");
    expect(reads_conflict_free<Form4Maps, 32U>() && reads_conflict_free<Form4Maps, 64U>(),
           "preload: the epilogue's LDS reads are bank-conflict free");

    // Schedule: form 4 (form 3's barriers, the input written with the lows) is race-free for the admitted stage counts.
    for (const unsigned rank_blocks : {8U, 10U, 12U}) {
        expect(race_free<KernelSchedule>(4U, rank_blocks), "schedule: form 4 (one B buffer) is race-free");
        expect(race_free<Form3Schedule>(4U, rank_blocks), "schedule: form 3 (two B buffers) is race-free");
    }

    // Negative controls: the same checks reject each sabotage.
    int rejected = 0;
    rejected += call_matches<Unswizzled>(100U, 8U) && !reads_conflict_free<Unswizzled, 32U>();  // right bits, conflicts
    rejected += !call_matches<ReaderUnswizzled>(100U, 8U);
    rejected += call_matches<DropLastVector>(100U, 8U) && !call_matches<DropLastVector>(100U, 10U);
    rejected += !call_matches<Form4Maps>(100U, 4U) && !Form4::admits_rank_blocks(4U);  // under-admitted stage count
    rejected += !race_free<InputAfterBarrier>(4U, 8U);
    rejected += !race_free<NoStreamBarrier>(4U, 8U);
    rejected += !race_free<SingleBNoLeadingBarrier>(1U, 8U);
    expect(rejected == 7, "negative controls: unswizzled stage, reader without the swizzle, dropped last vector, "
                          "under-admitted stage count, input after the barrier, dropped stream barrier and single B "
                          "buffer without its leading barrier are all rejected");
    std::printf("hc out16 preload: negative controls rejected %d/7\n", rejected);
}

}  // namespace

int main() {
    preload_tests();
    if (failures != 0) return 1;
    std::puts("hc out16 preload tests PASS");
    return 0;
}
