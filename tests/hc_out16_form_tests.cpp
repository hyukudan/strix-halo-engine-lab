// HC prompt path, host-pure contracts:
//  - the capacity plan's grant for the residency weight cache (strix/core/hc_weight_cache_plan.hpp): demand derived
//    from the model's dimensions, granted from what the required reservations left, refused when memory is tight;
//  - the schedule forms of the out16 kernel (core/hc_out16_form.hpp): every form covers the same outputs, stages
//    the same operands and gives each accumulator the same ascending K16 chain as the incumbent 32-row form.

#include "core/hc_geometry.hpp"
#include "core/hc_out16_form.hpp"
#include "core/hc_weight_cache.hpp"
#include "strix/core/hc_weight_cache_plan.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <tuple>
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

using Q4 = hc::WideGeometry<2048U, 4U, 256U>;   // Qwen4 prompt geometry
using FN = hc::WideGeometry<2560U, 4U, 320U>;   // Flash Next
constexpr std::uint64_t mib = 1024ULL * 1024ULL, gib = 1024ULL * mib;

// ---- capacity plan -------------------------------------------------------------------------------------------------
// Slot prices from the dimensions alone equal the compiled layout (also asserted inside PrefillWeightPackLayout).
static_assert(hc::weight_cache_site(2048U, 4U, 256U).down_pack == 256ULL * 8192ULL * 2ULL &&
              hc::weight_cache_site(2048U, 4U, 256U).up_raw == 4ULL * 2048ULL * 8ULL * 34ULL &&
              hc::weight_cache_site(2048U, 4U, 256U).up_pack == 4ULL * 2048ULL * 256ULL * 2ULL);
static_assert(hc::weight_cache_sites(40U) == 81U && hc::weight_cache_sites(48U) == 97U && hc::weight_cache_sites(0U) == 0U);
static_assert(hc::weight_cache_demand(2048U, 4U, 256U, 81U, 81U).base ==
                  hc::PrefillWeightPackLayout<Q4>::slab_bytes(81U, 81U) + hc::kWeightCacheGuardBytes &&
              hc::weight_cache_demand(2048U, 4U, 256U, 81U, 81U).packed_up ==
                  81U * hc::PrefillWeightPackLayout<Q4>::up_pack_slot_bytes &&
              hc::weight_cache_demand(2560U, 4U, 320U, 97U, 97U).base == hc::PrefillWeightPackLayout<FN>::demand(97U, 97U).base);
// No sites, no rank, or a rank that is not whole Q8 blocks: nothing is asked for.
static_assert(hc::weight_cache_demand(2048U, 4U, 256U, 0U, 0U).full() == 0U &&
              hc::weight_cache_demand(2048U, 4U, 0U, 81U, 81U).full() == 0U &&
              hc::weight_cache_demand(2048U, 4U, 250U, 81U, 81U).full() == 0U);
// Budget source: a declaration wins over the plan (a declared 0 switches the cache off), else the plan's grant.
static_assert(hc::weight_cache_budget(false, 0U, 0U).bytes == 0U &&
              hc::weight_cache_budget(false, 0U, 0U).source == hc::WeightCacheBudgetSource::none &&
              hc::weight_cache_budget(false, 0U, 4096U).bytes == 4096U &&
              hc::weight_cache_budget(false, 0U, 4096U).source == hc::WeightCacheBudgetSource::plan &&
              hc::weight_cache_budget(true, 1024U, 4096U).bytes == 1024U &&
              hc::weight_cache_budget(true, 1024U, 4096U).source == hc::WeightCacheBudgetSource::declared &&
              hc::weight_cache_budget(true, 0U, 4096U).bytes == 0U &&
              hc::weight_cache_budget(true, 0U, 4096U).source == hc::WeightCacheBudgetSource::none);

void capacity_plan_tests() {
    const auto demand = hc::weight_cache_demand(2048U, 4U, 256U, hc::weight_cache_sites(40U), hc::weight_cache_sites(40U));
    // Qwen4: 81 x (4 MiB down pack + 2.125 MiB raw up) + guard, and 81 x 4 MiB packed up.
    expect(demand.base == 81ULL * (4ULL * mib + 2228224ULL) + 256ULL && demand.packed_up == 81ULL * 4ULL * mib,
           "capacity plan: the Qwen4 demand follows from 40 layers x (2048, 4, 256)");

    // Ample memory: the full demand (base and packed up tier) is granted.
    const auto ample = hc::plan_weight_cache_grant(demand, 64ULL * gib, 100ULL * gib);
    expect(ample.granted() && ample.bytes == demand.full() && ample.reason == hc::WeightCacheGrantReason::granted_full,
           "capacity plan: ample free memory grants the whole cache");
    // The launcher then arms under that grant, with no operator declaration.
    const auto budget = hc::weight_cache_budget(false, 0U, ample.bytes);
    expect(hc::weight_cache_admission(demand.base, budget.bytes, 64ULL * gib) == hc::WeightCacheAdmission::admitted,
           "capacity plan: the granted budget admits the cache the launcher builds");

    // Boundary on the headroom: one byte short of the full demand keeps the base tier, one byte short of the base
    // refuses the cache.
    const auto base_only = hc::plan_weight_cache_grant(demand, demand.full() - 1U, 100ULL * gib);
    expect(base_only.bytes == demand.base && base_only.reason == hc::WeightCacheGrantReason::granted_base,
           "capacity plan: headroom below the full demand grants the base tier only");
    const auto exact = hc::plan_weight_cache_grant(demand, demand.base, 100ULL * gib);
    expect(exact.bytes == demand.base, "capacity plan: headroom equal to the base demand grants it");
    const auto tight = hc::plan_weight_cache_grant(demand, demand.base - 1U, 100ULL * gib);
    expect(!tight.granted() && tight.reason == hc::WeightCacheGrantReason::no_headroom,
           "capacity plan: headroom one byte under the base demand refuses the cache");
    const auto none = hc::plan_weight_cache_grant(demand, 0U, 100ULL * gib);
    expect(!none.granted() && none.reason == hc::WeightCacheGrantReason::no_headroom,
           "capacity plan: no headroom after the required reservations refuses the cache");

    // The optional-image share: headroom exists but the cache would take more than the residency share of the
    // observed memory (tight UMA), so it is refused and the per-call pack / copy stays.
    const std::uint64_t share = strix::core::PackResidencyBudget::kFreeShare;
    const auto over_share = hc::plan_weight_cache_grant(demand, 64ULL * gib, demand.base * share - share);
    expect(!over_share.granted() && over_share.reason == hc::WeightCacheGrantReason::over_share,
           "capacity plan: a cache above the optional-image share of the available memory is refused");
    const auto at_share = hc::plan_weight_cache_grant(demand, 64ULL * gib, demand.base * share);
    expect(at_share.bytes == demand.base && at_share.reason == hc::WeightCacheGrantReason::granted_base,
           "capacity plan: a cache at the share is granted (base tier)");
    expect(!hc::plan_weight_cache_grant({}, 64ULL * gib, 100ULL * gib).granted() &&
               hc::plan_weight_cache_grant({}, 64ULL * gib, 100ULL * gib).reason == hc::WeightCacheGrantReason::no_demand,
           "capacity plan: a model without cacheable HC weights is granted nothing");
    // A grant is never larger than the demand, whatever is free.
    expect(hc::plan_weight_cache_grant(demand, ~0ULL, ~0ULL).bytes == demand.full(), "capacity plan: a grant never exceeds the demand");

    // Tiers the launcher builds under a budget: the packed tier only when asked for and funded; a budget or a free
    // figure under the base builds nothing.
    const auto actual = hc::PrefillWeightPackLayout<Q4>::demand(81U, 80U);
    expect(actual.base <= demand.base && actual.full() <= demand.full(), "capacity plan: the grant covers the launcher's actual slab");
    auto tiers = hc::weight_cache_tiers(actual, true, ample.bytes, 64ULL * gib);
    expect(tiers.base && tiers.packed_up && tiers.bytes == actual.full(), "tiers: a full grant builds the packed up tier");
    tiers = hc::weight_cache_tiers(actual, false, ample.bytes, 64ULL * gib);
    expect(tiers.base && !tiers.packed_up && tiers.bytes == actual.base, "tiers: the packed tier is built only when a form asks for it");
    tiers = hc::weight_cache_tiers(actual, true, base_only.bytes, 64ULL * gib);
    expect(tiers.base && !tiers.packed_up && tiers.bytes == actual.base, "tiers: a base grant keeps the Q8 up operand");
    tiers = hc::weight_cache_tiers(actual, true, ample.bytes, actual.full() - 1U);
    expect(tiers.base && !tiers.packed_up, "tiers: device free memory under the full slab drops the packed tier");
    tiers = hc::weight_cache_tiers(actual, true, ample.bytes, actual.base - 1U);
    expect(!tiers.base && !tiers.packed_up && tiers.bytes == 0U, "tiers: device free memory under the base builds nothing");
    for (const auto r : {hc::WeightCacheGrantReason::granted_full, hc::WeightCacheGrantReason::granted_base,
             hc::WeightCacheGrantReason::no_demand, hc::WeightCacheGrantReason::no_headroom,
             hc::WeightCacheGrantReason::over_share})
        expect(hc::weight_cache_grant_reason(r)[0] != '\0', "capacity plan: every grant outcome has a reason");

    // The process grant starts at zero (no cache without a plan or a declaration) and carries what the plan wrote.
    expect(hc::weight_cache_grant().load() == 0U, "capacity plan: no grant before a plan writes one");
    hc::weight_cache_grant().store(ample.bytes);
    expect(hc::weight_cache_budget(false, 0U, hc::weight_cache_grant().load()).bytes == ample.bytes, "capacity plan: the launcher reads the plan's grant");
    hc::weight_cache_grant().store(0U);
}

// ---- out16 schedule forms ------------------------------------------------------------------------------------------
using Incumbent = hc::Out16Form<2U, false, false>;
static_assert(Incumbent::rows == 32U && Incumbent::low_loads == 1U && Incumbent::lds_bytes(Q4::stage_pitch) == 23040U &&
              Incumbent::wmma_per_stage == 8U);
static_assert((hc::Out16Form<4U, true, true>::rows == 64U) && (hc::Out16Form<4U, true, true>::low_loads == 2U) &&
              (hc::Out16Form<4U, true, true>::lds_bytes(Q4::stage_pitch) == 25600U) &&
              (hc::Out16Form<4U, true, true>::wmma_per_stage == 16U));
// Selection: 0 (and anything out of range) is the incumbent; the packed operand needs the bank image; the fixed-layout
// epilogues keep the incumbent.
static_assert(hc::out16_selection(0U, true, false).incumbent() && hc::out16_selection(9U, true, false).incumbent() &&
              hc::out16_selection(3U, true, true).incumbent());
static_assert(hc::out16_selection(1U, true, false) == hc::Out16Selection{2U, false, true} &&
              hc::out16_selection(2U, true, false) == hc::Out16Selection{2U, true, true} &&
              hc::out16_selection(2U, false, false) == hc::Out16Selection{2U, false, true} &&
              hc::out16_selection(3U, true, false) == hc::Out16Selection{4U, true, true} &&
              hc::out16_selection(3U, false, false) == hc::Out16Selection{4U, false, true});
// Forms 4 and 5 (input preload; tests/hc_out16_preload_tests.cpp holds their contracts): form 3 unless admitted.
static_assert(hc::out16_selection(4U, true, false, true) == hc::Out16Selection{4U, true, true, true, false} &&
              hc::out16_selection(5U, true, false, true) == hc::Out16Selection{4U, true, true, true, true} &&
              hc::out16_selection(5U, true, false) == hc::out16_selection(3U, true, false) &&
              (hc::Out16PreloadForm<4U, true, true>::lds_bytes(Q4::stage_pitch) == 47104U));

// One Q8_0 block per (stream, feature, rank block): a scale and 32 signed codes, as the checkpoint stores them.
struct Q8Up {
    unsigned hidden, streams, rank;
    std::vector<unsigned char> bytes;
    Q8Up(unsigned h, unsigned s, unsigned r) : hidden(h), streams(s), rank(r), bytes(std::size_t{s} * h * (r / 32U) * 34U) {
        std::uint32_t x = 0x9e3779b9U;
        for (auto& b : bytes) {
            x = x * 1664525U + 1013904223U;
            b = static_cast<unsigned char>(x >> 24U);
        }
        // Finite FP16 scales of varied magnitude (bits below the exponent-all-ones class).
        for (std::size_t block = 0; block < bytes.size() / 34U; ++block) bytes[block * 34U + 1U] &= 0x3bU;
    }
    const unsigned char* block(unsigned s, unsigned f, unsigned j) const {
        return bytes.data() + (std::size_t{s} * hidden + f) * (rank / 32U) * 34U + std::size_t{j} * 34U;
    }
};
float half_bits_to_float(std::uint16_t bits) {
    _Float16 h;
    std::memcpy(&h, &bits, 2U);
    return static_cast<float>(h);
}
// hcw_q8_value followed by the kernel's FP16 rounding: the operand both the in-loop decode and the pack kernel form.
std::uint16_t q8_operand(const unsigned char* block, unsigned k) {
    const float scale = half_bits_to_float(static_cast<std::uint16_t>(block[0] | (block[1] << 8U)));
    const float value = scale * static_cast<float>(static_cast<signed char>(block[2U + k]));
    const _Float16 h = static_cast<_Float16>(value);
    std::uint16_t bits;
    std::memcpy(&bits, &h, 2U);
    return bits;
}
// hcw_pack_up_kernel<G, F16Product>: [feature / 16][k16][stream][feature % 16][16 K values].
std::vector<std::uint16_t> pack_up(const Q8Up& up) {
    const unsigned k16_chunks = up.rank / 16U;
    std::vector<std::uint16_t> out(std::size_t{up.streams} * up.hidden * up.rank, 0xffffU);
    for (unsigned s = 0; s < up.streams; ++s)
        for (unsigned f = 0; f < up.hidden; ++f)
            for (unsigned j = 0; j < up.rank / 32U; ++j)
                for (unsigned h = 0; h < 2U; ++h) {
                    const unsigned k16 = 2U * j + h;
                    const std::size_t dst = (((std::size_t{f / 16U} * k16_chunks + k16) * 4U + s) * 16U + f % 16U) * 16U;
                    for (unsigned q = 0; q < 2U; ++q)
                        for (unsigned k = 0; k < 8U; ++k) out[dst + q * 8U + k] = q8_operand(up.block(s, f, j), 16U * h + 8U * q + k);
                }
    return out;
}

// The staged B operand of thread `tid` for (stream, feature block, stage): 32 FP16 values in K order.
template <class Form>
std::array<std::uint16_t, 32> staged_up(const Q8Up& up, const std::vector<std::uint16_t>& packed, unsigned s, unsigned fb,
                                        unsigned tid, unsigned j) {
    std::array<std::uint16_t, 32> out{};
    if constexpr (Form::packed_up) {
        for (unsigned h = 0; h < 2U; ++h) {
            const auto at = Form::packed_up_half(s, fb * 128U + tid, 2U * j + h, up.rank / 16U, up.streams);
            for (unsigned i = 0; i < 16U; ++i) out[2U * 8U * h + i] = packed[at + i];  // words 2h and 2h + 1
        }
    } else {
        for (unsigned k = 0; k < 32U; ++k) out[k] = q8_operand(up.block(s, fb * 128U + tid, j), k);
    }
    return out;
}

// Operand trace of one call: for every output (row, feature, stream), the ordered (K16 chunk, A row, A values, B
// values) its accumulator consumed. Mirrors the kernel body: stage the lows and the up operand into LDS by the form's
// maps, then read WMMA fragments (lane l of a fragment holds LDS row tile * 16 + l % 16).
struct Step {
    unsigned k16;
    std::array<std::uint16_t, 16> a, b;
    bool operator==(const Step&) const = default;
};
using Trace = std::map<std::tuple<unsigned, unsigned, unsigned>, std::vector<Step>>;

template <class Form>
Trace trace_call(const Q8Up& up, const std::vector<std::uint16_t>& packed, const std::vector<std::uint16_t>& low16,
                 unsigned count) {
    Trace trace;
    const unsigned rank = up.rank, rank_blocks = rank / 32U, feature_blocks = up.hidden / 128U;
    const unsigned groups = Form::row_groups(count);
    std::vector<unsigned> visited(std::size_t{groups} * feature_blocks, 0U);
    for (unsigned by = 0; by < feature_blocks; ++by)
        for (unsigned bx = 0; bx < groups; ++bx) {
            const auto origin = Form::origin(bx, by, groups, feature_blocks);
            ++visited[std::size_t{origin.row0 / Form::rows} * feature_blocks + origin.feature_block];
            for (unsigned s = 0; s < up.streams; ++s)
                for (unsigned j = 0; j < rank_blocks; ++j) {
                    std::vector<std::array<std::uint16_t, 32>> as(Form::rows), bs(128U);
                    std::vector<unsigned> as_writes(std::size_t{Form::rows} * 4U, 0U);
                    for (unsigned tid = 0; tid < Form::threads; ++tid) {
                        bs[tid] = staged_up<Form>(up, packed, s, origin.feature_block, tid, j);
                        for (unsigned q = 0; q < Form::low_loads; ++q) {
                            const unsigned local = Form::low_row(tid, q), chunk = Form::low_chunk(tid);
                            const unsigned at = origin.row0 + local, r = at < count ? at : count - 1U;
                            ++as_writes[std::size_t{local} * 4U + chunk];
                            for (unsigned i = 0; i < 8U; ++i)
                                as[local][chunk * 8U + i] = low16[std::size_t{r} * rank + j * 32U + chunk * 8U + i];
                        }
                    }
                    for (const auto writes : as_writes)
                        if (writes != 1U) { expect(false, "out16 form: every staged low vector is written exactly once"); return trace; }
                    for (unsigned h = 0; h < 2U; ++h)
                        for (unsigned wave = 0; wave < Form::waves; ++wave)
                            for (unsigned c = 0; c < Form::feature_tiles; ++c)
                                for (unsigned t = 0; t < Form::row_tiles; ++t)
                                    for (unsigned lane = 0; lane < Form::lanes; ++lane)
                                        for (unsigned e = 0; e < 8U; ++e) {
                                            const unsigned row_local = Form::acc_row(t, e, lane);
                                            const unsigned feature_local = Form::acc_feature(wave, c, lane);
                                            const unsigned row = origin.row0 + row_local;
                                            if (row >= count) continue;
                                            Step step{2U * j + h, {}, {}};
                                            for (unsigned i = 0; i < 16U; ++i) {
                                                step.a[i] = as[row_local][h * 16U + i];
                                                step.b[i] = bs[feature_local][h * 16U + i];
                                            }
                                            trace[{row, origin.feature_block * 128U + feature_local, s}].push_back(step);
                                        }
                }
        }
    for (const auto n : visited)
        if (n != 1U) { expect(false, "out16 form: the grid visits every (row group, feature block) exactly once"); break; }
    return trace;
}

template <class Form>
void form_equals_incumbent(const Q8Up& up, const std::vector<std::uint16_t>& packed, const std::vector<std::uint16_t>& low16,
                           unsigned count, const Trace& reference, const char* what) {
    const auto trace = trace_call<Form>(up, packed, low16, count);
    bool same = trace.size() == reference.size();
    for (auto it = trace.begin(), ref = reference.begin(); same && it != trace.end(); ++it, ++ref)
        same = it->first == ref->first && it->second == ref->second;
    expect(same, what);
}

void out16_form_tests() {
    // A small wide geometry with the kernel's shape rules (hidden % 128 == 0, rank % 32 == 0, four streams).
    const Q8Up up(256U, 4U, 64U);
    const auto packed = pack_up(up);
    expect(packed.size() == std::size_t{up.streams} * up.hidden * up.rank &&
               std::find(packed.begin(), packed.end(), std::uint16_t{0xffffU}) == packed.end(),
           "pack: the image holds one finite value per (stream, feature, K)");
    // The packed address map is a bijection onto the image (no value read twice, none out of range).
    {
        std::vector<unsigned> hits(packed.size() / 16U, 0U);
        bool in_range = true;
        for (unsigned s = 0; s < up.streams; ++s)
            for (unsigned f = 0; f < up.hidden; ++f)
                for (unsigned k16 = 0; k16 < up.rank / 16U; ++k16) {
                    const auto at = Incumbent::packed_up_half(s, f, k16, up.rank / 16U, up.streams);
                    if (at % 16U != 0U || at / 16U >= hits.size()) { in_range = false; continue; }
                    ++hits[at / 16U];
                }
        expect(in_range && std::all_of(hits.begin(), hits.end(), [](unsigned n) { return n == 1U; }),
               "packed up operand: every K16 chunk has exactly one 32-byte slot in the image");
        // The same map at the Qwen4 geometry stays inside hcw_pack_up_kernel's image and 16-byte aligned.
        const auto last = Incumbent::packed_up_half(Q4::streams - 1U, Q4::hidden - 1U, Q4::rank / 16U - 1U, Q4::rank / 16U, Q4::streams);
        expect(last + 16U == Q4::up_pack_halves && (last * 2U) % 16U == 0U, "packed up operand: the Qwen4 image is addressed to its last slot");
    }
    // The packed operand is bit-identical to the in-loop Q8 decode for every thread, stream and stage.
    {
        bool same = true;
        for (unsigned s = 0; s < up.streams && same; ++s)
            for (unsigned fb = 0; fb < up.hidden / 128U && same; ++fb)
                for (unsigned tid = 0; tid < 128U && same; ++tid)
                    for (unsigned j = 0; j < up.rank / 32U && same; ++j)
                        same = staged_up<hc::Out16Form<2U, true, true>>(up, packed, s, fb, tid, j) ==
                               staged_up<Incumbent>(up, packed, s, fb, tid, j);
        expect(same, "packed up operand: the staged FP16 values equal the Q8 decode bit for bit");
    }
    // Every form gives every output the incumbent's accumulator chain: the same operands in ascending K16 order.
    // Row counts cover whole bands, a partial band, a partial 64-row group and a partial 32-row group.
    for (const unsigned count : {32U, 64U, 96U, 100U, 544U, 1090U}) {
        std::vector<std::uint16_t> low16(std::size_t{count} * up.rank);
        std::uint32_t x = count * 2654435761U;
        for (auto& v : low16) {
            x = x * 1664525U + 1013904223U;
            v = static_cast<std::uint16_t>(x >> 16U);
        }
        const auto reference = trace_call<Incumbent>(up, packed, low16, count);
        bool complete = reference.size() == std::size_t{count} * up.hidden * up.streams;
        for (const auto& [key, steps] : reference) {
            complete = complete && steps.size() == up.rank / 16U;
            for (unsigned k = 0; complete && k < steps.size(); ++k) complete = steps[k].k16 == k;
        }
        expect(complete, "incumbent: every output has one accumulator step per K16 chunk, ascending");
        form_equals_incumbent<hc::Out16Form<2U, false, true>>(up, packed, low16, count, reference,
            "form 1 (LDS barriers): same operands and K16 order as the incumbent");
        form_equals_incumbent<hc::Out16Form<2U, true, true>>(up, packed, low16, count, reference,
            "form 2 (packed up operand): same operands and K16 order as the incumbent");
        form_equals_incumbent<hc::Out16Form<4U, false, true>>(up, packed, low16, count, reference,
            "form 3 (64-row tile, Q8): same operands and K16 order as the incumbent");
        form_equals_incumbent<hc::Out16Form<4U, true, true>>(up, packed, low16, count, reference,
            "form 3 (64-row tile, packed): same operands and K16 order as the incumbent");
        form_equals_incumbent<hc::Out16PreloadForm<4U, true, false>>(up, packed, low16, count, reference,
            "form 4 (form 3 + input preload): same operands and K16 order as the incumbent");
        form_equals_incumbent<hc::Out16PreloadForm<4U, true, true>>(up, packed, low16, count, reference,
            "form 5 (form 4 + one barrier per stage): same operands and K16 order as the incumbent");
    }
    // The 64-row tile halves the CTAs (and so the up-weight reads) of a call and doubles the WMMAs per staged B.
    expect(hc::Out16Form<4U, true, true>::row_groups(8192U) * 2U == Incumbent::row_groups(8192U) &&
               hc::Out16Form<4U, true, true>::row_groups(8200U) == 129U && Incumbent::row_groups(8200U) == 257U,
           "64-row tile: half the row groups of the 32-row tile");
}

}  // namespace

int main() {
    capacity_plan_tests();
    out16_form_tests();
    if (failures != 0) return 1;
    std::puts("hc out16 form tests PASS");
    return 0;
}
