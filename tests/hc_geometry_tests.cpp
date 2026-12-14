// Shared HC: DeclaredArithmetic equals, bit for bit, the two model-named arithmetic structs it replaces (the DSpark
// raw-with-squares form and the GLM projected form); WideGeometry derives the wide-projection constants from the
// model description.

#include "core/hc_core.hpp"
#include "core/hc_geometry.hpp"
#include "core/hc_lane_chain.hpp"
#include "core/hc_recompute.hpp"
#include "core/hc_weight_cache.hpp"
#include "glm/common/glm_math.hpp"
#include "hip_hc_geometries.hpp"
#include "strix/hc_split_geometry.hpp"
#include "strix/deepseek41/dspark/ds41_dspark.hpp"
#include "strix/model/bind.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"

#include <bit>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
namespace hc = strix::core::hc;
namespace ds = strix::ds41::dspark;
namespace glm = strix::glm;
namespace data = strix::model_data::qwen3_8_flash_next;

int failures = 0;
void same(float actual, float expected, const char* what, unsigned index) {
    if (std::bit_cast<std::uint32_t>(actual) != std::bit_cast<std::uint32_t>(expected)) {
        ++failures;
        std::fprintf(stderr, "%s[%u]: %a != %a\n", what, index, static_cast<double>(actual), static_cast<double>(expected));
    }
}

using Geometry = hc::WideGeometry<strix::model::narrow<unsigned>(data::dims::hidden), strix::model::narrow<unsigned>(data::hc::count),
                                  strix::model::narrow<unsigned>(data::hc::lowrank)>;
static_assert(Geometry::width == 10240U && Geometry::stages == 320U && Geometry::stage_pitch == 40U);
static_assert(Geometry::rank_blocks == 10U && Geometry::down_pack_halves == 320U * 10240U);
static_assert(Geometry::up_pack_halves == 4U * 2560U * 320U);
static_assert(Geometry::width_blocks == 320U && Geometry::stream_stages == 80U);
// The split-K tile policy the hyper-mix bodies were written for (16 waves x 32 lanes x float4).
using Split = hc::SplitTiles<Geometry>;
static_assert(Split::tile == 640U && Split::parts == 5U && Split::part == 128U && Split::tile_blocks == 20U &&
              Split::part_blocks == 4U && Split::tiles_per_stream == 4U);
using Fast = hc::GeometryList<Geometry>;
static_assert(hc::find_geometry(Fast{}, 2560U, 4U, 320U) == 0U && hc::find_geometry(Fast{}, 2048U, 4U, 256U) == Fast::size);
static_assert(hc::has_width(Fast{}, 10240U) && !hc::has_width(Fast{}, 8192U));

// Verify that the full-width CTA addresses every uint4 in the incumbent 64-column
// pack for each row-tile geometry, including the last output and K32 block.
template <class G, unsigned RT>
constexpr bool recompute_pack_matches() {
    using Tile = hc::RecomputeProjectionTile<G, RT>;
    if constexpr (Tile::rows != 16U * RT || Tile::threads != (RT == 1U ? 128U : RT == 8U ? 512U : 256U)) return false;
    for (unsigned column = 0; column < G::rank; ++column)
        for (unsigned word = 0; word < 4U; ++word)
            for (unsigned stage = 0; stage < G::stages; ++stage) {
                const auto packed_half =
                    ((std::uint64_t{column / 64U} * G::stages + stage) * 64U + column % 64U) * 32U;
                if (Tile::weight_vector(column * 4U + word, stage) * 8U != packed_half + word * 8U)
                    return false;
            }
    return true;
}

using Prompt = strix::hc_geometries::Qwen4;
static_assert(hc::recompute_page_pitch(Prompt::width * 2U));
static_assert(hc::recompute_non_page_pitch(Prompt::width * 2U, 128U) == 16512U);
static_assert(!hc::recompute_page_pitch(hc::recompute_non_page_pitch(Prompt::width * 2U, 128U)));
static_assert(hc::recompute_non_page_pitch(Prompt::width * 2U, 256U) == 16640U &&
              !hc::recompute_page_pitch(hc::recompute_non_page_pitch(Prompt::width * 2U, 256U)));
static_assert(hc::recompute_non_page_pitch(Geometry::width * 2U, 128U) == 20608U &&
              !hc::recompute_page_pitch(20608U));
static_assert(hc::recompute_non_page_pitch(16512U, 128U) == 16512U);
// The result is a multiple of the requested alignment whatever it is; an alignment that is
// itself a page multiple has no non-page pitch.
static_assert(hc::recompute_non_page_pitch(16384U, 4096U) == 0U && hc::recompute_non_page_pitch(16384U, 8192U) == 0U);
static_assert(hc::recompute_non_page_pitch(16384U, 2048U) == 18432U && 18432U % 2048U == 0U &&
              !hc::recompute_page_pitch(18432U));
static_assert(hc::recompute_non_page_pitch(16384U, 0U) == 16385U && hc::recompute_non_page_pitch(16385U, 0U) == 16385U);
static_assert(hc::recompute_non_page_pitch(16384U, 192U) % 192U == 0U &&
              !hc::recompute_page_pitch(hc::recompute_non_page_pitch(16384U, 192U)));
static_assert(hc::recompute_mirror_pitch((Prompt::width + Prompt::rank) * 4U, Prompt::width * 2U));
static_assert(!hc::recompute_mirror_pitch(32768U, Prompt::width * 2U) &&
              !hc::recompute_mirror_pitch(16392U, Prompt::width * 2U) &&
              !hc::recompute_mirror_pitch(16368U, Prompt::width * 2U));
static_assert(hc::PrefillWeightPackLayout<Prompt>::down_raw_bytes == 256ULL * 256ULL * 34ULL &&
              hc::PrefillWeightPackLayout<Prompt>::down_pack_bytes == 256ULL * 8192ULL * 2ULL &&
              hc::PrefillWeightPackLayout<Prompt>::up_raw_bytes == 4ULL * 2048ULL * 8ULL * 34ULL &&
              hc::PrefillWeightPackLayout<Prompt>::slab_bytes(81U, 80U) ==
                  81U * hc::PrefillWeightPackLayout<Prompt>::down_slot_bytes +
                  80U * hc::PrefillWeightPackLayout<Prompt>::up_slot_bytes);
// Weight cache admission: the budget and the free figure are both runtime inputs.
static_assert(hc::weight_cache_admission(0U, 1U, 1U) == hc::WeightCacheAdmission::empty &&
              hc::weight_cache_admission(4096U, 0U, ~0ULL) == hc::WeightCacheAdmission::no_budget &&
              hc::weight_cache_admission(4097U, 4096U, ~0ULL) == hc::WeightCacheAdmission::over_budget &&
              hc::weight_cache_admission(4096U, 4096U, 4095U) == hc::WeightCacheAdmission::over_free &&
              hc::weight_cache_admission(4096U, 4096U, 4096U) == hc::WeightCacheAdmission::admitted);
static_assert(hc::Out16Vec8Stage::bytes == 9216U && hc::Out16Vec8Stage::bytes <= 128U * Prompt::stage_pitch * 2U &&
              hc::Out16Vec8Stage::aligned_for_vec8(0x1000U, 16512U, Prompt::hidden) &&
              hc::Out16Vec8Stage::aligned_for_vec8(0x1000U, 16640U, Prompt::hidden) &&
              !hc::Out16Vec8Stage::aligned_for_vec8(0x1008U, 16512U, Prompt::hidden) &&
              !hc::Out16Vec8Stage::aligned_for_vec8(0x1000U, 16392U, Prompt::hidden));
static_assert(hc::prompt_recompute_enabled(1U, true, true, false) &&
              hc::prompt_recompute_enabled(2U, true, true, true) &&
              !hc::prompt_recompute_enabled(0U, true, true, true) &&
              !hc::prompt_recompute_enabled(2U, true, true, false) &&
              !hc::prompt_recompute_enabled(1U, false, true, true) &&
              !hc::prompt_recompute_enabled(1U, true, false, true));

// One-row lane-chain HC output CTA (LaneChainOutputCta): every (stream, feature) output of a CTA has exactly one
// (wave, lane), lane L reads row L of its wave's tile (the streams' slices back to back), Features 32 is the incumbent
// sizing, and the Qwen4 rank-256 4-stream CTA of Features 16 fits seven per 128 KiB WGP (140 >= 128 CTAs of a row
// resident in one round; the 32-feature CTA fits three, 60 of 64).
template <std::uint32_t Features>
bool output_cta_maps(std::uint32_t streams, std::uint32_t rank) {
    using Cta = hc::LaneChainOutputCta<Features>;
    if (!Cta::admits(2048U, streams)) return false;
    unsigned seen[8][32] = {};
    for (std::uint32_t wave = 0; wave < Cta::waves(streams); ++wave)
        for (std::uint32_t lane = 0; lane < 32U; ++lane) {
            const auto stream = Cta::stream(wave, lane), feature = Cta::feature(lane);
            if (stream >= streams || feature >= Features) return false;
            ++seen[stream][feature];
            // Row offset of the lane's weights inside the wave tile: slice j = lane / Features, row feature.
            const auto slice = static_cast<std::uint64_t>(stream - wave * Cta::streams_per_wave);
            if (slice * Cta::template stream_bytes<false>(rank) + feature * hc::LaneChainTile<false>::row_bytes(rank) !=
                static_cast<std::uint64_t>(lane) * hc::LaneChainTile<false>::row_bytes(rank)) return false;
        }
    for (std::uint32_t stream = 0; stream < streams; ++stream)
        for (std::uint32_t feature = 0; feature < Features; ++feature)
            if (seen[stream][feature] != 1U) return false;
    return Cta::template stream_bytes<false>(rank) % 16U == 0U && Cta::template stream_bytes<true>(rank) % 16U == 0U &&
        Cta::waves(streams) * 32U == streams * Features;
}

// Gate chains of `Count` rows over one lane's Q8 weight row (rank / 32 blocks): the one-accumulator output form
// (every row walked serially by one chain) against the row-split form (G groups, group g runs rows g, g + G, ...
// together on one decoded coefficient), as launch_hyper_rows routes a 16-row cohort piece.
template <std::uint32_t Count, std::uint32_t G>
bool row_split_chains_match(std::uint32_t rank, std::uint32_t seed) {
    constexpr std::uint32_t Own = Count / G;
    std::vector<float> low(static_cast<std::size_t>(Count) * rank), scales(rank / 32U);
    std::vector<signed char> codes(rank);
    std::uint32_t state = seed;
    const auto next = [&state] { state = state * 1664525U + 1013904223U; return state >> 8U; };
    for (auto& x : low) x = static_cast<float>(static_cast<int>(next() % 2001U) - 1000) * 0x1.0p-9F;
    for (auto& s : scales) s = static_cast<float>(1U + next() % 1023U) * 0x1.0p-14F;
    for (auto& c : codes) c = static_cast<signed char>(static_cast<int>(next() % 256U) - 128);
    std::vector<float> serial(Count), split(Count);
    for (std::uint32_t t = 0; t < Count; ++t) {
        float gate = 0.0F;
        for (std::uint32_t b = 0; b < rank / 32U; ++b)
            hc::lane_chain_block<false, 1U>(scales[b], [&](std::uint32_t k) { return codes[32U * b + k]; },
                [&](std::uint32_t, std::uint32_t k) { return low[static_cast<std::size_t>(t) * rank + 32U * b + k]; },
                [&](std::uint32_t) -> float& { return gate; });
        serial[t] = gate;
    }
    for (std::uint32_t g = 0; g < G; ++g) {
        float gate[Own]{};
        for (std::uint32_t b = 0; b < rank / 32U; ++b)
            hc::lane_chain_block<true, Own>(scales[b], [&](std::uint32_t k) { return codes[32U * b + k]; },
                [&](std::uint32_t i, std::uint32_t k) { return low[static_cast<std::size_t>(g + G * i) * rank + 32U * b + k]; },
                [&](std::uint32_t i) -> float& { return gate[i]; });
        for (std::uint32_t i = 0; i < Own; ++i) split[g + G * i] = gate[i];
    }
    for (std::uint32_t t = 0; t < Count; ++t)
        if (std::bit_cast<std::uint32_t>(serial[t]) != std::bit_cast<std::uint32_t>(split[t])) return false;
    return true;
}

// Split-K projection grid: low blocks then injection blocks, `per_block` outputs each (first = block * per_block,
// valid = min(per_block, remaining)); every rank and stream output is produced exactly once at any per_block.
bool splitk_grid_covers(std::uint32_t rank, std::uint32_t streams, std::uint32_t per_block) {
    const std::uint32_t low_blocks = (rank + per_block - 1U) / per_block;
    const std::uint32_t blocks = low_blocks + (streams + per_block - 1U) / per_block;
    std::vector<std::uint32_t> low(rank), inject(streams);
    for (std::uint32_t block = 0; block < blocks; ++block) {
        const bool is_inject = block >= low_blocks;
        const std::uint32_t first = (is_inject ? block - low_blocks : block) * per_block;
        const std::uint32_t remaining = (is_inject ? streams : rank) - first;
        const std::uint32_t valid = remaining < per_block ? remaining : per_block;
        for (std::uint32_t r = 0; r < valid; ++r) ++(is_inject ? inject : low)[first + r];
    }
    for (const auto n : low) if (n != 1U) return false;
    for (const auto n : inject) if (n != 1U) return false;
    return true;
}
}  // namespace

int main() {
    unsigned state = 12345U;
    for (unsigned i = 0; i < 20000U; ++i) {
        state = state * 1664525U + 1013904223U;
        const float x = (static_cast<float>(state >> 8U) / 8388608.0F - 1.0F) * (i % 7U == 0U ? 120.0F : 12.0F);
        same(hc::DeclaredArithmetic::sigmoid(x), ds::sigmoid(x), "sigmoid/dspark", i);
        same(hc::DeclaredArithmetic::sigmoid(x), glm::sigmoid(x), "sigmoid/glm", i);
        same(hc::DeclaredArithmetic::exp(x), glm::declared_exp(x), "exp/glm", i);
        same(hc::DeclaredArithmetic::exp(x), strix::ds41::declared_exp(x), "exp/ds41", i);
        const float ss = (x < 0.0F ? -x : x) * 977.0F;
        same(hc::DeclaredArithmetic::rstd(ss, 5120U, 1.0e-6F), ds::rstd_of(ss, 5120U, 1.0e-6F), "rstd/dspark", i);
        same(hc::DeclaredArithmetic::rstd(ss, 4096U, 1.0e-6F), glm::inv_sqrt(ss / static_cast<float>(4096U) + 1.0e-6F), "rstd/glm", i);
    }
    // Wide HC injection admission over the described geometries: the Qwen4 geometry is prompt-only WMMA (never Fast),
    // so its default Q8_0 injection keeps the prompt WMMA forms; the Flash Next geometry is Fast and keeps FP32 only.
    namespace geo = strix::hc_geometries;
    using Q4 = geo::Qwen4;
    using FN = geo::FlashNext;
    // The wide rows launcher keys its Fast (fixed-layout) forms on the FixedLayout list (hc_pinned_geometry); Qwen4
    // also instantiates the trait-based Fast forms (geo::fast) but its wide prompt rows take the WMMA forms.
    const auto fixed = [](std::uint64_t h, std::uint64_t s, std::uint64_t r) {
        return strix::core::hc::find_geometry(geo::FixedLayout{}, h, s, r) != geo::FixedLayout::size;
    };
    const bool q4_fast = fixed(Q4::hidden, Q4::streams, Q4::rank);
    const bool fn_fast = fixed(FN::hidden, FN::streams, FN::rank);
    const auto expect = [](bool ok, const char* what) {
        if (!ok) { ++failures; std::fprintf(stderr, "wide injection: %s\n", what); }
    };
    expect(!q4_fast && geo::prompt_wmma(Q4::hidden, Q4::streams, Q4::rank), "Qwen4 is a prompt-only WMMA geometry");
    expect(fn_fast, "Flash Next is a Fast geometry");
    for (std::uint32_t type = 0; type < 16U; ++type) {
        expect(geo::wide_injection(q4_fast, false, type) && geo::wide_injection(fn_fast, false, type), "no injection admits");
        expect(geo::wide_injection(q4_fast, true, type) == (type == 0U || type == 8U), "Qwen4 prompt WMMA: FP32 or Q8_0");
        expect(geo::wide_injection(fn_fast, true, type) == (type == 0U), "Fast forms: FP32 only");
    }
    expect(recompute_pack_matches<Geometry, 1U>() && recompute_pack_matches<Geometry, 2U>() &&
           recompute_pack_matches<Geometry, 4U>(), "FlashNext recompute weight pack");
    expect(recompute_pack_matches<Prompt, 1U>() && recompute_pack_matches<Prompt, 2U>() &&
           recompute_pack_matches<Prompt, 4U>() && recompute_pack_matches<Prompt, 8U>(), "Qwen4 recompute weight pack");
    for (const std::uint32_t rank : {32U, 64U, 256U, 320U, 512U})
        for (const std::uint32_t streams : {2U, 4U, 8U}) {
            expect(output_cta_maps<32U>(streams, rank) && output_cta_maps<16U>(streams, rank), "output CTA map 32/16");
            if (streams % 4U == 0U) expect(output_cta_maps<8U>(streams, rank), "output CTA map 8");
            expect(hc::LaneChainOutputCta<32U>::lds_bytes(streams, rank) == streams * (34ULL * rank + 128ULL),
                   "output CTA 32 keeps the incumbent LDS size");
            expect(2U * hc::LaneChainOutputCta<16U>::lds_bytes(streams, rank) == hc::LaneChainOutputCta<32U>::lds_bytes(streams, rank),
                   "output CTA 16 halves the LDS");
        }
    expect(!hc::LaneChainOutputCta<16U>::admits(2048U, 3U) && !hc::LaneChainOutputCta<16U>::admits(2056U, 4U),
           "output CTA 16 declines odd streams and hidden % 16");
    expect(hc::LaneChainOutputCta<16U>::lds_bytes(4U, 256U) == 17664U && 7U * 17664U <= 131072U && 3U * 35328U <= 131072U &&
           4U * 35328U > 131072U &&
           hc::LaneChainOutputCta<32U>::lds_bytes(4U, 256U) == 35328U, "Qwen4 output CTA LDS 35,328 -> 17,664 bytes");
    // Multi-row launch grouping (launch_hyper_rows): the 16-row cohort piece takes the row-split output with and
    // without split-K unless rolled back; other row counts keep their routes. Outputs per block: 4 from 16 rows,
    // 2 below, explicit values as before, the A/B / rollback state keeps 2.
    expect(hc::cohort_row_split_output(16U, true, true) && hc::cohort_row_split_output(16U, false, true) &&
           hc::cohort_row_split_output(16U, false, false), "R16 row-split output admitted (split-K and exact pieces)");
    expect(!hc::cohort_row_split_output(16U, true, false), "R16 split-K row split rollback keeps the one-accumulator form");
    for (const std::uint32_t count : {2U, 4U, 8U, 12U, 24U, 32U})
        expect(!hc::cohort_row_split_output(count, true, true) && !hc::cohort_row_split_output(count, false, true),
               "row-split cohort route only at 16 rows");
    for (const std::uint32_t count : {1U, 2U, 4U, 8U, 15U})
        expect(hc::splitk_outputs_per_block(count, false, 0, true) == 2U, "split-K: 2 outputs per block below 16 rows");
    for (const std::uint32_t count : {16U, 24U, 32U}) {
        expect(hc::splitk_outputs_per_block(count, false, 0, true) == 4U, "split-K: 4 outputs per block from 16 rows");
        expect(hc::splitk_outputs_per_block(count, false, 0, false) == 2U, "split-K: A/B off keeps 2");
        expect(hc::splitk_outputs_per_block(count, true, 2, true) == 2U, "split-K: explicit 2 restores the incumbent");
    }
    for (const long value : {1L, 2L, 4L, 8L})
        for (const std::uint32_t count : {8U, 16U})
            expect(hc::splitk_outputs_per_block(count, true, value, true) == static_cast<std::uint32_t>(value),
                   "split-K: explicit 1|2|4|8 kept");
    for (const long value : {0L, 3L, 5L, 16L, -1L})
        expect(hc::splitk_outputs_per_block(16U, true, value, true) == 2U, "split-K: other explicit values select 2");
    for (const std::uint32_t rank : {256U, 320U, 250U})
        for (const std::uint32_t streams : {4U, 6U})
            for (const std::uint32_t per_block : {1U, 2U, 4U, 8U})
                expect(splitk_grid_covers(rank, streams, per_block), "split-K grid covers every output once");
    for (const std::uint32_t seed : {1U, 7U, 12345U}) {
        expect(row_split_chains_match<16U, 4U>(256U, seed) && row_split_chains_match<16U, 2U>(256U, seed) &&
               row_split_chains_match<16U, 8U>(320U, seed), "R16 row-split chains equal the serial chains bit for bit");
        expect(row_split_chains_match<8U, 2U>(256U, seed), "R8 row-split chains equal the serial chains bit for bit");
    }
    {
        using strix::hc_split::q4_down_admits_rows;
        for (std::uint32_t n = 1U; n <= 8U; ++n)
            expect(q4_down_admits_rows(n, 8U) && q4_down_admits_rows(n, 32U) && q4_down_admits_rows(n, 32U, false),
                   "Q4 HC down: every window row count keeps the Q4 copy");
        for (std::uint32_t n = 9U; n <= 32U; ++n)
            expect(q4_down_admits_rows(n, 32U) && !q4_down_admits_rows(n, 32U, false) && !q4_down_admits_rows(n, 8U),
                   "Q4 HC down: cohort tile rows 9..32 take it only with the wide switch");
        expect(!q4_down_admits_rows(0U, 32U) && !q4_down_admits_rows(33U, 32U), "Q4 HC down: bounded by the row capacity");
    }
    // Residency-keyed HC weight cache lookup contract (src/core/hc_weight_cache.hpp).
    {
        int sentinel_a = 1, sentinel_b = 2;
        const std::vector<hc::WeightBankEntry> entries{
            {0x10000U, 7U, &sentinel_a},
            {0x20000U, 9U, &sentinel_b},
        };
        expect(hc::find_weight_entry(entries, 0x10000U, 7U) == &sentinel_a, "weight cache hits matching address and generation");
        expect(hc::find_weight_entry(entries, 0x20000U, 9U) == &sentinel_b, "weight cache hits second entry");
        expect(hc::find_weight_entry(entries, 0x10000U, 8U) == nullptr, "weight cache rejects stale generation on reused address");
        expect(hc::find_weight_entry(entries, 0x10000U, 0U) == nullptr, "weight cache rejects generation 0 (synthetic test seam)");
        expect(hc::find_weight_entry(entries, 0x30000U, 7U) == nullptr, "weight cache misses unknown address");
        const auto slab = hc::PrefillWeightPackLayout<Prompt>::slab_bytes(81U, 80U);
        expect(hc::weight_cache_admission(slab, 0U, ~0ULL) == hc::WeightCacheAdmission::no_budget,
               "weight cache is not built without a declared byte budget");
        expect(hc::weight_cache_admission(slab, slab - 1U, ~0ULL) == hc::WeightCacheAdmission::over_budget &&
                   hc::weight_cache_admission(slab, slab, slab - 1U) == hc::WeightCacheAdmission::over_free &&
                   hc::weight_cache_admission(slab, slab, slab) == hc::WeightCacheAdmission::admitted,
               "weight cache admits only within the declared budget and the device's free memory");
        for (const auto a : {hc::WeightCacheAdmission::admitted, hc::WeightCacheAdmission::empty,
                 hc::WeightCacheAdmission::no_budget, hc::WeightCacheAdmission::over_budget,
                 hc::WeightCacheAdmission::over_free})
            expect(hc::weight_cache_admission_reason(a)[0] != '\0', "every weight cache admission has a reason");
    }
    // Coalesced vec8 LDS staging equivalence for qpf2k_hc_out16_kernel (src/core/hc_recompute.hpp).
    {
        using Stage = hc::Out16Vec8Stage;
        for (const unsigned rows_count : {1U, 17U, 31U, 32U, 33U}) {
            const unsigned row0 = rows_count > 32U ? 32U : 0U;
            std::vector<std::uint16_t> global_tile(rows_count * Stage::features);
            for (unsigned r = 0; r < rows_count; ++r)
                for (unsigned f = 0; f < Stage::features; ++f)
                    global_tile[r * Stage::features + f] = static_cast<std::uint16_t>((r * 257U + f * 13U + 7U) & 0xffffU);
            std::vector<std::uint16_t> lds(Stage::rows * Stage::pitch, 0xa5a5U);
            // Simulate 128 threads issuing 4 coalesced vec8 (8 x u16) loads each into bs[0] LDS.
            for (unsigned tid = 0; tid < Stage::threads; ++tid) {
                const unsigned feat0 = Stage::load_feature0(tid);
                for (unsigned q = 0; q < Stage::iters; ++q) {
                    const unsigned r_local = Stage::load_row(tid, q);
                    const unsigned r_clamped = (row0 + r_local) < rows_count ? (row0 + r_local) : (rows_count - 1U);
                    for (unsigned k = 0; k < Stage::vec_elems; ++k)
                        lds[r_local * Stage::pitch + feat0 + k] = global_tile[r_clamped * Stage::features + feat0 + k];
                }
            }
            // Verify every thread's (t, c, e) read matches the scalar load bit-for-bit.
            bool exact = true;
            for (unsigned tid = 0; tid < Stage::threads && exact; ++tid) {
                const unsigned wave = tid / 32U, lane = tid % 32U;
                for (unsigned t = 0; t < 2U && exact; ++t)
                    for (unsigned e = 0; e < 8U && exact; ++e) {
                        const unsigned at = Stage::read_row(t, e, lane);
                        const unsigned r_clamped = (row0 + at) < rows_count ? (row0 + at) : (rows_count - 1U);
                        for (unsigned c = 0; c < 2U; ++c) {
                            const unsigned feat = Stage::read_feature(wave, c, lane);
                            if (lds[at * Stage::pitch + feat] != global_tile[r_clamped * Stage::features + feat]) {
                                exact = false;
                                break;
                            }
                        }
                    }
            }
            expect(exact, "out16 vec8 LDS staging matches scalar recompute loads bit-for-bit including tail clamping");
        }
    }
    if (failures != 0) return 1;
    std::puts("hc geometry tests PASS");
    return 0;
}
