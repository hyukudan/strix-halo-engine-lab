#include "strix/device/runtime.hpp"
#include "strix/exec/catalog.hpp"
#include "strix/head_argmax.hpp"
#include "strix/hip/cdna4.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <vector>

namespace {
using namespace strix;
namespace arch = hip::arch;
constexpr auto gpu = arch::kGfx950;
static_assert(gpu.target == arch::Target::Gfx950 && gpu.family == arch::Family::Cdna4 && !gpu.qualified);
static_assert(gpu.wave_size == 64U && gpu.mfma() && gpu.lds_bytes == 160U * 1024U);
static_assert(gpu.matrix_m == 16U && gpu.matrix_n == 16U && gpu.matrix_k == 32U);
static_assert(arch::launch_refusal("gfx950", 64, arch::LaunchRequirement::Wave32).find("wave32") !=
              std::string_view::npos);
static_assert(!arch::launch_refusal("gfx950", 32, arch::LaunchRequirement::Rdna3Layout).empty());
constexpr auto caps = lowprec::capabilities(lowprec::device_for_gfx("gfx950"));
using enum lowprec::MatrixClass;
static_assert(caps.device == lowprec::Device::cdna4 && caps.family == lowprec::InstructionFamily::cdna_mfma);
static_assert(caps.supports(fp8_e4m3) && caps.supports(fp8_e5m2) && !caps.supports(fp8_e4m3_fnuz));
static_assert(caps.supports(fp4) && caps.supports(mxfp4) && caps.supports(fp6));
static_assert(caps.instruction_tile(bf16) == lowprec::InstructionTile{16, 16, 32});
static_assert(arch::waves_per_block(gpu.target, 256) == 4);
using arch::cdna4_tile_fits;
static_assert(cdna4_tile_fits(fp16, 128, 192, 128, 256, 2));
static_assert(!cdna4_tile_fits(fp16, 128, 192, 128, 256, 2, 1));
static_assert(!cdna4_tile_fits(fp16, 128, 192, 128, 256, 2, 0, 65536));
static_assert(cdna4_tile_fits(fp8_e4m3, 32, 32, 32, 256, 1));
static_assert(cdna4_tile_fits(mxfp4, 32, 32, 128, 256, 1));
static_assert(!cdna4_tile_fits(mxfp4, 32, 32, 32, 256, 1));
static_assert(!cdna4_tile_fits(bf16, 32, 32, 16, 256, 1));
static_assert(!cdna4_tile_fits(bf16, 31, 32, 32, 256, 1));
static_assert(!cdna4_tile_fits(bf16, 32, 32, 32, 96, 1));
static_assert(!cdna4_tile_fits(bf16, 32, 32, 32, 256, 0));
static_assert(!cdna4_tile_fits(bf16, 0xfffffff0U, 32, 32, 256, 1));

struct ArgmaxCandidate {
    float value;
    unsigned id;
};

constexpr unsigned kSentinelId = 0xffffffffU;

float neg_inf_sentinel() { return std::bit_cast<float>(0xff800000U); }

void keep_better(float& value, unsigned& id, float other, unsigned other_id) {
    if (strix::head_argmax::ordered_better(other, other_id, value, id)) {
        value = other;
        id = other_id;
    }
}

bool same_candidate(const ArgmaxCandidate& a, const ArgmaxCandidate& b) {
    return a.id == b.id && std::bit_cast<std::uint32_t>(a.value) == std::bit_cast<std::uint32_t>(b.value);
}

// Simulates HIP __shfl_down(var, delta, width) on active lanes [0, active_lanes).
template <class T, std::size_t N>
T shfl_down_sim(const std::array<T, N>& lane_vals, unsigned lane, unsigned delta, unsigned width,
                unsigned active_lanes, bool& active_ok) {
    const unsigned seg_lane = lane % width;
    const unsigned src = (seg_lane + delta >= width) ? lane : (lane + delta);
    if (src >= active_lanes || src >= N) {
        active_ok = false;
        return T{};
    }
    return lane_vals[src];
}

// Serial 4-winner merge (baseline thread 0 loop).
ArgmaxCandidate merge_4_serial(const std::array<ArgmaxCandidate, 4>& winners) {
    float value = winners[0].value;
    unsigned id = winners[0].id;
    for (unsigned w = 1U; w < 4U; ++w)
        keep_better(value, id, winners[w].value, winners[w].id);
    return {value, id};
}

// Lane-distributed __shfl_down merge across wave 0 lanes [0, 4) (gfx950 native path).
ArgmaxCandidate merge_4_shuffle(const std::array<ArgmaxCandidate, 4>& winners, bool& active_ok) {
    constexpr unsigned waves = arch::waves_per_block(arch::Target::Gfx950, 256U);
    static_assert(waves == 4U);
    std::array<float, waves> val{};
    std::array<int, waves> id_i{};
    for (unsigned l = 0; l < waves; ++l) {
        val[l] = winners[l].value;
        id_i[l] = static_cast<int>(winners[l].id);
    }
    for (unsigned d = waves / 2U; d; d >>= 1U) {
        const auto cur_val = val;
        const auto cur_id = id_i;
        for (unsigned l = 0; l < waves; ++l) {
            const float other_v = shfl_down_sim(cur_val, l, d, waves, waves, active_ok);
            const unsigned other_id =
                static_cast<unsigned>(shfl_down_sim(cur_id, l, d, waves, waves, active_ok));
            unsigned cur_u = static_cast<unsigned>(id_i[l]);
            keep_better(val[l], cur_u, other_v, other_id);
            id_i[l] = static_cast<int>(cur_u);
        }
    }
    return {val[0], static_cast<unsigned>(id_i[0])};
}

// Simulates strix::argmax::ordered::block_select for a 256-thread block.
ArgmaxCandidate block_select_sim(const std::array<ArgmaxCandidate, 256>& threads, unsigned width,
                                 bool shuffle_4_merge, bool& active_ok) {
    const unsigned waves = 256U / width;
    std::array<ArgmaxCandidate, 8> shared{};
    for (unsigned w = 0; w < waves; ++w) {
        std::array<float, 64> wval{};
        std::array<int, 64> wid{};
        for (unsigned l = 0; l < width; ++l) {
            wval[l] = threads[w * width + l].value;
            wid[l] = static_cast<int>(threads[w * width + l].id);
        }
        for (unsigned d = width / 2U; d; d >>= 1U) {
            const auto cur_v = wval;
            const auto cur_id = wid;
            for (unsigned l = 0; l < width; ++l) {
                const float other_v = shfl_down_sim(cur_v, l, d, width, width, active_ok);
                const unsigned other_id =
                    static_cast<unsigned>(shfl_down_sim(cur_id, l, d, width, width, active_ok));
                unsigned cur_u = static_cast<unsigned>(wid[l]);
                keep_better(wval[l], cur_u, other_v, other_id);
                wid[l] = static_cast<int>(cur_u);
            }
        }
        shared[w] = {wval[0], static_cast<unsigned>(wid[0])};
    }
    if (shuffle_4_merge) {
        const std::array<ArgmaxCandidate, 4> four{shared[0], shared[1], shared[2], shared[3]};
        return merge_4_shuffle(four, active_ok);
    }
    float value = shared[0].value;
    unsigned id = shared[0].id;
    for (unsigned w = 1U; w < waves; ++w)
        keep_better(value, id, shared[w].value, shared[w].id);
    return {value, id};
}

// Simulates block_candidate_kernel + block_merge_kernel from src/core/head_argmax_ordered_hip.hpp.
ArgmaxCandidate two_pass_argmax_sim(std::span<const float> row, unsigned width, bool shuffle_4_merge,
                                    bool& active_ok) {
    const auto vocabulary = static_cast<unsigned>(row.size());
    const unsigned groups = (vocabulary + 2047U) / 2048U;
    std::vector<ArgmaxCandidate> candidates(groups);
    for (unsigned g = 0; g < groups; ++g) {
        std::array<ArgmaxCandidate, 256> threads{};
        const unsigned begin = g * 2048U;
        for (unsigned t = 0; t < 256U; ++t) {
            float v = neg_inf_sentinel();
            unsigned id = kSentinelId;
            for (unsigned j = 0; j < 8U; ++j) {
                const unsigned i = begin + t + 256U * j;
                if (i < vocabulary)
                    keep_better(v, id, row[i], i);
            }
            threads[t] = {v, id};
        }
        candidates[g] = block_select_sim(threads, width, shuffle_4_merge, active_ok);
    }
    std::array<ArgmaxCandidate, 256> merge_threads{};
    for (unsigned t = 0; t < 256U; ++t) {
        float v = neg_inf_sentinel();
        unsigned id = kSentinelId;
        for (unsigned i = t; i < groups; i += 256U)
            keep_better(v, id, candidates[i].value, candidates[i].id);
        merge_threads[t] = {v, id};
    }
    return block_select_sim(merge_threads, width, shuffle_4_merge, active_ok);
}

ArgmaxCandidate scalar_ordered_argmax(std::span<const float> row) {
    float v = neg_inf_sentinel();
    unsigned id = kSentinelId;
    for (unsigned i = 0; i < row.size(); ++i)
        keep_better(v, id, row[i], i);
    return {v, id};
}

bool verify_gfx950_argmax_merge() {
    bool active_ok = true;
    const float inf = std::numeric_limits<float>::infinity();
    const float ninf = -inf;
    const float tiny = std::numeric_limits<float>::denorm_min();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float nqnan = std::bit_cast<float>(0xffc00000U);
    const float snan = std::bit_cast<float>(0x7f800001U);

    // 1. Exhaustive 4-winner merge equivalence across all 9^4 = 6561 combinations of
    //    ordered special values + sentinel (-inf, UINT32_MAX), under 3 distinct wave-ID orders.
    const std::array<float, 8> special_vals{ninf, -1.0F, -tiny, -0.0F, 0.0F, tiny, 1.0F, inf};
    const std::array<std::array<unsigned, 4>, 3> id_orders{{
        {0U, 64U, 128U, 192U},
        {192U, 128U, 64U, 0U},
        {130U, 5U, 250U, 77U},
    }};
    auto make_state = [&](unsigned idx, unsigned wave_id) -> ArgmaxCandidate {
        if (idx == special_vals.size()) return {neg_inf_sentinel(), kSentinelId};
        return {special_vals[idx], wave_id};
    };
    for (const auto& ids : id_orders) {
        for (unsigned a = 0; a <= special_vals.size(); ++a)
            for (unsigned b = 0; b <= special_vals.size(); ++b)
                for (unsigned c = 0; c <= special_vals.size(); ++c)
                    for (unsigned d = 0; d <= special_vals.size(); ++d) {
                        const std::array<ArgmaxCandidate, 4> winners{
                            make_state(a, ids[0]), make_state(b, ids[1]),
                            make_state(c, ids[2]), make_state(d, ids[3])};
                        const auto serial = merge_4_serial(winners);
                        const auto shfl = merge_4_shuffle(winners, active_ok);
                        if (!active_ok || !same_candidate(serial, shfl)) return false;
                    }
    }

    // Helper checking full 2-pass equivalence across wave64-shuffle, wave64-serial, wave32-serial, and scalar scan.
    auto check_row = [&](std::span<const float> row) -> bool {
        const auto ref = scalar_ordered_argmax(row);
        const auto w64_shfl = two_pass_argmax_sim(row, 64U, true, active_ok);
        const auto w64_ser = two_pass_argmax_sim(row, 64U, false, active_ok);
        const auto w32_ser = two_pass_argmax_sim(row, 32U, false, active_ok);
        return active_ok && same_candidate(w64_shfl, w64_ser) &&
               same_candidate(w64_shfl, w32_ser) && same_candidate(w64_shfl, ref);
    };

    // 2. All-NaN rows (quiet, negative quiet, signaling NaNs) across partial/multi-block sizes.
    for (const unsigned len : {1U, 4U, 64U, 255U, 256U, 2500U}) {
        std::vector<float> row(len);
        for (unsigned i = 0; i < len; ++i)
            row[i] = (i % 3U == 0U) ? qnan : ((i % 3U == 1U) ? nqnan : snan);
        if (!check_row(row)) return false;
        const auto got = two_pass_argmax_sim(row, 64U, true, active_ok);
        if (!same_candidate(got, {neg_inf_sentinel(), kSentinelId})) return false;
    }

    // 3. Single non-NaN candidate planted at wave boundaries amid NaNs (including -inf and +/-0.0).
    for (const float v : {ninf, -tiny, -0.0F, 0.0F, tiny, 3.25F, inf}) {
        for (const unsigned pos : {0U, 1U, 63U, 64U, 65U, 127U, 128U, 191U, 192U, 255U, 2048U}) {
            std::vector<float> row(pos + 65U, qnan);
            row[pos] = v;
            if (!check_row(row)) return false;
            const auto got = two_pass_argmax_sim(row, 64U, true, active_ok);
            if (!same_candidate(got, {v, pos})) return false;
        }
    }

    // 4. Signed-zero ties across waves: lower index wins AND preserves exact sign bit.
    {
        std::vector<float> row(256U, -1.0F);
        row[64] = -0.0F;
        row[128] = 0.0F;
        row[192] = -0.0F;
        if (!check_row(row)) return false;
        if (!same_candidate(two_pass_argmax_sim(row, 64U, true, active_ok), {-0.0F, 64U})) return false;

        row[64] = 0.0F;
        row[128] = -0.0F;
        if (!check_row(row)) return false;
        if (!same_candidate(two_pass_argmax_sim(row, 64U, true, active_ok), {0.0F, 64U})) return false;

        // With NaNs in wave 0 and -0.0/+0.0 in waves 1..3.
        std::fill(row.begin(), row.begin() + 64, qnan);
        row[127] = -0.0F;
        row[128] = 0.0F;
        row[64] = -1.0F;
        if (!check_row(row)) return false;
        if (!same_candidate(two_pass_argmax_sim(row, 64U, true, active_ok), {-0.0F, 127U})) return false;
    }

    // 5. All -inf and multi-wave ties.
    for (const unsigned len : {1U, 63U, 64U, 65U, 128U, 192U, 255U, 256U, 257U, 2048U, 2049U}) {
        std::vector<float> all_ninf(len, ninf);
        if (!check_row(all_ninf)) return false;
        if (!same_candidate(two_pass_argmax_sim(all_ninf, 64U, true, active_ok), {ninf, 0U})) return false;

        std::vector<float> all_tied(len, 2.5F);
        if (!check_row(all_tied)) return false;
        if (!same_candidate(two_pass_argmax_sim(all_tied, 64U, true, active_ok), {2.5F, 0U})) return false;
    }

    // 6. Randomized logits: coarse grids (heavy ties), continuous values, NaNs, +/-0.0, +/-inf, subnormals.
    std::mt19937 rng(20261226U);
    std::uniform_real_distribution<float> dist(-16.0F, 16.0F);
    for (int trial = 0; trial < 200; ++trial) {
        const unsigned len = (trial < 20) ? static_cast<unsigned>(1 + trial * 17)
                                          : static_cast<unsigned>(64U + (rng() % 4500U));
        std::vector<float> row(len);
        const bool coarse = (trial % 2 == 0);
        for (float& v : row) {
            const unsigned r = static_cast<unsigned>(rng() % 100U);
            if (r < 4U) v = qnan;
            else if (r < 6U) v = nqnan;
            else if (r < 8U) v = ninf;
            else if (r < 11U) v = -0.0F;
            else if (r < 14U) v = 0.0F;
            else if (r < 15U) v = tiny;
            else if (r < 16U) v = -tiny;
            else if (r < 17U && (trial % 5 == 0)) v = inf;
            else {
                const float x = dist(rng);
                v = coarse ? std::round(x * 2.0F) * 0.5F : x;
            }
        }
        // Plant explicit cross-wave ties at maximum on half the trials.
        if (len >= 256U && (trial % 3 == 0)) {
            const float tie_val = (trial % 6 == 0) ? 32.0F : ((trial % 9 == 0) ? -0.0F : 16.5F);
            row[rng() % 64U] = tie_val;
            row[64U + (rng() % 64U)] = tie_val;
            row[128U + (rng() % 64U)] = (tie_val == 0.0F) ? 0.0F : tie_val;
            row[192U + (rng() % 64U)] = tie_val;
        }
        if (!check_row(row)) return false;
    }
    return active_ok;
}
}  // namespace

int main() {
    using namespace strix;
    if (device::arch_mask("gfx950") != device::ArchMask::gfx950) return 1;
    // Synthetic entry tests matching without registering a production binding.
    std::array entries{exec::Catalog::builtin_entries(exec::Backend::hip).front()};
    entries.front().arch = device::ArchMask::gfx950;
    exec::Catalog catalog;
    catalog.add(entries);
    device::Capabilities observed{};
    observed.hip_arch = "gfx950:xnack-";
    observed.wave_size = 64;
    if (catalog.find(entries.front().key, observed).size() != 1U) return 2;
    observed.wave_size = 32;
    if (!catalog.find(entries.front().key, observed).empty()) return 3;
    if (!verify_gfx950_argmax_merge()) return 4;
    return 0;
}
