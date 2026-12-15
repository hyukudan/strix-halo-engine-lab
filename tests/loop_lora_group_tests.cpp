// Grouped LoRA A projections of the loop adapter (strix/core/loop_lora_group.hpp): the plan of a layer, the stacked
// matrix, the admission of a window and bit identity of the grouped form with the site-by-site form.
//
// The dense family is modelled on the host by its order of operations: output row o is one sum over the inputs, split
// over 32 lanes in chunks of 16 inputs and reduced with the fixed xor butterfly (src/core/dense_linear.hpp wave_sum32,
// gemv_rows_direct.inc). The model depends on a row's weights and the input only, which is the property the grouped
// form relies on; the test then checks that the stacked layout hands every B projection the operands it had.
#include "strix/core/loop_lora_group.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

namespace {
using namespace strix::core;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); ++failures; }
}

struct Rng {
    std::uint64_t state;
    float next() {
        state ^= state << 13U; state ^= state >> 7U; state ^= state << 17U;
        return static_cast<float>(static_cast<std::int32_t>(state >> 40U) - (1 << 23)) / static_cast<float>(1 << 21);
    }
};

AdapterMatrix matrix(Rng& rng, unsigned rows, unsigned cols) {
    AdapterMatrix m;
    m.rows = rows; m.cols = cols;
    m.w.resize(std::size_t{rows} * cols);
    for (auto& v : m.w) v = rng.next();
    return m;
}

AdapterLoraPack lora(Rng& rng, AdapterSite site, unsigned rank, unsigned in, unsigned out, unsigned folds) {
    AdapterLoraPack pack;
    pack.site = site;
    pack.a = matrix(rng, rank, in);
    for (unsigned f = 0; f < folds; ++f) pack.b.push_back(matrix(rng, out, rank));
    return pack;
}

// One output of the dense family: lanes of 32 over 16-input chunks, ascending, then the xor butterfly 16, 8, 4, 2, 1.
float dense_output(std::span<const float> row, std::span<const float> x) {
    float lane[32] = {};
    const std::size_t chunks = x.size() / 16U;
    for (std::size_t l = 0; l < 32U; ++l)
        for (std::size_t c = l; c < chunks; c += 32U)
            for (std::size_t e = 0; e < 16U; ++e) lane[l] = lane[l] + row[c * 16U + e] * x[c * 16U + e];
    for (unsigned m = 16U; m > 0U; m >>= 1U) {
        float next[32];
        for (unsigned l = 0; l < 32U; ++l) next[l] = lane[l] + lane[l ^ m];
        for (unsigned l = 0; l < 32U; ++l) lane[l] = next[l];
    }
    return lane[0];
}
void dense_store(const AdapterMatrix& w, std::span<const float> x, std::span<float> out) {
    for (unsigned o = 0; o < w.rows; ++o)
        out[o] = dense_output(std::span<const float>(w.w).subspan(std::size_t{o} * w.cols, w.cols), x);
}
void dense_accumulate(const AdapterMatrix& w, std::span<const float> x, std::span<float> out) {
    for (unsigned o = 0; o < w.rows; ++o)
        out[o] += dense_output(std::span<const float>(w.w).subspan(std::size_t{o} * w.cols, w.cols), x);
}
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i])) return false;
    return true;
}

// A layer in the Qwen3.8-27B shape scaled down: H inputs; GDN outputs qkv / b / a, attention outputs q / k / v.
AdapterLayerPack layer_pack(Rng& rng, bool gdn, unsigned H, std::array<unsigned, 3> ranks, unsigned folds) {
    AdapterLayerPack layer;
    layer.layer = gdn ? 24U : 27U;
    layer.core = folds > 1U;
    using S = AdapterSite;
    const std::array<unsigned, 3> outs = gdn ? std::array<unsigned, 3>{160U, 48U, 48U} : std::array<unsigned, 3>{192U, 64U, 64U};
    // The pack lists a site of another input first and the members out of order: the plan follows the site order.
    layer.lora.push_back(lora(rng, S::mlp_down, 16U, 64U, H, folds));
    const auto& sites = lora_input_sites(gdn);
    for (const unsigned i : {2U, 0U, 1U})
        if (ranks[i]) layer.lora.push_back(lora(rng, sites[i], ranks[i], H, outs[i], folds));
    layer.lora.push_back(lora(rng, gdn ? S::gdn_out : S::attn_o, 16U, 96U, H, folds));
    return layer;
}

void test_plan() {
    Rng rng{0x1234567887654321ULL};
    for (const bool gdn : {true, false}) {
        const auto layer = layer_pack(rng, gdn, 256U, {16U, 32U, 16U}, 3U);
        const auto group = plan_lora_input_group(layer, gdn);
        const auto& sites = lora_input_sites(gdn);
        check(group.grouped() && group.count == 3U && group.inputs == 256U && group.rows == 64U, "three sites, stacked rows");
        check(group.members[0].site == sites[0] && group.members[0].first == 0U && group.members[0].rank == 16U &&
              group.members[1].site == sites[1] && group.members[1].first == 16U && group.members[1].rank == 32U &&
              group.members[2].site == sites[2] && group.members[2].first == 48U && group.members[2].rank == 16U,
              "members in site order with consecutive slices");
        check(group.members[0].position == 0U && group.members[1].position == 1U && group.members[2].position == 2U,
              "positions name the outputs");
        check(group.find(sites[1]) == &group.members[1] && group.find(AdapterSite::mlp_up) == nullptr, "find");
        check(!plan_lora_input_group(layer, !gdn).grouped(), "the other mixer's sites are absent: no group");
    }
    {  // the middle site absent: two members, positions 0 and 2 kept
        const auto layer = layer_pack(rng, true, 128U, {16U, 0U, 48U}, 1U);
        const auto group = plan_lora_input_group(layer, true);
        check(group.grouped() && group.count == 2U && group.rows == 64U && group.members[0].position == 0U &&
              group.members[1].position == 2U && group.members[1].first == 16U && group.members[1].rank == 48U,
              "two of three sites still group");
    }
    {  // one site, or none: no group
        check(!plan_lora_input_group(layer_pack(rng, true, 128U, {16U, 0U, 0U}, 1U), true).grouped(), "one site: no group");
        check(!plan_lora_input_group(layer_pack(rng, false, 128U, {0U, 0U, 0U}, 1U), false).grouped(), "no site: no group");
    }
    {  // sites that disagree on the input width cannot share one projection
        auto layer = layer_pack(rng, false, 128U, {16U, 16U, 16U}, 1U);
        for (auto& l : layer.lora)
            if (l.site == AdapterSite::attn_k) l.a = matrix(rng, 16U, 144U);
        const auto group = plan_lora_input_group(layer, false);
        check(!group.grouped() && group.count == 0U && group.rows == 0U, "mixed input widths: no group");
    }
    {  // an empty A matrix is not a member
        auto layer = layer_pack(rng, true, 128U, {16U, 16U, 16U}, 1U);
        for (auto& l : layer.lora)
            if (l.site == AdapterSite::gdn_b) l.a = AdapterMatrix{};
        check(!plan_lora_input_group(layer, true).grouped(), "empty projection: no group");
    }
}

void test_admission() {
    Rng rng{0x0f0f0f0f12121212ULL};
    const auto group = plan_lora_input_group(layer_pack(rng, true, 128U, {16U, 16U, 16U}, 1U), true);
    check(lora_input_group_runs(group, 1U, 48U, true), "one row with room: grouped");
    check(!lora_input_group_runs(group, 1U, 47U, true), "scratch too small: site by site");
    for (unsigned n : {2U, 3U, 16U, 17U, 512U}) {
        check(lora_input_group_runs(group, n, 48U * n, true), "stacked window fits");
        check(!lora_input_group_runs(group, n, 48U * n - 1U, true), "short stacked scratch");
    }
    check(!lora_input_group_runs(group, 0U, 4096U, true), "empty window");
    check(!lora_input_group_runs(group, 1U, 4096U, false), "the switch restores the site-by-site form");
    check(!lora_input_group_runs(LoraInputGroup{}, 1U, 4096U, true), "no group: site by site");
    check(lora_input_launches(group, 3U, true) == 4U && lora_input_launches(group, 3U, false) == 6U,
          "three sites: four launches instead of six");
    const auto two = plan_lora_input_group(layer_pack(rng, true, 128U, {16U, 0U, 16U}, 1U), true);
    check(lora_input_launches(two, 2U, true) == 3U && lora_input_launches(two, 2U, false) == 4U,
          "two sites: three launches instead of four");
    static_assert(lora_input_group_runs(LoraInputGroup{}, 1U, 1U, true) == false);
}

void test_window_slices() {
    Rng rng{0x85abcdULL};
    for (bool gdn : {false, true}) {
        const auto layer = layer_pack(rng, gdn, 128U, {32U, 16U, 48U}, 2U);
        const auto group = plan_lora_input_group(layer, gdn);
        const auto stacked = stack_lora_input_a(layer, group);
        constexpr unsigned n = 17U;
        std::vector<float> x(n * group.inputs), t(n * group.rows);
        for (auto& v : x) v = rng.next();
        for (unsigned r = 0; r < n; ++r)
            dense_store(stacked, std::span(x).subspan(r * group.inputs, group.inputs),
                        std::span(t).subspan(r * group.rows, group.rows));
        for (const auto& member : group.members) {
            const auto* site = layer.find(member.site);
            std::vector<float> contiguous(n * member.rank), reference(n * member.rank);
            for (unsigned r = 0; r < n; ++r) {
                dense_store(site->a, std::span(x).subspan(r * group.inputs, group.inputs),
                            std::span(reference).subspan(r * member.rank, member.rank));
                std::copy_n(t.data() + r * group.rows + member.first, member.rank, contiguous.data() + r * member.rank);
            }
            check(same_bits(reference, contiguous), "multi-row B input bits across sweep boundary");
        }
    }
}

void test_stack() {
    Rng rng{0xabcdef0123456789ULL};
    const auto layer = layer_pack(rng, false, 128U, {32U, 16U, 48U}, 2U);
    const auto group = plan_lora_input_group(layer, false);
    const auto stacked = stack_lora_input_a(layer, group);
    check(stacked.rows == 96U && stacked.cols == 128U && stacked.w.size() == 96U * 128U, "stacked extents");
    bool rows_equal = true;
    for (unsigned i = 0; i < group.count; ++i) {
        const auto* member = layer.find(group.members[i].site);
        for (std::size_t e = 0; e < member->a.w.size(); ++e)
            rows_equal = rows_equal && std::bit_cast<std::uint32_t>(member->a.w[e]) ==
                std::bit_cast<std::uint32_t>(stacked.w[std::size_t{group.members[i].first} * 128U + e]);
    }
    check(rows_equal, "stacked rows are the members' rows, in order");
    bool threw = false;
    try { (void)stack_lora_input_a(layer, LoraInputGroup{}); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "no group: refused");
    threw = false;
    auto other = layer;
    for (auto& l : other.lora)
        if (l.site == AdapterSite::attn_k) l.a = matrix(rng, 32U, 128U);
    try { (void)stack_lora_input_a(other, group); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "a group of another layer is refused");
}

// Site by site: t = A x (store), y += B t (accumulate), one site after another, as the engine's loop_lora.
// Grouped: one stored projection of the stacked A, then each B on its slice. Every output must keep its bits, for
// every fold (pass) of B and both mixers.
void test_identity() {
    Rng rng{0x5151515151515151ULL};
    for (const bool gdn : {true, false}) {
        for (const auto& ranks : {std::array<unsigned, 3>{16U, 16U, 16U}, std::array<unsigned, 3>{48U, 16U, 32U},
                                  std::array<unsigned, 3>{16U, 0U, 32U}}) {
            const unsigned H = 320U, folds = 3U;
            const auto layer = layer_pack(rng, gdn, H, ranks, folds);
            const auto group = plan_lora_input_group(layer, gdn);
            check(group.grouped(), "identity case has a group");
            const auto stacked = stack_lora_input_a(layer, group);
            std::vector<float> x(H);
            for (auto& v : x) v = rng.next();
            const auto& sites = lora_input_sites(gdn);
            for (unsigned fold = 0; fold < folds; ++fold) {
                std::array<std::vector<float>, 3> want, got;
                for (unsigned p = 0; p < 3U; ++p) {
                    const auto* site = layer.find(sites[p]);
                    const std::size_t out = site ? site->b[fold].rows : 8U;
                    want[p].resize(out);
                    for (auto& v : want[p]) v = rng.next();  // the stock projection's output the term is added to
                    got[p] = want[p];
                }
                std::vector<float> t(group.rows + 16U, 7.0F);  // scratch of the site-by-site form, reused per site
                for (unsigned p = 0; p < 3U; ++p) {
                    const auto* site = layer.find(sites[p]);
                    if (!site) continue;
                    dense_store(site->a, x, std::span<float>(t).first(site->a.rows));
                    dense_accumulate(site->b[fold], std::span<const float>(t).first(site->a.rows), want[p]);
                }
                std::vector<float> stacked_t(group.rows, -3.0F);
                dense_store(stacked, x, stacked_t);
                for (unsigned i = 0; i < group.count; ++i) {
                    const auto& member = group.members[i];
                    const auto* site = layer.find(member.site);
                    dense_accumulate(site->b[fold], std::span<const float>(stacked_t).subspan(member.first, member.rank),
                                     got[member.position]);
                }
                for (unsigned p = 0; p < 3U; ++p) check(same_bits(want[p], got[p]), "grouped output keeps the site-by-site bits");
            }
        }
    }
}

}  // namespace

int main() {
    test_plan();
    test_admission();
    test_window_slices();
    test_stack();
    test_identity();
    if (failures) return 1;
    std::printf("loop lora group tests: PASS\n");
    return 0;
}
