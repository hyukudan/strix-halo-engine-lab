#include "qsa_index_score_fixture.hpp"
#include "strix/prefill_identity.hpp"
#include "strix/qsa_prefill_stage_plan.hpp"
#include "strix/qsa_threshold_plan.hpp"
#include "strix/qsa_index_score_form.hpp"
#include <array>
#include "../src/attn_core/index_score_band.hpp"
#include "../src/attn_core/select_radix3_rule.hpp"
#include <cstdint>
#include <iostream>
#include <limits>

namespace {
void threshold_matches_exact_topk() {
    using namespace strix::attn_core::qsa_threshold;
    using namespace strix::attn_core::select::radix3::rule;
    constexpr unsigned topk = 512U, ratio = 4U;
    for (const unsigned n : {16385U, 17471U, 32768U, 65472U, 65536U}) {
        index_fixture::require(admitted(n, topk), "long selection admission");
        std::vector<unsigned> visit(n);
        for (unsigned i = 0U; i < sample_count(n); ++i) ++visit[sample_block(i)];
        const unsigned bulk_strips = strips(n) - strips(sample_count(n));
        for (unsigned s = 0U; s < bulk_strips; ++s) {
            const unsigned b = bulk_block(s);
            index_fixture::require(!sampled_strip(b) && b < n, "bulk strip map");
            for (unsigned i = b; i < std::min(n, b + strip_blocks); ++i) ++visit[i];
        }
        index_fixture::require(std::all_of(visit.begin(), visit.end(), [](unsigned v) { return v == 1U; }),
            "tiles must partition the causal row");
        for (unsigned mode = 0U; mode < 4U; ++mode) {
            std::vector<float> scores(n), sample(sample_count(n));
            for (unsigned i = 0U; i < n; ++i) {
                const unsigned hash = ((i + 19U) * 2654435761U) ^ (((i + 19U) * 2654435761U) >> 15U);
                scores[i] = static_cast<float>(hash % 256U);
                if (mode == 1U) scores[i] = sampled_strip(i) && i < 2U * period ? 2.0F : 1.0F;
                if (mode == 2U) scores[i] = i % 2U ? 0.0F : -0.0F;
                if (mode == 3U) scores[i] = i % 97U ? -std::numeric_limits<float>::infinity() :
                    std::numeric_limits<float>::quiet_NaN();
            }
            for (unsigned i = 0U; i < sample.size(); ++i) sample[i] = scores[sample_block(i)];
            const auto cut = radix_prefix(sample.data(), static_cast<unsigned>(sample.size()), sample_rank(n, topk));
            std::vector<float> candidates(n, -std::numeric_limits<float>::infinity());
            unsigned count = 0U;
            for (unsigned i = n; i-- > 0U;) {
                if (keep(scores[i], order_key(scores[i]), cut.prefix)) {
                    ++count;
                    candidates[i] = scores[i];
                }
            }
            if (mode == 0U) index_fixture::require(accepted(count, topk), "representative row unexpectedly replayed");
            if (mode == 1U) index_fixture::require(count < topk, "skewed sample must replay");
            if (mode == 2U || mode == 3U) index_fixture::require(!accepted(count, topk), "full ties or empty row must replay");
            for (unsigned tail = 0U; tail < ratio; ++tail) {
                const unsigned visible = n * ratio + tail;
                const auto expected = select_tokens(scores, topk, ratio, visible);
                const auto got = select_tokens(accepted(count, topk) ? candidates : scores, topk, ratio, visible);
                index_fixture::require(got == expected, "threshold changed exact top-k ties or tail");
            }
        }
    }
    index_fixture::require(!admitted(16384U, topk) && !admitted(65537U, topk) && !admitted(65536U, 513U),
        "threshold regime limits");
}

// Mixed band (qsa-threshold-mixed-v1): slice bounds, any-admitted rule, and the exact selection of a row the cut
// rejects (the fallback pass scores it densely, the selector runs the parallel exact selection or the identity list).
void mixed_band_admission() {
    using namespace strix::attn_core::qsa_threshold;
    constexpr unsigned topk = 512U;
    std::array<unsigned, 64> rows{};
    for (unsigned i = 0U; i < rows.size(); ++i) rows[i] = minimum_blocks - 32U + i; // straddles the band
    index_fixture::require(mixed_slice_admitted(minimum_blocks + 31U, topk, rows), "straddling slice admitted");
    index_fixture::require(!std::all_of(rows.begin(), rows.end(), [](unsigned n) { return admitted(n, topk); }),
        "v1 rule declines the straddling slice");
    std::array<unsigned, 64> below{};
    for (unsigned i = 0U; i < below.size(); ++i) below[i] = i % 3U ? 9000U + i : 0U; // dense and short rows only
    index_fixture::require(!mixed_slice_admitted(9063U, topk, below), "a slice without admitted rows keeps the dense route");
    index_fixture::require(!mixed_slice_admitted(maximum_blocks + 1U, topk, rows), "selector bitmap bound");
    index_fixture::require(!mixed_slice_admitted(minimum_blocks + 31U, 0U, rows) &&
        !mixed_slice_admitted(minimum_blocks + 31U, capacity / 4U + 1U, rows), "budget bounds");
    std::array<unsigned, 64> over = rows;
    over[3] = minimum_blocks + 40U;
    index_fixture::require(!mixed_slice_admitted(minimum_blocks + 31U, topk, over), "row above the slice maximum");
    index_fixture::require(mixed_slice_bounds(maximum_blocks, capacity / 4U) && !mixed_slice_bounds(maximum_blocks, 0U),
        "slice bounds");
    // Every admitted row of a mixed slice obeys the v1 row rule (candidate capacity, sample room in the score row).
    for (const unsigned n : rows)
        if (admitted(n, topk)) index_fixture::require(2U * capacity + sample_count(n) <= n, "admitted row room");
}

// Scorer forms: geometry of the paired schedule and the resolver.
void score_forms() {
    using namespace strix::attn_core::qsa_index_score;
    static_assert(panels_per_cta(64U, Schedule::paired) == 2U && ctas_per_group(64U, Schedule::paired) == 2U);
    static_assert(panels_per_cta(32U, Schedule::paired) == 2U && ctas_per_group(32U, Schedule::paired) == 1U);
    static_assert(panels_per_cta(16U, Schedule::paired) == 1U && ctas_per_group(16U, Schedule::paired) == 1U);
    static_assert(panels_per_cta(64U, Schedule::single) == 1U && ctas_per_group(64U, Schedule::single) == 4U);
    static_assert(rows_per_cta(48U, Schedule::paired) == 16U, "an odd panel count keeps one panel per CTA");
    for (const unsigned rows : {16U, 32U, 48U, 64U})
        for (const auto schedule : {Schedule::single, Schedule::paired})
            index_fixture::require(ctas_per_group(rows, schedule) * rows_per_cta(rows, schedule) == rows &&
                rows_per_cta(rows, schedule) <= 32U, "CTAs cover the group once; one ballot covers a span");
    const Form incumbent{};
    index_fixture::require(incumbent.schedule == Schedule::single && incumbent.accumulate == Accumulate::k16_sum,
        "default form is the incumbent idxscore16 schedule");
    index_fixture::require(resolve(false, false).schedule == Schedule::single && resolve(true, true).schedule == Schedule::paired &&
        resolve(true, false).accumulate == Accumulate::chained && resolve(false, true).accumulate == Accumulate::k16_sum,
        "form resolver");
}

// Band cut (idx::band_above / band_ranks_before / band_take_valid, used by the QSA band selector instead of a second
// radix pass): for approximate scores within delta of the exact ones, the blocks above the band plus the first
// k - G band blocks in (exact order key descending, block ascending) are the exact top-k in that order, as a set.
// Exact values are quantised so ties are frequent; approximate values move by at most delta (+-delta at the edges).
void band_cut_matches_exact_topk() {
    namespace idx = strix::attn_core::idx;
    using strix::attn_core::select::radix3::rule::order_key;
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    std::uint64_t seed = 0x9e3779b97f4a7c15ULL;
    const auto next = [&] { seed ^= seed << 13U; seed ^= seed >> 7U; seed ^= seed << 17U; return seed; };
    unsigned cut_cases = 0U;
    for (unsigned trial = 0; trial < 4000U; ++trial) {
        const unsigned n = 64U + static_cast<unsigned>(next() % 1500U), k = 1U + static_cast<unsigned>(next() % 96U);
        const float delta = trial % 5U == 0U ? 0.0F : 0.001F * static_cast<float>(1U + next() % 64U);
        const unsigned levels = 2U + static_cast<unsigned>(next() % 400U);
        std::vector<float> e(n), a(n);
        for (unsigned b = 0; b < n; ++b) {
            e[b] = trial % 7U == 0U && b % 9U == 0U ? kNegInf : static_cast<float>(next() % levels) * 0.004F;
            const unsigned pick = static_cast<unsigned>(next() % 5U);
            // 0.999 delta: the float sum e + move must stay within delta of e (the scorer bounds have far more slack).
            const float edge = 0.999F * delta;
            const float move = pick == 0U ? edge : pick == 1U ? -edge
                : edge * (static_cast<float>(next() % 2001U) / 1000.0F - 1.0F);
            a[b] = e[b] > kNegInf ? e[b] + move : e[b];
        }
        // Exact top-k (key descending, block ascending) over counting values.
        std::vector<unsigned> order(n);
        for (unsigned b = 0; b < n; ++b) order[b] = b;
        const auto before = [](const std::vector<float>& v) {
            return [&v](unsigned x, unsigned y) { return idx::band_ranks_before(order_key(v[x]), x, order_key(v[y]), y); };
        };
        std::sort(order.begin(), order.end(), before(e));
        std::vector<unsigned> want;
        for (unsigned b : order) if (want.size() < k && e[b] > kNegInf) want.push_back(b);
        if (want.size() < k) continue;  // the selector's few-values path, not the band
        std::sort(order.begin(), order.end(), before(a));
        const float t = a[order[k - 1U]];
        std::vector<unsigned> band, got;
        unsigned above = 0U;
        for (unsigned b = 0; b < n; ++b) {
            if (idx::in_band(a[b], t, delta)) band.push_back(b);
            else if (idx::band_above(a[b], t, delta)) { ++above; got.push_back(b); }
        }
        if (!idx::band_take_valid(above, k, static_cast<unsigned>(band.size()))) {
            if (band.size() <= idx::kBandRankCapacity) throw std::runtime_error("band cut: valid case refused");
            continue;  // large band: the selector keeps its full pass
        }
        const unsigned slots = k - above;
        for (unsigned j : band) {  // the device rank: counting members that precede j
            unsigned rank = 0U;
            for (unsigned l : band)
                rank += e[l] > kNegInf && idx::band_ranks_before(order_key(e[l]), l, order_key(e[j]), j) ? 1U : 0U;
            if (e[j] > kNegInf && rank < slots) got.push_back(j);
        }
        std::sort(got.begin(), got.end());
        std::sort(want.begin(), want.end());
        if (got != want) throw std::runtime_error("band cut differs from the exact top-k");
        ++cut_cases;
    }
    if (cut_cases < 1500U) throw std::runtime_error("band cut: too few exercised cases");
    if (!idx::band_take_valid(0U, 1U, 1U) || idx::band_take_valid(3U, 3U, 9U) || idx::band_take_valid(0U, 5U, 4U) ||
        idx::band_take_valid(0U, 5U, idx::kBandRankCapacity + 1U))
        throw std::runtime_error("band_take_valid boundaries");
}
}  // namespace

int main() try {
    using namespace index_fixture;
    using namespace strix;
    require(median({100.0F, 1.0F, 3.0F, 2.0F}) == 2.5, "even median uses both middle values");
    require(median({20.0F, 1.0F, 100.0F, 3.0F, 10.0F, 2.0F}) == 6.5, "six-sample ABBA median");
    require(median({8.0F, 1.0F, 7.0F, 2.0F, 6.0F, 3.0F, 5.0F, 4.0F}) == 4.5, "eight-sample ABBA median");
    require(median({9.0F, 1.0F, 2.0F}) == 2.0 && median({7.0F}) == 7.0, "odd median");
    const auto largest = std::numeric_limits<float>::max();
    require(median({largest, largest}) == static_cast<double>(largest), "median intermediate overflow");
    bool empty_rejected = false;
    try { (void)median({}); } catch (const std::runtime_error&) { empty_rejected = true; }
    require(empty_rejected, "empty median accepted");
    // Panel WMMA scorer grid: chunks x strips x 64 covers every block once; strips is monotone in [1, 4].
    {
        using P = QsaPanelScoreTile;
        unsigned previous = 1U;
        for (unsigned blocks = 1U; blocks <= (1U << 18U); blocks += blocks < 4096U ? 1U : 61U) {
            const unsigned s = P::strips(blocks), c = P::chunks(blocks), span = s * P::strip_blocks;
            require(s >= 1U && s <= P::max_strips && s >= previous, "panel strips range/monotone");
            require(static_cast<std::uint64_t>(c) * span >= blocks && (c - 1U) * span < blocks, "panel chunks cover blocks once");
            previous = s;
        }
        require(P::strips(4096U) == 1U && P::chunks(4096U) == 64U, "short calls keep the per-strip grid");
        require(P::strips(65536U) == 4U && P::chunks(65536U) == 256U, "256K calls stage four strips per CTA");
        // Pool-aware plan (P16384 FP32-pool repair): the packed image keeps the plan above at every length; the FP32
        // container never reads a larger key chunk per grid row than the packed image does at the same length.
        unsigned previous_fp32 = 1U;
        for (unsigned blocks = 1U; blocks <= (1U << 18U); blocks += blocks < 4096U ? 1U : 61U) {
            require(P::strips(blocks, true) == P::strips(blocks) && P::chunks(blocks, true) == P::chunks(blocks),
                "the packed pool keeps the incumbent grid");
            const unsigned s = P::strips(blocks, false), c = P::chunks(blocks, false), span = s * P::strip_blocks;
            require(s >= 1U && s <= P::max_strips / 2U && s >= previous_fp32, "FP32 pool strips range/monotone");
            require(static_cast<std::uint64_t>(c) * span >= blocks && (c - 1U) * span < blocks,
                "FP32 pool chunks cover blocks once");
            require(P::chunk_key_bytes(blocks, false, dim) <= std::max(P::chunk_key_bytes(blocks, true, dim),
                    P::strip_blocks * dim * P::key_value_bytes(false)),
                "FP32 pool key chunk exceeds the packed chunk of the same length");
            previous_fp32 = s;
        }
        // P=16384 of a 32K prompt (T16384, ratio 4): 8,192 scored blocks.
        const unsigned p16384 = (16384U + 16384U) / ratio;
        require(P::strips(p16384, true) == 2U && P::chunks(p16384, true) == 64U, "P16384 packed grid changed");
        require(P::strips(p16384, false) == 1U && P::chunks(p16384, false) == 128U,
            "P16384 FP32 pool must keep the one-strip grid of the short calls");
        require(P::chunk_key_bytes(p16384, false, dim) == P::chunk_key_bytes(4096U, false, dim) &&
            P::chunk_key_bytes(p16384, false, dim) == P::chunk_key_bytes(p16384, true, dim),
            "P16384 FP32 key chunk equals the P0 FP32 chunk and the P16384 packed chunk");
        require(P::strips(4096U, false) == 1U && P::chunks(4096U, false) == 64U, "P0 FP32 grid changed");
        require(P::strips(65536U, false) == 2U && P::chunks(65536U, false) == 512U, "256K FP32 pool stages two strips per CTA");
    }
    const auto score = prefill_option_bit(PrefillOption::index_score_wmma);
    const auto empty = [](const char*) -> const char* { return nullptr; };
    const auto optin = [](const char* key) -> const char* {
        return std::string_view(key) == "STRIX_PREFILL_INDEX_SCORE_WMMA" ? "1" : nullptr;
    };
    require(resolve_prefill_options(empty) == 1U && !(kPrefillOptionsReady & score), "default mask changed");
    require(resolve_prefill_options(optin) == (1U | score), "opt-in missing");
    require(resolve_prefill_options(optin, false, score) == 1U && resolve_prefill_options(optin, true) == 0U, "OFF precedence");
    require(parse_prefill_option_list("index_score_wmma") == score, "named OFF switch");
    require(prefill_identity_name(1U | score) == "fp16-v1+hcout16+idxscore16", "score tag");
    require(prefill_identity_hash(0U) == UINT64_C(0xa0094634843e16ee) &&
        prefill_identity_hash(1U) == UINT64_C(0xee2cd64684149069) &&
        prefill_identity_hash(3U) == UINT64_C(0xde0052de9ed6494d), "main identity bytes changed");
    require(index_wmma_unqualified_route(score, kFastPrefillQsa) &&
        !index_wmma_unqualified_route(score, kFastPrefillHc), "MTP/nested exclusion");
    // Scorer admission: every FAST-class attend route (fast QSA or eight-head), ordinary prefill, option active.
    require(index_score_wmma_admitted(0U, true, true, false), "eight-head / fast QSA route must run the WMMA scorer");
    require(!index_score_wmma_admitted(0U, true, false, false), "option off (EXACT, default FAST) keeps the exact scorer");
    require(!index_score_wmma_admitted(0U, false, true, false), "exact attend route keeps the exact scorer");
    require(!index_score_wmma_admitted(1U, true, true, false) && !index_score_wmma_admitted(3U, true, true, false),
        "only ordinary prefill part 2 scores with WMMA");
    require(!index_score_wmma_admitted(0U, true, true, true), "suppressed indexer rows keep the exact scorer");
    require(!(resolve_prefill_options(empty) & score), "the default mask never admits the scorer");
    const auto tall = [](const char* key) -> const char* {
        return std::string_view(key) == "STRIX_PREFILL_INDEX_SCORE_WMMA" ? "2" : nullptr;
    };
    const auto tall_mask = 1U | score | kPrefillIndexScoreTall;
    require(resolve_prefill_options(tall) == tall_mask, "tall arm lost its score variant");
    require(prefill_identity_name(tall_mask, 0U, 0U) == "fp16-v1+hcout16+idxscore16-tall-v1", "tall score tag");
    require(resolve_prefill_options(tall, false, score) == 1U && resolve_prefill_options(tall, true) == 0U,
        "tall score restores incumbent with individual and master OFF");
    // C-chained scores (=3 panel, =4 tall): own identities, OFF precedence; the mixed threshold band (=2).
    const auto value_of = [](const char* name, const char* value) {
        return [name, value](const char* key) -> const char* { return std::string_view(key) == name ? value : nullptr; };
    };
    const auto chain_mask = 1U | score | kPrefillIndexScoreChain;
    require(resolve_prefill_options(value_of("STRIX_PREFILL_INDEX_SCORE_WMMA", "3")) == chain_mask, "chained score variant");
    require(prefill_identity_name(chain_mask, 0U, 0U) == "fp16-v1+hcout16+idxscore16c-v1", "chained score tag");
    require(resolve_prefill_options(value_of("STRIX_PREFILL_INDEX_SCORE_WMMA", "4")) == (chain_mask | kPrefillIndexScoreTall),
        "chained tall score variant");
    require(prefill_identity_name(chain_mask | kPrefillIndexScoreTall, 0U, 0U) == "fp16-v1+hcout16+idxscore16c-tall-v1",
        "chained tall score tag");
    require(resolve_prefill_options(value_of("STRIX_PREFILL_INDEX_SCORE_WMMA", "3"), false, score) == 1U &&
        resolve_prefill_options(value_of("STRIX_PREFILL_INDEX_SCORE_WMMA", "4"), true) == 0U,
        "chained score restores incumbent with individual and master OFF");
    require(normalize_prefill_options(1U | kPrefillIndexScoreChain) == 1U, "chain bit never outlives its option");
    const auto threshold = prefill_option_bit(PrefillOption::qsa_threshold);
    const auto mixed_env = [](const char* key) -> const char* {
        const std::string_view k(key);
        return k == "STRIX_PREFILL_INDEX_SCORE_WMMA" ? "1" : k == "STRIX_PREFILL_QSA_THRESHOLD" ? "2" : nullptr;
    };
    const auto mixed_mask = 1U | score | threshold | kPrefillQsaThresholdMixed;
    require(resolve_prefill_options(mixed_env) == mixed_mask, "mixed threshold variant");
    require(prefill_identity_name(mixed_mask, 0U, 0U) == "fp16-v1+hcout16+idxscore16+qsa-threshold-mixed-v1", "mixed tag");
    require(resolve_prefill_options(mixed_env, false, threshold) == (1U | score) &&
        resolve_prefill_options(mixed_env, false, score) == 1U && resolve_prefill_options(mixed_env, true) == 0U,
        "mixed threshold restores incumbent with individual and master OFF");
    require(normalize_prefill_options(1U | score | kPrefillQsaThresholdMixed) == (1U | score),
        "mixed bit never outlives its option");
    require(prefill_identity_name(1U | score | threshold, 0U, 0U) == "fp16-v1+hcout16+idxscore16+qsa-threshold-v1",
        "v1 threshold tag unchanged");
    // FP16-V attend image (qsa_kv_f16v): a candidate outside READY with its own tag and the standard OFF controls.
    const auto f16v = prefill_option_bit(PrefillOption::qsa_kv_f16v);
    const auto f16v_env = value_of("STRIX_PREFILL_QSA_KV_F16V", "1");
    require(!(kPrefillOptionsReady & f16v) && (kPrefillOptionsCandidates & f16v) && !(resolve_prefill_options(empty) & f16v),
        "the FP16-V attend image is never a default");
    require(resolve_prefill_options(f16v_env) == (1U | f16v) && parse_prefill_option_list("qsa_kv_f16v") == f16v,
        "FP16-V attend image opt-in");
    require(prefill_identity_name(1U | f16v, 0U, 0U) == "fp16-v1+hcout16+qsa-kvf16v-v1", "FP16-V attend image tag");
    require(resolve_prefill_options(f16v_env, false, f16v) == 1U && resolve_prefill_options(f16v_env, true) == 0U,
        "FP16-V attend image restores incumbent with individual and master OFF");
    require(prefill_identity_hash(1U | f16v) != prefill_identity_hash(1U), "FP16-V attend image has its own identity hash");
    using Tile = QsaTallScoreTile;
    for (unsigned count : {1U, 4U, 5U, 8U, 9U}) {
        const auto tiles = Tile::group_tiles(count);
        require((tiles - 1U) * Tile::groups < count && tiles * Tile::groups >= count,
            "last CTA covers exactly the partial group suffix within a lease");
    }
    require(Tile::block_tiles(32768U / ratio) == 32U && Tile::block_tiles(131072U / ratio) == 128U &&
        Tile::block_tiles(131072U / ratio + 1U) == 129U && Tile::block_tiles(UINT32_MAX) == 16777216U,
        "long-context block grid or overflow-safe final strip");
    using Attend = QsaAttendEightRowTile;
    require(Attend::rows * Attend::heads == 64U && Attend::threads == 384U, "eight-row wave geometry");
    require(Attend::admitted(true, true, 0U, 0U) && Attend::admitted(true, true, 1U, 0U) &&
        !Attend::admitted(true, true, 2U, 0U) && !Attend::admitted(true, true, 1U, 768U) &&
        !Attend::admitted(false, true, 1U, 0U) && !Attend::admitted(true, false, 1U, 0U),
        "TR=8 requires ordered batching of an uncapped eight-head union in one split");
    std::vector<float> q(heads * dim, 0.0F), k(dim, 0.0F);
    k[0] = 1.0F; q[0] = 2.0F; q[dim] = -4.0F; q[2U * dim] = 1.0F;
    require(panel_score(q.data(), k.data()) == 3.0F / std::sqrt(128.0F), "headwise ReLU lost");
    for (unsigned i = 0U; i < q.size(); ++i) q[i] = sample(i);
    for (unsigned i = 0U; i < k.size(); ++i) k[i] = sample(i + 7881U);
    const auto error = std::fabs(panel_score(q.data(), k.data()) - fp32_score(q.data(), k.data()));
    require(error < 1e-4F, "host panel sanity");
    std::vector<float> ties(8192U, 1.0F);
    auto a = selected_blocks(ties.data(), static_cast<unsigned>(ties.size()));
    require(a.size() == 384U && a.front() == 0U && a.back() == 383U, "1536 budget or ascending tie order changed");
    ties[500] = 2.0F;
    auto b = selected_blocks(ties.data(), static_cast<unsigned>(ties.size()));
    SelectionChanges m; m.add(a, a); m.add(a, b);
    require(m.rows == 2U && m.changed == 1U && m.maximum == 2U && m.mean() == 1.0, "selection statistic");
    band_cut_matches_exact_topk();
    threshold_matches_exact_topk();
    mixed_band_admission();
    score_forms();
    std::cout << "QSA_INDEX_FORMS_HOST PASS chained/mixed identities, OFF precedence, paired geometry, mixed slice admission\n";
    std::cout << "QSA_THRESHOLD_HOST PASS exact selection, ties, rejected shortcuts, causal tails and tile coverage\n";
    std::cout << "PASS host controls/default identity, headwise ReLU, FP32/panel oracle, 1536 budget/ties/selection metrics, band cut\n";
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
