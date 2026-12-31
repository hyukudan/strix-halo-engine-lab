// Host tests for strix/pair/phase_handoff.hpp (shared prefill -> decode handoff contract):
//   - Nano-95B contiguous {12 * r, 12} GDP memory/history + replicated KV + reset phase + drop indexer
//   - Qwen3.8-27B modulo value-head segments (tp::mod_value_heads / tp::gdn_qkv_channels)
//   - Hy4 all-replicated pieces
//   - Odd head count / incomplete coverage / overlapping coverage / out-of-bounds refused
//   - Digest determinism, sensitivity, and digest mismatch refused in verify_digest / enter_decode
//   - Route selection (choose) reusing ring::admits
//   - enter_decode hook ordering (quiesce -> canonicalize -> slice... -> activate_decode)
#include "strix/pair/phase_handoff.hpp"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    }
}

template <class Fn>
void check_throws(Fn&& fn, const char* what) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, what);
}

namespace ho = strix::pair::handoff;
namespace tp = strix::pair::tp;

std::vector<ho::Piece> make_nano_pieces(std::uint32_t rank, std::uint32_t world = 2U) {
    const auto share = ho::contiguous_share(24U, rank, world);
    return {
        ho::Piece{"gdp.memory", 0U, ho::Rule::segments, 24U, 64U * 128U * 4U, {share}},
        ho::Piece{"gdp.history", 0U, ho::Rule::segments, 24U, 704U * 4U * 4U, {share}},
        ho::Piece{"gdp.phase", 0U, ho::Rule::reset, 0U, 0U, {}},
        ho::Piece{"attn.kv", 1U, ho::Rule::replicated, 0U, 528U, {}},
        ho::Piece{"dsa.indexer", 1U, ho::Rule::drop, 0U, 132U, {}},
    };
}

void test_nano_contiguous() {
    const auto r0 = make_nano_pieces(0U);
    const auto r1 = make_nano_pieces(1U);
    check(r0[0].keep.size() == 1U && r0[0].keep[0].global == 0U && r0[0].keep[0].count == 12U, "nano r0 memory {0, 12}");
    check(r1[0].keep.size() == 1U && r1[0].keep[0].global == 12U && r1[0].keep[0].count == 12U, "nano r1 memory {12, 12}");
    check(r0[1].keep[0].global == 0U && r0[1].keep[0].count == 12U, "nano r0 history {0, 12}");
    check(r1[1].keep[0].global == 12U && r1[1].keep[0].count == 12U, "nano r1 history {12, 12}");

    const std::vector<std::vector<ho::Piece>> both{r0, r1};
    ho::validate_coverage(both);

    const ho::Route route{ho::Prefill::ring, ho::Decode::tensor, true, true};
    const std::uint64_t d0 = ho::digest(route, r0);
    const std::uint64_t d0_again = ho::digest(route, r0);
    const std::uint64_t d1 = ho::digest(route, r1);
    check(d0 == d0_again, "nano digest deterministic");
    check(d0 != d1, "nano digest differs between rank 0 and rank 1 segments");

    std::vector<std::string> log;
    ho::Ops ops;
    ops.quiesce = [&] { log.emplace_back("quiesce"); };
    ops.canonicalize = [&] { log.emplace_back("canonicalize"); };
    ops.slice = [&](const ho::Piece& p) { log.push_back(std::string("slice:") + std::string(p.name)); };
    ops.activate_decode = [&] { log.emplace_back("activate_decode"); };

    ho::enter_decode(route, r0, ops, d0);
    const std::vector<std::string> expected{
        "quiesce", "canonicalize", "slice:gdp.memory", "slice:gdp.history", "activate_decode"};
    check(log == expected, "nano enter_decode hook ordering");

    ho::ExpertView view{1088ULL, 2U, 1U, 128U};
    check(view.base == 1088ULL && view.id_scale == 2U && view.id_offset == 1U && view.row_blocks == 128U, "expert view fields");
}

void test_qwen_modulo_segments() {
    constexpr std::uint32_t key_heads = 16U;
    constexpr std::uint32_t value_heads = 48U;
    constexpr std::uint32_t key_dim = 128U;
    constexpr std::uint32_t value_dim = 128U;
    const auto keys = tp::split_units(key_heads, std::vector<double>{1.0, 1.0});
    const std::uint32_t total_qkv = 2U * key_heads * key_dim + value_heads * value_dim;

    std::vector<std::vector<ho::Piece>> per_rank;
    for (std::uint32_t r = 0; r < 2U; ++r) {
        const auto v_segs = tp::mod_value_heads(key_heads, value_heads, keys[r]);
        check(v_segs.size() == 3U, "qwen modulo value heads yields 3 disjoint segments per rank");
        const auto conv_segs = tp::gdn_qkv_channels(key_heads, key_dim, value_dim, keys[r], v_segs);
        per_rank.push_back({
            ho::Piece{"gdn.state", 0U, ho::Rule::segments, value_heads, 128U * 128U * 4U, v_segs},
            ho::Piece{"gdn.conv", 0U, ho::Rule::segments, total_qkv, 4U * 4U, conv_segs},
            ho::Piece{"attn.kv", 3U, ho::Rule::segments, key_heads, 256U * 2U, {tp::Segment{keys[r].begin, keys[r].size()}}},
        });
    }
    ho::validate_coverage(per_rank);

    const ho::Route route{ho::Prefill::ring, ho::Decode::tensor, false, false};
    check(ho::digest(route, per_rank[0]) != ho::digest(route, per_rank[1]), "qwen rank digests differ");

    int slices = 0;
    ho::Ops ops;
    ops.slice = [&](const ho::Piece&) { ++slices; };
    ho::enter_decode(route, per_rank[0], ops);
    check(slices == 3, "qwen enter_decode slices all 3 segmented pieces");
}

void test_hy4_all_replicated() {
    const std::vector<ho::Piece> r0{
        ho::Piece{"mla.kv", 0U, ho::Rule::replicated, 0U, 1024U, {}},
        ho::Piece{"mla.kv", 1U, ho::Rule::replicated, 0U, 1024U, {}},
    };
    const std::vector<ho::Piece> r1 = r0;
    const std::vector<std::vector<ho::Piece>> both{r0, r1};
    ho::validate_coverage(both);

    const ho::Route route{ho::Prefill::ring, ho::Decode::tensor, false, true};
    check(ho::digest(route, r0) == ho::digest(route, r1), "hy4 replicated digests match");

    // No slice hook required when all pieces are replicated.
    bool activated = false;
    ho::Ops ops;
    ops.activate_decode = [&] { activated = true; };
    ho::enter_decode(route, r0, ops, ho::digest(route, r0));
    check(activated, "hy4 enter_decode activates without slice hook");
}

void test_refusals() {
    // Odd head count refused by contiguous_share
    check_throws([] { (void)ho::contiguous_share(25U, 0U, 2U); }, "odd head count refused by contiguous_share");
    check_throws([] { (void)ho::contiguous_share(24U, 2U, 2U); }, "rank >= world refused");
    check_throws([] { (void)ho::contiguous_share(24U, 0U, 0U); }, "world == 0 refused");

    // Incomplete coverage (gap at end: 25 total heads, ranks cover [0,12) and [12,24))
    {
        const std::vector<ho::Piece> r0{ho::Piece{"gdp.memory", 0U, ho::Rule::segments, 25U, 64U, {{0U, 12U}}}};
        const std::vector<ho::Piece> r1{ho::Piece{"gdp.memory", 0U, ho::Rule::segments, 25U, 64U, {{12U, 12U}}}};
        const std::vector<std::vector<ho::Piece>> both{r0, r1};
        check_throws([&] { ho::validate_coverage(both); }, "trailing gap (odd head count) refused");
    }

    // Gap in the middle
    {
        const std::vector<ho::Piece> r0{ho::Piece{"gdp.memory", 0U, ho::Rule::segments, 24U, 64U, {{0U, 11U}}}};
        const std::vector<ho::Piece> r1{ho::Piece{"gdp.memory", 0U, ho::Rule::segments, 24U, 64U, {{12U, 12U}}}};
        const std::vector<std::vector<ho::Piece>> both{r0, r1};
        check_throws([&] { ho::validate_coverage(both); }, "middle gap refused");
    }

    // Overlap across ranks
    {
        const std::vector<ho::Piece> r0{ho::Piece{"gdp.memory", 0U, ho::Rule::segments, 24U, 64U, {{0U, 13U}}}};
        const std::vector<ho::Piece> r1{ho::Piece{"gdp.memory", 0U, ho::Rule::segments, 24U, 64U, {{12U, 12U}}}};
        const std::vector<std::vector<ho::Piece>> both{r0, r1};
        check_throws([&] { ho::validate_coverage(both); }, "cross-rank overlap refused");
    }

    // Local self-overlap and out-of-bounds
    check_throws([] {
        ho::validate_piece(ho::Piece{"x", 0U, ho::Rule::segments, 24U, 64U, {{0U, 8U}, {7U, 8U}}});
    }, "local overlap refused");
    check_throws([] {
        ho::validate_piece(ho::Piece{"x", 0U, ho::Rule::segments, 24U, 64U, {{20U, 5U}}});
    }, "out-of-bounds segment refused");
    check_throws([] {
        ho::validate_piece(ho::Piece{"x", 0U, ho::Rule::segments, 24U, 64U, {{0U, 0U}}});
    }, "zero-length segment refused");
    check_throws([] {
        ho::validate_piece(ho::Piece{"kv", 0U, ho::Rule::replicated, 0U, 64U, {{0U, 1U}}});
    }, "replicated piece with keep segments refused");

    // Digest mismatch refused
    const auto r0 = make_nano_pieces(0U);
    const ho::Route route{ho::Prefill::ring, ho::Decode::tensor, true, false};
    const std::uint64_t expected = ho::digest(route, r0);
    const std::uint64_t wrong = expected ^ 1ULL;
    check_throws([&] { ho::verify_digest(expected, wrong); }, "verify_digest mismatch refused");

    bool hook_called = false;
    ho::Ops ops;
    ops.quiesce = [&] { hook_called = true; };
    ops.slice = [&](const ho::Piece&) { hook_called = true; };
    check_throws([&] { ho::enter_decode(route, r0, ops, wrong); }, "enter_decode digest mismatch refused");
    check(!hook_called, "enter_decode does not run hooks on digest mismatch");

    // Missing slice hook for segmented piece refused
    check_throws([&] { ho::enter_decode(route, r0, ho::Ops{}); }, "enter_decode refuses missing slice hook");

    // Piece metadata mismatch across ranks refused
    {
        const std::vector<ho::Piece> a{ho::Piece{"m", 0U, ho::Rule::segments, 24U, 64U, {{0U, 12U}}}};
        const std::vector<ho::Piece> b{ho::Piece{"m", 0U, ho::Rule::segments, 24U, 32U, {{12U, 12U}}}};
        const std::vector<std::vector<ho::Piece>> both{a, b};
        check_throws([&] { ho::validate_coverage(both); }, "unit_bytes mismatch across ranks refused");
    }
}

void test_choose() {
    ho::Traits nano;
    nano.world = 2U;
    nano.has_full_weights = true;
    nano.supports_ring = true;
    nano.supports_tensor_decode = true;
    nano.supports_shared_weights = true;
    nano.supports_drafter = true;

    ho::Policy pol;
    pol.preferred_prefill = ho::Prefill::ring;
    pol.preferred_decode = ho::Decode::tensor;
    pol.allow_shared_weights = true;
    pol.allow_drafter = true;

    // Two windows -> ring + tensor + shared weights + drafter
    const auto long_r = ho::choose(4096U, 2048U, nano, pol);
    check(long_r == ho::Route{ho::Prefill::ring, ho::Decode::tensor, true, true}, "choose long prompt selects ring+tp2");

    // One window -> falls back to solo prefill + tensor decode
    const auto short_r = ho::choose(512U, 2048U, nano, pol);
    check(short_r == ho::Route{ho::Prefill::solo, ho::Decode::tensor, true, true}, "choose short prompt falls back to solo prefill");

    // Single rank -> solo + solo, no shared weights
    ho::Traits solo_t = nano;
    solo_t.world = 1U;
    const auto solo_r = ho::choose(4096U, 2048U, solo_t, pol);
    check(solo_r == ho::Route{ho::Prefill::solo, ho::Decode::solo, false, true}, "choose world=1 selects solo+solo");
}

void test_decode_route_table() {
    ho::Traits nano;
    nano.world = 2U;
    nano.has_full_weights = true;
    nano.supports_ring = true;
    nano.supports_tensor_decode = true;
    nano.supports_shared_weights = true;
    nano.supports_drafter = true;

    ho::Policy pol;
    pol.preferred_prefill = ho::Prefill::ring;
    pol.preferred_decode = ho::Decode::tensor;
    pol.allow_shared_weights = true;
    pol.allow_drafter = true;

    // automatic: ring -> tensor, single window -> solo
    pol.decode_route = ho::DecodeRoute::automatic;
    check(ho::choose(16384U, 8192U, nano, pol) == ho::Route{ho::Prefill::ring, ho::Decode::tensor, true, true},
          "DecodeRoute::automatic long selects ring+tp2");
    check(ho::choose(8193U, 8192U, nano, pol) == ho::Route{ho::Prefill::ring, ho::Decode::tensor, true, true},
          "DecodeRoute::automatic 8193 selects ring+tp2");
    check(ho::choose(8192U, 8192U, nano, pol) == ho::Route{ho::Prefill::solo, ho::Decode::solo, false, true},
          "DecodeRoute::automatic 8192 selects solo+solo");
    check(ho::choose(8191U, 8192U, nano, pol) == ho::Route{ho::Prefill::solo, ho::Decode::solo, false, true},
          "DecodeRoute::automatic 8191 selects solo+solo");

    // tensor: tensor even on single window
    pol.decode_route = ho::DecodeRoute::tensor;
    check(ho::choose(16384U, 8192U, nano, pol) == ho::Route{ho::Prefill::ring, ho::Decode::tensor, true, true},
          "DecodeRoute::tensor long selects ring+tp2");
    check(ho::choose(8192U, 8192U, nano, pol) == ho::Route{ho::Prefill::solo, ho::Decode::tensor, true, true},
          "DecodeRoute::tensor short selects solo+tp2");

    // solo: solo decode even when ring prefill is admitted
    pol.decode_route = ho::DecodeRoute::solo;
    check(ho::choose(16384U, 8192U, nano, pol) == ho::Route{ho::Prefill::ring, ho::Decode::solo, false, true},
          "DecodeRoute::solo long selects ring+solo");
    check(ho::choose(8192U, 8192U, nano, pol) == ho::Route{ho::Prefill::solo, ho::Decode::solo, false, true},
          "DecodeRoute::solo short selects solo+solo");

    // Fallback when full weights unavailable: DecodeRoute::solo / automatic still yield tensor decode
    ho::Traits sharded = nano;
    sharded.has_full_weights = false;
    sharded.supports_tensor_prefill = true;
    pol.decode_route = ho::DecodeRoute::automatic;
    check(ho::choose(4096U, 8192U, sharded, pol) == ho::Route{ho::Prefill::tensor, ho::Decode::tensor, false, true},
          "DecodeRoute::automatic without full weights falls back to tensor");
    pol.decode_route = ho::DecodeRoute::solo;
    check(ho::choose(4096U, 8192U, sharded, pol) == ho::Route{ho::Prefill::tensor, ho::Decode::tensor, false, true},
          "DecodeRoute::solo without full weights falls back to tensor");
}

void test_enter_prefill_and_repeat() {
    const auto r0 = make_nano_pieces(0U);
    const ho::Route route{ho::Prefill::ring, ho::Decode::tensor, true, true};

    std::vector<std::string> log;
    ho::Ops ops;
    ops.quiesce = [&] { log.emplace_back("quiesce"); };
    ops.canonicalize = [&] { log.emplace_back("canonicalize"); };
    ops.slice = [&](const ho::Piece& p) { log.push_back(std::string("slice:") + std::string(p.name)); };
    ops.activate_decode = [&] { log.emplace_back("activate_decode"); };
    ops.activate_prefill = [&] { log.emplace_back("activate_prefill"); };

    // prefill -> decode -> prefill -> decode
    ho::enter_prefill(ops);
    ho::enter_decode(route, r0, ops);
    ho::enter_prefill(ops);
    ho::enter_decode(route, r0, ops);

    const std::vector<std::string> expected{
        "quiesce", "activate_prefill",
        "quiesce", "canonicalize", "slice:gdp.memory", "slice:gdp.history", "activate_decode",
        "quiesce", "activate_prefill",
        "quiesce", "canonicalize", "slice:gdp.memory", "slice:gdp.history", "activate_decode",
    };
    check(log == expected, "enter_prefill / enter_decode round-trip ordering");

    // Repeated enter_prefill with empty hooks is a safe no-op.
    ho::enter_prefill(ho::Ops{});
    ho::enter_prefill(ho::Ops{});
    check(true, "repeated enter_prefill with empty Ops is safe");
}

void test_digest_metadata_sensitivity() {
    const auto r0 = make_nano_pieces(0U);
    const ho::Route route{ho::Prefill::ring, ho::Decode::tensor, true, true};

    const std::uint64_t base = ho::digest(route, r0, 16384U, 8192U, 1ULL, false);
    const std::uint64_t same = ho::digest(route, r0, 16384U, 8192U, 1ULL, false);
    check(base == same, "extended digest deterministic");

    const std::uint64_t diff_prompt = ho::digest(route, r0, 16385U, 8192U, 1ULL, false);
    const std::uint64_t diff_window = ho::digest(route, r0, 16384U, 4096U, 1ULL, false);
    const std::uint64_t diff_seq = ho::digest(route, r0, 16384U, 8192U, 2ULL, false);
    const std::uint64_t diff_mtp = ho::digest(route, r0, 16384U, 8192U, 1ULL, true);

    check(base != diff_prompt, "digest sensitive to prompt_len");
    check(base != diff_window, "digest sensitive to window_width");
    check(base != diff_seq, "digest sensitive to request_seq");
    check(base != diff_mtp, "digest sensitive to mtp");

    check_throws([&] { ho::verify_digest(base, diff_seq); }, "verify_digest rejects request_seq mismatch");
    check_throws([&] { ho::verify_digest(base, diff_mtp); }, "verify_digest rejects mtp mismatch");

    // enter_decode matches when metadata agrees and rejects when request_seq or mtp disagrees
    bool activated = false;
    ho::Ops ops;
    ops.slice = [&](const ho::Piece&) {};
    ops.activate_decode = [&] { activated = true; };
    ho::enter_decode(route, r0, ops, base, 16384U, 8192U, 1ULL, false);
    check(activated, "enter_decode accepts matching extended digest");

    activated = false;
    check_throws([&] { ho::enter_decode(route, r0, ops, diff_seq, 16384U, 8192U, 1ULL, false); },
                 "enter_decode rejects request_seq digest mismatch");
    check_throws([&] { ho::enter_decode(route, r0, ops, diff_mtp, 16384U, 8192U, 1ULL, false); },
                 "enter_decode rejects mtp digest mismatch");
    check(!activated, "enter_decode does not activate on metadata digest mismatch");
}

}  // namespace

int main() {
    test_nano_contiguous();
    test_qwen_modulo_segments();
    test_hy4_all_replicated();
    test_refusals();
    test_choose();
    test_decode_route_table();
    test_enter_prefill_and_repeat();
    test_digest_metadata_sensitivity();
    if (failures != 0) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("ALL PASS (pair_phase_handoff_tests)\n");
    return 0;
}
