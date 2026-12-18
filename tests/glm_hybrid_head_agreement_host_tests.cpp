// GLM hybrid head: pair agreement on the effective head and the memory ledger of its swap (host-only, no device).
//
// The decision is a pure function over both ranks' staged outcomes (strix/weight/hybrid_rot_lut_agreement.hpp), so every
// pairing is exercised here without a pair: an asymmetric decline never leaves one rank on the overlay head and the other
// on the trellis head, a same-path pack with other content is refused on both ranks, and the ledger counts the swap peak
// and the routed325 bank assembly buffer.
#include "glm/engine/glm_mem.hpp"
#include "glm/load/glm_hybrid_rot_lut.hpp"
#include "strix/weight/hybrid_rot_lut_agreement.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>

namespace {

namespace hy = strix::weight::hybrid_rot_lut;
namespace mem = strix::glm::engine::mem;
namespace gr = strix::glm::hybrid_rot_lut;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
}

constexpr std::uint32_t kVocab = 154880U;

strix::weight::Digest256 digest(std::uint8_t seed) {
    strix::weight::Digest256 d{};
    for (std::size_t i = 0; i < d.bytes.size(); ++i) d.bytes[i] = static_cast<std::uint8_t>(seed + 7U * i);
    return d;
}

hy::StagedHead staged(unsigned rank, std::uint8_t content_seed = 1U) {
    hy::StagedHead s;
    s.rank = rank;
    s.requested = true;
    s.staged = true;
    s.role = hy::Role::head;
    s.wide = hy::WideRoute::off;
    s.window_count = kVocab / 2U;
    s.window_first = rank * s.window_count;
    s.arithmetic = hy::arithmetic_word("rot-lut6-g32-v1", "lm_head.weight", 6U);
    s.routed_tag = 0x1234U;
    s.content = digest(content_seed);
    return s;
}

hy::StagedHead declined(unsigned rank) {
    hy::StagedHead s;
    s.rank = rank;
    s.requested = true;
    return s;
}

// Both ranks hold the same two words: whichever order a rank lists them in, the result is the same.
bool symmetric(const hy::StagedHead& a, const hy::StagedHead& b, hy::Verdict want, const std::string& what) {
    const hy::Decision ab = hy::decide(a, b, kVocab), ba = hy::decide(b, a, kVocab);
    const bool same = ab.verdict == ba.verdict && ab.reason == ba.reason;
    check(same, what + ": both ranks reach the same verdict and reason");
    check(ab.verdict == want, what + ": verdict " + std::string(hy::verdict_name(ab.verdict)) + " (" + ab.reason + ")");
    return same && ab.verdict == want;
}

void test_symmetric_success() {
    const auto a = staged(0), b = staged(1);
    check(symmetric(a, b, hy::Verdict::commit, "symmetric success"), "symmetric success holds");
    check(!hy::identity_text(a).empty() && hy::identity_text(a) == hy::identity_text(b),
          "the effective identity excludes the per-rank window, so both ranks publish the same text");
    check(hy::identity_text(a).find("role=head") != std::string::npos, "identity names the role");
    check(hy::identity_text(declined(0)).empty(), "a declined rank has no effective head identity");
    // a drafter-labelled head on both ranks is the same agreement under another role
    auto da = staged(0), db = staged(1);
    da.role = db.role = hy::Role::drafter;
    check(symmetric(da, db, hy::Verdict::commit, "drafter head on both ranks"), "drafter commit");
    check(hy::identity_text(da) != hy::identity_text(a), "the role is part of the effective identity");
}

void test_asymmetric_decline() {
    // rank 0 admits, rank 1 declines (memory, window, payload): both keep the incumbent head; never mixed.
    check(symmetric(staged(0), declined(1), hy::Verdict::decline, "rank 0 admits, rank 1 declines"), "rank 1 decline");
    check(symmetric(declined(0), staged(1), hy::Verdict::decline, "rank 0 declines, rank 1 admits"), "rank 0 decline");
    check(symmetric(declined(0), declined(1), hy::Verdict::decline, "both decline"), "both decline");
    const auto d = hy::decide(staged(0), declined(1), kVocab);
    check(d.reason.find("rank 1") != std::string::npos && d.reason.find("incumbent") != std::string::npos,
          "the decline names the declining rank and the incumbent head");
    check(d.verdict != hy::Verdict::commit, "an asymmetric pair never commits");
}

void test_content_and_identity_mismatch() {
    // The same request (same path on both ranks) but another file behind it: the content digest differs.
    check(symmetric(staged(0, 1U), staged(1, 2U), hy::Verdict::refuse, "same path, different content"), "content refused");
    const auto d = hy::decide(staged(0, 1U), staged(1, 2U), kVocab);
    check(d.reason.find("content") != std::string::npos, "the refusal names the content digest");
    auto role = staged(1);
    role.role = hy::Role::drafter;
    check(symmetric(staged(0), role, hy::Verdict::refuse, "different role"), "role refused");
    auto arith = staged(1);
    arith.arithmetic ^= 1U;
    check(symmetric(staged(0), arith, hy::Verdict::refuse, "different arithmetic"), "arithmetic refused");
    auto wide = staged(1);
    wide.wide = hy::WideRoute::f16;
    check(symmetric(staged(0), wide, hy::Verdict::refuse, "different wide route"), "wide route refused");
    auto routed = staged(1);
    routed.routed_tag ^= 1U;
    check(symmetric(staged(0), routed, hy::Verdict::refuse, "different routed tag"), "routed tag refused");
    auto window = staged(1);
    window.window_first += 4U;
    check(symmetric(staged(0), window, hy::Verdict::refuse, "windows that do not tile"), "window refused");
    auto same_rank = staged(0);
    check(symmetric(staged(0), same_rank, hy::Verdict::refuse, "two ranks with one id"), "rank id refused");
    // a mismatch is only judged between two staged heads: a declined rank turns it into a plain decline
    check(symmetric(staged(0, 1U), declined(1), hy::Verdict::decline, "decline wins over nothing to compare"), "decline");
}

void test_request_disagreement() {
    hy::StagedHead off0;
    off0.rank = 0;
    hy::StagedHead off1;
    off1.rank = 1;
    check(symmetric(off0, off1, hy::Verdict::none, "neither rank asks"), "none");
    check(symmetric(off0, staged(1), hy::Verdict::refuse, "one rank asks, the other is off"), "request disagreement refused");
}

void test_wire_round_trip() {
    const auto a = staged(1, 9U);
    hy::StagedHead back;
    check(hy::decode(hy::encode(a), back), "a word decodes");
    check(back.rank == a.rank && back.requested && back.staged && back.role == a.role && back.wide == a.wide &&
              back.window_first == a.window_first && back.window_count == a.window_count && back.arithmetic == a.arithmetic &&
              back.routed_tag == a.routed_tag && back.content.bytes == a.content.bytes,
          "every field survives the wire");
    auto w = hy::encode(a);
    w[7] ^= 0x10U;  // one flipped content bit
    check(!hy::decode(w, back), "a corrupted word is rejected by its check word");
    auto bad_magic = hy::encode(a);
    bad_magic[0] ^= 1U;
    check(!hy::decode(bad_magic, back), "a foreign word is rejected by its magic");
    // The two ranks see each other only through the wire: the decision from decoded words equals the direct one.
    hy::StagedHead peer0, peer1;
    check(hy::decode(hy::encode(staged(0)), peer0) && hy::decode(hy::encode(staged(1, 2U)), peer1), "both words decode");
    check(hy::decide(staged(0), peer1, kVocab).verdict == hy::Verdict::refuse &&
              hy::decide(staged(1, 2U), peer0, kVocab).verdict == hy::Verdict::refuse,
          "content mismatch is detected from the decoded peer word on each rank");
}

void test_request_identity_has_no_path() {
    hy::Request a, b;
    a.pack = "/mnt/a/glm.pack";
    b.pack = "/other/mount/glm.pack";
    check(!hy::request_identity(a).empty() && hy::request_identity(a) == hy::request_identity(b),
          "the pair request identity ignores the pack path");
    hy::Request routed = a;
    routed.routed = true;
    check(hy::request_identity(routed) != hy::request_identity(a), "the routed request changes the identity");
    hy::Request routed275 = a;
    routed275.routed275 = true;
    check(hy::request_identity(routed275) != hy::request_identity(a) &&
              hy::request_identity(routed275) != hy::request_identity(routed),
          "the routed275 request has its own identity");
    hy::Request routed_mixed = routed;
    routed_mixed.routed275 = true;
    check(hy::request_identity(routed_mixed) != hy::request_identity(routed) &&
              hy::request_identity(routed_mixed) != hy::request_identity(routed275),
          "the mixed routed275+325 request has its own identity");
    hy::Request wide = a;
    wide.wide = hy::WideRoute::f16;
    check(hy::request_identity(wide) != hy::request_identity(a), "the wide route changes the identity");
    check(hy::request_identity(hy::Request{}).empty(), "an off request has no identity");
}

void test_ledger() {
    // Swap peak: the staged head sits beside the incumbent, so the load admission carries a term for it.
    mem::LoadPlan plan;
    plan.add(std::uint64_t{80} << 30U);
    plan.stage_max = std::uint64_t{256} << 20U;
    const std::uint64_t fwd = std::uint64_t{3} << 30U;
    const auto base = plan.load_terms(plan.logical, plan.swap_peak, fwd);
    bool has_swap = false;
    for (const auto& t : base) has_swap = has_swap || t.name.find("swap peak") != std::string::npos;
    check(!has_swap && base.size() == 5U, "no swap peak: the admission terms are the five of the plain load");
    const std::uint64_t head_bytes = std::uint64_t{600} << 20U;
    plan.note_swap_peak(head_bytes);
    const auto with = plan.load_terms(plan.logical, head_bytes + 4096U, fwd);
    std::uint64_t swap_gtt = 0, device = 0;
    for (const auto& t : with) {
        if (t.name.find("swap peak") != std::string::npos) swap_gtt = t.gtt;
        device += t.gtt;
    }
    check(with.size() == 6U && swap_gtt == head_bytes + 4096U, "the swap peak is its own device term, priced by the caller");
    check(device == plan.logical + fwd + mem::round_up(plan.stage_max, 2 * mem::kMiB) + head_bytes + 4096U,
          "the device terms add the plan, the first-forward reserve, the pinned staging and the swap peak");
    check(plan.device.size() == 1U, "the swap peak is not a planned allocation (the load must not repeat it)");

    // routed325 bank assembly: the pageable vector the load fills for each of gate / up / down is host memory.
    const auto g = gr::routed_geometry(4096U, 2048U, 288U, 2U);
    check(g.valid(), "the GLM rank slice is a rot-lut325 bank shape");
    const std::uint64_t buffer = gr::routed_build_buffer_bytes(g);
    check(buffer == std::max<std::uint64_t>(g.wide.bytes(), g.down.bytes()) && buffer > 0U, "the build buffer is the larger bank");
    const std::uint64_t before_host = plan.host_bytes(plan.stage_max);
    plan.note_host_buffer(buffer);
    check(plan.whole_max == buffer, "the build buffer raises the whole-tensor host term");
    check(plan.host_bytes(plan.stage_max) == plan.stage_max + buffer + plan.bounce && plan.host_bytes(plan.stage_max) > before_host,
          "the host bytes include the build buffer");
    plan.note_host_buffer(buffer / 2U);
    check(plan.whole_max == buffer, "a smaller buffer never lowers the term (largest wins)");
    std::uint64_t host = 0;
    for (const auto& t : plan.load_terms(plan.logical, 0U, fwd)) host += t.host;
    check(host == buffer, "the admission's host term carries the build buffer");
}

}  // namespace

int main() {
    test_symmetric_success();
    test_asymmetric_decline();
    test_content_and_identity_mismatch();
    test_request_disagreement();
    test_wire_round_trip();
    test_request_identity_has_no_path();
    test_ledger();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "glm hybrid head agreement host tests passed\n";
    return 0;
}
