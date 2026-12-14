// Numerical identity of ds41 pipeline stages (strix/ds41_pipeline_identity.hpp): a stage names the arithmetic of the
// forward it constructed, the FRONT declares the composition in its HELLO, the TAIL admits only the composition it
// executes and the FRONT checks the answer. Host test: the handshake rules on both sides, matching and mismatched.
#include "strix/ds41_expert_tp.hpp"
#include "strix/ds41_pipeline_identity.hpp"

#include <iostream>
#include <string>
#include <string_view>

namespace {

namespace pipe = strix::ds41::pipe;

static_assert(pipe::kExpertTpIdentity == std::string_view(strix::ds41::expert_tp::identity),
              "the pipeline names the expert partition by its declared identity");

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << "\n";
    }
}

// One session as the two apps run it: the FRONT (its forward's arithmetic, the identity it requires of the TAIL) says
// HELLO, the TAIL (its forward's arithmetic) admits or refuses, the FRONT checks the answer.
struct Session {
    bool tail_accepts = false, front_accepts = false;
    std::string hello, ack, composed, reason;
};
Session handshake(bool front_tp, std::string_view required_tail, bool tail_tp) {
    Session s;
    const auto front = pipe::stage_numeric_identity(front_tp);
    s.hello = pipe::front_hello_identity(front, required_tail.empty() ? front : required_tail);
    s.ack = std::string(pipe::stage_numeric_identity(tail_tp));
    s.reason = pipe::refuse_stage_declaration(s.hello, s.ack);
    s.tail_accepts = s.reason.empty();
    if (!s.tail_accepts) return s;
    s.reason = pipe::refuse_tail_identity(required_tail.empty() ? front : required_tail, s.ack);
    s.front_accepts = s.reason.empty();
    s.composed = pipe::composed_numeric_identity(front, s.ack);
    return s;
}

void test_stage_identity() {
    check(pipe::stage_numeric_identity(false) == "ds41-exact-v1", "a forward without the expert partition is ds41-exact-v1");
    check(pipe::stage_numeric_identity(true) == "ds41-expert-tp2-i1152-v1", "a forward with the expert partition names it");
    check(pipe::known_stage_identity(pipe::kExactIdentity) && pipe::known_stage_identity(pipe::kExpertTpIdentity) &&
              !pipe::known_stage_identity("ds41-exact-v1x") && !pipe::known_stage_identity(""),
          "the stage identities are a closed set");
}

void test_matching() {
    {
        const auto s = handshake(false, {}, false);  // single-device FRONT, one-rank TAIL
        check(s.tail_accepts && s.front_accepts && s.hello == "ds41-exact-v1" && s.composed == "ds41-exact-v1",
              "exact FRONT + exact TAIL is the exact pipeline");
    }
    {
        const auto s = handshake(true, {}, true);  // the grouped FRONT and its TP tail
        check(s.tail_accepts && s.front_accepts && s.hello == "ds41-expert-tp2-i1152-v1" &&
                  s.composed == "ds41-expert-tp2-i1152-v1",
              "expert-TP FRONT + expert-TP TAIL is the expert-TP pipeline");
    }
    {
        const auto s = handshake(false, pipe::kExpertTpIdentity, true);  // --tail-numeric names the two-rank TAIL
        check(s.tail_accepts && s.front_accepts && s.hello == "ds41-expert-tp2-i1152-v1+front=ds41-exact-v1",
              "a declared mixed composition is admitted by the TAIL it names");
        check(s.composed == "ds41-pipeline(front=ds41-exact-v1;tail=ds41-expert-tp2-i1152-v1)",
              "a mixed pipeline is reported by both halves, never as one whole-engine identity");
    }
    {
        const auto d = pipe::parse_stage_declaration("ds41-expert-tp2-i1152-v1+trellis-shexp");
        check(d.tail == "ds41-expert-tp2-i1152-v1" && d.front == d.tail &&
                  pipe::refuse_stage_declaration("ds41-expert-tp2-i1152-v1+trellis-shexp", pipe::kExpertTpIdentity).empty(),
              "other qualifiers ride after the required identity");
        const auto q = pipe::parse_stage_declaration("ds41-expert-tp2-i1152-v1+trellis-shexp+front=ds41-exact-v1");
        check(q.tail == "ds41-expert-tp2-i1152-v1" && q.front == "ds41-exact-v1", "the FRONT qualifier is found among others");
    }
}

void test_mismatched() {
    {
        const auto s = handshake(false, {}, true);  // the audit's case: a literal exact HELLO against an expert-TP TAIL
        check(!s.tail_accepts && s.reason.find("requires ds41-exact-v1") != std::string::npos &&
                  s.reason.find("runs ds41-expert-tp2-i1152-v1") != std::string::npos,
              "an exact declaration is refused by an expert-TP TAIL, with both identities named");
    }
    {
        const auto s = handshake(true, {}, false);
        check(!s.tail_accepts, "an expert-TP declaration is refused by an exact TAIL");
    }
    {
        const auto s = handshake(false, pipe::kExpertTpIdentity, false);  // --tail-numeric names a TAIL that is not there
        check(!s.tail_accepts, "a declared composition is refused by a TAIL that runs another identity");
    }
    check(!pipe::refuse_stage_declaration("ds41-exact-v1x", pipe::kExactIdentity).empty() &&
              !pipe::refuse_stage_declaration("ds41-exact", pipe::kExactIdentity).empty() &&
              !pipe::refuse_stage_declaration("", pipe::kExactIdentity).empty(),
          "the required identity matches whole, never by prefix");
    check(!pipe::refuse_stage_declaration("ds41-exact-v1+front=other-v9", pipe::kExactIdentity).empty(),
          "an unknown FRONT arithmetic is refused");
    // A TAIL that does not check (an older binary) still cannot pass a mismatch: the FRONT checks the answer.
    check(!pipe::refuse_tail_identity(pipe::kExactIdentity, pipe::kExpertTpIdentity).empty() &&
              !pipe::refuse_tail_identity(pipe::kExpertTpIdentity, "").empty() &&
              pipe::refuse_tail_identity(pipe::kExpertTpIdentity, pipe::kExpertTpIdentity).empty(),
          "the FRONT refuses a TAIL that answers with another identity than the one it required");
}

void test_describe() {
    check(pipe::describe_numerical_profile(false).starts_with("ds41-exact-v1 ("), "an exact launch describes ds41-exact-v1");
    check(pipe::describe_numerical_profile(true).starts_with("ds41-expert-tp2-i1152-v1 (") &&
              pipe::describe_numerical_profile(true).find("ds41-exact-v1") == std::string::npos,
          "an expert-TP launch describes its own identity, not the exact one");
}

}  // namespace

int main() {
    test_stage_identity();
    test_matching();
    test_mismatched();
    test_describe();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "ds41 pipeline identity tests: PASS\n";
    return 0;
}
